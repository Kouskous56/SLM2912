import argparse
import json
import math
import os
import time

import torch


def hutchinson_trace(hvp_fn, n_params, num_probes=200, seed=0, device="cpu", rademacher=True):
    # hp_fn(v) returns H*v
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    ests = []
    for _ in range(num_probes):
        if rademacher:
            z = torch.randint(0, 2, (n_params,), generator=g, device=device, dtype=torch.float32) * 2 - 1
        else:
            z = torch.randn((n_params,), generator=g, device=device, dtype=torch.float32)
        Hz = hvp_fn(z)
        ests.append(torch.dot(z, Hz).item())
    t = torch.tensor(ests)
    return {
        "estimate": float(t.mean().item()),
        "std": float(t.std(unbiased=False).item()),
        "sem": float((t.std(unbiased=False) / math.sqrt(len(ests))).item()),
        "num_probes": num_probes,
    }


def power_iteration_top_eig(hvp_fn, n_params, num_iters=200, seed=0, device="cpu"):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    v = torch.randn(n_params, generator=g, device=device, dtype=torch.float32)
    v = v / (v.norm() + 1e-12)
    eig = None
    for _ in range(num_iters):
        Hv = hvp_fn(v)
        eig = torch.dot(v, Hv).item()
        n = Hv.norm()
        if n.item() == 0:
            break
        v = Hv / n
    return {"top_eigenvalue": float(eig), "num_iters": num_iters}


def make_quadratic(A, b):
    # f(w) = 0.5*w^T A w + b^T w, Hessian = A
    A = A.clone()
    b = b.clone()
    def loss_fn(w):
        return 0.5 * w @ A @ w + b @ w
    def hvp_fn(v):
        return A @ v
    return loss_fn, hvp_fn


def explicit_hessian_from_hvp(hvp_fn, n):
    H = torch.zeros(n, n)
    for i in range(n):
        e = torch.zeros(n)
        e[i] = 1.0
        H[:, i] = hvp_fn(e)
    return H


def torch_hvp(loss_fn, w, v):
    # returns H*v for scalar loss_fn(w)
    w = w.detach().requires_grad_(True)
    loss = loss_fn(w)
    grad = torch.autograd.grad(loss, w, create_graph=True)[0]
    Hv = torch.autograd.grad(grad @ v, w, retain_graph=False)[0]
    return Hv.detach()


def test_quadratic():
    torch.manual_seed(0)
    n = 20
    M = torch.randn(n, n)
    A = M.T @ M / n  # PSD symmetric
    b = torch.randn(n)
    loss_fn, hvp_fn = make_quadratic(A, b)
    H = A
    true_trace = torch.trace(H).item()
    true_top = torch.linalg.eigvalsh(H)[-1].item()
    true_eigs = torch.linalg.eigvalsh(H).tolist()

    # random vector hvp check
    v = torch.randn(n)
    hvp = hvp_fn(v)
    hvp_true = H @ v
    hvp_err = (hvp - hvp_true).abs().max().item()

    # also test via torch autograd hvp
    w0 = torch.zeros(n)
    hvp_torch = torch_hvp(lambda w: loss_fn(w), w0, v)
    hvp_torch_err = (hvp_torch - hvp_true).abs().max().item()

    trace_est = hutchinson_trace(hvp_fn, n, num_probes=500, seed=42)
    top_est = power_iteration_top_eig(hvp_fn, n, num_iters=300, seed=42)

    # directional curvature
    dw = torch.randn(n)
    dw = dw / dw.norm()
    directional_true = (dw @ H @ dw).item()
    directional_hvp = torch.dot(dw, hvp_fn(dw)).item()

    return {
        "name": "quadratic_psd",
        "n": n,
        "true_trace": true_trace,
        "true_top_eigenvalue": true_top,
        "true_mean_eigenvalue": true_trace / n,
        "true_min_eigenvalue": float(min(true_eigs)),
        "trace_estimate": trace_est,
        "top_eig_estimate": top_est,
        "trace_rel_error": abs(trace_est["estimate"] - true_trace) / (abs(true_trace) + 1e-12),
        "top_eig_rel_error": abs(top_est["top_eigenvalue"] - true_top) / (abs(true_top) + 1e-12),
        "hvp_max_abs_error": hvp_err,
        "hvp_torch_max_abs_error": hvp_torch_err,
        "directional_curvature_true": directional_true,
        "directional_curvature_via_hvp": directional_hvp,
        "directional_abs_error": abs(directional_true - directional_hvp),
    }


def test_small_mlp_hessian():
    # small MLP, compare autograd HVP vs explicit Hessian assembled from HVPs
    torch.manual_seed(1)
    d_in, d_h, d_out = 5, 4, 3
    model = torch.nn.Sequential(
        torch.nn.Linear(d_in, d_h, bias=False),
        torch.nn.Tanh(),
        torch.nn.Linear(d_h, d_out, bias=False),
    )
    x = torch.randn(16, d_in)
    y = torch.randn(16, d_out)
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    shapes = [p.shape for p in params]
    sizes = [p.numel() for p in params]
    n = sum(sizes)
    w0 = torch.cat([p.detach().reshape(-1) for p in params]).clone()

    def unpack(vec):
        out = {}
        i = 0
        for name, s, sz in zip(names, shapes, sizes):
            out[name] = vec[i:i+sz].reshape(s)
            i += sz
        return out

    def loss_fn(wvec):
        pred = torch.func.functional_call(model, unpack(wvec), (x,))
        return ((pred - y) ** 2).mean()

    def hvp_fn(v):
        return torch_hvp(loss_fn, w0.clone(), v)

    # explicit Hessian via HVPs
    H = explicit_hessian_from_hvp(hvp_fn, n)
    # symmetry check
    sym_err = (H - H.T).abs().max().item()
    # random HVP check against explicit
    v = torch.randn(n)
    Hv = hvp_fn(v)
    Hv_explicit = H @ v
    err = (Hv - Hv_explicit).abs().max().item()

    # trace
    true_trace = torch.trace(H).item()
    trace_est = hutchinson_trace(hvp_fn, n, num_probes=500, seed=7)
    top = torch.linalg.eigvalsh(0.5 * (H + H.T))[-1].item()
    top_est = power_iteration_top_eig(hvp_fn, n, num_iters=400, seed=7)

    return {
        "name": "small_mlp_mse",
        "n_params": n,
        "hessian_symmetry_max_abs_error": sym_err,
        "hvp_vs_explicit_max_abs_error": err,
        "true_trace": true_trace,
        "trace_estimate": trace_est,
        "trace_rel_error": abs(trace_est["estimate"] - true_trace) / (abs(true_trace) + 1e-12),
        "true_top_eigenvalue": float(top),
        "top_eig_estimate": top_est,
        "top_eig_rel_error": abs(top_est["top_eigenvalue"] - float(top)) / (abs(float(top)) + 1e-12),
    }


def test_activation_weighted_error():
    torch.manual_seed(2)
    m, n = 32, 64
    batch = 10000
    W = torch.randn(m, n)
    dW = torch.randn(m, n) * 0.1
    X = torch.randn(batch, n)  # samples x

    # empirical E||dW x||^2
    errs = (X @ dW.T)
    empirical = (errs ** 2).sum(dim=1).mean().item()

    # Tr(dW Cx dW^T)
    Cx = (X.T @ X) / batch
    analytic = torch.trace(dW @ Cx @ dW.T).item()

    # diagonal approximation
    diag_Cx = torch.diag(torch.diag(Cx))
    diag_approx = torch.trace(dW @ diag_Cx @ dW.T).item()

    # magnitude only
    magnitude_only = (dW ** 2).sum().item()

    return {
        "name": "activation_weighted_error_identity",
        "batch": batch,
        "empirical_E_norm_dW_x_sq": empirical,
        "trace_dW_Cx_dW_T": analytic,
        "abs_error": abs(empirical - analytic),
        "rel_error": abs(empirical - analytic) / (abs(analytic) + 1e-12),
        "diag_Cx_approx": diag_approx,
        "diag_abs_error": abs(empirical - diag_approx),
        "diag_rel_error": abs(empirical - diag_approx) / (abs(analytic) + 1e-12),
        "magnitude_only_frobenius_sq": magnitude_only,
        "note": "full Cx should match empirical; diag is approximation; magnitude ignores activation distribution",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    results = {
        "status": "OK",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tests": [
            test_quadratic(),
            test_small_mlp_hessian(),
            test_activation_weighted_error(),
        ],
        "wall_seconds": None,
    }
    results["wall_seconds"] = round(time.time() - t0, 3)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps({
        "status": "OK",
        "out": os.path.abspath(args.out),
        "tests": [t["name"] for t in results["tests"]],
        "quadratic_trace_rel_error": results["tests"][0]["trace_rel_error"],
        "quadratic_top_eig_rel_error": results["tests"][0]["top_eig_rel_error"],
        "mlp_hvp_vs_explicit_max_abs_error": results["tests"][1]["hvp_vs_explicit_max_abs_error"],
        "activation_identity_rel_error": results["tests"][2]["rel_error"],
        "wall_seconds": results["wall_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
