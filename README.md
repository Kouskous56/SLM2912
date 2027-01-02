# SLM2912 — Lượng tử hóa Qwen2.5-0.5B

Dự án kiểm tra liệu thông tin từ ma trận Hessian, theo hướng HAWQ-V3, có giúp xác định khối nào cần giữ nhiều bit hơn khi lượng tử hóa mô hình ngôn ngữ nhỏ hay không. Các thí nghiệm từ R00 đến R07 tập trung vào hai câu hỏi.

## Kết quả chính

### Khối nào nhạy với lượng tử hóa INT4?

Ở [R03v2](runs/R03v2_CHECKPOINT_REPORT.md), thí nghiệm lượng tử hóa từng khối riêng lẻ rồi đo **ΔNLL**, mức thay đổi của log-likelihood âm trung bình trên mỗi token so với mô hình BF16. ΔNLL càng thấp thì kết quả càng tốt.

Trên 24 khối, mức tăng NLL đo trực tiếp bằng lượt chạy xuôi trên tập hiệu chuẩn (S3) dự đoán thứ hạng độ nhạy tốt hơn hai cách dùng Hessian. Hệ số tương quan hạng Spearman với ΔNLL trên tập đánh giá lần lượt là **0,803** cho S3, **0,131** cho vết Hessian trung bình và **0,293** cho độ cong theo hướng sai số lượng tử hóa.

### Phân bổ số bit theo khối có lợi hơn dùng cùng số bit?

[R07](runs/R07_CHECKPOINT_REPORT.md) cho phép mỗi khối dùng từ 4 đến 8 bit. Bảng dưới đây ghi ΔNLL trên tập đánh giá khi so sánh các phương án dưới cùng ngân sách bộ nhớ. In đậm là giá trị thấp nhất mỗi hàng.

| Ngân sách trung bình | Đồng đều | Theo S3 | Theo KL | Theo GGN |
| --- | ---: | ---: | ---: | ---: |
| 5 bit | 0,1131 | **0,0823** | 0,0967 | 0,0967 |
| 6 bit | 0,0091 | 0,0131 | 0,0087 | **0,0083** |
| 7 bit | 0,0020 | 0,0023 | **0,0008** | **0,0008** |

KL đo độ lệch giữa hai phân phối dự đoán trước và sau lượng tử hóa. GGN ước lượng độ cong theo hướng thay đổi của logits bằng ma trận Gauss–Newton tổng quát.

**Lợi ích phụ thuộc vào ngân sách và tập đánh giá.** Ở mức 5 bit, S3 dẫn đầu trên tập đánh giá, còn KL và GGN dẫn đầu trên tập kiểm tra độc lập. Ở mức 6–7 bit, chênh lệch trên tập đánh giá rất nhỏ. Chưa có phương pháp phân bổ nào vượt phương án đồng đều một cách ổn định.

## Phạm vi thí nghiệm

- **Mô hình** [Qwen2.5-0.5B](registry/MODELS.json) bản cơ sở, 24 khối, 7 phép chiếu mỗi khối.
- **Dữ liệu** WikiText-2 Raw. R07 dùng 8 đoạn từ tập validation để hiệu chuẩn, 32 đoạn đầu của tập test để đánh giá và 32 đoạn tiếp theo để kiểm tra độc lập. Mỗi đoạn dài 256 token.
- **Lượng tử hóa** Đối xứng theo nhóm 128 trọng số. Mã mô phỏng lượng tử hóa rồi giải lượng tử về BF16 để đo NLL. Ngân sách tính theo dung lượng trọng số đóng gói và hệ số tỉ lệ FP16.
- **Giới hạn** Kết quả chỉ áp dụng cho cấu hình trên. R05 khảo sát phép nhân và dịch bit ở cấp toán tử. Suy luận hoàn toàn bằng số nguyên cho cả mô hình vẫn là hướng nghiên cứu mở.

## Chạy thử trên Windows

Môi trường [R02](runs/R02_baseline_qualification.json) dùng Python 3.11.9, PyTorch 2.9.1+cu126 và Transformers 5.17.0 trên RTX 4050 6 GB. Chạy từ thư mục gốc của repo trong PowerShell.

```powershell
python src/math_verification.py --out scratch/math.json
```

Lệnh trên kiểm tra các phép tính Hessian và sai số lượng tử hóa trên ví dụ nhỏ, không cần tải mô hình.

Để chạy R07, cần GPU CUDA, thêm `datasets` và `huggingface_hub`, cùng bản mô hình cục bộ theo [giao thức R07](spec/R07_PROTOCOL_FROZEN.md).

```powershell
python src/r07_klggn_allocator.py --model-path models/hf/qwen2.5-0.5b --out scratch/r07.json
```

Script dùng đúng phiên bản WikiText-2 `b08601e04326c79dfdd32d625aee71d232d685c3` theo giao thức R07. Tệp kết quả mới ghi phiên bản thư viện trong `library_versions`. Khi đối chiếu với [kết quả gốc](runs/R07_raw.json), kiểm tra `dataset_revision` và mã SHA-256 trong `hashes` của từng tập dữ liệu.

## Tài liệu và mã nguồn

- [Tổng hợp R00–R05](runs/FINAL_SYNTHESIS_REPORT.md) — từ kiểm tra mô hình đến phân bổ bit và phép toán số nguyên.
- [Báo cáo R06](runs/R06_CHECKPOINT_REPORT.md) — kiểm tra Hessian, Fisher và độ ổn định của kết quả.
- [Báo cáo R07](runs/R07_CHECKPOINT_REPORT.md) — so sánh các phương án phân bổ bit trên tập đánh giá và tập kiểm tra độc lập.
- [Mã thí nghiệm](src/) · [Giao thức](spec/) · [Báo cáo và số liệu](runs/) · [Tổng quan tài liệu](literature/)
