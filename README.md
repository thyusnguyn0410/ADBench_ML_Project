# ADBench: ít nhãn, nhiễu nhãn, đặc trưng nhiễu, XAI

## Trạng thái
| Hạng mục | Tình trạng |
|---|---|
| pca, ecod, iforest, cblof, xgbod, logreg, rf, xgboost, catboost | Đã chạy A/B/C, 12 bộ, 3 seed |
| dif, deepsad, devnet, feawad | Đã viết adapter, **CHƯA chạy** (môi trường thử không đủ đĩa cho PyTorch) |
| Ablation toàn Train (skin, fraud; Kịch bản A) | Đã chạy |
| XAI, thống kê, biểu đồ, calibration/quyết định | Đã chạy |

Kết quả trong `preliminary/` là **sơ bộ**: chạy trên container 1 CPU (không phải Colab), mẫu con 50.000 chưa được nhóm chốt,
xếp hạng chỉ gồm 9/13 mô hình. Số chính thức phải chạy lại.

## Chạy trên Colab
Notebook nộp bài duy nhất được tạo từ các file nguồn hiện có:
```bash
python build_notebook.py
```
Lệnh tạo `notebooks/ADBench_ML_Project_Code.ipynb` theo nbformat v4 và kiểm tra JSON, đủ 13 mục, `RUN_MODE` và output mẫu. Notebook ghi lại các module trong `src/` bằng cell `%%writefile`. Trong Control Panel, chọn `smoke_test`, `full`, `ablation` hoặc `xai`; TV5 tự chọn CUDA nếu Colab có GPU.

```bash
from google.colab import drive; drive.mount('/content/drive')     # cell Python
%cd /content/drive/MyDrive/ADBench_ML_Project
!pip install -r requirements.txt
!pip install deepod==0.4.1 --no-deps
!python src/download_data.py
!python -m pytest tests -q
!python src/eda.py                                   # Bước 1-2
!python src/runner.py --models dif deepsad devnet feawad --datasets cardio --seeds 42   # smoke test TRƯỚC
!python src/runner.py                                # 1.908 lượt; ngắt thì chạy lại, lượt ok được bỏ qua
!python src/runner.py --full-train --scenario A --datasets skin fraud                    # ablation
!python src/merge_results.py
!python src/analyze.py
!python src/xai.py                                   # cần các mô hình seed=42 đã lưu bởi runner
!python src/ext_calibration_decision.py              # phần mở rộng
```
Đường dẫn dữ liệu: `data/` (đổi trong `src/config.py`). Lọc lượt chạy bằng `--models --datasets --seeds --scenario`.
Nếu đổi mã hoặc cấu hình, xóa `results_raw/` (gồm `ext_cache/`) trước khi chạy lại.

## Thiết kế pipeline
Nạp .npz → kiểm tra NaN/nhãn → chia 70/30 phân tầng → (skin/fraud: mẫu con Train cố định) → scaler fit trên Train
→ (C: thêm cột N(0,1)) → tạo nhãn quan sát (B: hoán đổi) → tách val 80/20 → fit → ngưỡng → đánh giá trên Test.

| Kịch bản | Mục đích |
|---|---|
| A | Hiệu năng theo ngân sách nhãn 0/1/5/10% (RQ2) |
| B | Độ bền trước nhiễu nhãn (RQ3) |
| C | Độ bền trước đặc trưng không liên quan (RQ3) |
| D | Xếp hạng theo nhóm dữ liệu so với xếp hạng gộp (RQ1) |
| XAI | ECOD so với TreeSHAP (RQ4) |

## Data dictionary và rò rỉ
Mỗi bộ gồm `X` (N×d, số, đặt tên `f0..f{d-1}`) và `y` (0/1). File .npz **không có tên cột**. Chi tiết: `data_dictionary.csv`, `data_audit.csv` (ở thư mục gốc).

| Rủi ro phát hiện | Số liệu | Xử lý |
|---|---|---|
| Dòng trùng giữa Train và Test | skin 84,9% dòng Test đã có trong Train; breastw 38,0%; thyroid 4,4%; fraud 4,1% | Giữ nguyên theo N đã khóa; **phải nêu trong hạn chế**. Điểm skin của mô hình cây bị lạc quan |
| musk quá dễ tách | 23 cột có AUC đơn biến ≥ 0,998 | Nêu khi diễn giải; không dùng kết quả musk làm bằng chứng mạnh |
| thyroid | f1, f5 AUC đơn biến > 0,99 | Rà soát nguồn gốc đặc trưng |
| skin mâu thuẫn nhãn | 11 trường hợp cùng X khác y | Giữ nguyên, ghi nhận |
| Nhãn mục tiêu `y` | — | Không nằm trong X |
| PyOD ECOD chấm điểm phụ thuộc lô Test | xác nhận bằng thử nghiệm | Dùng `InductiveECOD` (chỉ ECDF Train), cả trong xgbod |

## Quyết định cài đặt (nhóm cần duyệt)
1. Mẫu con skin/fraud: **50.000** (`SUBSAMPLE_SIZE`).
2. Số nhãn = `max(2, ceil(...))` theo Quy định chung. `ceil` có khử sai số float.
3. Val chỉ tách khi `n_labeled ≥ 5`; mô hình có nhãn fit trên 80%. Dưới 5: fit toàn Train, ngưỡng theo tỷ lệ nhãn quan sát.
4. Không tinh chỉnh siêu tham số (dùng cấu hình cố định trong `src/models.py`).
5. Ngưỡng F1 của unsupervised dùng tỷ lệ bất thường thật của Train (giả định biết trước).
6. Tên file raw có thêm γ, ρ, r, is_subsampled: mẫu tên trong Quy định chung sẽ làm các mức ghi đè nhau.
7. Precision@K tính kỳ vọng khi điểm hòa.

## Chỗ lệch giữa yêu cầu nghiên cứu và Quy định chung
Code theo **Quy định chung** (khớp tên đề tài và bản báo cáo). Các mục của bản yêu cầu còn lại:

| Mục | Xử lý |
|---|---|
| Random vs Temporal Split | **Không làm được**: ADBench .npz không có cột thời gian (fraud đã bỏ `Time`). Không suy thứ tự dòng thành thời gian |
| Data drift (PSI, JSD) | Không làm: không có giai đoạn thời gian. So hai tập chia ngẫu nhiên không đo được drift |
| Calibration, Approve/Review/Reject | Làm ở `ext_calibration_decision.py` (fraud, đủ nhãn, tách riêng khỏi CSV 18 cột) |
| LightGBM | Chỉ có trong phần mở rộng (không thuộc 13 mô hình đã khóa) |
| Chi phí nghiệp vụ | Không đặt số tiền; chỉ phân tích độ nhạy theo mục tiêu recall/precision giả định |

Muốn làm Temporal Split/drift cần nguồn gốc có cột `Time` (bộ creditcard của ULB); đó là phiên bản dữ liệu khác, nhóm phải quyết định.

Phiên bản dữ liệu: ADBench commit `3dac8221081e190f157d78e93bfa8867f90d0965`, thư mục `Classical`; SHA-256 trong `data_audit.csv`.

## Cần sửa trong bản báo cáo
- Mục 3.3 và Phụ lục A ghi 1 nhãn (musk, thyroid, satimage-2 ở 1%), trái công thức `max(2, …)`; code cho 2.
- Tên đặc trưng cardio/breastw không có trong .npz: phải đối chiếu thứ tự cột với nguồn gốc trước khi diễn giải y khoa.
- Mốc 24 ngày trong Quy định chung khác "6–7 tuần" của yêu cầu.

## Giới hạn và vấn đề chưa giải quyết
- 4 mô hình torch chưa được chạy, API DeepOD/PyOD DIF cần smoke test; epochs=50 là giả định.
- `timeout` dùng SIGALRM (Linux); có thể chậm ngắt khi đang ở mã C.
- Trùng lặp Train/Test nêu trên; chỉ 3 seed; mỗi nhóm D chỉ 3–4 bộ.
- Calibration chỉ trên fraud; isotonic với ít mẫu dương dễ quá khớp.
- LightGBM trong phần mở rộng: cấu hình `scale_pos_weight` được bổ sung chọn-trên-val sau khi thấy bản đầu lỗi trên Test.
- Sửa `SUBSAMPLE_SIZE` làm thay đổi toàn bộ kết quả skin/fraud.
