# Ứng dụng phát hiện khuyết tật bề mặt thép

Ứng dụng web Streamlit chạy trên máy cá nhân. Người dùng tải ảnh bề mặt thép lên, ứng dụng tô màu vùng lỗi theo 4 lớp
(Class 1 đỏ, Class 2 vàng, Class 3 xanh lá, Class 4 xanh dương) và thống kê diện tích, số vùng lỗi.

## 1. Cài đặt

```bash
pip install -r requirements.txt
```

## 2. Chép mô hình vào thư mục `models/`

Sau khi chạy notebook trên Kaggle, tải các file sau ở tab Output về và chép vào `models/`:

| Mô hình | File cần chép |
|---|---|
| MAIN | `model_MAIN_torchscript.pt` + `model_MAIN_config.json` |
| B1 | `model_B1_torchscript.pt` + `model_B1_config.json` |
| B2 | `model_B2.pt` (notebook SegFormer cũ chỉ xuất file này, ứng dụng tự dựng lại kiến trúc bằng `segformer_b0.py`) |

File `_config.json` không bắt buộc, nhưng có nó thì ứng dụng hiển thị được tên mô hình, mIoU test và độ trễ.
Với MAIN, B1 phải dùng bản `_torchscript.pt`. File `model_MAIN.pt` chỉ chứa trọng số nên không nạp được nếu thiếu code kiến trúc.

## 3. Chạy ứng dụng

Nhấp đúp `chay_app.bat`, hoặc gõ lệnh:

```bash
streamlit run app.py
```

Trình duyệt sẽ mở địa chỉ http://localhost:8501.

## 4. Các chức năng

- **Phân đoạn:** chọn mô hình, tải ảnh hoặc chọn ảnh mẫu, bật TTA nếu cần, chỉnh độ đậm lớp màu.
  Kết quả gồm ảnh gốc, ảnh tô màu vùng lỗi, kết luận có hay không có lỗi, số lớp, số vùng, tổng diện tích lỗi,
  thời gian xử lý và bảng thống kê theo lớp. Có nút tải ảnh kết quả (PNG) và kết quả (JSON).
- **So sánh các mô hình:** chạy mọi mô hình trong `models/` trên cùng một ảnh, xếp kết quả theo hàng để so sánh.
- **Dòng lệnh:** `python predict.py --model models/model_MAIN_torchscript.pt --image anh.jpg [--tta]`.

## 5. Ảnh mẫu

Thư mục `samples/` có 8 ảnh của bộ dữ liệu Severstal. Các ảnh này được cắt lại từ hình kết quả trong notebook nên độ nét
thấp hơn ảnh gốc 1600×256. Khi chụp hình cho báo cáo, nên dùng ảnh gốc trong `train_images/` của bộ dữ liệu trên Kaggle.
