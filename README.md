# Traffic Vision

Thư mục gọn của ứng dụng nhận diện mũ bảo hiểm đang chạy. Giao diện chỉ liệt kê 474 ảnh trong bộ dữ liệu chính. Các ảnh và video cũ không dùng cho bản này đã được bỏ khỏi thư mục.

## Cấu trúc

- `web_test/`: giao diện và máy chủ API cục bộ.
- `helmet_traffic/`: thuật toán, pipeline, mô hình `models/best.pt` và lệnh huấn luyện.
- `helmet_traffic/datasets/traffic_yolo_diverse474_20261213/`: ảnh và nhãn YOLO, gồm 474 ảnh train, 117 ảnh val và 78 ảnh test. Giao diện chỉ hiện 474 ảnh train.
- `chay_thu/input/`: ảnh và video mẫu cho hai nút thử nhanh.
- `du_lieu_dau_vao/`: nơi có thể đặt ảnh hoặc video riêng.

## Chạy trong VS Code

Mở chính thư mục này bằng VS Code. Trên Windows, chạy `CHAY_TRAFFIC_VISION.bat`. Lần đầu cần Python 3.12 và kết nối mạng để cài các thư viện. Khi máy chủ sẵn sàng, mở `http://127.0.0.1:8765/`.

Hoặc chạy thủ công:

```powershell
cd helmet_traffic
.\CAI_DAT.bat
cd ..\web_test
.\CHAY_TRANG_THU.bat
```

## Huấn luyện lại

Từ thư mục `helmet_traffic`, chạy:

```powershell
.venv\Scripts\python.exe train.py --epochs 17 --device cpu
```

Lệnh này tạo checkpoint mới trong `helmet_traffic/training/`; mô hình đang chạy không bị thay thế nếu không thêm `--promote`. Ảnh có sẵn trong tập dữ liệu không đồng nghĩa với nhãn đã được kiểm duyệt hoàn toàn. Hãy đối chiếu các dự đoán trên ảnh riêng trước khi sử dụng kết quả.
