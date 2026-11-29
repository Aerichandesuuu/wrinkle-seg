# Giao diện phân tích ảnh — RC3_GUI_PRESENTATION

Lệnh chạy không đổi:`python -m streamlit run app.py`,sau khi người cài đặt cung cấp asset được phép theo assets.md. Ba bước:Chọn ảnh → Phân tích → Xem kết quả. Một JPG/PNG tĩnh,tối đa20MiB;ảnh thông thường là mặc định. Tùy chọn ảnh giữ chế độ đã masked RGB1024x1024,không bỏ qua yêu cầu U-Net/WBAL.

Kết quả bắt đầu bằng input/mask cân đối,WBAL tương đối và hai chỉ báo chính. Ảnh gửi tới renderer là bản sao thu nhỏ giữ tỷ lệ,tối đa400px mỗi chiều;không phóng ảnh nhỏ,không crop/stretch,không ghi lại artifact. Mask/support/bản đồ vùng dùng nearest-neighbor cho bản xem,ảnh màu dùng Lanczos. PNG tải xuống vẫn nguyên byte/độ phân giải;đường rất mảnh có thể khó thấy ở bản thu nhỏ. Preview upload tối đa320px và được dọn khỏi khung khi kết quả đã hiện để tránh lặp ảnh đầu vào.

Tỷ lệ diện tích nếp nhăn là phần pixel được dự đoán trong vùng mặt hợp lệ. Giao diện nhân density0–1 với100 chỉ để hiển thị phần trăm,ví dụ0.101015 →10,10%;không dùng chuỗi này để tính WBAL. Tổng chiều dài đường nếp nhăn lấy nguyên skeleton_length từ payload,hiển thị kiểu5.317,66px. Đây là chiều dài đồ thị đường xương trên ảnh1024,không phải mm/chiều dài thực trên da. Area là số pixel mask gốc,không phải diện tích vật lý,và nằm trong Số đo chi tiết.

WBAL MứcX/3 và label lấy đúng payload đã cố định. “Cao” chỉ cao trong bộ tham chiếu của đề tài. Chỉ số không xác định tuổi thật,tuổi sinh học hay chẩn đoán. Cách xác định mức tương đối giữ ba phân vị và bar;phân vị là vị trí tương đối,không phải xác suất,độ tin cậy,độ chính xác hay thang lâm sàng. Không đổi ngưỡng hoặc tên category nội bộ.

Các mục mở rộng giữ overlay,ảnh chuẩn hóa,support,ROI map/overlay,bảng bảy vùng và thứ hạng cũ. Trái/phải theo ảnh. Bảng vùng hiển thị phần trăm trên diện tích hợp lệ của từng vùng,có cột% rõ,không cộng chúng thành toàn mặt. Số đo chi tiết giữ JSON số gốc của toàn mặt và bảy ROI,không có diễn giải y khoa cho component/endpoint/branch/thickness. Ba download maskPNG/overlayPNG/resultJSON giữ byte gốc,không thay số bằng chuỗi định dạng.

Validator,hash guard,lock,UUID,traversal,no-overwrite,session reset và lỗi tiếng Việt từ RC2 giữ nguyên. Không trace/path riêng hay fake fallback. Runtime/asset để ngoài candidate khi kiểm tra;các cache Python đã có chỉ được miễn trừ sau audit,không phải file release. Cả hai chế độ vẫn cần U-Net/reference;ảnh thường cần thêm parser source/weights. .env.example không auto-load.

Kiểm tra RC3 dùng unit/AppTest và artifact lịch sử đã xác minh,không chạy lại model. Browser visual QA chưa thực hiện vì helper không khởi tạo được;không có screenshot/desktop/narrow viewport xác nhận. Xem RC3_GUI_PRESENTATION.md. Không sửa scientific src/,data,checkpoints hoặc frozen results.
