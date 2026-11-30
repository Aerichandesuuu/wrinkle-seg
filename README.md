# Nhận diện nếp nhăn khuôn mặt bằng học sâu

> **Đề tài thực tập tốt nghiệp — Khoa học dữ liệu**  
> Xây dựng mô hình học sâu nhận diện vùng nếp nhăn trên ảnh khuôn mặt, phân tích một số đặc trưng hình thái và minh họa kết quả qua giao diện tiếng Việt.

**Repository:** [Aerichandesuuu/wrinkle-seg](https://github.com/Aerichandesuuu/wrinkle-seg)

**Lưu ý trước khi sử dụng:** Repository cung cấp mã nguồn, cấu hình, tài liệu và một phần kết quả nghiên cứu; **không kèm dữ liệu ảnh, trọng số mô hình hoặc tập tham chiếu WBAL**. Vì vậy, chỉ tải mã nguồn về **chưa đủ để chạy chức năng phân tích ảnh**. Người sử dụng cần chuẩn bị đúng các tài sản bên ngoài được mô tả bên dưới, đồng thời tuân thủ quyền sử dụng của từng thành phần.

## 1. Đề tài này làm gì?

Mục tiêu chính là **phân đoạn ngữ nghĩa nếp nhăn** (*semantic segmentation*): với mỗi điểm ảnh trên khuôn mặt, mô hình xác định điểm đó thuộc **vùng nếp nhăn** hay **vùng nền**. Kết quả là một *mask nhị phân* (ảnh chỉ thể hiện hai lớp) cho biết vị trí và phạm vi vùng nếp nhăn được dự đoán.

Từ mask này, ứng dụng tiếp tục:

- Hiển thị vùng nếp nhăn và ảnh chồng lớp (*overlay*) để dễ quan sát.
- Tính các đặc trưng hình thái như **diện tích**, **mật độ nếp nhăn** và **chiều dài khung xương** (*skeleton*: biểu diễn đường trung tâm của các vùng nếp nhăn).
- Hiển thị kết quả phân tích ở một số vùng khuôn mặt để hỗ trợ diễn giải.
- Tính **WBAL** — mức nếp nhăn **tương đối** so với tập tham chiếu cố định của đề tài.
- Cho phép xem và xuất các tệp kết quả thông qua giao diện **Streamlit bằng tiếng Việt**.

### WBAL có ý nghĩa gì?

**WBAL (*Relative Wrinkle-Based Aging Level*)** là chỉ số thăm dò do đề tài xây dựng. Hệ thống so sánh **mật độ nếp nhăn** và **chiều dài skeleton** của ảnh đang phân tích với **100 kết quả dự đoán tham chiếu đã được cố định**. Mỗi đặc trưng được chuyển thành thứ hạng phần trăm; trung bình của hai thứ hạng được chia thành **bốn mức từ 0 đến 3**.

**WBAL không phải tuổi da, tuổi sinh học, tuổi theo năm sinh, kết quả chẩn đoán da liễu hay thang đo lão hóa đã được kiểm chứng lâm sàng.** Mức cao hơn chỉ biểu thị vị trí tương đối cao hơn trong phân phối tham chiếu của đề tài.

## 2. Quy trình hoạt động

```text
Ảnh khuôn mặt
    ↓
Chuẩn hóa kích thước và vùng khuôn mặt
    ↓
U-Net dự đoán mặt nạ nếp nhăn
    ↓
Tính diện tích, mật độ, chiều dài skeleton và phân tích theo vùng
    ↓
So sánh hai đặc trưng với tập tham chiếu để tính WBAL
    ↓
Hiển thị và xuất kết quả trên giao diện Streamlit
```

Ứng dụng sử dụng **U-Net với đầu vào RGB 1024 × 1024** và trọng số đã chọn từ giai đoạn thực nghiệm hàm mất mát. Các mô hình khác và các thử nghiệm bổ sung được dùng để **nghiên cứu, so sánh**, không phải những chế độ phân tích riêng trong giao diện.

Đọc thêm: [Quy trình xử lý chính](docs/CORE_PIPELINE.md) · [Hướng dẫn giao diện](docs/GUI_V1.md).

## 3. Dữ liệu và kết quả nghiên cứu chính

### 3.1. Dữ liệu

Đề tài sử dụng **1.000 ảnh có nhãn nếp nhăn thủ công** thuộc tập con giám sát FFHQ-Wrinkle. Phép chia dữ liệu cố định ở **mức ảnh**:

| Tập dữ liệu | Số ảnh | Mục đích |
|---|---:|---|
| Huấn luyện (*train*) | 800 | Học tham số mô hình |
| Kiểm định (*validation*) | 100 | Lựa chọn cấu hình và trọng số phù hợp |
| Kiểm thử (*test*) | 100 | Báo cáo kết quả trên tập kiểm thử cố định |

Phép chia sử dụng **seed 42**. Các tập không trùng ID ảnh, nhưng **chưa xác minh được tính tách biệt theo từng người**. Tập test cũng đã được sử dụng lại trong nhiều giai đoạn nghiên cứu, nên kết quả cần được hiểu trong phạm vi này.

### 3.2. Mô hình U-Net cho ứng dụng

Mô hình U-Net ban đầu được dùng làm mốc đối chiếu. Sau khi khảo sát các hàm mất mát, cấu hình **Weighted Cross Entropy + Dice** được lựa chọn dựa trên kết quả ở tập validation.

| Cấu hình | Hàm mất mát | Dice trên tập test |
|---|---|---:|
| U-Net cơ sở (Phase 3) | CE + Dice | 0,5991 |
| U-Net ứng dụng (Phase 5, epoch 16) | Weighted CE + Dice | **0,6187** |

**Dice** là chỉ số đánh giá mức độ trùng khớp giữa vùng nếp nhăn dự đoán và nhãn tham chiếu; càng gần 1 càng tốt. Các giá trị trên thuộc **quy trình RGB 1024 × 1024** và được làm tròn để dễ đọc; dữ liệu chi tiết được giữ trong [thư mục kết quả](results/README.md).

### 3.3. So sánh năm kiến trúc

Một nhóm thực nghiệm **riêng biệt ở kích thước RGB 512 × 512** khảo sát năm kiến trúc:

| Kiến trúc | Vai trò trong nghiên cứu |
|---|---|
| U-Net | Mô hình cơ sở và ứng viên so sánh |
| Attention U-Net | Khảo sát cơ chế chú ý |
| DeepLabV3+ | Khảo sát cách tổng hợp đặc trưng đa tỷ lệ |
| SegFormer-B2 | Khảo sát kiến trúc Transformer phân cấp |
| Swin-UNet | Khảo sát Transformer dạng chữ U |

Theo quy tắc lựa chọn bằng **Dice trên tập validation**, U-Net được chọn để so sánh tiếp qua nhiều seed. Tuy nhiên, **SegFormer-B2 có kết quả thuận lợi hơn ở một số chỉ số về biên và Recall**. Trong bảng kết quả seed 42, Swin-UNet có BF1@2 cao nhất. Không có cơ sở để kết luận một kiến trúc luôn tốt hơn mọi kiến trúc khác.

**Không so sánh trực tiếp Dice RGB512 với Dice RGB1024 như thể chỉ có kiến trúc thay đổi:** các thực nghiệm còn khác nhau về cách khởi tạo, chuẩn hóa dữ liệu và một số thiết lập huấn luyện.

### 3.4. Những thử nghiệm bổ sung

| Thử nghiệm | Kết luận trong phạm vi đã thử |
|---|---|
| **Boundary Loss** — bổ sung thông tin về khoảng cách tới biên | Kết quả hỗn hợp; việc xác minh tính toàn vẹn thực nghiệm còn hạn chế |
| **Haar Wavelet** — bổ sung đặc trưng tần số vào ảnh RGB | Kết quả hỗn hợp; **không lựa chọn tích hợp** |
| **Landmark** — chuẩn hóa hình học khuôn mặt | Triển khai được nhưng **không cải thiện chất lượng phân đoạn** |
| **YOLOv8x-Seg** | Chỉ kiểm tra khả năng chuẩn bị nhãn; **không huấn luyện đầy đủ** vì chuyển đổi nhãn chưa đạt ngưỡng bảo toàn yêu cầu |

Đây là những kết quả cần báo cáo trung thực, **không phải các tính năng bổ sung của giao diện**. Xem số liệu và giới hạn chi tiết tại [Tổng hợp kết quả](results/README.md).

## 4. Trong repository có gì?

```text
app.py                    Điểm khởi chạy giao diện Streamlit
ui/                       Kiểm tra ảnh tải lên và quản lý kết quả cục bộ
src/inference/            Ghép các bước suy luận của ứng dụng
src/models/               Định nghĩa U-Net và hàm mất mát
src/data/                 Công cụ đọc và tổ chức dữ liệu
src/preprocessing/        Chuẩn bị ảnh và kết nối bộ phân vùng khuôn mặt
src/morphometry/          Đo diện tích, mật độ, skeleton và phân tích vùng
src/aging/                Quy tắc tính WBAL tương đối
src/evaluation/           Định nghĩa các chỉ số đánh giá
src/config/, src/utils/   Cấu hình, kiểm tra tệp và tiện ích
scripts/                  Các lệnh kiểm tra tài sản, chạy thử và chuẩn bị dữ liệu
configs/                  Cấu hình ứng dụng và phương pháp thực nghiệm
tests/                    Các bài kiểm tra phần mềm không cần dữ liệu thật
docs/                     Tài liệu kỹ thuật và hướng dẫn
results/                  Bảng kết quả và bằng chứng nghiên cứu đã chọn lọc
data/, checkpoints/       Hướng dẫn chuẩn bị; không chứa dữ liệu/trọng số
third_party/              Thông báo giấy phép; mã parser cung cấp riêng
```

**Phạm vi công khai là mã nguồn để xem xét, học tập và cấu hình ứng dụng.** Repository không cung cấp sẵn một quy trình huấn luyện lại toàn bộ năm mô hình trên máy bất kỳ. Những cấu hình và kết quả được giữ lại nhằm phục vụ đối chiếu nghiên cứu, không đồng nghĩa mọi thực nghiệm đều có thể chạy lại chỉ bằng một lệnh.

## 5. Hướng dẫn cài đặt và chạy thử

### 5.1. Môi trường đã được kiểm tra

Ứng dụng từng được kiểm tra trong môi trường:

- **Windows**;
- **Python 3.10.20**;
- **PyTorch 2.5.1** và **torchvision 0.20.1**;
- **CUDA 12.1**, với NVIDIA RTX 4050 Laptop GPU (6 GB).

Đây là **cấu hình đã được ghi nhận**, không có nghĩa phải dùng đúng mẫu GPU này. Việc cài đặt mới hoàn toàn, suy luận bằng CPU, chạy trên Linux/macOS hoặc tương thích với mọi GPU **chưa được xác minh**. Tham khảo [môi trường](docs/environment.md) và [phạm vi kiểm thử](docs/runtime_validation.md).

### 5.2. Tải mã nguồn

Mở **PowerShell** trên Windows:

```powershell
git clone https://github.com/Aerichandesuuu/wrinkle-seg.git
cd wrinkle-seg
```

Repository cần truy cập được bằng tài khoản có quyền xem (nếu đang ở chế độ riêng tư).

### 5.3. Tạo môi trường Python

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Các lệnh trên dành cho cấu hình Windows/CUDA được ghi nhận; **chưa được xác nhận bằng một lượt cài đặt sạch từ đầu**. Nếu PowerShell chặn kích hoạt môi trường ảo, có thể dùng trực tiếp `.venv\Scripts\python.exe` để chạy các lệnh Python.

`requirements.txt` chứa các phụ thuộc chính của ứng dụng; `requirements-gui.txt` là tệp tương thích. Các tệp `requirements-benchmark.txt` và `requirements-yolo.txt` phục vụ nghiên cứu bổ sung, không cần cho việc dùng giao diện thông thường.

### 5.4. Chuẩn bị những tệp bắt buộc

**Đây là bước quan trọng nhất.** Các tài sản sau **không được đính kèm trong repository**:

| Thành phần | Dùng để làm gì? | Biến cấu hình |
|---|---|---|
| Checkpoint U-Net Phase 5 | Dự đoán mặt nạ nếp nhăn | `WRINKLE_CHECKPOINT` |
| Mã nguồn và checkpoint bộ phân vùng khuôn mặt | Xác định vùng hỗ trợ khi phân tích ảnh bên ngoài | `WRINKLE_PARSER_SOURCE`, `WRINKLE_PARSER_CHECKPOINT` |
| Tập tham chiếu WBAL gồm đúng 100 hàng | Tính mức WBAL tương đối | `WRINKLE_WBAL_REFERENCE` |

Chỉ sử dụng tệp nhận được từ **nguồn có quyền cung cấp** và phù hợp phiên bản yêu cầu. Đọc [hướng dẫn tài nguyên](docs/assets.md) để biết định dạng và mã kiểm tra.

Ví dụ cấu hình trong PowerShell — **phải thay các đường dẫn minh họa bằng đường dẫn thật trên máy**:

```powershell
$env:WRINKLE_CHECKPOINT = 'D:\duong-dan-hop-le\best_model.pth'
$env:WRINKLE_PARSER_SOURCE = 'D:\duong-dan-hop-le\face-parsing-source'
$env:WRINKLE_PARSER_CHECKPOINT = 'D:\duong-dan-hop-le\79999_iter.pth'
$env:WRINKLE_WBAL_REFERENCE = 'D:\duong-dan-hop-le\wbal_reference.csv'
$env:WRINKLE_RUNTIME_ROOT = 'D:\wrinkle-local-results'

python scripts/check_assets.py --input-mode external
```

Các đường dẫn trên **chỉ là ví dụ, không trỏ đến tệp có sẵn**. Không sao chép nguyên rồi mong ứng dụng hoạt động. `.env.example` không tự động được nạp; phải thiết lập biến môi trường trước khi chạy Python. Có thể dùng `WRINKLE_ASSET_ROOT` cho một số đường dẫn mặc định theo [tài liệu](docs/assets.md).

Checkpoint ứng dụng đúng phiên bản có SHA256:

```text
b4c4e066c48547f05bf3069cf56eebc62355e5a05b3ae91b8fca6e7507b38dce
```

Tệp này có dung lượng **207.283.160 byte**, tương ứng checkpoint U-Net Phase 5 được chọn ở **epoch 16**. Không đổi mã kiểm tra để ép ứng dụng nhận trọng số khác. Bộ parser và tập tham chiếu WBAL cũng phải đúng phiên bản; không thay bằng dữ liệu ngẫu nhiên rồi coi là kết quả nghiên cứu.

### 5.5. Mở giao diện

Sau khi kiểm tra tài sản thành công:

```powershell
python -m streamlit run app.py
```

Giao diện gồm ba bước dễ theo dõi: **Chọn ảnh → Phân tích → Xem kết quả**. Hệ thống có thể hiển thị trang ban đầu mà chưa chạy mô hình, nhưng muốn xử lý ảnh thật thì cần đủ tài sản và môi trường phù hợp.

Ảnh tải lên và kết quả được lưu trong thư mục chạy cục bộ đã cấu hình, không đưa vào Git. **Không chia sẻ ảnh khuôn mặt hoặc kết quả cá nhân nếu chưa được phép.**

### 5.6. Chạy thử một ảnh bằng dòng lệnh (tùy chọn)

```powershell
python scripts/run_single_image_demo.py --input_image 'D:\anh-thu\portrait.jpg' --input_mode external --output_dir 'D:\wrinkle-local-results\lan-chay-01'
```

Thay đường dẫn ảnh và thư mục đầu ra bằng đường dẫn thật. Chọn **thư mục đầu ra mới** nằm bên trong `WRINKLE_RUNTIME_ROOT`. Chế độ `standardized` dành cho ảnh RGB 1024 × 1024 đã che nền đúng chuẩn, không tương đương với phân tích ảnh chân dung bất kỳ.

## 6. Muốn tìm hiểu hoặc tái lập nghiên cứu thì đọc ở đâu?

| Nhu cầu | Tài liệu |
|---|---|
| Hiểu toàn bộ luồng xử lý | [docs/CORE_PIPELINE.md](docs/CORE_PIPELINE.md) |
| Sử dụng giao diện | [docs/GUI_V1.md](docs/GUI_V1.md) và [RC3](docs/RC3_GUI_PRESENTATION.md) |
| Chuẩn bị các file ngoài repository | [docs/assets.md](docs/assets.md) |
| Chuẩn bị tập dữ liệu | [data/README.md](data/README.md) |
| Xem kết quả thực nghiệm | [results/README.md](results/README.md) |
| Tìm hiểu các mô hình | [docs/models.md](docs/models.md) |
| Biết phần nào đã kiểm thử | [docs/runtime_validation.md](docs/runtime_validation.md) |
| Hiểu giới hạn tái lập | [docs/reproducibility.md](docs/reproducibility.md) |

**Lưu ý về tái lập:** Repo giữ các định nghĩa mô hình, hàm mất mát, chỉ số đánh giá, cấu hình và một phần số liệu đã chốt. Tuy nhiên, các quy trình chạy dài, tệp nội bộ và tài sản phụ thuộc máy nghiên cứu không được đóng gói thành bộ huấn luyện lại đầy đủ. Không nên coi việc clone repository là tái lập toàn bộ nghiên cứu.

## 7. Giới hạn cần hiểu đúng

- **Giới hạn dữ liệu:** Chỉ sử dụng tập giám sát 1.000 ảnh; phép chia không trùng ảnh nhưng chưa xác minh tách biệt theo người; tập test đã được sử dụng lại qua các giai đoạn.
- **Giới hạn đánh giá:** Kết quả qua ba seed phản ánh biến thiên trong phạm vi đã khảo sát, không đủ để khẳng định khác biệt có ý nghĩa thống kê hoặc mô hình tốt hơn trên mọi dữ liệu.
- **Giới hạn hình ảnh đầu vào:** Tư thế, ánh sáng, chất lượng ảnh và sự khác biệt so với tập huấn luyện có thể ảnh hưởng đến dự đoán.
- **Giới hạn về biên:** Cách xử lý mặt nạ rỗng ảnh hưởng đáng kể đến HD95 và cách diễn giải những thực nghiệm Boundary/Wavelet.
- **Giới hạn WBAL:** Các phép đo hình thái và vùng quan tâm mang tính thăm dò. WBAL không được xác thực bằng đánh giá chuyên gia da liễu và không phải công cụ chẩn đoán.
- **Giới hạn triển khai:** Chỉ có bằng chứng kiểm tra trong môi trường đã ghi nhận; chưa bảo đảm cài đặt sạch hay chạy trên tất cả hệ điều hành/phần cứng.
- **Quyền sử dụng:** Mã nguồn, dữ liệu, mô hình và thành phần bên thứ ba có thể có điều kiện sử dụng khác nhau. Việc repository đã được đưa lên GitHub **không đồng nghĩa** các vấn đề giấy phép hoặc quyền phân phối đã được giải quyết. Xem [danh sách rà soát](PUBLICATION_APPROVAL.md) và [thông báo bên thứ ba](THIRD_PARTY_NOTICES.md).

## 8. Nguồn tham khảo và ghi nhận

Đề tài tham khảo các nguồn chính:

- **FFHQ-Wrinkle:** Moon, Chung và Jang, *Facial Wrinkle Segmentation for Cosmetic Dermatology: Pretraining with Texture Map-Based Weak Supervision* — [repository tham khảo](https://github.com/labhai/ffhq-wrinkle-dataset).
- **FFHQ:** Karras, Laine và Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks* — [nguồn FFHQ](https://github.com/NVlabs/ffhq-dataset).
- **Face parsing:** [zllrunning/face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch). Phiên bản mã nguồn được sử dụng có thông tin truy xuất trong [hồ sơ nguồn gốc](results/provenance/face_parser_source.json).

Các bài báo và kiến trúc liên quan khác được ghi nhận trong [tài liệu mô hình](docs/models.md). Đây là sản phẩm nghiên cứu học tập của sinh viên, không mặc nhiên đại diện cho đánh giá hay xác nhận của nhà trường.

## 9. Xử lý một số lỗi thường gặp

| Hiện tượng | Cách kiểm tra |
|---|---|
| Báo thiếu checkpoint, parser hoặc tệp WBAL | Kiểm tra các biến môi trường, đường dẫn thật và chạy lại `scripts/check_assets.py` |
| Báo sai mã SHA256 hoặc không đúng phiên bản mã parser | Dùng lại đúng tệp được cấp phép; **không tắt kiểm tra tính toàn vẹn** |
| Không chạy đúng phiên bản Python/thư viện | Kiểm tra môi trường Python 3.10.20 và [hướng dẫn cài đặt môi trường](docs/environment.md) |
| CUDA không khả dụng hoặc thiếu bộ nhớ GPU | Đối chiếu môi trường đã kiểm thử; chạy CPU chưa được xác minh; không tự ý đổi kích thước đầu vào hoặc trọng số |
| Đường dẫn xuất kết quả bị trùng hoặc không hợp lệ | Chọn thư mục mới bên trong `WRINKLE_RUNTIME_ROOT` |

---

**Tóm lại:** Repository giúp người đọc tìm hiểu một quy trình phân đoạn nếp nhăn khuôn mặt có thực nghiệm đối chiếu, phân tích hình thái và giao diện minh họa. Các kết quả cần được hiểu **đúng phạm vi dữ liệu và điều kiện kiểm thử**, đặc biệt WBAL chỉ là **mức tham chiếu tương đối**, không phải đánh giá lão hóa da mang tính y khoa.
