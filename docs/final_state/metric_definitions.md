# Định nghĩa metric cuối

| Metric | Đo lường và hướng tốt | Vì sao hữu ích với thin wrinkles | Chính sách/caveat |
|---|---|---|---|
| Dice ↑ |2TP/(2TP+FP+FN), foreground overlap | Nhạy với thiếu/dư các nét mảnh | Global confusion theo từng run; không trộn với mean per-image Dice |
| IoU ↑ |TP/(TP+FP+FN), foreground intersection/union | Phạt mismatch extent rõ | Không thay thế bằng pixel accuracy/background score |
| mIoU ↑ |(IoU background +IoU wrinkle)/2 | Cho cả hai class trong common evaluator | Phải đọc cùng foreground Dice/IoU khi background chiếm đa số |
| Precision ↑ |TP/(TP+FP) | Phản ánh foreground thừa/false positives | Không diễn giải một mình; trade-off với recall |
| Recall ↑ |TP/(TP+FN) | Phản ánh nét GT bị bỏ sót | Extent/thickness quá rộng có thể tăng recall nhưng hạ precision |
| HD95 ↓ |Max của hai directed95th-percentile Euclidean surface distances | Nhạy với vị trí/nhánh xa, bổ sung overlap | Pixel units, macro per-image; empty policies ảnh hưởng mạnh; không chứng minh anatomy tốt hơn |
| Boundary F1 ↑ |F1 của surface precision/recall trong tolerance | Đánh giá localization của đường biên/nét mảnh |BF1@1/@2/@4; primary@2 đã khóa; không đổi tolerance sau test |

## Aggregation và empty masks

Common evaluator dùng surface từ foreground trừ4-neighbour erosion, với outside-image background. Dice/IoU/P/R được tính từ confusion counts toàn dataset trong từng run. HD95/BF1 là mean per image. Summary đa seed là mean và sample SD(ddof1) của metric từng run, không pool TP/FP/FN giữa seed.

Trong common binary evaluator, both-empty có Dice/IoU/P/R/BF1=1 và HD95=0; one-empty có Dice/IoU/P/R/BF1=0 và HD95 bằng đường chéo grid. Với512 grid, penalty HD95 đã lưu xấp xỉ 722,66 px. Không loại empty cases. Một chuyển trạng thái empty/nonempty có thể làm mean HD95 thuận lợi mà không tạo segmentation hữu ích; đây là lý do phải giữ các sensitivity notes của ablation.

MAE trong bảng morphometry chỉ là descriptor error theo đơn vị pixel/fraction tương ứng; không phải clinical MAE. Spearman là rank association, không phải agreement. Clinical QWK/MAE: NOT AVAILABLE vì thiếu expert clinical ground truth. Không invent CI hoặc significance từn=3.

Evaluator implementation không bị sửa:`src/evaluation/benchmark_metrics.py`; các chính sách lịch sử1024 phải giữ đúng scope artifact của chúng.
