# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO, giữ cố định cho `baseline`, `round0`, `round1` và `round2` cùng cấu hình chuẩn: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): **30 ảnh** thuộc 3 đoạn ghi `R04` (10 ảnh), `R05` (10 ảnh) và `R06` (10 ảnh), trong đó có 4 ảnh không có vật đạt ngưỡng (0 box). Tổng cộng **102 box**: `car`: **77**, `truck`: **12**, `pedestrian`: **13**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy lệnh `python tools/al.py init --seed 42` và giữ nguyên danh sách 20 ảnh gợi ý trong `selections/round0.txt` (không chỉnh tay). Danh sách trải đều trên toàn bộ 7 đoạn ghi của `pool` (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và đảm bảo các ảnh cùng đoạn cách nhau tối thiểu 3 giây. Lý do: giúp tập train khởi đầu đa dạng bối cảnh đường, ánh sáng và góc camera, hạn chế trùng lặp khung hình liên tiếp. Tập `round0` có 4 ảnh 0 box và tổng 46 box (`car`: 31, `truck`: 6, `pedestrian`: 9).
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ xuyên suốt `docs/GUIDELINE.md` cho cả bộ test và 3 vòng train, đồng thời giữ nhất quán ở các tình huống ranh giới: bỏ qua hoàn toàn rơ-moóc khung lưới kể cả khi chắn lớn ở giữa khung hình (`d19_246.jpg`, `d19_230.jpg`); gán `car` cho xe bán tải thùng chuẩn (`d19_084.jpg`) và chỉ gán `truck` cho xe bán tải lắp khung/thùng chuyên dụng cao (`d19_037.jpg`); bỏ qua người đang ngồi trên xe đạp (`d19_253.jpg`) và xe buýt/shuttle (`d19_084.jpg`); các vật sát ngưỡng chiều cao 16 px bị mờ hoặc che gần hết không nhận rõ lớp thì bỏ.

## 2. Kết quả từng phase

Bảng số liệu từ `results/summary.md` sau khi chạy `python tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.589 | 0.786 | 0.755 | 0.770 | 0.849 | 0.430 | 0.487 |
| round0 | 20 | 0.441 | 0.778 | 0.618 | 0.689 | 0.785 | 0.127 | 0.411 |
| round1 | 35 | 0.551 | 0.792 | 0.784 | 0.788 | 0.852 | 0.408 | 0.394 |
| round2 | 50 | 0.563 | 0.808 | 0.784 | 0.796 | 0.889 | 0.344 | 0.457 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 5 / 3 / 14 / 6 | `d19_246.jpg` (`uncertainty = 0.9304`, 7 box ở `conf >= 0.05`): chính giữa khung hình có rơ-moóc khung lưới màu tối chắn trước mặt che khuất xe kéo, phía sau bên trái có xe tải thùng trắng bị sedan che một phần cùng nhiều xe nhỏ ở xa và xe bị cắt ở mép trái khiến độ tin cậy các box dao động quanh 0,5. |
| round2 | 15 / 15 | 44 / 0 / 1 / 7 / 2 | `d19_230.jpg` (`uncertainty = 0.8858`, 6 box ở `conf >= 0.05`): có rơ-moóc tối màu đi giữa đường dưới bóng cây loang lổ (pre-label dự đoán nhầm thành `car` và đã phải xóa), bên phải là xe bán tải đỗ sâu trong bóng râm còn bên trái là người đi bộ ngược sáng. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Trên tổng thể, `mAP50` giảm sâu ở `round0` (`0.589 -> 0.441`, `-0.148`) khi mới fine-tune bằng 20 ảnh (46 box), sau đó hồi phục đều qua hai vòng active learning lên `0.551` (`round1`, `+0.110`) và `0.563` (`round2`, `+0.122` so với `round0`), vẫn thấp hơn `baseline` COCO `0.026`.
  - Tuy nhiên, ở ngưỡng vận hành `conf >= 0.25`, `round2` đã **vượt baseline** ở cả 3 chỉ số tổng thể: Precision (`0.808` vs `0.786`), Recall (`0.784` vs `0.755`) và F1 (`0.796` vs `0.770`).
  - Chi tiết theo lớp (`baseline` -> `round2`, trên bộ test gồm 77 `car`, 12 `truck`, 13 `pedestrian`):
    - `car`: AP50 tăng `0.849 -> 0.889` (`+0.040`), TP tăng `65 -> 69`, FN giảm `12 -> 8`, Recall tăng `0.844 -> 0.896`, F1 tăng `0.855 -> 0.868`.
    - `pedestrian`: AP50 giảm nhẹ `0.487 -> 0.457` (`-0.030`, dù đã cải thiện từ `0.411` ở `round0` và `0.394` ở `round1`), nhưng TP tăng `6 -> 7`, FN giảm `7 -> 6`, F1 tăng `0.571 -> 0.583`.
    - `truck`: AP50 giảm `0.430 -> 0.344` (`-0.086`, sau khi tăng mạnh từ `0.127` ở `round0` lên `0.408` ở `round1` rồi giảm lại ở `round2`), TP giảm `6 -> 4`, FN tăng `6 -> 8`, dù FP giảm mạnh `9 -> 2` giúp Precision tăng `0.400 -> 0.667`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất là `car`** (`AP50: 0.785 -> 0.889` qua các vòng và vượt baseline `+0.040`). Nguyên nhân là trong tổng 50 ảnh train (171 box), `car` chiếm áp đảo với **138 box** (80,7%), xuất hiện ở nhiều góc độ, khoảng cách và điều kiện ánh sáng, giúp đầu phát hiện thích nghi tốt với quy ước gán nhãn của bài (bao gồm cả xe bán tải).
  - **Kém nhất là `truck`** (`AP50 = 0.344`, `Recall = 0.333`, `FN = 8/12`). Nguyên nhân chính là thiếu dữ liệu nghiêm trọng: cả 50 ảnh train chỉ có vỏn vẹn **13 box `truck`** (`round0`: 6, `round1`: 4, `round2`: 3), trong khi hình dáng xe tải trong tập test rất đa dạng (xe đầu kéo, box truck, van thân kín, xe bán tải lắp khung chuyên dụng) và dễ bị model phân loại nhầm sang lớp chiếm đa số `car`. Lớp `pedestrian` cũng gặp hạn chế tương tự về số lượng mẫu train (chỉ có **20 box** trong 50 ảnh).
- **Lỗi theo ID ảnh (đối chiếu từ `results/round2/test_predictions.csv` và `results/round2/preview.jpg`):**
  - **Ví dụ bỏ sót (FN) — `d19_084.jpg`:** Model bỏ sót 2 `pedestrian` đứng gần nhau ở phía xa bên phải (cạnh xe van trắng), kích thước box lần lượt cao `19 px` (`400, 139, 405, 158`) và `18 px` (`407, 138, 412, 156`), bề ngang chỉ khoảng `5 px`. *Giả thuyết:* hai người này có kích thước rất nhỏ (ngay sát ngưỡng 16 px), thân hẹp, đứng trong vùng bóng râm tối tương phản thấp và bị phần đầu chiếc xe con màu bạc phía trước che khuất một phần. Ngoài ra ở `d19_037.jpg`, model còn bỏ sót 1 `truck` lớn chạy ngang giữa đường (`157, 124, 404, 211`, cao `87 px`) do trong 13 box `truck` của tập train thiếu mẫu góc nhìn ngang thân của xe bán tải lắp khung chuyên dụng kéo rơ-moóc.
  - **Ví dụ nhận nhầm (FP) — `d19_253.jpg`:** Hiển thị rõ ở góc dưới bên phải `results/round2/preview.jpg`, model dự đoán `pedestrian` với `conf = 0.5994` tại `(440.6, 121.6, 466.1, 186.4)` lên một người đang ngồi đạp xe đạp ở mép phải. *Giả thuyết:* trọng số COCO ban đầu gán mọi người (kể cả người đi xe đạp) vào lớp `person`, trong khi 50 ảnh train có rất ít ví dụ âm tính dạng người đạp xe để model học loại bỏ theo đúng `GUIDELINE.md`. Một ví dụ nhận nhầm khác là ở `d19_084.jpg`, model dự đoán nhầm chiếc xe bán tải màu đen (`130.6, 123.3, 224.9, 208.9`) thành `truck` (`conf = 0.4009`) dù nhãn test là `car`, xuất phát từ xung đột ranh giới định nghĩa pickup giữa COCO và guideline.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở `round0`, việc chọn đều theo đoạn ghi cho ra 4/20 ảnh không có vật nào (0 box) và mật độ trung bình chỉ `2.30` box/ảnh (46 box / 20 ảnh).
  - Ở `round1` và `round2`, cơ chế chọn theo độ bất định chọn ra **0 ảnh trống**, mật độ vật thể cao hơn rõ rệt (`4.87` box/ảnh ở `round1` và `3.47` box/ảnh ở `round2`), tập trung nhiều hơn vào các đoạn giao thông phức tạp (`R07`, `R08`, `R01`, `R03`) với các ca khó thực sự như rơ-moóc che khuất, xe đỗ nối đuôi trong bóng cây, ngược sáng và ranh giới `car`/`truck`. Đồng thời số chỉnh sửa cần làm trên pre-label giảm rõ từ `round1` (5 chỉnh, 3 đổi lớp, 14 thêm, 6 xóa) sang `round2` (0 chỉnh, 1 đổi lớp, 7 thêm, 2 xóa), cho thấy pre-label ngày càng sát guideline hơn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Kích thước mẫu test rất nhỏ, đặc biệt ở các lớp thiểu số (`truck` chỉ có 12 box và `pedestrian` chỉ có 13 box): chỉ cần 1 đến 2 box đổi trạng thái TP/FP/FN là AP50 của lớp đó có thể dao động mạnh 5–10 điểm phần trăm, khiến chênh lệch nhỏ giữa các vòng (như biến động AP50 `truck` từ `0.408` xuống `0.344`) chưa đủ ý nghĩa thống kê để kết luận chắc chắn model tốt hơn hay kém đi.
  - Ba đoạn ghi (`R04`, `R05`, `R06`) đều thuộc bối cảnh đường phố ban ngày tương đối tương đồng, nên điểm trên bộ test này chưa phản ánh khả năng khái quát sang các điều kiện khác như ban đêm, trời mưa, đường cao tốc hay mật độ người đi bộ dày đặc.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau **vòng 2 (`round2`, 50 ảnh train)** vì đã hoàn thành đủ 2 vòng active learning theo yêu cầu bài lab và đảm bảo quỹ thời gian để phân tích kỹ kết quả, viết báo cáo và kiểm tra bài nộp (`al.py check`).
  - Nếu có thêm hai giờ, tôi sẽ: (1) soát và gán tiếp 15 ảnh trong `selections/round3.txt` để chạy vòng 3; (2) áp dụng chiến lược chọn có ưu tiên lớp thiểu số (class-balanced active learning) nhằm bổ sung thêm mẫu `truck` và `pedestrian`, kèm các mẫu âm tính khó (người đi xe đạp, rơ-moóc, xe buýt, pickup) để giảm FP và nâng Recall của `truck`/`pedestrian`; (3) mở rộng bộ test độc lập nhiều đoạn ghi hơn và thử nghiệm riêng (ngoài cấu hình so sánh chuẩn) với `yolo26s.pt` hoặc mở khóa thêm lớp backbone khi lượng nhãn đã đủ lớn.
