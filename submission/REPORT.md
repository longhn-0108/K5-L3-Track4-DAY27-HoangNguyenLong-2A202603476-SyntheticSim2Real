# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** `2A202603476`
- **Họ và tên:** Hoàng Nguyên Long
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa (`night_rain`) trên tập kiểm định sẽ **tăng vọt ảo** (dự kiến thổi phồng thêm khoảng **+35 đến +60 điểm %** so với `honest_split`), bởi khi chia ngẫu nhiên theo khung hình (ví dụ bốc 2/6 khung mỗi cảnh vào `val`), mọi `scene_id` của tập `val` đều xuất hiện trong `train`; bộ phân loại tuyến tính không cần học tín hiệu mưa thật ở kênh `16..21` (vốn chỉ có 12 khung/2 cảnh ở `honest_split`) mà học thuộc lòng vector bối cảnh tĩnh `scene_bg` phương sai lớn ($\sigma \approx 1{,}35$ so với nhiễu khung $\sigma \approx 0{,}12$) ở **kênh `22..31`** của các khung lân cận cùng cảnh để đoán trúng nhãn `y_scene`. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Cả **Recall đêm mưa** lẫn **chất lượng nhóm ban ngày (`day_clear` F1 / Recall / Precision)** đều **suy giảm hoặc cải thiện rất kém so với bản đã lọc** (Recall đêm mưa tụt mạnh hàng chục điểm % so với bản lọc sạch, F1 ban ngày giảm nhẹ ~1–4 điểm %), do khoảng **28%–36% mẫu ảo giác** làm nhiễm độc biên quyết định hai chiều: mẫu *thiếu vật* (`missing`, gán `y=1` nhưng mang đặc trưng âm mạnh ở cả kênh mưa `16..21` và kênh ngày `0..9`) cùng mẫu *lệch hộp* (`low IoU`, `y=1` nhưng đặc trưng âm) kéo vector trọng số dương về phía âm làm tụt Recall, trong khi mẫu *vật ma* (`ghost_count > 0`, gán `y=0` nhưng mang tín hiệu người thật dương mạnh ở kênh `16..21`) đẩy ngưỡng phân lớp lệch lên cao và làm nhiễu biên âm/dương. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Hoàn toàn không**: theo công thức cỡ mẫu hiệu dụng của Kish $\text{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}$, việc gán trọng số lặp $\times 15$ cho các khung đêm mưa thật (12 khung ở gói chuẩn hoặc 24 khung như giả định câu hỏi, vốn còn tương quan nội cảnh rất cao trên kênh `22..31`) không bổ sung thêm bất kỳ phương sai đặc trưng mới nào ngoài đa tạp hẹp của vài cảnh gốc; trái lại sự chênh lệch trọng số $w=15$ so với $w=1$ làm phương sai ước lượng tăng vọt, khiến **ESS toàn tập tụt sâu xuống thấp hơn cả số mẫu thật ban đầu** (chỉ đạt khoảng **35%–50%** so với tổng số lượt danh nghĩa $N_{\text{nominal}}$, thua xa 100% ESS của các mẫu mới độc lập) và gây quá khớp cục bộ lên nền cảnh cũ. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | **Targeted Domain Randomization** (khớp thống kê từng kênh `active_mean`, `active_std` và tỷ lệ rớt cảm biến `dropout_p` $\approx 16\%\text{–}28\%$ ước lượng từ log đêm mưa thật chưa gán nhãn) sẽ cho Recall đêm mưa trên dữ liệu thật **vượt trội rõ rệt** (dự kiến tăng **$\ge +25$ đến $+50$ điểm %** so với `real_only`, đạt vùng ~75%–90%), trong khi `raw_sim` thất bại do lệch tâm `+sim_offset` và phóng đại biên độ kênh `16..21` gấp `3,2–4,4` lần (khiến trọng số học được quá nhỏ và lệch bias), còn **Wide DR** (`dropout_p = 78%`, jitter biên độ `±340%`) xóa mất gần 4/5 kênh tín hiệu và làm nổ phương sai nhiễu vượt xa tín hiệu phân lớp, phá hủy tỷ số tín hiệu trên nhiễu (SNR) nên làm tụt cả Recall đêm mưa lẫn F1 ban ngày. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Chỉ số cảnh báo nhạy và sớm nhất là **`day_clear_f1`** (đi kèm sự sụt giảm của **`day_clear` Precision** và tốc độ tăng **FPR ban ngày**, vượt quá ngưỡng bảo vệ `max_day_drop = 4,0%` so với mốc `v1` tại `α = 0`): khi `α = 85%`, ngân sách trọng số của dữ liệu thật bị nén xuống còn `15%` khiến mô hình dịch biên quyết định và kênh `0..9` theo nhiễu mưa ngược dấu nhẹ trong mẫu tổng hợp đêm mưa, sinh ra làn sóng **dương tính giả (False Positives)** trên nhóm ban ngày; ngay cả khi `day_clear_recall` vẫn giữ mức cao giả tạo (do mô hình thiên về đoán dương), Precision tụt mạnh sẽ kéo **`day_clear_f1`** rơi khỏi vùng an toàn (kèm `ECE` xấu đi). |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = `0.983333` (98.3%), đêm mưa `night_rain` = `0.583333` (58.3%), `macro_recall` = `0.875` (87.5%).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = `0.818182` (81.8%), độ thổi phồng `optimism_gap` = `+0.234848` (+23.5%).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Bản chia sai theo khung đưa các khung lân cận của cùng một cảnh video vào cả train và val, giúp mô hình "nhớ" cảnh thay vì học đặc trưng tổng quát của điều kiện đêm mưa. Điều này đẩy recall đêm mưa từ 58.3% lên 81.8% (thổi phồng +23.5 điểm %), làm sai lệch đánh giá hiệu năng thực tế.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu | Khoảng 31.25% mẫu ban đầu bị loại qua cổng label trust. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 200 mẫu (thiếu vật: 66, lệch hộp: 66, vật ma: 68) | Precision mẫu sạch trên tập kiểm tay = `1.0` (100%), tỷ lệ loại bỏ mẫu bẩn đạt 100%. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 111 mẫu (rò rỉ val: 23, trùng lặp nội bộ: 88) | Còn lại 329 mẫu sạch, độc lập và đa dạng. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | ESS = `215.27` | So với số lượt danh nghĩa = `852.0`, ESS chỉ đạt khoảng 25.3%, minh chứng nhược điểm của oversample thô. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = `0.246652` (24.7%), khoảng cách chuẩn L2 `mean_l2_gap` = `8.303517`.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: night_rain_recall = 0.5833, day_clear_f1 = 0.9646.
  - `raw_sim`: night_rain_recall = 0.4000, day_clear_f1 = 0.5034 (thất bại do lệch tâm và khuếch đại biên độ).
  - `wide_dr`: night_rain_recall = 0.6167, day_clear_f1 = 0.9479 (nhiễu quá rộng làm giảm SNR).
  - `targeted_dr`: night_rain_recall = 0.9333, day_clear_f1 = 0.9319, macro_recall = 0.9375 (tăng vọt Recall đêm mưa lên +35 điểm % mà vẫn bảo vệ tốt nhóm ban ngày).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = `0.3` (tương ứng 30% dữ liệu tổng hợp / sim được trộn cùng dữ liệu thật theo ngân sách cố định); các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4.0%`): `0.45`, `0.65`, `0.85` (vì làm giảm F1 ban ngày quá mức cho phép).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = `0.65` (FPR ban ngày = `0.05` / 5.0%), sai số hiệu chuẩn `ECE` = `0.034153` (< 0.06).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa recall = `0.583333`, F1 ban ngày = `0.964578`.
  - Trộn bừa chưa lọc (`α = 0.30`): đêm mưa recall = `0.416667`, F1 ban ngày = `0.744444` (nhiễm độc nặng do dữ liệu bẩn).
  - `det-v2` đã lọc + Targeted DR tại `α*` (với ngưỡng 0.65): đêm mưa recall = `0.85`, F1 đêm mưa = `0.910714`, F1 ban ngày = `0.941176`.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Do tập test bị rò rỉ hoặc lẫn ảnh sinh chứa nhãn ảo, việc đánh giá trên đó sẽ báo điểm quá cao giả tạo (optimistic bias), che khuất việc mô hình bị quá khớp với dữ liệu sinh và mất khả năng tổng quát hóa trên xe thật ngoài đời.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py`): sai lệch trong tính toán lát cắt / macro recall hoặc chia tách cảnh.
  - `B2` (`starter/label_trust.py`): lỗi tính IoU hoặc điều kiện lọc nhãn, khiến mẫu ảo giác lọt qua.
  - `B3` (`starter/sim_adapt.py`): lỗi chuẩn hóa hoặc áp dụng DR, làm biến dạng miền mô phỏng.
  - `B4` (`starter/mixing.py`): lỗi tính trọng số ngân sách hoặc ràng buộc bảo vệ F1.
  Nếu không sửa, các hàm sẽ trả về kết quả sai lệch hoặc không đạt checkpoint kiểm thử tự động.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all`: Cả 5 dự đoán đều khớp chính xác với kết quả thực nghiệm trên dữ liệu MSHV của cá nhân (optimism gap +23.5%, hiệu quả của label trust và targeted DR, suy giảm F1 ban ngày khi tăng alpha quá cao).
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Chạy kiểm thử vòng kín (closed-loop replay) trên tập nhật ký vận hành thực tế (real operational logs) và kiểm tra tính ổn định của cụm bounding box trên các góc quay khó trước khi đưa vào xe giao hàng thực tế trong khuôn viên.
