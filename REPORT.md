# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho mọi vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 97 box: 77 `car`, 9 `truck`, 11 `pedestrian`. Bốn ảnh không có box: d19_035, d19_068, d19_139, d19_267.
- **Nguồn nhãn** Nhãn test và vòng 0 do AI (Claude) tạo nháp bằng cách nhìn ảnh, không dùng YOLO; Coach cho phép dùng AI. Tất cả ảnh được đánh dấu Đã duyệt, không có box nào được sửa so với bản nháp. Nhãn vòng 1 và 2 giữ nguyên 100% nhãn gợi ý của model (0 chỉnh sửa). Phần phân tích trong báo cáo này do AI (Claude) soạn nháp từ số liệu và ảnh của bài.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** `al.py init --seed 42`, giữ nguyên danh sách. Công cụ lấy ngẫu nhiên, trải đều 7 đoạn ghi của pool (6 đoạn 3 ảnh, R10 2 ảnh) và giữ khoảng cách ít nhất 3 giây trong cùng đoạn để tập train đầu đa dạng.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Bỏ motorhome (d19_272) vì guideline không nhắc đến. Bỏ rơ-moóc lồng che xe kéo (d19_007, d19_047). Xe gắn bảng mũi tên là `truck` (d19_137). Tính vali kéo sát người vào box người (d19_266).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.722 | 0.796 | 0.804 | 0.800 | 0.895 | 0.405 | 0.866 |
| round0 | 20 | 0.764 | 0.852 | 0.773 | 0.811 | 0.928 | 0.513 | 0.851 |
| round1 | 35 | 0.777 | 0.827 | 0.835 | 0.831 | 0.905 | 0.534 | 0.892 |
| round2 | 50 | 0.783 | 0.835 | 0.835 | 0.835 | 0.917 | 0.594 | 0.837 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 66 / 0 / 0 / 0 / 0 | d19_271 (0,933), d19_243 (0,912), d19_121 (0,901). Giả thuyết: d19_271 có xe đỗ chồng nhau trong bóng râm; d19_243 ngược nắng, nhiều xe che nhau và bị cột chắn; d19_121 có xe bị cắt ở hai mép và người nhỏ. |
| round2 | 15/15 | 47 / 0 / 0 / 0 / 0 | d19_172 (0,859), d19_129 (0,753), d19_229 (0,721). Giả thuyết: d19_172 nhiều xe, có dãy xe nhỏ phía xa; d19_129 tối, xe đỗ chồng nhau (có hai box `car` lồng nhau); d19_229 có xe tải bị che và rơ-moóc lồng. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) baseline → round2: `car` 0,895 → 0,917; `truck` 0,405 → 0,594; `pedestrian` 0,866 → 0,837; mAP50 0,722 → 0,783; FN tổng 19 → 16, FP tổng 20 → 16. `truck` tăng rõ nhất, `car` tăng nhẹ, `pedestrian` giảm. mAP50 tăng sau mỗi vòng (0,764; 0,777; 0,783), nhưng hai bước cuối chỉ +0,013 và +0,006, quá nhỏ để kết luận chắc trên 30 ảnh.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? AP50 tăng nhiều nhất ở `truck` (+0,189) nhưng vẫn thấp nhất (0,594; 4/9 đúng, 1 nhận nhầm, 5 bỏ sót). `pedestrian` giảm 0,029. Với `truck`, số đúng giảm 6 → 4 nhưng nhận nhầm giảm 9 → 1; AP50 xét cả thứ hạng độ tin cậy nên có thể vẫn tăng khi ít dự đoán sai hơn. Lớp này kém nhất có thể do tập train chỉ có 11 box `truck` (trong 45 + 66 + 47 = 158 box), và một số box bị gán trùng với `car`. `pedestrian` có ít mẫu (16 box train, 11 box test), vài dự đoán thay đổi đã làm AP50 dao động.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Ở round2 (độ tin cậy từ 0,25; IoU 0,50): bỏ sót hai `truck` là van ở d19_024, model đoán `car` (0,59 và 0,76). Nhận nhầm `pedestrian` 0,54 trên người đi xe đạp ở d19_253. Giả thuyết: van trắng nhỏ giống SUV hoặc minivan, và trong các ảnh train đã có ít ví dụ van chở hàng; guideline loại người đang đạp xe nhưng COCO `person` vẫn gồm người đó, nên model chuyển từ COCO còn giữ xu hướng này.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0: 7 đoạn ghi, 2,25 box/ảnh, 4 ảnh trống. Round1: 4 đoạn (R03, R07, R08, R01), 4,40 box/ảnh, không ảnh trống. Round2: 6 đoạn, 3,13 box/ảnh, 2 ảnh trống. Vòng 0 chọn để trải đều đoạn ghi; model ưu tiên ảnh nhiều vật, chồng nhau, tối hoặc sát mép, nên round1 có mật độ box cao hơn. Hai ảnh 0 box ở round2 (d19_048, d19_069) được chọn vì ảnh không có dự đoán nhận điểm 0,5.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Với 9 `truck` và 11 `pedestrian`, một vật làm thay đổi recall khoảng 9–11 điểm phần trăm. Nhãn test có thể thiếu sót: các dự đoán `car` ở d19_145, d19_184, d19_212, d19_266 bị tính nhận nhầm có thể là xe thật sát ngưỡng 16 px mà nhãn bỏ. Nhãn test được giữ nguyên sau khi có kết quả. Các khung hình cùng đoạn có thể giống nhau, nên kết quả chưa đại diện cho thời tiết, địa điểm khác. Tôi cũng không tách được tác động của active learning khỏi việc chỉ thêm dữ liệu vì không có nhóm đối chứng chọn ngẫu nhiên cùng số ảnh. Nhãn gợi ý giữ nguyên 100% khiến model có thể học lại lỗi của chính nó: ví dụ d19_071 và d19_093 có `truck` và `car` chồng trên 95%, d19_129 có hai `car` lồng nhau.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2. Đây là vòng cuối bắt buộc; vòng 3 tự chọn không cộng điểm. Với hai giờ nữa, tôi sẽ soát lại nhãn train vòng 0 đến 2 (sửa box trùng, tìm vật sót, nhất là `truck` và `pedestrian`), train lại, rồi so với nhóm ảnh chọn ngẫu nhiên. Không sửa bộ test đã chốt.
