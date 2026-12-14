# B.F.S · Tái lập tệp thứ ba: SPECTER2 rank10

Lệnh chính `python -B reproduce.py` đã bao gồm nhánh này. Hai trình chạy PowerShell/bash gọi cùng lệnh. Sau khi cài thư viện, bước xếp bổ sung chạy ngoại tuyến trên CPU trong khoảng một giây (kiểm tra trên Python 3.12.16, NumPy 2.3.5, Linux). Không có bước tự nộp.

## Kiểm tra độc lập từ thư mục gốc

Sau khi chạy lệnh chính, dùng `python -B rank10/tests.py`. Có thể kiểm tra riêng đầu ra bằng `python -B rank10/reproduce_rank10.py --verify-three`; lệnh phụ không ghi đè tệp có nội dung khác.

| Tệp trong output/ | Vai trò | SHA-256 |
|---|---|---|
| main_22swap_octa_n8yn_k375.csv | Đầu vào: danh sách và 35 vị trí đầu | `28a3774e831866288e0ff30fc0b4d75904a47021818b8b568067ed6ae6547cf7` |
| bge_frozen_selector_k375.csv | Chỉ đối chiếu khi bật `--verify-three` | `116c70f648f39010b31b71b8ae8790edbc1421e62df4cc75010fa3794e04f59f` |
| specter2_retrieve_rank10.csv | Tệp được sinh thêm | `fae7aafc3c0d3f4cec68794dfbf93e993932c8a83f21060dff72bfa344b947e7` |

Tệp đối chiếu ở [reference/](reference/) được kiểm tra sau khi xuất. Kiểm thử độc lập tạo một thư mục tạm **không có tệp đối chiếu**, sinh lại tệp thứ ba từ đầu, kiểm tra cả ba mã băm rồi thử làm hỏng riêng bản tạm của bản chính để xác nhận mã sẽ từ chối. Không lưu lại CSV bằng phần mềm bảng tính vì chuẩn xuống dòng hoặc số chữ số có thể thay đổi.

## Cách sinh và kiểm chứng

1. Dùng kết quả Bản chính (`main_22swap_octa_n8yn_k375.csv`) đã tái lập: giữ đúng 375 ID được chọn trên 596 dòng và điểm của 35 vị trí đầu. **Không** áp dụng trực tiếp tỷ lệ 90/10 lên thứ tự bản chính.
2. Khôi phục 340 điểm đuôi của bản nền rank10 từ năm cột điểm đã lưu, chuẩn hóa z riêng trong 340 bài. Điểm thô bằng `0.62 Octa + 0.12 BGE-M3 + 0.16 N8 + 0.05 từ khóa + 0.05 trích dẫn`. Co giãn tuyến tính từ 0,01 đến dưới điểm thứ 35. Kiểm thử đối chiếu đúng SHA-256 của tệp nền gốc (`c54a9823931ec02e82a81ba2bdddb22af077265847c1480cd8ebe0862c78c311`).
3. Lấy trung bình bốn xác suất tích lũy của SPECTER2 cho từng bài. Tính `0.9 × hạng nền + 0.1 × hạng SPECTER2` trên **toàn bộ 375 bài**, sắp tăng dần, khi hòa dùng ID dạng chuỗi tăng dần. Gán lại đúng dãy ưu tiên đã có. 325 vị trí thay đổi so với bản nền, không có bài vào hoặc ra. Xuất `id,priority` với 17 chữ số có nghĩa, UTF-8, CRLF.

## Nguồn dữ liệu trung gian và giới hạn

- [tail_signals.npz](tail_signals.npz) chứa 596 ID Test theo đúng thứ tự và năm tín hiệu **trước** bước chọn/xếp. Ba cột đầu là điểm tổ hợp encoder của nhóm, BGE-M3 và NeuralNDCG trên tám biểu diễn tiêu đề. Tín hiệu từ khóa được tạo bằng TF-IDF 1–2 gram, `min_df=3`, tối đa 4.000 đặc trưng, Ridge `alpha=8` dự báo `(Label−1)/4` trên 2.038 mẫu Train ngoài ICLP. Dự đoán lấy trung bình 5 fold × 6 seed (42, 123, 2026, 7, 99, 2027), căn giữa theo phần có từ khóa của nhóm ba seed đầu; thiếu từ khóa nhận 0. Trích dẫn dùng `log1p` và chuẩn hóa theo hội nghị bằng thống kê Train. Nguồn metadata: [OpenAlex](https://openalex.org/), [Semantic Scholar](https://www.semanticscholar.org/product/api), [Crossref](https://www.crossref.org/).
- [retrieval_scores.npz](retrieval_scores.npz) trích 375 ID, ma trận xác suất 375 × 4, số bài tham chiếu và thông tin nguồn từ `exp138_specter2_retrieve.npz` của nhóm (SHA-256 gốc `05c7ecaf34c1383cd4d07b77a44023bd5eee9409cad7fef04a90965558a3f9c0`, Kaggle notebook version 382334293). Nhánh [SPECTER2](https://huggingface.co/allenai/specter2_base) dùng 2.494 bài Train, tối đa bốn bài tham chiếu có nhãn từ Train, seed 19400, bốn epoch. Ý tưởng tham khảo [EXP-019](https://github.com/lamphnam/dm_assignment_spec/blob/main/experiments/EXPERIMENTS.md); tín hiệu do nhóm tự tạo.
- Tệp bổ sung này tính lại điểm và thứ tự từ tín hiệu đã lưu. **Không** huấn luyện lại SPECTER2 hay các mô hình cấp một, không cần GPU, dữ liệu thô bổ sung hay nhãn Test. `--verify-three` xác nhận nội dung hai kết quả đầu vào và tệp mới; đó không phải xác nhận điểm Private hay phép đánh giá OOF.
