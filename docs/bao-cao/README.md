# Báo cáo CO3029 — B.F.S - Brute Force Squad

## Biên dịch

Khuyến nghị dùng **pdfLaTeX** (MiKTeX hoặc TeX Live, gói `vntex`/`babel` tiếng Việt) với nguồn UTF-8 để giữ đúng kiểu chữ Computer Modern như báo cáo mẫu PDF 1; cũng có thể biên dịch bằng **XeLaTeX**. Giữ `main.tex`, `thong-tin.tex`, `gioi-thieu.tex`, `phuong-phap.tex`, `du-lieu.tex`, `mo-hinh.tex`, `ket-qua.tex`, `cap-nhat.tex` và thư mục `hinh/` (gồm `logo-hcmut.png` và các biểu đồ `.pdf`) trong cùng thư mục `docs/bao-cao/`.

Từ thư mục `docs/bao-cao/`, chạy ba lượt để cập nhật mục lục, tham chiếu chéo và tổng số trang (`Trang X/Y`):

```powershell
cd docs/bao-cao
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Nếu dùng **XeLaTeX**:

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Đã kiểm tra bản PDF bằng XeLaTeX. Nếu còn cảnh báo chạy lại, biên dịch thêm một lượt. Kiểm tra mục lục, vị trí chú thích dưới bảng/hình, header/footer (`Trang X/Y`), trích dẫn và dấu tiếng Việt trong `main.pdf`.

## Hoàn tất thông tin bìa

- Thông tin ba thành viên, MSSV và giảng viên nằm trong `thong-tin.tex`.
- Bảng trang 2 là đề xuất phân công công việc. Trước khi nộp, xác nhận lại nhiệm vụ, điền tiến độ thực tế và cập nhật chú thích bảng trong main.tex.
- Xác minh kho GitHub riêng tư, quyền đọc của giảng viên theo mục 5 Rules và đúng commit mã nguồn ghi trong báo cáo. Cập nhật \ReportRepository trong thong-tin.tex và đổi \ReportDrafttrue thành \ReportDraftfalse sau khi kiểm tra. Mã bài nộp chính, ba tên CSV, thời điểm và SHA-256 nằm ở mục 11.
- Bảng điểm và các minh chứng đã có trong văn bản. Nếu có ảnh chụp, đặt ảnh bảng Public, hồ sơ và kết quả Private theo tên trong `thong-tin.tex`. Chỉ dùng ảnh đã kiểm tra thông tin riêng tư.
- PDF nộp riêng, không cần commit lại tệp báo cáo vào kho tái lập.
- Nguồn chính: [Quy định CO3029](https://www.kaggle.com/competitions/assignment-data-mining-261/rules) và [cách chấm](https://www.kaggle.com/competitions/assignment-data-mining-261/overview/evaluation). Các chỉ số trong báo cáo thuộc bộ mã tái lập, không phải thứ hạng Private.

## Biểu đồ

Sáu hình PDF và logo có sẵn trong thư mục hinh, không cần tạo lại để biên dịch. Nếu muốn tạo lại đồ thị từ dữ liệu của môn, đặt ba CSV gốc trong downloads/assignment-data-mining-261 ở thư mục gốc dự án nghiên cứu, rồi chạy từ đó:

    python -B docs/bao-cao/hinh/tao-hinh.py

Xem yêu cầu Python và Matplotlib ở đầu script. Gói báo cáo không kèm dữ liệu gốc, các tệp nộp hoặc mã thực nghiệm.
