# CO3029: B.F.S - Brute Force Squad

Repo private này gồm mã nguồn báo cáo LaTeX (`docs/bao-cao/`), dữ liệu, đầu ra mô hình đã lưu (`kaggle/*/output`, `cache_metadata/`, `scratch/cache_v1/`, `cache_emb/`, `rank10/`) và script chạy lại cả ba tệp nộp trên Windows và macOS.

## 1. Cấu trúc thư mục

- `docs/bao-cao/`: báo cáo LaTeX (`main.tex`, `thong-tin.tex`, các chương `.tex`, `hinh/`).
- `reproduce.py`: script Python dùng `pathlib`, chạy lại Exp 136, Exp 146 và [Exp 138 SPECTER2 rank10](rank10/README.md), kiểm tra schema và đối chiếu SHA-256.
- `run_repro.ps1`, `run_repro.sh`: tự tạo `.venv`, cài thư viện và chạy `reproduce.py` trên Windows hoặc macOS/Linux.
- `requirements.txt`: thư viện Python thuần đa nền tảng (không có hậu tố `+cpu` của Windows/Linux).
- `requirements-figures.txt`: tùy chọn (`matplotlib`), chỉ cần khi vẽ lại biểu đồ trong báo cáo.
- `scratch/`: script dựng submission (`build_exp136...`, `build_exp146...`, `build_exp138...`, `common_data.py`, `verify_10_guards.py`).
- `experiments/`, `kaggle/*/output/`, `cache_emb/`, `cache_metadata/`, `downloads/assignment-data-mining-261/`, `submissions/`, `rank10/`: dữ liệu và artifact để chạy ngoại tuyến.

## 2. Chạy tái lập

### Windows (PowerShell)

```powershell
.\run_repro.ps1
```

Hoặc chạy tay:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B reproduce.py
```

### macOS / Linux (Terminal)

```bash
chmod +x run_repro.sh
./run_repro.sh
```

Hoặc chạy tay:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
```

Đầu ra được ghi vào `output/`; các tệp tham chiếu trong `submissions/` giữ nguyên.

## 3. Kết quả đối chiếu

| Cấu hình | Tệp CSV | SHA-256 tham chiếu | Trạng thái trong repo |
|---|---|---|---|
| 1. Bản chính (`#59081361`) | `exp136_22swap_unpinned_tail_octa_n8yn_k375.csv` | `28a3774e831866288e0ff30fc0b4d75904a47021818b8b568067ed6ae6547cf7` | Đủ mã nguồn, artifact và CSV |
| 2. BGE frozen selector (`#59281099`) | `exp146_v3_bge_frozen_selector_k375.csv` | `116c70f648f39010b31b71b8ae8790edbc1421e62df4cc75010fa3794e04f59f` | Đủ mã nguồn, artifact và CSV |
| 3. Xếp lại với SPECTER2 | `exp138_specter2_retrieve_rank10.csv` | `fae7aafc3c0d3f4cec68794dfbf93e993932c8a83f21060dff72bfa344b947e7` | [Tín hiệu đã lưu, mã và CSV tham chiếu](rank10/README.md) |

Mỗi tệp có 596 ID, 375 bài được chọn. `reproduce.py` chỉ chép sang `output/` khi cả ba tệp được sinh mới và khớp SHA-256, không lấy tệp tham chiếu thay thế. Mã nguồn và CSV trong Git dùng LF, còn tệp nộp gốc dùng CRLF; script chỉ chuẩn hóa dấu xuống dòng khi băm, không đổi giá trị số.

Bước thứ ba giữ danh sách và 35 vị trí đầu của Exp 136 để dựng lại điểm nền Exp 138, rồi xếp lại cả 375 bài theo 90% hạng nền và 10% hạng SPECTER2. Bước này dùng tín hiệu đã lưu sẵn, không huấn luyện lại encoder (chi tiết về seed, giới hạn và cách kiểm tra xem tại [rank10/README.md](rank10/README.md)). Kiểm tra độc lập sau khi chạy:

```bash
python -B rank10/tests.py
```

## 4. Biên dịch báo cáo LaTeX

Xem thêm `docs/bao-cao/README.md`. Từ thư mục gốc:

```bash
cd docs/bao-cao
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
