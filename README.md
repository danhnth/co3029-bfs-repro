# CO3029 - B.F.S - Brute Force Squad

Repo này chứa báo cáo LaTeX (`docs/bao-cao/`), dữ liệu, đầu ra mô hình đã lưu sẵn và script để chạy lại 3 tệp nộp trên Windows và macOS.

## Thư mục chính

- `docs/bao-cao/`: mã nguồn LaTeX và hình của báo cáo.
- `reproduce.py`: chạy lại Bản chính (`#59081361`), BGE frozen selector (`#59281099`) và [SPECTER2 rank10](rank10/README.md), kiểm tra schema và SHA-256.
- `validate.py`: dựng lại bảng OOF 6 dòng trong báo cáo (`tab:ket-qua-oof`) trực tiếp từ dữ liệu và tín hiệu đã lưu trong repo, không cần chạy lại encoder.
- `run_repro.ps1`, `run_repro.sh`: tạo `.venv`, cài thư viện rồi chạy `reproduce.py`.
- `requirements.txt`: thư viện Python cần để chạy (dùng chung cho Windows và macOS).
- `requirements-figures.txt`: `matplotlib`, chỉ cần khi vẽ lại hình trong báo cáo.
- `scratch/`: script dựng submission (`build_main...`, `build_bge...`, `build_bm3...`, `common_data.py`, `verify_10_guards.py`).
- `downloads/assignment-data-mining-261/`, `cache_emb/`, `cache_metadata/`, `experiments/`, `kaggle/*/output/`, `submissions/`, `rank10/`: dữ liệu và artifact để chạy ngoại tuyến.

## Cách chạy

### Windows (PowerShell)

```powershell
.\run_repro.ps1
```

Hoặc chạy từng bước:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B reproduce.py
```

### macOS / Linux

```bash
chmod +x run_repro.sh
./run_repro.sh
```

Hoặc chạy từng bước:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
```

Tệp tạo ra nằm ở `output/`. Các tệp gốc trong `submissions/` không bị ghi đè.

Dựng lại và kiểm tra bảng OOF 6 dòng (`tab:ket-qua-oof`) trong báo cáo:

```bash
python -B validate.py
```

Kiểm tra riêng nhánh rank10:

```bash
python -B rank10/tests.py
```

## Kết quả cần khớp

| Bản | Tệp CSV | SHA-256 | Ghi chú |
|---|---|---|---|
| 1. Bản chính (`#59081361`) | `main_22swap_octa_n8yn_k375.csv` | `28a3774e831866288e0ff30fc0b4d75904a47021818b8b568067ed6ae6547cf7` | Có đủ code, artifact và CSV |
| 2. BGE frozen selector (`#59281099`) | `bge_frozen_selector_k375.csv` | `116c70f648f39010b31b71b8ae8790edbc1421e62df4cc75010fa3794e04f59f` | Có đủ code, artifact và CSV |
| 3. Xếp lại với SPECTER2 | `specter2_retrieve_rank10.csv` | `fae7aafc3c0d3f4cec68794dfbf93e993932c8a83f21060dff72bfa344b947e7` | Xem [rank10/README.md](rank10/README.md) |

- Mỗi tệp gồm 596 ID, 375 bài được chọn.
- `reproduce.py` sinh mới cả 3 tệp rồi đối chiếu SHA-256 xong mới chép vào `output/`.
- Git lưu mã nguồn và CSV theo LF, còn tệp nộp gốc dùng CRLF. Script chỉ chuẩn hóa xuống dòng khi băm, không sửa số.
- Bản 3 lấy danh sách và 35 vị trí đầu của Bản chính (`#59081361`) để dựng điểm nền cho nhánh rank10, rồi xếp lại 375 bài (90% hạng nền + 10% hạng SPECTER2). Bước này dùng tín hiệu lưu sẵn, không train lại encoder (xem chi tiết ở [rank10/README.md](rank10/README.md)).

## Biên dịch báo cáo

Xem `docs/bao-cao/README.md`. Chạy 3 lượt `pdflatex` (hoặc `xelatex`) để cập nhật mục lục và số trang:

```bash
cd docs/bao-cao
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
