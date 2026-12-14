# CO3029 — B.F.S - Brute Force Squad (Universal Reproduction & Report Repo)

Kho lưu trữ riêng tư này chứa:
- Mã nguồn và tài liệu báo cáo LaTeX tại `docs/bao-cao/` (chuyển từ `CO3029-BFS-docs-bao-cao`).
- Tài nguyên, dữ liệu, đầu ra mô hình đã huấn luyện sẵn (`kaggle/*/output`, `cache_metadata/`, `scratch/cache_v1/`) và script tái lập đa nền tảng cho **Windows** và **macOS**.

## 1. Cấu trúc thư mục

- `docs/bao-cao/` — Báo cáo LaTeX (`main.tex`, `thong-tin.tex`, các chương `.tex`, `hinh/`).
- `reproduce.py` — Script Python đa nền tảng (`pathlib`, không phụ thuộc OS) chạy lại **Exp 136**, **Exp 146** và [**Exp 138 SPECTER2 rank10**](rank10/README.md), kiểm tra schema và đối chiếu SHA-256.
- `run_repro.ps1` / `run_repro.sh` — Script tự tạo `.venv`, cài thư viện và chạy `reproduce.py` trên Windows / macOS.
- `requirements.txt` — Các thư viện Python thuần đa nền tảng (đã bỏ hậu tố `+cpu` chỉ chạy trên Windows/Linux).
- `requirements-figures.txt` — Thư viện tùy chọn (`matplotlib`) nếu muốn vẽ lại biểu đồ báo cáo.
- `scratch/` — Các script dựng submission (`build_exp136...`, `build_exp146...`, `build_exp138...`, `common_data.py`, `verify_10_guards.py`).
- `experiments/`, `kaggle/*/output/`, `cache_metadata/`, `downloads/assignment-data-mining-261/`, `submissions/` — Tài nguyên cần thiết để chạy lại hoàn toàn ngoại tuyến.

## 2. Hướng dẫn tái lập (Universal)

### Windows (PowerShell)

```powershell
.\run_repro.ps1
```

Hoặc chạy thủ công:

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

Hoặc chạy thủ công:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
```

Kết quả sẽ được ghi ra thư mục `output/` (giữ nguyên các tệp tham chiếu trong `submissions/`).

## 3. Đối chiếu kết quả & Lưu ý minh bạch

| Cấu hình | Tệp CSV | SHA-256 tham chiếu | Trạng thái trong repo |
|---|---|---|---|
| 1. Bản chính (`#59081361`) | `exp136_22swap_unpinned_tail_octa_n8yn_k375.csv` | `28a3774e831866288e0ff30fc0b4d75904a47021818b8b568067ed6ae6547cf7` | Đầy đủ mã nguồn, artifact và CSV |
| 2. BGE frozen selector (`#59281099`) | `exp146_v3_bge_frozen_selector_k375.csv` | `116c70f648f39010b31b71b8ae8790edbc1421e62df4cc75010fa3794e04f59f` | Đầy đủ mã nguồn, artifact và CSV |
| 3. Xếp lại với SPECTER2 | `exp138_specter2_retrieve_rank10.csv` | `fae7aafc3c0d3f4cec68794dfbf93e993932c8a83f21060dff72bfa344b947e7` | [Tín hiệu đóng băng, mã và CSV tham chiếu](rank10/README.md) |

**Kết quả:** mỗi tệp có 596 ID, 375 bài được chọn. Cả ba tệp phải khớp SHA-256 mới được chuyển ra `output/`. Trình chạy không lấy tệp tham chiếu thay cho đầu ra còn thiếu. Mã nguồn và CSV trong Git dùng LF; lần nộp dùng CRLF. Chỉ chuẩn hóa dấu xuống dòng trên đầu ra rồi kiểm tra đúng SHA-256, không thay giá trị số.

Bước thứ ba giữ danh sách và 35 vị trí đầu của Exp 136 để dựng lại điểm nền Exp 138, sau đó xếp lại toàn bộ 375 bài bằng 90% hạng nền và 10% hạng từ SPECTER2. Đây là tái lập từ tín hiệu của nhóm, không phải huấn luyện lại encoder. Xem [cách tạo tín hiệu, seed, giới hạn và kiểm thử](rank10/README.md). Kiểm tra độc lập sau khi chạy: `python -B rank10/tests.py`.

## 4. Biên dịch báo cáo LaTeX

Xem hướng dẫn chi tiết trong `docs/bao-cao/README.md`:

```bash
cd docs/bao-cao
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
