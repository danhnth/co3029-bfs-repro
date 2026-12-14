#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.1"]
# ///
# Từ thư mục gốc, dùng Python đã có Matplotlib (không cần mạng):
# python -B docs/bao-cao/hinh/tao-hinh.py
"""Tạo các hình khảo sát từ ba tệp CSV gốc của bài tập."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Final

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

HERE: Final = Path(__file__).resolve().parent
DATA: Final = HERE.parents[2] / "downloads" / "assignment-data-mining-261"
HEADER: Final = "id,title,venue,year,authors,doi"
LABELS: Final = tuple("12345")
BLUE: Final = "#225c83"
ORANGE: Final = "#a44b20"
INK: Final = "#172c40"
GRID: Final = "#dce4eb"
SIZE: Final = (6.25, 2.40)


@dataclass(frozen=True, slots=True)
class DataError(Exception):
    path: Path
    reason: str

    def __str__(self) -> str:
        return f"{self.path.name}: {self.reason}"


@dataclass(frozen=True, slots=True)
class Paper:
    id: str
    title: str
    venue: str
    year: int
    authors: str
    doi: str


def read_rows(path: Path, header: str) -> list[list[str]]:
    """Read ordinary CSV or the observed Cocoa RTF envelope, not arbitrary RTF."""
    raw = path.read_bytes()
    print(path.name, sha256(raw).hexdigest())
    text = raw.decode("utf-8-sig")
    if text.startswith(r"{\rtf"):
        marker = r"\f0\fs24 \cf0 " + HEADER
        _, delimiter, tail = text.partition(marker)
        if not delimiter or not tail.rstrip().endswith("}"):
            raise DataError(path, "không nhận diện được lớp bọc RTF")
        body = re.sub(r"\\\r?\n", "\n", tail.rstrip()[:-1])
        # The observed body switches to zero Unicode fallback bytes before using \u.
        if body.find(r"\u") != body.find(r"\uc0"):
            raise DataError(path, "ký tự thay thế Unicode không được hỗ trợ")
        body = re.sub(r"\\uc0 ?", "", body)
        controls = re.compile(r"\\(?:'([0-9a-fA-F]{2})|u(-?\d+) ?)")
        if re.search(r"[\\{}]", controls.sub("", body)):
            raise DataError(path, "gặp mã điều khiển RTF chưa hỗ trợ")
        text = HEADER + controls.sub(
            lambda m: bytes.fromhex(m[1]).decode("cp1252")
            if m[1] is not None else chr(int(m[2]) % 65536),
            body,
        ).encode("utf-16-le", "surrogatepass").decode("utf-16-le")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    fields = header.split(",")
    if next(reader, []) != fields:
        raise DataError(path, "sai tên hoặc thứ tự cột")
    rows = list(reader)
    if not rows or any(len(row) != len(fields) for row in rows):
        raise DataError(path, "thiếu dữ liệu hoặc sai số cột")
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)) or any(not value or value != value.strip() for value in ids):
        raise DataError(path, "mã định danh rỗng, có khoảng trắng ở biên hoặc bị trùng")
    return rows


def papers(rows: list[list[str]]) -> list[Paper]:
    return [Paper(r[0], r[1], r[2].strip(), int(r[3]), r[4], r[5]) for r in rows]


def save(fig: Figure, name: str) -> None:
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def grid(ax: Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_ylim(bottom=0)


def label_charts(train: list[Paper], labels: list[str]) -> None:
    groups = [[paper for paper, y in zip(train, labels, strict=True) if y == label]
              for label in LABELS]
    counts = [len(group) for group in groups]
    lengths = [[len(paper.title.split()) for paper in group] for group in groups]
    missing = [sum(not paper.authors.strip() for paper in group) for group in groups]
    rates = [100 * n / total for n, total in zip(missing, counts, strict=True)]
    print("Nhãn, số dòng, thiếu tác giả, trung vị độ dài:",
          list(zip(LABELS, counts, missing, map(median, lengths), strict=True)))

    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    bars = ax.bar(LABELS, counts, color=[BLUE, *(["#789db7"] * 4)], width=0.58)
    ax.bar_label(bars, labels=[f"{n} · {100*n/len(train):.1f}%".replace(".", ",")
                               for n in counts], padding=4)
    ax.set(xlabel="Nhãn", ylabel="Số bản ghi", ylim=(0, 1050))
    grid(ax)
    save(fig, "nhan")

    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    ax.boxplot(lengths, tick_labels=LABELS, orientation="horizontal", widths=0.53, patch_artist=True,
               boxprops={"facecolor": "#dceaf4", "edgecolor": BLUE},
               medianprops={"color": ORANGE, "linewidth": 1.8},
               flierprops={"marker": "o", "markersize": 3, "markeredgecolor": BLUE,
                           "markerfacecolor": "none"})
    ax.set(xlabel="Số từ trong tiêu đề", ylabel="Nhãn", xlim=(0, None))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    save(fig, "do-dai-tieu-de")

    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    bars = ax.bar(LABELS, rates, color=BLUE, width=0.58)
    ax.bar_label(bars, labels=[f"{p:.1f}% ({m}/{n})".replace(".", ",")
                               for p, m, n in zip(rates, missing, counts, strict=True)],
                 padding=4)
    ax.set(xlabel="Nhãn", ylabel="Thiếu tác giả (%)", ylim=(0, max(rates) * 1.24))
    grid(ax)
    save(fig, "thieu-tac-gia")


def venue_heatmap(train: list[Paper], labels: list[str], venues: list[str]) -> None:
    counts = Counter((p.venue, y) for p, y in zip(train, labels, strict=True))
    totals = Counter(p.venue for p in train)
    matrix = [[counts[v, y] for y in LABELS] for v in venues]
    shares = [[100 * counts[v, y] / totals[v] if totals[v] else 0 for y in LABELS] for v in venues]
    print("Hội nghị × nhãn:", list(zip(venues, matrix, strict=True)))
    fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
    for ax, values, title, as_percent, palette in zip(
        axes, (matrix, shares), ("Số bản ghi", "Tỷ lệ trong hội nghị (%)"),
        (False, True), ("Blues", "GnBu"), strict=True,
    ):
        mesh = ax.pcolormesh(values, cmap=palette, vmin=0, edgecolors="white", linewidth=0.6)
        vmax = mesh.get_clim()[1]
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                text = f"{value:.1f}".replace(".", ",") if as_percent else str(value)
                if totals[venues[i]] == 0:
                    text = "–"
                ax.text(j + 0.5, i + 0.5, text, ha="center", va="center",
                        color="white" if vmax and value / vmax > 0.67 else INK)
        ax.set_xticks([i + 0.5 for i in range(len(LABELS))], LABELS)
        ax.set_yticks([i + 0.5 for i in range(len(venues))], [v.upper() for v in venues])
        ax.set(xlabel="Nhãn", title=title)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        fig.colorbar(mesh, ax=ax, pad=0.025)
    save(fig, "hoi-nghi-nhan")


def compare_splits(train: list[Paper], test: list[Paper], venues: list[str]) -> None:
    fig_v, ax_v = plt.subplots(figsize=SIZE, layout="constrained")
    fig_y, ax_y = plt.subplots(figsize=SIZE, layout="constrained")
    years = range(min(p.year for p in train + test), max(p.year for p in train + test) + 1)
    for split, label, color, marker, offset in (
        (train, "Huấn luyện", BLUE, "o", -0.18), (test, "Kiểm thử", ORANGE, "s", 0.18),
    ):
        vc, yc = Counter(p.venue for p in split), Counter(p.year for p in split)
        print(label, len(split), sorted(vc.items()), sorted(yc.items()),
              "ô trống (tiêu đề, tác giả, mã DOI):",
              [sum(not x.strip() for x in field) for field in
               ([p.title for p in split], [p.authors for p in split], [p.doi for p in split])])
        sur = [100 * vc[v] / len(split) for v in venues]
        bar = ax_v.bar([i + offset for i in range(len(venues))], sur, width=0.36,
                       color=color, label=label)
        ax_v.bar_label(bar, labels=[str(vc[v]) for v in venues], padding=3, fontsize=8)
        ax_y.plot(years, [100 * yc[y] / len(split) for y in years], label=label,
                  color=color, marker=marker, markersize=4,
                  linestyle="-" if marker == "o" else "--")
    ax_v.set_xticks(range(len(venues)), [v.upper() for v in venues])
    ax_v.set(xlabel="Hội nghị", ylim=(0, 48))
    ax_y.set_xticks(list(years))
    ax_y.set(xlabel="Năm xuất bản", ylim=(0, 19.6))
    for ax in (ax_v, ax_y):
        ax.set_ylabel("Tỷ lệ trong tập (%)")
        ax.legend(frameon=False, loc="upper right", ncols=2)
        grid(ax)
    save(fig_v, "phan-bo-hoi-nghi")
    save(fig_y, "phan-bo-nam")


def main() -> None:
    train_path, test_path, submission_path = (DATA / n for n in ("train.csv", "Test.csv", "Submission.csv"))
    train_rows = read_rows(train_path, HEADER + ",Label")
    train, test = papers(train_rows), papers(read_rows(test_path, HEADER))
    submission_ids = [r[0] for r in read_rows(submission_path, "id,priority")]
    if [p.id for p in test] != submission_ids:
        raise DataError(test_path, "mã định danh không trùng khớp từng dòng với Submission.csv")
    if {p.id for p in train} & set(submission_ids):
        raise DataError(train_path, "mã định danh giao với tập kiểm thử")
    print(f"Đối chiếu mã: {len(test)} mã khớp đúng thứ tự; giao hai tập: 0.")
    labels = [r[6] for r in train_rows]
    if set(labels) != set(LABELS):
        raise DataError(train_path, "tập giá trị nhãn khác 1–5")
    total_venues = Counter(p.venue for p in train + test)
    venues = sorted(total_venues, key=lambda v: (-total_venues[v], v))
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": GRID, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.color": INK,
                         "ytick.color": INK, "pdf.fonttype": 42})
    label_charts(train, labels)
    venue_heatmap(train, labels, venues)
    compare_splits(train, test, venues)


if __name__ == "__main__":
    main()
