"""Render the technical report and measured evaluation chart as a shareable PDF."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "milestone4_technical_report.md"
TRANSCRIPT = ROOT / "docs" / "transkrip_uji_coba.md"
CHART = ROOT / "results" / "rag_threshold_topk.png"
OUTPUT = ROOT / "docs" / "GrupG09-Tugas04.pdf"


def _plain_markdown(line: str) -> str:
    line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
    return line.replace("**", "").replace("`", "")


def _render_report(pdf: PdfPages, lines: list[str]) -> int:
    page_number = 0
    fig = None
    y = 0.94

    def new_page() -> None:
        nonlocal fig, y, page_number
        if fig is not None:
            fig.text(0.9, 0.035, f"Halaman {page_number}", ha="right", fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
        page_number += 1
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        y = 0.94

    new_page()
    in_code = False
    for raw_line in lines:
        line = raw_line.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            y -= 0.008
            continue
        if not line or line.strip() == "---":
            y -= 0.012
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = _plain_markdown(line[level:].strip())
            font_size = 17 if level == 1 else 13 if level == 2 else 11
            wrapped = textwrap.wrap(text, width=82) or [""]
            y -= 0.01
            for segment in wrapped:
                if y < 0.07:
                    new_page()
                fig.text(0.09, y, segment, fontsize=font_size, weight="bold", color="#174A72")
                y -= 0.027 if level == 1 else 0.023
            continue
        if line.startswith("|"):
            line = line.strip()
            if re.fullmatch(r"\|?[\s:|-]+\|?", line):
                continue
            line = line.replace("|", "  |  ")
        line = _plain_markdown(line)
        if line.startswith(">"):
            line = line[1:].strip()
        initial = "  " if line.startswith("- ") else ""
        if line.startswith("- "):
            line = "- " + line[2:]
            initial = "  "
        width = 92 if in_code else 100
        segments = textwrap.wrap(
            line,
            width=width,
            initial_indent=initial,
            subsequent_indent="    " if initial else "",
            break_long_words=True,
            break_on_hyphens=False,
        ) or [""]
        for segment in segments:
            if y < 0.07:
                new_page()
            fig.text(
                0.09,
                y,
                segment,
                fontsize=8.5 if in_code else 9.2,
                family="monospace" if in_code else "sans-serif",
                color="#30343B",
            )
            y -= 0.0175 if in_code else 0.019

    if fig is not None:
        fig.text(0.9, 0.035, f"Halaman {page_number}", ha="right", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
    return page_number


def main() -> int:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Laporan sumber tidak ditemukan: {SOURCE}")
    if not CHART.is_file():
        raise FileNotFoundError(
            f"Grafik evaluasi belum ada. Jalankan scripts/evaluate_rag.py dahulu: {CHART}"
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(
        OUTPUT,
        metadata={
            "Title": "SmartBiz AI Milestone 3-4 - Kelompok G09",
            "Author": "Kelompok G09",
            "Subject": "Laporan teknis RAG, Gemini, MCP, agent dan evaluasi",
        },
    ) as pdf:
        report_lines = SOURCE.read_text(encoding="utf-8").splitlines()
        if TRANSCRIPT.is_file():
            # Deliverable 4: transkrip uji coba (Thought-Action-Observation) ikut dilampirkan.
            report_lines += ["", "---", ""] + TRANSCRIPT.read_text(encoding="utf-8").splitlines()
        else:
            print(f"Peringatan: {TRANSCRIPT.name} belum ada; jalankan scripts/run_transcript.py.")
        pages = _render_report(pdf, report_lines)
        figure = plt.figure(figsize=(11.69, 8.27), facecolor="white")
        figure.text(
            0.08,
            0.93,
            "Grafik evaluasi threshold, Top-K, dan OOD rejection",
            fontsize=15,
            weight="bold",
            color="#174A72",
        )
        axis = figure.add_axes([0.06, 0.06, 0.88, 0.82])
        axis.imshow(mpimg.imread(CHART))
        axis.axis("off")
        pdf.savefig(figure)
        plt.close(figure)
    print(f"Generated {OUTPUT} ({pages + 1} pages).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
