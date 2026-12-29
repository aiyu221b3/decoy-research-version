#!/usr/bin/env python3
import argparse
import re
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.plots.paper_style import setup_plot_style

GALLERY_DIR = ROOT / "manuscript" / "figures" / "diagnostics"
DEFAULT_OUT = GALLERY_DIR / "decoy_diagnostics.pdf"


def build_combined_pdf(gallery_dir: Path, out_path: Path, per_page: int = 2, dpi: int = 200):
    index = gallery_dir / "README.md"
    titles = {}
    if index.is_file():
        titles = dict(re.findall(r"^## Figure (\d+)\s+\*\*(.+?)\*\*$", index.read_text(encoding="utf-8"), re.M))
    setup_plot_style(ROOT / "manuscript")
    pngs = sorted(gallery_dir.glob("fig*.png"))
    if not pngs:
        raise FileNotFoundError(f"No fig*.png files found in {gallery_dir}. Run the three gallery_parts first.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_figs = len(pngs)
    n_pages = (n_figs + per_page - 1) // per_page

    with PdfPages(out_path) as pdf:
        for page_idx in range(n_pages):
            batch = pngs[page_idx * per_page : (page_idx + 1) * per_page]

            if per_page == 1:
                fig, axes = plt.subplots(1, 1, figsize=(13.5, 7.8), dpi=dpi)
                axes = [axes]
            else:
                fig, axes = plt.subplots(per_page, 1, figsize=(10.5, 13.5), dpi=dpi)

            fig.patch.set_facecolor("white")

            for slot_idx in range(per_page):
                ax = axes[slot_idx]
                ax.axis("off")
                if slot_idx >= len(batch):
                    continue
                img_path = batch[slot_idx]
                img = mpimg.imread(img_path)
                ax.imshow(img, interpolation="lanczos")
                number = img_path.stem[3:5]
                heading = f"Figure {number}"
                if number in titles:
                    heading += f"  ·  {titles[number]}"
                ax.set_title(
                    heading,
                    fontsize=11,
                    fontweight="bold",
                    color="#35313B",
                    loc="left",
                    pad=6,
                )

            fig.text(
                0.98, 0.012,
                f"Decoy diagnostics  |  {n_figs} figures  |  Page {page_idx + 1} / {n_pages}",
                ha="right", va="bottom", fontsize=8.5, color="#67616F",
            )
            fig.tight_layout(rect=[0.01, 0.025, 0.99, 0.99], h_pad=1.6)
            pdf.savefig(fig, dpi=dpi, facecolor="white")
            plt.close(fig)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[saved] {out_path} ({n_figs} figures across {n_pages} pages, {size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery-dir", type=Path, default=GALLERY_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-page", type=int, default=2, choices=[1, 2])
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    build_combined_pdf(args.gallery_dir, args.out, per_page=args.per_page, dpi=args.dpi)


if __name__ == "__main__":
    main()
