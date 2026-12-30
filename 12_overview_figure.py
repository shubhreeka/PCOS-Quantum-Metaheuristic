"""Step 12: Fig. 2 of the paper, an overview of the hybrid model (vector PDF + 600 dpi PNG).

Output: results/fig2_overview.png, results/fig2_overview.pdf
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import RESULTS

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "mathtext.fontset": "stix"})

GREY, QUANT, CLASS, FUSE = ("#222222", "#ebebeb"), ("#5b3c99", "#efeaf6"), ("#1f6a85", "#e7f1f5"), \
    ("#b03a3a", "#f8ecec")
W, H = 2.0, 0.95


def box(ax, x, y, text, colours, w=W, h=H):
    edge, face = colours
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
                                lw=1.6, ec=edge, fc=face))
    ax.text(x, y, text, ha="center", va="center", linespacing=1.25)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.4, color="#222222",
                                 shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(7.4, 3.25))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 5.3)
    ax.axis("off")

    yq, yc, ym = 4.15, 1.15, 2.65
    xs = [4.6, 7.0, 9.4]
    box(ax, 0.75, ym, "B-mode\nultrasound", GREY, w=1.3)
    box(ax, 2.3, ym, "CLAHE\nclip 2.0\n8×8 tiles", GREY, w=1.3, h=1.15)
    box(ax, xs[0], yq, "grey 64×64 or\n128×128 (chosen\nper fold), $\\theta=\\pi x$", QUANT, h=1.05)
    box(ax, xs[1], yq, "4-qubit circuit\nRY, CNOT ring, $\\langle Z\\rangle$\n2×2 patches, stride 2", QUANT, h=1.05)
    box(ax, xs[2], yq, "average pool 8×8\n256 features\nper scale", QUANT, h=1.05)
    box(ax, xs[0], yc, "RGB 224×224", CLASS)
    box(ax, xs[1], yc, "MobileNetV2\nImageNet, frozen\n1,280 features", CLASS, h=1.05)
    box(ax, xs[2], yc, "PSO, GWO, WOA,\nGA or FA\nselect 20", CLASS, h=1.05)
    box(ax, 12.4, ym, "fusion MLP\n128–32–2\n\nPCOS or\nnormal", FUSE, w=1.8, h=1.75)

    arrow(ax, (1.40, ym), (1.65, ym))
    arrow(ax, (2.95, ym + 0.35), (xs[0] - W / 2, yq - 0.2))
    arrow(ax, (2.95, ym - 0.35), (xs[0] - W / 2, yc + 0.2))
    for y in (yq, yc):
        arrow(ax, (xs[0] + W / 2, y), (xs[1] - W / 2, y))
        arrow(ax, (xs[1] + W / 2, y), (xs[2] - W / 2, y))
    arrow(ax, (xs[2] + W / 2, yq - 0.2), (12.4 - 0.9, ym + 0.45))
    arrow(ax, (xs[2] + W / 2, yc + 0.2), (12.4 - 0.9, ym - 0.45))

    ax.text(xs[1], 5.05, "quantum branch", ha="center", color=QUANT[0], style="italic", fontsize=10.5)
    ax.text(xs[1], 0.2, "classical branch", ha="center", color=CLASS[0], style="italic", fontsize=10.5)
    ax.text(xs[1], ym, "scale, regularisation and selected features are chosen\n"
                       "on the seven training scans of each fold only",
            ha="center", va="center", fontsize=8, color="#555555", style="italic")

    fig.tight_layout(pad=0.2)
    fig.savefig(RESULTS / "fig2_overview.png", dpi=600)
    fig.savefig(RESULTS / "fig2_overview.pdf")
    print("saved", RESULTS / "fig2_overview.png")


if __name__ == "__main__":
    main()
