# Disclaimer: Claude-generated below with guidance.

"""General graph output: results/graphs.png

Sections are stacked vertically (MSE on top, then PSNR, then anything else added to
SECTIONS), with space between them. Each section is a side-by-side pair of dual-axis
plots: (a) valid covariance on the left, (b) invalid covariance on the right, split by a
dashed divider.

To add more graphs, append an entry to SECTIONS.
"""
import numpy as np
import matplotlib.pyplot as plt

OUT = "./results/graphs.png"
VALID_FILE = "./results/metrics.txt"
INVALID_FILE = "./results/metrics_invalid_covar.txt"

RED, BLUE, BG = "#e8333a", "#1f3fff", "#e5e5e5"
COL = {"cam": 0, "mse_init": 1, "mse_final": 2, "psnr_init": 3, "psnr_final": 4}

# One entry per stacked section:
#   (left col, right col, left label, right label, left ylim, right ylim, caption title)
SECTIONS = [
    ("mse_init", "mse_final", "Initial MSE", "Final MSE",
     (0.10, 0.40), (0.03, 0.06), "Initial/Final MSE vs. Camera"),
    ("psnr_init", "psnr_final", "Initial PSNR (dB)", "Final PSNR (dB)",
     (4.0, 9.0), (12.0, 15.0), "Initial/Final PSNR vs. Camera"),
]

ROW_H = 5.2  # inches per section (plot + caption + gap)


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit():
                rows.append([float(p) for p in parts])
    return np.array(rows)


def draw(ax1, data, left, right, left_label, right_label, left_lim, right_lim):
    """Dual-axis plot of two metric columns vs. camera."""
    cam = data[:, COL["cam"]]

    ax1.set_facecolor(BG)
    ax1.grid(True, color="white", linewidth=1)
    ax1.set_axisbelow(True)
    for s in ax1.spines.values():
        s.set_visible(False)

    y = data[:, COL[left]]
    ax1.plot(cam, y, color=RED, marker="o", ms=4, lw=1.5)
    ax1.set_xlabel("Camera #", fontsize=13, fontweight="bold", color="#555555")
    ax1.set_ylabel(left_label, fontsize=13, fontweight="bold", color=RED)
    ax1.tick_params(axis="y", colors=RED, labelsize=11)
    ax1.tick_params(axis="x", labelsize=11)
    ax1.set_ylim(*left_lim)

    ax2 = ax1.twinx()
    y = data[:, COL[right]]
    ax2.plot(cam, y, color=BLUE, marker="s", ms=4, lw=1.5)
    ax2.set_ylabel(right_label, fontsize=13, fontweight="bold", color=BLUE, rotation=270, labelpad=16)
    ax2.tick_params(axis="y", colors=BLUE, labelsize=11)
    ax2.set_ylim(*right_lim)
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(False)

    for ax in (ax1, ax2):
        for lbl in ax.get_yticklabels():
            lbl.set_fontweight("bold")
    for lbl in ax1.get_xticklabels():
        lbl.set_fontweight("bold")


def graphs(valid, invalid, sections=SECTIONS, out=OUT):
    """Stack one valid/invalid comparison pair per section into a single png."""
    n = len(sections)
    fig, axes = plt.subplots(n, 2, figsize=(13, ROW_H * n), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.92, top=1 - 0.2 / (ROW_H * n),
                        bottom=1.0 / (ROW_H * n), hspace=0.6, wspace=0.42)

    for r, (left, right, ll, rl, llim, rlim, title) in enumerate(sections):
        for c, (data, kind, tag) in enumerate(((valid, "valid", "a"), (invalid, "invalid", "b"))):
            ax = axes[r, c]
            draw(ax, data, left, right, ll, rl, llim, rlim)
            pos = ax.get_position()
            fig.text((pos.x0 + pos.x1) / 2, pos.y0 - 0.85 / (ROW_H * n),
                     f"({tag}). {title} ({kind} covariance)",
                     ha="center", va="top", fontsize=12, fontweight="bold", family="serif")
        # dashed divider between the pair, spanning this section's row
        p0, p1 = axes[r, 0].get_position(), axes[r, 1].get_position()
        x = (p0.x1 + p1.x0) / 2
        fig.add_artist(plt.Line2D([x, x], [p0.y0 - 0.95 / (ROW_H * n), p0.y1 + 0.1 / (ROW_H * n)],
                                  color="gray", ls="--", lw=1.5))

    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    graphs(load(VALID_FILE), load(INVALID_FILE))
