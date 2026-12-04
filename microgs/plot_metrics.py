# Disclaimer: Claude-generated below with guidance.

"""Hyperparameter comparisons:
    results/graphs_adam_lr.png                 Adam learning rate
    results/graphs_rmsprop_wd.png              RMSProp weight decay
    results/graphs_rmsprop_momentum.png        RMSProp momentum
    results/graphs_rmsprop_momentum_diff.png   RMSProp momentum, change from the first run
    results/adam_betas.png                     Adam betas
    results/adam_betas_diff.png                Adam betas, change from the first run

Sections are stacked vertically (MSE on top, then PSNR, then anything else added to
SECTIONS), with space between them. Each section is a row of dual-axis plots, one per
run, split by dashed dividers. The left and right axes use the same
scale, shared across the row, so every line in a section can be compared directly.
Axis ranges and units are worked out from the data. A legend box under the plots lists
the mean final MSE and PSNR for each run. For the Adam beta runs, the legend also says what
those betas are typically used for, read from the extra column name in each file's header.

When runs are too close to tell apart that way, differences() overlays each run's final
metrics minus those of the first run.

To add more graphs, append an entry to SECTIONS. To add a run, append to the matching
*_RUNS list.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ADAM_LR_OUT = "./results/graphs_adam_lr.png"
RMSPROP_WD_OUT = "./results/graphs_rmsprop_wd.png"
RMSPROP_MOMENTUM_OUT = "./results/graphs_rmsprop_momentum.png"
RMSPROP_MOMENTUM_DIFF_OUT = "./results/graphs_rmsprop_momentum_diff.png"
ADAM_BETA_OUT = "./results/adam_betas.png"
ADAM_BETA_DIFF_OUT = "./results/adam_betas_diff.png"

# (learning rate, metrics file), in panel order left to right
ADAM_LR_RUNS = [
    (0.01, "./results/metrics_LR_001.txt"),
    (0.05, "./results/metrics_LR_005.txt"),
    (0.1, "./results/metrics_LR_01.txt"),
]

# (weight decay, metrics file), in panel order left to right
RMSPROP_WD_RUNS = [
    (0, "./results/metrics_RMSProp_WD_0.txt"),
    (0.01, "./results/metrics_RMSProp_WD_001.txt"),
    (0.1, "./results/metrics_RMSProp_WD_01.txt"),
]

# (momentum, metrics file), in panel order left to right; the first is the baseline
RMSPROP_MOMENTUM_RUNS = [
    (0, "./results/metrics_RMSProp_momentum_0.txt"),
    (0.01, "./results/metrics_RMSProp_momentum_001.txt"),
    (0.1, "./results/metrics_RMSProp_momentum_01.txt"),
    (0.5, "./results/metrics_RMSProp_momentum_05.txt"),
]

# ((beta1, beta2), metrics file), in panel order left to right; the first is the baseline
ADAM_BETA_RUNS = [
    ((0.9, 0.999), "./results/metrics_ADAM_beta1_09.txt"),
    ((0.5, 0.999), "./results/metrics_ADAM_beta1_05.txt"),
    ((0.9, 0.95), "./results/metrics_ADAM_beta1_09_beta2_095.txt"),
]

RED, BLUE, BG = "#e8333a", "#1f3fff", "#e5e5e5"
# (color, marker) of each non-baseline line in differences()
DIFF_STYLES = [(RED, "o"), (BLUE, "s"), ("#0a8f3c", "^"), ("#8a2be2", "D")]
COL = {"cam": 0, "mse_init": 1, "mse_final": 2, "psnr_init": 3, "psnr_final": 4}

# One entry per stacked section:
#   (left col, right col, left label, right label, caption title)
SECTIONS = [
    ("mse_init", "mse_final", "Initial MSE", "Final MSE", "Initial/Final MSE vs. Camera"),
    ("psnr_init", "psnr_final", "Initial PSNR (dB)", "Final PSNR (dB)",
     "Initial/Final PSNR vs. Camera"),
]

NBINS = 6       # most intervals between y ticks
COL_W = 6.5     # inches per run (plot + both y labels + gap)
ROW_H = 5.2     # inches per section (plot + caption + gap)
LINE_H = 0.27   # inches per line of the metrics legend


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit():
                rows.append([float(p) for p in parts])
    return np.array(rows)


def description(path):
    """Text of the extra header element after the five column names, or "" if none."""
    with open(path) as f:
        return " ".join(f.readline().split()[5:]).replace("_", " ")


def labelled(param, runs):
    """(label, data) pairs for runs that vary a single hyperparameter.

    runs: list of (value, metrics file) pairs. Labels are padded to line up in the legend.
    """
    return [(f"{param} = {value:<6g}", load(path)) for value, path in runs]


def units(values):
    """(multiplier, label suffix) for plotting values.

    Very small or large values are shown in units of a power of ten so the tick labels
    stay readable.
    """
    peak = np.abs(values).max()
    exp = int(np.floor(np.log10(peak))) if peak > 0 else 0
    if -1 <= exp <= 3:
        return 1.0, ""
    suffix = " (×10" + str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")) + ")"
    return 10.0 ** -exp, suffix


def y_axis(runs, left, right):
    """Shared y axis for one section, covering both columns of every run.

    Returns (multiplier, label suffix, ticks).
    """
    values = np.concatenate([data[:, [COL[left], COL[right]]].ravel() for _, data in runs])
    mult, suffix = units(values)
    locator = MaxNLocator(nbins=NBINS, steps=[1, 2, 2.5, 5, 10])
    ticks = locator.tick_values(values.min() * mult, values.max() * mult)
    return mult, suffix, ticks


def metrics_legend(runs):
    """Text of the summary legend: mean final MSE and PSNR over all cameras, per run.

    The PSNR is that of the mean MSE, matching the summary line of the metrics files.
    """
    lines = ["Final metrics (mean over all cameras)"]
    label_w = max(len(label) for label, _ in runs)
    for label, data in runs:
        mse = data[:, COL["mse_final"]].mean()
        lines.append(f"{label:<{label_w}}  mean MSE {mse:.2e}   mean PSNR {-10 * np.log10(mse):.2f} dB")
    width = max(map(len, lines))
    return "\n".join([lines[0].center(width)] + [line.ljust(width) for line in lines[1:]])


def draw(ax1, data, left, right, left_label, right_label, mult, ticks):
    """Dual-axis plot of two metric columns vs. camera."""
    cam = data[:, COL["cam"]]

    ax1.set_facecolor(BG)
    ax1.grid(True, color="white", linewidth=1)
    ax1.set_axisbelow(True)
    for s in ax1.spines.values():
        s.set_visible(False)

    y = data[:, COL[left]] * mult
    ax1.plot(cam, y, color=RED, marker="o", ms=4, lw=1.5)
    ax1.set_xlabel("Camera #", fontsize=13, fontweight="bold", color="#555555")
    ax1.set_ylabel(left_label, fontsize=13, fontweight="bold", color=RED)
    ax1.tick_params(axis="y", colors=RED, labelsize=11)
    ax1.tick_params(axis="x", labelsize=11)

    ax2 = ax1.twinx()
    y = data[:, COL[right]] * mult
    ax2.plot(cam, y, color=BLUE, marker="s", ms=4, lw=1.5)
    ax2.set_ylabel(right_label, fontsize=13, fontweight="bold", color=BLUE, rotation=270, labelpad=16)
    ax2.tick_params(axis="y", colors=BLUE, labelsize=11)
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(False)

    for ax in (ax1, ax2):
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0], ticks[-1])
        for lbl in ax.get_yticklabels():
            lbl.set_fontweight("bold")
    for lbl in ax1.get_xticklabels():
        lbl.set_fontweight("bold")


def graphs(runs, out, sections=SECTIONS, captions=None):
    """Stack one row of per-run plots per section into a single png.

    runs: list of (legend label, data array) pairs.
    captions: shorter name of each run for the plot captions; defaults to its label.
    """
    captions = captions or [label.rstrip() for label, _ in runs]
    nr, nc = len(sections), len(runs)
    legend_h = LINE_H * (len(runs) + 1) + 0.5  # extra room below the last row
    width, height = COL_W * nc, ROW_H * nr + legend_h
    fig, axes = plt.subplots(nr, nc, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=0.8 / width, right=1 - 1.0 / width, top=1 - 0.2 / height,
                        bottom=(1.0 + legend_h) / height, hspace=0.4, wspace=0.42)

    for r, (left, right, ll, rl, title) in enumerate(sections):
        mult, suffix, ticks = y_axis(runs, left, right)
        for c, (_, data) in enumerate(runs):
            ax = axes[r, c]
            draw(ax, data, left, right, ll + suffix, rl + suffix, mult, ticks)
            pos = ax.get_position()
            fig.text((pos.x0 + pos.x1) / 2, pos.y0 - 0.65 / height,
                     f"({chr(ord('a') + c)}). {title} ({captions[c]})",
                     ha="center", va="top", fontsize=12, fontweight="bold", family="serif")
        # dashed dividers between neighbouring plots, spanning this section's row
        for c in range(nc - 1):
            p0, p1 = axes[r, c].get_position(), axes[r, c + 1].get_position()
            x = (p0.x1 + p1.x0) / 2
            fig.add_artist(plt.Line2D([x, x], [p0.y0 - 0.9 / height, p0.y1 + 0.1 / height],
                                      color="gray", ls="--", lw=1.5))

    fig.text(0.5, 0.2 / height, metrics_legend(runs), ha="center", va="bottom",
             fontsize=13, fontweight="bold", family="monospace", linespacing=1.4,
             bbox=dict(boxstyle="square,pad=0.7", facecolor=BG, edgecolor="gray"))

    save(fig, out)


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def differences(runs, out):
    """Final MSE and PSNR of each run minus those of the first run, vs. camera.

    runs: list of (legend label, data array) pairs over the same cameras.
    """
    (base_label, base), others = runs[0], runs[1:]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

    for ax, col, label in zip(axes, ("mse_final", "psnr_final"),
                              ("Final MSE", "Final PSNR (dB)")):
        deltas = [data[:, COL[col]] - base[:, COL[col]] for _, data in others]
        mult, suffix = units(np.concatenate(deltas))
        ax.set_facecolor(BG)
        ax.grid(True, color="white", linewidth=1)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(0, color="#555555", ls="--", lw=1.5, label=f"{base_label.rstrip()} (baseline)")
        for i, ((name, data), delta) in enumerate(zip(others, deltas)):
            color, marker = DIFF_STYLES[i % len(DIFF_STYLES)]
            ax.plot(data[:, COL["cam"]], delta * mult, color=color, marker=marker, ms=4,
                    lw=1.5, label=name.rstrip())
        ax.set_title(f"Change in {label} vs. Camera", fontsize=12, fontweight="bold", family="serif")
        ax.set_xlabel("Camera #", fontsize=13, fontweight="bold", color="#555555")
        ax.set_ylabel(f"Δ {label}{suffix}", fontsize=13, fontweight="bold", color="#555555")
        ax.tick_params(labelsize=11)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight("bold")

    handles, labels = axes[0].get_legend_handles_labels()
    ncols = len(runs) if max(map(len, labels)) <= 30 else 1  # stack long labels
    fig.legend(handles, labels, loc="outside lower center", ncols=ncols,
               prop={"weight": "bold", "size": 12}, facecolor=BG, edgecolor="gray")
    save(fig, out)


def graph_adam_lr():
    """Adam learning rate comparison."""
    graphs(labelled("LR", ADAM_LR_RUNS), ADAM_LR_OUT)


def graph_rmsprop_wd():
    """RMSProp weight decay comparison."""
    graphs(labelled("WD", RMSPROP_WD_RUNS), RMSPROP_WD_OUT)


def graph_rmsprop_momentum():
    """RMSProp momentum comparison, side by side and as differences from the baseline."""
    runs = labelled("momentum", RMSPROP_MOMENTUM_RUNS)
    graphs(runs, RMSPROP_MOMENTUM_OUT)
    differences(runs, RMSPROP_MOMENTUM_DIFF_OUT)


def graph_adam_betas():
    """Adam beta comparison, side by side and as differences from the baseline."""
    names = [f"β₁ = {b1:g}, β₂ = {b2:g}" for (b1, b2), _ in ADAM_BETA_RUNS]
    name_w = max(map(len, names))
    runs = []
    for name, (_, path) in zip(names, ADAM_BETA_RUNS):
        use = description(path)
        runs.append((f"{name:<{name_w}} ({use})" if use else name, load(path)))
    width = max(len(label) for label, _ in runs)
    runs = [(label.ljust(width), data) for label, data in runs]
    graphs(runs, ADAM_BETA_OUT, captions=names)
    differences(runs, ADAM_BETA_DIFF_OUT)


if __name__ == "__main__":
    graph_adam_lr()
    graph_rmsprop_wd()
    graph_rmsprop_momentum()
    graph_adam_betas()
