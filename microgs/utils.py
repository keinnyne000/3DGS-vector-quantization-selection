import torch
import render

def export_results_single(initial_img, final_img, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    for a, im, t in zip(ax, [initial_img, final_img, target],
                        ["Initial", "Post-Training", "Target"]):
        a.imshow(im.clamp(0, 1).numpy()); a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.savefig("render.png", dpi=120)
    print("render.png")

def log_finite_compare(p, cam, H, W_img, bg, target, eps=1e-6):
    # Compare with Finite Differences:
    loss = ((render.render(p, cam, H, W_img, bg) - target) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        p["mu"] += eps
        top = ((render.render(p, cam, H, W_img, bg) - target) ** 2).mean()
        p["mu"] -= 2 * eps
        bot = ((render.render(p, cam, H, W_img, bg) - target) ** 2).mean()
        p["mu"] += eps
    print(f"autograd:{p['mu'].grad[0].item():.6e}, finite diff:{((top-bot)/(2*eps)).item():.6e}")

# CLAUDE-GENERATED (ALL BELOW THIS POINT)
import os
import numpy as np
from PIL import Image, ImageDraw

def _to_numpy(img):
    """Convert a torch tensor or array image to float numpy (H, W, 3) in [0, 1]."""
    if hasattr(img, "detach"):
        img = img.detach().cpu().numpy()
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:  # grayscale
        img = np.repeat(img[..., None], 3, axis=-1)
    elif img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))  # (C, H, W) -> (H, W, C)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    return np.clip(img, 0.0, 1.0)


def _to_uint8(img, scale=1):
    arr = (_to_numpy(img) * 255.0 + 0.5).astype(np.uint8)
    if scale > 1:  # nearest-neighbour upscale so tiny renders stay crisp
        arr = arr.repeat(scale, axis=0).repeat(scale, axis=1)
    return arr


def _psnr(mse):
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def export_results(result, out_dir="results",
                   scale=4, cams_per_row=8, gap=4, gif_ms=120):
    """
    Save a visual + numeric summary of the optimisation.

    `result` is the dict returned by train.train(); uses its initial_imgs,
    final_imgs, targets, losses and full_losses entries.

    Writes to `out_dir`:
      comparison.png  grid of views; each block has rows initial / final / target
      turntable.gif   animation over the cameras, initial | final | target side by side
      metrics.txt     per-camera MSE and PSNR before and after fitting
      losses.txt      optimizer loss per step, then full-view losses if recorded

    Images may be torch tensors or arrays, shaped (H, W, 3) or (3, H, W), values in [0, 1].
    """
    initial_imgs, final_imgs, targets = \
        result["initial_imgs"], result["final_imgs"], result["targets"]
    assert len(initial_imgs) == len(final_imgs) == len(targets), \
        "initial_imgs, final_imgs and targets must have the same length"
    n = len(targets)
    if n == 0:
        raise ValueError("export_results: no images to export")
    os.makedirs(out_dir, exist_ok=True)

    rows = [("initial", initial_imgs), ("final", final_imgs), ("target", targets)]
    tiles = {name: [_to_uint8(im, scale) for im in imgs] for name, imgs in rows}
    th, tw = tiles["target"][0].shape[:2]

    # ---- comparison grid -------------------------------------------------
    label_w = 60
    cols = min(cams_per_row, n)
    n_blocks = (n + cols - 1) // cols
    block_h = 3 * th + 2 * gap
    grid_w = label_w + cols * tw + (cols - 1) * gap
    grid_h = n_blocks * block_h + (n_blocks - 1) * 3 * gap
    grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    for b in range(n_blocks):
        y0 = b * (block_h + 3 * gap)
        for r, (name, _) in enumerate(rows):
            y = y0 + r * (th + gap)
            draw.text((4, y + th // 2 - 6), name, fill=(0, 0, 0))
            for c in range(cols):
                i = b * cols + c
                if i >= n:
                    break
                x = label_w + c * (tw + gap)
                grid.paste(Image.fromarray(tiles[name][i]), (x, y))
    grid_path = os.path.join(out_dir, "comparison.png")
    grid.save(grid_path)

    # ---- turntable gif ---------------------------------------------------
    frames = []
    for i in range(n):
        row = [tiles[name][i] for name, _ in rows]
        sep = np.full((th, gap, 3), 255, dtype=np.uint8)
        frames.append(Image.fromarray(np.concatenate(
            [row[0], sep, row[1], sep, row[2]], axis=1)))
    gif_path = os.path.join(out_dir, "turntable.gif")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=gif_ms, loop=0)

    # ---- metrics -----------------------------------------------------------
    lines = [f"{'cam':>4} {'mse_init':>10} {'mse_final':>10} {'psnr_init':>10} {'psnr_final':>10}"]
    mse_i_all, mse_f_all = [], []
    for i in range(n):
        t = _to_numpy(targets[i])
        mse_i = float(np.mean((_to_numpy(initial_imgs[i]) - t) ** 2))
        mse_f = float(np.mean((_to_numpy(final_imgs[i]) - t) ** 2))
        mse_i_all.append(mse_i)
        mse_f_all.append(mse_f)
        lines.append(f"{i:>4} {mse_i:>10.2e} {mse_f:>10.2e} "
                     f"{_psnr(mse_i):>10.2f} {_psnr(mse_f):>10.2f}")
    mi, mf = float(np.mean(mse_i_all)), float(np.mean(mse_f_all))
    summary = (f"mean MSE  {mi:.2e} -> {mf:.2e}   "
               f"mean PSNR {_psnr(mi):.2f} dB -> {_psnr(mf):.2f} dB")
    lines += ["", summary]
    metrics_path = os.path.join(out_dir, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- loss history ------------------------------------------------------
    losses_path = os.path.join(out_dir, "losses.txt")
    with open(losses_path, "w") as f:
        f.write("# step loss (optimizer loss, step = iteration index)\n")
        f.writelines(f"{i} {l:.6e}\n" for i, l in enumerate(result["losses"]))
        if result.get("full_losses"):
            f.write("\n# step full_loss (mean over all views, after `step` optimizer steps)\n")
            f.writelines(f"{k} {v:.6e}\n" for k, v in sorted(result["full_losses"].items()))

    print(f"Uncompressed baseline PSNR for image 1: {_psnr(mse_f_all[0]):.2f} dB")
    print(summary)
    print(f"saved {grid_path}, {gif_path}, {metrics_path}, {losses_path}")
    return {"comparison": grid_path, "gif": gif_path, "metrics": metrics_path,
            "losses": losses_path,
            "mse_initial": mse_i_all, "mse_final": mse_f_all}
