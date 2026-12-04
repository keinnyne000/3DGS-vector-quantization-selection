"""
DISCLAIMER: CLAUDE-GENERATED

Camera convention: OpenCV (x right, y down, z forward), pinhole intrinsics,
w2c given as x_cam = cam_rot @ x_world + cam_trans.

Usage:
    import camera, raytracer
    cam   = camera.default_camera(H, W)
    image = raytracer.spheres(cam)              # (H, W, 3), float in [0, 1]

    # Random scene: generate ONCE, then reuse for every camera
    scene, bg = raytracer.make_random_spheres(N=8, seed=0, floor=True, random_bg=True)
    image = raytracer.spheres(cam, scene=scene, bg=bg)
"""
import torch


# --------------------------------------------------------------------------
# Default scene
# --------------------------------------------------------------------------
SPHERES = [
    # center               radius  color (RGB, 0-1)
    (torch.tensor([ 0.0, 0.0,  0.0]), 0.8, torch.tensor([0.90, 0.20, 0.20])),  # red
    (torch.tensor([ 1.3, -0.3, 0.6]), 0.5, torch.tensor([0.20, 0.45, 0.95])),  # blue
    (torch.tensor([-1.1, 0.2, -0.7]), 0.6, torch.tensor([0.25, 0.80, 0.30])),  # green
]

# 12-step color wheel: primaries, secondaries, and the tertiaries between them
PALETTE = torch.tensor([
    [0.9, 0.1, 0.1],  # red
    [0.9, 0.5, 0.1],  # orange
    [0.9, 0.9, 0.1],  # yellow
    [0.5, 0.9, 0.1],  # chartreuse
    [0.1, 0.9, 0.1],  # green
    [0.1, 0.9, 0.5],  # spring green
    [0.1, 0.9, 0.9],  # cyan
    [0.1, 0.5, 0.9],  # azure
    [0.1, 0.1, 0.9],  # blue
    [0.5, 0.1, 0.9],  # violet
    [0.9, 0.1, 0.9],  # magenta
    [0.9, 0.1, 0.5],  # rose
])


def make_random_spheres(N=3, seed=0, mean_radius=0.5, radius_std=0.15,
                        pos_std=0.7, min_radius=0.05, floor=False, floor_y=None,
                        floor_radius=1000.0, random_bg=False):
    """Random scene in the same [(center, radius, color), ...] format as SPHERES.

    Returns (scene, bg): bg is an RGB tensor to pass as spheres(..., bg=bg).

    Centers ~ N(0, pos_std^2 I); radii ~ N(mean_radius, radius_std^2) clamped
    at min_radius. Spheres may overlap. Uses a local generator so it never
    touches the global torch RNG.

    floor=True appends one huge sphere (radius floor_radius) whose top sits at
    y = floor_y (+y is world up), acting as a ground plane. floor_y defaults to
    the lowest sphere bottom, so every sphere rests on or above the ground.

    Colors: the background (if random_bg, else white) is drawn from PALETTE
    first and removed, then the floor color (if floor) is drawn and removed,
    then each sphere draws from what is left. So the background, floor and
    spheres never share a color (spheres may share with each other). Positions
    and radii are drawn before any color, so they don't depend on the flags.
    """
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(N, 3, generator=g) * pos_std
    radii = (mean_radius + radius_std * torch.randn(N, generator=g)).clamp(min=min_radius)

    remaining = list(range(len(PALETTE)))
    def take():
        return remaining.pop(torch.randint(len(remaining), (1,), generator=g).item())

    bg = PALETTE[take()].clone() if random_bg else torch.ones(3, dtype=PALETTE.dtype)
    floor_color = PALETTE[take()] if floor else None
    colors = PALETTE[remaining][torch.randint(len(remaining), (N,), generator=g)]

    scene = [(c, float(r), col) for c, r, col in zip(centers, radii, colors)]
    if floor:
        top = float(floor_y) if floor_y is not None else float((centers[:, 1] - radii).min())
        scene.append((torch.tensor([0.0, top - floor_radius, 0.0]), float(floor_radius), floor_color))
    return scene, bg


LIGHT_DIR = (0.5, 1.0, 0.3)   # direction TOWARD the light (normalized internally)
AMBIENT = 0.15


# --------------------------------------------------------------------------
# Rays: pixel -> camera space -> world space
# --------------------------------------------------------------------------
def generate_rays(cam, H, W):
    """Return origins and unit directions, each (H, W, 3)."""
    R = cam["cam_rot"]                           # (3, 3)
    dtype, dev = R.dtype, R.device
    t = cam["cam_trans"].to(dev, dtype)          # (3,)
    fx, fy = float(cam["focal_x"]), float(cam["focal_y"])
    cx, cy = float(cam["cx"]), float(cam["cy"])

    # Pixel centers (+0.5), v = row (down), u = column (right)
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=dtype) + 0.5,
                          torch.arange(W, device=dev, dtype=dtype) + 0.5, indexing="ij")

    # Camera-space directions (OpenCV: +z forward, +y down)
    d_cam = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], dim=-1)
    d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True)

    # Camera -> world: inverse rotation is R^T. For row vectors, d_world = d_cam @ R
    assert d_cam.dtype == R.dtype and d_cam.device == R.device
    d_world = d_cam @ R

    # Camera center: R x + t = 0  =>  x = -R^T t
    origin = -R.T @ t
    return origin.expand(H, W, 3), d_world


# --------------------------------------------------------------------------
# Ray/sphere intersection (works on any leading shape)
# --------------------------------------------------------------------------
def intersect_spheres(o, d, scene, eps=1e-4):
    """Return (nearest hit distance s, index of sphere hit). s = inf where nothing is hit."""
    best_s = torch.full(o.shape[:-1], float("inf"), dtype=o.dtype, device=o.device)
    best_i = torch.full(o.shape[:-1], -1, dtype=torch.long, device=o.device)
    for i, (c, rad, _) in enumerate(scene):
        # |o + s d - c|^2 = rad^2 with |d| = 1  ->  s^2 + 2 b s + cc = 0
        oc = o - c
        b = (oc * d).sum(-1)
        cc = (oc * oc).sum(-1) - rad ** 2
        disc = b * b - cc
        hit = disc >= 0
        sq = torch.sqrt(disc.clamp(min=0))
        s_near = -b - sq
        s_far = -b + sq
        s = torch.where(s_near > eps, s_near, s_far)     # use far root if we start inside
        valid = hit & (s > eps) & (s < best_s)
        best_s = torch.where(valid, s, best_s)
        best_i = torch.where(valid, torch.full_like(best_i, i), best_i)
    return best_s, best_i


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def spheres(cam, H=None, W=None, scene=SPHERES, bg=(1.0, 1.0, 1.0),
            shadows=True, light_dir=LIGHT_DIR, ambient=AMBIENT):

    assert cam["cam_rot"].shape == (3, 3), "spheres() takes a single camera"
    H = H or int(round(2 * float(cam["cy"])))
    W = W or int(round(2 * float(cam["cx"])))

    dev, dtype = cam["cam_rot"].device, cam["cam_rot"].dtype
    scene = [(c.to(dev, dtype), r, col.to(dev, dtype)) for c, r, col in scene]
    L = torch.as_tensor(light_dir, dtype=dtype, device=dev)
    L = L / L.norm()

    o, d = generate_rays(cam, H, W)
    s, idx = intersect_spheres(o, d, scene)
    img = torch.as_tensor(bg, dtype=dtype, device=dev).expand(*idx.shape, 3).clone()

    for i, (c, rad, color) in enumerate(scene):
        mask = idx == i
        if not mask.any():
            continue
        p = o[mask] + s[mask, None] * d[mask]        # hit points
        n = (p - c) / rad                            # surface normals
        lambert = (n * L).sum(-1).clamp(min=0)

        if shadows:
            # Shadow ray toward the light; offset start point to avoid self-hit
            so = p + 1e-3 * n
            s_sh, _ = intersect_spheres(so, L.expand_as(so), scene)
            lambert = torch.where(torch.isfinite(s_sh), torch.zeros_like(lambert), lambert)

        shade = ambient + (1 - ambient) * lambert
        img[mask] = color * shade[:, None]

    return img.clamp(0, 1)


if __name__ == "__main__":
    import math
    import os
    from PIL import Image
    import camera

    H = W = 256
    ring = camera.camera_ring(H, W, N=24, radius=5.5, height=0.5)
    images = [spheres({**ring, "cam_rot": R, "cam_trans": t})
              for R, t in zip(ring["cam_rot"], ring["cam_trans"])]

    os.makedirs("renders", exist_ok=True)
    cols = 8
    rows = math.ceil(len(images) / cols)
    grid = torch.ones(rows * H, cols * W, 3)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        grid[r * H:(r + 1) * H, c * W:(c + 1) * W] = im
    Image.fromarray((grid * 255).round().byte().numpy()).save("raytracer_out.png")
    print(f"Rendered {len(images)} views -> raytracer_out.png")
