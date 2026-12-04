import torch
import render
import gaussian
import utils
import camera
import raytracer
import random
import argparse
import newtons

torch.set_default_dtype(torch.float64)

def train(seed=42, beta1=0.9, beta2=0.999, N_iters=400, N_cams=32,
          lr=0.05, H=64, W_img=64, N_gauss=3, N_target_gauss=5,
          target="gaussians", log_every=100, optimization_method="ADAM",
          rms_weight_decay=0, rms_momentum=0, N_spheres=3, sphere_seed=None,
          sphere_radius=0.5, sphere_radius_std=0.15, sphere_pos_std=0.7,
          newton_damping=1e-4, newton_max_ls=20):
    # beta1: momentum (v <- v * b1 + (1-b1) * g); b1=0 is no momentum
    # beta2: RMS prop scaling
    torch.manual_seed(seed)
    random.seed(seed)
    bg=torch.ones(3)

    ring = camera.camera_ring(H=H, W_img=W_img, N=N_cams)
    cams = [{**ring, "cam_rot": R, "cam_trans": t}
            for R, t in zip(ring["cam_rot"], ring["cam_trans"])]

    if target == "spheres":
        # Build the scene once so every view sees the same spheres
        scene = raytracer.make_random_spheres(
            N=N_spheres, seed=seed if sphere_seed is None else sphere_seed,
            mean_radius=sphere_radius, radius_std=sphere_radius_std, pos_std=sphere_pos_std)
        targets = [raytracer.spheres(c, scene=scene) for c in cams]
    elif target == "gaussians":
        with torch.no_grad():
            p_targets = gaussian.make_random(N=N_target_gauss)
            targets = [render.render(p_targets, cam, H, W_img, bg) for cam in cams]
    else:
        raise ValueError(f"unknown target: {target!r}")

    # Starting gaussians, randomly initialized:
    p = gaussian.make_random(N=N_gauss)

    initial_imgs = [render.render(p, cam, H, W_img, bg).detach() for cam in cams]

    if (optimization_method == "ADAM"):
        # fit the Gaussian with ADAM:
        opt = torch.optim.Adam(p.values(), lr=lr, betas=(beta1, beta2))
        order = []
        for it in range(N_iters):
            if not order:
                order = list(range(N_cams))
                random.shuffle(order)
            i = order.pop()
            cam = cams[i]
            target = targets[i]

            # Reset the grads so that previous addition doesnt stack
            opt.zero_grad()

            loss = ((render.render(p, cam, H, W_img, bg) - target) ** 2).mean()
            loss.backward()
            opt.step()

            if it % log_every == 0 or it == (N_iters-1):
                print(f"iter {it:3d}  loss {loss.item():.2e}")
    elif (optimization_method == "RMSProp"):
        # Fit Gaussians with RMSProp
        # Adapted from Ryan's solution for Adam
        opt = torch.optim.RMSprop(p.values(), lr=lr, weight_decay=rms_weight_decay, momentum=rms_momentum);
        order = []
        for it in range(N_iters):
            if not order:
                order = list(range(N_cams))
                random.shuffle(order)
            i = order.pop();
            cam = cams[i]
            target = targets[i];

            opt.zero_grad()

            loss = ((render.render(p, cam, H, W_img, bg) - target) ** 2).mean()
            loss.backward()
            opt.step()

            if it % log_every == 0 or it == (N_iters-1):
                print(f"iter {it:3d} loss {loss.item():.2e}")
    elif (optimization_method == "Newton"):
        # Fit Gaussians with damped Newton's method (exact Hessian + line search)
        opt = newtons.Newton(p.values(), damping=newton_damping, max_ls=newton_max_ls)
        order = []
        for it in range(N_iters):
            if not order:
                order = list(range(N_cams))
                random.shuffle(order)
            i = order.pop()
            cam = cams[i]
            target = targets[i]

            def closure():
                return ((render.render(p, cam, H, W_img, bg) - target) ** 2).mean()

            loss = opt.step(closure)

            if it % log_every == 0 or it == (N_iters-1):
                s = opt.state["last"]
                print(f"iter {it:3d} loss {loss.item():.2e}  "
                      f"damping {s['damping']:.1e}  step {s['step']:.3g}")
    else:
        raise ValueError(f"unknown optimization_method: {optimization_method!r}")

    final_imgs = [render.render(p, cam, H, W_img, bg).detach() for cam in cams]
    
    mse1 = ((final_imgs[0] - targets[0]) ** 2).mean()
    psnr = -10 * torch.log10(mse1)
    print(f"Uncompressed baseline PSNR for image 1: {psnr.item():.2f} dB")

    #utils.export_results_single(initial_imgs[0], final_imgs[0], targets[0])
    utils.export_results(initial_imgs, final_imgs, targets)

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fit 3D Gaussians to multi-view targets.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--iters", dest="N_iters", type=int, default=400, help="number of training iterations")
    p.add_argument("--cams", dest="N_cams", type=int, default=32, help="cameras on the ring")
    p.add_argument("--lr", type=float, default=0.05, help="Adam learning rate")
    p.add_argument("--beta1", type=float, default=0.9, help="Adam momentum; 0 = no momentum")
    p.add_argument("--beta2", type=float, default=0.999, help="Adam RMS-prop decay")
    p.add_argument("--height", dest="H", type=int, default=64, help="image height (px)")
    p.add_argument("--width", dest="W_img", type=int, default=64, help="image width (px)")
    p.add_argument("--gaussians", dest="N_gauss", type=int, default=3,
                   help="number of Gaussians to optimize")
    p.add_argument("--target-gaussians", dest="N_target_gauss", type=int, default=5,
                   help="number of Gaussians in the target scene (--target gaussians)")
    p.add_argument("--target", choices=["gaussians", "spheres"], default="gaussians", help="target scene type")
    p.add_argument("--spheres", dest="N_spheres", type=int, default=3,
                   help="number of spheres in the target scene (--target spheres)")
    p.add_argument("--sphere-seed", type=int, default=None,
                   help="RNG seed for the sphere scene (defaults to --seed)")
    p.add_argument("--sphere-radius", type=float, default=0.5, help="mean sphere radius")
    p.add_argument("--sphere-radius-std", type=float, default=0.15, help="std dev of sphere radius")
    p.add_argument("--sphere-pos-std", type=float, default=0.7,
                   help="std dev of sphere centers around the origin")
    p.add_argument("--log-every", type=int, default=100, help="print loss every N iters")
    p.add_argument("--optimization_method", type=str, default="ADAM", help="Which method to use (ADAM, RMSProp, Newton accepted)")
    p.add_argument("--rms_weight_decay", type=float, default=0, help="L2 penalty weight decay for RMSProp")
    p.add_argument("--rms_momentum", type=float, default=0, help="Momentum/memory for RMSProp")
    p.add_argument("--newton_damping", type=float, default=1e-4, help="Initial Hessian damping (lambda) for Newton")
    p.add_argument("--newton_max_ls", type=int, default=20, help="Max backtracking line-search steps for Newton")
    return p.parse_args(argv)

if __name__ == "__main__":
    train(**vars(parse_args()))
