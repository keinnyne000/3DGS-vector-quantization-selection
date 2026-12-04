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
          newton_damping=1e-4, newton_max_ls=20, loss_mode="stochastic",
          lbfgs_lr=1.0, lbfgs_max_iter=20, lbfgs_history=100,
          lbfgs_line_search="strong_wolfe", floor=False, floor_y=None,
          random_bg=False):
    # beta1: momentum (v <- v * b1 + (1-b1) * g); b1=0 is no momentum
    # beta2: RMS prop scaling
    torch.manual_seed(seed)
    random.seed(seed)
    ring = camera.camera_ring(H=H, W_img=W_img, N=N_cams)
    cams = [{**ring, "cam_rot": R, "cam_trans": t}
            for R, t in zip(ring["cam_rot"], ring["cam_trans"])]

    if target == "spheres":
        # Build the scene once so every view sees the same spheres
        # bg, floor and sphere colors are drawn without overlap (see make_random_spheres)
        scene, bg = raytracer.make_random_spheres(
            N=N_spheres, seed=seed if sphere_seed is None else sphere_seed,
            mean_radius=sphere_radius, radius_std=sphere_radius_std, pos_std=sphere_pos_std,
            floor=floor, floor_y=floor_y, random_bg=random_bg)
        bg = bg.to(torch.get_default_dtype())
        targets = [raytracer.spheres(c, scene=scene, bg=bg) for c in cams]
    elif target == "gaussians":
        bg = torch.ones(3)
        if random_bg:
            # Local generator so the global RNG (and thus the Gaussian init) is untouched
            g = torch.Generator().manual_seed(seed)
            k = torch.randint(len(raytracer.PALETTE), (1,), generator=g).item()
            bg = raytracer.PALETTE[k].clone().to(torch.get_default_dtype())
        with torch.no_grad():
            p_targets = gaussian.make_random(N=N_target_gauss)
            targets = [render.render(p_targets, cam, H, W_img, bg) for cam in cams]
    else:
        raise ValueError(f"unknown target: {target!r}")
    if random_bg:
        print(f"background color: {bg.tolist()}")

    # Starting gaussians, randomly initialized:
    p = gaussian.make_random(N=N_gauss)

    initial_imgs = [render.render(p, cam, H, W_img, bg).detach() for cam in cams]

    def view_loss(i):
        return ((render.render(p, cams[i], H, W_img, bg) - targets[i]) ** 2).mean()

    # stochastic: one view per iter, drawn from a reshuffled order each epoch.
    # full: every iter uses the mean loss over all views (deterministic objective).
    order = []
    def next_views():
        if loss_mode == "full":
            return range(N_cams)
        if not order:
            order.extend(range(N_cams))
            random.shuffle(order)
        return [order.pop()]

    def make_closure(views):
        return lambda: sum(view_loss(i) for i in views) / len(views)

    if optimization_method == "ADAM":
        opt = torch.optim.Adam(p.values(), lr=lr, betas=(beta1, beta2))
    elif optimization_method == "RMSProp":
        opt = torch.optim.RMSprop(p.values(), lr=lr, weight_decay=rms_weight_decay, momentum=rms_momentum)
    elif optimization_method == "Newton":
        # Damped Newton's method (exact Hessian + Armijo line search)
        opt = newtons.Newton(p.values(), damping=newton_damping, max_ls=newton_max_ls)
    elif optimization_method == "LBFGS":
        opt = torch.optim.LBFGS(p.values(), lr=lbfgs_lr, max_iter=lbfgs_max_iter,
                                history_size=lbfgs_history,
                                line_search_fn=None if lbfgs_line_search == "none" else lbfgs_line_search)
        if loss_mode == "stochastic":
            # Curvature history persists across steps, so changing views mixes objectives
            print("warning: L-BFGS assumes a fixed objective; prefer --loss-mode full")
    else:
        raise ValueError(f"unknown optimization_method: {optimization_method!r}")

    for it in range(N_iters):
        closure = make_closure(next_views())

        if optimization_method == "Newton":
            # Newton's closure must not call backward()/zero_grad()
            loss = opt.step(closure)
        elif optimization_method == "LBFGS":
            # L-BFGS re-evaluates the closure several times per step; views stay fixed
            def lbfgs_closure():
                opt.zero_grad()
                l = closure()
                if l.requires_grad:  # no graph if no gaussian is visible in the view(s)
                    l.backward()
                return l
            loss = opt.step(lbfgs_closure)  # loss at the start of the step
        else:
            opt.zero_grad()
            loss = closure()
            loss.backward()
            opt.step()

        if it % log_every == 0 or it == (N_iters-1):
            msg = f"iter {it:3d}  loss {loss.item():.2e}"
            if optimization_method == "Newton":
                s = opt.state["last"]
                msg += f"  damping {s['damping']:.1e}  step {s['step']:.3g}"
            elif optimization_method == "LBFGS":
                s = opt.state[opt._params[0]]
                msg += f"  func_evals {s['func_evals']}  n_iter {s['n_iter']}"
            print(msg)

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
    p.add_argument("--optimization_method", type=str, default="ADAM", help="Which method to use (ADAM, RMSProp, Newton, LBFGS accepted)")
    p.add_argument("--rms_weight_decay", type=float, default=0, help="L2 penalty weight decay for RMSProp")
    p.add_argument("--rms_momentum", type=float, default=0, help="Momentum/memory for RMSProp")
    p.add_argument("--newton_damping", type=float, default=1e-4, help="Initial Hessian damping (lambda) for Newton")
    p.add_argument("--newton_max_ls", type=int, default=20, help="Max backtracking line-search steps for Newton")
    p.add_argument("--lbfgs_lr", type=float, default=1.0, help="Step size for L-BFGS (1.0 is natural with strong_wolfe)")
    p.add_argument("--lbfgs_max_iter", type=int, default=20, help="Max inner L-BFGS iterations per outer iter")
    p.add_argument("--lbfgs_history", type=int, default=100, help="L-BFGS curvature history size")
    p.add_argument("--lbfgs_line_search", choices=["strong_wolfe", "none"], default="strong_wolfe",
                   help="L-BFGS line search")
    p.add_argument("--loss-mode", dest="loss_mode", choices=["stochastic", "full"], default="stochastic",
                   help="stochastic: one random view per iter; full: mean loss over all views per iter")
    p.add_argument("--floor", action="store_true",
                   help="add a large ground sphere under the scene (--target spheres)")
    p.add_argument("--floor-y", dest="floor_y", type=float, default=None,
                   help="height of the floor's top surface (defaults to lowest sphere bottom)")
    p.add_argument("--random-bg", dest="random_bg", action="store_true",
                   help="random background color from the sphere palette (default white)")
    return p.parse_args(argv)

if __name__ == "__main__":
    train(**vars(parse_args()))
