import torch
import render
import gaussian
import utils
import camera
import raytracer
import random
import argparse
import newtons
import time

torch.set_default_dtype(torch.float64)

def train(seed=42, beta1=0.9, beta2=0.999, N_iters=400, N_cams=32,
          lr=0.05, H=64, W_img=64, N_gauss=3, N_target_gauss=5,
          target="gaussians", log_every=100, optimization_method="ADAM",
          rms_weight_decay=0, rms_momentum=0, N_spheres=3, sphere_seed=None,
          sphere_radius=0.5, sphere_radius_std=0.15, sphere_pos_std=0.7,
          newton_damping=1e-4, newton_max_ls=20, loss_mode="stochastic",
          lbfgs_t0=None, lbfgs_history=10, lbfgs_c2=0.9,
          cg_t0=None, cg_restart_every=None, cg_powell=0.2, cg_c2=0.1,
          wolfe_c1=1e-4, wolfe_max_ls=25, wolfe_max_step=1e3,
          floor=False, floor_y=None,
          random_bg=False, snapshot_steps=(), snapshot_cams=None,
          eval_full_every=None, armijo_t0=None, armijo_max_step=10.0,
          armijo_grow=2.0, armijo_c=1e-4, armijo_shrink=0.5, armijo_max_ls=20,
          hessian_every=None, hessian_max_params=2000):
    # Returns a dict with the loss history, targets and renders (see end of function).
    # Step k = parameters after k optimizer steps: 0 is the init, N_iters the final fit.
    # snapshot_steps: steps in [0, N_iters] at which to render snapshot_cams (None = all)
    # eval_full_every: if set, record the mean loss over all views every k steps (+ last)
    # hessian_every: if set, record the eigenvalues of the full-loss Hessian every k steps
    #   (+ last); costs one backward pass per parameter, skipped above hessian_max_params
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

    snapshot_steps = sorted(set(snapshot_steps))
    bad = [s for s in snapshot_steps if not 0 <= s <= N_iters]
    if bad:
        raise ValueError(f"snapshot_steps outside [0, {N_iters}]: {bad}")
    snapshot_cams = list(range(N_cams)) if snapshot_cams is None else list(snapshot_cams)

    def view_loss(i):
        return ((render.render(p, cams[i], H, W_img, bg) - targets[i]) ** 2).mean()

    def render_views(idxs):
        with torch.no_grad():
            return [render.render(p, cams[i], H, W_img, bg).detach() for i in idxs]

    def full_loss():
        with torch.no_grad():
            return (sum(view_loss(i) for i in range(N_cams)) / N_cams).item()

    n_params = sum(v.numel() for v in p.values())
    if hessian_every and n_params > hessian_max_params:
        print(f"warning: {n_params} params > hessian_max_params={hessian_max_params}; "
              "skipping Hessian spectra")
        hessian_every = None

    def spectrum():
        # Full objective (all views), whatever loss_mode the optimizer uses
        _, _, Hm = newtons.hessian(list(p.values()),
                                   lambda: sum(view_loss(i) for i in range(N_cams)) / N_cams)
        if Hm is None:
            return torch.full((n_params,), float("nan"))
        return torch.linalg.eigvalsh(Hm)

    losses, full_losses, snapshots, spectra = [], {}, {}, {}
    def record(step):
        if step in snapshot_steps:
            snapshots[step] = render_views(snapshot_cams)
        if eval_full_every and (step % eval_full_every == 0 or step == N_iters):
            full_losses[step] = full_loss()
        if hessian_every and (step % hessian_every == 0 or step == N_iters):
            spectra[step] = spectrum()

    initial_imgs = render_views(range(N_cams))
    record(0)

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

    # run_time: optimizer setup + steps, excluding record()/logging overhead
    t_start, eval_time = time.perf_counter(), 0.0
    if optimization_method == "ADAM":
        opt = torch.optim.Adam(p.values(), lr=lr, betas=(beta1, beta2))
    elif optimization_method == "RMSProp":
        opt = torch.optim.RMSprop(p.values(), lr=lr, weight_decay=rms_weight_decay, momentum=rms_momentum)
    elif optimization_method == "GD":
        # Plain gradient descent: theta <- theta - lr * g
        opt = torch.optim.SGD(p.values(), lr=lr)
    elif optimization_method == "Newton":
        # Damped Newton's method (exact Hessian + Armijo line search)
        opt = newtons.Newton(p.values(), damping=newton_damping, max_ls=newton_max_ls)
    elif optimization_method == "ArmijoGD":
        # GD with Armijo backtracking: adaptive global step, shared by all coordinates
        opt = newtons.ArmijoGD(p.values(), t0=lr if armijo_t0 is None else armijo_t0,
                               max_step=armijo_max_step, grow=armijo_grow, armijo_c=armijo_c,
                               ls_shrink=armijo_shrink, max_ls=armijo_max_ls)
        if loss_mode == "stochastic":
            # The line search only guarantees decrease on the sampled view
            print("warning: Armijo guarantees decrease only on the sampled view; prefer --loss-mode full")
    elif optimization_method == "FRCG":
        # Fletcher-Reeves nonlinear CG with restarts, strong-Wolfe line search (c2 < 1/2)
        opt = newtons.FletcherReeves(p.values(), t0=lr if cg_t0 is None else cg_t0,
                                     restart_every=cg_restart_every, powell=cg_powell,
                                     c1=wolfe_c1, c2=cg_c2, max_ls=wolfe_max_ls,
                                     max_step=wolfe_max_step)
    elif optimization_method == "LBFGS":
        # Two-loop L-BFGS, one iteration per step, strong-Wolfe line search
        opt = newtons.LBFGS(p.values(), t0=lr if lbfgs_t0 is None else lbfgs_t0,
                            history=lbfgs_history, c1=wolfe_c1, c2=lbfgs_c2,
                            max_ls=wolfe_max_ls, max_step=wolfe_max_step)
    else:
        raise ValueError(f"unknown optimization_method: {optimization_method!r}")
    if optimization_method in ("FRCG", "LBFGS") and loss_mode == "stochastic":
        # Direction/curvature history persists across steps, so changing views mixes objectives
        print(f"warning: {optimization_method} assumes a fixed objective; prefer --loss-mode full")

    for it in range(N_iters):
        closure = make_closure(next_views())

        if optimization_method in ("Newton", "ArmijoGD", "FRCG", "LBFGS"):
            # Line-search closures must not call backward()/zero_grad()
            loss = opt.step(closure)
        else:
            opt.zero_grad()
            loss = closure()
            if loss.requires_grad:  # no graph if no gaussian is visible in the view(s)
                loss.backward()
                opt.step()

        losses.append(loss.item())
        t_eval = time.perf_counter()
        record(it + 1)

        if it % log_every == 0 or it == (N_iters-1):
            msg = f"iter {it:3d}  loss {loss.item():.2e}"
            if optimization_method == "Newton":
                s = opt.state["last"]
                msg += f"  damping {s['damping']:.1e}  step {s['step']:.3g}"
            elif optimization_method == "ArmijoGD":
                s = opt.state["last"]
                msg += f"  step {s['step']:.3g}  ls_evals {s['n_ls']}"
            elif optimization_method == "FRCG":
                s = opt.state["last"]
                msg += (f"  step {s['step']:.3g}  ls_evals {s['n_ls']}  beta {s['beta']:.3g}"
                        f"  restarts {opt.state['n_restarts']}")
            elif optimization_method == "LBFGS":
                s = opt.state["last"]
                msg += f"  step {s['step']:.3g}  ls_evals {s['n_ls']}  pairs {s['n_pairs']}"
            print(msg)
        eval_time += time.perf_counter() - t_eval

    run_time = time.perf_counter() - t_start - eval_time
    print(f"{optimization_method} run time: {run_time:.2f}s")

    final_imgs = render_views(range(N_cams))

    return {
        "losses": losses,              # optimizer loss per step (len N_iters)
        "full_losses": full_losses,    # {step: mean loss over all views}
        "targets": targets,
        "initial_imgs": initial_imgs,  # all cams, step 0
        "final_imgs": final_imgs,      # all cams, step N_iters
        "snapshots": snapshots,        # {step: [img per snapshot cam]}
        "snapshot_cams": snapshot_cams,
        "params": {k: v.detach() for k, v in p.items()},
        "bg": bg,
        "run_time": run_time,          # seconds: optimizer setup + N_iters steps, excluding record()/logging
        "spectra": spectra,            # {step: full-loss Hessian eigenvalues, ascending}
    }

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fit 3D Gaussians to multi-view targets.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--iters", dest="N_iters", type=int, default=400, help="number of training iterations")
    p.add_argument("--cams", dest="N_cams", type=int, default=32, help="cameras on the ring")
    p.add_argument("--lr", type=float, default=0.05, help="learning rate (Adam/RMSProp/GD)")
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
    p.add_argument("--optimization-method", type=str, default="GD", help="Which method to use (ADAM, RMSProp, GD, ArmijoGD, Newton, FRCG, LBFGS accepted)")
    p.add_argument("--rms-weight-decay", type=float, default=0, help="L2 penalty weight decay for RMSProp")
    p.add_argument("--rms-momentum", type=float, default=0, help="Momentum/memory for RMSProp")
    p.add_argument("--newton-damping", type=float, default=1e-4, help="Initial Hessian damping (lambda) for Newton")
    p.add_argument("--newton-max-ls", type=int, default=20, help="Max backtracking line-search steps for Newton")
    p.add_argument("--armijo-t0", type=float, default=None,
                   help="ArmijoGD initial trial step (defaults to --lr)")
    p.add_argument("--armijo-max-step", type=float, default=10.0, help="ArmijoGD cap on the trial step")
    p.add_argument("--armijo-grow", type=float, default=2.0,
                   help="ArmijoGD warm start: next trial step = grow * last accepted step")
    p.add_argument("--armijo-c", type=float, default=1e-4, help="Armijo sufficient-decrease constant, in (0, 1)")
    p.add_argument("--armijo-shrink", type=float, default=0.5, help="Armijo backtracking factor, in (0, 1)")
    p.add_argument("--armijo-max-ls", type=int, default=20, help="Max backtracking steps for ArmijoGD")
    p.add_argument("--lbfgs-t0", type=float, default=None,
                   help="L-BFGS trial step while the history is empty (defaults to --lr); otherwise 1")
    p.add_argument("--lbfgs-history", type=int, default=10, help="L-BFGS curvature history size (m)")
    p.add_argument("--lbfgs-c2", type=float, default=0.9, help="L-BFGS strong-Wolfe curvature constant")
    p.add_argument("--cg-t0", type=float, default=None,
                   help="FR-CG trial step after a restart (defaults to --lr)")
    p.add_argument("--cg-restart-every", type=int, default=None,
                   help="FR-CG periodic restart interval (default: number of params)")
    p.add_argument("--cg-powell", type=float, default=0.2,
                   help="FR-CG Powell restart threshold |g.g_prev| >= nu |g|^2 (negative disables)")
    p.add_argument("--cg-c2", type=float, default=0.1,
                   help="FR-CG strong-Wolfe curvature constant (< 0.5 for guaranteed descent)")
    p.add_argument("--wolfe-c1", type=float, default=1e-4, help="Strong-Wolfe sufficient-decrease constant")
    p.add_argument("--wolfe-max-ls", type=int, default=25, help="Max strong-Wolfe trial evaluations per step")
    p.add_argument("--wolfe-max-step", type=float, default=1e3, help="Cap on the strong-Wolfe step size")
    p.add_argument("--loss-mode", dest="loss_mode", choices=["stochastic", "full"], default="stochastic",
                   help="stochastic: one random view per iter; full: mean loss over all views per iter")
    p.add_argument("--floor", action="store_true",
                   help="add a large ground sphere under the scene (--target spheres)")
    p.add_argument("--floor-y", dest="floor_y", type=float, default=None,
                   help="height of the floor's top surface (defaults to lowest sphere bottom)")
    p.add_argument("--random-bg", dest="random_bg", action="store_true",
                   help="random background color from the sphere palette (default white)")
    p.add_argument("--eval-full-every", dest="eval_full_every", type=int, default=None,
                   help="record the mean loss over all views every N iters (saved to losses.txt)")
    p.add_argument("--hessian-every", dest="hessian_every", type=int, default=None,
                   help="record the full-loss Hessian spectrum every N iters (saved to spectrum.txt); "
                        "costs one backward pass per parameter per probe")
    p.add_argument("--hessian-max-params", dest="hessian_max_params", type=int, default=2000,
                   help="skip Hessian spectra above this many parameters")
    return p.parse_args(argv)

if __name__ == "__main__":
    args = vars(parse_args())
    if args["cg_powell"] is not None and args["cg_powell"] < 0:
        args["cg_powell"] = None
    utils.export_results(train(**args))
