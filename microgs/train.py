import torch
import render
import gaussian
import utils
import camera
import raytracer
import random
import argparse

torch.set_default_dtype(torch.float64)

def train(seed=42, beta1=0.9, beta2=0.999, N_iters=400, N_cams=32,
          lr=0.05, H=64, W_img=64, N_gauss=3, N_target_gauss=5,
          target="gaussians", log_every=100):
    # beta1: momentum (v <- v * b1 + (1-b1) * g); b1=0 is no momentum
    # beta2: RMS prop scaling
    torch.manual_seed(seed)
    random.seed(seed)
    bg=torch.ones(3)

    ring = camera.camera_ring(H=H, W_img=W_img, N=N_cams)
    cams = [{**ring, "cam_rot": R, "cam_trans": t}
            for R, t in zip(ring["cam_rot"], ring["cam_trans"])]

    if target == "spheres":
        targets = [raytracer.spheres(c) for c in cams]
    elif target == "gaussians":
        with torch.no_grad():
            p_targets = gaussian.make_random(N=N_target_gauss)
            targets = [render.render(p_targets, cam, H, W_img, bg) for cam in cams]
    else:
        raise ValueError(f"unknown target: {target!r}")

    # Starting gaussians, randomly initialized:
    p = gaussian.make_random(N=N_gauss)

    initial_imgs = [render.render(p, cam, H, W_img, bg).detach() for cam in cams]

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
    p.add_argument("--log-every", type=int, default=100, help="print loss every N iters")
    return p.parse_args(argv)

if __name__ == "__main__":
    train(**vars(parse_args()))
