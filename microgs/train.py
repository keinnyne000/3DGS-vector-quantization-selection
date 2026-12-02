import torch
import render
import gaussian
import utils
import camera
import raytracer
import random

torch.set_default_dtype(torch.float64)

def train():
    torch.manual_seed(42)
    N_iters = 400
    H, W_img = 64, 64
    bg=torch.ones(3)
    N_cams = 32

    ring = camera.camera_ring(H=H, W_img=W_img, N=N_cams)
    cams = [{**ring, "cam_rot": R, "cam_trans": t}
            for R, t in zip(ring["cam_rot"], ring["cam_trans"])]

    # (a) SET TARGETS AS SPHERES
    targets = [raytracer.spheres(c) for c in cams]

    # (b) SET TARGETS AS GAUSSIANS (comment these in/out to set targets as gaussians)
    with torch.no_grad():
       p_targets = gaussian.make_random(N=5)
       targets = [render.render(p_targets, cam, H, W_img, bg) for cam in cams]

    # Starting gaussians, randomly initialized:
    p = gaussian.make_random(N=3);

    initial_imgs = [render.render(p, cam, H, W_img, bg).detach() for cam in cams]

    # fit the Gaussian with ADAM:
    opt = torch.optim.Adam(p.values(), lr=0.05)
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

        if it % 100 == 0 or it == (N_iters-1):
            print(f"iter {it:3d}  loss {loss.item():.2e}")

    final_imgs = [render.render(p, cam, H, W_img, bg).detach() for cam in cams]
    
    mse1 = ((final_imgs[0] - targets[0]) ** 2).mean()
    psnr = -10 * torch.log10(mse1)
    print(f"Uncompressed baseline PSNR for image 1: {psnr.item():.2f} dB")

    #utils.export_results_single(initial_imgs[0], final_imgs[0], targets[0])
    utils.export_results(initial_imgs, final_imgs, targets)

if __name__ == "__main__":
    train()
