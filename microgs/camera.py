import torch
import math

def default_camera(H, W_img):
    return dict(cam_rot=torch.eye(3), cam_trans=torch.tensor([0., 0., 4.]),   # camera 4 units back
                focal_x=60.0, focal_y=60.0, cx=W_img/2, cy=H/2)

def look_at_c2w(eye, center=torch.zeros(3), up=torch.tensor([0., 1., 0.])):
    f = center - eye;                  f = f / f.norm()
    r = torch.linalg.cross(f, up);     r = r / r.norm()
    u = torch.linalg.cross(r, f)
    R = torch.stack([r, -u, f], dim=1)
    c2w = torch.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = eye
    return c2w

# Claude-Generated:
def camera_ring(H, W_img, N=24, radius=3.0, height=0.5):
    angles  = torch.linspace(0, 2 * math.pi, N + 1)[:-1]
    cam_pos = torch.stack([radius * torch.cos(angles),
                           torch.full_like(angles, height),
                           radius * torch.sin(angles)], dim=1)          # (N, 3)

    c2w   = torch.stack([look_at_c2w(p) for p in cam_pos])              # (N, 4, 4)
    R_w2c = c2w[:, :3, :3].transpose(1, 2)                              # (N, 3, 3)
    t_w2c = -(R_w2c @ cam_pos.unsqueeze(-1)).squeeze(-1)                # (N, 3)

    return dict(cam_rot=R_w2c, cam_trans=t_w2c,
                focal_x=60.0, focal_y=60.0, cx=W_img / 2, cy=H / 2)
