import torch

torch.set_default_dtype(torch.float64)

# Claude-Generated: quaternion -> 3x3 rotation matrix
# The quaternion is what is stored and trained per-guassian,
# we need to turn it in to something we can render
def quat_to_rotmat(quat):
    q = quat / quat.norm(dim=-1, keepdim=True)        # normalize: (N, 4)
    w, x, y, z = q.unbind(-1)                         # each (N,)
    R = torch.stack([
        1 - 2*(y*y + z*z),  2*(x*y - w*z),      2*(x*z + w*y),
        2*(x*y + w*z),      1 - 2*(x*x + z*z),  2*(y*z - w*x),
        2*(x*z - w*y),      2*(y*z + w*x),      1 - 2*(x*x + y*y),
    ], dim=-1)                                        # (N, 9)
    return R.reshape(-1, 3, 3)                        # (N, 3, 3)

def covariance(log_scale, quat):
    R = quat_to_rotmat(quat)                          # (N, 3, 3)
    M = R * torch.exp(log_scale)[:, None, :]          # scale column j by s_j
    return M @ M.mT

def project(mu, sigma, cam_rot, cam_trans, focal_x, focal_y, cx, cy):
    N = len(mu)
    t = mu @ cam_rot.T + cam_trans; # center in world coords (N, 3)
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2];

    # pinhole projection
    mean2d = torch.stack([focal_x * tx / tz + cx, focal_y * ty / tz + cy], dim=-1)

    # Jacobian (1st degree partials)
    # Also shows how we can specify the same dtype/device as t (might be used later)
    J = torch.zeros(N, 2, 3, dtype=t.dtype, device=t.device)
    J[:, 0, 0] =  focal_x / tz
    J[:, 0, 2] = -focal_x * tx / tz**2
    J[:, 1, 1] =  focal_y / tz
    J[:, 1, 2] = -focal_y * ty / tz**2

    J_rotated = J @ cam_rot
    cov2d = J_rotated @ sigma @ J_rotated.transpose(-1, -2)

    # add 0.3 px^2 in each dir so the blob is never smaller than a pixel
    cov2d = cov2d + 0.3 * torch.eye(2, dtype=cov2d.dtype, device=cov2d.device) 

    valid = tz > 0.01

    # also return tz for alpha culling
    return mean2d, cov2d, tz, valid

def render(gaussians, cam, H, W_img, bg):
    Sigma = covariance(gaussians["scale"], gaussians["quat"])
    mean2d, cov2d, depth, valid = project(gaussians["mean"], Sigma, **cam)

    # Drop anything behind the near plane (ie, invalid stuff)
    opacity = torch.sigmoid(gaussians["opacity"]).reshape(-1) # (N, )
    color   = torch.sigmoid(gaussians["rgb"]) # (N, 3)
    mean2d, cov2d, depth = mean2d[valid], cov2d[valid], depth[valid]
    opacity, color = opacity[valid], color[valid]
    if len(depth) == 0:
        return bg.expand(H, W_img, 3)

    # Sort by depth so that we render closer objects on top
    order = torch.argsort(depth)
    mean2d, cov2d, opacity, color = mean2d[order], cov2d[order], opacity[order], color[order]

    # make our grid (eventually our image)
    ys, xs = torch.meshgrid(torch.arange(H, device=mean2d.device), torch.arange(W_img, device=mean2d.device), indexing="ij")
    pixel = torch.stack([xs, ys], dim=-1).float() # dims: (H, W, 2)
    d = pixel[None] - mean2d[:, None, None, :] # dims: (1, H, W, 2) - (N, 1, 1, 2)

    # compute squared Mahalanobis distance: dT inv(sigma') d
    # power = -0.5 (a*dx^2 + 2b*dx*dy + c*dy^2)
    # alpha(p) = o * exp(-1/2 d^T inv(Sigma') d)
    cov2d_inv = torch.linalg.inv(cov2d)
    power = -0.5 * torch.einsum("nhwi,nij,nhwj->nhw", d, cov2d_inv, d)
    alpha = (opacity[:, None, None] * torch.exp(power)).clamp(max=0.99)

    T = torch.cumprod(1-alpha,dim=0)
    T_before = torch.cat([torch.ones_like(T[:1]), T[:-1]], dim=0)
    img = torch.einsum("nhw,nc->hwc", T_before * alpha, color)
    img = img + T[-1][..., None] * bg
    return img
