import torch
import math

# Claude-Generated: makes a dictionary for the parameters of a given Gaussian
def make_params(mu, log_scale, quat, opacity_logit, rgb_logit):
    return {k: torch.tensor(v, requires_grad=True) for k, v in dict(
        mu=mu, log_scale=log_scale, quat=quat,
        opacity_logit=opacity_logit, rgb_logit=rgb_logit).items()}

# Claude-Generated: makes a dict of random parameters
def make_random(N=64):
    return {
        'mean':          (torch.randn(N, 3) * 0.5).requires_grad_(),
        'scale':         (math.log(0.05) + 0.1 * torch.randn(N, 3)).requires_grad_(),
        'quat':          torch.randn(N, 4).requires_grad_(),     # normalize inside covariance()
        'opacity': torch.zeros(N, 1).requires_grad_(),     # sigmoid(0) = 0.5
        'rgb':     torch.randn(N, 3).requires_grad_(),
    }
