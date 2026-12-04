import torch


def _flatten(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def _unflatten_into(params, vec):
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(vec[offset:offset + n].view_as(p))
        offset += n


class Newton(torch.optim.Optimizer):
    """Damped Newton's method with an exact (dense) Hessian and Armijo
    backtracking line search.

    Each step solves (H + lambda*I) delta = -g, where lambda starts at `damping`
    and grows by `damping_growth` until H + lambda*I is positive definite
    (so delta is a descent direction). Only practical for small parameter
    counts: the Hessian costs one backward pass per parameter.

    step(closure): closure must return the loss as a differentiable function
    of the params. It should NOT call backward() or zero_grad().
    """

    def __init__(self, params, damping=1e-4, damping_growth=10.0, max_damping=1e8,
                 max_ls=20, ls_shrink=0.5, armijo_c=1e-4):
        defaults = dict(damping=damping, damping_growth=damping_growth,
                        max_damping=max_damping, max_ls=max_ls,
                        ls_shrink=ls_shrink, armijo_c=armijo_c)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("Newton supports a single parameter group")

    def step(self, closure):
        group = self.param_groups[0]
        params = [p for p in group["params"] if p.requires_grad]

        # Gradient (with graph, so we can differentiate it again)
        with torch.enable_grad():
            loss = closure()
            grads = torch.autograd.grad(loss, params, create_graph=True)
            g = _flatten(grads)
            n = g.numel()

            # Dense Hessian, one row per backward pass
            rows = []
            for i in range(n):
                row = torch.autograd.grad(g[i], params, retain_graph=True, allow_unused=True)
                row = [torch.zeros_like(p) if r is None else r for r, p in zip(row, params)]
                rows.append(_flatten(row))
            Hm = torch.stack(rows)

        g = g.detach()
        Hm = 0.5 * (Hm.detach() + Hm.detach().T)
        loss = loss.detach()

        # Damping: grow lambda until H + lambda*I is positive definite
        eye = torch.eye(n, dtype=Hm.dtype, device=Hm.device)
        lam = group["damping"]
        delta = None
        while lam <= group["max_damping"]:
            L, info = torch.linalg.cholesky_ex(Hm + lam * eye)
            if info.item() == 0:
                delta = -torch.cholesky_solve(g[:, None], L).squeeze(1)
                break
            lam *= group["damping_growth"]
        if delta is None:  # fall back to steepest descent
            delta = -g

        # Armijo backtracking line search
        slope = torch.dot(g, delta)
        x0 = _flatten([p.detach() for p in params]).clone()
        t = 1.0
        accepted = False
        new_loss = loss
        with torch.no_grad():
            for _ in range(group["max_ls"]):
                _unflatten_into(params, x0 + t * delta)
                new_loss = closure()
                if torch.isfinite(new_loss) and new_loss <= loss + group["armijo_c"] * t * slope:
                    accepted = True
                    break
                t *= group["ls_shrink"]
            if not accepted:
                _unflatten_into(params, x0)
                t = 0.0
                new_loss = loss

        self.state["last"] = {"damping": lam, "step": t, "accepted": accepted,
                              "new_loss": new_loss.detach()}
        return loss
