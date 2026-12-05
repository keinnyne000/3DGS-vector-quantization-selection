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
            if not loss.requires_grad:  # no gaussian visible: nothing to do
                self.state["last"] = {"damping": group["damping"], "step": 0.0, "n_ls": 0,
                                      "accepted": False, "new_loss": loss.detach()}
                return loss.detach()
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

        t, n_ls, accepted, new_loss = _armijo(
            params, closure, loss, g, delta, t0=1.0, c=group["armijo_c"],
            rho=group["ls_shrink"], max_ls=group["max_ls"])

        self.state["last"] = {"damping": lam, "step": t, "n_ls": n_ls, "accepted": accepted,
                              "new_loss": new_loss.detach()}
        return loss


def _armijo(params, closure, loss, g, delta, t0, c, rho, max_ls):
    """Backtracking line search along delta from the current params.

    Accepts the first t = t0 * rho^k with a finite loss satisfying
    f(x + t*delta) <= f(x) + c * t * g.delta. Non-finite trial losses (e.g. exp
    overflow in the covariance) count as rejections. If no t is accepted
    within max_ls tries the params are restored and t = 0.
    Returns (t, number of trial evaluations, accepted, new_loss).
    """
    slope = torch.dot(g, delta)
    x0 = _flatten([p.detach() for p in params]).clone()
    t = t0
    n_ls = 0
    with torch.no_grad():
        for _ in range(max_ls):
            n_ls += 1
            _unflatten_into(params, x0 + t * delta)
            new_loss = closure()
            if torch.isfinite(new_loss) and new_loss <= loss + c * t * slope:
                return t, n_ls, True, new_loss
            t *= rho
        _unflatten_into(params, x0)
    return 0.0, n_ls, False, loss


class ArmijoGD(torch.optim.Optimizer):
    """Gradient descent with an Armijo backtracking line search.

    Direction is -g; the step size is chosen per step by backtracking from
    t0 = min(max_step, grow * t_prev), so the global step adapts (unlike plain
    GD) but every coordinate shares it (unlike Adam).

    step(closure): closure must return the loss as a differentiable function
    of the params. It should NOT call backward() or zero_grad().
    """

    def __init__(self, params, t0=0.05, max_step=10.0, grow=2.0, armijo_c=1e-4,
                 ls_shrink=0.5, max_ls=20):
        if not 0 < armijo_c < 1:
            raise ValueError("armijo_c must be in (0, 1)")
        if not 0 < ls_shrink < 1:
            raise ValueError("ls_shrink must be in (0, 1)")
        defaults = dict(t0=t0, max_step=max_step, grow=grow, armijo_c=armijo_c,
                        ls_shrink=ls_shrink, max_ls=max_ls)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("ArmijoGD supports a single parameter group")
        self.state["last"] = {"step": t0, "n_ls": 0, "accepted": True}

    def step(self, closure):
        group = self.param_groups[0]
        params = [p for p in group["params"] if p.requires_grad]

        with torch.enable_grad():
            loss = closure()
            if not loss.requires_grad:  # no gaussian visible: nothing to do
                return loss.detach()
            grads = torch.autograd.grad(loss, params, allow_unused=True)
        g = _flatten([torch.zeros_like(p) if r is None else r for r, p in zip(grads, params)])
        loss = loss.detach()

        # Warm start from the last accepted step; after a failed search restart from t0
        prev = self.state["last"]
        t_prev = prev["step"] if prev["accepted"] and prev["step"] > 0 else group["t0"]
        t0 = min(group["max_step"], group["grow"] * t_prev)

        t, n_ls, accepted, new_loss = _armijo(
            params, closure, loss, g, -g, t0=t0, c=group["armijo_c"],
            rho=group["ls_shrink"], max_ls=group["max_ls"])

        self.state["last"] = {"step": t, "n_ls": n_ls, "accepted": accepted,
                              "new_loss": new_loss.detach()}
        return loss
