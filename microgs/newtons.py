import math
import torch


def _flatten(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def _unflatten_into(params, vec):
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(vec[offset:offset + n].view_as(p))
        offset += n


def hessian(params, closure):
    """Loss, flat gradient and dense symmetrized Hessian of closure() w.r.t. params,
    one backward pass per Hessian row. Returns (loss, g, H), all detached; g and H
    are None when the loss has no graph (no gaussian visible)."""
    with torch.enable_grad():
        loss = closure()
        if not loss.requires_grad:
            return loss.detach(), None, None
        grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        g = _flatten([torch.zeros_like(p) if r is None else r for r, p in zip(grads, params)])
        rows = []
        for i in range(g.numel()):
            if not g[i].requires_grad:  # param unused in the loss: zero row
                rows.append(torch.zeros_like(g))
                continue
            row = torch.autograd.grad(g[i], params, retain_graph=True, allow_unused=True)
            rows.append(_flatten([torch.zeros_like(p) if r is None else r
                                  for r, p in zip(row, params)]))
        H = torch.stack(rows).detach()
    return loss.detach(), g.detach(), 0.5 * (H + H.T)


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

        loss, g, Hm = hessian(params, closure)
        if Hm is None:  # no gaussian visible: nothing to do
            self.state["last"] = {"damping": group["damping"], "step": 0.0, "n_ls": 0,
                                  "accepted": False, "new_loss": loss}
            return loss
        n = g.numel()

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


def _loss_and_grad(params, closure):
    """Evaluate the closure and its flat gradient (zeros for unused params).
    Returns (loss, g, ok); ok is False when the loss has no graph (no gaussian
    visible), in which case g is all zeros."""
    with torch.enable_grad():
        loss = closure()
        if not loss.requires_grad:
            return loss.detach(), _flatten([torch.zeros_like(p) for p in params]), False
        grads = torch.autograd.grad(loss, params, allow_unused=True)
    g = _flatten([torch.zeros_like(p) if r is None else r for r, p in zip(grads, params)])
    return loss.detach(), g, True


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

        loss, g, ok = _loss_and_grad(params, closure)
        if not ok:  # no gaussian visible: nothing to do
            return loss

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


def _cubic_min(a, fa, ga, b, fb, gb):
    """Minimizer of the cubic interpolating (a, fa, ga) and (b, fb, gb), clamped
    to the interval; falls back to bisection if the cubic is degenerate."""
    lo, hi = min(a, b), max(a, b)
    d1 = ga + gb - 3 * (fa - fb) / (a - b)
    disc = d1 * d1 - ga * gb
    if disc >= 0:
        d2 = disc ** 0.5 * (1.0 if b > a else -1.0)
        denom = gb - ga + 2 * d2
        if denom != 0:
            t = b - (b - a) * (gb + d2 - d1) / denom
            if lo <= t <= hi:
                return t
    return 0.5 * (a + b)


def _strong_wolfe(params, closure, x0, f0, g0, d, t0, c1, c2, max_ls, max_step):
    """Strong-Wolfe line search along d (Nocedal & Wright Alg. 3.5 + 3.6 zoom).

    Accepts t with f(x0 + t d) <= f0 + c1 t g0.d and |g(x0 + t d).d| <= c2 |g0.d|.
    Non-finite trial losses count as "step too long". Every trial costs one
    forward + backward pass.

    The rendered loss has jumps (depth-order swaps), where the minimizer along d
    can sit on a discontinuity with the slope still negative, so no point is
    strong-Wolfe. If max_ls runs out, fall back to the lowest trial that met
    sufficient decrease (wolfe=False); with none, restore x0 (accepted=False).
    Returns (t, new_loss, new_g, number of trial evaluations, accepted, wolfe).
    """
    gd0 = torch.dot(g0, d).item()
    f0v = f0.item()
    n_evals = 0
    best = None  # (fv, t, f, g): lowest trial with sufficient decrease

    def phi(t):
        nonlocal n_evals, best
        n_evals += 1
        _unflatten_into(params, x0 + t * d)
        f, g, _ = _loss_and_grad(params, closure)
        fv = f.item()
        if math.isfinite(fv) and fv <= f0v + c1 * t * gd0 and (best is None or fv < best[0]):
            best = (fv, t, f, g)
        return f, g, fv, torch.dot(g, d).item()

    def zoom(lo, f_lo, gd_lo, hi, f_hi, gd_hi):
        # Invariant: lo satisfies sufficient decrease and has the lowest f seen;
        # gd_lo * (hi - lo) < 0. f_hi/gd_hi may be inf/nan (non-finite trial).
        while n_evals < max_ls:
            if abs(hi - lo) < 1e-12 * max(1.0, abs(lo)):
                break
            if math.isfinite(f_hi) and math.isfinite(gd_hi):
                t = _cubic_min(lo, f_lo, gd_lo, hi, f_hi, gd_hi)
                # Safeguard: keep the trial away from the bracket ends
                w = abs(hi - lo)
                t = min(max(t, min(lo, hi) + 0.1 * w), max(lo, hi) - 0.1 * w)
            else:
                t = 0.5 * (lo + hi)
            f, g, fv, gd = phi(t)
            if not math.isfinite(fv) or fv > f0v + c1 * t * gd0 or fv >= f_lo:
                hi, f_hi, gd_hi = t, fv, gd
            else:
                if abs(gd) <= -c2 * gd0:
                    return t, f, g, True
                if gd * (hi - lo) >= 0:
                    hi, f_hi, gd_hi = lo, f_lo, gd_lo
                lo, f_lo, gd_lo = t, fv, gd
        return None

    with torch.no_grad():
        t_prev, f_prev, gd_prev = 0.0, f0v, gd0
        t = min(t0, max_step)
        res = None
        while n_evals < max_ls:
            f, g, fv, gd = phi(t)
            if not math.isfinite(fv) or fv > f0v + c1 * t * gd0 or (n_evals > 1 and fv >= f_prev):
                res = zoom(t_prev, f_prev, gd_prev, t, fv, gd)
                break
            if abs(gd) <= -c2 * gd0:
                res = (t, f, g, True)
                break
            if gd >= 0:
                res = zoom(t, fv, gd, t_prev, f_prev, gd_prev)
                break
            if t >= max_step:  # cannot extrapolate further; accept (sufficient decrease holds)
                res = (t, f, g, True)
                break
            t_prev, f_prev, gd_prev = t, fv, gd
            t = min(2.0 * t, max_step)

        if res is not None:
            t, f, g, _ = res
            _unflatten_into(params, x0 + t * d)
            return t, f, g, n_evals, True, True
        if best is not None:
            _, t, f, g = best
            _unflatten_into(params, x0 + t * d)
            return t, f, g, n_evals, True, False
        _unflatten_into(params, x0)
    return 0.0, f0, g0, n_evals, False, False


class FletcherReeves(torch.optim.Optimizer):
    """Nonlinear conjugate gradient, Fletcher-Reeves beta, with restarts.

    d_k = -g_k + beta_k d_{k-1},  beta_k = |g_k|^2 / |g_{k-1}|^2.
    Restarts (d = -g) on the first step, every `restart_every` steps (None = number
    of params), when Powell's test |g_k.g_{k-1}| >= powell |g_k|^2 fires (None
    disables it), when d is not a descent direction, or after a failed search.
    Line search: strong Wolfe with c2 < 1/2, which makes FR directions descent.

    step(closure): closure must return the loss as a differentiable function
    of the params. It should NOT call backward() or zero_grad().
    """

    def __init__(self, params, t0=0.05, restart_every=None, powell=0.2, c1=1e-4, c2=0.1,
                 max_ls=25, max_step=1e3):
        if not 0 < c1 < c2 < 1:
            raise ValueError("need 0 < c1 < c2 < 1")
        defaults = dict(t0=t0, restart_every=restart_every, powell=powell, c1=c1, c2=c2,
                        max_ls=max_ls, max_step=max_step)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("FletcherReeves supports a single parameter group")
        self.state["cg"] = None  # dict(g, d, gd, t, since_restart) after a strong-Wolfe step
        self.state["n_restarts"] = 0
        self.state["last"] = {"step": t0, "n_ls": 0, "accepted": True, "beta": 0.0,
                              "restarted": True, "reason": "init", "restart_next": "init"}

    def step(self, closure):
        group = self.param_groups[0]
        params = [p for p in group["params"] if p.requires_grad]

        loss, g, ok = _loss_and_grad(params, closure)
        if not ok:  # no gaussian visible: nothing to do
            return loss

        prev = self.state["cg"]
        every = group["restart_every"] or g.numel()
        gg = torch.dot(g, g)
        reason, beta = None, 0.0
        if prev is None:
            reason = self.state["last"].get("restart_next", "init")
        elif prev["since_restart"] >= every:
            reason = "periodic"
        elif group["powell"] is not None and abs(torch.dot(g, prev["g"])) >= group["powell"] * gg:
            reason = "powell"
        else:
            beta = (gg / torch.dot(prev["g"], prev["g"])).item()
            d = -g + beta * prev["d"]
            if torch.dot(g, d) >= 0:
                reason, beta = "not_descent", 0.0
        if reason is not None:
            d = -g
            if reason != "init":
                self.state["n_restarts"] += 1
        gd = torch.dot(g, d)

        if reason is not None or prev is None:
            t0 = group["t0"]
        else:  # N&W eq. 3.60: expect the same first-order decrease as last step
            t0 = prev["t"] * (prev["gd"] / gd).item()
        t0 = min(t0, group["max_step"])

        x0 = _flatten([p.detach() for p in params]).clone()
        t, new_loss, _, n_ls, accepted, wolfe = _strong_wolfe(
            params, closure, x0, loss, g, d, t0, group["c1"], group["c2"],
            group["max_ls"], group["max_step"])

        restart_next = None
        if wolfe:
            since = 1 if reason is not None else prev["since_restart"] + 1
            self.state["cg"] = {"g": g, "d": d, "gd": gd, "t": t, "since_restart": since}
        else:  # FR's descent guarantee needs strong Wolfe: restart next step
            self.state["cg"] = None
            restart_next = "non_wolfe" if accepted else "failed"
        self.state["last"] = {"step": t, "n_ls": n_ls, "accepted": accepted, "wolfe": wolfe,
                              "beta": beta, "restarted": reason is not None, "reason": reason,
                              "restart_next": restart_next, "new_loss": new_loss.detach()}
        return loss


class LBFGS(torch.optim.Optimizer):
    """Limited-memory BFGS (two-loop recursion) with a strong-Wolfe line search.

    H0 = gamma I with gamma = s.y / y.y from the newest pair. A pair is stored only
    if the step was strong-Wolfe and s.y > eps |s||y| (guards against jumps in the
    loss). The history is cleared when the direction is not a descent direction
    or the line search fails outright.
    The trial step is 1, except with an empty history, where it is t0 (-g has no
    natural scale).

    step(closure): closure must return the loss as a differentiable function
    of the params. It should NOT call backward() or zero_grad().
    """

    def __init__(self, params, t0=0.05, history=10, c1=1e-4, c2=0.9, max_ls=25,
                 max_step=1e3, eps=1e-10):
        if not 0 < c1 < c2 < 1:
            raise ValueError("need 0 < c1 < c2 < 1")
        defaults = dict(t0=t0, history=history, c1=c1, c2=c2, max_ls=max_ls,
                        max_step=max_step, eps=eps)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("LBFGS supports a single parameter group")
        self.state["pairs"] = []  # [(s, y, 1/(y.s))], oldest first
        self.state["last"] = {"step": t0, "n_ls": 0, "accepted": True, "n_pairs": 0}

    def _direction(self, g):
        pairs = self.state["pairs"]
        q = -g.clone()
        alphas = []
        for s, y, rho in reversed(pairs):
            a = rho * torch.dot(s, q)
            q -= a * y
            alphas.append(a)
        if pairs:
            s, y, _ = pairs[-1]
            q *= torch.dot(s, y) / torch.dot(y, y)
        for (s, y, rho), a in zip(pairs, reversed(alphas)):
            b = rho * torch.dot(y, q)
            q += (a - b) * s
        return q

    def step(self, closure):
        group = self.param_groups[0]
        params = [p for p in group["params"] if p.requires_grad]
        pairs = self.state["pairs"]

        loss, g, ok = _loss_and_grad(params, closure)
        if not ok:  # no gaussian visible: nothing to do
            return loss

        d = self._direction(g)
        if torch.dot(g, d) >= 0:
            pairs.clear()
            d = -g
        t0 = 1.0 if pairs else group["t0"]

        x0 = _flatten([p.detach() for p in params]).clone()
        t, new_loss, new_g, n_ls, accepted, wolfe = _strong_wolfe(
            params, closure, x0, loss, g, d, t0, group["c1"], group["c2"],
            group["max_ls"], group["max_step"])

        if wolfe:
            s, y = t * d, new_g - g
            sy = torch.dot(s, y)
            if sy > group["eps"] * s.norm() * y.norm():
                pairs.append((s, y, 1.0 / sy))
                if len(pairs) > group["history"]:
                    pairs.pop(0)
        elif not accepted:
            pairs.clear()
        self.state["last"] = {"step": t, "n_ls": n_ls, "accepted": accepted, "wolfe": wolfe,
                              "n_pairs": len(pairs), "new_loss": new_loss.detach()}
        return loss
