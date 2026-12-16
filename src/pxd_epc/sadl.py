"""Supply-demand diagnostics for scalar site features and polar response.

Rows are observations. In the polar case the three Cartesian rows of each
site must stay together and must *not* be centered. All differentiable
spectral objectives use positive definite systems, including at zero signal.
"""

from __future__ import annotations

from collections import deque
import math

import torch
from torch import Tensor, nn

from .flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL, angular_slice


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not 0 < value < math.inf:
            raise ValueError(f"{name} must be finite and positive")


def _dtype(*xs: Tensor) -> torch.dtype:
    return torch.float64 if any(x.dtype == torch.float64 for x in xs) else torch.float32


def _work(x: Tensor, dtype: torch.dtype) -> Tensor:
    """Promote inputs, guarding only the return cast to IEEE half precision.

    A finite log-deficit derivative can exceed 65504 near zero. Saturate
    unrepresentable entries on our private cast node, never on the shared
    input. Use FP32/64 training tensors for the full gradient magnitude.
    """
    y = x.to(dtype)
    if x.dtype == torch.float16 and y.requires_grad:
        limit = torch.finfo(x.dtype).max
        y.register_hook(lambda grad: grad.clamp(-limit, limit))
    return y


def _center(x: Tensor, center: bool) -> Tensor:
    if not center:
        return x
    # Subtract a common origin first so repeated rows give *exactly* zero,
    # even when the sum of N identical floating-point values rounds.
    shifted = x - x[:1]
    return shifted - shifted.mean(dim=0, keepdim=True)


def _small_gram(x: Tensor) -> Tensor:
    return x.T @ x if x.shape[1] <= x.shape[0] else x @ x.T


def _eye(x: Tensor) -> Tensor:
    return torch.eye(len(x), device=x.device, dtype=x.dtype)


def _cholesky(a: Tensor) -> Tensor:
    try:
        return torch.linalg.cholesky(a)
    except torch.linalg.LinAlgError:
        # Only if roundoff swallowed a positive ridge. Never backpropagate
        # through the failed factor, even with a zero upstream derivative.
        scale = a.detach().diagonal().amax()
        return torch.linalg.cholesky(a + (len(a) * torch.finfo(a.dtype).eps * scale) * _eye(a))


def _normalized_logdet(a: Tensor, normalizer: float) -> Tensor:
    score = 2.0 * _cholesky(a).diagonal().log().sum() / normalizer
    # The analytic bound is exact. At an isotropic maximum summation can
    # overshoot 1 by an ulp. Correct only the value so the curvature there
    # (and at zero signal) is still that of the smooth log determinant.
    value = score.detach()
    return score + (value.clamp(0, 1) - value)


def representation_diagnostics(
    U: Tensor, *, eps: float = 1e-6, center: bool = True
) -> dict[str, Tensor]:
    """Variance fraction, norm of the mean, effective rank and mean pair cosine.

    Mean and cosine refer to the original rows. A zero row has zero cosine
    with all other rows. A zero covariance has effective rank zero.
    """
    _positive(eps=eps)
    with torch.amp.autocast(U.device.type, enabled=False):
        u = _work(U, _dtype(U))
        n, d = u.shape
        zero = u.sum() * 0.0
        if not n or not d:
            return dict(f_var=zero, mean_norm=zero, erank=zero.detach(), offdiag_cos=zero)
        x = _center(u, center)
        f_var = x.square().mean() / u.square().mean().clamp_min(eps)
        with torch.no_grad():
            eig = torch.linalg.eigvalsh(_small_gram(x) / n)
            positive = eig[eig > 0]
            if positive.numel():
                p = positive / positive.sum()
                erank = (-torch.special.xlogy(p, p).sum()).exp()
            else:
                erank = zero.detach()
        cosine = zero
        if n > 1:
            unit = u / u.square().sum(1, keepdim=True).clamp_min(eps**2).sqrt()
            cosine = (unit.sum(0).square().sum() - unit.square().sum()) / (n * (n - 1))
        # Avoid differentiating sqrt at zero, including in double backward.
        mean_sq = u.mean(0).square().sum()
        mean_norm = torch.where(mean_sq > 0, mean_sq, 1.0).sqrt() * (mean_sq > 0)
        return dict(
            f_var=f_var.clamp(0, 1),
            mean_norm=mean_norm,
            erank=erank,
            offdiag_cos=cosine.clamp(-1, 1),
        )


def sadl_excitation(
    U: Tensor, *, gamma: float = 9.0, eps: float = 1e-6, center: bool = True
) -> Tensor:
    """Normalized log volume, retaining the gradient of uncentered energy."""
    _positive(gamma=gamma, eps=eps)
    with torch.amp.autocast(U.device.type, enabled=False):
        u = _work(U, _dtype(U))
        n, d = u.shape
        m = min(d, n - int(center))
        if m <= 0:
            return u.sum() * 0.0
        energy = u.square().mean().clamp_min(eps)
        gram = _small_gram(_center(u, center))
        return _normalized_logdet(
            _eye(gram) + (gamma / (n * energy)) * gram, m * math.log1p(gamma * d / m)
        )


def _ridge_factor(x: Tensor, rho: float, eps: float) -> Tensor:
    cov = x.T @ x / len(x)
    tau = cov.diagonal().mean().clamp_min(eps)
    return _cholesky(cov + (rho * tau) * _eye(cov))


def sadl_transmission(
    H: Tensor,
    Z: Tensor,
    *,
    gamma: float = 9.0,
    rho: float = 1e-3,
    eps: float = 1e-6,
    center: bool = True,
    detach_target: bool = True,
) -> Tensor:
    """Log volume of ridge-whitened cross-covariance, without spectral gradients."""
    _positive(gamma=gamma, rho=rho, eps=eps)
    with torch.amp.autocast(H.device.type, enabled=False):
        dtype = _dtype(H, Z)
        h = _work(H, dtype)
        z = _work(Z.detach() if detach_target else Z, dtype)
        n, dh = h.shape
        nz, dz = z.shape
        if n != nz:
            raise ValueError("H and Z must have the same number of rows")
        m = min(dh, dz, n - int(center))
        if m <= 0:
            return h.sum() * 0.0
        h, z = _center(h, center), _center(z, center)
        lh, lz = _ridge_factor(h, rho, eps), _ridge_factor(z, rho, eps)
        left = torch.linalg.solve_triangular(lh, h.T @ z / n, upper=False)
        k = torch.linalg.solve_triangular(lz, left.T, upper=False).T
        gram = _small_gram(k)
        return _normalized_logdet(_eye(gram) + gamma * gram, m * math.log1p(gamma))


def sadl_regularizer_readout(
    d_val: Tensor, d_zero: Tensor | float, *, eps: float = 1e-12
) -> Tensor:
    """Fractional improvement in distortion over a null readout."""
    _positive(eps=eps)
    with torch.amp.autocast(d_val.device.type, enabled=False):
        dtype = _dtype(d_val, d_zero) if isinstance(d_zero, Tensor) else _dtype(d_val)
        baseline = (
            _work(d_zero, dtype).to(d_val.device)
            if isinstance(d_zero, Tensor)
            else torch.tensor(d_zero, dtype=dtype, device=d_val.device)
        )
        return (1.0 - _work(d_val, dtype) / baseline.clamp_min(eps)).clamp(0, 1)


def sadl_supply_loss(
    k_exc: Tensor, k_tr: Tensor, q_demand: Tensor, *, eps: float = 1e-6
) -> tuple[Tensor, dict[str, float]]:
    """Squared one-sided log deficit. Demand never receives a gradient."""
    _positive(eps=eps)
    with torch.amp.autocast(k_exc.device.type, enabled=False):
        dtype = _dtype(k_exc, k_tr, q_demand)
        k = torch.minimum(_work(k_exc, dtype), _work(k_tr, dtype))
        q = q_demand.detach().to(k)
        loss = ((q + eps).log() - (k + eps).log()).relu().square()
        metrics = dict(
            k_exc=float(k_exc.detach()), k_tr=float(k_tr.detach()), k=float(k.detach()), q=float(q)
        )
        return loss, metrics


def extract_invariant_electronic_features(out: dict[str, Tensor]) -> Tensor:
    """The 89 site scalars, in the same shell/degree order as EPCFunctionalHead."""
    c = out["coeff"]
    with torch.amp.autocast(c.device.type, enabled=False):
        scalar = out["flow_info"]["s_1"]
        dtype = _dtype(c, scalar, out["charges"])
        c = _work(c, dtype)
        powers = [c[:, :, angular_slice(ell)].square().mean(-1) for ell in range(7)]
        return torch.cat(
            [
                _work(scalar, dtype),
                c[:, :, 0].asinh(),
                torch.cat(powers, dim=1).asinh(),
                _work(out["charges"], dtype)[:, None],
            ],
            dim=1,
        )


def extract_polar_susceptibility_features(
    out: dict[str, Tensor],
    ref_out: dict[str, Tensor],
    disp_cart: Tensor,
    *,
    u_floor: float = 1e-3,
    delta_forces: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Build (3N, 25) and (3N, 1 or 2) reference-differenced polar columns.

    Supply the minimum-image displacement and optionally the labeled total
    force difference, both in Cartesian site order. Otherwise use predicted
    forces if available at both endpoints.
    """
    _positive(u_floor=u_floor)
    n = len(out["h_1"])
    if disp_cart.shape != (n, 3) or len(ref_out["h_1"]) != n:
        raise ValueError("Expected matching paired sites and a (N, 3) displacement")
    with torch.amp.autocast(disp_cart.device.type, enabled=False):
        keys = ("h_1", "coeff", "dipoles_cart", "field_cart")
        components = [frame[key] for frame in (out, ref_out) for key in keys]
        if delta_forces is not None:
            components.append(delta_forces)
        elif "forces" in out and "forces" in ref_out:
            components.extend((out["forces"], ref_out["forces"]))
        dtype = _dtype(disp_cart, *components)
        u = _work(disp_cart, dtype)
        # Apply the floor *before* sqrt, including for an exactly zero displacement.
        rms = (u.square().sum() / max(n, 1)).clamp_min(u_floor**2).sqrt()
        channels, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[1]]
        h = _work(out["h_1"][:, sl], dtype) - _work(ref_out["h_1"][:, sl], dtype)
        c = _work(out["coeff"][:, :, 1:4], dtype) - _work(ref_out["coeff"][:, :, 1:4], dtype)
        # graph.deformed_geometry feeds cyclic (y,z,x) to e3nn. Invert it
        # once for both irreps, exactly as ScreenedHartreeLayer does for p.
        cyclic = torch.cat([h.reshape(n, channels, 3), c], dim=1)
        vectors = [cyclic[:, :, [2, 0, 1]].transpose(1, 2)]
        for key in ("dipoles_cart", "field_cart"):
            vectors.append((_work(out[key], dtype) - _work(ref_out[key], dtype)).unsqueeze(-1))
        endpoints = [u]
        if delta_forces is None and "forces" in out and "forces" in ref_out:
            delta_forces = _work(out["forces"], dtype) - _work(ref_out["forces"], dtype)
        if delta_forces is not None:
            if delta_forces.shape != u.shape:
                raise ValueError("Expected (N, 3) Cartesian force differences")
            endpoints.append(_work(delta_forces, dtype).to(u.device))
        return (
            torch.cat(vectors, dim=-1).flatten(0, 1) / rms,
            torch.stack(endpoints, dim=-1).flatten(0, 1) / rms,
        )


class SusceptibilitySADLLoss(nn.Module):
    """Supply loss for a matrix pair or a rolling window of site scalars.

    Call with center=False for Cartesian susceptibilities. Use invariant()
    to include up to buffer_frames previous scalar frames. The history and
    optional calibration are local to this helper, outside model checkpoints.
    """

    def __init__(
        self,
        *,
        gamma: float = 9.0,
        ridge: float = 1e-3,
        demand: float | None = None,
        buffer_frames: int = 8,
        eps: float = 1e-6,
    ):
        super().__init__()
        _positive(gamma=gamma, ridge=ridge, eps=eps)
        if demand is not None and not 0 < demand < 1:
            raise ValueError("Fixed SADL demand must be in (0, 1)")
        if not isinstance(buffer_frames, int) or buffer_frames < 0:
            raise ValueError("buffer_frames must be a nonnegative integer")
        self.gamma, self.ridge, self.demand, self.eps = gamma, ridge, demand, eps
        self.history: deque[tuple[Tensor, Tensor]] = deque(maxlen=buffer_frames)
        self._caps: dict[bool, float] = {}

    def _supply(self, h: Tensor, z: Tensor, center: bool) -> tuple[Tensor, Tensor]:
        h = _work(h, _dtype(h, z))
        exc = sadl_excitation(h, gamma=self.gamma, eps=self.eps, center=center)
        tr = sadl_transmission(h, z, gamma=self.gamma, rho=self.ridge, eps=self.eps, center=center)
        return exc, tr

    @torch.no_grad()
    def calibrate(self, H: Tensor, Z: Tensor, *, center: bool = True) -> float:
        """Cap this branch at teacher or initial supply for a zero-deficit warm start."""
        exc, tr = self._supply(H, Z, center)
        self._caps[center] = float(torch.minimum(exc, tr))
        return self._caps[center]

    def forward(
        self,
        H: Tensor,
        Z: Tensor,
        *,
        center: bool = True,
        q_reg: Tensor | float | None = None,
        demand_cap: Tensor | float | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Use fixed demand or combine endpoint excitation and readout quality.

        Without a measured readout, use the endpoint's own ridge transmission.
        This is also a conservative rank cap for the narrow endpoint matrices
        used here. Redundant and absent endpoint columns cannot demand full rank.
        """
        exc, tr = self._supply(H, Z, center)
        with torch.no_grad(), torch.amp.autocast(H.device.type, enabled=False):
            if self.demand is None:
                target = Z.to(tr)
                q_exc, capacity = self._supply(target, target, center)
                reg = (
                    capacity
                    if q_reg is None
                    else torch.as_tensor(q_reg, device=Z.device, dtype=tr.dtype)
                )
                q = ((reg.clamp(0, 1) + self.eps) * (q_exc + self.eps)).sqrt()
                q = torch.minimum(q, capacity).clamp(0, 1)
            else:
                q = tr.new_tensor(self.demand)
            for cap in (self._caps.get(center), demand_cap):
                if cap is not None:
                    q = torch.minimum(
                        q, torch.as_tensor(cap, device=q.device, dtype=q.dtype).clamp(0, 1)
                    )
        return sadl_supply_loss(exc, tr, q, eps=self.eps)

    def invariant(self, H: Tensor, Z: Tensor) -> tuple[Tensor, dict[str, float]]:
        """Include the live frame once. Never retain a previous autograd graph."""
        h = torch.cat([past_h for past_h, _ in self.history] + [H])
        z = torch.cat([past_z for _, past_z in self.history] + [Z.detach()])
        result = self(h, z, center=True)
        if self.training and self.history.maxlen:
            self.history.append((H.detach().clone(), Z.detach().clone()))
        return result
