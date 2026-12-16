"""Variational relaxation of natural-parity multipole shells.

The independent electronic variable is the *shift* from the trial state.
Only tensors defining the functional and its stationary point are saved for
backward. Neither nonlinear iterations nor Krylov iterates enter autograd.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import NamedTuple, TypedDict

import torch
import torch.utils.checkpoint
from torch import Tensor, nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F
from e3nn import o3

from ._polar import _prefactor
from .backbone import EqV3DifferentiableBackbone, StandaloneDualParityBackbone
from .dielectric import BornChargeHead, EpsInfHead, project_born_asr, validate_insulator
from .flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL, project_channels
from .graph import DifferentiableCrystalGraph, find_periodic_neighbors
from .model import PxDEPCConfig, PxDEPCModel, sym_tensor_to_voigt
from .physical_basis import AnalyticalPhysicalBasisDecoder, _physical_moments, _project_neutral
from .screening import HARTREE_COULOMB_EV_A, ScreenedHartreeLayer


@dataclass
class VariationalSCFConfig:
    eta_min: float = 0.25
    drive_init_scale: float = 1e-3
    scf_tol: float | None = None  # absolute RMS, 1e-7 in float32, 1e-11 in float64
    max_scf_iters: int = 30  # zero selects the frozen trial counterfactual
    pcg_tol: float | None = None  # relative residual
    max_pcg_iters: int = 80
    hidden_dim: int = 48
    require_convergence: bool = True
    enable_bond_dipole: bool = False

    def __post_init__(self):
        if type(self.enable_bond_dipole) is not bool:
            raise ValueError("enable_bond_dipole must be boolean")
        for name in ("eta_min", "scf_tol", "pcg_tol"):
            value = getattr(self, name)
            if name != "eta_min" and value is None:
                continue
            if not 0 < value < math.inf:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.drive_init_scale < math.inf:
            raise ValueError("drive_init_scale must be finite and nonnegative")
        for name in ("max_scf_iters", "max_pcg_iters", "hidden_dim"):
            value = getattr(self, name)
            if type(value) is not int or value < int(name != "max_scf_iters"):
                raise ValueError(f"Invalid {name}={value!r}")


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum()


def _moments(x: Tensor, wq: Tensor, wp: Tensor) -> tuple[Tensor, Tensor]:
    if wq.ndim == 2:
        return _physical_moments(x, wq, wp)
    q = x[:, :, 0] @ wq
    p = (x[:, :, 1:4].transpose(1, 2) @ wp)[:, [2, 0, 1]]
    return q - q.mean(), p


def _adjoint(phi: Tensor, field: Tensor, wq: Tensor, wp: Tensor) -> Tensor:
    """Transpose of the moment map, acting on (Phi, -E)."""
    # Legacy global shell weights center q. Physical weights are per
    # species and neutrality is a constraint on the coefficients instead.
    dq = (phi - phi.mean() if wq.ndim == 1 else phi)[:, None] * wq
    dp = -field[:, None, [1, 2, 0]] * wp[..., None]
    return F.pad(torch.cat((dq[..., None], dp), dim=-1), (0, 45))


def _apply_blocks(k: Tensor, x: Tensor, ell: Tensor) -> Tensor:
    # Each K x K shell block acts independently on every m of its irrep.
    return (k.index_select(1, ell) @ x.mT.unsqueeze(-1)).squeeze(-1).mT


class SCFFunctional(NamedTuple):
    """Geometry-dependent tensors, with the linear Hartree term absorbed into drive.

    pool[m,l] is the incidence matrix from 49 components to seven degrees.
    All methods also work under no_grad. The Hessian is never assembled.
    """

    drive: Tensor
    hardness: Tensor
    u: Tensor
    kappa: Tensor
    y: Tensor
    edge: Tensor
    ell: Tensor
    pool: Tensor
    parity: Tensor
    multiplicity: Tensor
    wq: Tensor
    wp: Tensor
    g: Tensor
    kernel: Tensor
    pos: Tensor
    cosine: Tensor
    sine: Tensor

    def moments(self, x):
        return _moments(x, self.wq, self.wp)

    def project(self, x: Tensor) -> Tensor:
        """Orthogonal tangent projector for the per-site physical integrals."""
        return _project_neutral(x, self.wq) if self.wq.ndim == 2 else x

    def _normal_stiffness(self) -> Tensor:
        # At least eta_min. The normal direction is artificial and decoupled.
        return self.hardness[:, 0].diagonal(dim1=-2, dim2=-1).mean()

    def with_field(self, field: Tensor, jac: Tensor) -> SCFFunctional:
        """Couple a Cartesian field only to the drive, leaving curvature unchanged."""
        return self._replace(drive=self.drive + self.project((field[:, None, None, None] * jac).sum(0)))

    def _structure_factors(self, q, p):
        chunk = max(1, 2_000_000 // len(q))
        for start in range(0, len(self.g), chunk):
            sl = slice(start, start + chunk)
            g, k = self.g[sl], self.kernel[sl]
            if self.cosine.numel():
                c, s = self.cosine, self.sine
            else:
                angle = g @ self.pos.T
                c, s = angle.cos(), angle.sin()
            gp = g @ p.T
            re = (q * c - gp * s).sum(1)
            im = (-q * s - gp * c).sum(1)
            yield g, k, c, s, re, im

    def reciprocal_energy(self, x):
        """Positive sum of squares including G=0, with no self subtraction."""
        result = x.new_zeros(())
        for _, k, _, _, re, im in self._structure_factors(*self.moments(x)):
            result = result + 0.5 * _dot(k, re.square() + im.square())
        return result

    def _reciprocal(self, x):
        """Apply S^T diag(kernel) S to the neutral moment shift."""
        q, p = self.moments(x)
        phi, field = torch.zeros_like(q), torch.zeros_like(p)
        for g, k, c, s, re, im in self._structure_factors(q, p):
            re, im = k * re, k * im
            phi = phi + re @ c - im @ s
            field = field + (re[:, None] * s + im[:, None] * c).T @ g
        return _adjoint(phi, field, self.wq, self.wp)

    def _bonds(self, x):
        i, j = self.edge
        bj = (x[j] * self.y) @ self.pool
        bi = ((x[i] * self.y) @ self.pool) * self.parity
        return bj + bi, bj - bi

    def _quadratic(self, x):
        # Directed edge energy = (k+ b+^2 + k- b-^2)/4. Keep both
        # endpoints even for a periodic image of the same site.
        i, j = self.edge
        plus, minus = self._bonds(x)
        a, b = 0.5 * self.kappa[0] * plus, 0.5 * self.kappa[1] * minus
        aj = (a + b) @ self.pool.T
        ai = ((a - b) * self.parity) @ self.pool.T
        y = _apply_blocks(self.hardness, x, self.ell)
        y = y.index_add(0, j, self.y * aj).index_add(0, i, self.y * ai)
        return y + self._reciprocal(x)

    def _power(self, x):
        return (x.square() @ self.pool) / self.multiplicity

    def energy(self, x: Tensor) -> Tensor:
        # Extend the constrained functional to an SPD problem on the full
        # space: E(Px) + k ||(1-P)x||²/2. This preserves the physical root
        # and lets arbitrary output cotangents use the same implicit solve.
        normal = 0.0
        if self.wq.ndim == 2:
            tangent = self.project(x)
            normal = self._normal_stiffness() * (x - tangent).square().sum()
            x = tangent
        onsite = _dot(x, _apply_blocks(self.hardness, x, self.ell))
        z = self._power(x)
        xc = _dot(self.u, (z / (1 + (1 + z).sqrt())).square())
        plus, minus = self._bonds(x)
        bond = _dot(self.kappa[0], plus.square()) + _dot(self.kappa[1], minus.square())
        return 0.5 * (onsite + normal) + self.reciprocal_energy(x) + xc + 0.25 * bond - _dot(self.drive, x)

    def _xc_factors(self, x):
        # grad = a x, Hessian = a I + b x x^T in each shell/degree.
        d = self.multiplicity
        z = self._power(x)
        root = (1 + z).sqrt()
        a = (2 * self.u / d) * z / (root * (1 + root))
        b = 2 * self.u / (d.square() * root.pow(3))
        return a, b

    def gradient(self, x: Tensor) -> Tensor:
        raw, x = x, self.project(x)
        a, _ = self._xc_factors(x)
        grad = self._quadratic(x) + x * (a @ self.pool.T) - self.drive
        if self.wq.ndim == 2:
            grad = self.project(grad) + self._normal_stiffness() * (raw - x)
        return grad

    def hvp(self, x: Tensor, v: Tensor) -> Tensor:
        raw, v = v, self.project(v)
        x = self.project(x)
        a, b = self._xc_factors(x)
        xv = (x * v) @ self.pool
        hv = self._quadratic(v) + v * (a @ self.pool.T) + x * ((b * xv) @ self.pool.T)
        if self.wq.ndim == 2:
            hv = self.project(hv) + self._normal_stiffness() * (raw - v)
        return hv

    def inverse_blocks(self):
        return torch.cholesky_inverse(torch.linalg.cholesky(self.hardness))


@torch.no_grad()
def solve_variational_scf(f: SCFFunctional, config: VariationalSCFConfig):
    """Preconditioned Polak-Ribiere+ with curvature step and Armijo backtracking.

    Evaluate the energy *difference* without subtracting nearby energies.
    For Phi(z)=(sqrt(1+z)-1)^2 its exact Taylor remainder after the
    linear term is (sqrt(1+z_new)-sqrt(1+z))^2/sqrt(1+z).
    """
    tol = config.scf_tol or (1e-11 if f.drive.dtype == torch.float64 else 1e-7)
    x = torch.zeros_like(f.drive)
    grad = -f.drive
    energies = [x.new_zeros(())]
    if config.max_scf_iters:
        inv = f.inverse_blocks()
        pre = f.project(_apply_blocks(inv, grad, f.ell))
        direction = -pre
    for _ in range(config.max_scf_iters):
        if grad.square().mean() <= tol**2:
            break
        slope = _dot(grad, direction)
        if slope >= 0:
            direction = -pre
            slope = -_dot(grad, pre)
        curvature = _dot(direction, f._quadratic(direction))
        z, zz = f._power(x), f._power(direction)
        cross = 2 * ((x * direction) @ f.pool) / f.multiplicity
        root = (1 + z).sqrt()
        deriv = z / (root * (1 + root))
        quadratic = 0.5 * curvature + _dot(f.u * deriv, zz)
        step = -slope / (2 * quadratic + _dot(f.u, cross.square() / (2 * root.pow(3))))
        for _ in range(32):
            dz = step * (cross + step * zz)
            dr = dz / ((1 + z + dz).sqrt() + root)
            change = step * (slope + step * quadratic) + _dot(f.u, dr.square() / root)
            if change <= 1e-4 * step * slope:
                break
            step = 0.5 * step
        else:
            raise RuntimeError("SCF Armijo search failed to find a finite descent step")
        x = f.project(x + step * direction)
        energies.append(energies[-1] + change)
        new_grad = f.gradient(x)
        new_pre = f.project(_apply_blocks(inv, new_grad, f.ell))
        beta = (_dot(new_pre, new_grad - grad) / _dot(grad, pre)).clamp_min(0)
        direction = -new_pre + beta * direction
        grad, pre = new_grad, new_pre
    rms = grad.square().mean().sqrt()
    return x, dict(
        scf_iters=len(energies) - 1,
        scf_residual_rms=rms,
        scf_residual_max=grad.abs().amax(),
        scf_converged=bool(rms <= tol),
        scf_energy_history=torch.stack(energies),
    )


@torch.no_grad()
def _pcg_solve(f: SCFFunctional, x: Tensor, rhs: Tensor, config: VariationalSCFConfig):
    """Solve the SPD Sternheimer equation at x by preconditioned CG."""
    tol = config.pcg_tol or (1e-12 if rhs.dtype == torch.float64 else 1e-6)
    sol = torch.zeros_like(rhs)
    r = rhs
    norm2 = _dot(r, r)
    if norm2 == 0:
        return sol
    inv = f.inverse_blocks()
    p = _apply_blocks(inv, r, f.ell)
    rz = _dot(r, p)
    for _ in range(config.max_pcg_iters):
        hp = f.hvp(x, p)
        alpha = rz / _dot(p, hp)
        sol = sol + alpha * p
        r = r - alpha * hp
        if _dot(r, r) <= tol**2 * norm2:
            return sol
        z = _apply_blocks(inv, r, f.ell)
        new_rz = _dot(r, z)
        p = z + (new_rz / rz) * p
        rz = new_rz
    raise RuntimeError(f"Sternheimer PCG did not converge in {config.max_pcg_iters} iterations")


def _partial_vjp(fn, inputs, cotangent):
    """Differentiate only the designated slots, keeping their higher derivatives.

    A view creates a separate node for each partial derivative. The stationary
    point and adjoint share upstream tensors but never depend on these views.
    Detaching them here would incorrectly drop their response in double backward.
    """
    higher = torch.is_grad_enabled()
    with torch.enable_grad():
        slots = [t.view_as(t) if t.requires_grad else t for t in inputs]
        active = [t for t in slots if t.requires_grad]
        if not active:
            return (None,) * len(slots)
        out = fn(*slots)
        if not out.requires_grad:
            return (None,) * len(slots)
        grads = iter(
            torch.autograd.grad(out, active, grad_outputs=cotangent, allow_unused=True, create_graph=higher)
        )
    return tuple(next(grads) if t.requires_grad else None for t in slots)


class ImplicitPCGSolve(torch.autograd.Function):
    """Linear implicit solve with d lambda = H^-1 (d rhs - dH lambda)."""

    @staticmethod
    def forward(ctx, config, rhs, x, *inputs):
        sol = _pcg_solve(SCFFunctional(*inputs), x, rhs, config)
        ctx.config = config
        ctx.save_for_backward(sol, x, *inputs)
        return sol

    @staticmethod
    def backward(ctx, grad_sol):
        sol, x, *inputs = ctx.saved_tensors
        adj = ImplicitPCGSolve.apply(ctx.config, grad_sol, x, *inputs)
        partials = _partial_vjp(
            lambda point, *args: SCFFunctional(*args).hvp(point, sol),
            (x, *inputs),
            -adj,
        )
        return None, adj, *partials


class ImplicitVariationalSCF(torch.autograd.Function):
    """Attach the derivative of the nonlinear root, including dH/d(delta).

    Saving the returned root (rather than its detached input) lets the
    adjoint itself traverse the implicit solution in second derivatives.
    """

    @staticmethod
    def forward(ctx, config, root, *inputs):
        out = root.clone()
        ctx.config = config
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(out, *inputs)
        return out

    @staticmethod
    def backward(ctx, grad_root):
        if grad_root is None:
            return (None,) * len(ctx.needs_input_grad)
        x, *inputs = ctx.saved_tensors
        adj = ImplicitPCGSolve.apply(ctx.config, grad_root, x, *inputs)
        partials = _partial_vjp(lambda *args: SCFFunctional(*args).gradient(x), inputs, -adj)
        return None, None, *partials


class _StationaryEnergy(torch.autograd.Function):
    """Envelope derivative at fixed delta, with live delta in force training."""

    @staticmethod
    def forward(ctx, x, *inputs):
        ctx.save_for_backward(x, *inputs)
        return SCFFunctional(*inputs).energy(x)

    @staticmethod
    def backward(ctx, grad_energy):
        x, *inputs = ctx.saved_tensors
        return None, *_partial_vjp(lambda *args: SCFFunctional(*args).energy(x), inputs, grad_energy)


def _envelope(t):
    t = t.clamp(max=1)
    return (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())


def _reciprocal_factors(hartree, pos, cell, k_tf, disabled):
    if disabled or hartree.g_cutoff <= 0:
        empty = pos.new_empty(0)
        return pos.new_empty((0, 3)), empty, empty, empty
    g, norm, taper, volume = hartree._reciprocal_vectors(cell)
    g2 = norm.square()
    prefactor = 4 * math.pi * HARTREE_COULOMB_EV_A / volume
    kernel = prefactor * (-(hartree.smearing**2) * g2).exp() / (g2 + k_tf.square()) * taper
    g = F.pad(g, (0, 0, 0, 1))
    kernel = torch.cat((kernel, (prefactor / k_tf.square()).reshape(1)))
    # Reuse phases in every SCF and adjoint iteration for ordinary cells.
    if len(g) * len(pos) <= 2_000_000:
        angle = g @ pos.T
        return g, kernel, angle.cos(), angle.sin()
    return g, kernel, pos.new_empty(0), pos.new_empty(0)


class VariationalMultipoleSCF(nn.Module):
    """Predict a strictly convex functional and minimize it at each geometry."""

    def __init__(
        self, config: VariationalSCFConfig | None = None, *, cutoff: float = 4.0,
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
    ):
        super().__init__()
        self.config = config or VariationalSCFConfig()
        self.cutoff = cutoff
        self.n_shells = shells = physical_basis.n_shells if physical_basis is not None else 3
        width = self.config.hidden_dim
        self.species = nn.Embedding(100, 8)
        self.site_net = nn.Sequential(nn.Linear(64 + 8, width), nn.SiLU())
        self.factor = nn.Linear(width, 7 * shells * shells)
        self.anharmonic = nn.Linear(width, shells * 7)
        self.edge_net = nn.Sequential(nn.Linear(2 * width + 8, width), nn.SiLU())
        self.bond = nn.Linear(width, 2 * shells * 7)
        self.drive_edge = nn.Linear(width, shells * 7)
        self.drive_site = nn.ModuleList(
            nn.Linear(GROUPS[NATURAL_GROUP_FOR_ELL[degree]][0], shells, bias=False) for degree in range(7)
        )
        self.w_q = nn.Parameter(torch.tensor([0.012, -0.009, 0.006]))
        self.w_p = nn.Parameter(torch.tensor([0.010, 0.006, -0.008]))
        ell = torch.tensor([degree for degree in range(7) for _ in range(2 * degree + 1)])
        self.register_buffer("ell", ell, persistent=False)
        self.register_buffer("pool", F.one_hot(ell, 7).to(self.w_q), persistent=False)
        self.register_buffer("parity", torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]), persistent=False)
        self.register_buffer("multiplicity", torch.arange(1.0, 14.0, 2.0), persistent=False)
        self.register_buffer("identity", torch.eye(3), persistent=False)
        self.register_buffer("shell_identity", torch.eye(shells), persistent=False)
        self.register_buffer("frequencies", torch.arange(1.0, 9.0), persistent=False)
        # Small positive edge stiffness keeps the site preconditioner effective
        # even for high coordination. Scale the initial weights, never the gradients.
        scale = self.config.drive_init_scale
        with torch.no_grad():
            self.bond.bias.fill_(-4.5)
            for proj in self.drive_site:
                proj.weight.mul_(scale)
            self.drive_edge.weight.mul_(0.1 * scale)
            self.drive_edge.bias.mul_(0.1 * scale)
            if scale == 0:
                # Preserve the zero shift even with a nonzero pretrained Phi0, E0.
                self.w_q.zero_()
                self.w_p.zero_()
        self.field_bond = None
        self.w_p_field = None
        if self.config.enable_bond_dipole:
            self._init_field_bond()
        self.physical_basis = None
        if physical_basis is not None:
            self.bind_physical_basis(physical_basis)

    def bind_physical_basis(self, basis: AnalyticalPhysicalBasisDecoder) -> None:
        if basis.n_shells != self.n_shells or basis.l_max != 6:
            raise ValueError(f"Variational SCF requires n_shells={self.n_shells} and l_max=6")
        self.physical_basis = basis.to(self.identity.device)
        # Keep legacy state slots for checkpoint compatibility. The analytical
        # path never reads these parameters, even for the external field.
        self.w_q.requires_grad_(False)
        self.w_p.requires_grad_(False)
        if self.w_p_field is not None:
            self.w_p_field.requires_grad_(False)

    def _init_field_bond(self):
        self.w_p_field = nn.Parameter(self.w_p.detach().clone())
        self.field_bond = nn.Linear(self.config.hidden_dim, self.n_shells * 7).to(self.w_p).train(self.training)
        with torch.no_grad():
            self.field_bond.weight.mul_(self.config.drive_init_scale)
            self.field_bond.bias.zero_()

    def _dipole_jacobian(self, f, vec_cyclic, site, rbf, features, env):
        """Transpose the two dipole maps onto three Cartesian unit fields.

        J[alpha, i, shell, m] contracts directly with the multipole shift.
        No derivatives or Hessian assembly are needed to construct it.
        """
        # The macroscopic coupling survives disabling microscopic screening.
        # Legacy v1 models retain the original shared moment projection.
        wp_field = f.wp if self.w_p_field is None or self.physical_basis is not None else self.w_p_field
        onsite = self.identity[:, None, None, [1, 2, 0]] * wp_field[..., None]
        jac = F.pad(onsite, (1, 45)).expand(-1, len(site), -1, -1)
        if self.field_bond is None:
            return jac

        # Exchange i and j before pooling the two directed feature vectors.
        # gamma is even under reversal, so gamma : (bj - bi) is odd.
        i, j = f.edge
        reverse = self.edge_net(torch.cat((site[j], site[i], rbf), dim=1))
        gamma = self.field_bond(0.5 * (features + reverse)).view(-1, self.n_shells, 7) * env
        # Adjoint of _bonds' minus projection. The two directions contribute
        # equally, including for periodic self-images, hence the factor 1/2.
        vec = 0.5 * vec_cyclic[:, [2, 0, 1]].T[:, :, None, None]
        end = f.y * (gamma @ f.pool.T)
        start = f.y * ((gamma * f.parity) @ f.pool.T)
        return jac.index_add(1, j, vec * end).index_add(1, i, -vec * start)

    def functional(
        self,
        h_1: Tensor,
        s_1: Tensor,
        z: Tensor,
        edge: Tensor,
        vec_cyclic: Tensor,
        pos_def: Tensor,
        cell_def: Tensor,
        screening: dict,
        hartree: ScreenedHartreeLayer,
        *,
        disable_screening: bool = False,
        with_dipole: bool = False,
    ) -> SCFFunctional | tuple[SCFFunctional, Tensor]:
        site = self.site_net(torch.cat((s_1, self.species(z)), dim=1))
        shells = self.n_shells
        factor = self.shell_identity + 0.1 * self.factor(site).reshape(-1, 7, shells, shells)
        k = self.config.eta_min * self.shell_identity + factor @ factor.mT
        u = F.softplus(self.anharmonic(site)).reshape(-1, shells, 7)

        i, j = edge
        t = vec_cyclic.norm(dim=1) / self.cutoff
        env = _envelope(t)[:, None, None]
        rbf = (math.pi * t[:, None] * self.frequencies).sin()
        features = self.edge_net(torch.cat((site[i], site[j], rbf), dim=1))
        kappa = F.softplus(self.bond(features)).view(-1, 2, shells, 7).transpose(0, 1) * env
        sh = o3.spherical_harmonics(list(range(7)), vec_cyclic, normalize=True, normalization="component")[
            :, None, :
        ]
        y = sh * self.multiplicity.rsqrt()[self.ell]

        parts = []
        for degree, proj in enumerate(self.drive_site):
            n, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[degree]]
            parts.append(project_channels(proj, h_1[:, sl].reshape(len(z), n, 2 * degree + 1)))
        drive = torch.cat(parts, dim=2)
        radial = self.drive_edge(features).view(-1, shells, 7) * env
        drive = drive.index_add(0, i, (radial @ self.pool.T) * sh)

        if self.physical_basis is not None:
            wq, wp = self.physical_basis.moment_weights(z, drive.dtype)
        elif disable_screening:
            wq, wp = torch.zeros_like(self.w_q), torch.zeros_like(self.w_p)
        else:
            wq, wp = self.w_q, self.w_p
        # Delta E_screen + E_self_iso(delta) leaves this linear term
        # and the positive reciprocal quadratic form only.
        if not disable_screening:
            drive = drive - _adjoint(screening["phi"], screening["field_cart"], wq, wp)
        if self.physical_basis is not None:
            drive = _project_neutral(drive, wq)
        g, kernel, c, s = _reciprocal_factors(
            hartree, pos_def, cell_def, screening["k_tf"], disable_screening
        )
        f = SCFFunctional(
            drive,
            k,
            u,
            kappa,
            y,
            edge,
            self.ell,
            self.pool,
            self.parity,
            self.multiplicity,
            wq,
            wp,
            g,
            kernel,
            pos_def,
            c,
            s,
        )
        if with_dipole:
            return f, self._dipole_jacobian(f, vec_cyclic, site, rbf, features, env)
        return f

    def forward(
        self,
        f: SCFFunctional,
        *,
        caller_pos_grad: bool = False,
        caller_field_grad: bool = False,
        scf_max_iters: int | None = None,
        frozen_delta: Tensor | None = None,
    ):
        config = self.config if scf_max_iters is None else replace(self.config, max_scf_iters=scf_max_iters)
        if frozen_delta is not None:
            if frozen_delta.shape != f.drive.shape:
                raise ValueError(f"frozen_delta must have shape (N, {self.n_shells}, 49)")
            x = f.project(frozen_delta.detach())
            with torch.no_grad():
                grad = f.gradient(x)
                info = dict(
                    scf_iters=0,
                    scf_converged=False,
                    scf_residual_rms=grad.square().mean().sqrt(),
                    scf_residual_max=grad.abs().amax(),
                    scf_energy_history=f.energy(x).reshape(1),
                )
        else:
            x, info = solve_variational_scf(f, config)
            if config.max_scf_iters and config.require_convergence and not info["scf_converged"]:
                raise RuntimeError(
                    f"SCF did not converge in {config.max_scf_iters} iterations "
                    f"(residual RMS {float(info['scf_residual_rms']):.3e})"
                )

        response = (
            (self.training or caller_pos_grad or caller_field_grad)
            and config.max_scf_iters > 0 and frozen_delta is None
        )
        if response:
            x = ImplicitVariationalSCF.apply(config, x, *f)
        if response and not caller_pos_grad:
            energy = _StationaryEnergy.apply(x, *f)
        else:
            energy = f.energy(x)
        return dict(delta_coeff_scf=x, energy_scf_relax=energy, **info)


VariationalSCFLayer = VariationalMultipoleSCF


def _backbone_features(backbone, graph, pos, cell, strain=None):
    # Standalone consumes the periodic edge vectors, EqV3 consumes positions and cell.
    pos, cell, _, vec = graph.deformed_geometry(pos=pos, cell=cell, strain_raw=strain)
    energy, even, odd = backbone(graph.z, pos, cell, graph.edge_index, vec)
    return energy, (*even, *odd)


def _backbone_is_frozen(backbone):
    # The EqV3 shift is independent of both geometry and features.
    shift = backbone.potcar_ref.weight if isinstance(backbone, EqV3DifferentiableBackbone) else None
    return all(not p.requires_grad or p is shift for p in backbone.parameters())


@contextmanager
def _replay_rng(state):
    """Reuse EqV3's random edge frames without advancing the training RNG."""
    if state is None:
        yield
        return
    cpu, cuda = state
    with torch.random.fork_rng(devices=list(cuda)):
        torch.set_rng_state(cpu)
        for device, rng in cuda.items():
            torch.cuda.set_rng_state(rng, device)
        yield


class _FrozenBackboneLinearVJP(torch.autograd.Function):
    """Attach d(J^T g)/dg to an already evaluated first-order geometry VJP."""

    @staticmethod
    def forward(ctx, backbone, graph, rng_state, grad_pos, grad_strain, *g_x):
        ctx.backbone = backbone
        ctx.rng_state = rng_state
        ctx.save_for_backward(graph.z, graph.pos, graph.cell, graph.edge_index, graph.cell_shifts)
        if grad_strain is None:
            return (grad_pos.clone(),)
        return grad_pos.clone(), grad_strain.clone()

    @staticmethod
    @torch.no_grad()
    def backward(ctx, u_pos, u_strain=None):
        graph = DifferentiableCrystalGraph(*ctx.saved_tensors)
        pos_dot, cell_dot = u_pos, torch.zeros_like(graph.cell)
        if u_strain is not None:
            eps_dot = 0.5 * (u_strain + u_strain.T)
            pos_dot = pos_dot + graph.pos @ eps_dot
            cell_dot = graph.cell @ eps_dot

        # EqV3 uses high-rank linear inputs and gradient checkpointing (activation.py /
        # equiformer_v3.py), both of which break forward-mode AD under torch.no_grad().
        linear = F.linear
        orig_checkpoint = torch.utils.checkpoint.checkpoint

        def linear_2d(input, weight, bias=None):
            if input.ndim <= 2:
                return linear(input, weight, bias)
            out = linear(input.reshape(-1, input.shape[-1]), weight, bias)
            return out.reshape(*input.shape[:-1], out.shape[-1])

        def noop_checkpoint(
            function,
            *args,
            use_reentrant=None,
            context_fn=None,
            determinism_check=None,
            debug=None,
            preserve_rng_state=True,
            **kwargs,
        ):
            return function(*args, **kwargs)

        with _replay_rng(ctx.rng_state), fwAD.dual_level():
            pos = fwAD.make_dual(graph.pos, pos_dot)
            cell = fwAD.make_dual(graph.cell, cell_dot)
            F.linear = linear_2d
            torch.utils.checkpoint.checkpoint = noop_checkpoint
            try:
                _, features = _backbone_features(ctx.backbone, graph, pos, cell)
            finally:
                F.linear = linear
                torch.utils.checkpoint.checkpoint = orig_checkpoint
            tangents = []
            for feature in features:
                primal, tangent = fwAD.unpack_dual(feature)
                tangents.append(torch.zeros_like(primal) if tangent is None else tangent)
        return None, None, None, None, None, *tangents


class _FrozenBackbonePass:
    """Split a trial at the six dual-parity features, keeping only a first-order tape."""

    def __init__(self, backbone, graph, stress, *, reference=False):
        self.backbone = backbone
        self.graph = graph
        self.stress = stress
        self.reference = reference
        self.rng_state = None
        if isinstance(backbone, EqV3DifferentiableBackbone):
            device = graph.pos.device
            cuda = {device: torch.cuda.get_rng_state(device)} if device.type == "cuda" else {}
            self.rng_state = torch.get_rng_state(), cuda
        if reference:
            # The Born anchor depends only on strain. Recompute its VJP after
            # releasing the main tape so two backbone tapes never coexist.
            with torch.no_grad():
                energy, features = _backbone_features(backbone, graph, graph.pos, graph.cell)
        else:
            self.tape = self._record()
            energy, features, _ = self.tape
        self.leaves = tuple(t.detach().requires_grad_() for t in features)
        self.energy = energy.detach()
        if (
            not reference and isinstance(backbone, EqV3DifferentiableBackbone)
            and backbone.potcar_ref.weight.requires_grad
        ):
            # Add an exactly zero primal to preserve even the last bit of E_base.
            shift = backbone.potcar_ref(graph.z).sum().to(energy)
            self.energy = self.energy + (shift - shift.detach())

    def _record(self):
        pos = self.graph.pos.detach().clone().requires_grad_()
        strain = pos.new_zeros(3, 3, requires_grad=True) if self.stress else None
        energy, features = _backbone_features(self.backbone, self.graph, pos, self.graph.cell, strain)
        return energy, features, (pos, strain) if self.stress else (pos,)

    def vjp(self, g_x, *, include_energy=True, retain_graph=False):
        if self.reference:
            # The reference energy itself is absent from electric enthalpy.
            with _replay_rng(self.rng_state):
                _, features, targets = self._record()
            surrogate = targets[0].new_zeros(())
        else:
            surrogate, features, targets = self.tape
            if not include_energy:
                surrogate = targets[0].new_zeros(())
            if not retain_graph:
                del self.tape
        for x, g in zip(features, g_x):
            surrogate = surrogate + _dot(x, g.detach())
        # Isolated sites may lack any geometric dependence.
        surrogate = surrogate + 0.0 * sum(t.sum() for t in targets)
        grads = torch.autograd.grad(surrogate, targets, create_graph=False, retain_graph=retain_graph)
        if not any(g.requires_grad for g in g_x):
            return grads
        grad_pos = grads[0].detach()
        grad_strain = grads[1].detach() if self.stress else None
        del surrogate, features, grads
        return _FrozenBackboneLinearVJP.apply(
            self.backbone, self.graph, self.rng_state, grad_pos, grad_strain, *g_x,
        )


def _dipole_grad(component, pos, *extra, higher, retain_graph, bb=None):
    """Differentiate one dipole component with respect to positions and optionally field."""
    leaves = bb.leaves if bb is not None else ()
    # Higher derivatives need the downstream graph. Only subsequent dipole
    # components need the first-order backbone tape.
    partials = torch.autograd.grad(
        component, (*leaves, pos, *extra), create_graph=higher,
        retain_graph=higher or retain_graph, allow_unused=bb is not None,
    )
    if bb is None:
        return partials
    g_x = [torch.zeros_like(x) if g is None else g for x, g in zip(leaves, partials)]
    dr, *rest = partials[len(leaves):]
    # The dipole depends on the backbone only through its six features.
    (dr_bb,) = bb.vjp(g_x, include_energy=False, retain_graph=retain_graph)
    return (dr + dr_bb, *rest)


def _frozen_mechanical_grads(energy, targets, passes):
    """Sum explicit geometry derivatives and J^T g for each feature path."""
    leaves = [t for bb in passes for t in bb.leaves]
    inputs = [*leaves, *targets]
    partials = torch.autograd.grad(
        energy, inputs, create_graph=True, retain_graph=True, allow_unused=True,
    )
    grads = [torch.zeros_like(t) if g is None else g for t, g in zip(inputs, partials)]
    direct = grads[len(leaves):]
    offset = 0
    for bb in passes:
        n = len(bb.leaves)
        response = bb.vjp(grads[offset:offset + n])
        if not bb.reference:
            direct[0] = direct[0] + response[0]
        if bb.stress:
            direct[1] = direct[1] + response[1]
        offset += n
    return direct


class FrozenTrialCache(TypedDict):
    h_1: Tensor
    s_1: Tensor
    coeff: Tensor
    screening: dict[str, Tensor]
    dipoles_cart: Tensor
    born_trial_dipole: Tensor


class PxDSCFModel(nn.Module):
    """Take ownership of the trial model and enable C2 cutoff tails for SCF.

    Energy components and flow_info["screening"] refer to the trial state.
    Top-level coefficients, moments, potentials, DOS and probes are relaxed.
    """

    def __init__(
        self,
        base: PxDEPCModel | None = None,
        scf_config: VariationalSCFConfig | None = None,
        *,
        config: PxDEPCConfig | None = None,
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
        **model_kwargs,
    ):
        super().__init__()
        if isinstance(config, VariationalSCFConfig):
            if scf_config is not None:
                raise ValueError(
                    "Pass VariationalSCFConfig as `scf_config=` or `config=`, not both"
                )
            scf_config = config
            config = None
        if base is not None and (config is not None or model_kwargs):
            raise ValueError("Pass either a constructed base model or EPC construction arguments")
        self.base = base if base is not None else PxDEPCModel(
            config=config, physical_basis=physical_basis, **model_kwargs
        )
        if base is not None and physical_basis is not None:
            self.base.bind_physical_basis(physical_basis)
        self.use_frozen_backbone_jvp = True
        # A smooth new bond term alone would still inherit the C1 edge
        # dependence of the trial features. Only the wrapped modules opt in.
        for module in (
            self.bridge.moments,
            self.bridge.branch,
            self.bridge.flow_refiner,
            self.decoder,
            self.epc_head,
        ):
            module.c2_cutoff = True
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            for module in (self.backbone, *self.backbone.blocks):
                module.c2_cutoff = True
        self.bridge.flow_refiner.hartree.enable_c2_taper()
        self.scf_layer = VariationalMultipoleSCF(
            scf_config, cutoff=self.config.cutoff, physical_basis=self.base.physical_basis,
        ).to(device=self.dev, dtype=self._inference_dtype())
        self.born_head = self.eps_bg_head = None
        self._dielectric_config = None
        self.train(self.base.training)
        self._restore_angular_precision()

    def bind_physical_basis(self, basis: AnalyticalPhysicalBasisDecoder) -> None:
        """Switch a loaded model to a shared analytical trial and response map."""
        self.base.bind_physical_basis(basis)
        self.scf_layer.bind_physical_basis(basis)

    def train(self, mode=True):
        """Keep the frozen trial trunk in inference mode during SCF fitting."""
        if not isinstance(mode, bool):
            raise ValueError("Expected boolean training mode")
        self.training = mode
        train_base = mode and any(p.requires_grad for p in self.base.parameters())
        for name, module in self.named_children():
            module.train(train_base if name == "base" else mode)
        return self

    @property
    def config(self):
        return self.base.config

    @property
    def dev(self):
        return self.base.dev

    @property
    def backbone(self):
        return self.base.backbone

    @property
    def bridge(self):
        return self.base.bridge

    @property
    def decoder(self):
        return self.base.decoder

    @property
    def epc_head(self):
        return self.base.epc_head

    @property
    def dos_head(self):
        return self.base.dos_head

    @property
    def wannier_head(self):
        return getattr(self.base, "wannier_head", None)

    def _inference_dtype(self, dtype=None):
        return self.base._inference_dtype(dtype)

    @torch.no_grad()
    def _restore_angular_precision(self):
        # .double() alone retains the FP32 rounding of e3nn constants.
        # Recompute only fixed CG tables and preserve the saved phase convention.
        if self._inference_dtype() != torch.float64:
            return
        for name, buf in self.base.named_buffers():
            if name.startswith("bridge.bridge.cg_") or (
                name.startswith("backbone.blocks.") and ".w3j_cross_" in name
            ):
                cg = o3.wigner_3j(*(n // 2 for n in buf.shape), dtype=buf.dtype, device=buf.device)
                cg = cg * math.sqrt(buf.shape[-1])
                buf.copy_(cg * _dot(buf, cg).sign())

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._restore_angular_precision()
        return self

    def load_pxd_bridge_checkpoint(self, path):
        result = self.base.load_pxd_bridge_checkpoint(path)
        self._restore_angular_precision()
        return result

    def attach_dielectric_heads(
        self, *, born=True, eps_bg=True, hidden=64, bond=False, tensor_product=False,
        alpha_min=1e-6, bound=3.0,
    ):
        """Initialize optional residual Born and polarizability heads on trial features.

        Call before constructing the optimizer. Passing both switches as False
        removes the heads and leaves the intrinsic dipole response intact.
        """
        if (
            any(type(v) is not bool for v in (born, eps_bg, bond, tensor_product))
            or type(hidden) is not int or hidden < 1
            or not 0 <= alpha_min < math.inf or not 0 < bound < math.inf
        ):
            raise ValueError("Invalid dielectric head configuration")
        self._dielectric_config = dict(
            born=born, eps_bg=eps_bg, hidden=hidden, bond=bond, tensor_product=tensor_product,
            alpha_min=alpha_min, bound=bound,
        ) if born or eps_bg else None
        self.born_head = BornChargeHead(
            hidden, bond=bond, tensor_product=tensor_product, cutoff=self.config.cutoff
        ) if born else None
        self.eps_bg_head = EpsInfHead(hidden, alpha_min=alpha_min, bound=bound) if eps_bg else None
        for head in (self.born_head, self.eps_bg_head):
            if head is not None:
                head.to(self.scf_layer.w_p).train(self.training)
        return self

    enable_dielectric_heads = attach_dielectric_heads

    def _eps_bg(self, graph, trial):
        eye = self.scf_layer.identity.double()
        if self.eps_bg_head is None:
            return torch.zeros_like(eye)
        return self.eps_bg_head(graph, trial) - eye

    def linear_dielectric_response(
        self, graph: DifferentiableCrystalGraph, *, create_graph: bool | None = None,
        precomputed_born_trial: Tensor | None = None,
        check_insulator=False, gap_eV=None, min_gap=0.1, provenance=None,
    ):
        """Zero-field clamped-ion permittivity and Born charges [site, field, displacement].

        One nonlinear solve and three shared Sternheimer solves. Each dipole
        component seeds ImplicitVariationalSCF.backward with J[alpha]. Its
        adjoint gives both -Lambda^T dg/dR and +Lambda^T J^T for a zero field
        probe, while the direct path adds (dJ/dR) delta. Keeping the probe
        upstream of the root also preserves parameter and geometry derivatives.

        Supplying d(d_trial)/dR for this same geometry skips three trunk VJPs.
        The SCF response still includes all geometry derivatives of the trunk.
        For parameter gradients with a frozen backbone, share its first-order
        tape across rows and replay the geometry JVP during backward.
        """
        if check_insulator:
            validate_insulator(
                provenance=provenance or "scf_linear_response", gap_eV=gap_eV, min_gap=min_gap
            )
        return self._linear_response(graph, create_graph, precomputed_born_trial)

    @staticmethod
    def _trial_born(d_trial, pos, *, higher, retain_graph, bb=None):
        # Zero anchors also cover isolated sites lacking position dependence.
        anchor = 0.0 * pos.sum()
        rows = [
            _dipole_grad(
                d + anchor, pos, higher=higher, retain_graph=retain_graph or alpha < 2, bb=bb,
            )[0]
            for alpha, d in enumerate(d_trial)
        ]
        return torch.stack(rows, dim=1).double()

    @torch.enable_grad()
    def build_frozen_trial_cache(self, graph: DifferentiableCrystalGraph) -> FrozenTrialCache:
        """Compute detached equilibrium features and the trial dipole's exact Born term."""
        if self.base.training or any(p.requires_grad for p in self.base.parameters()):
            raise ValueError("Trial caching requires a frozen base in eval mode")
        pos = graph.pos.detach().requires_grad_()
        trial = self.base.forward_graph(replace(graph, pos=pos), compute_forces=False)
        born = self._trial_born(trial["dipoles_cart"].sum(0), pos, higher=False, retain_graph=False)
        flow = trial["flow_info"]
        # Avoid serializing any larger parent storages behind tensor views.
        return FrozenTrialCache(
            h_1=trial["h_1"].detach().clone(),
            s_1=flow["s_1"].detach().clone(),
            coeff=trial["coeff"].detach().clone(),
            screening={
                key: flow["screening"][key].detach().clone() for key in ("phi", "field_cart", "k_tf")
            },
            dipoles_cart=trial["dipoles_cart"].detach().clone(),
            born_trial_dipole=born.detach(),
        )

    def linear_dielectric_response_cached(
        self, graph: DifferentiableCrystalGraph, trial_cache: FrozenTrialCache, *,
        create_graph: bool | None = None,
    ) -> dict[str, Tensor]:
        """Evaluate the SCF and residual heads without rerunning the frozen trunk.

        The caller must supply the cache for this exact geometry. Clamped-ion
        permittivity is exact. The Born SCF term differentiates explicit
        geometry only, holding the trial features and screening fixed.
        """
        return self._linear_response(graph, create_graph, trial_cache["born_trial_dipole"], trial_cache)

    @torch.enable_grad()
    def _linear_response(self, graph, create_graph, precomputed_born_trial, trial_cache=None):
        higher = (
            bool(self.training or graph.pos.requires_grad or graph.cell.requires_grad)
            if create_graph is None
            else bool(create_graph)
        )
        if trial_cache is not None or precomputed_born_trial is not None:
            if (
                not isinstance(precomputed_born_trial, Tensor)
                or precomputed_born_trial.shape != (len(graph.z), 3, 3)
                or precomputed_born_trial.is_complex()
                or not torch.isfinite(precomputed_born_trial).all()
            ):
                raise ValueError("precomputed_born_trial must be a finite real tensor of shape (N, 3, 3)")
            if higher and not precomputed_born_trial.requires_grad and any(
                p.requires_grad for p in self.base.parameters()
            ):
                raise ValueError("Detached precomputed_born_trial would drop gradients to trainable base parameters")
        use_jvp = (
            trial_cache is None and self.use_frozen_backbone_jvp and higher
            and not graph.pos.requires_grad and not graph.cell.requires_grad
            and all(not p.requires_grad for p in self.backbone.parameters())
        )
        bb = _FrozenBackbonePass(self.backbone, graph, stress=False) if use_jvp else None
        pos = graph.pos.view_as(graph.pos) if graph.pos.requires_grad else graph.pos.detach().requires_grad_()
        graph = replace(graph, pos=pos)
        vec = graph.deformed_geometry()[3]
        if bb is not None:
            trial = self.base._trial_from_backbone(
                graph, pos, graph.cell, vec, bb.energy, bb.leaves,
                flow_steps=None, disable_screening=False,
            )
        elif trial_cache is None:
            trial = self.base.forward_graph(graph, compute_forces=False)
        else:
            trial = dict(
                h_1=trial_cache["h_1"], coeff=trial_cache["coeff"], dipoles_cart=trial_cache["dipoles_cart"],
                flow_info=dict(s_1=trial_cache["s_1"], screening=trial_cache["screening"]),
            )
        flow = trial["flow_info"]
        f, jac = self.scf_layer.functional(
            trial["h_1"], flow["s_1"], graph.z, graph.edge_index, vec,
            pos, graph.cell, flow["screening"], self.bridge.flow_refiner.hartree, with_dipole=True,
        )
        field = pos.new_zeros(3, requires_grad=True)
        state = self.scf_layer(f.with_field(field, jac), caller_pos_grad=True)
        d_scf = (jac * state["delta_coeff_scf"]).sum((1, 2, 3))
        d_trial = trial["dipoles_cart"].sum(0)

        # Differentiate the trial dipole separately for attribution. It has no
        # SCF dependence. Zero anchors also cover isolated sites and frozen SCF.
        anchor = 0.0 * pos.sum()
        if precomputed_born_trial is None:
            trial_higher = higher and (bb is None or any(p.requires_grad for p in self.base.parameters()))
            born_trial = self._trial_born(d_trial, pos, higher=trial_higher, retain_graph=True, bb=bb)
        else:
            born_trial = precomputed_born_trial.to(device=pos.device, dtype=torch.float64)
            if not higher:
                born_trial = born_trial.detach()
        rows = [
            _dipole_grad(
                d + anchor + 0.0 * field.sum(), pos, field,
                higher=higher, retain_graph=alpha < 2, bb=bb,
            )
            for alpha, d in enumerate(d_scf)
        ]
        with torch.set_grad_enabled(higher):
            born_scf = torch.stack([dr for dr, _ in rows], dim=1).double()
            chi = torch.stack([de for _, de in rows]).double()
            eps_scf = _prefactor(graph.cell.double()) * (0.5 * (chi + chi.T))
            eps_bg = self._eps_bg(graph, trial)
            born_bg = (self.born_head(graph, trial) if self.born_head is not None
                       else torch.zeros_like(born_scf))
            raw = born_bg + born_trial + born_scf
            return dict(
                eps_inf=self.scf_layer.identity.double() + eps_bg + eps_scf,
                eps_inf_scf=eps_scf, eps_inf_bg=eps_bg,
                born=project_born_asr(raw), born_raw=raw, born_scf=born_scf,
                born_trial_dipole=born_trial, born_bg=born_bg,
                zero_field_dipole=(d_trial + d_scf).double(),
                scf_iters=state["scf_iters"], scf_converged=state["scf_converged"],
                scf_residual_rms=state["scf_residual_rms"],
            )

    def _reference_dipole(self, graph, reference, strain, flow_steps, disable_screening, frozen_passes):
        """Residual Born tangent Z0(R_ref) u on the supplied unwrapped branch."""
        ref = reference.detach().to(graph.pos)
        if strain is not None:
            ref = ref @ (self.scf_layer.identity + 0.5 * (strain + strain.T))
        # A different periodic image or a cutoff crossing can change even the
        # integer shifts of the reference graph. Only topology is non-live.
        edges, shifts = find_periodic_neighbors(
            ref.detach().double().cpu().numpy(), graph.cell.detach().double().cpu().numpy(),
            cutoff=self.config.cutoff,
        )
        anchor = replace(
            graph, pos=ref, edge_index=torch.as_tensor(edges, device=ref.device),
            cell_shifts=torch.as_tensor(shifts, device=ref.device, dtype=ref.dtype),
        )
        if frozen_passes and strain is not None:
            # At zero strain the saved reference geometry has no live coordinates.
            raw = replace(anchor, pos=ref.detach(), cell=anchor.cell.detach())
            bb = _FrozenBackbonePass(self.backbone, raw, stress=True, reference=True)
            frozen_passes.append(bb)
            trial = self.base._trial_from_backbone(
                anchor, ref, anchor.cell, anchor.deformed_geometry()[-1],
                bb.energy, bb.leaves, flow_steps, disable_screening,
            )
        else:
            trial = self.base.forward_graph(
                anchor, compute_forces=False, flow_steps=flow_steps, disable_screening=disable_screening
            )
        born = self.born_head(anchor, trial)
        return (born @ (graph.pos - ref).double().unsqueeze(-1)).sum(0).squeeze(-1)

    def forward_graph(
        self,
        graph: DifferentiableCrystalGraph,
        compute_forces=True,
        compute_stress=False,
        decompose_forces=False,
        flow_steps=None,
        probe_tuple=None,
        *,
        disable_screening=False,
        scf_max_iters=None,
        frozen_delta=None,
        return_functional=False,
        external_field: Tensor | None = None,
        field_ref_pos: Tensor | None = None,
    ):
        """Solve at fixed Cartesian field (V/angstrom) and optional clamped shift.

        With a field, energy is electric enthalpy F. The macroscopic dipole
        D = -dF/dE includes the induced background. internal_energy removes
        all explicit field terms at the same relaxed multipole shift.
        legendre_energy = F + E.D also includes the background polarization cost.
        """
        if external_field is not None:
            if (
                not isinstance(external_field, Tensor) or external_field.shape != (3,)
                or external_field.is_complex() or not torch.isfinite(external_field).all()
            ):
                raise ValueError("external_field must be a finite Cartesian tensor of shape (3,) in V/angstrom")
            if self.born_head is not None:
                if field_ref_pos is None and not external_field.any():
                    field_ref_pos = graph.pos.detach()
                if (
                    not isinstance(field_ref_pos, Tensor) or field_ref_pos.shape != graph.pos.shape
                    or field_ref_pos.is_complex() or not torch.isfinite(field_ref_pos).all()
                ):
                    raise ValueError(
                        "A finite field with a residual Born head requires finite unwrapped "
                        "field_ref_pos of shape (N, 3). linear_dielectric_response(graph) needs no reference."
                    )
        compute_forces = compute_forces or decompose_forces
        field_grad = external_field is not None and external_field.requires_grad
        caller_pos_grad = bool(graph.pos.requires_grad or graph.cell.requires_grad)
        higher = self.training or caller_pos_grad or field_grad
        mechanical = compute_forces or compute_stress
        use_jvp = (
            self.use_frozen_backbone_jvp and self.training and mechanical
            and not (caller_pos_grad or field_grad or decompose_forces)
            and _backbone_is_frozen(self.backbone)
        )
        pos = graph.pos
        if mechanical and not pos.requires_grad:
            pos = pos.detach().clone().requires_grad_(True)
        strain = pos.new_zeros(3, 3, requires_grad=True) if compute_stress else None
        with torch.set_grad_enabled(higher or mechanical):
            pos_def, cell_def, _, vec = graph.deformed_geometry(pos=pos, strain_raw=strain)
            trial_graph = replace(graph, pos=pos_def, cell=cell_def)
            frozen_passes = []
            if use_jvp:
                bb = _FrozenBackbonePass(self.backbone, graph, compute_stress)
                frozen_passes.append(bb)
                out = self.base._trial_from_backbone(
                    graph, pos_def, cell_def, vec, bb.energy, bb.leaves, flow_steps, disable_screening,
                )
            elif decompose_forces and not higher:
                # In inference mode without outer pos.requires_grad, base force decomposition
                # only needs first-order VJPs; passing pos_def.requires_grad=True would trigger
                # 5 redundant create_graph=True double-backward passes through 30M EqV3.
                base_decomp = self.base.forward_graph(
                    replace(graph, pos=pos_def.detach(), cell=cell_def.detach()),
                    compute_forces=True,
                    decompose_forces=True,
                    flow_steps=flow_steps,
                    disable_screening=disable_screening,
                )
                out = self.base.forward_graph(
                    trial_graph,
                    compute_forces=False,
                    decompose_forces=False,
                    flow_steps=flow_steps,
                    disable_screening=disable_screening,
                )
                for k_dec in (
                    "forces",
                    "forces_base",
                    "forces_epc_direct",
                    "forces_coeff_feedback",
                    "forces_screen_feedback",
                    "forces_latent_electronic",
                    "forces_electronic_joint",
                    "forces_density_feedback",
                ):
                    if k_dec in base_decomp:
                        out[k_dec] = base_decomp[k_dec]
                del base_decomp
            else:
                out = self.base.forward_graph(
                    trial_graph,
                    compute_forces=decompose_forces,
                    decompose_forces=decompose_forces,
                    flow_steps=flow_steps,
                    disable_screening=disable_screening,
                )
            flow = out["flow_info"]
            screening = flow["screening"]
            hartree = self.bridge.flow_refiner.hartree
            if decompose_forces:
                # Independent slots for the explicit geometry and trial screening
                # state let us attribute the extra force by the same VJP convention
                # as PxDEPCModel, including the cross term with the trial field.
                explicit = pos.clone()
                pos_def, cell_def, _, vec = graph.deformed_geometry(pos=explicit, strain_raw=strain)
                moments = [out[key].clone() for key in ("charges", "dipoles_cart", "k_tf")]
                if not disable_screening:
                    screening = hartree.solve_electrostatics(*moments, pos_def, cell_def)

            f = self.scf_layer.functional(
                out["h_1"],
                flow["s_1"],
                graph.z,
                graph.edge_index,
                vec,
                pos_def,
                cell_def,
                screening,
                hartree,
                disable_screening=disable_screening,
                with_dipole=external_field is not None,
            )
            if external_field is not None:
                f, jac = f
                field = external_field.to(pos)
                # Constant zero fields take the v1 energy/force path exactly.
                # A live zero must retain the field derivative at the origin.
                couple = field_grad or bool(field.any())
                if couple:
                    f = f.with_field(field, jac)
            out.update(
                self.scf_layer(
                    f,
                    caller_pos_grad=caller_pos_grad,
                    caller_field_grad=field_grad,
                    scf_max_iters=scf_max_iters,
                    frozen_delta=frozen_delta,
                )
            )
            if return_functional:
                out["scf_functional"] = f
            x = out["delta_coeff_scf"]
            relax = out["energy_scf_relax"]
            out["energy"] = out["energy"] + relax
            correction = None
            if external_field is not None:
                trial_p = moments[1] if decompose_forces else out["dipoles_cart"]
                permanent = trial_p.sum(0).double()
                induced = torch.zeros_like(permanent)
                if self.born_head is not None:
                    permanent = permanent + self._reference_dipole(
                        replace(trial_graph, pos=pos_def), field_ref_pos, strain,
                        flow_steps, disable_screening, frozen_passes,
                    )
                if couple:
                    field64 = field.double()
                    if self.eps_bg_head is not None:
                        induced = (self._eps_bg(trial_graph, out) @ field64) / _prefactor(cell_def.double())
                    # The variational dipole is already in the shifted drive.
                    correction = -(field64 @ (permanent + 0.5 * induced)).to(relax)
                    out["energy"] = out["energy"] + correction
                permanent = permanent + (jac * x).sum((1, 2, 3)).double()
                dipole = permanent + induced
                out.update(
                    electric_enthalpy=out["energy"],
                    internal_energy=out["energy"] + field.double() @ (permanent + 0.5 * induced),
                    legendre_energy=out["energy"] + field.double() @ dipole,
                    macroscopic_dipole=dipole,
                    macroscopic_polarization=dipole / cell_def.double().det().abs(),
                )
            out["coeff_trial"] = out["coeff"]
            out["coeff"] = coeff = out["coeff_trial"] + x
            if self.base.physical_basis is not None:
                q, p = f.moments(coeff)
                out.update(charges=q, dipoles_cart=p)
            elif not disable_screening:
                dq, dp = f.moments(x)
                q, p = out["charges"] + dq, out["dipoles_cart"] + dp
            if not disable_screening:
                total = hartree.solve_electrostatics(q, p, out["k_tf"], pos_def, cell_def)
                out.update(charges=q, dipoles_cart=p, phi=total["phi"], field_cart=total["field_cart"])
            if self.dos_head is not None:
                out["dos_ef"] = self.dos_head(flow["s_1"], coeff, out["k_tf"], graph.z)
            if probe_tuple is not None:
                out["probe_density"] = self.decoder.field(coeff, graph.z, *probe_tuple)

            if mechanical:
                targets = [pos] + ([strain] if compute_stress else [])
                # Also handle isolated sites with no geometric dependence.
                anchor = 0.0 * sum(t.sum() for t in targets)
                if frozen_passes:
                    downstream = out["energy_epc"] + out["energy_screen"] + relax
                    if correction is not None:
                        downstream = downstream + correction
                    grads = _frozen_mechanical_grads(downstream + anchor, targets, frozen_passes)
                else:
                    grads = torch.autograd.grad(
                        out["energy"] + anchor,
                        targets,
                        create_graph=higher,
                        retain_graph=higher or decompose_forces,
                    )
                if compute_forces:
                    forces = -grads[0]
                    if decompose_forces:
                        self._decompose(out, forces, pos, explicit, moments, higher, correction)
                    out["forces"] = forces
                if compute_stress:
                    stress = grads[-1] / cell_def.det().abs()
                    out["stress_tensor"] = 0.5 * (stress + stress.T)
                    out["stress"] = sym_tensor_to_voigt(stress)
            return out

    @staticmethod
    def _decompose(out, forces, pos, explicit, moments, higher, correction):
        active = [t for t in moments if t.requires_grad]
        extra = out["energy_scf_relax"]
        if correction is not None:
            extra = extra + correction
        direct, *grad = torch.autograd.grad(
            extra + explicit.sum() * 0,
            [explicit, *active],
            create_graph=higher,
            retain_graph=True,
            allow_unused=True,
        )
        out["forces_scf_relax"] = forces - out["forces"]
        out["forces_epc_direct"] = out["forces_epc_direct"] - direct
        pairs = [(v, g) for v, g in zip(active, grad) if g is not None]
        if pairs:
            variables, weights = zip(*pairs)
            (feedback,) = torch.autograd.grad(
                variables,
                pos,
                grad_outputs=weights,
                create_graph=higher,
                retain_graph=higher,
                allow_unused=True,
            )
            if feedback is not None:
                out["forces_screen_feedback"] = out["forces_screen_feedback"] - feedback
        joint = forces - out["forces_base"] - out["forces_epc_direct"]
        out["forces_electronic_joint"] = joint
        out["forces_latent_electronic"] = joint - out["forces_coeff_feedback"] - out["forces_screen_feedback"]

    @torch.no_grad()
    def predict_grid_density(
        self,
        atoms,
        grid_shape,
        coeff=None,
        chunk_size=32768,
        dtype=None,
        *,
        external_field: Tensor | None = None,
        field_ref_pos: Tensor | None = None,
    ):
        from .graph import build_crystal_graph

        self.eval()
        if coeff is None:
            inf_dtype = self._inference_dtype(dtype)
            graph = build_crystal_graph(
                atoms, self.config.cutoff, device=self.dev, dtype=inf_dtype
            )
            field_t = (
                torch.as_tensor(external_field, device=self.dev, dtype=inf_dtype)
                if external_field is not None
                else None
            )
            ref_t = (
                torch.as_tensor(field_ref_pos, device=self.dev, dtype=inf_dtype)
                if field_ref_pos is not None
                else None
            )
            coeff = self.forward_graph(
                graph,
                compute_forces=False,
                external_field=field_t,
                field_ref_pos=ref_t,
            )["coeff"]
        return self.base.predict_grid_density(atoms, grid_shape, coeff, chunk_size, dtype)

    def _dielectric_heads(self):
        return nn.ModuleDict({
            name: getattr(self, name) for name in ("born_head", "eps_bg_head")
            if getattr(self, name) is not None
        })

    def save_checkpoint(self, path, extra=None):
        # The base decoder owns the shared tables in the checkpoint. This
        # keeps a single source for the trial and variational moment maps.
        state = self.scf_layer.state_dict()
        if self.scf_layer.physical_basis is not None:
            state = {key: value for key, value in state.items() if not key.startswith("physical_basis.")}
        self._check_state(state)
        config = asdict(self.scf_layer.config)
        metadata = dict(scf_version="PxD-SCF-v1", scf_config=config, scf_layer=state)
        if not config["enable_bond_dipole"] and self._dielectric_config is None:
            del config["enable_bond_dipole"]  # exact v1 schema for older readers
        else:
            metadata["scf_version"] = "PxD-SCF-Field-v1"
            heads = self._dielectric_heads().state_dict()
            self._check_state(heads)
            metadata["scf_dielectric"] = dict(config=self._dielectric_config, weights=heads)
        if extra and extra.keys() & (metadata.keys() | {"scf_dielectric"}):
            raise ValueError("Cannot override SCF checkpoint keys")
        self.base.save_checkpoint(path, extra={**metadata, **(extra or {})})

    @staticmethod
    def _check_state(state, dtype=None):
        for name, value in state.items():
            if not isinstance(value, Tensor) or not torch.isfinite(value.to(dtype=dtype)).all():
                raise ValueError(f"Invalid or non-finite SCF tensor {name}")

    @classmethod
    def _read_scf(cls, path, dtype):
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint {path} must contain a dictionary")
        if not any(k in state for k in ("scf_config", "scf_layer", "scf_version", "scf_dielectric")):
            return None, None, None  # upstream EPC warm start
        field = state.get("scf_dielectric")
        if (
            state.get("scf_version") != ("PxD-SCF-Field-v1" if field is not None else "PxD-SCF-v1")
            or not isinstance(state.get("scf_config"), dict)
            or not isinstance(state.get("scf_layer"), dict)
        ):
            raise ValueError("Incomplete or incompatible PxD-SCF checkpoint")
        cls._check_state(state["scf_layer"], dtype)
        if field is not None:
            if (
                not isinstance(field, dict) or not isinstance(field.get("weights"), dict)
                or "config" not in field
                or (field["config"] is not None and not isinstance(field["config"], dict))
            ):
                raise ValueError("Incomplete dielectric checkpoint")
            cls._check_state(field["weights"], dtype)
        return VariationalSCFConfig(**state["scf_config"]), state["scf_layer"], field

    def _restore_heads(self, field):
        config = field["config"] if field is not None else None
        if self._dielectric_config != config:
            self.attach_dielectric_heads(**(config or dict(born=False, eps_bg=False)))
        if field is not None:
            heads = self._dielectric_heads().to(self.scf_layer.w_p)
            heads.load_state_dict(field["weights"], strict=True)

    def _restore_scf(self, saved, weights, field):
        layer = self.scf_layer
        if layer.config.enable_bond_dipole:
            if layer.field_bond is None:
                layer._init_field_bond()
            if not saved.enable_bond_dipole:
                # Upgrade v1 only on request, preserving all existing tensors.
                weights = {**weights, **layer.field_bond.state_dict(prefix="field_bond.")}
            if "w_p_field" not in weights and "w_p" in weights:
                # Both v1 and early Field-v1 shared the saved screening scale.
                weights = {**weights, "w_p_field": weights["w_p"].detach().clone()}
        else:
            layer.field_bond = None
            layer.w_p_field = None
        if layer.physical_basis is not None:
            weights = {**weights, **layer.physical_basis.state_dict(prefix="physical_basis.")}
        layer.load_state_dict(weights, strict=True)
        self._restore_heads(field)

    @classmethod
    def from_checkpoint(cls, ckpt_path, *, scf_config=None, allow_warm_start: bool = False, **kwargs):
        saved, weights, field = cls._read_scf(ckpt_path, kwargs.get("dtype"))
        if saved is None and not allow_warm_start:
            raise ValueError(
                f"Checkpoint {ckpt_path} does not contain variational SCF state (PxD-SCF-v1). "
                "Load it with PxDEPCModel.from_checkpoint(), or pass allow_warm_start=True "
                "to initialize a fresh variational SCF layer on top of it."
            )
        base = PxDEPCModel.from_checkpoint(ckpt_path, _allow_scf_payload=True, **kwargs)
        model = cls(base, scf_config or saved)
        if saved is not None:
            model._restore_scf(saved, weights, field)
        return model

    def load_epc_checkpoint(self, path, *, allow_epc_only: bool = False, scf_config=None, **kwargs):
        saved, weights, field = self._read_scf(path, None)
        if saved is None and not allow_epc_only:
            raise ValueError(
                f"Checkpoint {path} does not contain variational SCF state (PxD-SCF-v1). "
                "Pass allow_epc_only=True to reload only the base EPC weights while keeping the current SCF layer."
            )
        if saved is not None and (
            saved.hidden_dim != self.scf_layer.config.hidden_dim
            or (scf_config is not None and scf_config.hidden_dim != saved.hidden_dim)
        ):
            raise ValueError("SCF hidden_dim differs from checkpoint. Use from_checkpoint().")
        self.base.load_epc_checkpoint(path, **kwargs)
        self._restore_angular_precision()
        self.scf_layer.to(dtype=self._inference_dtype())
        if saved is not None:
            self.scf_layer.config = scf_config or saved
            self._restore_scf(saved, weights, field)
