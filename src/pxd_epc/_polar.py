"""Harmonic insulating response in eV, Å, amu and SI seconds.

One 3-D crystal per call. Rows of cell are direct lattice vectors. The Born
axes are (site, electric field, Cartesian displacement), with positive e.
Only the projected static solve should be differentiated through degeneracies.
"""

from __future__ import annotations

from functools import lru_cache
from io import StringIO
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .screening import COULOMB_EV_A
from .wannier_epw import AMU_TO_EV_S2_A2, HBAR_EV_S, _optical_modes, _project_force_constants


__all__ = [
    "ifc_diagnostics", "force_constants_fd", "modal_response", "projected_response",
    "cartesian_wavevector", "nonanalytic_correction", "ir_permittivity",
    "site_group_response", "response_swaps", "harmonic_electric_enthalpy",
    "long_range_energy", "long_range_forces", "long_range_ifc",
    "long_range_q_ifc", "interpolate_polar_ifc",
    "neutral_coulomb", "write_phonopy_born",
]


def _check(x: Tensor, shape: tuple[int, ...], name: str) -> None:
    if x.shape != shape or x.dtype != torch.float64 or not torch.isfinite(x).all():
        raise ValueError(f"{name} must be a finite FP64 tensor of shape {shape}")


def _volume(cell: Tensor) -> Tensor:
    _check(cell, (3, 3), "cell")
    volume = torch.linalg.det(cell).abs()
    if not (0 < volume < math.inf):
        raise ValueError("cell must have nonzero finite volume")
    return volume


def _prefactor(cell: Tensor) -> Tensor:
    return 4 * math.pi * COULOMB_EV_A / _volume(cell)


def _charges(born: Tensor) -> Tensor:
    _check(born, (len(born), 3, 3), "born")
    if not len(born) or born.sum(0).abs().max() > 1e-10 * born.abs().sum().clamp_min(1):
        raise ValueError("born requires a nonempty crystal and per-crystal ASR projection")
    return born.permute(1, 0, 2).reshape(3, -1)


def _dielectric(eps_inf: Tensor) -> None:
    _check(eps_inf, (3, 3), "eps_inf")
    if not torch.allclose(eps_inf, eps_inf.T, atol=1e-10, rtol=1e-10) or (
            torch.linalg.cholesky_ex(eps_inf.detach()).info != 0):
        raise ValueError("eps_inf must be symmetric positive definite")


def _positive_masses(masses: Tensor, n: int) -> Tensor:
    _check(masses, (n,), "masses")
    if (masses <= 0).any():
        raise ValueError("masses must be positive")
    return masses


def ifc_diagnostics(phi: Tensor) -> dict[str, Tensor]:
    """Absolute maxima in eV/Å² before correction and size of the correction."""
    n = len(phi) // 3
    _check(phi, (3 * n, 3 * n), "phi")
    blocks = phi.reshape(n, 3, n, 3)
    projected = _project_force_constants(phi)
    return {
        "asymmetry": (phi - phi.T).abs().max(),
        "row_sum": blocks.sum(2).abs().max(),
        "column_sum": blocks.sum(0).abs().max(),
        "projection_change": (phi - projected).abs().max(),
        "projected_row_sum": projected.reshape_as(blocks).sum(2).abs().max(),
    }


def force_constants_fd(forces_fn, pos: Tensor, *, steps=(.005, .010, .015)) -> list[dict]:
    """Differentiate an FP64 force closure, rebuilding neighbors in each call.

    Caller supplies forces_fn(fresh_cartesian_positions) -> forces, holding
    the harmonic reference, cell and regime fixed across all endpoints.
    """
    _check(pos, (len(pos), 3), "pos")
    if not len(pos) or not steps:
        raise ValueError("Empty crystal or displacement sequence")

    def evaluate(p):
        f = forces_fn(p.detach().clone().requires_grad_(True)).detach()
        _check(f, pos.shape, "forces")
        return f

    f0 = evaluate(pos)
    records = []
    for h in steps:
        if not 0 < h < math.inf:
            raise ValueError("steps must be finite and positive")
        forward, backward = [], []
        for i in range(pos.numel()):
            d = torch.zeros_like(pos, memory_format=torch.contiguous_format)
            d.view(-1)[i] = h
            forward.append(((f0 - evaluate(pos + d)) / h).flatten())
            backward.append(((evaluate(pos - d) - f0) / h).flatten())
        plus, minus = torch.stack(forward, dim=1), torch.stack(backward, dim=1)
        raw = (plus + minus) / 2
        phi = _project_force_constants(raw)
        records.append(dict(step=h, raw=raw, phi=phi, residual_forces=f0,
                            one_sided_max=(plus - minus).abs().max(),
                            change_from_first=(phi - records[0]["phi"]).abs().max()
                            if records else phi.new_zeros(()),
                            diagnostics=ifc_diagnostics(raw)))
    return records


def modal_response(phi: Tensor, masses: Tensor, cell: Tensor, born: Tensor, *, tol_k: float) -> dict:
    """Γ optical spectrum and clamped-strain ionic response at zero field.

    Supply a resolution from convergence/force uncertainty, in eV/(amu Å²).
    Negative signed frequencies are retained. eps_ion is None if *any*
    optical mode is unstable or unresolved, even an IR-inactive mode.
    """
    if not 0 <= tol_k < math.inf:
        raise ValueError("tol_k must be finite and nonnegative")
    z, c = _charges(born), _prefactor(cell)
    _check(phi, (z.shape[1], z.shape[1]), "phi")
    _positive_masses(masses, len(born))
    h, v = _optical_modes(_project_force_constants(phi), masses)
    k = h.sign() * AMU_TO_EV_S2_A2 * (1e-3 * h / HBAR_EV_S).square()
    p = z @ v  # _optical_modes already returns physical, mass-normalized displacements.
    if not torch.isfinite(k).all() or not torch.isfinite(p).all():
        raise ValueError("Nonfinite mode curvature or charge")
    stable = bool((k > tol_k).all())
    return dict(meV=h, k=k, vectors=v, p=p, C=c, stable=stable, tol_k=tol_k,
                negative=k < 0, unstable=k < -tol_k, unresolved=k.abs() <= tol_k,
                near_soft=(k > tol_k) & (k <= 10 * tol_k),
                eps_ion=c * ((p / k) @ p.T) if stable else None,
                diagnostics=ifc_diagnostics(phi))


def projected_response(phi: Tensor, cell: Tensor, born: Tensor, *, tol_k: float = 0.) -> Tensor:
    """Differentiable mass-independent static ε_ion. Here tol_k is in eV/Å².

    This threshold is on *unweighted* curvatures. It is distinct from the
    mass-scaled spectral resolution in modal_response.
    """
    z, c = _charges(born), _prefactor(cell)
    _check(phi, (z.shape[1], z.shape[1]), "phi")
    if not 0 <= tol_k < math.inf:
        raise ValueError("tol_k must be finite and nonnegative")
    if len(born) == 1:
        return 0 * (c + z + phi)
    translations = torch.eye(3, dtype=phi.dtype, device=phi.device).repeat(len(born), 1)
    w = torch.linalg.qr(translations, mode="complete").Q[:, 3:]
    k = w.T @ _project_force_constants(phi) @ w
    a = z @ w
    # Check the spectrum out of the gradient path. No eigenvector derivatives.
    bounds = torch.linalg.eigvalsh(k.detach())
    if bounds[0] <= max(tol_k, torch.finfo(k.dtype).eps * len(k) * bounds[-1]):
        raise ValueError("Unstable, ill-conditioned or unresolved optical subspace")
    x = torch.cholesky_solve(a.T.contiguous(), torch.linalg.cholesky((k + k.T) / 2))
    if (k @ x - a.T).norm() > 1e-9 * a.norm().clamp_min(1):
        raise ValueError("Large projected static solve residual")
    return c * (a @ x)


def cartesian_wavevector(q_frac: Tensor, cell: Tensor) -> Tensor:
    """Convert reciprocal fractional row vector(s) to Cartesian Å⁻¹."""
    _volume(cell)
    return q_frac @ (2 * math.pi * torch.linalg.inv(cell).T)


def nonanalytic_correction(born: Tensor, eps_inf: Tensor, cell: Tensor, direction: Tensor,
                           *, masses: Tensor | None = None) -> Tensor:
    """Directional Γ limit Φ_NA or, with masses, D_NA. Apply once, only for LO."""
    _dielectric(eps_inf)
    _check(direction, (3,), "Cartesian direction")
    if direction.norm() == 0:
        raise ValueError("Cartesian direction cannot be zero")
    n = direction / direction.norm()
    b = _charges(born).T @ n
    if masses is not None:
        b = b / _positive_masses(masses, len(born)).sqrt().repeat_interleave(3)
    return _prefactor(cell) * torch.outer(b, b) / (n @ eps_inf @ n)


def _stable(modes: dict) -> None:
    if not modes["stable"]:
        raise ValueError("Unstable or unresolved optical subspace")


def ir_permittivity(modes: dict, eps_inf: Tensor, omega, gamma) -> Tensor:
    """e^{-iωt} diagonal damping. ω and assumed scalar/per-mode γ in rad/s."""
    _stable(modes)
    _dielectric(eps_inf)
    k, p = modes["k"], modes["p"]
    w = torch.as_tensor(omega, dtype=k.dtype, device=k.device)
    damping = torch.as_tensor(gamma, dtype=k.dtype, device=k.device)
    if (not torch.isfinite(w).all() or not torch.isfinite(damping).all()
            or (damping < 0).any() or (damping.ndim and damping.shape != k.shape)):
        raise ValueError("Require finite frequencies and nonnegative scalar or per-mode damping")
    if damping.ndim and (torch.isclose(k[1:], k[:-1], rtol=1e-10, atol=1e-14)
                         & (damping[1:] != damping[:-1])).any():
        raise ValueError("Damping must be constant within a degenerate multiplet")
    w = w[..., None]
    denominator = k - AMU_TO_EV_S2_A2 * (w.square() + 1j * damping * w)
    if (denominator.abs() == 0).any():
        raise ValueError("Undamped pole")
    pc = p.to(torch.complex128)
    return eps_inf + modes["C"] * ((pc / denominator[..., None, :]) @ pc.T)


def site_group_response(modes: dict, born: Tensor, groups: Tensor) -> Tensor:
    """Static contribution per disjoint group ID. Sum whole degenerate subspaces.

    groups[i] is a zero-based contiguous integer label. The symmetric cross
    terms can give negative contributions even though the total is PSD.
    """
    _stable(modes)
    if groups.shape != (len(born),) or groups.dtype != torch.long or (
        groups.min() < 0 or groups.max() >= len(born) or groups.unique().numel() != groups.max() + 1
    ):
        raise ValueError("Need one contiguous zero-based group ID per atom")
    v = modes["vectors"].reshape(len(born), 3, -1)
    sites = born @ v
    if not torch.allclose(sites.sum(0), modes["p"], atol=1e-10, rtol=1e-10):
        raise ValueError("Born charges inconsistent with the mode calculation")
    grouped = sites.new_zeros((int(groups.max()) + 1, 3, v.shape[-1])).index_add(0, groups, sites)
    x = modes["C"] * ((grouped / modes["k"]) @ modes["p"].T)
    return (x + x.mT) / 2


def harmonic_electric_enthalpy(u: Tensor, cell: Tensor, born: Tensor, eps_inf: Tensor,
                               field: Tensor, *, dipole0: Tensor | None = None) -> Tensor:
    """Local harmonic matter enthalpy correction, eV, fixed insulating branch.

    Supply field in V/Å, branch dipole in eÅ. No electronic nonlinearity.
    """
    _check(u, (len(born), 3), "displacement")
    _check(field, (3,), "field")
    _dielectric(eps_inf)
    dipole = _charges(born) @ u.flatten()
    if dipole0 is not None:
        _check(dipole0, (3,), "reference dipole")
        dipole = dipole + dipole0
    return -field @ dipole - (field @ eps_inf @ field - field @ field) / (2 * _prefactor(cell))


def _oscillators(k, p, tol_k):
    """Subspace strengths for unresolved splittings. Combine degenerate multiplets."""
    result = []
    start = 0
    values = k.tolist()
    for i in range(1, len(values) + 1):
        if i < len(values) and abs(values[i] - values[start]) <= (
                tol_k + 1e-12 * max(abs(values[i]), abs(values[start]))):
            continue
        group = p[:, start:i]
        result.append({"start": start, "stop": i, "strength": (group @ group.T).tolist()})
        start = i
    return result


@torch.no_grad()
def response_swaps(phi_ref: Tensor, phi_pred: Tensor, masses: Tensor, cell: Tensor,
                   born_ref: Tensor, born_pred: Tensor, eps_ref: Tensor, eps_pred: Tensor,
                   *, tol_k: float, directions: Tensor | None = None) -> dict:
    """Fixed-cell factor swaps. Invalid phases retain signed spectra, no static claim.

    For two unstable subspaces return the fraction of the mass-weighted
    reference projector captured by the predicted projector. This diagnostic
    remains defined at a crossing without pairing arbitrary eigenvectors.
    """
    if directions is None:
        directions = torch.eye(3, dtype=cell.dtype, device=cell.device)
    _check(directions, (len(directions), 3), "directions")
    if not len(directions) or (directions.norm(dim=1) == 0).any():
        raise ValueError("Need nonzero Cartesian directions")
    directions = directions / directions.norm(dim=1, keepdim=True)
    result = {"directions": directions.tolist(), "tol_k": tol_k}
    unstable = []
    for name, phi in [("ref", phi_ref), ("pred", phi_pred)]:
        modes = modal_response(phi, masses, cell, born_ref, tol_k=tol_k)
        p_ref = modes["p"]
        v, k = modes["vectors"], modes["k"]
        unstable.append(v[:, modes["unstable"]] * masses.sqrt().repeat_interleave(3)[:, None])
        spectrum = {key: modes[key].tolist()
                    for key in ("k", "meV", "negative", "unstable", "unresolved", "near_soft")}
        spectrum["diagnostics"] = {key: float(x) for key, x in modes["diagnostics"].items()}
        result[f"phi_{name}"] = spectrum
        for label, z in [("ref", born_ref), ("pred", born_pred)]:
            p = p_ref if label == "ref" else _charges(z) @ v
            ionic = None
            if modes["stable"]:
                ionic = modes["C"] * ((p / k) @ p.T)
                solve = projected_response(phi, cell, z)
                if not torch.allclose(solve, ionic, rtol=1e-8, atol=1e-9):
                    raise ValueError("Projected and modal responses disagree")
            data = dict(eps_ion=None if ionic is None else ionic.tolist(),
                        oscillators=_oscillators(k, p, tol_k))
            spectrum[f"born_{label}"] = data
            for eps_name, eps in [("ref", eps_ref), ("pred", eps_pred)]:
                _dielectric(eps)
                lo = []
                for n in directions:
                    pn = p.T @ n
                    k_lo = torch.linalg.eigvalsh(
                        torch.diag(k) + modes["C"] * torch.outer(pn, pn) / (n @ eps @ n))
                    lo.append(k_lo.tolist())
                data[f"eps_{eps_name}"] = dict(
                    lo_k=lo, eps_static=None if ionic is None else (eps + ionic).tolist())
    ref, pred = unstable
    result["unstable_subspace_recall"] = (
        float((ref.T @ pred).square().sum() / ref.shape[1]) if ref.shape[1] else None)
    return result


def _switch(x):
    # Quintic switch on the final quarter of the radial interval. This form
    # stays nonnegative close to cutoff and has zero first/second derivatives.
    y = (4 * (1 - x)).clip(0, 1)
    return y**3 * (10 - 15 * y + 6 * y**2)


def _reciprocal_chunks(cell: Tensor, g_cut: float, chunk_size: int,
                       shift: Tensor | None = None):
    """Exact support on a possibly shifted lattice. Exclude K=0 before division."""
    if not 0 <= g_cut < math.inf or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Require finite nonnegative g_cut and positive integer chunk_size")
    if not g_cut:
        return
    basis = 2 * math.pi * torch.linalg.inv(cell).T
    radius = g_cut * cell.detach().norm(dim=1) / (2 * math.pi)
    limits = (radius if shift is None else radius + shift.detach().abs()).ceil().tolist()
    axes = [torch.arange(-int(n), int(n) + 1, dtype=cell.dtype, device=cell.device)
            for n in limits]
    # Only the discrete enumeration is detached. Recompute live Cartesian K.
    slab = max(1, 250000 // (len(axes[1]) * len(axes[2])))
    for x in axes[0].split(slab):
        indices = torch.cartesian_prod(x, *axes[1:])
        if shift is not None:
            indices = indices + shift
        inside = (indices.detach() @ basis.detach()).square().sum(1) < g_cut**2
        indices = indices[inside & (indices != 0).any(dim=1)]
        if len(indices):
            for block in indices.split(chunk_size):
                g = block @ basis
                g2 = g.square().sum(1)
                yield g, g2, _switch(g2.sqrt() / g_cut)


def _dipole_terms(reference, cell, born, eps_inf, eta, g_cut, chunk_size, shift=None):
    _check(reference, (len(born), 3), "reference")
    _charges(born)
    _dielectric(eps_inf)
    if not 0 < eta < math.inf:
        raise ValueError("eta must be positive and finite")
    c = _prefactor(cell)
    for g, g2, taper in _reciprocal_chunks(cell, g_cut, chunk_size, shift):
        weight = c * taper * torch.exp(-0.5 * eta**2 * g2) / ((g @ eps_inf) * g).sum(1)
        phase = g @ reference.T
        gz = torch.einsum("ka,iab->kib", g, born)
        yield gz, phase, weight


def _lr_terms(reference, cell, born, eps_inf, eta, g_cut, chunk_size):
    """Yield projected real Fourier rows R and diagonal weights d for RᵀdR."""
    for gz, phase, weight in _dipole_terms(reference, cell, born, eps_inf, eta, g_cut, chunk_size):
        for part in phase.cos(), phase.sin():
            rows = gz * part[..., None]
            # R @ u = Σ exp(-iK.τ) KᵀZ (u - ū) in real and imaginary parts.
            # Center here so the transpose in forces/IFCs projects as well.
            yield (rows - rows.mean(1, keepdim=True)).flatten(1), weight


def _connected_zero(*args):
    """Keep first and second derivatives defined even for empty Fourier sums."""
    return sum(0. * x.square().sum() for x in args)


def long_range_energy(u: Tensor, reference: Tensor, cell: Tensor, born: Tensor, eps_inf: Tensor,
                      *, eta: float = 1.5, g_cut: float = 4.5, chunk_size: int = 512) -> Tensor:
    """Periodic harmonic dipolar split for a fixed reference, in eV.

    Supply unwrapped u relative to reference (Å). Under homogeneous strain
    deform the lattice and reference together. Keep Z and ε anchored to that
    reference, with any strain dependence live. This is a fitted reciprocal
    split, with eta in Å and g_cut in Å⁻¹. Refit short range if either changes.
    """
    _check(u, (len(born), 3), "displacement")
    energy = _connected_zero(u, reference, cell, born, eps_inf)
    for rows, weight in _lr_terms(reference, cell, born, eps_inf, eta, g_cut, chunk_size):
        energy = energy + .5 * weight @ (rows @ u.flatten()).square()
    return energy


def long_range_forces(u: Tensor, reference: Tensor, cell: Tensor, born: Tensor, eps_inf: Tensor,
                      *, eta: float = 1.5, g_cut: float = 4.5, chunk_size: int = 512) -> Tensor:
    """Analytic -∂E_LR/∂u with fixed reference. Subtract once in residual targets."""
    _check(u, (len(born), 3), "displacement")
    forces = torch.zeros_like(u).flatten() + _connected_zero(u, reference, cell, born, eps_inf)
    for rows, weight in _lr_terms(reference, cell, born, eps_inf, eta, g_cut, chunk_size):
        forces = forces - rows.T @ (weight * (rows @ u.flatten()))
    return forces.reshape_as(u)


def long_range_ifc(reference: Tensor, cell: Tensor, born: Tensor, eps_inf: Tensor,
                   *, eta: float = 1.5, g_cut: float = 4.5, chunk_size: int = 512) -> Tensor:
    """Unweighted atom-major periodic harmonic Φ_LR in eV/Å²."""
    size = 3 * len(born)
    phi = born.new_zeros((size, size)) + _connected_zero(reference, cell, born, eps_inf)
    for rows, weight in _lr_terms(reference, cell, born, eps_inf, eta, g_cut, chunk_size):
        phi = phi + rows.T @ (weight[:, None] * rows)
    return (phi + phi.T) / 2


def long_range_q_ifc(q_frac: Tensor, reference: Tensor, cell: Tensor, born: Tensor,
                     eps_inf: Tensor, *, eta: float = 1.5, g_cut: float = 4.5,
                     chunk_size: int = 512) -> Tensor:
    """Primitive Φ_LR(q) with cell phase u_Rj = exp(i q·R) u_j, unweighted.

    Only the uniform sector has a nonzero cell mean. Its projector and
    omitted K=0 term are exactly those in the periodic supercell split.
    Check acoustic dispersion of the *total* restored model independently.
    """
    _check(q_frac, (3,), "q_frac")
    q = q_frac - q_frac.round()
    if not q.any():
        return long_range_ifc(reference, cell, born, eps_inf, eta=eta, g_cut=g_cut,
                              chunk_size=chunk_size).to(torch.complex128)
    size = 3 * len(born)
    phi = born.new_zeros((size, size), dtype=torch.complex128)
    for gz, phase, weight in _dipole_terms(reference, cell, born, eps_inf, eta, g_cut,
                                             chunk_size, shift=q):
        rows = (gz * torch.exp(-1j * phase)[..., None]).flatten(1)
        phi = phi + rows.mH @ (weight[:, None] * rows)
    return (phi + phi.mH) / 2


def interpolate_polar_ifc(phi_mesh: Tensor, q_frac: Tensor, reference: Tensor, cell: Tensor,
                         born: Tensor, eps_inf: Tensor, *, eta: float = 1.5,
                         g_cut: float = 4.5, chunk_size: int = 512,
                         direction: Tensor | None = None) -> Tensor:
    """Subtract, Fourier-interpolate the remainder, and restore the same tail.

    Input is a Γ-centered, unshifted full grid (m1,m2,m3,3N,3N) of total
    zero-field, unweighted IFCs in long_range_q_ifc's cell phase convention.
    The grid indices are 0,1/m,...,(m-1)/m along each reciprocal axis. Split
    even-grid Nyquist coefficients equally between opposite translations.
    A Cartesian direction at Γ adds the homogeneous correction exactly once.
    """
    _check(q_frac, (3,), "q_frac")
    size = 3 * len(born)
    if (phi_mesh.ndim != 5 or min(phi_mesh.shape[:3]) < 1
            or phi_mesh.shape[-2:] != (size, size)
            or phi_mesh.dtype not in (torch.float64, torch.complex128)
            or not torch.isfinite(phi_mesh).all()
            or not torch.allclose(phi_mesh, phi_mesh.mH, atol=1e-10, rtol=1e-10)):
        raise ValueError("Expected full Hermitian FP64 IFC mesh in cell-periodic gauge")
    if direction is not None and (q_frac != q_frac.round()).any():
        raise ValueError("The directional homogeneous correction is only defined at Γ")

    def tail(q):
        return long_range_q_ifc(q, reference, cell, born, eps_inf, eta=eta,
                                g_cut=g_cut, chunk_size=chunk_size)

    shape = phi_mesh.shape[:3]
    grid = [torch.arange(n, dtype=cell.dtype, device=cell.device) / n for n in shape]
    lr = torch.stack([tail(q) for q in torch.cartesian_prod(*grid)]).reshape_as(phi_mesh)
    coefficients = torch.fft.fftn(phi_mesh - lr, dim=(0, 1, 2), norm="forward")
    for axis, m in enumerate(shape):
        r = torch.fft.fftfreq(m, d=1 / m, dtype=cell.dtype, device=cell.device)
        phase = torch.exp(2j * math.pi * q_frac[axis] * r)
        phase = torch.where(r == -m / 2, phase.real, phase)
        coefficients = torch.tensordot(phase, coefficients, dims=([0], [0]))
    result = coefficients + tail(q_frac)
    if direction is not None:
        result = result + nonanalytic_correction(born, eps_inf, cell, direction)
    return (result + result.mH) / 2


@lru_cache(maxsize=32)
def _coulomb_self(g_cut: float, smearing: float) -> tuple[float, float]:
    """Isotropic continuous self integral at exactly k_TF=0 with the same C² taper."""
    x, w = np.polynomial.legendre.leggauss(64)
    cq = cp = 0.
    for lo, hi in ((0, .75), (.75, 1)):
        fraction = lo + (hi - lo) * (x + 1) / 2
        g2 = (g_cut * fraction)**2
        integrand = (COULOMB_EV_A / math.pi * g_cut * (hi - lo) * w
                     * _switch(fraction) * np.exp(-smearing**2 * g2))
        cq += integrand.sum()
        cp += (integrand * g2).sum() / 3
    return float(cq), float(cp)


def neutral_coulomb(q: Tensor, p_cart: Tensor, pos: Tensor, cell: Tensor, *,
                    g_cut: float = 4.5, smearing: float = .35, chunk_size: int = 512) -> dict:
    """Neutral, Gaussian-smoothed, isotropic Coulomb diagnostic at exactly k_TF=0.

    Omits the spatially uniform Fourier component of both energy and potential.
    The zero cell-average convention refers to the reciprocal potential, not
    its sample mean at atomic sites. Includes the matching isolated self
    subtraction. Independent of the fitted dipolar split and metallic model.
    """
    if any(x.dtype not in (torch.float32, torch.float64) for x in (q, p_cart, pos, cell)):
        raise ValueError("Expected float32 or float64 inputs")
    eps = torch.finfo(q.dtype).eps
    q, p_cart, pos, cell = (x.double() for x in (q, p_cart, pos, cell))
    _check(q, (len(pos),), "charges")
    _check(pos, (len(pos), 3), "positions")
    _check(p_cart, pos.shape, "dipoles")
    if not 0 <= smearing < math.inf or not len(q):
        raise ValueError("Expected nonempty crystal and finite nonnegative smearing")
    if q.sum().abs() > 8 * eps * q.abs().sum().clamp_min(len(q)):
        raise ValueError("Coulomb route requires neutral charges. No background defined.")
    c = _prefactor(cell)
    zero = _connected_zero(q, p_cart, pos, cell)
    energy = zero
    phi, field = torch.zeros_like(q) + zero, torch.zeros_like(p_cart) + zero
    for g, g2, taper in _reciprocal_chunks(cell, g_cut, chunk_size):
        kernel = c * taper * torch.exp(-smearing**2 * g2) / g2
        theta = g @ pos.T
        cos, sin, gp = theta.cos(), theta.sin(), g @ p_cart.T
        re = (cos * q - sin * gp).sum(1)
        im = -(sin * q + cos * gp).sum(1)
        energy = energy + .5 * kernel @ (re.square() + im.square())
        phi = phi + (kernel * re) @ cos - (kernel * im) @ sin
        field = field + (sin.T * (kernel * re) + cos.T * (kernel * im)) @ g
    cq, cp = _coulomb_self(float(g_cut), float(smearing))
    energy = energy - .5 * (cq * q.square().sum() + cp * p_cart.square().sum())
    phi, field = phi - cq * q, field + cp * p_cart
    return dict(energy=energy, phi=phi, field_cart=field, field_cyclic=field[:, [1, 2, 0]])


def write_phonopy_born(filename, primitive, born: Tensor, eps_inf: Tensor, *,
                       factor: float = COULOMB_EV_A, symprec: float = 1e-5,
                       atol: float = 1e-8) -> dict:
    """Write a VASP BORN file after verifying expansion on the given exact primitive.

    primitive is a PhonopyAtoms in the original order. The factor excludes
    4π. Keep this file alongside the parent phonopy.yaml with its atom map.
    No averaging or implicit tensor transpose is performed.
    """
    from phonopy.file_IO import get_born_parameters
    from phonopy.structure.symmetry import Symmetry

    _charges(born)
    _dielectric(eps_inf)
    if (len(primitive) != len(born) or not 0 < factor < math.inf or not 0 < symprec < math.inf
            or not 0 <= atol < math.inf):
        raise ValueError("Invalid primitive count, conversion factor or tolerance")
    symmetry = Symmetry(primitive, symprec=symprec)
    indices = symmetry.get_independent_atoms()
    z = born.detach().cpu().numpy()
    eps = eps_inf.detach().cpu().numpy()
    matrices = [eps, *z[indices]]
    lines = [f"{factor:.17g}"] + [" ".join(f"{x:.17g}" for x in m.ravel()) for m in matrices]
    content = "\n".join(lines) + "\n"
    params = get_born_parameters(StringIO(content), primitive, symmetry)
    if (params["factor"] != factor
            or not np.array_equal(params["dielectric"], eps)
            or not np.allclose(params["born"], z, rtol=0, atol=atol)):
        raise ValueError("BORN expansion disagrees with supplied tensors or primitive symmetry")
    Path(filename).write_text(content, encoding="ascii")
    return params

