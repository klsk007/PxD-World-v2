"""Compact solid-harmonic deformation densities with closed-form moments.

Lengths are in angstrom. Probe displacements and angular coefficients follow
the bridge's cyclic (y,z,x) frame. Returned dipoles are Cartesian (x,y,z).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

from ase import Atoms
from ase.data import covalent_radii
from ase.units import Bohr
from e3nn import o3
import numpy as np
from scipy.integrate import simpson
from scipy.special import beta, factorial2, hyp1f1, roots_legendre
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL
from .graph import ProbeMesh
from .vasp_io import _parse_single_potcar_block, _split_potcar_blocks


class AtomicRadialDensity(NamedTuple):
    """Spherical valence density in e/angstrom^3, without the 4 pi r^2 Jacobian."""

    r: np.ndarray
    rho: np.ndarray
    zval: float


def parse_potcar_radial_density(
    potcar_path: str | Path, *, cutoff: float = 4.0, n_grid: int = 1025
) -> dict[int, AtomicRadialDensity]:
    """Invert the PAW form factors in a concatenated file or POTCAR* tree.

    The reciprocal grid and zero endpoint are exactly those of vasp_io's SAD.
    Multiple potentials for the same Z are ambiguous for a Z-indexed decoder.
    """
    if not 0 < cutoff < math.inf or n_grid < 3:
        raise ValueError("Expected a positive finite cutoff and at least three radial points")
    path = Path(potcar_path)
    files = sorted(p for p in path.rglob("POTCAR*") if p.is_file()) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No POTCAR files found in {path}")
    r = np.linspace(0.0, cutoff, n_grid)
    result = {}
    for file in files:
        for block in _split_potcar_blocks(file):
            z, valence, form = _parse_single_potcar_block(block)
            # rho(r) = integral G^2 f(G) j0(Gr) dG / (2 pi^2).
            # NumPy's sinc has pi in its argument. Include r=0 exactly.
            g = form.x
            integrand = g**2 * form(g) / (2 * math.pi**2)
            rho = np.empty_like(r)
            for start in range(0, n_grid, 256):
                sl = slice(start, start + 256)
                j0 = np.sinc(np.outer(r[sl], g) / math.pi)
                rho[sl] = simpson(j0 * integrand, x=g, axis=1)
            if z in result and (result[z].zval != valence or not np.array_equal(rho, result[z].rho)):
                raise ValueError(f"Conflicting PAW datasets for Z={z} in {path}")
            result[z] = AtomicRadialDensity(r, rho, valence)
    return result


_CUTOFF_POWER = 6
_ORTHOGONAL_POWER = 3
_ORTHOGONAL_WIDTHS = (0.135, 0.23, 0.38, 0.58, 0.90, 1.60, 0.30, 0.73, 0.18, 1.19, 0.48, 2.25)
_ORTHOGONAL_NORM = 0.02


def _radial_lengths(profiles: dict[int, AtomicRadialDensity]) -> np.ndarray:
    # Fallback length interpolates the Bohr and covalent radii. For PAW
    # match the variance per Cartesian direction of the valence cloud.
    # ASE's Cordero table ends at Cm. Replace its placeholders for Bk–Og
    # with single-bond radii in pm (Pyykkö & Atsumi, doi:10.1002/chem.200800987).
    heavy_pm = np.array([
        168, 168, 165, 167, 173, 176, 161, 157, 149, 143, 141,
        134, 129, 128, 121, 122, 136, 143, 162, 175, 165, 157,
    ])
    lengths = (Bohr + np.r_[covalent_radii[:97], heavy_pm / 100.0]) / 2
    for z, (r, rho, _) in profiles.items():
        weight = r**2 * np.maximum(rho, 0.0)  # ignore negative Fourier ringing
        mass = simpson(weight, x=r)
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"Invalid radial valence density for Z={z}")
        lengths[z] = math.sqrt(simpson(weight * r**2, x=r) / (3 * mass))
    return lengths


def _orthogonal_tables(
    profiles: dict[int, AtomicRadialDensity], cutoff: float, n_shells: int, l_max: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nested, PAW-scaled Gaussian shells with a common radial L2 norm.

    QR on the weighted primitives avoids forming the squared-condition Gram
    matrix. Positive diagonal fixes the sign and preserves all earlier shells
    when appending a new width. The common scale controls electrostatic
    stiffness without changing the radial condition number.
    """
    if n_shells > len(_ORTHOGONAL_WIDTHS):
        raise ValueError(f"Orthogonal basis supports up to {len(_ORTHOGONAL_WIDTHS)} shells")
    scale = np.clip((_radial_lengths(profiles) / 0.65) ** 0.3, 0.82, 1.18)
    sigma = scale[:, None] * np.array(_ORTHOGONAL_WIDTHS[:n_shells])
    nodes, weights = roots_legendre(180)
    r = (nodes + 1) * cutoff / 2
    dv = r**2 * weights * cutoff / 2
    raw = np.exp(-0.5 * (r[:, None] / sigma[:, None, :]) ** 2)
    raw *= (1 - (r[:, None] / cutoff) ** 2) ** _ORTHOGONAL_POWER
    mixes = []
    for degree in range(l_max + 1):
        design = raw * (r**degree * np.sqrt(dv))[:, None]
        upper = np.linalg.qr(design, mode="r")
        signs = np.sign(upper.diagonal(axis1=-2, axis2=-1))
        mixes.append(np.linalg.inv(upper) * signs[:, None, :] * _ORTHOGONAL_NORM)
    mix = np.stack(mixes, axis=1)

    def moment(degree: int) -> np.ndarray:
        # Closed-form primitive moments, transformed by the same fixed QR map
        # as the fields. No moments are estimated from quadrature.
        a, b = degree + 1.5, _ORTHOGONAL_POWER + 1
        prefactor = 0.5 * cutoff ** (2 * degree + 3) * beta(a, b)
        radial = prefactor * hyp1f1(a, a + b, -0.5 * (cutoff / sigma) ** 2)
        integral = np.einsum("zp,zpa->za", radial, mix[:, degree])
        return math.sqrt(4 * math.pi / (2 * degree + 1)) * integral

    return sigma, mix, moment(0), moment(1) if l_max else np.zeros_like(sigma)


def _radial_tables(
    profiles: dict[int, AtomicRadialDensity], cutoff: float, n_shells: int, l_max: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lengths = _radial_lengths(profiles)

    # Geometric progression around the characteristic width. The uncut
    # s Gaussian has charge 1/sqrt(n_shells). The double factorial keeps
    # successive solid harmonics on comparable scales.
    scales = np.geomspace(0.65, 1.6, n_shells) if n_shells > 1 else np.ones(1)
    sigma = lengths[:, None] * scales
    ell = np.arange(l_max + 1)
    norm = math.sqrt(4 * math.pi / n_shells) / (2 * math.pi) ** 1.5
    amplitude = norm / (sigma[..., None] ** (ell + 3) * np.sqrt(factorial2(2 * ell + 1)))

    def moment(degree: int) -> np.ndarray:
        # R_l = A_l r^l exp(-r^2/(2 sigma^2)) (1-r^2/rc^2)^k.
        # t = (r/rc)^2 gives Kummer's beta integral for int r^(l+2) R_l dr.
        a, b = degree + 1.5, _CUTOFF_POWER + 1
        prefactor = 0.5 * cutoff ** (2 * degree + 3) * beta(a, b)
        integral = prefactor * hyp1f1(a, a + b, -0.5 * (cutoff / sigma) ** 2)
        return math.sqrt(4 * math.pi / (2 * degree + 1)) * amplitude[..., degree] * integral

    return sigma, amplitude, moment(0), moment(1) if l_max else np.zeros_like(sigma)


def _project_neutral(coeff: Tensor, weights: Tensor) -> Tensor:
    """Orthogonal projection, shared by trial, SCF tangent and adjoint."""
    mono = coeff[..., 0]
    neutral = mono - weights * ((weights * mono).sum() / weights.square().sum())
    return torch.cat((neutral[..., None], coeff[..., 1:]), dim=-1)


def _physical_moments(coeff: Tensor, wq: Tensor, wp: Tensor) -> tuple[Tensor, Tensor]:
    q = (coeff[..., 0] * wq).sum(1)
    p = (coeff[..., 1:4] * wp[..., None]).sum(1)
    return q, p[:, [2, 0, 1]]


class AnalyticalPhysicalBasisDecoder(nn.Module):
    """Fixed multi-scale Gaussian shells, optionally calibrated by PAW data.

    The natural-parity channels of a bridge state are pooled in order within
    each degree. This linear map has no learned weights. The default retains
    the original Gaussian basis. Set orthogonal=True for the v2.1 QR family.
    """

    def __init__(
        self,
        n_shells: int = 3,
        cutoff: float = 4.0,
        l_max: int = 6,
        *,
        potcar_path: str | Path | None = None,
        n_grid: int = 1025,
        orthogonal: bool = False,
    ):
        super().__init__()
        if not 0 < cutoff < math.inf or n_shells < 1 or not 0 <= l_max <= 6:
            raise ValueError("Expected finite cutoff > 0, n_shells >= 1 and 0 <= l_max <= 6")
        self.n_shells, self.l_max = n_shells, l_max
        self.orthogonal = orthogonal
        # Match the PAW anchors of the original 4 A decoder used in the audit.
        profiles = {} if potcar_path is None else parse_potcar_radial_density(
            potcar_path, cutoff=4.0 if orthogonal else cutoff, n_grid=n_grid
        )
        build_tables = _orthogonal_tables if orthogonal else _radial_tables
        tables = build_tables(profiles, cutoff, n_shells, l_max)
        for name, array in zip(("sigma", "mix" if orthogonal else "amplitude", "I", "J"), tables):
            self.register_buffer(name, torch.from_numpy(array))
        self.register_buffer("radius", torch.tensor(cutoff, dtype=torch.float64))
        self.register_buffer(
            "l_index", torch.tensor([degree for degree in range(l_max + 1) for _ in range(2 * degree + 1)]),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        # Rounding widths and integrals separately would break their identity
        # after float().double() or a checkpoint round trip. Cast only the
        # selected rows at evaluation time, keeping the small tables in FP64.
        def move_table(tensor: Tensor) -> Tensor:
            converted = fn(tensor)
            if tensor.dtype == torch.float64 and converted.dtype != torch.float64:
                return tensor.to(device=converted.device)
            return converted

        return super()._apply(move_table, recurse=recurse)

    @property
    def cutoff(self) -> float:
        return float(self.radius)

    def moment_weights(self, z: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """Per-site monopole and dipole integrals, both shaped (N, n_shells)."""
        return self.I.index_select(0, z).to(dtype), self.J.index_select(0, z).to(dtype)

    def exact_multipole_moments(self, coeff: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        """Integrate raw coefficients, including non-neutral test densities."""
        wq, wp = self.moment_weights(z, coeff.dtype)
        if self.l_max == 0:
            coeff = F.pad(coeff, (0, 3))
        return _physical_moments(coeff, wq, wp)

    def project_neutral(self, coeff: Tensor, z: Tensor) -> Tensor:
        return _project_neutral(coeff, self.I.index_select(0, z).to(coeff.dtype))

    def coefficients(
        self, hidden: Tensor, z: Tensor, pos_def: Tensor | None = None,
        edge: Tensor | None = None, vec: Tensor | None = None,
    ) -> Tensor:
        """Map (N,842) bridge features or direct multipoles to a neutral trial."""
        if hidden.ndim == 3:
            if hidden.shape != (len(z), self.n_shells, (self.l_max + 1) ** 2):
                raise ValueError("Multipole shape does not match the radial and angular basis")
            return self.project_neutral(hidden, z)
        if hidden.shape != (len(z), 842):
            raise ValueError("Expected (N, 842) bridge features or (N, shells, harmonics)")
        blocks = []
        for degree in range(self.l_max + 1):
            channels, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[degree]]
            block = hidden[:, sl].reshape(len(z), channels, 2 * degree + 1)
            blocks.append(F.adaptive_avg_pool1d(block.mT, self.n_shells).mT)
        return self.project_neutral(torch.cat(blocks, dim=-1), z)

    def _envelope(self, r2: Tensor, sigma: Tensor) -> Tensor:
        power = _ORTHOGONAL_POWER if self.orthogonal else _CUTOFF_POWER
        cutoff = (1 - r2 / self.radius.to(r2).square()).clamp_min(0).pow(power)
        return cutoff * torch.exp(-0.5 * r2 / sigma.square())

    def radial_functions(self, r: Tensor, z: Tensor) -> Tensor:
        """Evaluate R[Z_i,a,l](r_i) for paired 1D radii and species."""
        sigma = self.sigma[z].to(r)
        env = self._envelope(r[:, None].square(), sigma)
        powers = r[:, None, None] ** torch.arange(self.l_max + 1, device=r.device)
        if self.orthogonal:
            return torch.einsum("np,nlpa->nal", env, self.mix[z].to(r)) * powers
        return self.amplitude[z].to(r) * env[..., None] * powers

    def primitive_coefficients(self, coeff: Tensor, z: Tensor) -> Tensor:
        """Fold the radial map into coefficients once per site, before probes."""
        if self.orthogonal:
            mix = self.mix.index_select(0, z).to(coeff).index_select(1, self.l_index)
            return torch.einsum("nmpa,nam->npm", mix, coeff)
        return coeff * self.amplitude.index_select(0, z).to(coeff)[:, :, self.l_index]

    def field(
        self, coeff: Tensor, z: Tensor, points: Tensor, sites: Tensor,
        vectors_cyclic: Tensor, count: int, chunk_size: int = 8192,
    ) -> Tensor:
        """Sum atom-to-probe contributions in the native (y,z,x) frame."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not len(sites):
            return coeff.new_zeros(count) + 0.0 * (coeff.sum() + vectors_cyclic.to(coeff).sum())
        sigma = self.sigma.index_select(0, z).to(coeff)
        scaled = self.primitive_coefficients(coeff, z)
        values = coeff.new_zeros(count)
        for start in range(0, len(sites), chunk_size):
            sl = slice(start, start + chunk_size)
            atoms = sites[sl]
            vec = vectors_cyclic[sl].to(coeff)
            # Homogeneous polynomials r^l Y_lm avoid a singular direction at
            # the nucleus. Integral normalization gives Y00=1/sqrt(4 pi).
            solid = o3.spherical_harmonics(
                list(range(self.l_max + 1)), vec, normalize=False, normalization="integral"
            )
            env = self._envelope(vec.square().sum(-1, keepdim=True), sigma[atoms])
            channels = (scaled[atoms] * solid[:, None, :]).sum(-1)
            values.index_add_(0, points[sl], (channels * env).sum(1))
        return values

    def reconstruct_grid(
        self, atoms: Atoms, coeff: Tensor, grid: tuple[int, int, int], chunk_size: int = 32768
    ) -> Tensor:
        """Periodic FFT grid including all images, with gradients to coeff."""
        if len(grid) != 3 or min(grid) < 1 or chunk_size < 1:
            raise ValueError("Expected three positive grid dimensions and a positive chunk size")
        mesh = ProbeMesh(atoms, shape=grid, cutoff=self.cutoff)
        z = torch.as_tensor(atoms.numbers.copy(), device=coeff.device)
        chunks = []
        size = math.prod(grid)
        for start in range(0, size, chunk_size):
            stop = min(start + chunk_size, size)
            pairs = mesh.query_flat_indices(np.arange(start, stop), dtype=np.float64)
            indices = (torch.as_tensor(a, device=coeff.device) for a in pairs)
            chunks.append(self.field(coeff, z, *indices, count=stop - start))
        return torch.cat(chunks).reshape(grid)


def build_paw_radial_basis_from_potcar(
    potcar_path: str | Path | None = None, *, n_shells: int = 3, cutoff: float = 4.0,
    l_max: int = 6, n_grid: int = 1025, orthogonal: bool = False,
) -> AnalyticalPhysicalBasisDecoder:
    """Build a self-contained decoder. Only derived tables enter its state dict."""
    return AnalyticalPhysicalBasisDecoder(
        n_shells, cutoff, l_max, potcar_path=potcar_path, n_grid=n_grid, orthogonal=orthogonal
    )
