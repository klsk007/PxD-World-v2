"""Differentiable periodic crystal graph & strain/displacement mechanics for PxD-EPC.

Key requirement for architectural electron-phonon coupling:
All edge vectors `vec` (and reciprocal-space wavevectors `G`) MUST remain live in the
PyTorch autograd graph with respect to atomic positions `pos` and virtual symmetric
strain `strain`, so that `F = -dE_tot/dR` and `stress = (1/V) dE_tot/d(eps)` capture
the exact chain-rule feedback `-sum_J (dE/dc_rho_J) * (dc_rho_J/dR_I)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import numpy as np
from scipy.spatial import cKDTree
import torch
from ase import Atoms


def radial_envelope(module, dist: torch.Tensor) -> torch.Tensor:
    """Legacy cosine, with an optional C2 splice for variational phonons.

    The cosine has a double zero. Multiplying by a factor with a simple
    zero makes the curvature vanish too. The splice joins with two zero
    derivatives and preserves the pretrained envelope up to 0.99 r_c.
    """
    t = (dist / module.cutoff).clamp(max=1.0)
    env = 0.5 * (1.0 + torch.cos(math.pi * t))
    if getattr(module, "c2_cutoff", False):
        env = env * (1 - (1 - 100 * (1 - t)).clamp_min(0).pow(3))
    return env * (dist < module.cutoff).to(dist.dtype)


def validate_periodic_atoms(atoms: Atoms) -> Atoms:
    """Validate 3D periodic ASE Atoms without stripping unwrapped trajectory continuity."""
    if (
        not len(atoms)
        or not atoms.pbc.all()
        or atoms.cell.rank != 3
        or abs(np.linalg.det(atoms.cell.array)) < 1e-10
    ):
        raise ValueError("Supply a nonempty structure in a 3D periodic cell")
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        raise ValueError("Nonfinite atomic positions or cell")
    if atoms.numbers.min() < 1 or atoms.numbers.max() >= 100:
        raise ValueError("Atomic numbers must lie in [1, 99]")
    return atoms


def _lll_reduce_basis_3d(
    cell: np.ndarray, delta: float = 0.75, max_iter: int = 64
) -> np.ndarray:
    """Unimodular LLL lattice basis reduction on 3x3 row-vector lattice `cell` preserving Z^3."""
    b = np.asarray(cell, dtype=np.float64).copy()
    if b.shape != (3, 3) or abs(float(np.linalg.det(b))) < 1e-12:
        raise ValueError("Cell must be an invertible 3x3 lattice matrix")

    def gram_schmidt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_star = np.zeros_like(mat)
        mu = np.zeros((3, 3), dtype=np.float64)
        norm_sq = np.zeros(3, dtype=np.float64)
        for i in range(3):
            v = mat[i].copy()
            for j in range(i):
                denom = max(norm_sq[j], 1e-30)
                mu[i, j] = float(np.dot(mat[i], b_star[j])) / denom
                v = v - mu[i, j] * b_star[j]
            b_star[i] = v
            norm_sq[i] = float(np.dot(v, v))
        return b_star, mu, norm_sq

    k = 1
    it = 0
    _, mu, norm_sq = gram_schmidt(b)
    while k < 3 and it < max_iter:
        it += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = float(np.rint(mu[k, j]))
                b[k] = b[k] - q * b[j]
                _, mu, norm_sq = gram_schmidt(b)
        if norm_sq[k] >= (delta - mu[k, k - 1] ** 2) * norm_sq[k - 1]:
            k += 1
        else:
            b[[k, k - 1]] = b[[k - 1, k]]
            _, mu, norm_sq = gram_schmidt(b)
            k = max(k - 1, 1)
    return b


def minimum_image_displacement(
    pos_a: np.ndarray, pos_b: np.ndarray, cell: np.ndarray
) -> np.ndarray:
    """Exact Euclidean minimum-image displacement `u = pos_a - pos_b - n* @ cell` in skewed triclinic cells.

    Avoids the skewed-cell failure of fractional rounding `(df - rint(df)) @ cell` (which wraps to
    the skewed parallelepiped `[-0.5, 0.5)^3` instead of the Voronoi Wigner-Seitz cell and can flip
    displacement directions and secant stiffness signs). Uses unimodular LLL lattice reduction
    followed by an exact dual-basis Cauchy-Schwarz integer bounding-box search over `Z^3`.
    """
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    single = pa.ndim == 1
    if single:
        pa = pa[None, :]
        pb = pb[None, :]
    if pa.shape != pb.shape or pa.ndim != 2 or pa.shape[1] != 3:
        raise ValueError(
            f"Expected matching (N, 3) position arrays, got {pa.shape} and {pb.shape}"
        )
    if pa.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)

    a_red = _lll_reduce_basis_3d(cell)
    inv_red = np.linalg.inv(a_red)
    df_red = (pa - pb) @ inv_red
    d0 = (df_red - np.rint(df_red)) @ a_red  # (N, 3)

    r_max = float(np.max(np.linalg.norm(d0, axis=1)))
    if r_max < 1e-15:
        return d0[0] if single else d0

    col_norms = np.linalg.norm(inv_red, axis=0)
    ext = np.maximum(1, np.ceil(2.0 * r_max * col_norms + 1e-9).astype(int))
    shifts = np.array(
        list(product(*(range(-int(n), int(n) + 1) for n in ext))), dtype=np.float64
    )  # (M, 3)
    lat_vecs = shifts @ a_red  # (M, 3)
    cands = d0[:, None, :] - lat_vecs[None, :, :]  # (N, M, 3)
    dist_sq = np.einsum("nmk,nmk->nm", cands, cands)
    best_idx = np.argmin(dist_sq, axis=1)
    out = cands[np.arange(pa.shape[0]), best_idx]
    return out[0] if single else out


def find_periodic_neighbors(
    positions: np.ndarray, cell: np.ndarray, cutoff: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Find directed periodic neighbor pairs (center, neighbor) and integer lattice shifts.

    The returned integer shift `S` satisfies for the *input* (possibly unwrapped) positions:
        r_ij = positions[neighbor] - positions[center] + S @ cell,   0 < ||r_ij|| <= cutoff.

    Uses `vesin` if installed for C++ speed, with an exact SciPy `cKDTree` fallback that
    handles arbitrary triclinic cells and compressed high-pressure lattices (100-300 GPa).
    """
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)

    try:
        if np.linalg.det(cell) > 0.0:
            from vesin import NeighborList

            indices, shifts = NeighborList(cutoff=float(cutoff), full_list=True).compute(
                points=positions, box=cell, periodic=True, quantities="PS"
            )
            centers = np.asarray(indices[:, 0], dtype=np.int64)
            neighbors = np.asarray(indices[:, 1], dtype=np.int64)
            orig_shifts = np.asarray(shifts, dtype=np.int64)
            order = np.lexsort(
                (
                    orig_shifts[:, 2],
                    orig_shifts[:, 1],
                    orig_shifts[:, 0],
                    neighbors,
                    centers,
                )
            )
            edge_index = np.vstack([centers[order], neighbors[order]]).astype(np.int64)
            cell_shifts = orig_shifts[order].astype(np.int64)
            return edge_index, cell_shifts
    except ImportError:
        pass

    inv_cell = np.linalg.inv(cell)
    frac_raw = positions @ inv_cell
    wrap_shift = np.floor(frac_raw).astype(np.int64)
    pos_wrapped = positions - wrap_shift @ cell

    # Supercell search bounds along each lattice vector using reciprocal metric norms
    extent = np.ceil(float(cutoff) * np.linalg.norm(inv_cell, axis=0)).astype(int) + 1
    grid_shifts = np.array(
        list(product(*(range(-n, n + 1) for n in extent))), dtype=np.int64
    )  # (M, 3)

    n_atoms = len(positions)
    n_shifts = len(grid_shifts)
    shift_cart = grid_shifts @ cell  # (M, 3)
    images = (pos_wrapped[None, :, :] + shift_cart[:, None, :]).reshape(-1, 3)

    tree_center = cKDTree(pos_wrapped)
    tree_images = cKDTree(images)
    pairs = tree_center.sparse_distance_matrix(
        tree_images, float(cutoff), output_type="ndarray"
    )

    centers = pairs["i"].astype(np.int64)
    img_idx = pairs["j"].astype(np.int64)
    dists = pairs["v"]

    shift_id = img_idx // n_atoms
    neighbors = img_idx % n_atoms
    m_vec = grid_shifts[shift_id]

    # Exclude self-edges (center == neighbor and m_vec == (0, 0, 0))
    not_self = ~(
        (centers == neighbors)
        & (m_vec[:, 0] == 0)
        & (m_vec[:, 1] == 0)
        & (m_vec[:, 2] == 0)
    )
    keep = not_self & (dists > 1e-12) & (dists <= float(cutoff))

    centers = centers[keep]
    neighbors = neighbors[keep]
    m_vec = m_vec[keep]

    # Reconstruct exact integer shift for original (unwrapped) positions:
    # pos_w[j] + m @ cell - pos_w[i] = pos[j] - pos[i] + (m - wrap[j] + wrap[i]) @ cell
    orig_shifts = m_vec - wrap_shift[neighbors] + wrap_shift[centers]

    # Sort deterministically by (center, neighbor, sx, sy, sz) for reproducibility
    order = np.lexsort(
        (
            orig_shifts[:, 2],
            orig_shifts[:, 1],
            orig_shifts[:, 0],
            neighbors,
            centers,
        )
    )
    edge_index = np.vstack([centers[order], neighbors[order]]).astype(np.int64)
    cell_shifts = orig_shifts[order].astype(np.int64)
    return edge_index, cell_shifts


class ProbeMesh:
    """Exact periodic atom-to-voxel probe search in arbitrary triclinic cells."""

    def __init__(self, atoms: Atoms, shape: tuple[int, int, int], cutoff: float = 4.0):
        self.shape = np.asarray(shape, dtype=np.int64)
        self.cutoff = float(cutoff)
        self.cell = np.asarray(atoms.cell.array, dtype=np.float64)
        inv_cell = np.linalg.inv(self.cell)
        frac = (np.asarray(atoms.positions, dtype=np.float64) @ inv_cell) % 1.0
        pos_wrapped = frac @ self.cell

        self.grid = self.cell / self.shape[:, None]
        extent = 1 + np.ceil(
            self.cutoff * np.linalg.norm(inv_cell, axis=0)
        ).astype(int)
        shifts = np.array(
            list(product(*(range(-n, n + 1) for n in extent))), dtype=np.int64
        )
        shift_cart = shifts @ self.cell
        self.image_pos = (
            pos_wrapped[None, :, :] + shift_cart[:, None, :]
        ).reshape(-1, 3)
        self.sites = np.tile(np.arange(len(atoms), dtype=np.int64), len(shifts))
        self.tree = cKDTree(self.image_pos)

    def query_flat_indices(
        self, flat_indices: np.ndarray, *, dtype: type = np.float32
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point_idx, atom_idx, cyclic_vec_yzx) for selected flat voxel indices."""
        flat_indices = np.asarray(flat_indices, dtype=np.int64)
        if flat_indices.size == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty((0, 3), dtype=dtype),
            )
        ijk = np.column_stack(np.unravel_index(flat_indices, self.shape))
        q = ijk @ self.grid
        pairs = cKDTree(q).sparse_distance_matrix(
            self.tree, self.cutoff + 1e-9, output_type="ndarray"
        )
        points = pairs["i"].astype(np.int64)
        images = pairs["j"].astype(np.int64)
        cart_vec = q[points] - self.image_pos[images]
        dist_sq = np.einsum("ij,ij->i", cart_vec, cart_vec)
        keep = dist_sq <= (self.cutoff * self.cutoff + 1e-12)
        points = points[keep]
        atoms = self.sites[images[keep]]
        vec_cyclic = cart_vec[keep][:, [1, 2, 0]].astype(dtype, copy=True)
        return points.copy(), atoms.copy(), vec_cyclic


@dataclass
class DifferentiableCrystalGraph:
    """Autograd-ready periodic crystal graph supporting position & strain derivatives."""

    z: torch.Tensor  # (N,) int64
    pos: torch.Tensor  # (N, 3) float32/float64 Cartesian (x, y, z)
    cell: torch.Tensor  # (3, 3) float32/float64 row-lattice vectors [a; b; c]
    edge_index: torch.Tensor  # (2, E) int64 [center, neighbor]
    cell_shifts: torch.Tensor  # (E, 3) float32/float64 integer lattice shifts

    def to(self, device=None, dtype=None) -> "DifferentiableCrystalGraph":
        return DifferentiableCrystalGraph(
            z=self.z.to(device=device),
            pos=self.pos.to(device=device, dtype=dtype),
            cell=self.cell.to(device=device, dtype=dtype),
            edge_index=self.edge_index.to(device=device),
            cell_shifts=self.cell_shifts.to(device=device, dtype=dtype),
        )

    def deformed_geometry(
        self,
        pos: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
        strain_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply optional symmetric strain and compute differentiable edge vectors.

        Returns
        -------
        pos_def : (N, 3) Cartesian positions
        cell_def : (3, 3) Cartesian lattice matrix
        cart_vec : (E, 3) Cartesian neighbor displacements (x, y, z)
        cyclic_vec : (E, 3) Eden/Bridge cyclic basis vectors (y, z, x)
        """
        p = self.pos if pos is None else pos
        c = self.cell if cell is None else cell
        if strain_raw is not None:
            eps = 0.5 * (strain_raw + strain_raw.transpose(0, 1))
            eye = torch.eye(3, dtype=p.dtype, device=p.device)
            scale = eye + eps
            p = p @ scale
            c = c @ scale

        center, neighbor = self.edge_index[0], self.edge_index[1]
        shifts = self.cell_shifts.to(dtype=p.dtype, device=p.device)
        cart_vec = p[neighbor] - p[center] + shifts @ c
        cyclic_vec = cart_vec[:, [1, 2, 0]]
        return p, c, cart_vec, cyclic_vec


def build_crystal_graph(
    atoms: Atoms,
    cutoff: float = 4.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> DifferentiableCrystalGraph:
    """Build a DifferentiableCrystalGraph from an ASE Atoms structure."""
    atoms = validate_periodic_atoms(atoms)
    edge_np, shifts_np = find_periodic_neighbors(
        atoms.positions, atoms.cell.array, cutoff=cutoff
    )
    dev = torch.device(device)
    return DifferentiableCrystalGraph(
        z=torch.as_tensor(atoms.numbers.copy(), dtype=torch.long, device=dev),
        pos=torch.as_tensor(atoms.positions.copy(), dtype=dtype, device=dev),
        cell=torch.as_tensor(atoms.cell.array.copy(), dtype=dtype, device=dev),
        edge_index=torch.as_tensor(edge_np, dtype=torch.long, device=dev),
        cell_shifts=torch.as_tensor(shifts_np, dtype=dtype, device=dev),
    )
