"""Differentiable Reciprocal-Space Thomas-Fermi / Yukawa Screened Electrostatics.

Models long-range charge transfer and metallic dielectric screening of phonon-induced
multipoles in compressed hydride superconductors:

    epsilon(G) = 1 + k_TF^2 / G^2
    K(G)       = (4 * pi / Omega) * exp(-eta^2 * G^2) / (G^2 + k_TF^2) * w_taper(G)

Features:
  1. Strict unit-cell charge neutrality projection: sum_I q_I == 0.
  2. Supercell-extensive continuous isolated single-source self-interaction subtraction
     (strictly invariant under arbitrary N1 x N2 x N3 supercell replication, with zero
     spurious self-force or lattice-anisotropy dipole self-torque).
  3. C^1-smooth raised-cosine reciprocal cutoff w_taper(G) -> machine-precision O(3)
     invariance AND smooth analytical virial stress dE_screen / d(strain).
  4. Closed-form differentiable site potential Phi_I (0e) and screened electric field
     E_I (1o) for feedback into each FlowRefiner SCF ODE velocity evaluation.
  5. Exact step-0 zero initialization (q_I = 0, p_I = 0 -> E_screen = 0) for seamless
     warm-start from pretrained PxD-Bridge / EqV3 checkpoints.
"""

from __future__ import annotations

from itertools import product
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Electric response and phonopy conversion, in eV angstrom.
COULOMB_EV_A = 14.399645351950548
# The learned Hartree functional uses its original numerical conversion.
# Preserve it in both the trial and variational kernels for v1 checkpoints.
HARTREE_COULOMB_EV_A = 14.39964547842567


class ScreenedHartreeLayer(nn.Module):
    """Differentiable reciprocal-space Yukawa / Thomas-Fermi screened multipole solver."""

    def __init__(
        self,
        scalar_dim: int = 64,
        vector_channels: int = 20,
        g_cutoff: float = 4.5,
        smearing: float = 0.35,
        init_k_tf: float = 1.25,
    ):
        super().__init__()
        if smearing < 0.0:
            raise ValueError(f"smearing must be >= 0, got {smearing}")
        if init_k_tf <= 0.0:
            raise ValueError(f"init_k_tf must be > 0, got {init_k_tf}")
        self.scalar_dim = scalar_dim
        self.vector_channels = vector_channels
        self.g_cutoff = float(g_cutoff)
        self.g_taper = 0.75 * float(g_cutoff)
        self.c2_taper = False
        self.smearing = float(smearing)
        self.init_k_tf = float(init_k_tf)

        # Monopole charge readout from 64x0e (zero-initialized -> exact step-0 identity)
        self.q_proj = nn.Linear(scalar_dim, 1, bias=False)
        nn.init.zeros_(self.q_proj.weight)

        # Atomic dipole readout from 20x1o (channel-only linear preserving O(3) equivariance)
        self.p_proj = nn.Linear(vector_channels, 1, bias=False)
        nn.init.zeros_(self.p_proj.weight)

        # Cell-averaged metallic Thomas-Fermi screening wavevector k_TF (in A^-1)
        # k_TF^2 = 4 * pi * e^2 * N(E_F) physically couples Fermi-level DOS to screening.
        self.ktf_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.ktf_mlp[-1].weight)
        inv_sp = math.log(math.expm1(self.init_k_tf))
        nn.init.constant_(self.ktf_mlp[-1].bias, inv_sp)

        # Precompute cell-independent piecewise Gauss-Legendre radial quadrature on
        # [0, g_taper] (48 pts) and [g_taper, g_cutoff] (32 pts) for the continuous
        # isolated single-source Yukawa-Gaussian self-energy integrals C_q(k_TF), C_p(k_TF).
        # Using non-persistent buffers preserves exact state_dict compatibility with v0.1.0.
        gl_g, gl_w_base = self._build_isolated_self_quadrature()
        self.register_buffer("gl_g", gl_g, persistent=False)
        self.register_buffer("gl_w_base", gl_w_base, persistent=False)

    def enable_c2_taper(self):
        """Smooth the strain Hessian at both reciprocal taper boundaries.

        The isolated-source quadrature must use exactly the same kernel.
        """
        self.c2_taper = True
        g, w = self._build_isolated_self_quadrature()
        self.gl_g = g.to(self.gl_g)
        self.gl_w_base = w.to(self.gl_w_base)

    def _taper(self, t):
        # Shared by NumPy quadrature and the differentiable torch kernel.
        cosine = torch.cos if isinstance(t, torch.Tensor) else np.cos
        w = 0.5 * (1.0 + cosine(math.pi * t))
        if self.c2_taper:
            w = w + (1 - w) * (1 - 100 * t).clip(0, 1) ** 3
            w = w * (1 - (1 - 100 * (1 - t)).clip(0, 1) ** 3)
        return w

    def _build_isolated_self_quadrature(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.g_cutoff <= 0.0:
            z = torch.zeros(1, dtype=torch.float64)
            return z, z
        segments: list[tuple[float, float, int]] = []
        if self.g_taper > 0.0:
            segments.append((0.0, self.g_taper, 48))
        if self.g_cutoff > self.g_taper:
            if self.c2_taper:
                width = 0.01 * (self.g_cutoff - self.g_taper)
                a, b = self.g_taper + width, self.g_cutoff - width
                segments.extend([(self.g_taper, a, 12), (a, b, 32), (b, self.g_cutoff, 12)])
            else:
                segments.append((self.g_taper, self.g_cutoff, 32))
        g_list, w_list = [], []
        for a, b, n_pts in segments:
            xi, wi = np.polynomial.legendre.leggauss(n_pts)
            mid = 0.5 * (a + b)
            half = 0.5 * (b - a)
            gi = mid + half * xi
            wi_scaled = half * wi
            t = np.clip((gi - self.g_taper) / max(self.g_cutoff - self.g_taper, 1e-6), 0.0, 1.0)
            w_taper = self._taper(t)
            env = np.exp(-(self.smearing**2) * (gi**2)) * w_taper
            g_list.append(gi)
            w_list.append(wi_scaled * env)
        return (
            torch.tensor(np.concatenate(g_list), dtype=torch.float64),
            torch.tensor(np.concatenate(w_list), dtype=torch.float64),
        )

    def isolated_self_coefficients(
        self, k_tf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cell-independent isolated single-source self-energy coefficients (C_q, C_p).

        Computes the continuous 3D Fourier self-interaction integrals:
            C_q(k_TF) = int_{|G| < G_c} d^3G / (2*pi)^3 * v_tilde(G; k_TF)
            C_p(k_TF) = (1/3) * int_{|G| < G_c} d^3G / (2*pi)^3 * G^2 * v_tilde(G; k_TF)
        so E_self_iso = 0.5 * C_q * sum_I q_I^2 + 0.5 * C_p * sum_I ||p_I||^2 scales
        strictly extensively across arbitrary supercell replications.
        """
        if self.g_cutoff <= 0.0:
            z = k_tf * 0.0
            return z, z
        g_q = self.gl_g.to(device=k_tf.device, dtype=k_tf.dtype)
        w_q = self.gl_w_base.to(device=k_tf.device, dtype=k_tf.dtype)
        g2_q = g_q.square()
        denom = g2_q + k_tf.square()
        c_q = (2.0 * HARTREE_COULOMB_EV_A / math.pi) * (w_q * g2_q / denom).sum()
        c_p = (2.0 * HARTREE_COULOMB_EV_A / (3.0 * math.pi)) * (w_q * g2_q.square() / denom).sum()
        return c_q, c_p

    def readout_multipoles(
        self, h: torch.Tensor, s_std: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract neutral monopoles q_I (N,), Cartesian dipoles p_I (N, 3), and k_TF.

        Parameters
        ----------
        h : (N, 842) latent state in PxD-Bridge IRREPS (20x1o at slice 128:188 in cyclic y,z,x)
        s_std : (N, 64) standardized 0e scalar features
        """
        n_atoms = h.shape[0]
        q_raw = self.q_proj(s_std).squeeze(-1)  # (N,)
        q = q_raw - q_raw.mean()  # strict unit-cell charge neutrality: sum(q) == 0

        # Slice 20x1o (after 64x0e + 64x0o = 128..188), shape (N, 20, 3) in cyclic (y, z, x)
        vec_1o = h[:, 128:188].reshape(n_atoms, self.vector_channels, 3)
        p_cyc = self.p_proj(vec_1o.transpose(1, 2)).squeeze(-1)  # (N, 3) cyclic (y, z, x)
        p_cart = p_cyc[:, [2, 0, 1]]  # (N, 3) Cartesian (x, y, z)

        return q, p_cart, self.screening_wavevector(s_std)

    def screening_wavevector(self, s_std: torch.Tensor) -> torch.Tensor:
        """Strictly positive k_TF in inverse angstrom, independent of the moment map."""
        s_mean = s_std.mean(dim=0, keepdim=True)
        return F.softplus(self.ktf_mlp(s_mean)).squeeze() + 1e-3

    def _reciprocal_vectors(
        self,
        cell_def: torch.Tensor,
        max_g_vectors: int = 2_000_000,
        slab_max_points: int = 250_000,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build differentiable G-vectors (G_count, 3), smooth weights w(G), and volume Omega.

        Enumerates the exact integer reciprocal search box `|m_k| <= ceil(g_cutoff * ||a_k|| / (2*pi)) + 1`
        without arbitrary index caps, chunking along `m_0` when the search box is large so
        supercells of arbitrary replication factor (e.g. 33x, 65x, 200x) remain exact.
        """
        omega = torch.abs(torch.linalg.det(cell_def))
        if self.g_cutoff <= 0.0:
            empty_v = cell_def.new_empty((0, 3))
            empty_s = cell_def.new_empty((0,))
            return empty_v, empty_s, empty_s, omega

        recip_lat = 2.0 * math.pi * torch.linalg.inv(cell_def).transpose(0, 1)  # rows b_1, b_2, b_3

        with torch.no_grad():
            a_norms = cell_def.detach().norm(dim=1)
            extents = [
                max(1, int(math.ceil(self.g_cutoff * float(a_n) / (2.0 * math.pi))) + 1)
                for a_n in a_norms.cpu().tolist()
            ]

        n0, n1, n2 = extents
        yz_size = (2 * n1 + 1) * (2 * n2 + 1)
        if (2 * n0 + 1) * yz_size > 200_000_000:
            raise RuntimeError(
                f"Reciprocal-space search box {extents} exceeds 2e8 integer lattice points "
                f"at g_cutoff={self.g_cutoff}; reduce supercell size or g_cutoff."
            )

        dev = cell_def.device
        dtype = cell_def.dtype
        r1 = torch.arange(-n1, n1 + 1, device=dev, dtype=dtype)
        r2 = torch.arange(-n2, n2 + 1, device=dev, dtype=dtype)
        slab_rows = max(1, slab_max_points // max(yz_size, 1))

        kept_m: list[torch.Tensor] = []
        total_kept = 0
        with torch.no_grad():
            recip_det = recip_lat.detach()
            for m0_start in range(-n0, n0 + 1, slab_rows):
                m0_end = min(n0, m0_start + slab_rows - 1)
                r0 = torch.arange(m0_start, m0_end + 1, device=dev, dtype=dtype)
                g0, g1, g2 = torch.meshgrid(r0, r1, r2, indexing="ij")
                m_slab = torch.stack([g0.reshape(-1), g1.reshape(-1), g2.reshape(-1)], dim=-1)
                non_zero = (m_slab[:, 0] != 0) | (m_slab[:, 1] != 0) | (m_slab[:, 2] != 0)
                m_slab = m_slab[non_zero]
                if m_slab.shape[0] == 0:
                    continue
                g_norm_slab = (m_slab @ recip_det).norm(dim=-1)
                m_keep = m_slab[g_norm_slab < self.g_cutoff]
                if m_keep.shape[0] > 0:
                    total_kept += int(m_keep.shape[0])
                    if total_kept > max_g_vectors:
                        raise RuntimeError(
                            f"Number of reciprocal G-vectors ({total_kept}) exceeds max_g_vectors={max_g_vectors} "
                            f"at g_cutoff={self.g_cutoff}."
                        )
                    kept_m.append(m_keep)

        if not kept_m:
            empty_v = cell_def.new_empty((0, 3))
            empty_s = cell_def.new_empty((0,))
            return empty_v, empty_s, empty_s, omega

        m_tensor = torch.cat(kept_m, dim=0)
        g_vecs = m_tensor @ recip_lat  # (G, 3) differentiable w.r.t. cell_def!
        g_norm = g_vecs.norm(dim=-1)

        # Raised-cosine window on [g_taper, g_cutoff], optionally C^2.
        t = ((g_norm - self.g_taper) / max(self.g_cutoff - self.g_taper, 1e-6)).clamp(
            0.0, 1.0
        )
        w_taper = self._taper(t)
        return g_vecs, g_norm, w_taper, omega

    def solve_electrostatics(
        self,
        q: torch.Tensor,
        p_cart: torch.Tensor,
        k_tf: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        *,
        max_gn_elements: int = 2_000_000,
    ) -> dict[str, torch.Tensor]:
        """Compute screened energy E_screen, site potential Phi_I (0e), and field E_I (1o)."""
        n_sites = pos_def.shape[0]
        if q.shape != (n_sites,) or p_cart.shape != (n_sites, 3):
            raise ValueError(
                f"Shape mismatch in solve_electrostatics: pos_def={tuple(pos_def.shape)}, "
                f"q={tuple(q.shape)}, p_cart={tuple(p_cart.shape)}"
            )
        if cell_def.shape != (3, 3):
            raise ValueError(f"Expected cell_def shape (3, 3), got {tuple(cell_def.shape)}")
        if max_gn_elements < 1:
            raise ValueError(f"max_gn_elements must be >= 1, got {max_gn_elements}")
        if self.g_cutoff <= 0.0:
            zero_e = (q.sum() + p_cart.sum() + k_tf) * 0.0
            return dict(
                energy=zero_e,
                phi=torch.zeros_like(q),
                field_cart=torch.zeros_like(p_cart),
                field_cyclic=torch.zeros_like(p_cart),
                k_tf=k_tf,
            )

        g_vecs, g_norm, w_taper, omega = self._reciprocal_vectors(cell_def)
        prefac = (4.0 * math.pi * HARTREE_COULOMB_EV_A) / omega

        n_g = int(g_vecs.shape[0])
        if n_g > 0:
            g2 = g_norm.square()
            kernel = (
                prefac
                * torch.exp(-(self.smearing**2) * g2)
                / (g2 + k_tf.square())
                * w_taper
            )  # (G,)

            pos_t = pos_def.transpose(0, 1)
            p_t = p_cart.transpose(0, 1)
            g_chunk = max(1, int(max_gn_elements) // max(n_sites, 1))
            if n_g <= g_chunk:
                theta = g_vecs @ pos_t  # (G, N)
                gamma = g_vecs @ p_t  # (G, N)
                cos_t = torch.cos(theta)
                sin_t = torch.sin(theta)
                re_s = (q[None, :] * cos_t - gamma * sin_t).sum(dim=1)
                im_s = (-q[None, :] * sin_t - gamma * cos_t).sum(dim=1)
                s_sq = re_s.square() + im_s.square()
                e_recip_nz = 0.5 * (kernel * s_sq).sum()
                phi_recip_nz = (
                    kernel[:, None] * (re_s[:, None] * cos_t - im_s[:, None] * sin_t)
                ).sum(dim=0)
                coeff_e = kernel[:, None] * (
                    re_s[:, None] * sin_t + im_s[:, None] * cos_t
                )
                field_recip_nz = coeff_e.transpose(0, 1) @ g_vecs
            else:
                # Chunk over independent G-vectors so large vacuum boxes / nanotubes (e.g. 288-atom
                # 64x64x7 A cells with >40k G-vectors) bound peak (G_chunk, N) autograd memory.
                e_parts: list[torch.Tensor] = []
                phi_parts: list[torch.Tensor] = []
                field_parts: list[torch.Tensor] = []
                for g_start in range(0, n_g, g_chunk):
                    g_stop = min(g_start + g_chunk, n_g)
                    gv_c = g_vecs[g_start:g_stop]
                    ker_c = kernel[g_start:g_stop]
                    theta_c = gv_c @ pos_t
                    gamma_c = gv_c @ p_t
                    cos_c = torch.cos(theta_c)
                    sin_c = torch.sin(theta_c)
                    re_c = (q[None, :] * cos_c - gamma_c * sin_c).sum(dim=1)
                    im_c = (-q[None, :] * sin_c - gamma_c * cos_c).sum(dim=1)
                    e_parts.append(0.5 * (ker_c * (re_c.square() + im_c.square())).sum())
                    phi_parts.append(
                        (ker_c[:, None] * (re_c[:, None] * cos_c - im_c[:, None] * sin_c)).sum(dim=0)
                    )
                    coeff_c = ker_c[:, None] * (re_c[:, None] * sin_c + im_c[:, None] * cos_c)
                    field_parts.append(coeff_c.transpose(0, 1) @ gv_c)
                e_recip_nz = torch.stack(e_parts).sum()
                phi_recip_nz = torch.stack(phi_parts, dim=0).sum(dim=0)
                field_recip_nz = torch.stack(field_parts, dim=0).sum(dim=0)
        else:
            # Small-cell / small-cutoff regime where all non-zero G lie >= g_cutoff:
            # only the G != 0 reciprocal sum vanishes; G = 0 and isolated self-energy
            # MUST still be evaluated so E_screen(cell) is C^1-continuous and supercell-extensive!
            e_recip_nz = (q.sum() + p_cart.sum() + omega) * 0.0
            phi_recip_nz = torch.zeros_like(q)
            field_recip_nz = torch.zeros_like(p_cart)

        # Finite Yukawa G=0 background term (identically 0 when sum_I q_I == 0, and
        # preserves exact supercell extensivity even for synthetic non-neutral inputs).
        w0 = 1.0 if self.g_taper > 0.0 else 0.5
        q_tot = q.sum()
        k0 = w0 * prefac / k_tf.square()
        e_g0 = 0.5 * k0 * q_tot.square()

        # Subtract cell-independent continuous isolated single-source self-energy
        c_q, c_p = self.isolated_self_coefficients(k_tf)
        e_self_iso = 0.5 * c_q * q.square().sum() + 0.5 * c_p * p_cart.square().sum()
        e_screen = e_recip_nz + e_g0 - e_self_iso

        # Exact closed-form derivatives: Phi_I = dE_screen / dq_I, E_I = -dE_screen / dp_I
        phi = phi_recip_nz + k0 * q_tot - c_q * q  # (N,)
        field_cart = field_recip_nz + c_p * p_cart  # (N, 3) Cartesian
        field_cyclic = field_cart[:, [1, 2, 0]]  # (N, 3) cyclic (y, z, x) for 20x1o

        return dict(
            energy=e_screen,
            phi=phi,
            field_cart=field_cart,
            field_cyclic=field_cyclic,
            k_tf=k_tf,
        )

    def forward(
        self,
        h: torch.Tensor,
        s_std: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        q, p_cart, k_tf = self.readout_multipoles(h, s_std)
        out = self.solve_electrostatics(q, p_cart, k_tf, pos_def, cell_def)
        out["charges"] = q
        out["dipoles_cart"] = p_cart
        return out
