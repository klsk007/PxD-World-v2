"""Bidirectional Electron-Phonon Coupling Energy Functional & Electronic Heads.

Closes the physical causal loop `R -> c_rho(R) -> Delta E_epc(R, c_rho(R)) -> F = -dE/dR`:

  1. On-site O(3)-invariant multipole reorganization spectrum:
     - Signed monopoles c_{I, shell, 00} and rotational invariants
       P_{I, shell, ell} = (1 / (2*ell + 1)) * sum_m c_{I, shell, ell, m}^2  for ell = 0..6.
     - SCF relaxation invariants ||h_1 - h_0||_ell^2 across latent irreps.
  2. Bond-projected directional charge-displacement coupling (Hellmann-Feynman bond softening):
     - Projects atom J's deformation density multipoles onto bond spherical harmonics:
       B_{IJ, shell, ell} = sum_m c_{J, shell, ell, m} * Y_{ell, m}(r_hat_{IJ})
     - Couples B_{IJ} with smooth Bessel radial envelopes g_k(r_{IJ}) so covalent bond-charge
       accumulation/depletion along S-H-S or H-H cage bonds directly modulates restoring forces
       and phonon dynamical matrices!
  3. Exact step-0 zero initialization: final energy projection weights/biases are initialized
     to zero so warm-starting from pretrained EqV3 + PxD-Bridge preserves step-0 forces.
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3

from .flow_epc import ACTIVE_INDICES, GROUPS, angular_slice
from .graph import radial_envelope


class EPCFunctionalHead(nn.Module):
    """Strictly O(3)-invariant density-to-energy functional Delta E_epc(R, h_1, h_0, c_rho)."""

    def __init__(
        self,
        n_shells: int = 3,
        l_max: int = 6,
        cutoff: float = 4.0,
        n_rbf: int = 8,
        hidden_dim: int = 96,
        use_latent: bool = True,
    ):
        super().__init__()
        self.n_shells = n_shells
        self.l_max = l_max
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.use_latent = bool(use_latent)
        self.register_buffer(
            "freqs",
            torch.arange(1, n_rbf + 1, dtype=torch.float32) * (math.pi / cutoff),
        )

        self.z_embed = nn.Embedding(100, 16)
        nn.init.zeros_(self.z_embed.weight)

        # On-site electronic descriptors:
        # - n_shells signed monopoles (ell=0)
        # - n_shells * (l_max + 1) multipole power invariants (ell=0..6)
        # - len(ACTIVE_INDICES) SCF relaxation norms ||h_1 - h_0||
        # - 16-d species embedding + 64-d standardized 0e latent s_1
        onsite_in_dim = (
            n_shells
            + n_shells * (l_max + 1)
            + len(ACTIVE_INDICES)
            + 16
            + 64
        )
        self.onsite_mlp = nn.Sequential(
            nn.Linear(onsite_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.onsite_out = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.onsite_out.weight)  # exact step-0 zero energy correction

        # Bond-projected multipole-displacement coupling descriptors:
        # - n_rbf Bessel radial functions
        # - 2 * n_shells * (l_max + 1): B_{IJ} (J's multipoles along r_IJ) & B_{JI} (I's multipoles)
        # - 2 * 16 species embeddings (z_I, z_J)
        bond_in_dim = n_rbf + 2 * n_shells * (l_max + 1) + 32
        self.bond_mlp = nn.Sequential(
            nn.Linear(bond_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.bond_out = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.bond_out.weight)  # exact step-0 zero bond correction

    def _multipole_invariants(self, coeff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute O(3)-invariant signed monopoles (N, C) and power spectrum (N, C*(L+1))."""
        monopoles = coeff[:, :, 0]  # (N, 3) strictly 0e
        powers = []
        for ell in range(self.l_max + 1):
            sl = angular_slice(ell)
            # (N, 3, 2*ell+1) -> rotational invariant mean square over m
            p_ell = coeff[:, :, sl].square().mean(dim=-1)
            powers.append(torch.asinh(p_ell))
        power_spec = torch.cat(powers, dim=-1)  # (N, 3 * 7)
        return torch.asinh(monopoles), power_spec

    def _scf_relaxation_invariants(
        self, h_1: torch.Tensor, h_0: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Rotational invariants of multi-hop SCF flow relaxation dh = (h_1 - h_0) / scale."""
        dh = (h_1 - h_0) / scale
        norms = []
        for idx in ACTIVE_INDICES:
            _, _, _, sl = GROUPS[idx]
            norms.append(torch.asinh(dh[:, sl].square().mean(dim=-1, keepdim=True)))
        return torch.cat(norms, dim=-1)  # (N, 13)

    def _bond_multipole_projections(
        self, coeff: torch.Tensor, center: torch.Tensor, neighbor: torch.Tensor, sh: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project deformation multipoles c_J and c_I onto bond axis spherical harmonics Y_lm(r_IJ).

        Because both c_{., ell, m} and Y_{ell, m}(r_IJ) transform under the exact same Wigner-D
        representation D^(ell)(Q), their inner product over m is strictly O(3)-invariant (0e)!
        Note: Under spatial inversion r_IJ -> -r_IJ, Y_{ell, m}(-r) = (-1)^ell Y_{ell, m}(r),
        AND natural-parity density multipoles transform as c_{ell, m} -> (-1)^ell c_{ell, m},
        so (-1)^ell * (-1)^ell = +1: strictly invariant under full O(3) including inversion!
        """
        proj_j = []
        proj_i = []
        for ell in range(self.l_max + 1):
            sl = angular_slice(ell)
            y_l = sh[:, None, sl]  # (E, 1, 2*ell+1)
            norm_f = 1.0 / math.sqrt(2 * ell + 1)
            b_ij = (coeff[neighbor, :, sl] * y_l).sum(dim=-1) * norm_f  # (E, 3)
            # For atom I along -r_IJ: Y_l(-r_IJ) = (-1)^ell Y_l(r_IJ)
            sign = -1.0 if (ell % 2 == 1) else 1.0
            b_ji = (coeff[center, :, sl] * (sign * y_l)).sum(dim=-1) * norm_f  # (E, 3)
            proj_j.append(torch.asinh(b_ij))
            proj_i.append(torch.asinh(b_ji))
        return torch.cat(proj_j, dim=-1), torch.cat(proj_i, dim=-1)

    def forward(
        self,
        coeff: torch.Tensor,
        h_1: torch.Tensor,
        h_0: torch.Tensor,
        s_1: torch.Tensor,
        scale: torch.Tensor,
        z: torch.Tensor,
        edge: torch.Tensor,
        vec_cyclic: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return total EPC energy correction (scalar eV) and per-atom EPC energies (N,)."""
        dtype = coeff.dtype
        n_atoms = len(z)
        center, neighbor = edge

        mono, power = self._multipole_invariants(coeff)
        if self.use_latent:
            scf_inv = self._scf_relaxation_invariants(h_1, h_0, scale)
            s_feat = s_1
        else:
            scf_inv = coeff.new_zeros((n_atoms, len(ACTIVE_INDICES)))
            s_feat = coeff.new_zeros((n_atoms, 64))
        z_emb = self.z_embed(z)

        onsite_feat = torch.cat([mono, power, scf_inv, z_emb, s_feat], dim=-1)
        e_onsite = self.onsite_out(self.onsite_mlp(onsite_feat)).squeeze(-1)  # (N,)

        if edge.shape[1] == 0:
            return e_onsite.sum(), e_onsite

        dist = (vec_cyclic.square().sum(dim=1) + 1e-24).sqrt()
        env = radial_envelope(self, dist)
        rbf = torch.sin(dist[:, None] * self.freqs.to(dtype)[None, :]) * env[:, None]

        sh = o3.spherical_harmonics(
            list(range(self.l_max + 1)),
            vec_cyclic,
            normalize=True,
            normalization="component",
        )
        b_ij, b_ji = self._bond_multipole_projections(coeff, center, neighbor, sh)
        bond_in = torch.cat([rbf, b_ij, b_ji, z_emb[center], z_emb[neighbor]], dim=-1)
        e_edge = env * self.bond_out(self.bond_mlp(bond_in)).squeeze(-1)  # (E,)

        e_bond_atom = coeff.new_zeros(n_atoms).index_add(0, center, 0.5 * e_edge)
        e_bond_atom = e_bond_atom.index_add(0, neighbor, 0.5 * e_edge)

        e_atom = e_onsite + e_bond_atom
        return e_atom.sum(), e_atom


class FermiDOSHead(nn.Module):
    """Lightweight O(3)-invariant readout for Fermi-level electronic DOS N(E_F).

    Predicts per-atom and total N(E_F) (states / eV / unit cell) from self-consistent
    electronic features (s_1, multipole power spectrum, and metallic screening k_TF).
    """

    def __init__(self, n_shells: int = 3, l_max: int = 6):
        super().__init__()
        self.l_max = l_max
        self.z_embed = nn.Embedding(100, 16)
        in_dim = 64 + 16 + n_shells * (l_max + 1) + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        s_1: torch.Tensor,
        coeff: torch.Tensor,
        k_tf: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Return total unit-cell N(E_F) >= 0 (states / eV)."""
        powers = []
        for ell in range(self.l_max + 1):
            sl = angular_slice(ell)
            powers.append(torch.asinh(coeff[:, :, sl].square().mean(dim=-1)))
        p_cat = torch.cat(powers, dim=-1)
        ktf_col = k_tf.reshape(1, 1).expand(len(z), 1)
        feat = torch.cat([s_1, self.z_embed(z), p_cat, ktf_col], dim=-1)
        per_atom_dos = F.softplus(self.mlp(feat)).squeeze(-1)
        return per_atom_dos.sum()
