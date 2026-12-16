"""Screened Self-Consistent O(3)-Equivariant Flow Bridge & Multipole Density Decoder.

Unifies:
  1. DualParityBridge / GeminiXBridge (state_dict-compatible with PxD-Bridge v2.x & DFT-1616).
  2. ScreenedEquivariantFlowRefiner: multi-step deterministic Heun/Euler SCF ODE coupled at
     every step with reciprocal-space Thomas-Fermi screened electrostatics (Phi_I, E_I).
  3. Multipole density readout producing (N, K, 49) spherical harmonic coefficients c_rho
     (analytical physical basis, native neural decoder, or EdenGNN).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING
import torch
from torch import nn

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3

from .graph import radial_envelope
from .screening import ScreenedHartreeLayer

if TYPE_CHECKING:
    from .physical_basis import AnalyticalPhysicalBasisDecoder

IRREPS = "64x0e+64x0o+20x1o+20x1e+16x2o+16x2e+8x3o+8x3e+6x4o+6x4e+5x5e+5x5o+4x6e+4x6o"
_IRREPS_OBJ = o3.Irreps(IRREPS)
GROUPS = [(n, ir.l, ir.p, sl) for (n, ir), sl in zip(_IRREPS_OBJ, _IRREPS_OBJ.slices())]
ACTIVE_INDICES = [
    i for i, (_, ell, p, _) in enumerate(GROUPS) if not (ell == 0 and p == -1)
]
NATURAL_GROUP_FOR_ELL = {
    ell: idx
    for idx, (_, ell, p, _) in enumerate(GROUPS)
    if p == (-1) ** ell
}

MULTI_PAIRS = {
    (0, 1): [(1, 1), (2, 2), (3, 3), (4, 4)],
    (1, -1): [(1, 2), (2, 3), (3, 4)],
    (1, 1): [(1, 1), (2, 2), (3, 3), (4, 4)],
    (2, -1): [(1, 2), (2, 3), (3, 4)],
    (2, 1): [(1, 1), (2, 2), (1, 3), (3, 3), (2, 4)],
    (3, -1): [(1, 2), (2, 3), (1, 4), (3, 4)],
    (3, 1): [(2, 2), (1, 3), (3, 3), (2, 4)],
    (4, -1): [(2, 3), (1, 4), (3, 4)],
    (4, 1): [(2, 2), (1, 3), (3, 3), (2, 4), (4, 4)],
    (5, 1): [(3, 3), (2, 4), (4, 4)],
    (5, -1): [(2, 3), (1, 4), (3, 4)],
    (6, 1): [(3, 3), (2, 4), (4, 4)],
    (6, -1): [(3, 4)],
}


def angular_slice(degree: int) -> slice:
    return slice(degree * degree, (degree + 1) ** 2)


def angular_slice_odd(degree: int) -> slice:
    return slice(degree * degree - 1, (degree + 1) ** 2 - 1)


def project_channels(layer: nn.Linear, features: torch.Tensor) -> torch.Tensor:
    return layer(features.transpose(1, 2)).transpose(1, 2)


def cg_couple(
    left: torch.Tensor, right: torch.Tensor, coefficients: torch.Tensor
) -> torch.Tensor:
    product = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(2)
    return product @ coefficients.to(dtype=product.dtype).flatten(0, 1)


def soft_guard(x: torch.Tensor, limit: float = 20.0) -> torch.Tensor:
    return x * torch.rsqrt(
        1.0 + x.square().mean(dim=-1, keepdim=True) / (limit * limit)
    )


class NormalizedDualLayerReadout(nn.Module):
    """Per-degree RMS-normalized full-channel mixing of EqV3 blocks 2, 4, and 7."""

    def __init__(self, use_odd: bool = True):
        super().__init__()
        self.use_odd = use_odd
        self.register_buffer("x2_scale", torch.ones(128, 25))
        self.register_buffer("x4_scale", torch.ones(128, 25))
        self.register_buffer("x7_scale", torch.ones(128, 25))
        self.w2_nat = nn.Parameter(torch.zeros(5, 128, 128))
        self.w4_nat = nn.Parameter(torch.zeros(5, 128, 128))
        if use_odd:
            self.register_buffer("x2_odd_scale", torch.ones(128, 24))
            self.register_buffer("x4_odd_scale", torch.ones(128, 24))
            self.register_buffer("x7_odd_scale", torch.ones(128, 24))
            self.w2_odd = nn.Parameter(torch.zeros(4, 128, 128))
            self.w4_odd = nn.Parameter(torch.zeros(4, 128, 128))

    def forward(self, x2, x4, x7, x2_odd=None, x4_odd=None, x7_odd=None):
        dtype = x7.dtype
        n2 = x2.to(dtype) / self.x2_scale.to(dtype)
        n4 = x4.to(dtype) / self.x4_scale.to(dtype)
        n7 = x7.to(dtype) / self.x7_scale.to(dtype)
        nat_parts = []
        for ell in range(5):
            sl = angular_slice(ell)
            d = (
                n7[:, :, sl]
                + torch.einsum("oc,ncm->nom", self.w2_nat[ell], n2[:, :, sl])
                + torch.einsum("oc,ncm->nom", self.w4_nat[ell], n4[:, :, sl])
            )
            nat_parts.append(d)
        f_nat = torch.cat(nat_parts, dim=2)

        if not self.use_odd or x7_odd is None:
            return f_nat, None

        o2 = x2_odd.to(dtype) / self.x2_odd_scale.to(dtype)
        o4 = x4_odd.to(dtype) / self.x4_odd_scale.to(dtype)
        o7 = x7_odd.to(dtype) / self.x7_odd_scale.to(dtype)
        odd_parts = []
        for idx, ell in enumerate(range(1, 5)):
            sl = angular_slice_odd(ell)
            d = (
                o7[:, :, sl]
                + torch.einsum("oc,ncm->nom", self.w2_odd[idx], o2[:, :, sl])
                + torch.einsum("oc,ncm->nom", self.w4_odd[idx], o4[:, :, sl])
            )
            odd_parts.append(d)
        f_odd = torch.cat(odd_parts, dim=2)
        return f_nat, f_odd


class LearnedBondMoments(nn.Module):
    """8-Gaussian (0.75-3.75 A) bond moments covering compressed high-pressure H-H bonds."""

    def __init__(self, cutoff: float = 4.0, n_radial: int = 8, n_learned_scalars: int = 6):
        super().__init__()
        self.cutoff = float(cutoff)
        self.n_radial = n_radial
        self.n_src = 2 + n_learned_scalars
        self.out_channels = n_radial * self.n_src
        self.register_buffer("centers", torch.linspace(0.75, cutoff - 0.25, n_radial))
        self.sigma = 0.35
        self.scalar_proj = nn.Sequential(
            nn.Linear(128, n_learned_scalars, bias=True),
            nn.LayerNorm(n_learned_scalars),
        )
        self.register_buffer("radial_l_scale", torch.ones(n_radial, 49))

    def forward(self, f_nat: torch.Tensor, z: torch.Tensor, edge: torch.Tensor, vec: torch.Tensor):
        dtype = f_nat.dtype
        center, neighbor = edge
        dist = (vec.square().sum(dim=1) + 1e-24).sqrt()
        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        env = radial_envelope(self, dist)
        centers = self.centers.to(dtype)
        radial = torch.exp(-0.5 * ((dist[:, None] - centers[None, :]) / self.sigma) ** 2)
        radial = radial * env[:, None]

        deg = f_nat.new_ones(len(z)).index_add(0, center, env)
        inv_sqrt_deg = torch.rsqrt(deg)

        learned_s = self.scalar_proj(f_nat[:, :, 0])
        src = torch.cat(
            [
                f_nat.new_ones(len(neighbor), 1),
                z[neighbor, None].to(dtype) / 35.0,
                learned_s[neighbor],
            ],
            dim=1,
        )
        weights = (radial[:, :, None] * src[:, None, :]).flatten(1)
        out = f_nat.new_zeros(len(z), self.out_channels, 49).index_add_(
            0, center, weights[:, :, None] * sh[:, None, :]
        )
        out = out * inv_sqrt_deg[:, None, None]
        scale = (
            self.radial_l_scale.to(dtype)[:, None, :]
            .expand(self.n_radial, self.n_src, 49)
            .reshape(self.out_channels, 49)
        )
        return out / scale


class AtomicBridge(nn.Module):
    """Multi-path Clebsch-Gordan bridge with dual-parity direct skips and decoupled gates."""

    def __init__(self, width: int = 64, geom_channels: int = 64, use_odd: bool = True):
        super().__init__()
        self.width = width
        self.use_odd = use_odd

        self.register_buffer("outscale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.register_buffer("cscale", torch.ones(3, 49))

        dims_nat = [128 + geom_channels] * 5 + [geom_channels] * 2
        self.left_nat = nn.ModuleList(nn.Linear(d, width, bias=False) for d in dims_nat)
        self.right_nat = nn.ModuleList(
            nn.Linear(dims_nat[ell], width, bias=False) for ell in range(1, 5)
        )
        if use_odd:
            self.odd_proj = nn.ModuleList(
                nn.Linear(128, width, bias=False) for _ in range(4)
            )

        self.embedding = nn.Embedding(100, 16)
        nn.init.zeros_(self.embedding.weight)
        self.n_active = len(ACTIVE_INDICES)
        self.has_direct = {}
        direct_count = 0
        for idx in ACTIVE_INDICES:
            _, ell, p, _ = GROUPS[idx]
            is_nat = p == (-1) ** ell
            is_odd_direct = use_odd and (1 <= ell <= 4) and (p == -((-1) ** ell))
            if is_nat or is_odd_direct:
                self.has_direct[idx] = direct_count
                direct_count += 1
        self.n_direct = direct_count

        gate_dim = (self.n_active + self.n_direct) * width
        self.context = nn.Sequential(
            nn.Linear(width + 16, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64 + gate_dim),
        )

        self.high = nn.ModuleDict()
        self.direct = nn.ModuleDict()
        for idx in ACTIVE_INDICES:
            n, ell, p, _ = GROUPS[idx]
            pairs = MULTI_PAIRS[(ell, p)]
            self.high[str(idx)] = nn.Linear(len(pairs) * width, n, bias=False)
            for k, (a, b) in enumerate(pairs):
                self.register_buffer(
                    f"cg_{idx}_{k}",
                    o3.wigner_3j(a, b, ell) * math.sqrt(2 * ell + 1),
                )
            if idx in self.has_direct:
                self.direct[str(idx)] = nn.Linear(width, n, bias=False)

        self.log_group_scale = nn.Parameter(torch.zeros(len(GROUPS)))

    def forward(self, f_nat, f_odd, geometry, z):
        dtype = f_nat.dtype
        n_atoms = len(z)
        left_nat = []
        for ell in range(7):
            sl = angular_slice(ell)
            inp = geometry[:, :, sl]
            if ell <= 4:
                inp = torch.cat([f_nat[:, :, sl], inp], dim=1)
            inp = soft_guard(inp, limit=20.0)
            left_nat.append(project_channels(self.left_nat[ell], inp))

        right_nat = {}
        for ell in range(1, 5):
            sl = angular_slice(ell)
            inp = torch.cat([f_nat[:, :, sl], geometry[:, :, sl]], dim=1)
            inp = soft_guard(inp, limit=20.0)
            right_nat[ell] = project_channels(self.right_nat[ell - 1], inp)

        odd_feats = {}
        if self.use_odd and f_odd is not None:
            for ell in range(1, 5):
                inp = soft_guard(f_odd[:, :, angular_slice_odd(ell)], limit=20.0)
                odd_feats[ell] = project_channels(self.odd_proj[ell - 1], inp)

        env = self.context(
            torch.cat([left_nat[0].squeeze(-1), self.embedding(z)], dim=1)
        )
        scalar_shift = env[:, :64, None]
        raw_gates = env[:, 64:].reshape(
            n_atoms, self.n_active + self.n_direct, self.width, 1
        )
        all_gates = 1.0 + 2.0 * torch.tanh(raw_gates * 0.5)
        high_gates = all_gates[:, : self.n_active]
        direct_gates = all_gates[:, self.n_active :]

        outscale = self.outscale.to(dtype)
        pieces = []
        active_pos = 0
        for idx, (n, ell, p, sl) in enumerate(GROUPS):
            if ell == 0 and p == -1:
                pieces.append(f_nat.new_zeros(n_atoms, n))
                continue

            pairs = MULTI_PAIRS[(ell, p)]
            g_high = high_gates[:, active_pos]
            active_pos += 1

            coupled = torch.cat(
                [
                    cg_couple(left_nat[a], right_nat[b], getattr(self, f"cg_{idx}_{k}"))
                    * g_high
                    for k, (a, b) in enumerate(pairs)
                ],
                dim=1,
            )
            out = project_channels(self.high[str(idx)], coupled)

            if idx in self.has_direct:
                g_dir = direct_gates[:, self.has_direct[idx]]
                skip = (
                    left_nat[ell] * g_dir
                    if p == (-1) ** ell
                    else odd_feats[ell] * g_dir
                )
                out = out + project_channels(self.direct[str(idx)], skip)

            if ell == 0 and p == 1:
                out = out + scalar_shift

            scale_mult = torch.exp(self.log_group_scale[idx].clamp(-2.0, 2.0))
            pieces.append((out.flatten(1) * scale_mult) * outscale[sl])

        hidden = torch.cat(pieces, dim=1)
        centers = self.centers.to(dtype)
        return torch.cat([hidden[:, :64] + centers[z], hidden[:, 64:]], dim=1)


class NeighborCorrection(nn.Module):
    """4.0 A residual neighbor update with 8 Bessel RBFs and non-saturating asinh scaling."""

    def __init__(self, cutoff: float = 4.0, n_rbf: int = 8, channels: int = 16):
        super().__init__()
        self.cutoff = float(cutoff)
        self.channels = channels
        self.register_buffer("scale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.register_buffer(
            "freqs",
            torch.arange(1, n_rbf + 1, dtype=torch.float32) * (math.pi / cutoff),
        )

        self.node = nn.Sequential(
            nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU()
        )
        self.radial = nn.Sequential(
            nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, channels)
        )
        self.direction = nn.Linear(48, 7 * channels)
        self.gate = nn.Linear(48, len(ACTIVE_INDICES) * channels)

        self.value = nn.ModuleDict()
        self.project = nn.ModuleDict()
        for idx in ACTIVE_INDICES:
            n = GROUPS[idx][0]
            self.value[str(idx)] = nn.Linear(n, channels, bias=False)
            self.project[str(idx)] = nn.Linear(channels, n, bias=False)

    def forward(self, hidden: torch.Tensor, z: torch.Tensor, edge: torch.Tensor, vec: torch.Tensor):
        dtype = hidden.dtype
        center, neighbor = edge
        n_atoms = len(z)

        scale = self.scale.to(dtype)
        centers = self.centers.to(dtype)
        raw_scalar = (hidden[:, :64] - centers[z]) / scale[:64]
        scalar = 3.0 * torch.asinh(raw_scalar / 3.0)
        context = self.node(scalar)

        dist = (vec.square().sum(dim=1) + 1e-24).sqrt()
        env = radial_envelope(self, dist)
        rbf = torch.sin(dist[:, None] * self.freqs.to(dtype)[None, :]) * env[:, None]
        radial = self.radial(rbf)

        norm = hidden.new_ones(n_atoms).index_add(0, center, env)
        edge_weight = (env / norm[center])[:, None] * radial

        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        direction = self.direction(context).reshape(n_atoms, 7, self.channels)
        gates = 1.0 + 2.0 * torch.tanh(
            self.gate(context).reshape(n_atoms, len(ACTIVE_INDICES), self.channels) * 0.5
        )

        pieces = []
        active_pos = 0
        for idx, (n, ell, p, sl) in enumerate(GROUPS):
            if ell == 0 and p == -1:
                pieces.append(hidden.new_zeros(n_atoms, n))
                continue
            if idx == 0:
                group = scalar[:, :, None]
            else:
                group = (hidden[:, sl] / scale[sl]).reshape(n_atoms, n, 2 * ell + 1)
            val = project_channels(self.value[str(idx)], group)[neighbor]
            if p == (-1) ** ell:
                val = (
                    val
                    + direction[neighbor, ell, :, None]
                    * sh[:, None, angular_slice(ell)]
                )
            msg = edge_weight[:, :, None] * val
            agg = hidden.new_zeros(n_atoms, self.channels, 2 * ell + 1).index_add(
                0, center, msg
            )
            g = gates[:, active_pos, :, None]
            active_pos += 1
            pieces.append(
                project_channels(self.project[str(idx)], agg * g).flatten(1) * scale[sl]
            )

        return hidden + torch.cat(pieces, dim=1)


class SinusoidalTimeEmbedding(nn.Module):
    """Strictly O(3)-invariant (0e) continuous time embedding for t in [0, 1]."""

    def __init__(self, fourier_dim: int = 16, out_dim: int = 32):
        super().__init__()
        half = fourier_dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half)) * math.pi
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(fourier_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.SiLU(),
        )

    def forward(self, t_scalar: torch.Tensor) -> torch.Tensor:
        t = t_scalar.reshape(1)
        angles = t * self.freqs.to(t.dtype)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.mlp(emb)


class BridgeMultipoleHead(nn.Module):
    """Read out trial multipoles from the frozen-backbone bridge at each flow stage.

    The scalar context gates channel mixing, shared over all m of a degree.
    Neither probe positions nor radial functions enter the head.
    """

    def __init__(self, n_shells: int, width: int = 96):
        super().__init__()
        self.n_shells = n_shells
        self.species = nn.Embedding(119, 32)
        self.context = nn.Sequential(
            nn.Linear(64 + 64 + 32, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.monopole = nn.Linear(width, n_shells)
        self.direct = nn.Linear(64, n_shells, bias=False)
        self.offset = nn.Embedding(119, n_shells)
        self.gates = nn.Linear(width, 6 * 32)
        self.values = nn.ModuleList()
        self.outputs = nn.ModuleList()
        for degree in range(1, 7):
            n = GROUPS[NATURAL_GROUP_FOR_ELL[degree]][0]
            self.values.append(nn.Linear(n, 32, bias=False))
            self.outputs.append(nn.Linear(32, n_shells, bias=False))
        # Precondition the output channels of the L2-normalized basis. The
        # diffuse shells and high angular orders have smaller typical moments.
        amplitude = [1., 1., 1., 1., .55, .18, .55, .3, .45, .25, .35, .16]
        self.register_buffer("gain", torch.tensor(amplitude[:n_shells])[None, :, None],
                             persistent=False)
        with torch.no_grad():
            nn.init.zeros_(self.offset.weight)
            self.direct.weight.mul_(.06)
            for layer in self.outputs:
                layer.weight.mul_(.08)

    def forward(self, h, s, z, scale, centers):
        context = self.context(torch.cat([s, 8 * centers[z], self.species(z)], dim=1))
        scalar = self.monopole(context) + self.direct(s) + self.offset(z)
        gates = 1. + self.gates(context).reshape(len(z), 6, 32, 1)
        blocks = [4. * scalar[..., None]]
        for ell, factor in enumerate((.55, .30, .16, .10, .05, .04), 1):
            n, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[ell]]
            x = (h[:, sl] / scale[sl]).reshape(len(z), n, 2 * ell + 1)
            value = project_channels(self.values[ell - 1], x)
            out = project_channels(self.outputs[ell - 1], value * gates[:, ell - 1])
            blocks.append(factor * out)
        return self.gain * torch.cat(blocks, dim=-1)


class ScreenedEquivariantFlowRefiner(nn.Module):
    """Deterministic O(3)-equivariant SCF Flow Refiner coupled with ScreenedHartreeLayer.

    At every ODE step t in [0, 1], reciprocal-space screened electrostatic site potential
    Phi_I (0e) and electric field E_I (1o) feed back into the equivariant velocity field,
    propagating infinite-range metallic screening alongside 4 A multipole message passing.
    """

    def __init__(
        self,
        cutoff: float = 4.0,
        n_rbf: int = 8,
        channels: int = 24,
        time_dim: int = 32,
        n_steps: int = 2,
        solver: str = "heun",
        vel_limit: float = 10.0,
        g_cutoff: float = 4.5,
        smearing: float = 0.35,
        init_k_tf: float = 1.25,
    ):
        super().__init__()
        if solver not in ("euler", "heun"):
            raise ValueError(f"Unsupported ODE solver: {solver}")
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.channels = channels
        self.time_dim = time_dim
        self.n_steps = int(n_steps)
        self.solver = solver
        self.vel_limit = float(vel_limit)

        self.register_buffer("scale", torch.ones(842))
        self.register_buffer("centers", torch.zeros(100, 64))
        self.register_buffer(
            "freqs",
            torch.arange(1, n_rbf + 1, dtype=torch.float32) * (math.pi / cutoff),
        )

        self.time_embed = SinusoidalTimeEmbedding(fourier_dim=16, out_dim=time_dim)
        self.z_embed = nn.Embedding(100, 16)
        nn.init.zeros_(self.z_embed.weight)

        self.node_mlp = nn.Sequential(
            nn.Linear(64 + 64 + 16 + time_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.radial_mlp = nn.Sequential(
            nn.Linear(n_rbf + time_dim, 32),
            nn.SiLU(),
            nn.Linear(32, channels),
        )
        self.direction = nn.Linear(64, 7 * channels)
        self.msg_gate = nn.Linear(64, len(ACTIVE_INDICES) * channels)
        self.self_gate = nn.Linear(64, len(ACTIVE_INDICES) * channels)

        self.msg_val = nn.ModuleDict()
        self.self_val = nn.ModuleDict()
        self.anchor_val = nn.ModuleDict()
        self.out_proj = nn.ModuleDict()
        for idx in ACTIVE_INDICES:
            n = GROUPS[idx][0]
            self.msg_val[str(idx)] = nn.Linear(n, channels, bias=False)
            self.self_val[str(idx)] = nn.Linear(n, channels, bias=False)
            self.anchor_val[str(idx)] = nn.Linear(n, channels, bias=False)
            proj = nn.Linear(channels, n, bias=False)
            nn.init.zeros_(proj.weight)  # exact step-0 identity
            self.out_proj[str(idx)] = proj

        # Long-range metallic Thomas-Fermi screened Hartree solver & feedback projections
        self.hartree = ScreenedHartreeLayer(
            scalar_dim=64,
            vector_channels=20,
            g_cutoff=g_cutoff,
            smearing=smearing,
            init_k_tf=init_k_tf,
        )
        self.phi_to_ctx = nn.Linear(1, 64, bias=False)
        self.field_to_1o = nn.Linear(1, channels, bias=False)
        # Keep hartree.q_proj=0 and hartree.p_proj=0 for exact step-0 identity (Phi=0, E=0),
        # while initializing field-injection receivers to small non-zero weights so
        # backprop unlocks (q_proj, p_proj) immediately on step 1 instead of stalling at 0*0!
        self.reset_field_injection_parameters(std=0.02)
        self.multipole_head = None

    def enable_multipole_head(self, n_shells: int):
        if self.multipole_head is None or self.multipole_head.n_shells != n_shells:
            self.multipole_head = BridgeMultipoleHead(n_shells).to(self.scale).train(self.training)

    def trial_coefficients(self, h, s, z, physical_basis):
        if physical_basis.orthogonal and self.multipole_head is not None:
            h = self.multipole_head(h, s, z, self.scale, self.centers)
        return physical_basis.coefficients(h, z)

    def reset_field_injection_parameters(self, std: float = 0.02, seed: int = 202604):
        """Initialize (phi_to_ctx, field_to_1o) with small deterministic weights without touching global RNG."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        with torch.no_grad():
            w_phi = (
                torch.randn(self.phi_to_ctx.weight.shape, generator=gen, dtype=torch.float32)
                * float(std)
            )
            w_fld = (
                torch.randn(self.field_to_1o.weight.shape, generator=gen, dtype=torch.float32)
                * float(std)
            )
            self.phi_to_ctx.weight.copy_(
                w_phi.to(device=self.phi_to_ctx.weight.device, dtype=self.phi_to_ctx.weight.dtype)
            )
            self.field_to_1o.weight.copy_(
                w_fld.to(device=self.field_to_1o.weight.device, dtype=self.field_to_1o.weight.dtype)
            )

    def copy_norm_buffers_from(self, branch_module: nn.Module):
        with torch.no_grad():
            self.scale.copy_(branch_module.scale)
            self.centers.copy_(branch_module.centers)

    def std_scalar(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dtype = h.dtype
        raw = (h[:, :64] - self.centers.to(dtype)[z]) / self.scale.to(dtype)[:64]
        return 3.0 * torch.asinh(raw / 3.0)

    def _precompute_geometry(self, n_atoms, edge, vec, dtype, device):
        center, neighbor = edge
        dist = (vec.square().sum(dim=1) + 1e-24).sqrt()
        env = radial_envelope(self, dist)
        rbf = torch.sin(dist[:, None] * self.freqs.to(dtype)[None, :]) * env[:, None]
        norm = torch.ones(n_atoms, dtype=dtype, device=device).index_add(0, center, env)
        env_norm = env / norm[center]
        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        return center, neighbor, rbf, env_norm, sh

    def _screening(
        self, h, s, z, pos_def, cell_def, physical_basis: AnalyticalPhysicalBasisDecoder | None,
        *, disabled: bool = False,
    ):
        """Use the same charge map in every ODE stage and at the trial endpoint."""
        if physical_basis is None:
            if not disabled:
                return self.hartree(h, s, pos_def, cell_def)
            q, p = h.new_zeros(len(z)), h.new_zeros((len(z), 3))
            coeff = None
        else:
            coeff = self.trial_coefficients(h, s, z, physical_basis)
            q, p = physical_basis.exact_multipole_moments(coeff, z)
        k_tf = self.hartree.screening_wavevector(s)
        if disabled:
            zeros = torch.zeros_like(p)
            result = dict(
                energy=h.sum() * 0.0, phi=torch.zeros_like(q), field_cart=zeros,
                field_cyclic=zeros, k_tf=k_tf,
            )
        else:
            result = self.hartree.solve_electrostatics(q, p, k_tf, pos_def, cell_def)
        result.update(charges=q, dipoles_cart=p)
        if coeff is not None:
            result["coeff"] = coeff
        return result

    def velocity(
        self,
        h_t,
        t_scalar,
        h_0,
        s_0,
        z,
        pos_def,
        cell_def,
        geom_cache,
        disable_screening: bool = False,
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
    ):
        dtype = h_t.dtype
        scale = self.scale.to(dtype)
        center, neighbor, rbf, env_norm, sh = geom_cache
        n_atoms = len(z)
        n_edges = rbf.shape[0]

        t_emb = self.time_embed(t_scalar)
        s_t = self.std_scalar(h_t, z)
        ds = s_t - s_0

        # Long-range metallic screened electrostatic feedback (Phi_I: 0e, E_I: 1o)
        if disable_screening:
            phi_inj = h_t.new_zeros((n_atoms, 64))
            field_scaled = None
        else:
            elec = self._screening(h_t, s_t, z, pos_def, cell_def, physical_basis)
            phi_scaled = 3.0 * torch.asinh(elec["phi"].unsqueeze(-1) / 3.0)
            phi_inj = self.phi_to_ctx(phi_scaled)
            field_scaled = soft_guard(elec["field_cyclic"].unsqueeze(1), limit=10.0)  # (N, 1, 3)

        node_in = torch.cat(
            [s_t, ds, self.z_embed(z), t_emb.unsqueeze(0).expand(n_atoms, -1)],
            dim=-1,
        )
        ctx = self.node_mlp(node_in) + phi_inj

        edge_in = torch.cat([rbf, t_emb.unsqueeze(0).expand(n_edges, -1)], dim=-1)
        radial = self.radial_mlp(edge_in)
        edge_weight = env_norm[:, None] * radial

        direction = self.direction(ctx).reshape(n_atoms, 7, self.channels)
        g_msg_all = 1.0 + 2.0 * torch.tanh(
            self.msg_gate(ctx).reshape(n_atoms, len(ACTIVE_INDICES), self.channels) * 0.5
        )
        g_self_all = 1.0 + 2.0 * torch.tanh(
            self.self_gate(ctx).reshape(n_atoms, len(ACTIVE_INDICES), self.channels) * 0.5
        )

        pieces = []
        active_pos = 0
        for idx, (n, ell, p, sl) in enumerate(GROUPS):
            if ell == 0 and p == -1:
                pieces.append(h_t.new_zeros(n_atoms, n))
                continue

            if idx == 0:
                g_t = s_t[:, :, None]
                dg = ds[:, :, None]
            else:
                g_t = (h_t[:, sl] / scale[sl]).reshape(n_atoms, n, 2 * ell + 1)
                g_0 = (h_0[:, sl] / scale[sl]).reshape(n_atoms, n, 2 * ell + 1)
                dg = g_t - g_0

            val = project_channels(self.msg_val[str(idx)], g_t)[neighbor]
            if p == (-1) ** ell:
                val = (
                    val
                    + direction[neighbor, ell, :, None]
                    * sh[:, None, angular_slice(ell)]
                )
            msg = edge_weight[:, :, None] * val
            agg = h_t.new_zeros(n_atoms, self.channels, 2 * ell + 1).index_add(
                0, center, msg
            )

            local = project_channels(self.self_val[str(idx)], g_t) + project_channels(
                self.anchor_val[str(idx)], dg
            )
            if ell == 1 and p == -1 and field_scaled is not None:
                # Inject reciprocal-space screened electric field E_I into polar 1o channel
                local = local + project_channels(self.field_to_1o, field_scaled)

            g_m = g_msg_all[:, active_pos, :, None]
            g_s = g_self_all[:, active_pos, :, None]
            active_pos += 1

            combined = agg * g_m + local * g_s
            v_normed = project_channels(self.out_proj[str(idx)], combined)
            v_normed = soft_guard(v_normed, limit=self.vel_limit)
            pieces.append(v_normed.flatten(1) * scale[sl])

        return torch.cat(pieces, dim=1)

    def forward(
        self,
        h_0: torch.Tensor,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        edge: torch.Tensor,
        vec: torch.Tensor,
        n_steps: int | None = None,
        disable_screening: bool = False,
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        steps = self.n_steps if n_steps is None else int(n_steps)
        s_0 = self.std_scalar(h_0, z)
        h = h_0
        velocities = []

        if steps > 0:
            geom_cache = self._precompute_geometry(
                len(z), edge, vec, h_0.dtype, h_0.device
            )
            dt = 1.0 / steps
            for k in range(steps):
                t_k = h_0.new_tensor(k * dt)
                v1 = self.velocity(
                    h,
                    t_k,
                    h_0,
                    s_0,
                    z,
                    pos_def,
                    cell_def,
                    geom_cache,
                    disable_screening=disable_screening,
                    physical_basis=physical_basis,
                )
                if self.solver == "heun":
                    h_pred = h + dt * v1
                    t_next = h_0.new_tensor((k + 1) * dt)
                    v2 = self.velocity(
                        h_pred,
                        t_next,
                        h_0,
                        s_0,
                        z,
                        pos_def,
                        cell_def,
                        geom_cache,
                        disable_screening=disable_screening,
                        physical_basis=physical_basis,
                    )
                    v_step = 0.5 * (v1 + v2)
                else:
                    v_step = v1
                h = h + dt * v_step
                velocities.append(v_step)

        s_final = self.std_scalar(h, z)
        screening_out = self._screening(
            h, s_final, z, pos_def, cell_def, physical_basis, disabled=disable_screening
        )
        info = dict(
            h_0=h_0,
            s_0=s_0,
            s_1=s_final,
            velocities=velocities,
            scale=self.scale.to(h.dtype),
            screening=screening_out,
        )
        return h, info


class ScreenedFlowBridge(nn.Module):
    """DualParityBridge + ScreenedEquivariantFlowRefiner for closed-loop PxD-EPC."""

    def __init__(
        self,
        width: int = 64,
        use_odd: bool = True,
        cutoff: float = 4.0,
        flow_steps: int = 2,
        flow_channels: int = 24,
        flow_solver: str = "heun",
        g_cutoff: float = 4.5,
        smearing: float = 0.35,
        init_k_tf: float = 1.25,
    ):
        super().__init__()
        self.use_odd = use_odd
        self.cutoff = float(cutoff)
        self.readout = NormalizedDualLayerReadout(use_odd=use_odd)
        self.moments = LearnedBondMoments(cutoff=cutoff, n_radial=8, n_learned_scalars=6)
        self.bridge = AtomicBridge(
            width=width, geom_channels=self.moments.out_channels, use_odd=use_odd
        )
        self.branch = NeighborCorrection(cutoff=cutoff, n_rbf=8, channels=16)
        self.flow_refiner = ScreenedEquivariantFlowRefiner(
            cutoff=cutoff,
            n_rbf=8,
            channels=flow_channels,
            time_dim=32,
            n_steps=flow_steps,
            solver=flow_solver,
            g_cutoff=g_cutoff,
            smearing=smearing,
            init_k_tf=init_k_tf,
        )

    def sync_flow_buffers(self):
        self.flow_refiner.copy_norm_buffers_from(self.branch)

    def forward(
        self,
        x2: torch.Tensor,
        x4: torch.Tensor,
        x7: torch.Tensor,
        x2_odd: torch.Tensor | None,
        x4_odd: torch.Tensor | None,
        x7_odd: torch.Tensor | None,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        edge: torch.Tensor,
        vec: torch.Tensor,
        flow_steps: int | None = None,
        disable_screening: bool = False,
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        f_nat, f_odd = self.readout(x2, x4, x7, x2_odd, x4_odd, x7_odd)
        geom = self.moments(f_nat, z, edge, vec)
        base_h = self.bridge(f_nat, f_odd, geom, z)
        h_0 = self.branch(base_h, z, edge, vec)
        h_1, info = self.flow_refiner(
            h_0,
            z,
            pos_def,
            cell_def,
            edge,
            vec,
            n_steps=flow_steps,
            disable_screening=disable_screening,
            physical_basis=physical_basis,
        )
        return h_1, info


class NativeMultipoleDecoder(nn.Module):
    """Pure-PyTorch O(3)-equivariant multipole decoder: (N, 842) -> coeff (N, 3, 49) -> rho(r).

    Provides an exact, differentiable standalone counterpart to EdenGNN's DensityDecoder
    using 3 radial shells x 49 spherical harmonics (ell = 0..6) and 4.0 A probe evaluation.
    """

    def __init__(self, n_shells: int = 3, cutoff: float = 4.0, n_rbf: int = 8):
        super().__init__()
        self.n_shells = n_shells
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.register_buffer(
            "freqs",
            torch.arange(1, n_rbf + 1, dtype=torch.float32) * (math.pi / cutoff),
        )
        self.register_buffer(
            "l_index",
            torch.tensor(
                [ell for ell in range(7) for _ in range(2 * ell + 1)], dtype=torch.long
            ),
        )

        # Equivariant 1-hop neighbor refinement + projection to (N, 3, 2*ell+1) for ell=0..6
        self.node_ctx = nn.Sequential(
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 7 * n_shells)
        )
        self.edge_radial = nn.Sequential(
            nn.Linear(n_rbf, 32), nn.SiLU(), nn.Linear(32, 7 * n_shells)
        )
        self.self_proj = nn.ModuleList()
        self.nbr_proj = nn.ModuleList()
        for ell in range(7):
            idx = NATURAL_GROUP_FOR_ELL[ell]
            n_ch = GROUPS[idx][0]
            self.self_proj.append(nn.Linear(n_ch, n_shells, bias=False))
            self.nbr_proj.append(nn.Linear(n_ch, n_shells, bias=False))

        # Real-space probe radial basis network conditioned on atomic species z
        self.z_embed = nn.Embedding(100, 12)
        self.probe_net = nn.Sequential(
            nn.Linear(n_rbf + 12, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, n_shells * 7),
        )

    def coefficients(
        self,
        hidden: torch.Tensor,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        edge: torch.Tensor,
        vec: torch.Tensor,
    ) -> torch.Tensor:
        """Project 842-d latent state onto (N, 3, 49) natural-parity density multipoles."""
        _ = pos_def
        dtype = hidden.dtype
        n_atoms = len(z)
        center, neighbor = edge

        dist = (vec.square().sum(dim=1) + 1e-24).sqrt()
        env = radial_envelope(self, dist)
        rbf = torch.sin(dist[:, None] * self.freqs.to(dtype)[None, :]) * env[:, None]
        norm = hidden.new_ones(n_atoms).index_add(0, center, env)
        env_norm = env / norm[center]

        sh = o3.spherical_harmonics(
            list(range(7)), vec, normalize=True, normalization="component"
        )
        edge_w = (
            self.edge_radial(rbf).reshape(-1, 7, self.n_shells)
            * env_norm[:, None, None]
        )
        dir_src = self.node_ctx(hidden[:, :64]).reshape(n_atoms, 7, self.n_shells)

        shell_blocks = []
        for ell in range(7):
            idx = NATURAL_GROUP_FOR_ELL[ell]
            n_ch, _, _, sl = GROUPS[idx]
            m_dim = 2 * ell + 1
            feat = hidden[:, sl].reshape(n_atoms, n_ch, m_dim)

            on_site = project_channels(self.self_proj[ell], feat)  # (N, 3, 2l+1)
            nbr_val = project_channels(self.nbr_proj[ell], feat)[neighbor]
            sh_l = sh[:, angular_slice(ell)]  # (E, 2l+1)
            msg = edge_w[:, ell, :, None] * (
                nbr_val + dir_src[neighbor, ell, :, None] * sh_l[:, None, :]
            )
            agg = hidden.new_zeros(n_atoms, self.n_shells, m_dim).index_add(
                0, center, msg
            )
            shell_blocks.append(on_site + agg)

        return torch.cat(shell_blocks, dim=2)  # (N, 3, 49)

    def field(
        self,
        coeff: torch.Tensor,
        z: torch.Tensor,
        points: torch.Tensor,
        sites: torch.Tensor,
        vectors_cyclic: torch.Tensor,
        count: int,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
        """Evaluate real-space deformation density delta_rho(r) at `count` probe voxels."""
        if len(vectors_cyclic) == 0:
            return coeff.new_zeros(count) + coeff.sum() * 0.0
        dtype = coeff.dtype
        values = coeff.new_zeros(count)
        z_emb_all = self.z_embed(z)

        for start in range(0, len(vectors_cyclic), chunk_size):
            sl = slice(start, start + chunk_size)
            vec = vectors_cyclic[sl].to(dtype)
            atoms = sites[sl]
            pts = points[sl]

            dist = (vec.square().sum(dim=-1) + 1e-24).sqrt()
            env = radial_envelope(self, dist)
            rbf = torch.sin(dist[:, None] * self.freqs.to(dtype)[None, :]) * env[:, None]

            angular = o3.spherical_harmonics(
                list(range(7)), vec, normalize=True, normalization="component"
            )  # (P, 49)
            channels = self.probe_net(torch.cat([rbf, z_emb_all[atoms]], dim=-1))
            channels = channels.reshape(-1, self.n_shells, 7) * env[:, None, None]
            radial_angular = channels[:, :, self.l_index] * angular[:, None, :]
            contrib = (coeff[atoms] * radial_angular).sum(dim=(1, 2))
            values.index_add_(0, pts, contrib)
        return values


class EdenMultipoleDecoderWrapper(nn.Module):
    """Wraps upstream EdenGNN DensityDecoder (when installed) with differentiable edge shifts."""

    def __init__(self, eden_yaml_path: Path):
        super().__init__()
        from edengnn.model.model import EfficientDensity
        from omegaconf import OmegaConf

        native = EfficientDensity(OmegaConf.load(eden_yaml_path))
        self.one_hot = native.representation.one_hot
        self.spharm_edges = native.representation.spharm_edges
        self.radial_basis = native.representation.radial_basis
        self.last = native.representation.convnet[-1]
        self.probe = native.probe

    def coefficients(
        self,
        hidden: torch.Tensor,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        edge: torch.Tensor,
        vec: torch.Tensor,
    ) -> torch.Tensor:
        from torch_geometric.data import Data

        center, neighbor = edge
        cartesian = vec[:, [2, 0, 1]]
        shift = cartesian - (pos_def[neighbor] - pos_def[center])
        graph = Data(
            z=z,
            pos=pos_def,
            nbr_shift=shift,
            edge_index=edge,
            edge_vec_atoms=cartesian,
        )
        self.one_hot(graph)
        self.spharm_edges(graph)
        self.radial_basis(graph)
        graph.node_features = hidden
        self.last(graph)
        self.probe.conv_to_output_node(graph)
        return self.probe.reshape_irreps(graph.node_charge)

    def field(
        self,
        coeff: torch.Tensor,
        z: torch.Tensor,
        points: torch.Tensor,
        sites: torch.Tensor,
        vectors_cyclic: torch.Tensor,
        count: int,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
        if len(vectors_cyclic) == 0:
            return coeff.new_zeros(count) + coeff.sum() * 0.0
        species = self.probe.z_net(
            nn.functional.one_hot(z, num_classes=100).to(coeff.dtype)
        )
        values = coeff.new_zeros(count)
        for start in range(0, len(vectors_cyclic), chunk_size):
            sl = slice(start, start + chunk_size)
            vec, atoms = vectors_cyclic[sl].to(coeff.dtype), sites[sl]
            angular = self.probe.spharm_edges_probe(vec)
            radial = self.probe.radial_basis_probe((vec.square().sum(dim=-1) + 1e-24).sqrt())
            channels = self.probe.edge_net(torch.cat([radial, species[atoms]], dim=1))
            radial_angular = (
                channels.reshape(-1, 3, 7)[:, :, self.probe.l_index]
                * angular[:, None, :]
            )
            values.index_add_(
                0, points[sl], (coeff[atoms] * radial_angular).sum((1, 2))
            )
        return values
