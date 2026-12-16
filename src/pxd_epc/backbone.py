"""Differentiable Dual-Parity Potential Backbones for PxD-EPC.

Provides:
  1. `EqV3DifferentiableBackbone`: Autograd-connected EquiformerV3 OMat-G encoder that
     preserves live gradients from E_EqV3 and dual-parity intermediate representations
     (X+, X-) back to atomic positions `pos` and virtual cell `strain`. Supports frozen,
     top-k block fine-tuning, or full fine-tuning on custom hydride checkpoints.
  2. `StandaloneDualParityBackbone`: Self-contained PyTorch + e3nn 3-depth equivariant
     potential & dual-parity encoder with identical tensor signatures `(E_base, even, odd)`,
     enabling local testing, verification, and lightweight training without `fairchem`.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from ase import Atoms
import numpy as np
import torch
from torch import nn

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3

from .graph import radial_envelope

OMAT_SHA256 = "1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b"


def verify_sha256(path: str | Path, expected: str):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {path}. Expected {expected} "
            "(pass strict_sha256=False when loading fine-tuned EqV3 weights)."
        )


class _SignedCheckpointBlock(nn.Module):
    """Keep a checkpoint's edge rotations local to one signed EqV3 forward."""

    def __init__(self, block, rotation):
        super().__init__()
        self.block = block
        self.rotation = rotation
        self.frames = None

    def forward(self, *args, **kwargs):
        # EqV3 sets these once per geometry, outside its block checkpoints.
        # Both parity passes finish before backward can replay either block.
        rot = self.rotation
        current = rot.wigner, rot.wigner_inv
        if self.frames is None:
            self.frames = current
            return self.block(*args, **kwargs)
        rot.wigner, rot.wigner_inv = self.frames
        try:
            return self.block(*args, **kwargs)
        finally:
            rot.wigner, rot.wigner_inv = current


class EqV3DifferentiableBackbone(nn.Module):
    """Autograd-enabled EqV3 OMat-G dual-parity potential & representation backbone."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        strict_sha256: bool = False,
        train_mode: str = "frozen",  # "frozen", "top_blocks", or "full"
        unfreeze_top_k: int = 2,
    ):
        super().__init__()
        from fairchem.core import OCPCalculator
        from fairchem.core.datasets import data_list_collater

        if strict_sha256:
            verify_sha256(checkpoint_path, OMAT_SHA256)

        self.dev = torch.device(device)
        self.collate = data_list_collater
        calc = OCPCalculator(
            checkpoint_path=str(checkpoint_path),
            cpu=(self.dev.type == "cpu"),
            seed=0,
        )
        trainer = calc.trainer
        trainer.scaler = None
        if trainer.ema is not None:
            trainer.ema.copy_to()

        self.a2g = calc.a2g
        self.normalizers = getattr(trainer, "normalizers", {}) or {}
        for norm_mod in self.normalizers.values():
            if hasattr(norm_mod, "to"):
                norm_mod.to(self.dev)
        self.elementrefs = getattr(trainer, "elementrefs", {}) or {}
        for ref_mod in self.elementrefs.values():
            if hasattr(ref_mod, "to"):
                ref_mod.to(self.dev)
        self.model = trainer._unwrapped_model.to(self.dev)
        # Outer PxDEPCModel differentiates total coupled energy E_tot = E_EqV3 + dE_epc + E_screen
        self.model.regress_forces = False
        self.model.regress_stress = False
        # Learnable per-element energy reference shift (zero-init) to absorb hard-PAW POTCAR offsets (e.g. H_h vs H)
        self.potcar_ref = nn.Embedding(100, 1).to(self.dev)
        nn.init.zeros_(self.potcar_ref.weight)
        self.configure_trainable(train_mode=train_mode, unfreeze_top_k=unfreeze_top_k)

        parity = np.repeat([(-1) ** ell for ell in range(5)], [1, 3, 5, 7, 9])
        self.register_buffer(
            "parity_vec", torch.as_tensor(parity, dtype=torch.float32)
        )

    def configure_trainable(self, train_mode: str = "frozen", unfreeze_top_k: int = 2):
        if train_mode not in ("frozen", "top_blocks", "full"):
            raise ValueError(f"Unknown EqV3 train_mode: {train_mode}")
        self.train_mode = train_mode
        self.unfreeze_top_k = unfreeze_top_k
        if train_mode == "frozen":
            self.model.eval().requires_grad_(False)
        elif train_mode == "full":
            self.model.train().requires_grad_(True)
        else:
            self.model.eval().requires_grad_(False)
            n_blocks = len(self.model.blocks)
            for blk in self.model.blocks[max(0, n_blocks - unfreeze_top_k) :]:
                blk.train().requires_grad_(True)
            if hasattr(self.model, "norm"):
                self.model.norm.train().requires_grad_(True)
            if hasattr(self.model, "energy_block"):
                self.model.energy_block.train().requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if not mode:
            self.model.eval()
        elif self.train_mode == "frozen":
            self.model.eval()
        elif self.train_mode == "top_blocks":
            self.model.eval()
            n_blocks = len(self.model.blocks)
            for blk in self.model.blocks[max(0, n_blocks - self.unfreeze_top_k) :]:
                blk.train(True)
            if hasattr(self.model, "norm"):
                self.model.norm.train(True)
            if hasattr(self.model, "energy_block"):
                self.model.energy_block.train(True)
        return self

    def _signed_forward(self, batch):
        rotation = getattr(self.model, "so3_rotation", None)
        flags = getattr(self.model, "gradient_checkpointing_block_list", None)
        if not torch.is_grad_enabled() or rotation is None or not flags or not any(flags):
            return self.model(batch)

        # The checkpoint retains the callable for this sign. Share the original
        # blocks and live rotation tensors without copying parameters or data.
        blocks = self.model.blocks
        self.model.blocks = nn.ModuleList(
            _SignedCheckpointBlock(block, rotation) if enabled else block
            for block, enabled in zip(blocks, flags, strict=True)
        )
        try:
            return self.model(batch)
        finally:
            self.model.blocks = blocks

    def forward(
        self,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        cyclic_vec: torch.Tensor | None = None,
    ):
        _ = (edge_index, cyclic_vec)
        pos_cyc = pos_def[:, [1, 2, 0]]
        cell_cyc = cell_def[:, [1, 2, 0]]

        # Build PyG Data container once from detached numbers/cell, then inject live autograd tensors
        z_np = z.detach().cpu().numpy()
        pos_np = pos_cyc.detach().cpu().numpy()
        cell_np = cell_cyc.detach().cpu().numpy()

        states: dict[int, torch.Tensor] = {}

        def capture(depth: int):
            def hook(module, inputs, output):
                # Keep live in autograd graph (NO .detach()!) so dE_epc/dR flows through X+, X-
                states[depth] = output.transpose(1, 2).contiguous()

            return hook

        layers = [
            (2, self.model.blocks[1]),
            (4, self.model.blocks[3]),
            (7, self.model.norm),
        ]
        handles = [
            module.register_forward_hook(capture(depth)) for depth, module in layers
        ]
        try:
            outputs = []
            e_base = None
            for sign in (1.0, -1.0):
                geom = Atoms(
                    numbers=z_np,
                    positions=sign * pos_np,
                    cell=cell_np,
                    pbc=True,
                )
                batch = self.collate([self.a2g.convert(geom)], otf_graph=True).to(
                    pos_def.device
                )
                # Inject live autograd-tracked positions and cell for exact force & stress derivatives
                batch.pos = (sign * pos_cyc).to(batch.pos.dtype)
                batch.cell = cell_cyc.unsqueeze(0).to(batch.cell.dtype)

                states.clear()
                pred = self._signed_forward(batch)
                if sign > 0:
                    e_raw = pred["energy"] if isinstance(pred, dict) else pred
                    if "energy" in self.normalizers:
                        e_raw = self.normalizers["energy"].denorm(e_raw)
                    e_val = e_raw.reshape(()).to(pos_def.dtype)
                    if "energy" in self.elementrefs:
                        ref_mod = self.elementrefs["energy"]
                        if hasattr(ref_mod, "element_references"):
                            tbl = ref_mod.element_references.to(
                                device=pos_def.device, dtype=pos_def.dtype
                            )
                            e_val = e_val + tbl[z.long()].sum()
                        else:
                            e_val = ref_mod(e_raw.reshape(1, 1), batch).reshape(()).to(
                                pos_def.dtype
                            )
                    e_shift = self.potcar_ref(z).sum().to(pos_def.dtype)
                    e_base = e_val + e_shift
                outputs.append(
                    tuple(states[depth].to(pos_def.dtype) for depth, _ in layers)
                )
        finally:
            for h in handles:
                h.remove()

        parity = self.parity_vec.to(dtype=pos_def.dtype, device=pos_def.device)
        even = tuple((x + y * parity) * 0.5 for x, y in zip(*outputs))
        odd = tuple(((x - y * parity) * 0.5)[:, :, 1:] for x, y in zip(*outputs))
        return e_base, even, odd


class _EquivariantInteractionBlock(nn.Module):
    """O(3)-equivariant message-passing block with CG tensor product producing unnatural parity."""

    def __init__(self, channels: int = 128, cutoff: float = 4.0, n_rbf: int = 8):
        super().__init__()
        self.channels = channels
        self.cutoff = float(cutoff)
        self.register_buffer(
            "freqs",
            torch.arange(1, n_rbf + 1, dtype=torch.float32) * (math.pi / cutoff),
        )
        # Cross-product Wigner-3j for 1 x 1 -> 1 (generates unnatural axial 1e from two 1o vectors!)
        # and 1 x 2 -> 2 (generates 2o from 1o x 2e), 1 x 3 -> 3 (3e), 1 x 4 -> 4 (4o)
        for ell in range(1, 5):
            self.register_buffer(
                f"w3j_cross_{ell}",
                o3.wigner_3j(1, ell, ell) * math.sqrt(2 * ell + 1),
            )

        self.radial_mlp = nn.Sequential(
            nn.Linear(n_rbf, 64),
            nn.SiLU(),
            nn.Linear(64, 5 * channels),
        )
        self.self_linears = nn.ModuleList(
            nn.Linear(channels, channels, bias=False) for _ in range(5)
        )
        self.cross_linears = nn.ModuleList(
            nn.Linear(channels, channels, bias=False) for _ in range(4)
        )
        self.scalar_mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        vec_cyclic: torch.Tensor,
    ) -> torch.Tensor:
        """Update (N, C, 25) sphere features under vec_cyclic (+vec or -vec)."""
        dtype = x.dtype
        n_atoms = x.shape[0]
        center, neighbor = edge_index

        if edge_index.shape[1] == 0:
            parts = []
            for ell in range(5):
                sl = slice(ell * ell, (ell + 1) ** 2)
                x_l = x[:, :, sl]
                x_self = self.self_linears[ell](x_l.transpose(1, 2)).transpose(1, 2)
                if ell == 0:
                    upd = x_l + self.scalar_mlp(x_self.squeeze(-1)).unsqueeze(-1)
                else:
                    upd = x_l + 0.5 * x_self
                parts.append(upd)
            return torch.cat(parts, dim=-1)

        dist = (vec_cyclic.square().sum(dim=-1) + 1e-24).sqrt()
        env = radial_envelope(self, dist)
        rbf = torch.sin(dist[:, None] * self.freqs.to(dtype)[None, :]) * env[:, None]

        norm = x.new_ones(n_atoms).index_add(0, center, env)
        env_norm = env / norm[center]

        rad_w = (
            self.radial_mlp(rbf).reshape(-1, 5, self.channels)
            * env_norm[:, None, None]
        )  # (E, 5, C)
        sh = o3.spherical_harmonics(
            list(range(5)), vec_cyclic, normalize=True, normalization="component"
        )  # (E, 25)

        # Aggregate directional messages and cross-coupled axial terms
        sh_1 = sh[:, 1:4]  # (E, 3)
        parts = []
        for ell in range(5):
            sl = slice(ell * ell, (ell + 1) ** 2)
            m_dim = 2 * ell + 1
            x_l = x[:, :, sl]  # (N, C, 2l+1)
            x_self = self.self_linears[ell](x_l.transpose(1, 2)).transpose(1, 2)

            sh_l = sh[:, sl]  # (E, 2l+1)
            s_nbr = x[neighbor, :, 0]  # (E, C)
            dir_msg = rad_w[:, ell, :, None] * (
                x_l[neighbor] + s_nbr[:, :, None] * sh_l[:, None, :]
            )
            agg = x.new_zeros(n_atoms, self.channels, m_dim).index_add(
                0, center, dir_msg
            )

            if ell >= 1:
                # Non-coplanar 1 x ell -> ell CG product breaks single-bond mirror symmetry -> X-!
                w3j = getattr(self, f"w3j_cross_{ell}").to(dtype)
                prod = (
                    sh_1[:, None, :, None] * x_l[neighbor][:, :, None, :]
                ).flatten(2)  # (E, C, 3*(2l+1))
                cross = (prod @ w3j.flatten(0, 1)) * rad_w[:, ell, :, None]
                cross_agg = x.new_zeros(n_atoms, self.channels, m_dim).index_add(
                    0, center, cross
                )
                agg = agg + self.cross_linears[ell - 1](
                    cross_agg.transpose(1, 2)
                ).transpose(1, 2)

            if ell == 0:
                upd = x_l + agg + self.scalar_mlp((x_self + agg).squeeze(-1)).unsqueeze(-1)
            else:
                upd = x_l + 0.5 * (x_self + agg)
            parts.append(upd)

        return torch.cat(parts, dim=-1)


class StandaloneDualParityBackbone(nn.Module):
    """Self-contained PyTorch + e3nn 3-depth dual-parity potential backbone.

    Matches EqV3's exact output contract:
      - `e_base`: scalar O(3)-invariant baseline potential energy (with short-range core repulsion)
      - `even`: tuple of 3 tensors (x2, x4, x7), each shape (N, 128, 25)
      - `odd`:  tuple of 3 tensors (x2_odd, x4_odd, x7_odd), each shape (N, 128, 24)
    """

    def __init__(self, channels: int = 128, cutoff: float = 4.0):
        super().__init__()
        self.channels = channels
        self.cutoff = float(cutoff)
        self.z_embed = nn.Embedding(100, channels)
        self.blocks = nn.ModuleList(
            _EquivariantInteractionBlock(channels=channels, cutoff=cutoff)
            for _ in range(3)
        )
        self.energy_mlp = nn.Sequential(
            nn.Linear(channels, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.atomic_ref = nn.Embedding(100, 1)
        nn.init.zeros_(self.atomic_ref.weight)

        parity = np.repeat([(-1) ** ell for ell in range(5)], [1, 3, 5, 7, 9])
        self.register_buffer(
            "parity_vec", torch.as_tensor(parity, dtype=torch.float32)
        )

    def _run_signed(
        self, z: torch.Tensor, edge_index: torch.Tensor, signed_vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = signed_vec.dtype
        x = signed_vec.new_zeros(len(z), self.channels, 25)
        x[:, :, 0] = self.z_embed(z).to(dtype)
        outs = []
        for blk in self.blocks:
            x = blk(x, edge_index, signed_vec)
            outs.append(x)
        return outs[0], outs[1], outs[2]

    def forward(
        self,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        edge_index: torch.Tensor,
        cyclic_vec: torch.Tensor,
    ):
        _ = (pos_def, cell_def)
        dtype = cyclic_vec.dtype
        out_pos = self._run_signed(z, edge_index, cyclic_vec)
        out_neg = self._run_signed(z, edge_index, -cyclic_vec)

        parity = self.parity_vec.to(dtype=dtype, device=cyclic_vec.device)
        even = tuple((xp + xm * parity) * 0.5 for xp, xm in zip(out_pos, out_neg))
        odd = tuple(
            ((xp - xm * parity) * 0.5)[:, :, 1:] for xp, xm in zip(out_pos, out_neg)
        )

        # Strictly O(3) & inversion-invariant baseline energy (using natural-parity 0e x7)
        x7_0e = even[2][:, :, 0]
        e_manybody = self.energy_mlp(x7_0e).squeeze(-1) + self.atomic_ref(z).squeeze(-1).to(dtype)

        # Short-range pair repulsion smoothly vanishing at cutoff (stabilizes compressed H-H)
        if edge_index.shape[1] > 0:
            dist = (cyclic_vec.square().sum(dim=-1) + 1e-24).sqrt()
            env = radial_envelope(self, dist)
            e_rep = 0.25 * (env * torch.exp(-2.5 * dist)).sum()
        else:
            e_rep = e_manybody.new_zeros(())

        e_base = e_manybody.sum() + e_rep
        return e_base, even, odd
