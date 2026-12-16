"""Linear response of a single neutral, 3-D insulating crystal.

All site tensors are [site, field xyz, displacement xyz]. The bridge internally
uses yzx. Keep this module separate from the trained metallic forward path.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flow_epc import GROUPS, IRREPS, angular_slice
from .graph import DifferentiableCrystalGraph, build_crystal_graph
from .model import PxDEPCModel, _sha256_file, sym_tensor_to_voigt
from . import _polar
from ._polar import *  # noqa: F403  public polar solver API defined by _polar.__all__

__all__ = [
    "cyclic_to_cartesian",
    "axial_skew",
    "cyclic_stf",
    "tensor_sectors",
    "project_born_asr",
    "BornChargeHead",
    "EpsInfHead",
    "atomic_polarizability",
    "relative_frobenius",
    "matrix_log_spd",
    "matrix_log_loss",
    "PxDUniResponseModel",
    "audit_irrep_scales",
    "validate_insulator",
    *_polar.__all__,
]

_LAYOUT = {(ell, parity): (mul, sl) for mul, ell, parity, sl in GROUPS}
_DIM = GROUPS[-1][-1].stop


def cyclic_to_cartesian(v: Tensor) -> Tensor:
    """P_c transpose acting on the last (y,z,x) index."""
    return v[..., [2, 0, 1]]


def axial_skew(v_cyclic: Tensor) -> Tensor:
    """A(v) = -[v]_cross, v = P_c^T v_cyclic. Input must be axial (1e)."""
    x, y, z = cyclic_to_cartesian(v_cyclic).unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([zero, z, -y, -z, zero, x, y, -x, zero], -1).unflatten(-1, (3, 3))


def cyclic_stf(q: Tensor) -> Tensor:
    """Isometry from e3nn 2e (cyclic input) directly to physical xyz STF."""
    a, b, _, d, e = (q / math.sqrt(2)).unbind(-1)
    c = q[..., 2] / math.sqrt(6)
    return torch.stack([e - c, a, d, a, -e - c, b, d, b, 2 * c], -1).unflatten(-1, (3, 3))


def _sym(x):
    return (x + x.mT) * 0.5


def _eye(x):
    return torch.eye(3, device=x.device, dtype=x.dtype)


def tensor_sectors(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Orthogonal 0e, 1e, 2e projections in physical matrix coordinates."""
    trace = x.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * _eye(x)
    return trace, (x - x.mT) * 0.5, _sym(x) - trace


def project_born_asr(born: Tensor, batch: Tensor | None = None) -> Tensor:
    """Subtract the per-crystal mean. Always return FP64, including for FP32 features."""
    if born.ndim != 3 or born.shape[1:] != (3, 3) or not len(born):
        raise ValueError("Expected nonempty [site,3,3] Born charges")
    z = born.double()
    if batch is None:
        return z - z.mean(0)
    if batch.shape != (len(z),):
        raise ValueError("Expected one crystal index per site")
    groups, counts = torch.unique(batch, return_inverse=True, return_counts=True)[1:]
    sums = z.new_zeros((len(counts), 3, 3)).index_add(0, groups, z)
    return z - (sums / counts[:, None, None])[groups]


def _irrep(h, ell, parity, channels):
    n, sl = _LAYOUT[ell, parity]
    if n != channels:
        raise ValueError("Incompatible bridge irrep layout")
    return h[:, sl].reshape(len(h), n, 2 * ell + 1)


def _features(out, z, embedding):
    h, rho, s = out["h_1"], out["coeff"], out["flow_info"]["s_1"]
    n = len(z)
    if h.shape != (n, _DIM) or rho.shape != (n, 3, 49) or s.shape != (n, 64):
        raise ValueError(
            "Expected PxD bridge hidden state, 3 density shells and 64 standardized scalars"
        )
    dtype = embedding.weight.dtype
    h, rho, s = h.to(dtype), rho.to(dtype), s.to(dtype)
    powers = [rho[:, :, angular_slice(ell)].square().mean(-1).asinh() for ell in range(7)]
    inputs = torch.cat([s, embedding(z), rho[:, :, 0].asinh(), *powers], -1)
    q = torch.cat([_irrep(h, 2, 1, 16), rho[:, :, 4:9]], 1)
    return inputs, q, _irrep(h, 1, 1, 20), _irrep(h, 1, -1, 20)


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def _pool(weights, x):
    return (weights.unsqueeze(-1) * x).sum(1)


def _edge_features(graph, cutoff, dtype):
    vec = graph.deformed_geometry()[2].to(dtype)
    r = vec.norm(dim=-1, keepdim=True)
    if (r <= 0).any():
        raise ValueError("Coincident sites in response graph")
    # C2 at cutoff, with zero first and second derivatives at the origin.
    t = (r / cutoff).clamp(max=1)
    envelope = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
    centers = torch.linspace(0, 1, 8, device=r.device, dtype=dtype)
    return vec / r, envelope, torch.exp(-32 * (t - centers).square())


class _GeometryFeatures(nn.Module):
    """Chemistry and local bond moments only. No trunk or charge-density features."""

    def __init__(self, hidden, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.embed = nn.Embedding(100, 16)
        self.message = _mlp(40, hidden, 64 + 20 + 16)
        self.self_scalar = nn.Linear(16, 64)

    def forward(self, graph):
        from e3nn.o3 import spherical_harmonics

        f = self.embed(graph.z)
        i, j = graph.edge_index
        unit, fc, rbf = _edge_features(graph, self.cutoff, f.dtype)
        w = self.message(torch.cat([f[i], f[j], rbf], -1)) * fc
        s, v, q = w.split([64, 20, 16], 1)
        cyclic = unit[:, [1, 2, 0]]
        y2 = spherical_harmonics(2, cyclic, normalize=False, normalization="component")
        norm = 1 + fc.new_zeros((len(f), 1)).index_add(0, i, fc)

        def aggregate(weights, angular):
            msg = weights[..., None] * angular[:, None, :]
            return msg.new_zeros((len(f), *msg.shape[1:])).index_add(0, i, msg) / norm[..., None]

        scalar = self.self_scalar(f) + s.new_zeros((len(f), 64)).index_add(0, i, s) / norm
        polar = aggregate(v, cyclic)
        axial = torch.linalg.cross(polar, polar.roll(1, 1))
        stf = aggregate(q, y2)
        h = f.new_zeros((len(f), _DIM))
        h[:, :64] = scalar
        for key, block in [((1, -1), polar), ((1, 1), axial), ((2, 1), stf)]:
            h[:, _LAYOUT[key][1]] = block.flatten(1)
        return dict(h_1=h, coeff=h.new_zeros((len(f), 3, 49)), flow_info={"s_1": scalar})


class BornChargeHead(nn.Module):
    """On-site 0e+1e+2e, optional polar products and conserving directed bond flux."""

    def __init__(self, hidden=64, *, bond=False, tensor_product=False, cutoff=4.0):
        super().__init__()
        if not 0 < cutoff < math.inf:
            raise ValueError("Expected positive finite cutoff")
        self.cutoff = cutoff
        self.embedding = nn.Embedding(100, 16)
        self.encoder = _mlp(104, hidden, hidden)
        self.gates = nn.Linear(hidden, 1 + 20 + 19)
        self.products = nn.Linear(hidden, 40) if tensor_product else None
        self.bond = _mlp(2 * hidden + 8, hidden, 42) if bond else None

    def _transfer(self, graph, context, polar):
        # For the full directed graph scatter +B_ij/2 and -B_ij/2 once.
        # The reverse image contributes -B_ji/2 at i, giving exactly J_ij.
        i, j = graph.edge_index
        unit, fc, rbf = _edge_features(graph, self.cutoff, context.dtype)
        params = self.bond(torch.cat([context[i], context[j], rbf], -1)) * fc
        a, b, c, d = params.split([1, 1, 20, 20], 1)
        v = cyclic_to_cartesian(_pool(c, polar[i]))
        w = cyclic_to_cartesian(_pool(d, polar[j]))
        r = unit.unsqueeze(-1)
        eye = _eye(context)
        transfer = (
            a[..., None] * eye
            + b[..., None] * (r @ r.mT - eye / 3)
            + r @ v[:, None, :]
            + w[..., None] @ r.mT
        ) * 0.5
        total = context.new_zeros((len(context), 3, 3), dtype=torch.float64)
        return total.index_add(0, i, transfer.double()).index_add(0, j, -transfer.double())

    def forward(self, graph: DifferentiableCrystalGraph, out: dict, *, return_details=False):
        x, q, axial, polar = _features(out, graph.z, self.embedding)
        ctx = self.encoder(x)
        s, v, t = self.gates(ctx).split([1, 20, 19], 1)
        site = s[..., None] * _eye(x) + axial_skew(_pool(v, axial)) + cyclic_stf(_pool(t, q))
        if self.products is not None:
            # The antisymmetric and STF projections of distinct 1o channel dyads.
            p = cyclic_to_cartesian(polar)
            dyads = p.unsqueeze(-1) @ p.roll(1, 1).unsqueeze(-2)
            _, skew, stf = tensor_sectors(dyads)
            g, h = self.products(ctx).chunk(2, -1)
            site = site + (g[..., None, None] * skew + h[..., None, None] * stf).sum(1)
        raw = site.double()
        flux = torch.zeros_like(raw) if self.bond is None else self._transfer(graph, ctx, polar)
        raw = raw + flux
        z = project_born_asr(raw)
        if return_details:
            return dict(
                born=z,
                born_raw=raw,
                born_bond=flux,
                asr_raw=raw.mean(0).abs().amax(),
                asr_sum_raw=raw.sum(0).norm(),
                asr_sum=z.sum(0).norm(),
            )
        return z


def atomic_polarizability(a: Tensor, anisotropy: Tensor, *, alpha_min=1e-6, bound=3.0) -> Tensor:
    """Gaussian polarizability volumes (Å³). The bounded exponent has zero trace."""
    if not (0 <= alpha_min < math.inf and 0 < bound < math.inf):
        raise ValueError("Invalid isotropic floor or anisotropy bound")
    A = tensor_sectors(anisotropy)[2]
    B = A * torch.rsqrt(1 + A.square().sum((-1, -2), keepdim=True) / bound**2)
    return (alpha_min + F.softplus(a))[..., None, None] * torch.matrix_exp(B)


class EpsInfHead(nn.Module):
    """Extensive, positive atomic polarizabilities pooled into an intensive response."""

    def __init__(self, hidden=64, *, alpha_min=1e-6, bound=3.0, gamma_lf=0.0, c_sat=1.0):
        super().__init__()
        if not (0 <= gamma_lf < math.inf and 0 < c_sat < math.inf):
            raise ValueError("Local field correction requires gamma_lf >= 0 and c_sat > 0")
        self.gamma_lf, self.c_sat = gamma_lf, c_sat
        self.alpha_min, self.bound = alpha_min, bound
        self.embedding = nn.Embedding(100, 16)
        self.gates = _mlp(104, hidden, 20)

    def forward(self, graph: DifferentiableCrystalGraph, out: dict, *, return_details=False):
        x, q, _, _ = _features(out, graph.z, self.embedding)
        gates = self.gates(x)
        A = cyclic_stf(_pool(gates[:, 1:], q))
        alpha = atomic_polarizability(
            gates[:, 0].double(), A.double(), alpha_min=self.alpha_min, bound=self.bound
        )
        volume = graph.cell.double().det().abs()
        if not 0 < volume < math.inf:
            raise ValueError("Invalid periodic volume")
        chi = alpha.sum(0) / volume
        eye = _eye(chi)
        if self.gamma_lf:
            lf = torch.linalg.solve(eye + self.c_sat * chi, chi)
            chi = chi + self.gamma_lf * (4 * math.pi / 3) * (chi @ lf)
        eps = eye + 4 * math.pi * _sym(chi)
        return dict(eps_inf=eps, alpha=alpha) if return_details else eps


def _penalty(x, delta):
    if delta is None:
        return torch.linalg.matrix_norm(x, ord="fro")
    if not 0 < delta < math.inf:
        raise ValueError("Robust scale must be positive and finite")
    s = x.square().sum((-1, -2))
    return s / (torch.sqrt(1 + s / delta**2) + 1)


def _spectrum(x):
    vals, u = torch.linalg.eigh(_sym(x))
    if not torch.isfinite(vals).all() or (vals <= 0).any():
        raise ValueError("Expected a finite positive-definite tensor")
    return vals, u


def relative_frobenius(pred: Tensor, target: Tensor, delta=None) -> Tensor:
    """Relative Frobenius norm, or invariant pseudo-Huber penalty at fixed target."""
    with torch.no_grad():
        vals, u = _spectrum(target)
        w = (u * vals.rsqrt().unsqueeze(-2)) @ u.mT
    return _penalty(w @ (pred - target.detach()) @ w, delta)


class _LogSPD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        vals, u = _spectrum(x)
        ctx.save_for_backward(vals, u)
        return (u * vals.log().unsqueeze(-2)) @ u.mT

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        vals, u = ctx.saved_tensors
        a, b = vals.unsqueeze(-1), vals.unsqueeze(-2)
        low = torch.minimum(a, b)
        gap = (a - b).abs()
        divided = low.reciprocal()
        unequal = gap > 0
        divided[unequal] = torch.log1p(gap[unequal] / low[unequal]) / gap[unequal]
        return u @ (divided * (u.mT @ _sym(grad) @ u)) @ u.mT


def matrix_log_spd(x: Tensor) -> Tensor:
    """SPD log with a first-order Fréchet derivative, including exact degeneracy."""
    return _LogSPD.apply(x)


def matrix_log_loss(pred: Tensor, target: Tensor, delta=None) -> Tensor:
    return _penalty(matrix_log_spd(pred) - matrix_log_spd(target.detach()), delta)


def validate_insulator(*, provenance: str, gap_eV=None, min_gap=0.1, insulating=True):
    """Reject inadmissible evidence. A gap alone cannot certify a phase."""
    if not isinstance(provenance, str) or not provenance.strip() or insulating is not True:
        raise ValueError("Abstain: a verified insulating branch and provenance are required")
    if not 0 <= min_gap < math.inf or (gap_eV is not None and not min_gap <= gap_eV < math.inf):
        raise ValueError("Abstain: unresolved or invalid insulating gap")


def audit_irrep_scales(model: PxDEPCModel) -> dict[str, float]:
    """Report maximum variation within each m multiplet, without editing any buffers."""
    results = {}
    for name, buf in model.bridge.named_buffers():
        if name in {"branch.scale", "flow_refiner.scale", "bridge.outscale"}:
            blocks = [buf[sl].reshape(m, 2 * ell + 1) for m, ell, _, sl in GROUPS]
        elif name.endswith("_scale") or name == "bridge.cscale":
            start = int(name.endswith("_odd_scale"))
            blocks = [
                buf[..., ell * ell - start : (ell + 1) ** 2 - start]
                for ell in range(start, math.isqrt(buf.shape[-1] + start))
            ]
        else:
            continue
        if not torch.isfinite(buf).all() or (buf <= 0).any():
            raise ValueError(f"Invalid bridge scale {name}")
        results[name] = max(float((b - b[..., :1]).abs().max()) for b in blocks)
    return results


_CONVENTION = dict(
    version=1,
    irreps=IRREPS,
    bridge_frame="yzx",
    axes="site,field_xyz,displacement_xyz",
    units="eV,angstrom,amu,e,relative permittivity,polarizability in angstrom^3",
    split="Gaussian reciprocal, centered displacements, tin foil, C2 taper",
)


def _code_hashes():
    names = (
        "model.py",
        "backbone.py",
        "flow_epc.py",
        "screening.py",
        "graph.py",
        "epc_functional.py",
        "dielectric.py",
        "_polar.py",
        "_response_residual.py",
    )
    return {name: _sha256_file(Path(__file__).with_name(name)) for name in names}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _state_hash(module):
    digest = hashlib.sha256()
    for k, v in module.state_dict().items():
        digest.update(str((k, v.shape, v.dtype)).encode())
        digest.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _clone_frozen_base(base: PxDEPCModel) -> PxDEPCModel:
    memo: dict[int, object] = {
        id(p): nn.Parameter(p.detach(), requires_grad=False) for p in base.parameters()
    }
    for snapshot in (base._base_eqv3_state, base._base_potcar_ref_state):
        memo[id(snapshot)] = snapshot
    for mod in base.modules():
        if isinstance(mod, torch.jit.ScriptModule):
            tensors = (*mod.parameters(), *mod.buffers())
            dev = tensors[0].device if tensors else None
            cloned_sm = torch.jit.load(io.BytesIO(mod.save_to_buffer()), map_location=dev)
            for p in cloned_sm.parameters():
                p.requires_grad_(False)
            cloned_sm.eval()
            memo[id(mod)] = cloned_sm
        for val in mod.__dict__.values():
            if isinstance(val, torch.jit.ScriptFunction):
                memo[id(val)] = val
    return deepcopy(base, memo).requires_grad_(False).eval()


class PxDUniResponseModel(nn.Module):
    """Frozen PxD-EPC plus a separately serialized response model.

    The constructor keeps the supplied metal model intact. Use from_base_checkpoint
    to establish the base identity for serialization. One graph is one crystal.
    Explicit 'insulator' is the caller's branch assertion for the whole trajectory.
    """

    def __init__(
        self,
        base: PxDEPCModel,
        *,
        variant="onsite",
        tensor_product=False,
        hidden=64,
        gamma_lf=0.0,
        residual=False,
        eta=1.5,
        g_cut=4.5,
        independent_residual=False,
    ):
        super().__init__()
        if variant not in {"onsite", "bond", "geometry", "preflow"}:
            raise ValueError("Unknown response variant")
        if (
            type(hidden) is not int
            or hidden <= 0
            or not 0 < eta < math.inf
            or not 0 < g_cut < math.inf
            or (independent_residual and not residual)
            or any(type(v) is not bool for v in (tensor_product, residual, independent_residual))
        ):
            raise ValueError("Invalid response configuration")
        # Even requires_grad flags can affect CPU kernel selection. Preserve the
        # metal object verbatim, outside the response optimizer and train()/eval().
        # The insulating copy has its own mode flags and buffers. Detached
        # parameters alias read-only weight storage to avoid duplicating EqV3.
        object.__setattr__(self, "metal", base)
        self.base = _clone_frozen_base(base)
        self.scale_audit = audit_irrep_scales(base)
        if any(self.scale_audit.values()):
            raise ValueError(f"Non-equivariant normalization within m multiplets: {self.scale_audit}")
        self.variant = variant
        self.hidden = hidden
        self._eta, self._g_cut = eta, g_cut
        self.independent_residual = independent_residual
        self.base_sha256 = self._base_state = None
        self.metadata = {}
        device = next(base.bridge.parameters()).device
        cutoff = base.config.cutoff
        self.born_head = BornChargeHead(
            hidden, bond=variant == "bond", cutoff=cutoff, tensor_product=tensor_product
        ).to(device, torch.float64)
        self.eps_head = EpsInfHead(hidden, gamma_lf=gamma_lf).to(device, torch.float64)
        self.geometry = (
            _GeometryFeatures(hidden, cutoff).to(device, torch.float64)
            if variant == "geometry"
            else None
        )
        self.residual = None
        if residual:
            self.enable_residual(eta, g_cut)

    @property
    def eta(self):
        return self._eta

    @property
    def g_cut(self):
        return self._g_cut

    def _apply(self, fn, recurse=True):
        # Explicit device moves must cover both views even though only the
        # insulating copy belongs to the response module tree.
        super()._apply(fn, recurse=recurse)
        if recurse:
            self.metal._apply(fn)
        return self

    def train(self, mode=True):
        # Avoid transient training mode in the frozen base (including EqV3).
        if not isinstance(mode, bool):
            raise ValueError("Expected boolean training mode")
        self.training = mode
        for name, module in self.named_children():
            module.train(False if name == "base" else mode)
        return self

    def enable_residual(self, eta=1.5, g_cut=4.5):
        from ._response_residual import HarmonicResidual

        if self.residual is not None or not (0 < eta < math.inf and 0 < g_cut < math.inf):
            raise ValueError("A new range split requires a fresh residual fit with positive eta, g_cut")
        self._eta, self._g_cut = eta, g_cut
        self.residual = (
            HarmonicResidual(cutoff=self.base.config.cutoff)
            .to(next(self.born_head.parameters()).device, torch.float64)
            .train(self.training)
        )

    def _readout(self, graph, out):
        if self.geometry is not None:
            features = self.geometry(graph)
        elif self.variant == "preflow":
            # Recompute the density with the pre-flow state to avoid h_1 leakage.
            info = out["flow_info"]
            h = info["h_0"]
            coeff = self.base.decoder.coefficients(
                h, graph.z, graph.pos, graph.edge_index, graph.deformed_geometry()[3]
            )
            features = dict(h_1=h, coeff=coeff, flow_info={"s_1": info["s_0"]})
        else:
            features = out
        return {
            **self.born_head(graph, features, return_details=True),
            **self.eps_head(graph, features, return_details=True),
        }

    def response(self, graph, *, evidence=None):
        """Stage A. No parameter graph through the base. Live geometry stays live."""
        if evidence is not None:
            validate_insulator(**evidence)
        if graph.cell.requires_grad and not graph.pos.requires_grad:
            graph = replace(graph, pos=graph.pos.clone().requires_grad_(True))
        out = {} if self.geometry is not None else self.base.forward_graph(graph, compute_forces=False)
        return {**out, **self._readout(graph, out)}

    def forward(self, graph, **kwargs):
        return self.forward_graph(graph, **kwargs)

    def forward_graph(
        self,
        graph,
        *,
        regime,
        compute_forces=True,
        compute_stress=False,
        create_graph=False,
        reference=None,
        tensors=None,
        evidence=None,
        **kwargs,
    ):
        """Energy closure with a single final derivative on the insulating branch.

        The harmonic reference has the same cell/order as graph, fixed fractional
        equilibrium coordinates and a consistent unwrapped image per site. An
        optional (Z, eps_inf) pair specifies fixed reference tensors under strain.
        """
        if regime == "metal":
            if reference is not None or tensors is not None or create_graph or evidence is not None:
                raise ValueError("Response-only arguments supplied for the metal route")
            return self.metal.forward_graph(
                graph, compute_forces=compute_forces, compute_stress=compute_stress, **kwargs
            )
        if regime != "insulator":
            raise ValueError("Abstain: specify regime='metal' or 'insulator'")
        if evidence is not None:
            validate_insulator(**evidence)
        if kwargs.keys() - {"probe_tuple"}:
            raise ValueError("Unsupported insulating forward options")
        if (reference is None) != (self.residual is None) or (reference is None and tensors is not None):
            raise ValueError("Stage B requires a fixed reference and a matching residual module")
        needs_grad = compute_forces or compute_stress or create_graph
        with torch.set_grad_enabled(torch.is_grad_enabled() or needs_grad):
            pos = graph.pos
            if (needs_grad or graph.cell.requires_grad) and not pos.requires_grad:
                pos = pos.clone().requires_grad_(True)
            strain = pos.new_zeros((3, 3), requires_grad=True) if compute_stress else None
            p, cell, _, _ = graph.deformed_geometry(pos=pos, strain_raw=strain)
            live = replace(graph, pos=p, cell=cell)
            skip_base = self.independent_residual and self.geometry is not None and not kwargs
            out = {} if skip_base else self.base.forward_graph(live, compute_forces=False, **kwargs)
            out.update(self._readout(live, out))
            if reference is not None:
                if not torch.equal(reference.z, graph.z) or not torch.equal(reference.cell, graph.cell):
                    raise ValueError("Reference and displaced cells must share lattice and atom map")
                # Fixed fractional sites co-deform with the live strained lattice.
                # Express the deformation as a difference so u is exactly zero
                # at equilibrium even when the supplied lattice is skewed.
                anchor = reference.pos.detach()
                lattice = reference.cell.detach()
                frac = torch.linalg.solve(lattice.T, anchor.T).T
                ref = replace(reference, pos=anchor + frac @ (cell - lattice), cell=cell)
                if tensors is None:
                    if self.metadata.get("lr_tensors") == "reference":
                        raise ValueError(
                            "Reference-trained split requires explicit tensors=(born, eps_inf)"
                        )
                    eq = self.response(ref)
                    tensors = eq["born"], eq["eps_inf"]
                z, eps = tensors
                ref64 = ref.to(dtype=torch.float64)
                u = p.double() - ref64.pos
                local = self.residual(ref64, u)
                lr = _polar.long_range_energy(
                    u, ref64.pos, cell.double(), z, eps, eta=self.eta, g_cut=self.g_cut
                )
                retained = out["energy"] if not self.independent_residual else local.new_zeros(())
                out.update(
                    energy_frozen=retained,
                    energy_lr=lr,
                    energy_residual=local,
                    energy=retained + local + lr,
                    born_reference=z,
                    eps_inf_reference=eps,
                )
            if compute_forces or compute_stress:
                targets = [pos] + ([strain] if compute_stress else [])
                higher = create_graph or graph.pos.requires_grad
                grads = torch.autograd.grad(
                    out["energy"], targets, create_graph=higher, retain_graph=higher or self.training
                )
                if compute_forces:
                    out["forces"] = -grads[0]
                if compute_stress:
                    stress = _sym(grads[-1]) / cell.det().abs()
                    out.update(stress_tensor=stress, stress=sym_tensor_to_voigt(stress))
            return out

    def force_constants(self, atoms, *, tensors=None, steps=(0.005, 0.010, 0.015), evidence=None):
        """FP64 insulating force differences at fixed strain, rebuilding edges every call.

        Return every step's raw and projected matrices, residual forces and
        convergence diagnostics. The input ASE structure defines the one
        equilibrium reference for Stage B. Stage A measures only the frozen base.
        """
        self.base._inference_dtype(torch.float64)
        if evidence is not None:
            validate_insulator(**evidence)

        def build(a):
            return build_crystal_graph(
                a, cutoff=self.base.config.cutoff, device=self.base.dev, dtype=torch.float64
            )

        eq = build(atoms)
        reference = eq if self.residual is not None else None

        def endpoint(p):
            a = atoms.copy()
            a.positions[:] = p.detach().cpu().numpy()
            graph = replace(build(a), pos=p.detach())
            return self.forward_graph(
                graph, regime="insulator", reference=reference, tensors=tensors, compute_forces=True
            )["forces"]

        return _polar.force_constants_fd(endpoint, eq.pos, steps=steps)

    @classmethod
    def from_base_checkpoint(
        cls, base_ckpt, *, eqv3_checkpoint=None, eden_yaml_path=None, device="cpu", dtype=None, **config
    ):
        digest = _sha256_file(base_ckpt)
        if not digest:
            raise FileNotFoundError(base_ckpt)
        base = PxDEPCModel.from_checkpoint(
            base_ckpt,
            eqv3_checkpoint=eqv3_checkpoint,
            eden_yaml_path=eden_yaml_path,
            device=device,
            dtype=dtype,
            verify_provenance=True,
            reinit_dead_screening=False,
        )
        model = cls(base.eval(), **config)
        model.base_sha256 = digest
        model._base_state = _state_hash(base)
        model._base_path = Path(base_ckpt).resolve()
        return model

    def _schema(self):
        cfg = dict(
            variant=self.variant,
            hidden=self.hidden,
            gamma_lf=self.eps_head.gamma_lf,
            tensor_product=self.born_head.products is not None,
            residual=self.residual is not None,
            eta=self.eta,
            g_cut=self.g_cut,
            independent_residual=self.independent_residual,
        )
        return dict(
            convention=_CONVENTION,
            config=cfg,
            base_config=asdict(self.base.config),
            base_sha256=self.base_sha256,
            external=dict(self.base._init_provenance),
            base_dtype=str(self.base._inference_dtype()),
            base_state=self._base_state,
            code_sha256=_code_hashes(),
            scale_audit=self.scale_audit,
        )

    def _adapters(self):
        return nn.ModuleDict({k: m for k, m in self.named_children() if k != "base"})

    def save_checkpoint(self, path, metadata=None):
        if not self.base_sha256 or self._base_state != _state_hash(self.base):
            raise ValueError("A frozen base loaded with from_base_checkpoint is required")
        if Path(path).resolve() == self._base_path:
            raise ValueError("Refusing to overwrite the base checkpoint")
        state = self._adapters().state_dict()
        if any(t.dtype != torch.float64 or not torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Expected finite FP64 response weights")
        header = self._schema()
        header["metadata"] = {"split": None, "calibration": None, **self.metadata, **(metadata or {})}
        payload = dict(
            header=header,
            sha256=_digest(header),
            weights=state,
            weights_sha256=_state_hash(self._adapters()),
        )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def from_checkpoint(
        cls, path, base_ckpt, *, eqv3_checkpoint=None, eden_yaml_path=None, device="cpu"
    ):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        header = payload["header"]
        if (
            header["convention"] != _CONVENTION
            or _digest(header) != payload["sha256"]
            or header["base_sha256"] != _sha256_file(base_ckpt)
        ):
            raise ValueError("Incompatible response header or base checkpoint SHA-256")
        dtype = {"torch.float64": torch.float64, "torch.float32": torch.float32}[header["base_dtype"]]
        model = cls.from_base_checkpoint(
            base_ckpt,
            eqv3_checkpoint=eqv3_checkpoint,
            eden_yaml_path=eden_yaml_path,
            device=device,
            dtype=dtype,
            **header["config"],
        )
        model.metadata = header.pop("metadata")
        if model._schema() != header:
            raise ValueError("Response checkpoint dependencies, configuration or code revision changed")
        adapters = model._adapters()
        adapters.load_state_dict(payload["weights"], strict=True)
        if _state_hash(adapters) != payload["weights_sha256"] or any(
            not torch.isfinite(t).all() for t in adapters.state_dict().values()
        ):
            raise ValueError("Invalid response checkpoint weights")
        return model
