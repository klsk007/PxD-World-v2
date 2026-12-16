"""Density-only batching for static cells. Reuse the model's own SCF solver and HVP.

Every cell has its own charge constraint, k_TF, G set and phase factors. Only
the CG step lengths are shared. Production inference uses unbatched PxDSCFModel.
"""
from dataclasses import replace
import math
import torch
from torch.nn import functional as F
from pxd_epc.variational_scf import (
    SCFFunctional, _adjoint, _pcg_solve, _partial_vjp, solve_variational_scf,
)
from pxd_epc.screening import HARTREE_COULOMB_EV_A


def cell_factors(hartree, pos, cell):
    """Precompute Re,Im of the linear map (q,p_xyz) -> structure factors."""
    g, norm, taper, vol = hartree._reciprocal_vectors(cell)
    g = F.pad(g, (0, 0, 0, 1))
    g2 = F.pad(norm.square(), (0, 1))
    num = (4 * math.pi * HARTREE_COULOMB_EV_A / vol) * F.pad(taper, (0, 1), value=1.)
    num = num * torch.exp(-hartree.smearing**2 * g2)
    angle = g @ pos.T
    c, s = angle.cos()[..., None], angle.sin()[..., None]
    re = torch.cat([c, -s * g[:, None]], -1).flatten(1)
    im = torch.cat([-s, -c * g[:, None]], -1).flatten(1)
    return torch.cat([re, im]), num, g2


def response(factors, ktf):
    rows, num, g2 = factors
    weights = num / (g2 + ktf.square())
    return rows.T @ (rows * weights.repeat(2)[:, None])


def neutral(coeff, wq, constraint):
    # Each row is one unit vector supported on just its own cell.
    mono = coeff[..., 0].flatten()
    new = mono - constraint.T @ (constraint @ mono)
    return torch.cat((new.view_as(wq)[..., None], coeff[..., 1:]), -1)


def potentials(matrix, q, p):
    moments = torch.cat((q[:, None], p), 1).flatten()
    fields = (matrix @ moments).view(-1, 4)
    return fields[:, 0], -fields[:, 1:]


class PackedFunctional(SCFFunctional):
    """Use the kernel and cosine slots for S^T K S and the charge constraints."""
    def project(self, x):
        return neutral(x, self.wq, self.cosine)

    def _reciprocal(self, x):
        return _adjoint(*potentials(self.kernel, *self.moments(x)), self.wq, self.wp)

    def reciprocal_energy(self, x):
        return 0.5 * (x * self._reciprocal(x)).sum()


class DensityRoot(torch.autograd.Function):
    """First derivative only, using the same Sternheimer adjoint as PxDSCFModel."""
    @staticmethod
    def forward(ctx, config, root, *args):
        ctx.config = config
        ctx.save_for_backward(root, *args)
        return root

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, *args = ctx.saved_tensors
        adj = _pcg_solve(PackedFunctional(*args), x, grad, ctx.config)
        partials = _partial_vjp(lambda *xs: PackedFunctional(*xs).gradient(x), args, -adj)
        return None, None, *partials


def packed_forward(model, samples):
    sizes = [len(s.z) for s in samples]
    dev = samples[0].z.device
    z = torch.cat([s.z for s in samples])
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    edge = torch.cat([s.edge + offset for s, offset in zip(samples, offsets)], 1)
    vec = torch.cat([s.vec for s in samples])
    pos = torch.cat([s.pos for s in samples])
    features = [torch.cat(xs).float() for xs in zip(*(s.features for s in samples))]
    basis = model.decoder
    wq, wp = basis.moment_weights(z, pos.dtype)
    lengths = torch.tensor(sizes, device=dev)
    ids = torch.arange(len(samples), device=dev).repeat_interleave(lengths, output_size=len(z))
    rows = torch.arange(len(samples), device=dev)[:, None] == ids
    charge_rows = (rows[..., None] * wq).flatten(1)
    constraint = F.normalize(charge_rows, dim=-1)
    average = rows.to(pos) / lengths[:, None]
    flow = model.bridge.flow_refiner
    hartree = flow.hartree

    def screening(h, std, z, pos_def, cell_def, physical_basis, *, disabled=False):
        assert not disabled and physical_basis is basis
        # P_cells P_global = P_cells since the global normal belongs to
        # the span of the per-cell normals.
        trial = neutral(flow.trial_coefficients(h, std, z, basis), wq, constraint)
        q, p = basis.exact_multipole_moments(trial, z)
        ktf = F.softplus(hartree.ktf_mlp(average @ std)).flatten() + 1e-3
        mat = torch.block_diag(*(response(s.factors, k) for s, k in zip(samples, ktf.unbind())))
        phi, field = potentials(mat, q, p)
        cq, cp = hartree.isolated_self_coefficients(ktf[:, None]) if len(samples) == 1 else (
            torch.stack(v) for v in zip(*(hartree.isolated_self_coefficients(k) for k in ktf.unbind()))
        )
        phi = phi - cq.reshape(-1)[ids] * q
        field = field + cp.reshape(-1)[ids, None] * p
        return dict(coeff=trial, phi=phi, field_cart=field, field_cyclic=field[:, [1, 2, 0]],
                    k_tf=ktf, matrix=mat)

    # A training-only adapter scoped to this instance and synchronous forward.
    # No changes to model state, checkpoint keys or inference code.
    flow._screening = screening
    try:
        h, info = model.bridge(*features, z, pos, samples[0].cell, edge, vec, physical_basis=basis)
    finally:
        del flow._screening
    scr = info["screening"]
    # Build exactly the local terms once on the disconnected graph, then
    # add the screened linear and reciprocal quadratic terms per cell.
    local = model.scf_layer.functional(h, info["s_1"], z, edge, vec, pos, samples[0].cell,
                                       scr, hartree, disable_screening=True)
    drive = local.drive - _adjoint(scr["phi"], scr["field_cart"], wq, wp)
    f = local._replace(drive=neutral(drive, wq, constraint), kernel=scr["matrix"], cosine=constraint)
    # Double precision in the solve prevents rounding at small absolute
    # residuals. Tighten the global criterion to bound each cell's RMS.
    f = PackedFunctional(*(x.double() if x.is_floating_point() else x for x in f))
    f = f._replace(cosine=F.normalize(f.cosine, dim=-1))
    f = f._replace(drive=f.project(f.drive))
    cfg = model.scf_layer.config
    tol = (cfg.scf_tol or 1e-7) * math.sqrt(min(sizes) / len(z))
    solve_cfg = replace(cfg, scf_tol=tol, pcg_tol=1e-7)
    root, diag = solve_variational_scf(f, solve_cfg)
    if not diag["scf_converged"]:
        raise RuntimeError(f"Unconverged {[s.name for s in samples]} {diag}")
    with torch.no_grad():
        residual = (average.double() @ f.gradient(root).square().mean((1, 2))).sqrt()
    if model.training:
        root = DensityRoot.apply(solve_cfg, root, *f)
    trial = scr["coeff"]
    reg = h.new_zeros(len(samples))
    if info["velocities"]:
        disp = ((h - info["h_0"]) / info["scale"]).detach()
        for v in info["velocities"]:
            vn = v / info["scale"]
            reg += average @ (0.05 * (vn - disp).square() + 1e-3 * vn.square()).mean(1)
        reg = reg / len(info["velocities"])
    return trial + root.float(), trial, reg, residual, diag["scf_iters"], scr["k_tf"]
