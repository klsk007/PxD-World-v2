"""PxD-SADL identities, cubic derivatives, O(3) symmetry and force-only training."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import sys
from unittest.mock import patch

from ase import Atoms
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxd_epc import (
    PxDEPCConfig,
    PxDEPCModel,
    SusceptibilitySADLLoss,
    build_crystal_graph,
    extract_invariant_electronic_features,
    extract_polar_susceptibility_features,
    representation_diagnostics,
    sadl_excitation,
    sadl_regularizer_readout,
    sadl_supply_loss,
    sadl_transmission,
)
from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample


@pytest.fixture(scope="module", autouse=True)
def _small_matrix_threads():
    # Parallel launch overhead dominates the small Cholesky and Hessian tests.
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("n,dh,dz", [(13, 5, 3), (5, 7, 8)])
def test_sadl_proposition_one(n, dh, dz, center):
    # Exercise both choices of the smaller Gram matrix in each functional.
    gen = torch.Generator().manual_seed(531)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    h = draw(n, dh).requires_grad_()
    z = draw(n, dz).requires_grad_()
    h2 = -1.75 * h @ torch.linalg.qr(draw(dh, dh)).Q
    z2 = 0.3 * z @ torch.linalg.qr(draw(dz, dz)).Q
    exc = sadl_excitation(h, center=center)
    tr = sadl_transmission(h, z, center=center, detach_target=False)
    assert 0 < exc <= 1 and 0 < tr <= 1
    assert abs(exc - sadl_excitation(h2, center=center)) < 1e-11
    assert abs(tr - sadl_transmission(h2, z2, center=center)) < 1e-11
    (de,) = torch.autograd.grad(exc, h)
    dt, dz_tr = torch.autograd.grad(tr, (h, z))
    for x, g in [(h, de), (h, dt), (z, dz_tr)]:
        assert abs((x * g).sum()) < 1e-11


def test_sadl_spectral_equalization_and_exact_null_space():
    # Mix the four channels so the null mode is a linear combination of all of them.
    q = (
        torch.tensor(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float64
        )
        / 2
    )
    x = q * q.new_tensor([4.0, 1.0, 0.25, 0.0])[:, None]
    h = torch.cat([x, -x]).requires_grad_()
    (g,) = torch.autograd.grad(sadl_excitation(h), h)
    assert torch.count_nonzero(h @ q[-1]) == 0
    assert (g @ q[-1]).abs().max() < 1e-11
    # d log(nu_i) / dt under gradient ascent, in the known eigenbasis of H.T H.
    y, dy = h @ q[:3].T, g @ q[:3].T
    rates = 2 * (y * dy).sum(0) / y.square().sum(0)
    assert rates[0] < rates[1] < rates[2]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sadl_isotropic_maximum_retains_curvature(dtype):
    h = torch.eye(7, dtype=dtype, requires_grad=True)
    score = sadl_excitation(h, center=False)
    assert 0.999999 <= score <= 1
    (g,) = torch.autograd.grad(score, h, create_graph=True)
    (row,) = torch.autograd.grad(g[0, 0], h)
    assert row[0, 0] < 0
    if dtype == torch.float64:
        delta = torch.zeros_like(h)
        delta[0, 0] = 1e-5
        diff = sadl_excitation(h + delta, center=False) - sadl_excitation(h - delta, center=False)
        (fd,) = torch.autograd.grad(diff / 2e-5, h)
        torch.testing.assert_close(row, fd, rtol=0, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sadl_zero_diagnostic_derivatives_and_near_collapse(dtype):
    zero = torch.zeros((5, 3), dtype=dtype, requires_grad=True)
    diag = representation_diagnostics(zero)
    (grad,) = torch.autograd.grad(sum(diag.values()), zero, create_graph=True)
    (second,) = torch.autograd.grad(grad.sum(), zero)
    assert torch.isfinite(grad).all() and torch.isfinite(second).all()
    module = SusceptibilitySADLLoss()
    gen = torch.Generator().manual_seed(53)
    x = torch.randn(12, 25, dtype=dtype, generator=gen)
    z = torch.randn(12, 2, dtype=dtype, generator=gen)
    for amplitude in (0.0, 1e-12, 1e-7, 1e-4, 1e-3, 1.0):
        h = (amplitude * x).requires_grad_()
        loss, _ = module(h, z, center=False)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(h.grad).all()
        if not amplitude:
            assert torch.count_nonzero(h.grad) == 0


def test_sadl_half_return_cast_at_extreme_deficit():
    gen = torch.Generator().manual_seed(53)
    h = (1e-6 * torch.randn(12, 25, generator=gen)).half().requires_grad_()
    z = torch.randn(12, 2, generator=gen)
    full = h.detach().float().requires_grad_()
    module = SusceptibilitySADLLoss()
    for value in (h, full):
        loss, _ = module(value, z, center=False)
        loss.backward()
    limit = torch.finfo(h.dtype).max
    assert full.grad.abs().max() > limit
    assert torch.equal(h.grad, full.grad.clamp(-limit, limit).half())
    assert torch.isfinite(h.grad).all()
    # A zero score as an independent half-precision input has a large
    # derivative even though the gradient of an exactly zero H vanishes.
    k = torch.zeros((), dtype=h.dtype, requires_grad=True)
    loss, _ = sadl_supply_loss(k, k.detach(), k.new_tensor(0.5))
    loss.backward()
    assert k.grad == -limit


@pytest.mark.parametrize("transmission", [False, True])
def test_sadl_cubic_gradient_and_hessian(transmission, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Spectral decomposition in a differentiable SADL score")

    for name in ("eigh", "eigvalsh", "svd", "svdvals"):
        monkeypatch.setattr(torch.linalg, name, forbidden)
    axis = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    cube = torch.cartesian_prod(axis, axis, axis)
    # The signs (x,y,z) and products (xz,yx,zy) are orthogonal over the cube.
    # Cov(H)=I and Cov(Z)=Cov(H,Z)=I/2, so K itself is triply degenerate.
    h = cube + 0.5
    z = 0.5 * (cube + cube * cube.roll(1, dims=1))
    x = (torch.stack([h, z]) if transmission else h).requires_grad_()

    def score(a):
        return sadl_transmission(*a, detach_target=False) if transmission else sadl_excitation(a)

    (g,) = torch.autograd.grad(score(x), x, create_graph=True)
    assert g.norm() > 1e-3
    step = 1e-5
    first_errors, second_errors = [], []
    for component, basis in zip(g.flatten(), torch.eye(x.numel(), dtype=x.dtype)):
        # Every coordinate of the gradient and every row of the full Hessian.
        (row,) = torch.autograd.grad(component, x, retain_graph=True)
        delta = step * basis.reshape_as(x)
        plus, minus = score(x + delta), score(x - delta)
        fd_first = (plus - minus) / (2 * step)
        (fd_row,) = torch.autograd.grad(fd_first, x)
        first_errors.append((component.detach() - fd_first.detach()).abs())
        second_errors.append((row - fd_row).abs().max())
    assert torch.stack(first_errors).max() < 1e-7
    assert torch.stack(second_errors).max() < 1e-7


@pytest.mark.parametrize("a,b", [(0.125, 0.25), (0.125, 2.0), (2.0, 0.25), (2.0, 3.0)])
def test_sadl_active_and_inactive_floors(a, b):
    # Independent scalar formula for one channel with exactly zero mean.
    eps, rho, gamma = 0.125, 0.25, 5.0
    scales = torch.tensor([a, b], dtype=torch.float64, requires_grad=True)
    h, z = scales[:, None, None] * scales.new_tensor([[1.0], [-1.0]])
    variance = scales.square()
    floor = variance.clamp_min(eps)
    expected_exc = torch.log1p(gamma * variance[0] / floor[0]) / math.log1p(gamma)
    corr2 = (variance / (variance + rho * floor)).prod()
    expected_tr = torch.log1p(gamma * corr2) / math.log1p(gamma)
    exc = sadl_excitation(h, gamma=gamma, eps=eps)
    tr = sadl_transmission(h, z, gamma=gamma, rho=rho, eps=eps, detach_target=False)
    for actual, expected in [(exc, expected_exc), (tr, expected_tr)]:
        diff = actual - expected
        assert abs(diff) < 1e-12
        (grad,) = torch.autograd.grad(diff, scales, retain_graph=True)
        assert grad.abs().max() < 1e-11


@pytest.mark.parametrize("n,d,center", [(0, 2, False), (3, 0, True), (1, 4, True), (1, 4, False)])
def test_sadl_small_representations(n, d, center):
    h = torch.ones(n, d, dtype=torch.float64, requires_grad=True)
    z = torch.ones(n, 1, dtype=h.dtype, requires_grad=True)
    exc = sadl_excitation(h, center=center)
    tr = sadl_transmission(h, z, center=center)
    if n == 1 and not center:
        assert abs(exc - 1) < 1e-12 and 0.99 < tr < 1
    else:
        assert exc == tr == 0
    (exc + tr).backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert z.grad is None
    assert all(torch.isfinite(v) for v in representation_diagnostics(h, center=center).values())
    assert sadl_transmission(z, h[:, :0], center=False) == 0


@pytest.mark.parametrize("center", [True, False])
def test_sadl_zero_covariance(center):
    x = torch.eye(3, dtype=torch.float64)
    # 0.1 repeated three times can leave nonzero roundoff after naive centering.
    zero = torch.full_like(x, 0.1 if center else 0.0)
    diag = representation_diagnostics(zero, center=center)
    assert diag["erank"] == diag["f_var"] == 0
    assert all(torch.isfinite(v) for v in diag.values())
    for a, b in [(zero, x), (x, zero), (zero, zero)]:
        h, z = a.clone().requires_grad_(), b.clone().requires_grad_()
        exc = sadl_excitation(h, center=center)
        tr = sadl_transmission(h, z, center=center, detach_target=False)
        assert tr == 0
        if a is zero:
            assert exc == 0
        loss, _ = sadl_supply_loss(exc, tr, x.new_tensor(0.5))
        assert torch.isfinite(loss)
        grads = torch.autograd.grad(loss, (h, z), create_graph=True)
        assert all(torch.count_nonzero(g) == 0 for g in grads)
        hvp = torch.autograd.grad(sum((g * x).sum() for g in grads), (h, z))
        assert all(torch.isfinite(v).all() for v in hvp)


def test_sadl_diagnostics_and_readout():
    h = torch.eye(2, dtype=torch.float64).repeat(2, 1).requires_grad_()
    diag = representation_diagnostics(h)
    assert diag["f_var"] == 0.5
    assert abs(diag["mean_norm"] - math.sqrt(0.5)) < 1e-12
    assert abs(diag["offdiag_cos"] - 1 / 3) < 1e-12
    assert diag["erank"] == 1 and not diag["erank"].requires_grad
    assert abs(representation_diagnostics(h, center=False)["erank"] - 2) < 1e-12
    unequal = h * h.new_tensor([2.0, 1.0])
    entropy = -0.8 * math.log(0.8) - 0.2 * math.log(0.2)
    assert (
        abs(representation_diagnostics(unequal, center=False)["erank"] - math.exp(entropy)) < 1e-12
    )
    d = h.new_tensor([-1.0, 0.0, 1.0, 3.0])
    assert torch.equal(sadl_regularizer_readout(d, 2.0), h.new_tensor([1.0, 1.0, 0.5, 0.0]))
    assert torch.isfinite(sadl_regularizer_readout(d, h.new_tensor(0.0))).all()


@pytest.mark.parametrize("q", [0.1, 0.3, 0.9])
def test_sadl_detached_demand_and_warm_start(q):
    exc, tr, demand = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (0.6, 0.3, q)
    ]
    loss, metrics = sadl_supply_loss(exc, tr, demand)
    assert metrics["k"] == 0.3 and metrics["q"] == q
    loss.backward()
    assert demand.grad is None and exc.grad == 0
    if q <= 0.3:
        assert loss == 0 and tr.grad == 0
    else:
        assert abs(loss - math.log((q + 1e-6) / (0.3 + 1e-6)) ** 2) < 1e-12
        assert tr.grad < 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_sadl_autocast_precision(dtype):
    h = torch.arange(12, dtype=dtype).reshape(4, 3).requires_grad_()
    z = torch.eye(4, 2, dtype=dtype)
    work = torch.float64 if dtype == torch.float64 else torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        exc, tr = sadl_excitation(h), sadl_transmission(h, z)
        loss, _ = sadl_supply_loss(exc, tr, h.new_tensor(0.9))
        diag = representation_diagnostics(h)
    assert all(v.dtype == work for v in (exc, tr, loss, *diag.values()))
    assert exc == sadl_excitation(h.to(work))
    assert tr == sadl_transmission(h.to(work), z.to(work))
    loss.backward()
    assert torch.isfinite(h.grad).all()


def _polar_frame(n):
    return {
        "h_1": torch.zeros((n, 842), dtype=torch.float64),
        "coeff": torch.zeros((n, 3, 49), dtype=torch.float64),
        "dipoles_cart": torch.zeros((n, 3), dtype=torch.float64),
        "field_cart": torch.zeros((n, 3), dtype=torch.float64),
    }


def test_polar_axes_normalization_and_force_endpoint():
    # Every channel has distinct Cartesian components. This catches both an
    # incorrect inverse cycle and a second cycle applied to physical vectors.
    xyz = torch.arange(1, 151, dtype=torch.float64).reshape(2, 25, 3)
    cyclic = xyz.roll(-1, dims=-1)
    ref = _polar_frame(2)
    out = _polar_frame(2)
    out["h_1"][:, 128:188] = cyclic[:, :20].flatten(1)
    out["coeff"][:, :, 1:4] = cyclic[:, 20:23]
    out["dipoles_cart"] = xyz[:, 23]
    out["field_cart"] = xyz[:, 24]
    for name in ref:
        ref[name].fill_(3).requires_grad_()
        out[name] = (out[name] + 3).requires_grad_()
    u = xyz.new_tensor([[3, -4, 0], [0, 0, 5]])
    h, z = extract_polar_susceptibility_features(out, ref, u)
    torch.testing.assert_close(h, xyz.transpose(1, 2).reshape(6, 25) / 5)
    torch.testing.assert_close(z, u.reshape(6, 1) / 5)
    h.sum().backward()
    for name in ref:
        assert out[name].grad.abs().sum() > 0
        assert torch.equal(ref[name].grad, -out[name].grad)

    out.update(forces=2 * u, energy_base=u.new_tensor(1))
    ref.update(forces=-u, energy_base=u.new_tensor(0))
    for target, expected in [(None, 3 * u), (-7 * u, -7 * u)]:
        _, z = extract_polar_susceptibility_features(out, ref, u, delta_forces=target)
        torch.testing.assert_close(z, torch.stack((u, expected), dim=-1).reshape(6, 2) / 5)


def test_polar_floor_precedes_sqrt_at_zero_displacement():
    ref, out = _polar_frame(2), _polar_frame(2)
    out["dipoles_cart"].fill_(1).requires_grad_()
    for amplitude in [0.0, 1e-5]:
        u = torch.full((2, 3), amplitude, dtype=torch.float64, requires_grad=True)
        h, z = extract_polar_susceptibility_features(out, ref, u, u_floor=1e-3)
        torch.testing.assert_close(h[:, 23], u.new_full((6,), 1000.0))
        torch.testing.assert_close(z, u.reshape(6, 1) * 1000)
        # An incorrectly clamped sqrt gives 0 * inf at u = 0.
        du, dp = torch.autograd.grad(h.sum() + z.sum(), (u, out["dipoles_cart"]))
        torch.testing.assert_close(du, torch.full_like(u, 1000))
        torch.testing.assert_close(dp, torch.full_like(u, 1000))


def test_gamma_uniform_polarization_preserved():
    ref, out = _polar_frame(4), _polar_frame(4)
    # Uniform site polarization along [111] from an optical H3S displacement.
    p = out["dipoles_cart"].fill_(0.01)
    u = p.clone()
    u[0] *= -3 / 32
    h, z = extract_polar_susceptibility_features(out, ref, u)
    assert h[:, 23].reshape(4, 3).sum(0).norm() > 0
    assert sadl_excitation(h, center=True).abs() < 1e-13
    assert sadl_excitation(h, center=False) > 0.1
    assert sadl_transmission(h, z, center=False) > 0.5


def test_sadl_full_o3_and_permutation_equivariance():
    # Construct the Clebsch-Gordan coefficients in FP64 from the outset.
    cfg = PxDEPCConfig(width=8, cutoff=2.5, flow_steps=1, flow_channels=6, flow_solver="euler")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(171)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            model = PxDEPCModel(cfg).double().train()
        finally:
            torch.set_default_dtype(previous)
        flow = model.bridge.flow_refiner
        for layer in (
            flow.hartree.q_proj,
            flow.hartree.p_proj,
            *flow.out_proj.values(),
            model.epc_head.onsite_out,
            model.epc_head.bond_out,
        ):
            layer.weight.normal_(std=0.04)

    ref = Atoms(
        "SH3",
        positions=[[0, 0, 0], [1.4, 0.1, 0], [0, 1.5, 0.2], [0.1, 0, 1.6]],
        cell=[3.05, 3.1, 3.2],
        pbc=True,
    )
    displaced = ref.copy()
    displaced.positions[1] += [0.05, -0.04, 0.02]
    # Exercise both differentiable branches of the minimum. Stronger
    # whitening regularization makes transmission limiting for the polar pair.
    scalar_loss = SusceptibilitySADLLoss(demand=0.9)
    polar_loss = SusceptibilitySADLLoss(demand=0.9, ridge=3.0)

    def evaluate(q, order):
        def run(atoms):
            rotated = atoms[order]
            rotated.set_cell(rotated.cell.array @ q.numpy().T)
            rotated.set_positions(rotated.positions @ q.numpy().T)
            graph = build_crystal_graph(rotated, cutoff=cfg.cutoff, dtype=torch.float64)
            graph.pos.requires_grad_(True)
            return model.forward_graph(graph, compute_forces=True), graph.pos

        out, pos = run(displaced)
        initial, pos0 = run(ref)
        inv = extract_invariant_electronic_features(out)
        mono, powers = model.epc_head._multipole_invariants(out["coeff"])
        expected = torch.cat((out["flow_info"]["s_1"], mono, powers, out["charges"][:, None]), 1)
        assert inv.shape == (4, 89)
        torch.testing.assert_close(inv, expected, rtol=0, atol=1e-14)
        h, z = extract_polar_susceptibility_features(out, initial, pos - pos0)
        assert h.shape == (12, 25) and z.shape == (12, 2)
        scalar, sm = scalar_loss(inv, out["forces"].square().sum(-1, keepdim=True), center=True)
        polar, pm = polar_loss(h, z, center=False)
        assert scalar > 0 and polar > 0
        assert sm["k_exc"] < sm["k_tr"] and pm["k_tr"] < pm["k_exc"]
        scores = torch.tensor(
            [m[k] for m in (sm, pm) for k in ("k_exc", "k_tr", "q")], dtype=torch.float64
        )
        model.zero_grad(set_to_none=True)
        h.retain_grad()
        (scalar + polar).backward()
        gradients = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        assert gradients.norm() > 1e-6 and h.grad.norm() > 1e-6
        vectors = torch.cat((h.detach(), z.detach(), h.grad, pos.grad.reshape(-1, 1)), dim=1)
        return (
            inv.detach(),
            vectors.reshape(4, 3, -1),
            scores,
            torch.stack((scalar, polar)).detach(),
            gradients,
        )

    eye = torch.eye(3, dtype=torch.float64)
    rotation = eye.new_tensor([[-10, 2, 11], [10, -5, 10], [5, 14, 2]]) / 15
    order = [0, 1, 2, 3]
    inv, vectors, scores, losses, grads = evaluate(eye, order)
    for q, perm in [(rotation, order), (-rotation, order), (-eye, order), (eye, [2, 0, 3, 1])]:
        it, vt, st, lt, gt = evaluate(q, perm)
        torch.testing.assert_close(it, inv[perm], rtol=0, atol=1e-11)
        torch.testing.assert_close(vt, q @ vectors[perm], rtol=0, atol=1e-11)
        torch.testing.assert_close(st, scores, rtol=0, atol=1e-11)
        torch.testing.assert_close(lt, losses, rtol=0, atol=1e-11)
        torch.testing.assert_close(gt, grads, rtol=0, atol=1e-10)


@pytest.mark.parametrize("center", [True, False])
def test_sadl_adaptive_capacity_and_calibration(center):
    gen = torch.Generator().manual_seed(27)
    h = torch.randn(16, 5, generator=gen, dtype=torch.float64, requires_grad=True)
    z = torch.randn(16, 2, generator=gen, dtype=h.dtype, requires_grad=True)
    module = SusceptibilitySADLLoss()
    reg = sadl_regularizer_readout(h.new_tensor(0.75), 1.0)
    _, stats = module(h, z, q_reg=reg, center=center)
    exc_z = sadl_excitation(z.detach(), center=center)
    assert abs(stats["q"] - ((reg + 1e-6) * (exc_z + 1e-6)).sqrt()) < 1e-12
    # Two proportional endpoints span only one direction.
    redundant = z[:, :1].expand(-1, 2)
    _, rank_one = module(h, redundant, center=center)
    assert 0 < rank_one["q"] <= 0.5
    assert module(h, z * 0, center=center)[1]["q"] == 0
    before, stats = module(h, z, center=center)
    assert before > 0
    assert module.calibrate(h, z, center=center) == stats["k"]
    loss, calibrated = module(h, z, center=center)
    assert loss == 0 and calibrated["q"] == stats["k"]
    loss.backward()
    assert torch.count_nonzero(h.grad) == 0 and z.grad is None
    # A second, weaker representation still incurs the frozen demand.
    smaller = (h.detach() * 1e-5).requires_grad_()
    penalty, weak = module(smaller, z, center=center)
    assert penalty > 0 and weak["q"] == calibrated["q"]
    penalty.backward()
    assert torch.isfinite(smaller.grad).all() and smaller.grad.norm() > 0
    assert z.grad is None


def test_sadl_invariant_window_is_bounded_detached_and_live():
    gen = torch.Generator().manual_seed(81)
    module = SusceptibilitySADLLoss(demand=0.95, buffer_frames=3)
    h = [
        torch.randn(4, 7, dtype=torch.float64, generator=gen, requires_grad=True) for _ in range(5)
    ]
    z = [torch.randn(4, 1, dtype=torch.float64, generator=gen, requires_grad=True) for _ in h]
    for i in range(4):
        module.invariant(h[i], z[i])
    assert len(module.history) == 3
    assert all(not t.requires_grad for pair in module.history for t in pair)
    loss, summary = module.invariant(h[4], z[4])
    expected, stats = module(torch.cat(h[1:]), torch.cat(z[1:]))
    assert loss == expected and summary == stats
    loss.backward()
    assert h[-1].grad.norm() > 0
    assert all(x.grad is None for x in h[:-1] + z)
    assert torch.equal(module.history[0][0], h[2])
    assert not module.state_dict()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(gamma=0),
        dict(ridge=-1),
        dict(eps=0),
        dict(buffer_frames=-1),
        dict(demand=0),
        dict(demand=1),
        dict(demand=float("nan")),
    ],
)
def test_sadl_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        SusceptibilitySADLLoss(**kwargs)


@pytest.fixture
def tiny_hydride():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        model = PxDEPCModel(PxDEPCConfig(width=8, flow_steps=0, cutoff=2.2)).double()
    eq = Atoms(
        "SH3",
        cell=[3.05, 3.1, 3.2],
        pbc=True,
        positions=[[0, 0, 0], [1.4, 0.1, 0], [0, 1.5, 0.2], [0.1, 0, 1.6]],
    )
    ph = eq.copy()
    ph.positions[2] += [0.04, -0.01, 0.03] + eq.cell.array[1]
    f = np.arange(12).reshape(4, 3) * 0.013
    samples = [
        HydrideSample("eq", eq, forces=f),
        HydrideSample("ph", ph, forces=f[::-1].copy(), ref_id="eq"),
        HydrideSample("val", ph.copy(), forces=None, ref_id="eq", split="val"),
        HydrideSample("test", eq.copy(), forces=f, split="test"),
    ]
    return model, samples


def test_sadl_disabled_identity_rng_and_checkpoint(tiny_hydride, tmp_path):
    model, samples = tiny_hydride
    samples[1].deform_density = np.linspace(-0.2, 0.2, 64).reshape(4, 4, 4)
    base = EPCTrainConfig(probes_per_step=12, delta_force_weight=0.0)
    assert base.sadl_weight == 0.0
    explicit = EPCTrainConfig(
        probes_per_step=12,
        delta_force_weight=0.0,
        sadl_weight=0.0,
        sadl_demand=0.95,
        sadl_buffer_frames=2,
    )
    torch_state = torch.get_rng_state()
    results = []
    with patch.object(AsymmetricEPCTrainer, "_make_sadl", side_effect=AssertionError):
        for cfg in (base, explicit):
            trainer = AsymmetricEPCTrainer(deepcopy(model), samples, cfg, dtype=torch.float64)
            assert trainer.sadl is None
            with patch.object(
                trainer.model, "forward_graph", wraps=trainer.model.forward_graph
            ) as run:
                metrics = trainer.step_sample("ph")
                assert run.call_count == 1
            assert not any(key.startswith("sadl") for key in metrics)
            assert torch.equal(torch_state, torch.get_rng_state())
            assert (
                trainer.shuffle_rng.bit_generator.state
                == np.random.default_rng(cfg.seed).bit_generator.state
            )
            results.append((metrics, trainer.probe_rng.bit_generator.state, trainer.model))
    assert results[0][:2] == results[1][:2]
    left, right = (r[-1] for r in results)
    for a, b in zip(left.parameters(), right.parameters()):
        assert torch.equal(a, b)
        assert b.grad is None if a.grad is None else torch.equal(a.grad, b.grad)
    path = tmp_path / "student.pt"
    right.save_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    assert not any("sadl" in key for key in (*payload, *payload["config"]))
    loaded = PxDEPCModel.from_checkpoint(path)
    restored = loaded.state_dict()
    for key, value in left.state_dict().items():
        assert torch.equal(restored[key], value)


def test_sadl_paired_mic_unpaired_and_split_isolation(tiny_hydride):
    model, samples = tiny_hydride
    cfg = EPCTrainConfig(sadl_weight=0.02, delta_force_weight=0.0, sadl_buffer_frames=2)
    trainer = AsymmetricEPCTrainer(model, samples, cfg, dtype=torch.float64)
    rngs = (trainer.probe_rng, trainer.shuffle_rng)
    states = [r.bit_generator.state for r in rngs]
    with patch.object(model, "forward_graph", wraps=model.forward_graph) as run:
        _, first = trainer.compute_sample_loss("eq")
        assert run.call_count == 1 and "sadl_polar_q" not in first
        loss, metrics = trainer.compute_sample_loss("ph")
        assert run.call_count == 3
        assert not run.call_args.kwargs["compute_forces"]  # use DFT force differences
    assert {"sadl_loss", "sadl_k_exc", "sadl_k_tr", "sadl_q"} <= metrics.keys()
    assert metrics["sadl_loss"] > 0 and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    history = list(trainer.sadl.history)
    assert len(history) == 2
    for raw, (_, z) in zip(samples, history):
        torch.testing.assert_close(z, torch.tensor(raw.forces).norm(dim=1, keepdim=True))
    # Rebuild the physical pair without the full lattice-vector offset.
    model.eval()
    outs = [
        model.forward_graph(trainer.prepared[sid].graph, compute_forces=False)
        for sid in ("eq", "ph")
    ]
    u = torch.zeros(4, 3, dtype=torch.float64)
    u[2] = u.new_tensor([0.04, -0.01, 0.03])
    df = torch.tensor(samples[1].forces - samples[0].forces)
    pair = extract_polar_susceptibility_features(outs[1], outs[0], u, delta_forces=df)
    _, expected = trainer.sadl(*pair, center=False)
    for key in ("k_exc", "k_tr", "q"):
        assert abs(metrics[f"sadl_polar_{key}"] - expected[key]) < 1e-11

    model.train()
    model.decoder.eval()
    modes = [m.training for m in model.modules()]
    for split in ("train", "val", "test"):
        diag = trainer.diagnose_supply_demand(split)
        for name, stats in diag.items():
            if split == "test" and name == "polar":
                assert not stats
                continue
            assert {"f_var", "erank", "k_exc", "k_tr", "q"} <= stats.keys()
            assert all(math.isfinite(v) for v in stats.values())
    assert [m.training for m in model.modules()] == modes
    assert [r.bit_generator.state for r in rngs] == states
    assert all(a is b for a, b in zip(history, trainer.sadl.history))
    with pytest.raises(ValueError, match="split"):
        trainer.diagnose_supply_demand("unknown")


def test_force_only_sadl_repairs_polar_collapse():
    """Compare equal-budget force fits on an unseen optical perturbation."""
    rng = np.random.default_rng(128)
    eq = Atoms(
        "SH3",
        cell=[3.1, 3.0, 3.15],
        pbc=True,
        scaled_positions=[[0, 0, 0], [0.52, 0.03, 0], [0, 0.48, 0.02], [0.01, 0, 0.53]],
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(15)
        config = PxDEPCConfig(
            width=12,
            epc_hidden_dim=24,
            flow_steps=1,
            flow_solver="euler",
            flow_channels=8,
            cutoff=2.5,
            enable_dos_head=False,
        )
        teacher = PxDEPCModel(config).double().eval().requires_grad_(False)
        teacher.epc_head.bond_out.weight.normal_(std=0.15)
        teacher.epc_head.onsite_out.weight.normal_(std=0.15)
        teacher.bridge.flow_refiner.hartree.p_proj.weight.normal_(std=0.02)

    # Generate E, F and deformation density. Only F is shown to either student.
    samples, grids = [], []
    for i in range(4):
        atoms = eq.copy()
        if i:
            u = rng.normal(0, 0.04, size=(len(atoms), 3))
            atoms.positions += u - u.mean(0)
        graph = build_crystal_graph(atoms, cutoff=config.cutoff, dtype=torch.float64)
        out = teacher.forward_graph(graph, compute_forces=True)
        assert torch.isfinite(out["energy"])
        grids.append(teacher.predict_grid_density(atoms, (5, 5, 5), coeff=out["coeff"].detach()))
        samples.append(
            HydrideSample(
                str(i),
                atoms,
                forces=out["forces"].detach().numpy(),
                ref_id="0" if i else None,
                split="val" if i == 3 else "train",
            )
        )
    assert np.linalg.norm(grids[-1] - grids[0]) > 1e-4

    # Retain 3% of one vector channel and 0.01% of the others. Suppress
    # independent directional sources so they cannot mask the collapse.
    student = deepcopy(teacher)
    direct = student.bridge.bridge.direct["2"]
    direct.weight[0].mul_(0.03)
    direct.weight[1:].mul_(1e-4)
    student.bridge.bridge.high["2"].weight.mul_(1e-4)
    student.bridge.branch.project["2"].weight.mul_(1e-4)
    radial = student.decoder.edge_radial[-1]
    radial.weight[3:6].mul_(1e-4)
    radial.bias[3:6].mul_(1e-4)
    student.epc_head.bond_out.weight.mul_(0.7)
    # Fine-tune only the 1o bridge projections and the two energy readouts.
    for layer in (
        direct,
        student.bridge.bridge.high["2"],
        student.bridge.branch.project["2"],
        student.epc_head.bond_out,
        student.epc_head.onsite_out,
    ):
        layer.requires_grad_(True)

    results = []
    for weight in (0.0, 0.02):
        cfg = EPCTrainConfig(
            epochs=2,
            sadl_weight=weight,
            density_weight=0.0,
            delta_density_weight=0.0,
            energy_weight=0.0,
            anchor_weight=0.0,
            flow_straight_weight=0.0,
            flow_ke_weight=0.0,
            bridge_lr=0.003,
            epc_lr=0.006,
        )
        trainer = AsymmetricEPCTrainer(deepcopy(student), samples, cfg, dtype=torch.float64)
        if not weight:
            initial = trainer.diagnose_supply_demand("val")["polar"]
            initial["force_mae"] = trainer.evaluate_validation()["val_force_mae"]
            print("Initial", initial)
        history = trainer.fit()
        assert all(np.isfinite(list(row.values())).all() for row in history)
        assert ("sadl_loss" in history[-1]) == bool(weight)
        grads = [p.grad for p in trainer.model.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        after = trainer.diagnose_supply_demand("val")["polar"]
        after["force_mae"] = history[-1]["val_force_mae"]
        print(weight, after)
        results.append(after)

    control, repaired = results
    assert initial["erank"] < 1.5
    assert repaired["k_exc"] > max(initial["k_exc"], control["k_exc"]) + 0.05
    assert repaired["k_tr"] > max(initial["k_tr"], control["k_tr"]) + 0.01
    assert repaired["erank"] > max(initial["erank"], control["erank"]) + 0.5
    assert max(control["force_mae"], repaired["force_mae"]) < 0.5 * initial["force_mae"]
    assert repaired["force_mae"] < 1.1 * control["force_mae"]


def test_cli_sadl_flags_and_diagnostics_export(tmp_path):
    import json
    from ase.io import write as ase_write
    from pxd_epc.cli import train_main

    eq = Atoms(
        numbers=[16, 1, 1, 1],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
        cell=[[2.98, 0.05, 0.0], [0.02, 3.00, 0.03], [0.0, 0.02, 2.96]],
        pbc=True,
    )
    disp = eq.copy()
    disp.positions[1] += np.array([0.04, -0.02, 0.015])
    eq_path = tmp_path / "eq.vasp"
    disp_path = tmp_path / "disp.vasp"
    ase_write(eq_path, eq, format="vasp")
    ase_write(disp_path, disp, format="vasp")

    manifest = [
        {
            "id": "eq",
            "structure": "eq.vasp",
            "energy": -18.2,
            "forces": np.zeros((len(eq), 3)).tolist(),
            "split": "train",
        },
        {
            "id": "disp",
            "structure": "disp.vasp",
            "ref_id": "eq",
            "energy": -18.05,
            "forces": np.full((len(disp), 3), 0.12).tolist(),
            "split": "val",
        },
    ]
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    ckpt_out = tmp_path / "out.pt"
    metrics_out = tmp_path / "metrics.json"
    diag_out = tmp_path / "sadl_diag.json"

    train_main(
        [
            "--manifest",
            str(mpath),
            "-o",
            str(ckpt_out),
            "--flow-steps",
            "1",
            "--epochs",
            "1",
            "--sadl-weight",
            "0.02",
            "--metrics-out",
            str(metrics_out),
            "--sadl-diagnostics-out",
            str(diag_out),
            "--device",
            "cpu",
        ]
    )
    assert ckpt_out.is_file()
    hist = json.loads(metrics_out.read_text(encoding="utf-8"))
    assert "sadl_loss" in hist[-1]
    diag = json.loads(diag_out.read_text(encoding="utf-8"))
    assert "invariant" in diag["train"] and "polar" in diag["val"]
    assert 0.0 <= diag["val"]["polar"]["k_exc"] <= 1.0


def test_p1_pure_density_frame_skips_force_graph_and_sadl_history(tiny_hydride):
    """P1.1: Unlabeled pure-density frames skip redundant force autograd and SADL history."""
    model, samples = tiny_hydride
    density_only = HydrideSample(
        "density_only",
        samples[0].atoms.copy(),
        forces=None,
        deform_density=np.linspace(-0.2, 0.2, 64).reshape(4, 4, 4),
        nelect=9.0,
        split="train",
    )
    trainer = AsymmetricEPCTrainer(
        deepcopy(model),
        [density_only, samples[0]],
        EPCTrainConfig(probes_per_step=12, sadl_weight=0.01, sadl_buffer_frames=4),
        dtype=torch.float64,
    )
    calls = []
    orig_forward = trainer.model.forward_graph

    def spy_forward(*args, **kwargs):
        calls.append(kwargs.get("compute_forces"))
        return orig_forward(*args, **kwargs)

    with patch.object(trainer.model, "forward_graph", side_effect=spy_forward):
        metrics = trainer.step_sample("density_only")

    assert calls == [False]
    assert len(trainer.sadl.history) == 0
    assert "sadl_loss" not in metrics


def test_p1_l2sp_protects_pretrained_flow_refiner(tmp_path):
    """P1.4: Pretrained flow_refiner weights loaded from PxD-Bridge are protected by L2-SP."""
    cfg = PxDEPCConfig(width=8, flow_steps=1, flow_channels=4, cutoff=2.2)
    src = PxDEPCModel(cfg)
    bridge_sd = {k: v for k, v in src.bridge.state_dict().items() if not k.startswith("flow_refiner.hartree.")}
    ckpt = tmp_path / "upstream_bridge.pt"
    torch.save({"bridge": bridge_sd}, ckpt)

    model = PxDEPCModel(cfg)
    model.load_pxd_bridge_checkpoint(ckpt)
    atoms = Atoms(
        "SH3",
        cell=[3.05, 3.1, 3.2],
        pbc=True,
        positions=[[0, 0, 0], [1.4, 0.1, 0], [0, 1.5, 0.2], [0.1, 0, 1.6]],
    )
    trainer = AsymmetricEPCTrainer(
        model,
        [HydrideSample("eq", atoms, forces=np.zeros((4, 3), dtype=np.float64))],
        EPCTrainConfig(epochs=1, anchor_weight=1e-2),
    )
    anchored_ids = {id(p) for p, _ in trainer.anchors}
    flow_non_hartree = [
        p for n, p in model.bridge.named_parameters() if "flow_refiner" in n and "hartree" not in n
    ]
    hartree_params = [
        p for n, p in model.bridge.named_parameters() if "hartree" in n
    ]
    assert flow_non_hartree and all(id(p) in anchored_ids for p in flow_non_hartree)
    assert hartree_params and all(id(p) not in anchored_ids for p in hartree_params)

