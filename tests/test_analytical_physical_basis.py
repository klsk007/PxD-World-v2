"""Physical density moments, charge conservation and FP64 variational response."""

from pathlib import Path
import sys

from ase import Atoms
from e3nn import o3
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxd_epc import (
    AnalyticalPhysicalBasisDecoder,
    PxDEPCConfig,
    PxDEPCModel,
    PxDSCFModel,
    VariationalSCFConfig,
    build_paw_radial_basis_from_potcar,
    parse_potcar_radial_density,
)
from test_pxd_epc_physics import (
    activate_epc_couplings,
    make_compressed_h3s_hydride,
    random_rotation_matrix,
)
from test_variational_scf_physics import _displaced, _graph, _max


@pytest.fixture(scope="module", autouse=True)
def _small_matrix_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def test_zero_parameters_and_bridge_readout():
    basis = AnalyticalPhysicalBasisDecoder()
    assert not list(basis.parameters())
    z = torch.arange(1, 119)
    coeff = basis.coefficients(torch.randn(len(z), 842, dtype=torch.float64), z)
    assert coeff.shape == (len(z), 3, 49)
    assert torch.isfinite(coeff).all()
    assert (basis.I[z] > 0).all() and (basis.J[z] > 0).all()
    assert basis.exact_multipole_moments(coeff, z)[0].sum().abs() < 1e-14
    torch.testing.assert_close(basis.coefficients(coeff, z), coeff, atol=1e-15, rtol=0)


def _potcar_block(symbol, zval, sigma):
    # A Gaussian valence cloud has an independent analytic transform.
    g = np.arange(1000) * 0.03
    values = zval * np.exp(-0.5 * (sigma * g) ** 2)
    table = "\n".join(" ".join(f"{v:19.12E}" for v in row) for row in values.reshape(-1, 5))
    return (
        f" PAW_PBE {symbol} 08Apr2002\n   {zval:.6f}\n"
        f"   VRHFIN ={symbol}: valence\n   POMASS = 28.085; ZVAL = {zval:.3f}\n"
        " local part\n  30.0\n atomic pseudo charge-density\n"
        f"{table}\n  2\n Non local Part\n End of Dataset\n"
    )


def test_paw_inverse_transform_lengths_and_element_fallback(tmp_path):
    path = tmp_path / "POTCAR"
    path.write_text(_potcar_block("Si", 4, 0.51) + _potcar_block("O", 6, 0.39))
    directory = tmp_path / "C"
    directory.mkdir()
    (directory / "POTCAR").write_text(_potcar_block("C", 4, 0.42).replace("\n  2\n", "\n"))
    assert set(parse_potcar_radial_density(path)) == {8, 14}
    densities = parse_potcar_radial_density(tmp_path)
    assert set(densities) == {6, 8, 14}
    r, rho, zval = densities[14]
    expected = 4 * np.exp(-0.5 * (r / 0.51) ** 2) / (2 * np.pi * 0.51**2) ** 1.5
    assert r[0] == 0 and r[-1] == 4 and zval == 4
    np.testing.assert_allclose(rho, expected, atol=1e-11, rtol=1e-11)
    basis = build_paw_radial_basis_from_potcar(tmp_path)
    assert abs(float(basis.sigma[14, 0]) / 0.65 - 0.51) < 1e-9
    fallback = AnalyticalPhysicalBasisDecoder()
    assert not torch.allclose(fallback.I[14], basis.I[14])
    assert torch.equal(fallback.sigma[[22, 79]], basis.sigma[[22, 79]])
    # Independent radial quadrature of every shell in the PAW and fallback tables.
    nodes, weights = np.polynomial.legendre.leggauss(80)
    radii = torch.from_numpy((nodes + 1) * 2)
    weights = torch.from_numpy(weights * 2)
    for z in (14, 22, 79):
        radial = basis.radial_functions(radii, torch.full((80,), z))
        for degree, moments in enumerate((basis.I, basis.J)):
            moment = (weights * radii ** (degree + 2)) @ radial[..., degree]
            moment *= np.sqrt(4 * np.pi / (2 * degree + 1))
            torch.testing.assert_close(moment, moments[z], atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_solid_harmonics_and_autograd_at_nucleus_and_cutoff(dtype):
    basis = AnalyticalPhysicalBasisDecoder(cutoff=3.0).to(dtype)
    z = torch.tensor([14, 100])
    sites = torch.tensor([0, 1, 1, 0, 0])
    pts = torch.tensor([0, 1, 1, 2, 3])
    vec = torch.tensor(
        [[0., 0., 0.], [0.5, -0.1, 0.2], [-0.5, 0., 0.], [0., 3., 0.], [4., 0., 0.]],
        dtype=dtype, requires_grad=True,
    )
    coeff = torch.randn(2, 3, 49, dtype=dtype, requires_grad=True)

    def evaluate(c, v):
        return basis.field(c, z, pts, sites, v, count=4, chunk_size=2)

    rho = evaluate(coeff, vec)
    assert rho.dtype == dtype and torch.equal(rho[2:], torch.zeros_like(rho[2:]))
    angular = o3.spherical_harmonics(list(range(7)), vec, normalize=True, normalization="integral")
    radial = basis.radial_functions(vec.norm(dim=1), z[sites])[:, :, basis.l_index]
    explicit = (coeff[sites] * radial * angular[:, None, :]).sum((1, 2))
    torch.testing.assert_close(rho, rho.new_zeros(4).index_add(0, pts, explicit))
    dc, dv = torch.autograd.grad(rho.sum(), (coeff, vec), create_graph=True)
    assert torch.isfinite(dc).all() and torch.isfinite(dv).all() and _max(dv[0]) > 0
    (d2v,) = torch.autograd.grad(dv.sum(), vec)
    assert torch.isfinite(d2v).all() and _max(d2v[3:]) == _max(dv[3:]) == 0
    if dtype == torch.float64:
        assert torch.autograd.gradcheck(evaluate, (coeff, vec), fast_mode=True)


def test_periodic_neutrality_under_grid_refinement():
    basis = AnalyticalPhysicalBasisDecoder(cutoff=2.5)
    atoms = Atoms(
        "SiTiAu", scaled_positions=[[0.01, 0.93, 0.02], [0.44, 0.5, 0.31], [0.86, 0.17, 0.8]],
        cell=[[6.1, 0.2, -0.4], [0., 6.5, 0.2], [0.1, -0.1, 6.3]], pbc=True,
    )
    z = torch.tensor(atoms.numbers)
    coeff = torch.randn(3, 3, 49, dtype=torch.float64, generator=torch.Generator().manual_seed(19))
    neutral = basis.project_neutral(coeff, z)
    assert torch.equal(neutral[..., 1:], coeff[..., 1:])
    q, _ = basis.exact_multipole_moments(neutral, z)
    assert q.sum().abs() < 1e-14 and _max(q) > 1e-3
    errors = []
    for n in (12, 48):
        rho = basis.reconstruct_grid(atoms, neutral, (n, n, n))
        errors.append(abs(float(rho.mean()) * atoms.get_volume()))
    assert errors[1] < 1e-6 < errors[0]


def test_isolated_3d_monopole_and_cartesian_dipole(physical_model):
    basis = physical_model.decoder
    center = torch.tensor([3.26, 3.09, 3.34], dtype=torch.float64)
    atoms = Atoms("Ti", positions=center[None].numpy(), cell=[6.4] * 3, pbc=True)
    graph = _graph(atoms)
    out = physical_model.forward_graph(graph, compute_forces=False, return_functional=True)
    # Integrate a raw, deliberately charged input. The neutral stationary
    # solution of a single-site cell would be a trivial monopole test.
    coeff = torch.randn(1, 3, 49, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    q, p = basis.exact_multipole_moments(coeff, graph.z)
    assert abs(q.item()) > 1e-3 and p.abs().min() > 1e-3
    q_scf, p_scf = out["scf_functional"].moments(coeff)
    torch.testing.assert_close(q_scf, q, atol=1e-14, rtol=0)
    torch.testing.assert_close(p_scf, p, atol=1e-14, rtol=0)
    n = 56
    rho = basis.reconstruct_grid(atoms, coeff, (n, n, n))
    axis = torch.arange(n, dtype=rho.dtype) * (6.4 / n)
    dr = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1) - center
    dv = atoms.get_volume() / n**3
    assert _max(rho.sum() * dv - q) < 1e-5
    assert _max((rho[..., None] * dr).sum((0, 1, 2)) * dv - p) < 1e-5


def test_checkpoint_conversion_and_shared_tables(tmp_path):
    torch.manual_seed(47)
    cfg = PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6)
    legacy = PxDSCFModel(config=cfg).double().eval()
    activate_epc_couplings(legacy)
    src = tmp_path / "source.pt"
    legacy.save_checkpoint(src)
    # Mimic a checkpoint whose upstream decoder is unavailable. Loading it
    # with an explicit replacement must never instantiate the Eden wrapper.
    payload = torch.load(src, weights_only=True)
    payload["config"]["decoder_type"] = "edengnn"
    payload["decoder"] = {"legacy_probe": torch.ones(1)}
    synthetic = tmp_path / "synthetic.pt"
    torch.save(payload, synthetic)

    potcar = tmp_path / "POTCAR"
    potcar.write_text(_potcar_block("S", 6, 0.46))
    basis = build_paw_radial_basis_from_potcar(potcar, cutoff=2.8)
    sigma = basis.sigma.clone()
    model = PxDSCFModel.from_checkpoint(synthetic, physical_basis=basis.float().double()).eval()
    assert torch.equal(model.decoder.sigma, sigma)
    assert model.config.decoder_type == "analytical_paw" and cfg.decoder_type == "native"
    assert torch.equal(legacy.scf_layer.factor.weight, model.scf_layer.factor.weight)
    graph = _graph(make_compressed_h3s_hydride())
    trial = model.base.forward_graph(graph, compute_forces=False)
    q, p = basis.exact_multipole_moments(trial["coeff"], graph.z)
    assert torch.equal(q, trial["charges"]) and torch.equal(p, trial["dipoles_cart"])
    expected = model.forward_graph(graph)
    # Both learned readouts must be inactive, even inside the Heun stages.
    with torch.no_grad():
        model.bridge.flow_refiner.hartree.q_proj.weight.fill_(7)
        model.bridge.flow_refiner.hartree.p_proj.weight.fill_(8)
        model.scf_layer.w_q.fill_(9)
        model.scf_layer.w_p.fill_(10)
    dst = tmp_path / "physical.pt"
    model.save_checkpoint(dst)
    restored = PxDSCFModel.from_checkpoint(dst).eval()
    assert restored.scf_layer.physical_basis is restored.decoder
    assert restored.decoder.cutoff == 2.8 and torch.equal(restored.decoder.sigma, sigma)
    actual = restored.forward_graph(graph)
    for key in ("energy", "forces", "coeff", "charges", "dipoles_cart"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=1e-14)


def test_training_probes_use_basis_cutoff_and_propagate_gradients():
    from pxd_epc.trainer import AsymmetricEPCTrainer, HydrideSample

    torch.manual_seed(73)
    atoms = make_compressed_h3s_hydride()
    sample = HydrideSample("train", atoms, deform_density=np.zeros((4, 4, 4)), nelect=10)
    cfg = PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6)
    model = PxDSCFModel(config=cfg, physical_basis=AnalyticalPhysicalBasisDecoder()).double()
    trainer = AsymmetricEPCTrainer(model, [sample], dtype=torch.float64)
    frame = trainer.prepared["train"]
    probes, _ = frame.query_fixed_voxels(np.arange(64), model.dev, torch.float64)
    assert probes[2].norm(dim=1).max() > cfg.cutoff
    out = model.forward_graph(frame.graph, probe_tuple=probes, compute_forces=False)
    grid = model.decoder.reconstruct_grid(atoms, out["coeff"].detach(), (4, 4, 4))
    torch.testing.assert_close(out["probe_density"], grid.flatten(), atol=1e-14, rtol=0)
    out["probe_density"].square().sum().backward()
    for param in (model.scf_layer.drive_site[0].weight, model.bridge.flow_refiner.out_proj["0"].weight):
        assert torch.isfinite(param.grad).all() and _max(param.grad) > 0


@pytest.fixture(scope="module")
def physical_model():
    torch.manual_seed(11)
    cfg = PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6, flow_solver="euler")
    scf = VariationalSCFConfig(
        drive_init_scale=0.14, scf_tol=2e-15, pcg_tol=1e-13
    )
    basis = AnalyticalPhysicalBasisDecoder(cutoff=cfg.cutoff)
    model = PxDSCFModel(PxDEPCModel(cfg), scf, physical_basis=basis).double().eval()
    activate_epc_couplings(model, seed=99)
    return model


def test_stationary_density_and_hartree_moments(physical_model):
    model = physical_model
    atoms = make_compressed_h3s_hydride()
    graph = _graph(atoms)
    out = model.forward_graph(graph, compute_forces=False, return_functional=True)
    f = out["scf_functional"]
    trial = out["flow_info"]["screening"]
    assert out["scf_converged"] and out["scf_residual_max"] < 1e-13
    assert out["energy_scf_relax"] < -1e-8 and (out["scf_energy_history"].diff() <= 0).all()

    # Check both terms of the expansion about the trial density. A learned
    # trial moment head could otherwise hide a mismatch in the linear term.
    hartree = model.bridge.flow_refiner.hartree
    for name, state in (("coeff_trial", trial), ("coeff", out)):
        q, p = model.decoder.exact_multipole_moments(out[name], graph.z)
        assert q.sum().abs() < 1e-14
        assert _max(q - state["charges"]) < 1e-14 and _max(p - state["dipoles_cart"]) < 1e-14
        check = hartree.solve_electrostatics(q, p, out["k_tf"], graph.pos, graph.cell)
        for key in ("phi", "field_cart"):
            assert _max(check[key] - state[key]) < 1e-13
    delta = out["delta_coeff_scf"].requires_grad_()
    dq, dp = f.moments(delta)
    assert dq.sum().abs() < 1e-14 and _max(dq) > 1e-9 and _max(dp) > 1e-9
    cq, cp = hartree.isolated_self_coefficients(out["k_tf"])
    self_energy = 0.5 * (cq * dq.square().sum() + cp * dp.square().sum())
    linear = trial["phi"] @ dq - (trial["field_cart"] * dp).sum()
    stabilized = check["energy"] - trial["energy"] + self_energy
    assert _max(f.reciprocal_energy(delta) + linear - stabilized) < 1e-13
    rho = model.predict_grid_density(atoms, (32, 32, 32), coeff=out["coeff"])
    assert abs(rho.mean() * atoms.get_volume()) < 1e-6

    # Verify the full SPD extension as well as the neutral root. Arbitrary
    # density cotangents have components normal to the constraint.
    (grad,) = torch.autograd.grad(f.energy(delta), delta)
    assert _max(grad) < 1e-13
    x, v = torch.randn_like(delta, requires_grad=True), torch.randn_like(delta)
    (grad,) = torch.autograd.grad(f.energy(x), x, create_graph=True)
    (hv,) = torch.autograd.grad(grad, x, v)
    assert _max(grad - f.gradient(x)) < 1e-12
    assert _max(hv - f.hvp(x, v)) < 1e-12
    assert (v * hv).sum() >= model.scf_layer.config.eta_min * v.square().sum()


def test_external_field_uses_cartesian_basis_dipoles(physical_model):
    graph = _graph(make_compressed_h3s_hydride())
    field = graph.pos.new_tensor([0.012, -0.007, 0.018], requires_grad=True)
    out = physical_model.forward_graph(graph, compute_forces=False, external_field=field)
    _, p = physical_model.decoder.exact_multipole_moments(out["coeff"], graph.z)
    (deriv,) = torch.autograd.grad(out["energy"], field)
    assert _max(out["macroscopic_dipole"] - p.sum(0)) < 1e-13
    assert _max(deriv + p.sum(0)) < 1e-13


def test_hellmann_feynman_and_sternheimer_density_adjoint(physical_model):
    model = physical_model
    atoms = make_compressed_h3s_hydride()
    graph = _graph(atoms)
    # A single site contribution at fixed relative displacement is sensitive
    # to the monopole constraint even when the cell integral vanishes.
    probe = (torch.tensor([0]), torch.tensor([0]), graph.pos.new_tensor([[0.21, 0.13, 0.30]]), 1)
    hf = model.forward_graph(graph, compute_stress=True)
    frozen = model.forward_graph(graph, compute_stress=True, frozen_delta=hf["delta_coeff_scf"])
    graph.pos.requires_grad_()
    live = model.forward_graph(graph, compute_stress=True, probe_tuple=probe, return_functional=True)
    for key in ("forces", "stress"):
        assert _max(hf[key] - frozen[key]) < 1e-13
        assert _max(hf[key] - live[key]) < 1e-13

    f, delta = live["scf_functional"], live["delta_coeff_scf"]
    rhs, adj, drho = torch.autograd.grad(live["probe_density"].sum(), (delta, f.drive, graph.pos))
    # The drive is already projected. Only neutral drive variations are physical.
    adj = model.decoder.project_neutral(adj, graph.z)
    assert _max(adj) > 1e-8 and _max(drho) > 1e-8
    residual = model.decoder.project_neutral(f.hvp(delta, adj) - rhs, graph.z)
    assert _max(residual) < 1e-11

    def observables(at):
        out = model.forward_graph(_graph(at), compute_forces=False, probe_tuple=probe)
        return torch.stack((out["energy"], out["probe_density"][0]))

    h = 3e-6
    finite = torch.stack([
        (observables(_displaced(atoms, i, h)) - observables(_displaced(atoms, i, -h))) / (2 * h)
        for i in range(3 * len(atoms))
    ])
    assert _max(hf["forces"] + finite[:, 0].view(-1, 3)) < 1e-8
    assert _max(drho - finite[:, 1].view(-1, 3)) < 1e-8
    for k, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        eps = np.zeros((3, 3))
        eps[a, b] = h
        eps = (eps + eps.T) / 2
        plus, minus = atoms.copy(), atoms.copy()
        for at, sign in ((plus, 1), (minus, -1)):
            at.set_cell(atoms.cell.array @ (np.eye(3) + sign * eps), scale_atoms=True)
        stress = (observables(plus)[0] - observables(minus)[0]) / (2 * h * atoms.get_volume())
        assert _max(hf["stress"][k] - stress) < 1e-8


def test_dfpt_softening_with_neutral_response(physical_model):
    graph = _graph(make_compressed_h3s_hydride())
    graph.pos.requires_grad_()

    def hessian(**kwargs):
        out = physical_model.forward_graph(graph, **kwargs)
        rows = [torch.autograd.grad(-fi, graph.pos, retain_graph=True)[0] for fi in out["forces"].flatten()]
        return torch.stack(rows).flatten(1), out["delta_coeff_scf"].detach()

    relaxed, delta = hessian()
    frozen, _ = hessian(frozen_delta=delta)
    assert _max(relaxed - relaxed.T) < 1e-11
    # The negative Schur complement leaves precisely the translations unchanged.
    eigenvalues = torch.linalg.eigvalsh(relaxed - frozen)
    assert eigenvalues[-4] < -1e-9 and _max(eigenvalues[-3:]) < 1e-11


def test_o3_and_supercell_extensivity(physical_model):
    atoms = make_compressed_h3s_hydride()
    ref = physical_model.forward_graph(_graph(atoms), compute_stress=True)
    rays = torch.randn(96, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(15))

    def harmonics(r):
        return o3.spherical_harmonics(list(range(7)), r[:, [1, 2, 0]], normalize=True, normalization="integral")

    y = harmonics(rays)
    assert torch.linalg.matrix_rank(y) == 49
    rotation = torch.from_numpy(random_rotation_matrix(seed=2026))
    for q, copies in ((rotation, 1), (-rotation, 1), (torch.eye(3, dtype=torch.float64), 2)):
        at = atoms.repeat((copies, 1, 1))
        at.set_cell(at.cell.array @ q.numpy().T)
        at.set_positions(at.positions @ q.numpy().T)
        out = physical_model.forward_graph(_graph(at), compute_stress=True)
        for key in ("energy", "energy_screen", "energy_scf_relax"):
            assert _max(out[key] - copies * ref[key]) < 1e-13
        assert _max(out["charges"] - ref["charges"].repeat(copies)) < 1e-13
        for key in ("dipoles_cart", "forces", "field_cart"):
            assert _max(out[key] - ref[key].repeat(copies, 1) @ q.T) < 1e-13
        assert _max(out["stress_tensor"] - q @ ref["stress_tensor"] @ q.T) < 1e-13
        # Evaluating on a spanning set checks every irrep without rounded Wigner tables.
        rotated_y = harmonics(rays @ q.T)
        for key in ("coeff", "delta_coeff_scf"):
            expected = ref[key].repeat(copies, 1, 1) @ y.T
            assert _max(out[key] @ rotated_y.T - expected) < 1e-13
