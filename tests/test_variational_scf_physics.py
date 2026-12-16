"""FP64 physical identities for the stationary multipole solution and its response."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxd_epc import (
    PxDEPCCalculator,
    PxDEPCConfig,
    PxDEPCModel,
    PxDSCFModel,
    VariationalSCFConfig,
    build_crystal_graph,
    variational_scf,
)
from test_pxd_epc_physics import (
    activate_epc_couplings,
    make_compressed_h3s_hydride,
    random_rotation_matrix,
)


@pytest.fixture(scope="module", autouse=True)
def _small_matrix_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def _model(drive=0.14, tol=1e-14, active=True):
    torch.manual_seed(11)
    cfg = PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6, flow_solver="euler")
    scf = VariationalSCFConfig(drive_init_scale=drive, scf_tol=tol, require_convergence=True)
    model = PxDSCFModel(PxDEPCModel(cfg), scf).double().eval()
    if active:
        activate_epc_couplings(model, seed=99)
    return model


def _graph(atoms):
    return build_crystal_graph(atoms, cutoff=2.5, dtype=torch.float64)


def _max(x):
    return float(x.detach().abs().max())


def test_stationarity_hartree_identity_and_closed_form_derivatives():
    model = _model(tol=None)
    g = _graph(make_compressed_h3s_hydride())
    out = model.forward_graph(g, compute_forces=False, return_functional=True)
    f = out["scf_functional"]
    x = out["delta_coeff_scf"].requires_grad_()
    history = out["scf_energy_history"]
    assert out["scf_converged"] and 1 < out["scf_iters"] <= 30
    assert history[0] == 0 and (history.diff() <= 0).all()
    assert abs(history[-1] - out["energy_scf_relax"]) < 1e-14
    assert out["energy_scf_relax"] < -1e-4
    (grad,) = torch.autograd.grad(f.energy(x), x)
    rms = float(grad.square().mean().sqrt())
    assert rms < 1e-11 and abs(rms - float(out["scf_residual_rms"])) < 1e-15
    assert abs(_max(grad) - float(out["scf_residual_max"])) < 1e-15

    # An independent check far from the root, where the nonlinear Hessian
    # is appreciable and both directed bond channels are excited.
    x = (0.6 * torch.randn_like(x)).requires_grad_()
    v = torch.randn_like(x)
    (d,) = torch.autograd.grad(f.energy(x), x, create_graph=True)
    (hv,) = torch.autograd.grad(d, x, grad_outputs=v)
    eg, eh = _max(d - f.gradient(x)), _max(hv - f.hvp(x, v))
    assert max(eg, eh) < 1e-12
    assert (v * hv).sum() >= model.scf_layer.config.eta_min * v.square().sum()
    assert _max(f.hvp(x, v) - f.hvp(torch.zeros_like(x), v)) > 0.1
    assert torch.linalg.eigvalsh(f.hardness).min() >= model.scf_layer.config.eta_min

    q, p = f.moments(x)
    assert q.sum().abs() < 1e-14
    hartree = model.bridge.flow_refiner.hartree
    trial = out["flow_info"]["screening"]
    k = out["k_tf"]
    total = hartree.solve_electrostatics(trial["charges"] + q, trial["dipoles_cart"] + p, k, g.pos, g.cell)
    cq, cp = hartree.isolated_self_coefficients(k)
    self_iso = 0.5 * (cq * q.square().sum() + cp * p.square().sum())
    reciprocal = f.reciprocal_energy(x)
    assert _max(reciprocal - 0.5 * (x * f._reciprocal(x)).sum()) < 1e-13
    assert reciprocal > 0
    linear = trial["phi"] @ q - (trial["field_cart"] * p).sum()
    err = _max(reciprocal + linear - (total["energy"] - trial["energy"] + self_iso))
    assert err < 1e-13
    converged = hartree.solve_electrostatics(out["charges"], out["dipoles_cart"], k, g.pos, g.cell)
    for field in ("phi", "field_cart"):
        assert _max(out[field] - converged[field]) < 1e-14
    print("SCF RMS, gradient, HVP, stabilized Hartree errors", rms, eg, eh, err)


def test_warm_start_counterfactual_cutoff_and_force_only_response():
    atoms = make_compressed_h3s_hydride()
    g = _graph(atoms)
    zero = _model(drive=0)
    base = zero.base.forward_graph(g, compute_stress=True)
    for model, kwargs in ((zero, {}), (_model(), {"scf_max_iters": 0})):
        out = model.forward_graph(g, compute_stress=True, **kwargs)
        assert out["scf_iters"] == 0 and out["energy_scf_relax"] == 0
        assert not torch.count_nonzero(out["delta_coeff_scf"])
        for key in ("energy", "coeff", "charges", "dipoles_cart", "forces", "stress"):
            assert torch.equal(out[key], base[key]), key

    model = _model(drive=1e-3, tol=None, active=False).train()
    with patch.object(variational_scf, "_pcg_solve", wraps=variational_scf._pcg_solve) as solve:
        out = model.forward_graph(g, compute_stress=True)
        assert solve.call_count == 0
        assert -1e-5 < out["energy_scf_relax"] < 0
        out["forces"].square().sum().backward()
        assert solve.call_count == 1
    assert _max(model.scf_layer.drive_edge.weight.grad) > 1e-10
    assert all(_max(p.weight.grad) > 0 for p in model.scf_layer.drive_site)

    t = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    w = variational_scf._envelope(t)
    (dw,) = torch.autograd.grad(w, t, create_graph=True)
    (ddw,) = torch.autograd.grad(dw, t)
    assert w == dw == ddw == 0
    with pytest.raises(ValueError):
        VariationalSCFConfig(eta_min=0)


def test_cutoff_hessian_through_trial_features_and_reciprocal_taper():
    from ase import Atoms

    model = _model()
    # Approach the graph topology change from either side. Disable the
    # long-range term to isolate the vanishing real-space interactions.
    states = []
    for distance in (2.5 - 1e-12, 2.5 + 1e-12):
        g = _graph(Atoms("HS", positions=[[0, 0, 0], [distance, 0, 0]], cell=[7] * 3, pbc=True))
        g.pos.requires_grad_()
        out = model.forward_graph(g, disable_screening=True)
        (row,) = torch.autograd.grad(out["forces"][0, 0], g.pos)
        states.append((out["energy"], out["forces"], row))
    assert all(_max(a - b) < 1e-8 for a, b in zip(*states))
    t = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
    taper = model.bridge.flow_refiner.hartree._taper(t)
    (dw,) = torch.autograd.grad(taper.sum(), t, create_graph=True)
    (ddw,) = torch.autograd.grad(dw.sum(), t)
    assert _max(dw) < 1e-12 and _max(ddw) < 1e-12


def _displaced(atoms, index, dx):
    at = atoms.copy()
    at.positions.flat[index] += dx
    return at


def test_three_way_hellmann_feynman_forces_and_virial():
    model = _model()
    atoms = make_compressed_h3s_hydride()
    g = _graph(atoms)
    with patch.object(variational_scf, "_pcg_solve", side_effect=AssertionError("inference CG")):
        hf = model.forward_graph(g, compute_stress=True, decompose_forces=True)
    assert _max(hf["forces_scf_relax"]) > 1e-4
    parts = ("base", "epc_direct", "coeff_feedback", "screen_feedback", "latent_electronic")
    assert _max(hf["forces"] - sum(hf["forces_" + key] for key in parts)) < 1e-13
    g.pos.requires_grad_()
    implicit = model.forward_graph(g, compute_stress=True)
    h = 2e-6

    def energy(at):
        out = model.forward_graph(_graph(at), compute_forces=False)
        assert out["scf_converged"]
        return out["energy"]

    fd_force = torch.stack(
        [
            (energy(_displaced(atoms, i, -h)) - energy(_displaced(atoms, i, h))) / (2 * h)
            for i in range(3 * len(atoms))
        ]
    ).reshape(-1, 3)
    fd_stress = []
    for a, b in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]:
        eps = np.zeros((3, 3))
        eps[a, b] = h
        eps = (eps + eps.T) / 2
        plus, minus = atoms.copy(), atoms.copy()
        for at, sign in [(plus, 1), (minus, -1)]:
            at.set_cell(atoms.cell.array @ (np.eye(3) + sign * eps), scale_atoms=True)
        fd_stress.append((energy(plus) - energy(minus)) / (2 * h * atoms.get_volume()))
    for key, fd in (("forces", fd_force), ("stress", torch.stack(fd_stress))):
        errors = [_max(hf[key] - implicit[key]), _max(hf[key] - fd), _max(implicit[key] - fd)]
        print(key, "HF vs implicit, HF vs FD, implicit vs FD", errors)
        assert max(errors) < 1e-7

    atoms.calc = PxDEPCCalculator(model, decompose_forces=True)
    assert np.max(np.abs(atoms.get_forces() - hf["forces"].detach().numpy())) < 1e-13
    assert np.max(np.abs(atoms.get_stress() - hf["stress"].detach().numpy())) < 1e-13
    grid = model.predict_grid_density(atoms, (4, 4, 4))
    assert np.array_equal(grid, atoms.calc.get_deformation_density((4, 4, 4)))


def test_dfpt_full_phonon_hessian_and_electronic_softening():
    model = _model()
    atoms = make_compressed_h3s_hydride()
    g = _graph(atoms)
    g.pos.requires_grad_()

    def hessian(**kwargs):
        out = model.forward_graph(g, **kwargs)
        rows = [
            torch.autograd.grad(-fi, g.pos, retain_graph=True)[0].flatten() for fi in out["forces"].flatten()
        ]
        return torch.stack(rows), out["delta_coeff_scf"].detach()

    relaxed, delta = hessian()
    frozen, _ = hessian(frozen_delta=delta)
    h = 4e-6

    def force(i, dx):
        return model.forward_graph(_graph(_displaced(atoms, i, dx)))["forces"].flatten()

    fd = torch.stack([(force(i, -h) - force(i, h)) / (2 * h) for i in range(relaxed.shape[0])], 1)
    err = _max(relaxed - fd)
    assert err < 1e-6
    assert _max(relaxed - relaxed.T) < 1e-11
    # The three translations are null modes of -G^T H^-1 G.
    eig = torch.linalg.eigvalsh(relaxed - frozen)
    assert eig[-4] < -1e-7 and _max(eig[-3:]) < 1e-11
    print(
        "DFPT max error, optical softening range, acoustic error",
        err,
        float(eig[0]),
        float(eig[-4]),
        _max(eig[-3:]),
    )


def test_scf_o3_permutation_and_supercell_extensivity():
    from e3nn import o3

    torch.manual_seed(11)
    cfg = PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6, flow_solver="euler")
    model = PxDSCFModel(PxDEPCModel(cfg), scf_config=VariationalSCFConfig(drive_init_scale=0.02))
    model.double().eval()
    activate_epc_couplings(model, seed=99)
    atoms = make_compressed_h3s_hydride()

    def run(at):
        graph = build_crystal_graph(at, cutoff=cfg.cutoff, dtype=torch.float64)
        out = model.forward_graph(graph, compute_forces=True, compute_stress=True)
        assert out["scf_converged"] and out["scf_residual_rms"] < 1e-11
        return out

    ref = run(atoms)
    assert ref["energy_scf_relax"] < -1e-8 and ref["energy_screen"].abs() > 1e-8
    assert ref["charges"].sum().abs() < 1e-13
    assert ref["dipoles_cart"].norm() > 1e-8

    # Check every coefficient by evaluating the angular expansion on a
    # spanning set of directions. This also avoids FP32 Wigner-D constants.
    rays = torch.randn(128, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(15))

    def harmonics(directions):
        return o3.spherical_harmonics(
            list(range(7)), directions[:, [1, 2, 0]], normalize=True, normalization="component"
        )

    y = harmonics(rays)
    assert torch.linalg.matrix_rank(y) == 49
    eye = torch.eye(3, dtype=torch.float64)
    rotation = torch.from_numpy(random_rotation_matrix(seed=2026))
    order = list(range(len(atoms)))
    maxima = {}

    def check(label, out, index, q, copies):
        errors = {}

        def compare(key, expected):
            errors[key] = float((out[key] - expected).abs().max().detach())

        for key in ("energy", "energy_base", "energy_epc", "energy_screen", "energy_scf_relax"):
            compare(key, ref[key] * copies)
            if copies > 1:
                errors[key] /= len(index)  # eV/atom
        for key in ("k_tf", "scf_residual_rms"):
            compare(key, ref[key])
        for key in ("charges", "phi"):
            compare(key, ref[key][index])
        for key in ("dipoles_cart", "forces", "field_cart"):
            compare(key, ref[key][index] @ q.T)
        compare("stress_tensor", q @ ref["stress_tensor"] @ q.T)
        # Y(Qr) = Y(r) D(Q)^T in the row convention.
        d_t = None
        if not torch.equal(q, eye):
            d_t = torch.linalg.lstsq(y, harmonics(rays @ q.T), driver="gels").solution
        for key in ("coeff_trial", "delta_coeff_scf", "coeff"):
            expected = ref[key][index]
            compare(key, expected if d_t is None else expected @ d_t)
        maxima[label] = max(errors.values())
        if copies > 1:
            print(label, "energy per atom errors", errors["energy"], errors["energy_scf_relax"])
        assert maxima[label] < 1e-10, (label, errors)

    for label, q, perm in (
        ("rotation", rotation, order),
        ("inversion", -eye, order),
        ("rotoinversion", -rotation, order),
        ("permutation", eye, [3, 0, 4, 1, 2]),
    ):
        at = atoms[perm]
        at.set_cell(atoms.cell.array @ q.numpy().T)
        at.set_positions(at.positions @ q.numpy().T)
        check(label, run(at), perm, q, 1)
    for repeats in ((2, 1, 1), (2, 2, 1)):
        copies = int(np.prod(repeats))
        check(str(repeats), run(atoms.repeat(repeats)), order * copies, eye, copies)
    print("O(3) and supercell max errors", maxima)


def test_implicit_force_density_parameter_gradients_and_double_backward():
    model = _model(drive=0.35).train()
    graph = _graph(make_compressed_h3s_hydride())
    # Several sites contribute to each of three real-space density probes.
    sites = torch.arange(len(graph.z)).repeat(3)
    points = torch.arange(3).repeat_interleave(len(graph.z))
    vectors = 0.65 * torch.randn(len(sites), 3, dtype=torch.float64)
    probes = (points, sites, vectors, 3)
    force_target = torch.randn_like(graph.pos)
    rho_target = torch.randn(3, dtype=torch.float64)

    def losses():
        out = model.forward_graph(graph, probe_tuple=probes)
        assert out["scf_converged"]
        force = (out["forces"] - force_target).square().mean()
        density = (out["probe_density"] - rho_target).square().mean()
        return torch.stack((force, density))

    scf = model.scf_layer
    hartree = model.bridge.flow_refiner.hartree
    params = [
        scf.drive_edge.bias,
        scf.factor.bias,
        scf.anharmonic.bias,
        scf.bond.bias,
        scf.w_q,
        scf.w_p,
        hartree.q_proj.weight,
        hartree.p_proj.weight,
        hartree.ktf_mlp[-1].bias,
        model.bridge.bridge.left_nat[1].weight,
    ]
    values = losses()
    grad_f = torch.autograd.grad(values[0], params, retain_graph=True)
    grad_rho = torch.autograd.grad(values[1], params, create_graph=True)
    # Pick one sensitive entry per independent head, including trial fields,
    # the k_TF kernel and the trunk, then re-solve from zero for every perturbation.
    indices = [int((gf.abs() + gr.abs()).argmax()) for gf, gr in zip(grad_f, grad_rho)]
    analytic = torch.stack(
        [
            torch.stack((gf.flatten()[idx], gr.flatten()[idx])).detach()
            for gf, gr, idx in zip(grad_f, grad_rho, indices)
        ]
    )
    assert (analytic.abs().amax(1) > 1e-10).all()
    assert (analytic.abs().amax(0) > 1e-5).all()
    h = 5e-6

    def central(param, idx, fn):
        p = param.detach().view(-1)
        original = p[idx].clone()
        try:
            p[idx] = original + h
            plus = fn()
            p[idx] = original - h
            minus = fn()
            return (plus - minus) / (2 * h)
        finally:
            p[idx] = original

    # Differentiating a density gradient exercises dH/d(delta) in the nonlinear
    # root and both the RHS and the operator in the linear adjoint derivative.
    def rho_grad():
        return torch.autograd.grad(losses()[1], params[0])[0]

    (rho_hess,) = torch.autograd.grad(grad_rho[0][indices[0]], params[0])
    err_h = _max(central(params[0], indices[0], rho_grad) - rho_hess)
    assert _max(rho_hess) > 1e-5 and err_h < 1e-7

    model.eval()
    finite = torch.stack([central(p, idx, losses) for p, idx in zip(params, indices)])
    errors = (analytic - finite).abs().amax(0)
    print("force and density parameter errors, density Hessian error", errors.tolist(), err_h)
    assert max(errors) < 1e-7


def test_scf_paired_sadl_training_and_checkpoint(tmp_path):
    """Freeze the trunk so only the variational layer can improve the fit."""
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    def make_model(drive):
        torch.manual_seed(31)
        cfg = PxDEPCConfig(
            width=12,
            epc_hidden_dim=24,
            flow_steps=1,
            flow_solver="euler",
            flow_channels=8,
            cutoff=2.5,
            enable_dos_head=False,
        )
        base = PxDEPCModel(cfg).requires_grad_(False)
        return PxDSCFModel(base, scf_config=VariationalSCFConfig(drive_init_scale=drive)).double()

    teacher = make_model(0.30).eval()
    samples = []
    for sid, dx in (("eq", 0.0), ("ph", 0.04), ("held", -0.03)):
        atoms = make_compressed_h3s_hydride()
        atoms.positions[1] += [dx, -0.5 * dx, 0.25 * dx]
        graph = build_crystal_graph(atoms, cutoff=teacher.config.cutoff, dtype=torch.float64)
        out = teacher.forward_graph(graph, compute_stress=True)
        assert out["scf_converged"]
        rho = teacher.predict_grid_density(atoms, (4, 4, 4), coeff=out["coeff"].detach())
        samples.append(
            HydrideSample(
                sid,
                atoms,
                forces=out["forces"].detach().numpy(),
                stress=out["stress"].detach().numpy(),
                deform_density=rho,
                nelect=9.0,
                ref_id="eq" if dx else None,
                split="val" if sid == "held" else "train",
            )
        )

    student = make_model(0.12)
    cfg = EPCTrainConfig(
        epochs=3,
        probes_per_step=64,
        importance_fraction=0.0,
        sadl_weight=0.0025,
        epc_lr=0.0006,
        force_weight=100.0,
        sadl_buffer_frames=0,
    )
    trainer = AsymmetricEPCTrainer(student, samples, cfg, dtype=torch.float64)
    (group,) = trainer.optimizer.param_groups
    assert group["lr"] == cfg.epc_lr
    assert set(group["params"]) == set(student.scf_layer.parameters())
    initial = trainer.evaluate_validation()
    history = trainer.fit()
    final = history[-1]
    assert final["loss"] < history[0]["loss"]
    for key in ("val_force_mae", "val_density_pct", "val_stress_mae"):
        assert final[key] < initial[key]
    assert final["sadl_loss"] > 0 and final["sadl_polar_k_exc"] > 0
    assert final["sadl_polar_k_tr"] > 0
    for row in history:
        assert np.isfinite(list(row.values())).all()
        for prefix in ("", "val_"):
            assert row[prefix + "scf_converged"] == 1
            assert row[prefix + "scf_iters"] > 0
            assert row[prefix + "scf_res"] < 1e-11
            assert row[prefix + "scf_eV"] < 0
    grads = [p.grad for p in student.scf_layer.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    print(
        f"SCF + SADL fit, loss {history[0]['loss']:.6f} -> {final['loss']:.6f}, "
        f"val F {initial['val_force_mae']:.6f} -> {final['val_force_mae']:.6f}, "
        f"val rho {initial['val_density_pct']:.6f}% -> {final['val_density_pct']:.6f}%"
    )

    path = tmp_path / "scf.pt"
    # Undo the training-only freeze. Compare identical autograd paths after reload.
    student.requires_grad_(True)
    student.save_checkpoint(path, extra={"epoch": cfg.epochs})
    restored = PxDSCFModel.from_checkpoint(path).eval()
    assert restored.scf_layer.config == student.scf_layer.config
    state = restored.state_dict()
    assert state.keys() == student.state_dict().keys()
    for key, value in student.state_dict().items():
        assert torch.equal(value, state[key]), key
    before = student.eval().forward_graph(graph, compute_stress=True)
    after = restored.forward_graph(graph, compute_stress=True)
    for key in ("energy", "energy_scf_relax", "coeff", "charges", "dipoles_cart", "forces", "stress"):
        assert torch.equal(before[key], after[key]), key
    # The benchmark reloads in place. Keep the existing parameter objects.
    parameter = restored.scf_layer.w_q
    with torch.no_grad():
        parameter.zero_()
    restored.load_epc_checkpoint(path)
    assert restored.scf_layer.w_q is parameter
    assert torch.equal(parameter, student.scf_layer.w_q)


def test_p0_scf_checkpoint_guard_and_cli_dispatch(tmp_path):
    """P0-1: PxDEPCModel rejects SCF checkpoints; CLI auto-dispatches and preserves SCF."""
    import json
    from ase.io import write as ase_write
    from pxd_world import PxDWorldModel
    from pxd_epc.cli import _load_checkpoint_auto, predict_main

    model = _model(drive=0.14, tol=1e-12)
    ckpt = tmp_path / "world_scf.pt"
    model.save_checkpoint(ckpt)

    with pytest.raises(ValueError, match="PxDSCFModel|PxDWorldModel"):
        PxDEPCModel.from_checkpoint(ckpt)

    auto_loaded = _load_checkpoint_auto(ckpt).eval()
    assert isinstance(auto_loaded, PxDSCFModel)
    assert auto_loaded.scf_layer.config == model.scf_layer.config
    for k, v in model.state_dict().items():
        assert torch.equal(v, auto_loaded.state_dict()[k]), k

    atoms = make_compressed_h3s_hydride()
    poscar = tmp_path / "POSCAR"
    ase_write(poscar, atoms, format="vasp")
    out_json = tmp_path / "pred.json"
    predict_main([str(poscar), "--ckpt", str(ckpt), "--json-out", str(out_json)])

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    direct = (
        PxDWorldModel.from_checkpoint(ckpt)
        .double()
        .eval()
        .forward_graph(_graph(atoms), compute_stress=True)
    )
    assert payload["scf_converged"] is True
    assert payload["scf_iters"] > 0
    assert np.isclose(payload["energy_eV"], float(direct["energy"].detach()), atol=1e-10)
    assert np.isclose(payload["energy_scf_relax_eV"], float(direct["energy_scf_relax"].detach()), atol=1e-10)


def test_p1_cell_only_stress_second_derivative():
    """P1-3: Cell-only requires_grad preserves 2nd-order autograd graph for stress."""
    model = _model(drive=0.14, tol=1e-13)
    atoms = make_compressed_h3s_hydride()
    base_cell = torch.tensor(atoms.get_cell().array, dtype=torch.float64)
    eps = 1e-6

    def stress0_at(cell_delta):
        a = atoms.copy()
        c = base_cell.clone()
        c[0, 0] = c[0, 0] + cell_delta
        a.set_cell(c.numpy(), scale_atoms=False)
        out = model.forward_graph(_graph(a), compute_forces=True, compute_stress=True)
        return float(out["stress"][0].detach())

    fd = (stress0_at(+eps) - stress0_at(-eps)) / (2.0 * eps)

    for decomp in (False, True):
        g = _graph(atoms)
        g.pos.requires_grad_(False)
        g.cell.requires_grad_(True)
        out = model.forward_graph(g, compute_forces=True, compute_stress=True, decompose_forces=decomp)
        assert out["stress"].requires_grad
        (grad_cell,) = torch.autograd.grad(out["stress"][0], g.cell)
        assert abs(float(grad_cell[0, 0]) - fd) < 1e-6, f"decomp={decomp}: {float(grad_cell[0, 0])} vs {fd}"


def test_p1_pxd_world_aliases_and_calculator_scf_outputs():
    """P1-5: PxDWorldModel(config=PxDWorldConfig()) works and calculator exports SCF keys."""
    from pxd_world import PxDWorldCalculator, PxDWorldConfig, PxDWorldModel

    default_model = PxDWorldModel(config=PxDWorldConfig())
    assert isinstance(default_model, PxDSCFModel)
    assert hasattr(default_model, "wannier_head")

    model = _model(drive=0.14, tol=1e-12)
    atoms = make_compressed_h3s_hydride()
    calc = PxDWorldCalculator(model=model, dtype=torch.float64, decompose_forces=True)
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    for key in ("energy_scf_relax", "scf_converged", "scf_iters", "scf_residual_rms", "forces_scf_relax"):
        assert key in calc.results, f"missing {key} in calculator results"
    assert calc.results["scf_converged"] is True
    assert calc.results["energy_scf_relax"] < 0.0
    assert calc.results["forces_scf_relax"].shape == (len(atoms), 3)


def test_p1_trainer_rejects_validation_sample_step():
    """P1-7: AsymmetricEPCTrainer.step_sample rejects non-train split samples."""
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    atoms = make_compressed_h3s_hydride()
    val_sample = HydrideSample(
        sample_id="val_0",
        atoms=atoms,
        energy=0.0,
        forces=np.zeros((len(atoms), 3), dtype=np.float64),
        stress=np.zeros(6, dtype=np.float64),
        split="val",
    )
    train_sample = HydrideSample(
        sample_id="train_0",
        atoms=atoms,
        energy=0.0,
        forces=np.zeros((len(atoms), 3), dtype=np.float64),
        stress=np.zeros(6, dtype=np.float64),
        split="train",
    )
    model = _model(drive=0.14, tol=1e-12)
    trainer = AsymmetricEPCTrainer(model, [train_sample, val_sample], EPCTrainConfig(epochs=1), dtype=torch.float64)
    with pytest.raises(ValueError, match="split='val'"):
        trainer.step_sample("val_0")


def test_p1_default_require_convergence_and_warm_start_guard(tmp_path):
    """P1-4 & P1-6: require_convergence defaults to True; plain EPC ckpt needs allow_warm_start=True."""
    assert VariationalSCFConfig().require_convergence is True

    epc = PxDEPCModel(PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6, flow_solver="euler"))
    epc_ckpt = tmp_path / "plain_epc.pt"
    epc.save_checkpoint(epc_ckpt)

    with pytest.raises(ValueError, match="allow_warm_start=True"):
        PxDSCFModel.from_checkpoint(epc_ckpt)

    warm = PxDSCFModel.from_checkpoint(epc_ckpt, allow_warm_start=True)
    assert isinstance(warm, PxDSCFModel)
    with pytest.raises(ValueError, match="allow_epc_only=True"):
        warm.load_epc_checkpoint(epc_ckpt)
