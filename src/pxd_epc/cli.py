"""Command-line entry points for PxD-EPC training and joint E/F/stress/CHGCAR inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

from ase.io import read as ase_read
import numpy as np
import torch

from .graph import build_crystal_graph
from .model import EV_A3_TO_GPA, PxDEPCConfig, PxDEPCModel, _SCFCheckpointError, _wannier_k_grid
from .trainer import AsymmetricEPCTrainer, EPCTrainConfig, load_samples_from_manifest
from .variational_scf import PxDSCFModel, VariationalSCFConfig
from .vasp_io import compute_sad_from_potcar, write_chgcar
from .wannier_epw import (
    MissingWannierValenceError,
    bloch_eigvalsh_fast,
    compute_epw_tc_and_conductivity,
    enumerate_lattice_r_vectors,
    parse_valence_spec,
    solve_fermi_level,
    write_wannier90_hr,
)


def _load_checkpoint_auto(
    ckpt_path: str | Path,
    *,
    eqv3_checkpoint: str | Path | None = None,
    eden_yaml_path: str | Path | None = None,
    reinit_dead_screening: bool = False,
    config_overrides: dict[str, object] | None = None,
    device: str | torch.device = "cpu",
):
    """Dispatch checkpoints safely to PxDSCFModel (when SCF metadata is present) or PxDEPCModel."""
    options = dict(
        eqv3_checkpoint=eqv3_checkpoint,
        eden_yaml_path=eden_yaml_path,
        reinit_dead_screening=reinit_dead_screening,
        config_overrides=config_overrides,
        device=device,
    )
    # Let the model reader own checkpoint I/O. Retry only its explicit SCF
    # signal, propagating corrupt payloads and config errors unchanged.
    try:
        return PxDEPCModel.from_checkpoint(ckpt_path, **options)
    except _SCFCheckpointError:
        pass
    return PxDSCFModel.from_checkpoint(ckpt_path, **options)


def train_main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Fine-tune closed-loop PxD-EPC on hydride superconductor VASP manifests"
    )
    ap.add_argument("--manifest", required=True, help="Path to dataset JSON manifest")
    ap.add_argument("-o", "--output", required=True, help="Output PxD-EPC checkpoint (.pt)")
    ap.add_argument("--eqv3", default=None, help="EqV3 OMat-G or fine-tuned EqV3 checkpoint")
    ap.add_argument(
        "--pxd-weights",
        default=None,
        help="Warm-start Bridge/Decoder from upstream PxD-Bridge-Uni or FlowRefiner (.pt)",
    )
    ap.add_argument(
        "--resume-ckpt",
        default=None,
        help="Resume / fine-tune from an existing full PxD-EPC checkpoint (.pt)",
    )
    ap.add_argument(
        "--reinit-dead-screening",
        action="store_true",
        help="When resuming from a v0.1.0 checkpoint with all-zero field receivers, unlock screening receivers",
    )
    ap.add_argument("--eden-yaml", default=None, help="Path to eden-readout.yaml if using EdenGNN")
    ap.add_argument(
        "--eqv3-mode",
        choices=["frozen", "top_blocks", "full"],
        default=None,
        help="EqV3 backbone fine-tuning scope (defaults to 'frozen' for new runs, or saved config on --resume-ckpt)",
    )
    ap.add_argument(
        "--flow-steps",
        type=int,
        default=None,
        help="FlowRefiner ODE steps (defaults to 2 for new runs, or saved config on --resume-ckpt)",
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--probes", type=int, default=1024)
    ap.add_argument("--bridge-lr", type=float, default=1e-4)
    ap.add_argument("--epc-lr", type=float, default=2e-4)
    ap.add_argument(
        "--sadl-weight",
        type=float,
        default=0.0,
        help="Opt-in PxD-SADL supply-demand regularizer weight (default 0.0 = disabled)",
    )
    ap.add_argument("--sadl-gamma", type=float, default=9.0)
    ap.add_argument("--sadl-ridge", type=float, default=1e-3)
    ap.add_argument(
        "--sadl-demand",
        type=float,
        default=None,
        help="Optional fixed demand target in (0, 1); default None uses adaptive endpoint demand",
    )
    ap.add_argument("--sadl-buffer-frames", type=int, default=8)
    ap.add_argument(
        "--sadl-diagnostics-out",
        default=None,
        help="Optional JSON path to export supply-demand diagnostics across populated splits",
    )
    ap.add_argument(
        "--variational-scf",
        action="store_true",
        help="Wrap model in PxD-SCF-v1 true variational multipole SCF (PxDSCFModel / PxDWorldModel)",
    )
    ap.add_argument("--scf-max-iters", type=int, default=30)
    ap.add_argument("--scf-tol", type=float, default=None)
    ap.add_argument("--eta-min", type=float, default=0.25)
    ap.add_argument("--drive-init-scale", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--metrics-out", default=None, help="Optional JSON history output")
    args = ap.parse_args(argv)

    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    out_paths = [
        (flag, Path(val).resolve())
        for flag, val in (
            ("--output", args.output),
            ("--metrics-out", args.metrics_out),
            ("--sadl-diagnostics-out", args.sadl_diagnostics_out),
        )
        if val is not None
    ]
    seen_out: dict[Path, str] = {}
    for flag, resolved in out_paths:
        if resolved in seen_out:
            raise ValueError(
                f"Output path collision between {seen_out[resolved]} and {flag}: {resolved}"
            )
        seen_out[resolved] = flag

    if args.pxd_weights and args.resume_ckpt:
        raise ValueError("Specify at most one of --pxd-weights (upstream Bridge warm-start) or --resume-ckpt (full PxD-EPC checkpoint).")

    scf_cfg = VariationalSCFConfig(
        eta_min=args.eta_min,
        drive_init_scale=args.drive_init_scale,
        max_scf_iters=args.scf_max_iters,
        scf_tol=args.scf_tol,
    )

    if args.resume_ckpt:
        overrides: dict[str, object] = {}
        if args.eqv3_mode is not None:
            overrides["eqv3_train_mode"] = args.eqv3_mode
        if args.flow_steps is not None:
            overrides["flow_steps"] = int(args.flow_steps)
        model = _load_checkpoint_auto(
            args.resume_ckpt,
            eqv3_checkpoint=args.eqv3,
            eden_yaml_path=args.eden_yaml,
            reinit_dead_screening=args.reinit_dead_screening,
            config_overrides=overrides or None,
            device=args.device,
        )
        if args.variational_scf and not isinstance(model, PxDSCFModel):
            model = PxDSCFModel(model, scf_config=scf_cfg)
        print(
            f"Resumed checkpoint {args.resume_ckpt} ({type(model).__name__}, "
            f"reinit_dead_screening={args.reinit_dead_screening}, "
            f"eqv3_mode={model.config.eqv3_train_mode}, flow_steps={model.config.flow_steps})",
            flush=True,
        )
    else:
        cfg = PxDEPCConfig(
            flow_steps=2 if args.flow_steps is None else int(args.flow_steps),
            backbone_type="eqv3" if args.eqv3 else "standalone",
            eqv3_train_mode=args.eqv3_mode or "frozen",
            decoder_type="edengnn" if args.eden_yaml else "native",
        )
        base_model = PxDEPCModel(
            config=cfg,
            eqv3_checkpoint=args.eqv3,
            eden_yaml_path=args.eden_yaml,
            device=args.device,
        )
        if args.pxd_weights:
            info = base_model.load_pxd_bridge_checkpoint(args.pxd_weights)
            print(f"Warm-started from {args.pxd_weights}: {info}", flush=True)
        model = PxDSCFModel(base_model, scf_config=scf_cfg) if args.variational_scf else base_model

    samples = load_samples_from_manifest(args.manifest)
    tcfg = EPCTrainConfig(
        epochs=args.epochs,
        probes_per_step=args.probes,
        bridge_lr=args.bridge_lr,
        epc_lr=args.epc_lr,
        sadl_weight=args.sadl_weight,
        sadl_gamma=args.sadl_gamma,
        sadl_ridge=args.sadl_ridge,
        sadl_demand=args.sadl_demand,
        sadl_buffer_frames=args.sadl_buffer_frames,
    )
    model_dtype = next(model.bridge.parameters()).dtype
    trainer = AsymmetricEPCTrainer(model=model, samples=samples, config=tcfg, dtype=model_dtype)
    history = trainer.fit(save_path=args.output)

    if args.metrics_out:
        Path(args.metrics_out).write_text(
            json.dumps(history, indent=2, allow_nan=False), encoding="utf-8"
        )
    if args.sadl_diagnostics_out:
        if Path(args.output).is_file():
            model.load_epc_checkpoint(args.output)
        diag_payload = {
            sp: trainer.diagnose_supply_demand(sp)
            for sp in ("train", "val", "test")
            if getattr(trainer, f"{sp}_ids")
        }
        Path(args.sadl_diagnostics_out).write_text(
            json.dumps(diag_payload, indent=2, allow_nan=False), encoding="utf-8"
        )
    print(f"Saved best {type(model).__name__} checkpoint to {args.output}", flush=True)


class _EPWKMeshAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if values == ["auto"]:
            setattr(namespace, self.dest, "auto")
            return
        try:
            mesh = [int(value) for value in values]
        except ValueError:
            mesh = []
        if len(mesh) != 3:
            raise argparse.ArgumentError(self, "expected 'auto' or three integers")
        setattr(namespace, self.dest, tuple(mesh))


def _add_auto_fermi_args(ap, *, epw=False):
    ap.add_argument("--nelect", type=float, help="Active Wannier electrons per input cell")
    ap.add_argument("--valence", help="Active Wannier electrons per atom, e.g. Ca=2,H=1")
    default_k = "14 14 14" if epw else "12 12 12"
    ap.add_argument(
        "--kmesh", nargs="+", action=_EPWKMeshAction, metavar="K",
        help=f"Three positive integers KX KY KZ (default {default_k}), or auto for vacuum-aware sampling",
    )
    ap.add_argument(
        "--fermi-scheme", choices=["gaussian", "fermi-dirac", "methfessel-paxton"],
        help="Automatic Fermi occupation scheme (default gaussian, MP order 1)",
    )
    ap.add_argument(
        "--fermi-smearing", type=float,
        help="Automatic Fermi SIGMA in eV (default 0.20, Fermi-Dirac uses kBT)",
    )


def _validate_wannier_args(args, *, epw):
    inputs = {
        Path(value).resolve() for name, value in vars(args).items()
        if value and name in ("structure", "ckpt", "eqv3", "eden_yaml", "potcar")
    }
    outputs = [
        Path(value).resolve() for name, value in vars(args).items()
        if value and name.endswith("_out")
    ]
    if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
        raise ValueError("Use distinct output paths for --hr-out, --json-out and other exports, separate from inputs.")
    auto = any(x is not None for x in (
        args.nelect, args.valence, args.fermi_scheme, args.fermi_smearing
    ))
    if not epw and not args.hr_out and (auto or args.kmesh is not None):
        raise ValueError("Wannier auto-Fermi options and --kmesh require --hr-out.")
    if epw and args.fermi is not None:
        if not np.isfinite(args.fermi) or auto:
            raise ValueError("--fermi must be finite and cannot be combined with auto-Fermi options.")
    if args.nelect is not None and args.valence is not None:
        raise ValueError("Supply only one of --nelect and --valence.")
    if args.valence is not None:
        args.valence = parse_valence_spec(args.valence)
    if args.kmesh is None:
        args.kmesh = (14, 14, 14) if epw else [12, 12, 12]
    if args.fermi_scheme is None:
        args.fermi_scheme = "gaussian"
    if args.fermi_smearing is None:
        args.fermi_smearing = 0.20
    for name in ("nelect", "kmesh", "fermi_smearing", "supercell", "temps", "smearing", "grid"):
        value = getattr(args, name, None)
        if name == "kmesh" and value == "auto":
            continue
        if value is not None and not np.all(np.isfinite(value) & (np.asarray(value) > 0)):
            raise ValueError(f"--{name.replace('_', '-')} requires finite positive values.")


def predict_main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Simultaneously predict E, F, stress (GPa), N(E_F), and VASP CHGCAR"
    )
    ap.add_argument("structure", help="Input POSCAR / CIF / VASP structure")
    ap.add_argument("--ckpt", required=True, help="Trained PxD-EPC checkpoint (.pt)")
    ap.add_argument("--eqv3", default=None, help="EqV3 checkpoint if backbone_type='eqv3'")
    ap.add_argument("--eden-yaml", default=None, help="eden-readout.yaml if decoder_type='edengnn'")
    ap.add_argument("--potcar", default=None, help="PAW POTCAR (e.g. La + H_h) for total valence CHGCAR")
    ap.add_argument("--grid", nargs=3, type=int, default=None, metavar=("NX", "NY", "NZ"))
    ap.add_argument("--chgcar-out", default=None, help="Output total valence FFT-grid VASP5 CHGCAR(.gz) (requires --grid and --potcar)")
    ap.add_argument("--deform-chgcar-out", default=None, help="Output deformation density (rho - SAD) VASP5 CHGCAR(.gz) (requires --grid)")
    ap.add_argument("--hr-out", default=None, help="Optional output Wannier90 wannier90_hr.dat (requires Wannier head in checkpoint)")
    _add_auto_fermi_args(ap.add_argument_group("Automatic Fermi energy with --hr-out"))
    ap.add_argument("--json-out", default=None, help="Output JSON with E, F, stress, decomposition")
    ap.add_argument("--decompose-forces", action="store_true", help="Isolate density-feedback EPC forces")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    _validate_wannier_args(args, epw=False)
    if (args.chgcar_out or args.deform_chgcar_out) and args.grid is None:
        raise ValueError("Exporting --chgcar-out or --deform-chgcar-out requires --grid NX NY NZ.")
    if args.chgcar_out and not args.potcar:
        raise ValueError(
            "--chgcar-out exports total valence density and requires --potcar for PAW SAD reconstruction. "
            "To export deformation density (rho - SAD) without a POTCAR, use --deform-chgcar-out."
        )

    model = _load_checkpoint_auto(
        args.ckpt,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    if args.hr_out and model.wannier_head is None:
        raise RuntimeError(
            f"--hr-out requested, but checkpoint {args.ckpt} does not contain an EquivariantWannierHead."
        )
    model.eval()
    cfg = model.config

    atoms = ase_read(args.structure)
    model_dtype = next(model.bridge.parameters()).dtype
    graph = build_crystal_graph(atoms, cutoff=cfg.cutoff, device=args.device, dtype=model_dtype)
    res = model.forward_graph(
        graph,
        compute_forces=True,
        compute_stress=True,
        decompose_forces=args.decompose_forces,
    )

    stress_voigt_gpa = res["stress"].detach().cpu().numpy() * EV_A3_TO_GPA
    hydrostatic_p_gpa = -float(np.mean(stress_voigt_gpa[:3]))

    report = dict(
        energy_eV=float(res["energy"].detach().item()),
        energy_base_eV=float(res["energy_base"].detach().item()),
        energy_epc_eV=float(res["energy_epc"].detach().item()),
        energy_screen_eV=float(res["energy_screen"].detach().item()),
        pressure_GPa=hydrostatic_p_gpa,
        stress_voigt_GPa=stress_voigt_gpa.tolist(),
        k_tf_invA=float(res["k_tf"].detach().item()),
        dos_ef_states_per_eV=float(res["dos_ef"].detach().item()) if "dos_ef" in res else None,
        forces_eV_A=res["forces"].detach().cpu().numpy().tolist(),
        charges_e=res["charges"].detach().cpu().numpy().tolist(),
    )
    if "energy_scf_relax" in res:
        report["energy_scf_relax_eV"] = float(res["energy_scf_relax"].detach().item())
        report["scf_converged"] = bool(res["scf_converged"])
        report["scf_iters"] = int(res["scf_iters"])
        report["scf_residual_rms"] = float(res["scf_residual_rms"].detach().item())
    if args.decompose_forces:
        report["forces_base_eV_A"] = res["forces_base"].detach().cpu().numpy().tolist()
        report["forces_epc_direct_eV_A"] = (
            res["forces_epc_direct"].detach().cpu().numpy().tolist()
        )
        report["forces_coeff_feedback_eV_A"] = (
            res["forces_coeff_feedback"].detach().cpu().numpy().tolist()
        )
        report["forces_density_feedback_eV_A"] = (
            res["forces_density_feedback"].detach().cpu().numpy().tolist()
        )
        report["forces_screen_feedback_eV_A"] = (
            res["forces_screen_feedback"].detach().cpu().numpy().tolist()
        )
        report["forces_latent_electronic_eV_A"] = (
            res["forces_latent_electronic"].detach().cpu().numpy().tolist()
        )
        report["forces_electronic_joint_eV_A"] = (
            res["forces_electronic_joint"].detach().cpu().numpy().tolist()
        )

    if args.grid is not None:
        shape = tuple(args.grid)
        vol = abs(float(np.linalg.det(atoms.cell.array)))
        deform = model.predict_grid_density(
            atoms, grid_shape=shape, coeff=res["coeff"].detach()
        )
        report["deform_integrated_electrons"] = float(deform.mean() * vol)
        if args.deform_chgcar_out:
            write_chgcar(
                args.deform_chgcar_out,
                atoms,
                deform,
                comment="PxD-EPC predicted valence deformation density (rho - SAD, FFT grid only)",
            )
            report["deform_chgcar_out"] = str(args.deform_chgcar_out)
        if args.chgcar_out:
            sad, pot_nelect = compute_sad_from_potcar(atoms, shape, args.potcar)
            total_rho = sad + deform
            int_nelect = float(total_rho.mean() * vol)
            write_chgcar(
                args.chgcar_out,
                atoms,
                total_rho,
                comment="PxD-EPC predicted pseudo-valence charge density (FFT grid only, no PAW augmentation blocks)",
            )
            report["chgcar_out"] = str(args.chgcar_out)
            report["chgcar_grid_only_no_paw_aug"] = True
            report["potcar_nelect"] = float(pot_nelect)
            report["integrated_nelect"] = int_nelect
            report["electron_count_diff"] = float(int_nelect - pot_nelect)

    if args.hr_out:
        r_v, deg_v = enumerate_lattice_r_vectors(
            atoms.cell.array, cutoff=model.wannier_head.tb_cutoff, pos=atoms.positions
        )
        with torch.no_grad():
            hr_t = model.wannier_head(
                res["h_1"].detach(),
                res["flow_info"]["s_1"].detach(),
                graph.z,
                graph.pos,
                graph.cell,
                r_v,
            )
        report["hr_out"] = str(args.hr_out)
        report["num_wann"] = int(hr_t.shape[-1])
        report["nrpts"] = int(hr_t.shape[0])
        report["wannier_fermi_aligned"] = model.wannier_head.basis_spec.fermi_aligned
        try:
            if args.nelect is not None:
                ne_w = float(args.nelect)
                f_src = "auto_nelect_override"
            else:
                ne_w, v_src = model.wannier_head.basis_spec.wannier_electrons_for_z(
                    atoms.numbers, valence_override=args.valence
                )
                f_src = f"auto_{v_src}"
        except MissingWannierValenceError as exc:
            if args.valence is not None:
                raise
            warnings.warn(f"Exporting H(R) without automatic Fermi energy. {exc}", stacklevel=2)
            report["wannier_fermi_source"] = "unavailable"
            report["wannier_fermi_eV"] = None
        else:
            resolved_mesh, grid = _wannier_k_grid(args.kmesh, atoms=atoms)
            batch = max(1, 2_000_000 // hr_t.shape[-1] ** 2)
            eigs = torch.cat([
                bloch_eigvalsh_fast(hr_t, r_v, deg_v, grid[start:start + batch])
                for start in range(0, len(grid), batch)
            ])
            ef_est = solve_fermi_level(
                eigs, nelect_wannier=ne_w, smearing_eV=args.fermi_smearing, scheme=args.fermi_scheme
            )
            report["wannier_k_mesh"] = list(resolved_mesh)
            report["wannier_fermi_solver"] = ef_est
            report["wannier_fermi_eV"] = ef_est["fermi_eV"]
            report["wannier_fermi_source"] = f_src
            report["wannier_nelect"] = ne_w
        write_wannier90_hr(args.hr_out, r_v, deg_v, hr_t.cpu().numpy())

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
    print(
        f"E_tot={report['energy_eV']:.6f} eV (dE_epc={report['energy_epc_eV']:.6f}, "
        f"E_scr={report['energy_screen_eV']:.6f}) | P={hydrostatic_p_gpa:.2f} GPa | "
        f"k_TF={report['k_tf_invA']:.3f} A^-1",
        flush=True,
    )


def epw_main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="GPU-capable folded-Gamma PxD-EPW T_c and isotropic Allen-Ziman relaxation transport"
    )
    ap.add_argument("structure", help="Input POSCAR / CIF / VASP structure")
    ap.add_argument("--ckpt", required=True, help="Trained PxD-ERC-Wannier checkpoint (.pt)")
    ap.add_argument(
        "--fermi",
        type=float,
        default=None,
        help="E_F in eV relative to the predicted H(R) energy zero (omit to solve automatically)",
    )
    _add_auto_fermi_args(ap, epw=True)
    ap.add_argument("--eqv3", default=None, help="EqV3 checkpoint if backbone_type='eqv3'")
    ap.add_argument("--eden-yaml", default=None, help="eden-readout.yaml if decoder_type='edengnn'")
    ap.add_argument("--supercell", nargs=3, type=int, default=[1, 1, 1], metavar=("SX", "SY", "SZ"))
    ap.add_argument("--temps", nargs="+", type=float, default=[100.0, 200.0, 300.0])
    ap.add_argument("--smearing", type=float, default=0.20, help="Fermi-surface Gaussian VASP SIGMA (eV)")
    ap.add_argument("--hr-out", default=None, help="Export predicted wannier90_hr.dat for the calculation cell")
    ap.add_argument("--json-out", default=None, help="Optional JSON output file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    _validate_wannier_args(args, epw=True)

    model = _load_checkpoint_auto(
        args.ckpt,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    if model.wannier_head is None:
        raise RuntimeError(f"Checkpoint {args.ckpt} does not contain a trained EquivariantWannierHead.")

    atoms = ase_read(args.structure)
    report = compute_epw_tc_and_conductivity(
        model,
        model.wannier_head,
        atoms,
        fermi_eV=args.fermi,
        k_mesh=args.kmesh,
        supercell=tuple(args.supercell),
        temperatures_K=tuple(args.temps),
        fs_smearing_eV=args.smearing,
        nelect_wannier=args.nelect,
        valence_override=args.valence,
        fermi_scheme=args.fermi_scheme,
        fermi_smearing_eV=args.fermi_smearing,
        return_dynamical_cache=bool(args.hr_out),
    )
    report["fermi_aligned"] = model.wannier_head.basis_spec.fermi_aligned
    if args.hr_out:
        cache = report.pop("_dynamical_cache")
        write_wannier90_hr(args.hr_out, cache.r_vectors, cache.deg, cache.hr.cpu().numpy())
        report["hr_out"] = str(args.hr_out)
        report["num_wann"] = int(cache.hr.shape[-1])
        report["nrpts"] = len(cache.r_vectors)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )

    tc10 = report["superconductivity"]["mu_star_0.10"]
    tr_last = report["epc_conductivity_vs_T"][-1]
    sigma, rho = tr_last["sigma_isotropic_S_m"], tr_last["resistivity_uOhm_cm"]
    transport = (
        f"sigma({tr_last['temperature_K']:.0f}K)={sigma:.3e} S/m | "
        f"rho({tr_last['temperature_K']:.0f}K)={rho:.2f} uOhm*cm"
        if sigma is not None and rho is not None
        else f"transport={tr_last['transport_status']}"
    )
    print(
        f"E_F={report['fermi_eV']:.4f} eV ({report['fermi_source']}) | "
        f"lambda={tc10['lambda_epc']:.3f} | omega_log={tc10['omega_log_meV']:.1f} meV | "
        f"T_c(mu*=0.10)={tc10['tc_allen_dynes_K']:.1f} K | "
        f"{transport}",
        flush=True,
    )
