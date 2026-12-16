"""Unified Closed-Loop PxD-EPC Model & ASE Calculator.

Implements bidirectional electron-phonon coupling:
    R -> (X+, X-) -> ScreenedFlowBridge (SCF + Thomas-Fermi Screening) -> c_rho(R)
      -> E_tot(R) = E_base(R) + Delta E_epc(R, c_rho(R)) + E_screen(R, q(R), p(R))
      -> F_I = -dE_tot / dR_I,   stress = (1 / Omega) * dE_tot / d(strain)

Includes diagnostic Hellmann-Feynman / EPC force decomposition (`decompose_forces=True`)
that isolates the explicit density-redistribution force `-sum_J (dE/dc_J) * (dc_J/dR_I)`
from the frozen-density geometric restoring force `-dE/dR|_{c_rho fixed}`!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
import numpy as np
import torch
from torch import nn

from .backbone import EqV3DifferentiableBackbone, StandaloneDualParityBackbone
from .epc_functional import EPCFunctionalHead, FermiDOSHead
from .flow_epc import (
    EdenMultipoleDecoderWrapper,
    NativeMultipoleDecoder,
    ScreenedFlowBridge,
)
from .graph import DifferentiableCrystalGraph, ProbeMesh, build_crystal_graph
from .physical_basis import AnalyticalPhysicalBasisDecoder

if TYPE_CHECKING:
    from .variational_scf import PxDSCFModel

# 1 eV / A^3 = 160.21766208 GPa
EV_A3_TO_GPA = 160.21766208


@dataclass
class PxDEPCConfig:
    width: int = 64
    use_odd: bool = True
    cutoff: float = 4.0
    flow_steps: int = 2
    flow_channels: int = 24
    flow_solver: str = "heun"
    g_cutoff: float = 4.5
    smearing: float = 0.35
    init_k_tf: float = 1.25
    epc_hidden_dim: int = 96
    epc_use_latent: bool = True
    enable_dos_head: bool = True
    backbone_type: str = "standalone"  # "eqv3" or "standalone"
    eqv3_train_mode: str = "frozen"  # "frozen", "top_blocks", or "full"
    eqv3_unfreeze_top_k: int = 2
    decoder_type: str = "native"  # "native", "edengnn" or "analytical_paw"
    n_shells: int = 3
    basis_cutoff: float | None = None  # the bridge retains its own neighbor cutoff
    orthogonal_basis: bool = False


FORWARD_CONFIG_KEYS = (
    "width",
    "use_odd",
    "cutoff",
    "flow_steps",
    "flow_channels",
    "flow_solver",
    "g_cutoff",
    "smearing",
    "init_k_tf",
    "epc_hidden_dim",
    "epc_use_latent",
    "enable_dos_head",
    "backbone_type",
    "decoder_type",
    "n_shells",
    "basis_cutoff",
    "orthogonal_basis",
)

_CHECKPOINT_MODULES = (
    "bridge", "decoder", "epc_head", "dos_head", "wannier_head",
    "standalone_backbone", "potcar_ref", "eqv3_finetuned",
)


def _check_checkpoint_tensors(payload, path, *, saving=False, dtype=None):
    for module in _CHECKPOINT_MODULES:
        if module not in payload:
            continue
        if not isinstance(payload[module], dict):
            raise ValueError(f"Invalid '{module}' state_dict in checkpoint {path}.")
        for key, value in payload[module].items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Expected tensor '{module}.{key}' in checkpoint {path}.")
            if dtype == torch.float32 and value.dtype == torch.float64:
                # Finite FP64 values outside FP32 range also become invalid
                # when the caller explicitly asks for a lower precision.
                value = value.float()
            if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
                action = "save" if saving else "load"
                raise RuntimeError(
                    f"Refusing to {action} checkpoint {path}: non-finite tensor '{module}.{key}'."
                )


def _wannier_k_grid(k_mesh, atoms: Atoms | None = None) -> tuple[tuple[int, int, int], np.ndarray]:
    from .wannier_epw import _mesh3, auto_epw_k_mesh

    if k_mesh is None or (isinstance(k_mesh, str) and k_mesh == "auto"):
        if atoms is None:
            raise ValueError("atoms is required when k_mesh='auto'.")
        mesh = auto_epw_k_mesh(atoms)
    else:
        mesh = _mesh3(k_mesh, "k_mesh")
    return mesh, np.indices(mesh, dtype=np.float64).reshape(3, -1).T / mesh


def _sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sym_tensor_to_voigt(stress_3x3: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 symmetric stress tensor to ASE Voigt 6-vector (xx, yy, zz, yz, xz, xy)."""
    s = 0.5 * (stress_3x3 + stress_3x3.transpose(0, 1))
    return torch.stack([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])


class _SCFCheckpointError(ValueError):
    """The checkpoint requires the variational model loader."""


class PxDEPCModel(nn.Module):
    """Closed-loop O(3)-equivariant electron-phonon coupled potential & density model."""

    def __init__(
        self,
        config: PxDEPCConfig | None = None,
        eqv3_checkpoint: str | Path | None = None,
        eden_yaml_path: str | Path | None = None,
        strict_eqv3_sha256: bool = False,
        device: str | torch.device = "cpu",
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
    ):
        super().__init__()
        self.config = config or PxDEPCConfig()
        self.dev = torch.device(device)
        self._init_provenance: dict[str, Any] = dict(
            eqv3_sha256=_sha256_file(eqv3_checkpoint),
            eden_yaml_sha256=_sha256_file(eden_yaml_path),
        )
        self._config_overrides: dict[str, tuple[Any, Any]] = {}
        self._loaded_eqv3_finetuned_keys: set[str] = set()
        self._base_eqv3_state: dict[str, torch.Tensor] = {}
        self._base_potcar_ref_state: dict[str, torch.Tensor] = {}

        if self.config.backbone_type == "eqv3":
            if eqv3_checkpoint is None:
                raise ValueError("backbone_type='eqv3' requires `eqv3_checkpoint`")
            self.backbone = EqV3DifferentiableBackbone(
                checkpoint_path=eqv3_checkpoint,
                device=self.dev,
                strict_sha256=strict_eqv3_sha256,
                train_mode=self.config.eqv3_train_mode,
                unfreeze_top_k=self.config.eqv3_unfreeze_top_k,
            )
            if hasattr(self.backbone, "model"):
                self._base_eqv3_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.backbone.model.state_dict().items()
                }
            if hasattr(self.backbone, "potcar_ref"):
                self._base_potcar_ref_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.backbone.potcar_ref.state_dict().items()
                }
        else:
            self.backbone = StandaloneDualParityBackbone(
                channels=128, cutoff=self.config.cutoff
            )

        self.bridge = ScreenedFlowBridge(
            width=self.config.width,
            use_odd=self.config.use_odd,
            cutoff=self.config.cutoff,
            flow_steps=self.config.flow_steps,
            flow_channels=self.config.flow_channels,
            flow_solver=self.config.flow_solver,
            g_cutoff=self.config.g_cutoff,
            smearing=self.config.smearing,
            init_k_tf=self.config.init_k_tf,
        )

        if physical_basis is not None or self.config.decoder_type == "analytical_paw":
            self.bind_physical_basis(
                physical_basis if physical_basis is not None
                else AnalyticalPhysicalBasisDecoder(
                    n_shells=self.config.n_shells,
                    cutoff=self.config.cutoff if self.config.basis_cutoff is None else self.config.basis_cutoff,
                    orthogonal=self.config.orthogonal_basis,
                )
            )
        elif self.config.n_shells != 3 or self.config.orthogonal_basis or self.config.basis_cutoff is not None:
            raise ValueError("Custom radial shells require decoder_type='analytical_paw'")
        elif self.config.decoder_type == "edengnn":
            if eden_yaml_path is None:
                raise ValueError("decoder_type='edengnn' requires `eden_yaml_path`")
            self.decoder = EdenMultipoleDecoderWrapper(Path(eden_yaml_path))
        else:
            self.decoder = NativeMultipoleDecoder(
                n_shells=3, cutoff=self.config.cutoff, n_rbf=8
            )

        self.epc_head = EPCFunctionalHead(
            n_shells=self.config.n_shells,
            l_max=6,
            cutoff=self.config.cutoff,
            n_rbf=8,
            hidden_dim=self.config.epc_hidden_dim,
            use_latent=self.config.epc_use_latent,
        )
        self.dos_head = (
            FermiDOSHead(n_shells=self.config.n_shells, l_max=6) if self.config.enable_dos_head else None
        )
        self.wannier_head: Any = None
        self.to(self.dev)

    def bind_physical_basis(self, basis: AnalyticalPhysicalBasisDecoder) -> None:
        """Replace the readout, including screening in all bridge flow stages."""
        if basis.l_max != 6:
            raise ValueError("EPC and SCF require l_max=6")
        if hasattr(self, "epc_head") and self.epc_head.n_shells != basis.n_shells:
            raise ValueError("Construct the model with physical_basis= to change the EPC shell count")
        self.config = replace(
            self.config, decoder_type="analytical_paw", n_shells=basis.n_shells,
            basis_cutoff=basis.cutoff, orthogonal_basis=basis.orthogonal,
        )
        self.decoder = basis.to(self.dev)
        if basis.orthogonal:
            self.bridge.flow_refiner.enable_multipole_head(basis.n_shells)
        else:
            self.bridge.flow_refiner.multipole_head = None
        hartree = self.bridge.flow_refiner.hartree
        hartree.q_proj.requires_grad_(False)
        hartree.p_proj.requires_grad_(False)

    @property
    def physical_basis(self) -> AnalyticalPhysicalBasisDecoder | None:
        return self.decoder if isinstance(self.decoder, AnalyticalPhysicalBasisDecoder) else None

    def _apply(self, fn, recurse=True):
        # Module.to(), cuda(), cpu() and dtype conversions all use _apply.
        super()._apply(fn, recurse=recurse)
        self.dev = next(self.bridge.parameters()).device
        if isinstance(self.backbone, EqV3DifferentiableBackbone):
            self.backbone.dev = self.dev
            # fairchem keeps these modules in ordinary dictionaries.
            for attr in ("normalizers", "elementrefs"):
                for module in getattr(self.backbone, attr, {}).values():
                    if isinstance(module, nn.Module):
                        module._apply(fn)
        return self

    def _inference_dtype(self, dtype=None):
        actual = next(self.bridge.parameters()).dtype
        if dtype is not None and dtype != actual:
            raise ValueError(
                f"Inference dtype={dtype} conflicts with model dtype={actual}. "
                "Move the complete model to the requested dtype first."
            )
        return actual

    def attach_wannier_head(
        self,
        basis_spec,
        tb_cutoff: float = 5.8,
        n_rbf: int = 12,
        edge_hidden: int = 96,
        *,
        local_context_only: bool = False,
    ):
        """Attach an O(3)-equivariant Wannier Hamiltonian head to this `PxDEPCModel`."""
        from .wannier_epw import EquivariantWannierHead

        head = EquivariantWannierHead(
            basis_spec, tb_cutoff, n_rbf, edge_hidden, local_context_only=local_context_only
        )
        self.wannier_head = self._place_wannier_head(head)
        return self.wannier_head

    def _place_wannier_head(self, head):
        # Keep the top-level Wigner and RBF buffers at their stored precision.
        # The forward pass casts these constants at the point of use.
        for child in head.children():
            child.to(dtype=self._inference_dtype())
        return head.to(device=self.dev).train(self.training)

    def load_pxd_bridge_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Warm-start Bridge (and EdenGNN decoder if active) from a PxD-Bridge / Flow checkpoint.

        Because ScreenedHartreeLayer and EPCFunctionalHead output projections are initialized
        to zero, step-0 density predictions match PxD-Bridge identically AND step-0 forces
        match the pretrained EqV3 backbone identically!
        """
        state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and (
            "epc_head" in state
            or "wannier_head" in state
            or "wannier_meta" in state
            or ("decoder" in state and "config" in state)
        ):
            raise ValueError(
                f"Checkpoint {ckpt_path} is a full PxD-EPC checkpoint (contains 'epc_head'/'decoder'), "
                "not an upstream PxD-Bridge checkpoint. Passing a full PxD-EPC checkpoint to "
                "`load_pxd_bridge_checkpoint` would skip 'decoder'/'epc_head' and overwrite screening "
                "field-injection receivers. Use `PxDEPCModel.from_checkpoint(..., reinit_dead_screening=True)` "
                "or `model.load_epc_checkpoint(...)` instead."
            )
        bridge_sd = state.get("bridge", state) if isinstance(state, dict) else state
        if isinstance(bridge_sd, dict) and any(
            k.startswith("flow_refiner.hartree.") for k in bridge_sd
        ):
            raise ValueError(
                f"Checkpoint {ckpt_path} contains PxD-EPC ScreenedHartreeLayer weights rather than "
                "upstream PxD-Bridge weights; load it via `PxDEPCModel.from_checkpoint` or `load_epc_checkpoint`."
            )
        if not isinstance(bridge_sd, dict) or not bridge_sd:
            raise ValueError(f"Checkpoint {ckpt_path} does not contain valid PxD-Bridge state_dict tensors.")
        missing_b, unexpected_b = self.bridge.load_state_dict(bridge_sd, strict=False)
        if unexpected_b:
            raise ValueError(
                f"Unexpected keys when loading PxD-Bridge checkpoint {ckpt_path}: {unexpected_b[:5]}"
            )
        core_missing = [k for k in missing_b if not k.startswith("flow_refiner.")]
        if core_missing:
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing core DualParityBridge parameters: {core_missing[:5]}"
            )
        self.bridge.sync_flow_buffers()

        loaded_decoder = False
        if "student" in state and isinstance(self.decoder, EdenMultipoleDecoderWrapper):
            self.decoder.load_state_dict(state["student"], strict=True)
            loaded_decoder = True
        self._pretrained_bridge_keys = {
            k for k in self.bridge.state_dict().keys() if k in bridge_sd
        }
        self._pretrained_decoder_loaded = loaded_decoder

        return dict(
            missing_bridge_keys=missing_b,
            unexpected_bridge_keys=unexpected_b,
            loaded_decoder=loaded_decoder,
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        eqv3_checkpoint: str | Path | None = None,
        eden_yaml_path: str | Path | None = None,
        strict_eqv3_sha256: bool = False,
        reinit_dead_screening: bool = False,
        verify_provenance: bool = True,
        config_overrides: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        _allow_scf_payload: bool = False,
        physical_basis: AnalyticalPhysicalBasisDecoder | None = None,
    ) -> "PxDEPCModel":
        """Restore the saved model, optionally replacing only its density decoder.

        Passing physical_basis bypasses construction and loading of the saved
        decoder, including the EdenGNN dependency. This changes predictions.
        """
        state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
            raise ValueError(f"Checkpoint {ckpt_path} does not contain a 'config' dictionary")
        if not _allow_scf_payload and any(
            k in state for k in ("scf_version", "scf_config", "scf_layer")
        ):
            raise _SCFCheckpointError(
                f"Checkpoint {ckpt_path} contains PxD-SCF-v1 variational SCF weights; "
                "load it with PxDSCFModel.from_checkpoint() / PxDWorldModel.from_checkpoint() "
                "instead of PxDEPCModel.from_checkpoint()."
            )
        if dtype is not None and dtype not in (torch.float32, torch.float64):
            raise ValueError("PxD-EPC inference requires dtype=torch.float32 or torch.float64.")
        cfg_dict = dict(state["config"])
        if config_overrides:
            cfg_dict.update(config_overrides)
        cfg = PxDEPCConfig(**cfg_dict)
        model = cls(
            config=cfg,
            eqv3_checkpoint=eqv3_checkpoint,
            eden_yaml_path=eden_yaml_path,
            strict_eqv3_sha256=strict_eqv3_sha256,
            device=device,
            physical_basis=physical_basis,
        )
        model._load_epc_state(
            state, ckpt_path,
            dtype=dtype,
            reinit_dead_screening=reinit_dead_screening,
            allow_config_override=bool(config_overrides),
            verify_provenance=verify_provenance,
            replace_decoder=physical_basis is not None,
        )
        return model

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None):
        payload: dict[str, Any] = dict(
            config=asdict(self.config),
            provenance=dict(self._init_provenance),
            bridge=self.bridge.state_dict(),
            decoder=self.decoder.state_dict(),
            epc_head=self.epc_head.state_dict(),
        )
        if self.dos_head is not None:
            payload["dos_head"] = self.dos_head.state_dict()
        if self.wannier_head is not None:
            payload["wannier_head"] = self.wannier_head.state_dict()
            wmeta = dict(
                basis_spec=self.wannier_head.basis_spec.to_dict(),
                tb_cutoff=self.wannier_head.tb_cutoff,
                n_rbf=int(self.wannier_head.n_rbf),
                edge_hidden=int(self.wannier_head.edge_mlp[0].out_features),
            )
            if self.wannier_head.local_context_only:
                wmeta["local_context_only"] = True
            payload["wannier_meta"] = wmeta
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            payload["standalone_backbone"] = self.backbone.state_dict()
        else:
            if hasattr(self.backbone, "potcar_ref"):
                payload["potcar_ref"] = self.backbone.potcar_ref.state_dict()
            if hasattr(self.backbone, "model"):
                trainable_names = {
                    name
                    for name, p in self.backbone.model.named_parameters()
                    if p.requires_grad
                }
                keep_keys = set(self._loaded_eqv3_finetuned_keys) | trainable_names
                if keep_keys or self.config.eqv3_train_mode == "full":
                    payload["eqv3_finetuned"] = {
                        k: v.detach().cpu()
                        for k, v in self.backbone.model.state_dict().items()
                        if k in keep_keys or self.config.eqv3_train_mode == "full"
                    }
        _check_checkpoint_tensors(payload, path, saving=True)
        if extra:
            reserved = extra.keys() & {*_CHECKPOINT_MODULES, "config", "provenance", "wannier_meta"}
            if reserved:
                raise ValueError(f"Cannot override reserved checkpoint keys via extra: {sorted(reserved)}.")
            payload.update(extra)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp_target)
            os.replace(tmp_target, target)
        finally:
            if tmp_target.exists():
                tmp_target.unlink(missing_ok=True)

    def load_epc_checkpoint(
        self,
        path: str | Path,
        reinit_dead_screening: bool = False,
        allow_config_override: bool = False,
        verify_provenance: bool = True,
    ):
        """Load into this model, preserving double precision from either side."""
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        self._load_epc_state(
            state, path, reinit_dead_screening, allow_config_override, verify_provenance,
            dtype=None, in_place=True,
        )

    def _load_epc_state(
        self, state, path, reinit_dead_screening, allow_config_override, verify_provenance,
        *, dtype, in_place=False, replace_decoder=False,
    ):
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint {path} must contain a dictionary.")
        for req_mod in ("bridge", "decoder", "epc_head"):
            if req_mod not in state:
                raise ValueError(f"Checkpoint {path} is missing required '{req_mod}' state_dict.")
        _check_checkpoint_tensors(state, path, dtype=dtype)
        saved_cfg = state.get("config")
        effective_saved_cfg: dict[str, Any] | None = None
        if isinstance(saved_cfg, dict):
            # Materialize full config with defaults so legacy v0.1.0 checkpoints (which omitted
            # newer fields like `epc_use_latent=True`) are still checked against model semantics!
            effective_saved_cfg = asdict(PxDEPCConfig(**saved_cfg))
            mismatches: dict[str, tuple[Any, Any]] = {}
            for key in FORWARD_CONFIG_KEYS:
                if replace_decoder and key in ("decoder_type", "basis_cutoff"):
                    continue
                if key == "basis_cutoff" and saved_cfg.get(key) is None:
                    # Legacy analytical checkpoints only serialized decoder.radius.
                    continue
                expected = effective_saved_cfg[key]
                actual = getattr(self.config, key, None)
                if expected != actual:
                    mismatches[key] = (expected, actual)
            # Architecture-structural keys can never be silently overridden
            for arch_key in ("backbone_type", "decoder_type", "width", "flow_channels",
                             "epc_hidden_dim", "use_odd", "n_shells", "orthogonal_basis"):
                if arch_key in mismatches:
                    exp_v, act_v = mismatches[arch_key]
                    raise ValueError(
                        f"Checkpoint architecture mismatch on '{arch_key}': checkpoint requires "
                        f"{exp_v!r} (saved config: backbone_type={effective_saved_cfg.get('backbone_type')!r}, "
                        f"decoder_type={effective_saved_cfg.get('decoder_type')!r}), but model was initialized "
                        f"with {act_v!r}. Use `PxDEPCModel.from_checkpoint(path, eqv3_checkpoint=..., "
                        f"eden_yaml_path=...)` or supply a matching `PxDEPCConfig`."
                    )
            if mismatches:
                if not allow_config_override:
                    details = ", ".join(
                        f"{k}: saved={v[0]!r} vs model={v[1]!r}"
                        for k, v in mismatches.items()
                    )
                    raise ValueError(
                        f"Checkpoint forward-config mismatch ({details}). "
                        "Use `PxDEPCModel.from_checkpoint(path, ...)` to preserve exact forward semantics, "
                        "or pass `allow_config_override=True` to override intentionally."
                    )
                self._config_overrides.update(mismatches)

        saved_prov = state.get("provenance")
        if verify_provenance and isinstance(saved_prov, dict):
            for p_key in ("eqv3_sha256", "eden_yaml_sha256"):
                exp_sha = saved_prov.get(p_key)
                act_sha = self._init_provenance.get(p_key)
                if exp_sha is not None and act_sha is not None and exp_sha != act_sha:
                    raise ValueError(
                        f"Checkpoint provenance mismatch on '{p_key}': checkpoint was trained with "
                        f"{exp_sha}, but current model loaded {act_sha}. Pass `verify_provenance=False` "
                        "only if substituting base files intentionally."
                    )

        # Validate the entire head before replacing any weights in a live model.
        head = self._read_wannier_head(state, path)
        if dtype is None:
            # Ignore geometric buffers when choosing compute precision.
            dtype = self._inference_dtype() if in_place else torch.float32
            for name, module in (("bridge", self.bridge), ("wannier_head", head)):
                if module is not None and any(
                    state[name][key].dtype == torch.float64
                    for key, _ in module.named_parameters() if key in state[name]
                ):
                    dtype = torch.float64
        if self._inference_dtype() != dtype:
            self.to(dtype=dtype)
        self.bridge.load_state_dict(state["bridge"], strict=True)
        if reinit_dead_screening:
            ref = self.bridge.flow_refiner
            if (
                int(torch.count_nonzero(ref.phi_to_ctx.weight)) == 0
                and int(torch.count_nonzero(ref.field_to_1o.weight)) == 0
            ):
                ref.reset_field_injection_parameters()
        if not replace_decoder:
            self.decoder.load_state_dict(state["decoder"], strict=True)
            if self.physical_basis is not None and self.config.basis_cutoff != self.decoder.cutoff:
                # Older checkpoints could use a different radius from the bridge
                # cutoff without recording that distinction in their config.
                self.config = replace(self.config, basis_cutoff=self.decoder.cutoff)
        self.epc_head.load_state_dict(state["epc_head"], strict=True)
        saved_had_dos = (
            bool(effective_saved_cfg.get("enable_dos_head", True))
            if effective_saved_cfg is not None
            else True
        )
        if self.dos_head is not None:
            if "dos_head" in state:
                self.dos_head.load_state_dict(state["dos_head"], strict=True)
            elif saved_had_dos or not allow_config_override:
                raise ValueError(
                    f"Checkpoint {path} contains no 'dos_head' weights while model has enable_dos_head=True."
                )
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            if "standalone_backbone" not in state:
                raise ValueError(
                    f"Checkpoint {path} is missing required 'standalone_backbone' weights "
                    "for backbone_type='standalone'."
                )
            self.backbone.load_state_dict(state["standalone_backbone"], strict=True)
        else:
            if hasattr(self.backbone, "potcar_ref"):
                if "potcar_ref" in state:
                    self.backbone.potcar_ref.load_state_dict(state["potcar_ref"], strict=True)
                elif self._base_potcar_ref_state:
                    self.backbone.potcar_ref.load_state_dict(self._base_potcar_ref_state, strict=True)
            if hasattr(self.backbone, "model"):
                if self._base_eqv3_state:
                    self.backbone.model.load_state_dict(self._base_eqv3_state, strict=True)
                self._loaded_eqv3_finetuned_keys.clear()
                if "eqv3_finetuned" in state:
                    _, unexpected_eq = self.backbone.model.load_state_dict(
                        state["eqv3_finetuned"], strict=False
                    )
                    if unexpected_eq:
                        raise ValueError(
                            f"Unexpected fine-tuned EqV3 parameter keys in {path}: {unexpected_eq[:5]}"
                        )
                    self._loaded_eqv3_finetuned_keys.update(state["eqv3_finetuned"].keys())
        self.wannier_head = None if head is None else self._place_wannier_head(head)

    def _read_wannier_head(self, state, path):
        from .wannier_epw import EquivariantWannierHead, WannierBasisSpec

        if ("wannier_head" in state) != ("wannier_meta" in state):
            raise ValueError(f"Checkpoint {path} has incomplete Wannier state.")
        if "wannier_head" not in state:
            return None
        meta, weights = state["wannier_meta"], state["wannier_head"]
        if not isinstance(meta, dict) or not isinstance(meta.get("basis_spec"), dict):
            raise ValueError(f"Invalid 'wannier_meta' in checkpoint {path}.")
        if ("rbf_centers" not in weights or "edge_mlp.0.bias" not in weights
                or weights["rbf_centers"].shape != (meta.get("n_rbf"),)
                or weights["edge_mlp.0.bias"].shape != (meta.get("edge_hidden"),)
                or not isinstance(meta.get("tb_cutoff"), (int, float))
                or isinstance(meta["tb_cutoff"], bool)):
            raise ValueError(f"Inconsistent 'wannier_meta' dimensions in checkpoint {path}.")
        if any(v.dtype not in (torch.float32, torch.float64) for v in weights.values()):
            raise ValueError(f"Invalid Wannier tensor dtype in checkpoint {path}.")
        local_only = meta.get("local_context_only", False)
        if not isinstance(local_only, bool):
            raise ValueError(f"Invalid 'local_context_only' in wannier_meta of checkpoint {path}.")
        head = EquivariantWannierHead(
            WannierBasisSpec.from_dict(meta["basis_spec"]), meta["tb_cutoff"],
            meta["n_rbf"], meta["edge_hidden"], local_context_only=local_only,
        )
        # A stale cutoff changes the envelope and RBF widths even if shapes match.
        if not torch.allclose(head.rbf_centers.cpu(), weights["rbf_centers"].double(), rtol=1e-7):
            raise ValueError(f"wannier_meta.tb_cutoff disagrees with rbf_centers in {path}.")
        # This is a fresh module with no optimizer references. assign=True
        # preserves mixed FP32/FP64 state and the saved e3nn sign convention.
        head.load_state_dict(weights, strict=True, assign=True)
        return head

    def _trial_from_backbone(
        self, graph, pos_def, cell_def, cyclic_vec, e_base, features, flow_steps, disable_screening,
    ):
        """Shared trial functional, including when SCF supplies independent feature leaves."""
        h_1, flow_info = self.bridge(
            *features,
            graph.z,
            pos_def,
            cell_def,
            graph.edge_index,
            cyclic_vec,
            flow_steps=flow_steps,
            disable_screening=disable_screening,
            physical_basis=self.physical_basis,
        )
        if self.physical_basis is None:
            coeff = self.decoder.coefficients(h_1, graph.z, pos_def, graph.edge_index, cyclic_vec)
        else:
            coeff = flow_info["screening"]["coeff"]
        e_epc, e_epc_atoms = self.epc_head(
            coeff=coeff,
            h_1=h_1,
            h_0=flow_info["h_0"],
            s_1=flow_info["s_1"],
            scale=flow_info["scale"],
            z=graph.z,
            edge=graph.edge_index,
            vec_cyclic=cyclic_vec,
        )
        screen_info = flow_info["screening"]
        e_screen = screen_info["energy"]
        return dict(
            energy=e_base + e_epc + e_screen,
            energy_base=e_base,
            energy_epc=e_epc,
            energy_epc_atoms=e_epc_atoms,
            energy_screen=e_screen,
            coeff=coeff,
            h_1=h_1,
            flow_info=flow_info,
            charges=screen_info["charges"],
            dipoles_cart=screen_info["dipoles_cart"],
            phi=screen_info["phi"],
            field_cart=screen_info["field_cart"],
            k_tf=screen_info["k_tf"],
        )

    def forward_graph(
        self,
        graph: DifferentiableCrystalGraph,
        compute_forces: bool = True,
        compute_stress: bool = False,
        decompose_forces: bool = False,
        flow_steps: int | None = None,
        probe_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        *,
        disable_screening: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run closed-loop forward + conservative force/stress autograd on a crystal graph."""
        if decompose_forces:
            compute_forces = True
        pos = graph.pos
        cell = graph.cell
        caller_pos_grad = bool(pos.requires_grad or cell.requires_grad)
        need_geom_grad = compute_forces or compute_stress or caller_pos_grad
        enable_grad = self.training or need_geom_grad
        keep_higher_grad = self.training or caller_pos_grad
        if need_geom_grad and not pos.requires_grad:
            pos = pos.clone().detach().requires_grad_(True)
        strain_raw = (
            torch.zeros((3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True)
            if compute_stress
            else None
        )

        with torch.enable_grad() if enable_grad else torch.no_grad():
            pos_def, cell_def, _, cyclic_vec = graph.deformed_geometry(
                pos=pos, cell=cell, strain_raw=strain_raw
            )
            e_base, even, odd = self.backbone(
                graph.z, pos_def, cell_def, graph.edge_index, cyclic_vec
            )
            out = self._trial_from_backbone(
                graph, pos_def, cell_def, cyclic_vec, e_base, (*even, *odd), flow_steps, disable_screening,
            )
            e_tot, coeff = out["energy"], out["coeff"]
            h_1, flow_info = out["h_1"], out["flow_info"]
            screen_info = flow_info["screening"]
            e_screen = out["energy_screen"]

            if self.dos_head is not None:
                out["dos_ef"] = self.dos_head(
                    flow_info["s_1"], coeff, screen_info["k_tf"], graph.z
                )

            if probe_tuple is not None:
                pts, sites, p_vecs, count = probe_tuple
                out["probe_density"] = self.decoder.field(
                    coeff, graph.z, pts, sites, p_vecs, count
                )

            if compute_forces or compute_stress:
                grad_targets = [pos]
                if compute_stress and strain_raw is not None:
                    grad_targets.append(strain_raw)

                retain = keep_higher_grad or decompose_forces
                grads = torch.autograd.grad(
                    e_tot,
                    grad_targets,
                    create_graph=keep_higher_grad,
                    retain_graph=retain,
                )
                if compute_forces:
                    out["forces"] = -grads[0]
                if compute_stress and strain_raw is not None:
                    omega = torch.abs(torch.linalg.det(cell_def))
                    stress_3x3 = grads[-1] / omega
                    out["stress_tensor"] = 0.5 * (
                        stress_3x3 + stress_3x3.transpose(0, 1)
                    )
                    out["stress"] = sym_tensor_to_voigt(out["stress_tensor"])

            if decompose_forces:
                # Exact chain-rule force attribution:
                #   F_tot = F_base + F_epc_direct + F_coeff_feedback
                #           + F_screen_feedback + F_latent_electronic
                if e_base.requires_grad:
                    gb = torch.autograd.grad(
                        e_base,
                        pos,
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_base = -gb if gb is not None else torch.zeros_like(pos)
                else:
                    f_base = torch.zeros_like(pos)

                if e_tot.requires_grad and coeff.requires_grad:
                    # In physical mode screening depends on coeff too. Attribute
                    # that path only once, via the screening VJP below.
                    dE_dc = torch.autograd.grad(
                        e_tot if self.physical_basis is None else out["energy_epc"],
                        coeff,
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                else:
                    dE_dc = None
                if dE_dc is not None:
                    gc = torch.autograd.grad(
                        coeff,
                        pos,
                        grad_outputs=dE_dc if keep_higher_grad else dE_dc.detach(),
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_coeff_fb = -gc if gc is not None else torch.zeros_like(pos)
                else:
                    f_coeff_fb = torch.zeros_like(pos)

                scr_vars = [
                    v
                    for v in (
                        screen_info["charges"],
                        screen_info["dipoles_cart"],
                        screen_info["k_tf"],
                    )
                    if v.requires_grad
                ]
                if not disable_screening and e_screen.requires_grad and scr_vars:
                    dE_dscr = torch.autograd.grad(
                        e_screen,
                        scr_vars,
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )
                    scr_active = [
                        (v, g if keep_higher_grad else g.detach())
                        for v, g in zip(scr_vars, dE_dscr)
                        if g is not None
                    ]
                else:
                    scr_active = []
                if scr_active:
                    gs = torch.autograd.grad(
                        [x[0] for x in scr_active],
                        pos,
                        grad_outputs=[x[1] for x in scr_active],
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_screen_fb = -gs if gs is not None else torch.zeros_like(pos)
                else:
                    f_screen_fb = torch.zeros_like(pos)

                # Use an attached intermediate coordinate node `pos_explicit = pos.clone()`!
                # Because `coeff` and `screen_info` were already computed upstream of `pos_explicit`,
                # differentiating w.r.t. `pos_explicit` takes the exact partial derivative w.r.t. the
                # explicit geometric slot ONLY, while keeping `pos_explicit` attached to `pos` AND `theta`
                # so second derivatives d(F_epc_direct)/d(pos) AND d(F_epc_direct)/d(theta) are BOTH exact!
                pos_explicit = pos.clone() if pos.requires_grad else pos.detach().clone().requires_grad_(True)
                pos_exp_def, cell_exp_def, _, cyclic_vec_exp = graph.deformed_geometry(
                    pos=pos_explicit, cell=cell, strain_raw=strain_raw
                )
                e_epc_explicit, _ = self.epc_head(
                    coeff=coeff,
                    h_1=h_1,
                    h_0=flow_info["h_0"],
                    s_1=flow_info["s_1"],
                    scale=flow_info["scale"],
                    z=graph.z,
                    edge=graph.edge_index,
                    vec_cyclic=cyclic_vec_exp,
                )
                if disable_screening:
                    e_scr_explicit = e_epc_explicit * 0.0
                else:
                    e_scr_explicit = self.bridge.flow_refiner.hartree.solve_electrostatics(
                        q=screen_info["charges"],
                        p_cart=screen_info["dipoles_cart"],
                        k_tf=screen_info["k_tf"],
                        pos_def=pos_exp_def,
                        cell_def=cell_exp_def,
                    )["energy"]
                e_exp_tot = e_epc_explicit + e_scr_explicit
                if e_exp_tot.requires_grad:
                    g_explicit = torch.autograd.grad(
                        e_exp_tot,
                        pos_explicit,
                        retain_graph=keep_higher_grad,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_epc_direct = (
                        -g_explicit if g_explicit is not None else torch.zeros_like(pos)
                    )
                else:
                    f_epc_direct = torch.zeros_like(pos)
                f_tot = out["forces"]
                f_joint_elec = f_tot - f_base - f_epc_direct
                f_latent_elec = f_joint_elec - f_coeff_fb - f_screen_fb

                out["forces_base"] = f_base
                out["forces_epc_direct"] = f_epc_direct
                out["forces_coeff_feedback"] = f_coeff_fb
                out["forces_density_feedback"] = f_coeff_fb
                out["forces_screen_feedback"] = f_screen_fb
                out["forces_latent_electronic"] = f_latent_elec
                out["forces_electronic_joint"] = f_joint_elec

        return out

    @torch.no_grad()
    def predict_wannier_hr(
        self,
        atoms: Atoms,
        r_vectors: np.ndarray | torch.Tensor | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """Predict real-space O(3)-equivariant Wannier Hamiltonian (r_vecs, deg, h_r)."""
        if self.wannier_head is None:
            raise RuntimeError("Call `attach_wannier_head(...)` or load a Wannier checkpoint first.")
        from .wannier_epw import _integer_r_vectors, enumerate_lattice_r_vectors

        dtype = self._inference_dtype(dtype)
        ref = next(self.wannier_head.parameters())
        if ref.device != self.dev or ref.dtype != dtype:
            raise ValueError("Wannier head device and dtype must match the bridge. Move the complete model.")
        if r_vectors is None:
            r_vecs, deg = enumerate_lattice_r_vectors(
                atoms.cell.array, cutoff=self.wannier_head.tb_cutoff, pos=atoms.positions
            )
        else:
            r_vecs = _integer_r_vectors(r_vectors)
            deg = np.ones(len(r_vecs), dtype=np.float64)
        graph = build_crystal_graph(
            atoms, cutoff=self.config.cutoff, device=self.dev, dtype=dtype
        )
        training = {module: module.training for module in self.modules()}
        try:
            self.eval()
            res = self.forward_graph(graph, compute_forces=False, compute_stress=False)
            h_r = self.wannier_head(
                res["h_1"], res["flow_info"]["s_1"], graph.z, graph.pos, graph.cell, r_vecs
            )
        finally:
            for module, flag in training.items():
                module.training = flag
        return r_vecs, deg, h_r

    @torch.no_grad()
    def predict_wannier_bands_and_fermi(
        self,
        atoms: Atoms,
        k_mesh: tuple[int, int, int] | list[int] | str | None = (16, 16, 16),
        k_points: np.ndarray | None = None,
        nelect_wannier: float | None = None,
        valence_override: dict[str, float] | str | None = None,
        smearing_eV: float = 0.20,
        scheme: str = "gaussian",
        dtype: torch.dtype | None = None,
        *,
        velocity_direction: np.ndarray | torch.Tensor | None = None,
        degeneracy_tol_eV: float | None = None,
    ) -> dict[str, Any]:
        """Predict Wannier H(R), uniform-grid Bloch bands, and self-consistent Fermi level E_F."""
        if self.wannier_head is None:
            raise RuntimeError("Call `attach_wannier_head(...)` or load a Wannier checkpoint first.")
        from .wannier_epw import bloch_bands_and_velocities, solve_fermi_level

        if nelect_wannier is not None and valence_override is not None:
            raise ValueError("Supply only one of nelect_wannier and valence_override.")
        if nelect_wannier is not None:
            nelect_val = float(nelect_wannier)
            fermi_source = "auto_nelect_override"
        else:
            nelect_val, val_src = self.wannier_head.basis_spec.wannier_electrons_for_z(
                atoms.numbers, valence_override=valence_override
            )
            fermi_source = f"auto_{val_src}"

        resolved_mesh, k_grid = _wannier_k_grid(k_mesh, atoms=atoms)
        r_vecs, deg, h_r = self.predict_wannier_hr(atoms, dtype=dtype)
        velocity_options = dict(
            velocity_direction=velocity_direction, degeneracy_tol_eV=degeneracy_tol_eV
        )
        # The grid needs energies and velocities only. Discard eigenvectors
        # and velocity operators after each batch to bound device memory.
        batch = max(1, 2_000_000 // h_r.shape[-1] ** 2)
        energies, velocities = [], []
        for start in range(0, len(k_grid), batch):
            eig, _, vel = bloch_bands_and_velocities(
                h_r, r_vecs, deg, k_grid[start:start + batch], atoms.cell.array, **velocity_options
            )
            energies.append(eig)
            velocities.append(vel.contiguous())
        eigs_grid, vels_grid = torch.cat(energies), torch.cat(velocities)
        ef_info = solve_fermi_level(
            eigs_grid,
            nelect_wannier=nelect_val,
            smearing_eV=smearing_eV,
            scheme=scheme,
        )
        ef_val = float(ef_info["fermi_eV"])
        result: dict[str, Any] = dict(
            fermi_eV=ef_val,
            fermi_source=fermi_source,
            fermi_solver=ef_info,
            fermi_aligned=self.wannier_head.basis_spec.fermi_aligned,
            nelect_wannier=nelect_val,
            dos_ef_total_states_eV_cell=ef_info["dos_ef_total_states_eV_cell"],
            k_mesh=list(resolved_mesh),
            r_vectors=r_vecs,
            deg=deg,
            h_r=h_r,
            k_grid=k_grid,
            eigs_grid=eigs_grid,
            eigs_grid_rel_fermi=eigs_grid - ef_val,
            vels_grid_m_s=vels_grid,
        )
        if k_points is not None:
            k_pts = np.asarray(k_points)
            eigs_k, vecs_k, vels_k = bloch_bands_and_velocities(
                h_r, r_vecs, deg, k_pts, atoms.cell.array, **velocity_options
            )
            result["k_points"] = k_pts
            result["eigs_k"] = eigs_k
            result["eigs_k_rel_fermi"] = eigs_k - ef_val
            result["vecs_k"] = vecs_k
            result["vels_k_m_s"] = vels_k
        return result

    @torch.no_grad()
    def predict_grid_density(
        self,
        atoms: Atoms,
        grid_shape: tuple[int, int, int],
        coeff: torch.Tensor | None = None,
        chunk_size: int = 32768,
        dtype: torch.dtype | None = None,
    ) -> np.ndarray:
        """Evaluate real-space valence deformation density delta_rho(r) on an (Nx, Ny, Nz) FFT grid."""
        self.eval()
        if coeff is None:
            graph = build_crystal_graph(
                atoms, cutoff=self.config.cutoff, device=self.dev, dtype=self._inference_dtype(dtype)
            )
            res = self.forward_graph(
                graph, compute_forces=False, compute_stress=False
            )
            coeff = res["coeff"]
            z = graph.z
        else:
            z = torch.as_tensor(atoms.numbers.copy(), dtype=torch.long, device=self.dev)

        shape = tuple(int(s) for s in grid_shape)
        if self.physical_basis is not None:
            return self.physical_basis.reconstruct_grid(atoms, coeff, shape, chunk_size).cpu().numpy()
        mesh = ProbeMesh(atoms, shape=shape, cutoff=self.config.cutoff)
        out_grid = np.empty(shape, dtype=np.float32)
        total_voxels = out_grid.size

        for start in range(0, total_voxels, chunk_size):
            stop = min(start + chunk_size, total_voxels)
            flat_idx = np.arange(start, stop, dtype=np.int64)
            pts, sites, vec_cyc = mesh.query_flat_indices(flat_idx)
            vals = self.decoder.field(
                coeff,
                z,
                torch.as_tensor(pts, dtype=torch.long, device=self.dev),
                torch.as_tensor(sites, dtype=torch.long, device=self.dev),
                torch.as_tensor(vec_cyc, dtype=coeff.dtype, device=self.dev),
                stop - start,
            )
            out_grid.flat[start:stop] = vals.detach().cpu().to(torch.float32).numpy()

        return out_grid


class PxDEPCCalculator(Calculator):
    """ASE Calculator interface for PxD-EPC (compatible with Phonopy, SSCHA, and MD).

    simultaneously exposes `energy`, `forces`, `stress` AND electron-density / EPC properties:
      - `calc.results["charges"]`, `calc.results["dipoles"]`, `calc.results["k_tf"]`
      - `calc.results["dos_ef"]`, `calc.results["coeff"]`
      - `calc.get_deformation_density(grid_shape)`

    With a PxDSCFModel and a Cartesian `external_field` in V/Å, ASE energy
    and free_energy are the electric enthalpy. Supply unwrapped Cartesian
    `field_ref_pos` in Å for a residual Born head. The reference follows
    the cell affinely from the first evaluation. Keep atomic positions
    unwrapped during MD and use `calc.set(external_field=...)` to change E.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]
    default_parameters = dict(external_field=None, field_ref_pos=None, field_ref_cell=None)

    def __init__(
        self,
        model: PxDEPCModel | PxDSCFModel,
        decompose_forces: bool = False,
        dtype: torch.dtype | None = None,
        *,
        external_field: torch.Tensor | np.ndarray | None = None,
        field_ref_pos: torch.Tensor | np.ndarray | None = None,
        field_ref_cell: torch.Tensor | np.ndarray | None = None,
        **kwargs,
    ):
        self._attached_atoms = None
        self._field_ref_cell = None
        self.model = model
        super().__init__(
            external_field=external_field,
            field_ref_pos=field_ref_pos,
            field_ref_cell=field_ref_cell,
            **kwargs,
        )
        self.decompose_forces = decompose_forces
        self._requested_dtype = dtype

    def set(self, **kwargs):
        for key in ("external_field", "field_ref_pos", "field_ref_cell"):
            value = kwargs.get(key)
            if value is None:
                continue
            if not hasattr(self.model, "scf_layer"):
                raise ValueError(f"{key} requires a PxDSCFModel")
            # Snapshot caller-owned arrays, including mutable atoms.positions.
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            if np.iscomplexobj(value):
                raise ValueError(f"{key} must be real")
            array = np.array(value, dtype=np.float64, copy=True)
            if not np.isfinite(array).all():
                raise ValueError(f"{key} must be finite")
            if key == "external_field" and array.shape != (3,):
                raise ValueError("external_field must have shape (3,)")
            if key == "field_ref_pos" and (array.ndim != 2 or array.shape[1] != 3):
                raise ValueError("field_ref_pos must have shape (N, 3)")
            if key == "field_ref_cell":
                if array.shape != (3, 3) or abs(float(np.linalg.det(array))) <= 0.0:
                    raise ValueError("field_ref_cell must be a non-singular (3, 3) cell")
            kwargs[key] = array
        changed = super().set(**kwargs)
        if "field_ref_pos" in changed and "field_ref_cell" not in kwargs:
            target = self._target_atoms(None)
            self._field_ref_cell = (
                np.array(target.cell.array, dtype=np.float64, copy=True)
                if (target is not None and self.parameters.get("field_ref_pos") is not None)
                else None
            )
        if any(k in changed for k in ("external_field", "field_ref_pos", "field_ref_cell")):
            self.reset()
        return changed

    def _field_kwargs(self, graph):
        ref = self.parameters["field_ref_pos"]
        cell = self.atoms.cell.array
        explicit_cell = self.parameters["field_ref_cell"]
        if ref is not None and explicit_cell is None and self._field_ref_cell is None:
            self._field_ref_cell = cell.copy()
        ref_cell = explicit_cell if explicit_cell is not None else self._field_ref_cell
        field = self.parameters["external_field"]
        if field is None:
            return {}
        kwargs = {"external_field": graph.pos.new_tensor(field)}
        if ref is not None:
            if not np.array_equal(cell, ref_cell):
                if abs(float(np.linalg.det(ref_cell))) <= 0.0:
                    raise ValueError("Reference cell for field_ref_pos is singular; cannot scale affinely.")
                ref = ref @ np.linalg.solve(ref_cell, cell)
            kwargs["field_ref_pos"] = graph.pos.new_tensor(ref)
        return kwargs

    @property
    def dtype(self):
        return self.model._inference_dtype(self._requested_dtype)

    def set_atoms(self, atoms):
        # ASE's self.atoms must stay a snapshot for check_state(). The live
        # geometry may already have changed since the last force evaluation.
        self._attached_atoms = atoms
        if (
            atoms is not None
            and self.parameters.get("field_ref_pos") is not None
            and self.parameters.get("field_ref_cell") is None
            and self._field_ref_cell is None
        ):
            self._field_ref_cell = np.array(atoms.cell.array, dtype=np.float64, copy=True)

    def _target_atoms(self, atoms):
        if atoms is not None:
            return atoms
        if self._attached_atoms is not None and self._attached_atoms.calc is self:
            return self._attached_atoms
        return self.atoms

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ):
        if properties is None:
            properties = self.implemented_properties
        super().calculate(atoms, properties, system_changes)
        # Clear any stale properties (e.g. forces/stress from a previous geometry when only
        # energy/coeff is requested by `get_deformation_density`) so ASE never serves stale cache!
        self.results = {}

        self.model.eval()
        graph = build_crystal_graph(
            self.atoms,
            cutoff=self.model.config.cutoff,
            device=self.model.dev,
            dtype=self.dtype,
        )
        want_forces = ("forces" in properties) or self.decompose_forces
        want_stress = "stress" in properties
        out = self.model.forward_graph(
            graph,
            compute_forces=want_forces,
            compute_stress=want_stress,
            decompose_forces=self.decompose_forces,
            **self._field_kwargs(graph),
        )

        e_val = float(out["energy"].detach().cpu().item())
        self.results["energy"] = e_val
        self.results["free_energy"] = e_val
        if "electric_enthalpy" in out:
            self.results["electric_enthalpy"] = e_val
            for key in ("internal_energy", "legendre_energy"):
                self.results[key] = out[key].detach().item()
            for key in ("macroscopic_dipole", "macroscopic_polarization"):
                self.results[key] = out[key].detach().cpu().numpy()
        if want_forces:
            self.results["forces"] = (
                out["forces"].detach().cpu().to(torch.float64).numpy()
            )
        if want_stress:
            self.results["stress"] = (
                out["stress"].detach().cpu().to(torch.float64).numpy()
            )

        # Store electronic & EPC observables for downstream inspection
        self.results["energy_base"] = float(out["energy_base"].detach().cpu().item())
        self.results["energy_epc"] = float(out["energy_epc"].detach().cpu().item())
        self.results["energy_screen"] = float(
            out["energy_screen"].detach().cpu().item()
        )
        self.results["k_tf"] = float(out["k_tf"].detach().cpu().item())
        self.results["charges"] = out["charges"].detach().cpu().numpy()
        self.results["dipoles"] = out["dipoles_cart"].detach().cpu().numpy()
        self.results["coeff"] = out["coeff"].detach()
        if "energy_scf_relax" in out:
            self.results["energy_scf_relax"] = float(
                out["energy_scf_relax"].detach().cpu().item()
            )
        if "scf_converged" in out:
            self.results["scf_converged"] = bool(out["scf_converged"])
        if "scf_iters" in out:
            self.results["scf_iters"] = int(out["scf_iters"])
        if "scf_residual_rms" in out:
            self.results["scf_residual_rms"] = float(
                out["scf_residual_rms"].detach().cpu().item()
            )
        if "dos_ef" in out:
            self.results["dos_ef"] = float(out["dos_ef"].detach().cpu().item())
        if self.decompose_forces:
            self.results["forces_base"] = out["forces_base"].detach().cpu().numpy()
            if "forces_scf_relax" in out:
                self.results["forces_scf_relax"] = (
                    out["forces_scf_relax"].detach().cpu().numpy()
                )
            self.results["forces_epc_direct"] = (
                out["forces_epc_direct"].detach().cpu().numpy()
            )
            self.results["forces_density_feedback"] = (
                out["forces_density_feedback"].detach().cpu().numpy()
            )
            self.results["forces_coeff_feedback"] = (
                out["forces_coeff_feedback"].detach().cpu().numpy()
            )
            self.results["forces_screen_feedback"] = (
                out["forces_screen_feedback"].detach().cpu().numpy()
            )
            self.results["forces_latent_electronic"] = (
                out["forces_latent_electronic"].detach().cpu().numpy()
            )
            self.results["forces_electronic_joint"] = (
                out["forces_electronic_joint"].detach().cpu().numpy()
            )

    def get_deformation_density(
        self, grid_shape: tuple[int, int, int], atoms: Atoms | None = None
    ) -> np.ndarray:
        target_atoms = self._target_atoms(atoms)
        if target_atoms is None:
            raise RuntimeError("Attach atoms (or pass `atoms=...`) before requesting deformation density")
        cached = self.results.get("coeff")
        if (self.check_state(target_atoms) or cached is None
                or cached.device != self.model.dev or cached.dtype != self.dtype):
            self.reset()
            self.get_property("energy", target_atoms)
        coeff = self.results.get("coeff")
        return self.model.predict_grid_density(
            self.atoms, grid_shape=grid_shape, coeff=coeff, dtype=self.dtype
        )

    def get_wannier_hr(
        self,
        r_vectors: np.ndarray | torch.Tensor | None = None,
        atoms: Atoms | None = None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        target_atoms = self._target_atoms(atoms)
        if target_atoms is None:
            raise RuntimeError("Attach atoms (or pass `atoms=...`) before requesting Wannier H(R)")
        return self.model.predict_wannier_hr(
            target_atoms, r_vectors=r_vectors, dtype=self.dtype
        )

    def get_wannier_bands_and_fermi(
        self,
        k_mesh: tuple[int, int, int] | list[int] | str | None = (16, 16, 16),
        k_points: np.ndarray | None = None,
        nelect_wannier: float | None = None,
        valence_override: dict[str, float] | str | None = None,
        smearing_eV: float = 0.20,
        scheme: str = "gaussian",
        atoms: Atoms | None = None,
        *,
        velocity_direction: np.ndarray | torch.Tensor | None = None,
        degeneracy_tol_eV: float | None = None,
    ) -> dict[str, Any]:
        target_atoms = self._target_atoms(atoms)
        if target_atoms is None:
            raise RuntimeError("Attach atoms (or pass `atoms=...`) before requesting Wannier bands/Fermi level")
        return self.model.predict_wannier_bands_and_fermi(
            target_atoms,
            k_mesh=k_mesh,
            k_points=k_points,
            nelect_wannier=nelect_wannier,
            valence_override=valence_override,
            smearing_eV=smearing_eV,
            scheme=scheme,
            dtype=self.dtype,
            velocity_direction=velocity_direction,
            degeneracy_tol_eV=degeneracy_tol_eV,
        )
