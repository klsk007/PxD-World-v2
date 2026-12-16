"""PxD-EPC: Closed-loop O(3)-equivariant Electron-Phonon Coupling architecture.

Couples electron density multipoles and long-range metallic screening back into
conservative potential energy, forces, and virial stress for hydride superconductors.
"""

import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

__version__ = "0.3.0"

from .epc_functional import EPCFunctionalHead, FermiDOSHead
from .flow_epc import NativeMultipoleDecoder, ScreenedFlowBridge
from .graph import (
    DifferentiableCrystalGraph,
    build_crystal_graph,
    minimum_image_displacement,
)
from .model import PxDEPCCalculator, PxDEPCConfig, PxDEPCModel
from .physical_basis import (
    AnalyticalPhysicalBasisDecoder,
    AtomicRadialDensity,
    build_paw_radial_basis_from_potcar,
    parse_potcar_radial_density,
)
from .sadl import (
    SusceptibilitySADLLoss,
    extract_invariant_electronic_features,
    extract_polar_susceptibility_features,
    representation_diagnostics,
    sadl_excitation,
    sadl_regularizer_readout,
    sadl_supply_loss,
    sadl_transmission,
)
from .screening import COULOMB_EV_A, ScreenedHartreeLayer
from .variational_scf import (
    ImplicitPCGSolve,
    ImplicitVariationalSCF,
    PxDSCFModel,
    SCFFunctional,
    VariationalMultipoleSCF,
    VariationalSCFConfig,
    VariationalSCFLayer,
    solve_variational_scf,
)
from .wannier_epw import (
    DEFAULT_WANNIER_VALENCE_BY_SYMBOL,
    UNIFIED_WANNIER_SPECS,
    AtomShellSlice,
    EquivariantWannierHead,
    MissingWannierValenceError,
    WannierBasisSpec,
    WannierRPlan,
    allen_dynes_tc,
    auto_epw_k_mesh,
    bloch_bands_and_velocities,
    bloch_eigvalsh_fast,
    canonicalize_vasp_hr_to_poscar,
    compute_epw_tc_and_conductivity,
    enumerate_lattice_r_vectors,
    extract_band_spectrum_from_hr,
    parse_valence_spec,
    read_wannier90_hr,
    shift_hr_onsite_energy,
    solve_fermi_level,
    write_band_spectrum_npz,
    write_wannier90_hr,
)

__all__ = [
    "__version__",
    "DifferentiableCrystalGraph",
    "build_crystal_graph",
    "minimum_image_displacement",
    "COULOMB_EV_A",
    "ScreenedHartreeLayer",
    "ScreenedFlowBridge",
    "NativeMultipoleDecoder",
    "AnalyticalPhysicalBasisDecoder",
    "AtomicRadialDensity",
    "build_paw_radial_basis_from_potcar",
    "parse_potcar_radial_density",
    "EPCFunctionalHead",
    "FermiDOSHead",
    "PxDEPCConfig",
    "PxDEPCModel",
    "VariationalSCFConfig",
    "VariationalSCFLayer",
    "VariationalMultipoleSCF",
    "SCFFunctional",
    "ImplicitPCGSolve",
    "ImplicitVariationalSCF",
    "solve_variational_scf",
    "PxDSCFModel",
    "PxDEPCCalculator",
    "SusceptibilitySADLLoss",
    "extract_invariant_electronic_features",
    "extract_polar_susceptibility_features",
    "representation_diagnostics",
    "sadl_excitation",
    "sadl_regularizer_readout",
    "sadl_supply_loss",
    "sadl_transmission",
    "DEFAULT_WANNIER_VALENCE_BY_SYMBOL",
    "UNIFIED_WANNIER_SPECS",
    "AtomShellSlice",
    "WannierBasisSpec",
    "WannierRPlan",
    "parse_valence_spec",
    "EquivariantWannierHead",
    "MissingWannierValenceError",
    "enumerate_lattice_r_vectors",
    "extract_band_spectrum_from_hr",
    "write_band_spectrum_npz",
    "read_wannier90_hr",
    "write_wannier90_hr",
    "shift_hr_onsite_energy",
    "solve_fermi_level",
    "bloch_eigvalsh_fast",
    "bloch_bands_and_velocities",
    "canonicalize_vasp_hr_to_poscar",
    "allen_dynes_tc",
    "auto_epw_k_mesh",
    "compute_epw_tc_and_conductivity",
]

# Response is an opt-in wrapper. No legacy modules, defaults or checkpoint
# registrations are modified when importing this API.
from . import dielectric
from .dielectric import *  # noqa: F403

__all__ += dielectric.__all__
