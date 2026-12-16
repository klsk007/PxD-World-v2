# PxD-World v2 (`Private Research Repository`)

**Zero-parameter analytical PAW physical-basis projection replacing the `EdenGNN` neural density decoder** for universal periodic-table self-consistent electro-atomic world models.

## Key Highlights (`v2.1` on `DFT-1616`)

- **0 trainable decoder parameters**: replaces the 2.07M-parameter `EdenGNN` neural density decoder with 8-shell per-$(Z, \ell)$ QR-orthonormalized PAW-scaled compact radial basis functions (`src/pxd_epc/physical_basis.py`, Gram condition number $\kappa_{\max} = 1.000000000000148$).
- **0 trainable backbone parameters**: reuses frozen `EquiformerV3 OMat24` features at depths 2, 4, and 7.
- **1.03M lightweight adapter** (Bridge + Flow + Multipole Head + Variational SCF), trained in **56.3 min** on a single NVIDIA L40.
- **Blind periodic-table generalization (578 perturbed crystals, 79 elements)**: **`0.3877%`** mean $E_\rho$ (**−53.58%** vs. `EdenGNN`, winning 568/578; **−35.59%** vs. `PxD-Bridge DFT-1616`, winning 566/578), 100% SCF convergence across all 1,156 blind grids, exact analytical charge neutrality ($\le 2.22\times 10^{-15}$ e), and `60.8–63.5 meV` aligned VASP `ICHARG=11` band MAE across 10 strictly H-free non-hydride crystals.

## Checkpoint

- `checkpoints/PxD-World-v21-PAWBasis-DFT1616.pt` (`4.86 MB`, SHA-256: `fdd20fa67183ee2a3ca4049de168ec237d79227e82446ddf680ce3ddbbce7b7a`)

## Related Predecessor (`PxD-World v0.3.0`)

- Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).
