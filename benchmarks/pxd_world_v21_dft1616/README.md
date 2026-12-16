# PxD-World v2.1 on DFT-1616

The eight-shell model reached **0.387665%** mean density error across 578 blind perturbed crystals. It reduced the mean error by 53.58% relative to EdenGNN and 35.59% relative to PxD-Bridge DFT-1616. It won on 568 and 566 of the 578 perturbed crystals respectively. The benchmark covers 79 elements. [Verified summary and SHA-256 digests](summary.json) give full precision.

| Model | Reference 578 (%) | Perturbed 578 (%) | Pert100 (%) | Raw band MAE (meV) | Aligned band MAE (meV) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2.1 converged | 0.346204 | 0.387665 | 0.371066 | 122.9587 | 63.5482 |
| v2.1 frozen trial | 0.354525 | 0.395319 | 0.377354 | 121.4011 | 60.7536 |
| v2.0 converged | 1.503129 | 1.561696 | 1.558540 | 249.6945 | 123.7410 |
| EdenGNN | 0.684518 | 0.835192 | 0.841722 | 116.0747 | 67.5673 |
| PxD-Bridge DFT-1616 | 0.537027 | 0.601903 | 0.580661 | 111.7918 | 66.8910 |

Both v2.1 modes improve mean aligned band MAE over both baselines on ten H-free crystals. Both trail the baselines in raw MAE. The mean signed shift for converged SCF is -88.5744 meV. At identical weights, SCF improved density error on 447 of 578 perturbed crystals and 75 of 100 Pert100 cases. Aligned band MAE improved on five of ten crystals and increased by 2.7946 meV on average. The small band sample limits generalization.

![Projection, training, blind density and VASP band comparison](comparison.png)

## Verification

Training job 328368 ran on one NVIDIA L40. The training driver recorded 56.31 minutes. Epoch 56 of 56 minimized validation error at 0.222756%. The density decoder and frozen backbone each have zero trainable parameters. The bridge, multipole projection, flow and variational functional contain 1,025,993 trainable parameters in total. Several choices changed together, including the upstream bridge warm start. This comparison cannot isolate the effect of the radial basis on prediction error.

All 1,156 SCF solves converged with no FP64 retries. The mean was 6.356401 iterations and the maximum was 13. The zero-step trial is an ablation, with no solves performed. The maximum discrepancy between native and accelerated field evaluation was 2.13163e-14 e/Å³. Tightening the tolerance on the two independent FP64 checks changed Eρ by at most 1.98434e-8 percentage points.

| Suite and mode | SCF converged | Mean iterations | Max analytical residual (e) | Max raw grid residual (e) | Max corrected residual (e) | Max total electron error (e) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bench578_ref converged | 578/578 | 6.0779 | 1.9984e-15 | 5.4747e-10 | 1.2431e-15 | 1.3849e-7 |
| bench578_ref frozen_trial | 0/578 | 0.0000 | 1.7764e-15 | 5.4256e-10 | 9.5641e-16 | 1.3849e-7 |
| bench578_pert converged | 578/578 | 6.6349 | 2.2204e-15 | 5.9604e-10 | 1.4743e-15 | 4.8188e-8 |
| bench578_pert frozen_trial | 0/578 | 0.0000 | 1.7208e-15 | 5.9029e-10 | 1.6069e-15 | 4.8188e-8 |
| pert100 converged | 100/100 | 6.5700 | 9.9920e-16 | 2.5040e-10 | 7.5850e-16 | 2.2579e-8 |
| pert100 frozen_trial | 0/100 | 0.0000 | 1.0825e-15 | 2.3862e-10 | 7.0532e-16 | 2.2579e-8 |

The maximum raw grid discrepancy increased from 7.99475e-14 e in v2.0 to 5.96039e-10 e in v2.1. The converged FP32 coefficients had up to 1.82358e-6 e of roundoff before the FP64 projection. The analytical column refers to the projected coefficients. Raw and corrected columns measure only the deformation density. Total error also includes the finite-precision atomic reference.

| Shells | Unconstrained projection Eρ (%) | Neutral projection Eρ (%) |
| ---: | ---: | ---: |
| 3 | 0.626165071 | 0.624646155 |
| 6 | 0.133352780 | 0.133352774 |
| 8 | 0.062829814 | 0.062829814 |
| 10 | 0.042470871 | 0.042470870 |
| 12 | 0.033863909 | 0.033863911 |

The 20-cell GPU audit took 38.38 seconds on the successful Cholesky run. Eight shells reduced the neutral mean below the 0.35% criterion with 392 coefficients per site. The largest radial Gram condition number was 1.000000000000148. The maximum numerical quadrature differences from the analytical monopole and dipole tables were 1.09093e-13 e and 4.89331e-14 e·Å respectively.

## What the projection measures

[The 20-cell audit](audit_cholesky.json) uses full periodic FFT grids of small DFT-1616 crystals with 1–6 sites, including BN, GaSb, CoN, AgO, AlOTa, MoW, Pu and Hg. All cases are from the training pool. No blind grids enter basis selection. The subset favors small, often symmetric cells and includes multiple W compounds.

For each cell, the script forms the complete design matrix with periodic images and solid harmonics through ℓ = 6. It scales each column to unit norm, solves an FP64 least-squares problem with a ridge of 10⁻¹¹ and enforces neutrality through the corresponding constrained normal equations. It reports the mean per-crystal L1 density error at the L2 solution. This estimate depends on the sample and ridge. It is neither an optimum of the L1 metric nor a prediction from a trained model.

The three-shell baseline uses v2.0 checkpoint tables at 4 Å. The other four candidates use nested PAW-scaled Gaussian primitives at 4.5 Å. Each radial function contains the factor r^ℓ and a compact (1 − r²/r_c²)³ taper. Weighted QR orthogonalizes the primitives separately for each species and degree. The common radial L2 norm is 0.02. Closed-form beta and confluent hypergeometric integrals of the primitives are transformed using the same QR matrix. [The verifier](../../scripts/verify_pxd_world_v21_dft1616.py) independently checks all 119 table rows and seven degrees with 256-point Gauss–Legendre quadrature. The radial Gram condition number describes one center and degree. It does not measure the condition of a periodic multicenter design or the full SCF Hessian.

## Training and controls

[The sampler manifest](probes_manifest.json) records 1,544 bulk, 40 additional W and 32 low-dimensional structures. The split holds out 2% of each structure's grid, capped at 2,048 points. [Compatibility checks](compatibility.json) confirm byte-for-byte equality of the sampled arrays with v2.0 for validation and the first 16 epochs. The two evaluation suites share no material IDs with training. Pert100 is a subset of the 578 perturbed cases.

The seven-depth dual-parity cache holds 24,468 atoms. The bridge reads frozen EquiformerV3 OMat24 features at depths 2, 4 and 7 to retain the upstream DFT-1616 bridge initialization. Only its bridge state is loaded. A species-conditioned, equivariant head in the flow predicts 8 × 49 multipoles per atom. It sees no density probe coordinates. The decoder contains only analytical tables. The flow uses one Euler step with 32 channels. The variational layer has width 96, initial drive scale 0.01 and minimum hardness 3. The default v1 and v2.0 model paths remain available.

[The training log](metrics.json) records 56 cosine-scheduled epochs with batches of eight, 512 uniform and 512 importance probes per cell. Loss terms include the converged L1 error, RMSE with weight 0.12, mean residual with weight 0.05, trial L1 with weight 0.20 and flow regularization. Each cell has a separate neutrality constraint and reciprocal operator. The solver limits remain 100 SCF and 160 adjoint iterations. The independent-cell checks compare both output coefficients and implicit gradients. The checkpoint minimizes the held-out uniform error. The evaluation uses the same checkpoint, features and trial for both states. Zero iterations skips only the variational update.

## Evaluation protocol

[Bench500](bench500.json) gives equal weight to each of 578 reference and perturbed pairs. The error is 100 times the mean absolute difference in Vρ divided by NELECT. [Pert100](pert100.json) uses the original CSV convention with the CHGCAR header volume and FP32 DFT density. The evaluator compares native field values with batched full-grid reconstruction and checks that the SCF and decoder use identical charge and Cartesian dipole maps. It removes coefficient roundoff by reprojecting in FP64. Analytical neutrality, raw grid quadrature, the residual after subtracting the discrete G = 0 mode and total electron error including the FP32 atomic reference are reported separately. [The precision check](precision_check.json) repeats selected variational roots with a 10⁻¹¹ RMS tolerance.

[Band results](bands.json) and [k points and eigenvalues](bands_eigenvalues.npz) cover the locked ten H-free crystals. Each of the 20 new VASP 6.3.2 runs uses ICHARG = 11 and LMAXMIX = 6. [Reused reference data](bands_reuse.json) include the identical ICHARG = 12 atomic PAW occupancies and paired EdenGNN and PxD-Bridge calculations. The driver checks occupancy, input, density and EIGENVAL hashes. The DFT reference is the fixed-charge band calculation on the SCF density. The mask retains states at or above the DFT Fermi energy minus 4 eV. Aligned MAE removes one mean signed shift per crystal. The archived learned-augmentation scores are kept separate.

## Reproduction

The remote run is under `/path/to/hpc_home/running/PxD_EPC/pxd_world_v21_dft1616/`. The [checkpoint](PxD-World-v21-PAWBasis-DFT1616.pt) requires the separate OMat24 file. POTCAR data stay on the cluster. The [source archive](pxd_v21_src.tar.gz) captures the original training environment's project files. The current repository includes additional tests, compatibility checks and offline reporting scripts.

To recheck the downloaded files from the repository root, keep the v2.0 benchmark sibling in place and run

```powershell
python scripts/verify_pxd_world_v21_dft1616.py
python scripts/plot_pxd_world_v21_dft1616.py
python -c "import torch,pytest; torch.serialization.add_safe_globals([slice]); raise SystemExit(pytest.main(['-q','tests','--disable-warnings']))"
```

The test command registers the standard Python slice type for older e3nn tables under PyTorch's weights-only loader. The [pytest log](logs/pytest_all.log) records the full run.