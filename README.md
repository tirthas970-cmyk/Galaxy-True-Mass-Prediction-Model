# Estimating stellar masses in early galaxies with JWST

**Tirtha Saha and Oscar Liu** · [Final analysis notebook](Scaled_UP_v9_N50000_final.ipynb) · [Open in Colab](https://colab.research.google.com/github/tirthas970-cmyk/Galaxy-True-Mass-Prediction-Model/blob/main/Scaled_UP_v9_N50000_final.ipynb)

A small population of young stars can contribute a large share of a galaxy’s light. We test how allowing a recent burst of star formation changes stellar mass estimates from eight JWST/NIRCam bands at redshifts 5–7.

## Results

The final revision 9 notebook reports the following results on **7,500 held-out simulated galaxies**. Coverage is the fraction of true masses inside each method’s nominal 68% interval.

| Method | Mass RMSE (dex) | Bias (dex) | Coverage |
| --- | ---: | ---: | ---: |
| Smooth-only neural posterior estimation (NPE) | 0.313 | +0.157 | 52.6% |
| Burst-aware NPE | 0.263 | +0.012 | 68.8% |
| MassBurstNet regression | 0.250 | +0.004 | 68.2% |
| Hamiltonian Monte Carlo (HMC) for every galaxy | 0.240 | −0.003 | 67.8% |
| **Final pipeline with selective HMC** | **0.241** | **−0.003** | **67.8%** |

The final pipeline reduced RMSE by about 23% relative to the smooth-only baseline. See the saved benchmark in Cell 5. The all-HMC row is a separate comparison.

For **1,331 observed galaxies** passing the quality cuts in Cell 9, the median difference in log stellar mass (pipeline minus smooth-only) was **−0.13 dex**. The 16th and 84th percentiles were −0.29 and −0.03 dex. True masses are unknown for these galaxies, so this measures how the modeling choice affects the estimates. The simulation benchmark depends on the physics used to generate the test galaxies.

## How the analysis works

1. **Simulate photometry.** Bagpipes generates 50,000 galaxies split into 35,000 training, 7,500 validation and 7,500 test examples. An additional 100,000 simulations train the forward emulator.
2. **Infer physical parameters.** The burst-aware NPE ensemble proposes combinations of galaxy properties consistent with the measured light. A smooth-only ensemble provides the baseline.
3. **Compare with direct regression.** MassBurstNet independently estimates stellar mass and burst strength.
4. **Check the proposed solutions.** The emulator predicts fluxes for the NPE samples. The pipeline reweights the samples and uses HMC when too few effectively contribute. Validation data determine the routing threshold.

## Run the final notebook

1. Open the Colab link above and save a working copy. A GPU is recommended for the full run. The notebook also supports CPU execution.
2. Run **Cell 1** to install the three pinned packages in the Colab Python environment.

   ```bash
   pip install sbi==0.27.0 bagpipes==1.3.6 astro-sedpy==0.4.1
   ```

3. For a smaller test with 3,000 simulations and one seed, insert a code cell immediately before **Cell 2** and run `%env QUICK_TEST=1`. For the reported 50,000-simulation, five-seed configuration, use a fresh runtime or set `%env QUICK_TEST=0` before Cell 2.
4. Run **Cells 2–5** in order for simulation, training and the benchmark. In Colab, Cell 2 requests Drive access and writes data, checkpoints and results under `MyDrive/JWST_Galaxy_True_Mass_Scaled/`. Outside Colab, it uses `./JWST_Galaxy_True_Mass_Scaled/`. Use a clean output directory for an independent run, since the notebook reuses cached results.
5. **Cells 6–8** cover diagnostics, changes to the simulation physics and the learning curve. **Cell 9** uses the DAWN JWST Archive by default and needs network access. Check the catalog settings before running it.

The installation command assumes Colab’s existing scientific Python stack. The table above transcribes saved outputs. Hardware, library versions and updates to external catalogs can affect reruns.

## Repository guide

| Path | Purpose |
| --- | --- |
| [Scaled_UP_v9_N50000_final.ipynb](Scaled_UP_v9_N50000_final.ipynb) | Reference implementation and saved results for the paper |
| [Outside_check_W24_v2.ipynb](Outside_check_W24_v2.ipynb) | Separate comparison with Weibel et al. (2024). Run after Cell 9 and check that it loads `results/real_galaxy_masses_v9_N50000.csv`, since it can fall back to a smaller run. |
| [archive/](archive/) | Early prototypes, intermediate scaled runs, revision 8 and the earlier revision 9 notebook. Use the final notebook above for the reported analysis. |
| [shared_physics/](shared_physics/), [stage1_amorizedNPE/](stage1_amorizedNPE/), [stage2_mutli_task_node/](stage2_mutli_task_node/) | Earlier standalone Python modules for simulation, inference and regression |

## Authors and contributions

Tirtha Saha and Oscar Liu co-wrote *Mitigating Stellar Mass Overestimation in High-Redshift JWST Galaxies Via Physics-Guided Neural Posterior Estimation and Hamiltonian Monte Carlo*.

- **Tirtha Saha** contributed the simulation and training modules, the scaled notebook revisions and the external catalog comparison.
- **Oscar Liu** contributed to the early NPE notebook, including work with simulated spectra and photometric filters, and updated the final Colab notebook.

These descriptions cover contributions visible in the repository history. Work done together or outside GitHub may not appear in individual commits.
