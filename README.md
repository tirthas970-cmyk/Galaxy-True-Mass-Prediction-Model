# Estimating stellar masses with JWST

**Tirtha Saha and Oscar Liu** · [Final notebook](Scaled_UP_v9_N50000_final.ipynb) · [Open in Colab](https://colab.research.google.com/github/tirthas970-cmyk/Galaxy-True-Mass-Prediction-Model/blob/main/Scaled_UP_v9_N50000_final.ipynb)

Young stars can make galaxies unusually bright. We use eight JWST/NIRCam bands to test how recent bursts of star formation affect stellar mass estimates at redshifts 5–7. A neural network proposes galaxy properties, and a forward model checks them against the observed light. The pipeline uses Hamiltonian Monte Carlo when too few proposals fit well.

## Results

- **7,500 simulated galaxies** — Allowing bursts reduced mass RMSE by **23%**, from 0.313 to 0.241 dex.
- **1,331 observed galaxies** — Mass estimates were **0.13 dex lower** at the median than estimates from the smooth-only model. True masses are unknown for this sample.

## Run in Colab

Run Cell 1 to install dependencies. For a quick test, run `%env QUICK_TEST=1` before Cell 2. Run Cells 2–5 for the simulation benchmark and continue through Cell 9 for JWST data. Outputs are saved in Google Drive under `MyDrive/JWST_Galaxy_True_Mass_Scaled/`.

[Weibel et al. comparison](Outside_check_W24_v2.ipynb) · [Earlier notebooks](archive/)

## Contributions

Tirtha Saha developed the simulation and training modules, scaled runs and catalog comparison. Oscar Liu worked on early neural posterior estimation and photometric filters and updated the final notebook. Both co-wrote the paper.
