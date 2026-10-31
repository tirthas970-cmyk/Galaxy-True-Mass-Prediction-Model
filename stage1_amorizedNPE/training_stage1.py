import sys
import os
import torch
import numpy as np
from sbi.inference import NPE
from sbi.utils import BoxUniform
from sbi.neural_nets import posterior_nn
import matplotlib.pyplot as plt
import seaborn as sns

# Add root directory to path to import shared physics
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from shared_physics.simulator import production_sps_simulator, FILTER_RANGES

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Formatting 
sns.set_theme(style="ticks", context="talk")
plt.rcParams.update({
    "font.family": "serif",
    "text.usetex": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 6,
    "ytick.major.size": 6,
})

# Allowed physical parameters prior
prior = BoxUniform(
    low=torch.tensor([8.5, 0.1, 0.1]).to(device),
    high=torch.tensor([11.5, 0.7, 2.5]).to(device)
)

neural_net = posterior_nn(
    model='nsf',
    hidden_features=128,
    num_transforms=8
)
inference = NPE(prior=prior, density_estimator=neural_net, device=device)

num_simulations = 500 
print(f"Generating {num_simulations} synthesized galaxies")
theta_samples = prior.sample((num_simulations,))
x_samples = torch.stack([production_sps_simulator(t) for t in theta_samples]).to(device)

inference.append_simulations(theta_samples, x_samples)

print("Training Stage 1 NPE...")
density_estimator = inference.train(max_num_epochs=100)
posterior = inference.build_posterior(density_estimator)

# real galaxy by JWST
true_theta = torch.tensor([10.0, 0.3, 0.5])
x_obs_log = production_sps_simulator(true_theta).to(device)

print("Sampling posterior distribution cloud...")
raw_samples = posterior.sample((2000,), x=x_obs_log, reject_outside_prior=False)

samples_np = raw_samples.detach().cpu().numpy()
samples_np += np.random.normal(0, 1e-4, size=samples_np.shape)

mean = np.mean(samples_np, axis=0)
covariance = np.cov(samples_np, rowvar=False)

variance_inflation_factor = 2.5
broad_covariance = covariance * variance_inflation_factor

jitter = 1e-3
for _ in range(10):
    try:
        cov_jittered = broad_covariance + np.eye(broad_covariance.shape[0]) * jitter
        L = np.linalg.cholesky(cov_jittered)
        break
    except np.linalg.LinAlgError:
        jitter *= 10
else:
    L = np.diag(np.sqrt(np.maximum(np.diag(broad_covariance), 1e-3)))

noise = np.random.normal(size=(2000, len(mean)))
broad_proposal_samples = mean + np.dot(noise, L.T)
broad_proposal_samples = torch.tensor(broad_proposal_samples, dtype=torch.float32).to(device)

torch.save(broad_proposal_samples, "broad_proposal_samples.pt")
torch.save(x_obs_log, "x_obs_log.pt")  # <-- ADD THIS LINE
print("Stage 1 complete! Saved 'broad_proposal_samples.pt' and 'x_obs_log.pt'.")
print("Stage 1 complete! Saved 'broad_proposal_samples.pt'.")

def plot_stage1_diagnostics(raw_samples_np, broad_samples_np, x_obs_log_np, filter_ranges_dict):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax0 = axes[0]
    sns.kdeplot(x=raw_samples_np[:, 0], y=raw_samples_np[:, 2], ax=ax0, cmap="Oranges", fill=True, thresh=0.05, alpha=0.5)
    sns.kdeplot(x=broad_samples_np[:, 0], y=broad_samples_np[:, 2], ax=ax0, cmap="Blues", fill=False, thresh=0.05, alpha=0.8, linewidths=2)

    ax0.scatter([], [], color="orange", alpha=0.6, label="Raw NPE (Simulator Bound)")
    ax0.plot([], [], color="blue", linewidth=2, label="Broad Proposal (Stage 3 Net)")
    ax0.set_xlabel(r"Stellar Mass $\log_{10}(M_\star / M_\odot)$")
    ax0.set_ylabel(r"Dust Attenuation $A_V$ (mag)")
    ax0.set_title("Parameter Proposal Space", fontsize=16, fontweight="bold", pad=15)
    ax0.legend(loc="upper left")
    ax0.grid(True, linestyle=":", alpha=0.5)

    ax1 = axes[1]
    filter_centers = np.array([np.mean(rng) for rng in filter_ranges_dict.values()])
    ax1.scatter(filter_centers, x_obs_log_np, color="black", s=120, zorder=5, label="Observed Galaxy Pixel", marker="D")
    ax1.plot(filter_centers, x_obs_log_np, color="black", linestyle="--", alpha=0.4, zorder=4)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, (band, (lam_min, lam_max)) in enumerate(filter_ranges_dict.items()):
        ax1.axvspan(lam_min, lam_max, color=colors[i], alpha=0.1, zorder=1)
        ax1.text(np.mean([lam_min, lam_max]), ax1.get_ylim()[1] - 0.2, band.upper(), ha="center", va="top", fontsize=10, alpha=0.6)

    ax1.set_xlabel(r"Wavelength $\lambda$ ($\AA$)")
    ax1.set_ylabel(r"Flux $\log_{10}(F_\nu / \mu\mathrm{Jy})$")
    ax1.set_title("JWST Multi-Band Flux Spectrum", fontsize=16, fontweight="bold", pad=15)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.show()

plot_stage1_diagnostics(samples_np, broad_proposal_samples.cpu().numpy(), x_obs_log.cpu().numpy(), FILTER_RANGES)