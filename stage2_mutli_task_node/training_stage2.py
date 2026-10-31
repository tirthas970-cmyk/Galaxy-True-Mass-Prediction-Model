import sys
import os
import torch
import torch.optim as optim
import matplotlib.pyplot as plt


# Add root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from shared_physics.simulator import production_sps_simulator
from models import MultiTaskDataWeightingNode, FullMultiTaskLoss

device = "cuda" if torch.cuda.is_available() else "cpu"

# load stage 1
stage1_path = os.path.join(os.path.dirname(__file__), '../stage1_npe/broad_proposal_samples.pt')
broad_proposal_samples = torch.load(stage1_path).to(device)
num_proposal_samples = broad_proposal_samples.shape[0]
obs_path = os.path.join(os.path.dirname(__file__), '../stage1_npe/x_obs_log.pt')
x_obs_log = torch.load(obs_path).to(device)

stage2_model = MultiTaskDataWeightingNode(input_dim=6, param_dim=3, sgr_dim=3).to(device)
criterion = FullMultiTaskLoss()
optimizer = optim.Adam(stage2_model.parameters(), lr=1e-3)

epochs = 50
batch_size = 64

print("starting")
for epoch in range(epochs):
    stage2_model.train()
    optimizer.zero_grad()
    
    indices = torch.randint(0, num_proposal_samples, (batch_size,))
    batch_theta = broad_proposal_samples[indices].to(device)
    
    batch_x = torch.stack([production_sps_simulator(t) for t in batch_theta]).to(device)
    true_sfr_grad = batch_theta[:, :3].to(device)
    
    pred_params, pred_sfr_grad, variance_mask = stage2_model(batch_x)
    loss = criterion(pred_params, batch_theta, pred_sfr_grad, true_sfr_grad, variance_mask)
    
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

torch.save(stage2_model.state_dict(), "stage2_weights.pth")
print("Stage 2 weights saved successfully!")

print("running visualization ")
stage2_model.eval()

with torch.no_grad():
    obs_tensor = x_obs_log.unsqueeze(0).to(device)
    pred_params, pred_sfr_grad, variance_mask = stage2_model(obs_tensor)

pred_mass, pred_age, pred_dust = pred_params.cpu().numpy()[0]
sfr_grad_values = pred_sfr_grad.cpu().numpy()[0]
sigmas = variance_mask.cpu().numpy()[0]

print("  -> Predicted Parameters:")
print(f"     • Stellar Mass (log): {pred_mass:.2f}")
print(f"     • Age: {pred_age:.2f}")
print(f"     • Dust Attenuation (Av): {pred_dust:.2f}")
print(f"  -> Predicted SFR Gradient Vector: {sfr_grad_values}")

filter_names = ['F115W', 'F150W', 'F200W', 'F277W', 'F356W', 'F444W']

plt.figure(figsize=(10, 4.5))
plt.bar(filter_names, sigmas, color='crimson', alpha=0.75, edgecolor='black', linewidth=1.2)
plt.axhline(1.0, color='black', linestyle='--', linewidth=1.5, label='Baseline Variance Threshold ($\sigma^2 = 1.0$)')

plt.xlabel("JWST Filter Bands", fontsize=12, fontweight='bold')
plt.ylabel(r"Predicted Variance ($\sigma^2$)", fontsize=12, fontweight='bold')
plt.title("Stage 2 Multi-Task Heteroscedastic Noise Mask (Outshining Detector)", fontsize=13, fontweight='bold')
plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.legend(fontsize=10)
plt.tight_layout()

plt.savefig("stage2_variance_mask_diagnostic.png", dpi=300)
plt.show()
print("Saved diagnostic plot as 'stage2_variance_mask_diagnostic.png'.")