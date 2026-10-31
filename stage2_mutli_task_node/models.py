import torch
import torch.nn as nn

class MultiTaskDataWeightingNode(nn.Module):
    def __init__(self, input_dim=6, param_dim=3, sgr_dim=3):
        super().__init__()
        # shared feature extractor 
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        self.param_head = nn.Linear(256, param_dim) # task 1
        self.sfr_gradient_head = nn.Linear(256, sgr_dim) # task 2 --> predicts sfr gradient
        self.variance_head = nn.Sequential( #task 3 
            nn.Linear(256, input_dim),
            nn.Softplus() # ensures variance is positive
        )

    def forward(self, x):
        features = self.shared(x)
        params = self.param_head(features)
        sfr_gradient = self.sfr_gradient_head(features)
        variance_mask = self.variance_head(features)
        return params, sfr_gradient, variance_mask

# handles the optimizing paramters using a Heteroscedastic Guassian Likelihood approach 
# also MSE
class FullMultiTaskLoss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, pred_params, true_params, pred_sfr_grad, true_sfr_grad, variance_mask):
        variance_mask = torch.clamp(variance_mask, min=1e-6) # prevents log0 calculation faliures or / 0
        
        param_diff_sq = (pred_params - true_params) ** 2
        
        # negative log-likelihood loss 
        param_loss = 0.5 * torch.mean(
            (param_diff_sq / variance_mask[:, :3]) + torch.log(variance_mask[:, :3])
        )
        
        # mse 
        sfr_loss = nn.functional.mse_loss(pred_sfr_grad, true_sfr_grad)
        
        total_loss = param_loss + 0.5 * sfr_loss # single scalar val
        return total_loss

