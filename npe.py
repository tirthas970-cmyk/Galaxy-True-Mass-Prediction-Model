import torch
import torch.nn as nn
from sbi.neural_nets import posterior_nn

input_dim = 6
output_dim = 1

neural_net = posterior_nn(
    model='nsf',              # Neural Spline Flow
    hidden_features=50,
    num_transforms=5          # 5 sequential transformation steps
)

print("Stage 1 NPE Neural Network Architecture successfully built!")
print(neural_net)