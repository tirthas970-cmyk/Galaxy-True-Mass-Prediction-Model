import torch
import torch.nn as nn
from sbi.utils import build_neural_ne


input_dim = 6
output_dim = 1

neural_net = build_neural_net(
    input_dim=input_dim,
    output_dim=output_dim,
    hidden_features=50,
    num_transformers=5, # 5 sequential transformations for complex-shaped probability curves
    model='nsf' # neural spline flow
)

print("Stage 1 NPE Neural Network Architecture successfully built!")
print(neural_net)