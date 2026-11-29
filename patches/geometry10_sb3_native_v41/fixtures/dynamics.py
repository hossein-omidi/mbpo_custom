import torch
from torch import nn
WEATHER_DIM=8
POWER_DIM=10
class GaussianDeltaNet(nn.Module):
    def __init__(self, hidden_dim, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Linear(hidden_dim, output_dim))
class DynamicsEnsemble:
    def __init__(self, num_models=5, num_elites=3, hidden_dim=64, lr=0.001, device='cpu', seed=0):
        self.device = torch.device(device)
        self.num_models = int(num_models)
        self.weather_nets = [GaussianDeltaNet(hidden_dim, WEATHER_DIM, 2).to(self.device)
                             for _ in range(self.num_models)]
        self.power_nets = [GaussianDeltaNet(hidden_dim, POWER_DIM, 1).to(self.device)
                           for _ in range(self.num_models)]
        self.rng = __import__('numpy').random.default_rng(seed)
