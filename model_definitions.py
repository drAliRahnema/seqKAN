# filename: model_definitions.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

try:
    from torchdiffeq import odeint_adjoint as odeint
except ImportError:
    def odeint(*args, **kwargs): raise ImportError("torchdiffeq is not installed.")

try:
    from efficient_kan import KAN as EfficientKAN
except ImportError:
    class EfficientKAN(nn.Module):
        def __init__(self, *args, **kwargs): super().__init__(); raise ImportError("torch-efficient-kan not installed.")

logger = logging.getLogger(__name__)

# --- 1. CONFIGURATION (Centralized) ---
class Config:
    SEQ_LENGTH: int = 20
    NUM_FEATURES: int = 2
    MODEL_HYPERPARAMS: dict = {
        "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
        "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
        "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
        "LSTM_NUM_LAYERS": 2, "KAN_GRID_SIZE": 5, "KAN_SPLINE_ORDER": 3,
        "KAN_INTERNAL_HIDDEN_DIM": 128, "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
        "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'dopri5', "ODE_STEP_SIZE": 0.1
    }
    CLASS_LABELS: dict = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
    OUTPUT_DIM: int = len(CLASS_LABELS)

# --- 2. MODEL COMPONENTS ---
class ODEFunc(nn.Module):
    def __init__(self, hidden_dim: int, config: dict):
        super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim))
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)

class RandomFourierFeatures(nn.Module):
    def __init__(self, input_dim: int, config: dict):
        super().__init__(); self.output_dim = config['RKHS_DIM']; w = torch.randn(input_dim, self.output_dim // 2) * config['RKHS_SIGMA']; b = torch.rand(self.output_dim // 2) * 2 * torch.pi; self.register_buffer("w", w); self.register_buffer("b", b)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5

# --- 3. ENCODERS (All designed to return a single vector [B, D]) ---
class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, config: dict):
        super().__init__(); self.output_dim = config['MLP_HIDDEN_DIM']; self.mlp = nn.Sequential(nn.Linear(in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.mlp(x.view(x.size(0), -1))

class LSTMEncoder(nn.Module):
    def __init__(self, in_dim: int, config: dict):
        super().__init__(); self.output_dim = config['LSTM_HIDDEN_DIM']; self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=config['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True); self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor: lstm_out, _ = self.lstm(x); return self.fc(lstm_out[:, -1, :])

class KANEncoder(nn.Module):
    def __init__(self, in_dim: int, config: dict):
        super().__init__(); self.output_dim = config['KAN_HIDDEN_DIM']; architecture = [in_dim, config.get('KAN_INTERNAL_HIDDEN_DIM', 128), self.output_dim]
        self.kan = EfficientKAN(layers_hidden=architecture, grid_size=config['KAN_GRID_SIZE'], spline_order=config['KAN_SPLINE_ORDER'])
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.kan(x.view(x.size(0), -1))

class Conv1DEncoder(nn.Module):
    def __init__(self, in_dim: int, config: dict):
        super().__init__(); channels = config['CONV1D_CHANNELS']; kernel = config['CONV1D_KERNEL']; self.output_dim = channels[-1]
        self.conv_layers = nn.Sequential(nn.Conv1d(in_dim, channels[0], kernel, padding=kernel//2), nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm1d(channels[1]), nn.ReLU())
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
    def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.permute(0, 2, 1); x = self.conv_layers(x); x = self.adaptive_pool(x); return x.squeeze(-1)

class Conv2DEncoder(nn.Module):
    def __init__(self, in_dim: int, config: dict):
        super().__init__(); channels = config['CONV2D_CHANNELS']; kernel = config['CONV2D_KERNEL']; self.output_dim = config['CONV2D_OUTPUT_DIM']
        self.conv_layers = nn.Sequential(nn.Conv2d(1, channels[0], kernel, padding=kernel//2), nn.BatchNorm2d(channels[0]), nn.ReLU(), nn.MaxPool2d((2,1)), nn.Conv2d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm2d(channels[1]), nn.ReLU(), nn.MaxPool2d((2,1)))
        with torch.no_grad(): dummy_out = self.conv_layers(torch.randn(1, 1, Config.SEQ_LENGTH, in_dim)); self.flattened_size = dummy_out.view(1, -1).size(1)
        self.fc = nn.Linear(self.flattened_size, self.output_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.unsqueeze(1); x = self.conv_layers(x); x = x.view(x.size(0), -1); return self.fc(x)

# --- 4. MAIN CLASSIFIER (Unified and Corrected) ---
class AblationClassifier(nn.Module):
    def __init__(self, output_dim: int, device: torch.device, **config: dict):
        super().__init__(); self.config = config; self.device = device; self.encoder_type = config.get('encoder_type')
        if self.encoder_type in ['mlp', 'kan']: encoder_input_dim = Config.NUM_FEATURES * Config.SEQ_LENGTH
        else: encoder_input_dim = Config.NUM_FEATURES
        self.rkhs_layer = None
        if config.get('use_rkhs', False):
            self.rkhs_layer = RandomFourierFeatures(Config.NUM_FEATURES, config)
            if self.encoder_type not in ['mlp', 'kan']: encoder_input_dim = config['RKHS_DIM']
            else: encoder_input_dim = config['RKHS_DIM'] * Config.SEQ_LENGTH
        encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
        self.encoder = encoder_map[self.encoder_type](encoder_input_dim, config).to(device)
        encoder_output_dim = self.encoder.output_dim
        self.ode_func = None
        if config.get('use_ode', False): self.ode_func = ODEFunc(encoder_output_dim, config).to(device)
        self.classifier_head = nn.Sequential(nn.Linear(encoder_output_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.encoder_type in ['mlp', 'kan']:
            if self.rkhs_layer: B,S,F = x.shape; encoder_input = self.rkhs_layer(x.view(B*S, F)).view(B, -1)
            else: encoder_input = x.view(x.size(0), -1)
        else:
            if self.rkhs_layer: B,S,F = x.shape; encoder_input = self.rkhs_layer(x.view(B*S, F)).view(B, S, -1)
            else: encoder_input = x
        initial_representation = self.encoder(encoder_input)
        final_representation = initial_representation
        if self.ode_func:
            time_grid = torch.tensor([0., 1.], device=self.device)
            ode_output = odeint(self.ode_func, initial_representation, time_grid, method=self.config.get('ODE_METHOD', 'dopri5'), options={'step_size': self.config.get('ODE_STEP_SIZE')})
            final_representation = ode_output[-1]
        return self.classifier_head(final_representation)