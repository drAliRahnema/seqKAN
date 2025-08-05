# filename: 19_interpret_lstm_kan_models.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import logging
import sympy
import gc
import numpy as np
from typing import Dict, Any, List, Optional

# --- 1. وارد کردن کتابخانه‌ها و تعاریف مدل ---
# This part ensures the script is standalone by including all necessary definitions from 17_kan_optimized.py.
try:
    from efficient_kan import KAN as EfficientKAN, KANLinear
    EFFICIENT_KAN_AVAILABLE = True
except ImportError:
    EFFICIENT_KAN_AVAILABLE = False
    class EfficientKAN(nn.Module):
        def __init__(self, *args, **kwargs): super().__init__(); raise ImportError("torch-efficient-kan not installed.")
    class KANLinear(nn.Module):
        def __init__(self, *args, **kwargs): super().__init__(); raise ImportError("torch-efficient-kan not installed.")
try:
    from torchdiffeq import odeint_adjoint as odeint
except ImportError:
    print("WARNING: 'torchdiffeq' not found. ODE models will not function.")
    def odeint(*args, **kwargs): raise ImportError("torchdiffeq is not installed.")

# ==============================================================================
# SECTION A: CENTRALIZED DEFINITIONS (کپی شده از 17_kan_optimized.py)
# ==============================================================================
class Config:
    # Basic settings needed for model instantiation
    SEQ_LENGTH: int = 20
    NUM_FEATURES: int = 2
    CLASS_LABELS: dict = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
    OUTPUT_DIM: int = len(CLASS_LABELS)

    # All hyperparameters are needed to correctly instantiate the models
    MODEL_HYPERPARAMS: Dict[str, Any] = {
        "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 128,
        "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
        "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
        "LSTM_NUM_LAYERS": 2,
        "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
        "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'rk4', "ODE_STEP_SIZE": 0.1,
        "KAN_HIDDEN_DIM": 64, "KAN_INTERNAL_HIDDEN_DIM": 256,
        "KAN_GRID_SIZE": 8, "KAN_SPLINE_ORDER": 3,
    }

class ODEFunc(nn.Module):
    def __init__(self, hidden_dim: int, params: Dict[str, Any]):
        super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, params['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(params['ODE_HIDDEN_DIM'], hidden_dim))
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)

class RandomFourierFeatures(nn.Module):
    def __init__(self, input_dim: int, params: Dict[str, Any]):
        super().__init__(); self.output_dim = params['RKHS_DIM']; w = torch.randn(input_dim, self.output_dim // 2) * params['RKHS_SIGMA']; b = torch.rand(self.output_dim // 2) * 2 * np.pi; self.register_buffer("w", w); self.register_buffer("b", b)
    def forward(self, x: torch.Tensor) -> torch.Tensor: x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5

class LSTM_then_KAN_Encoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__()
        if not EFFICIENT_KAN_AVAILABLE: raise NotImplementedError("LSTM_then_KAN_Encoder requires 'torch-efficient-kan'.")
        self.lstm_hidden_dim = params['LSTM_HIDDEN_DIM']
        self.lstm = nn.LSTM(in_dim, self.lstm_hidden_dim, num_layers=params['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True)
        self.lstm_fc = nn.Linear(self.lstm_hidden_dim * 2, self.lstm_hidden_dim)
        self.output_dim = params['KAN_HIDDEN_DIM']
        kan_input_dim = self.lstm_hidden_dim
        architecture = [kan_input_dim, params['KAN_INTERNAL_HIDDEN_DIM'], self.output_dim]
        self.kan = EfficientKAN(layers_hidden=architecture, grid_size=params['KAN_GRID_SIZE'], spline_order=params['KAN_SPLINE_ORDER'])
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x); last_step_out = lstm_out[:, -1, :]; lstm_embedding = F.relu(self.lstm_fc(last_step_out)); kan_output = self.kan(lstm_embedding); return kan_output

# Dummy encoders needed for UnifiedClassifier to initialize, though they won't be used
class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]): super().__init__(); self.output_dim=1
    def forward(self, x: torch.Tensor) -> torch.Tensor: return x
class LSTMEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]): super().__init__(); self.output_dim=1
    def forward(self, x: torch.Tensor) -> torch.Tensor: return x
class Conv1DEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]): super().__init__(); self.output_dim=1
    def forward(self, x: torch.Tensor) -> torch.Tensor: return x

class UnifiedClassifier(nn.Module):
    def __init__(self, params: Dict[str, Any], device: torch.device):
        super().__init__()
        self.params = params; self.encoder_type = params.get('encoder_type')
        encoder_input_dim = Config.NUM_FEATURES
        self.rkhs_layer: Optional[RandomFourierFeatures] = None
        if params.get('use_rkhs', False):
            self.rkhs_layer = RandomFourierFeatures(Config.NUM_FEATURES, params); encoder_input_dim = self.rkhs_layer.output_dim
        encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "conv1d": Conv1DEncoder, "lstm_then_kan": LSTM_then_KAN_Encoder}
        self.encoder = encoder_map[self.encoder_type](encoder_input_dim, params)
        encoder_output_dim = self.encoder.output_dim
        self.ode_func: Optional[ODEFunc] = None
        if params.get('use_ode', False): self.ode_func = ODEFunc(encoder_output_dim, params)
        self.classifier_head = nn.Sequential(nn.Linear(encoder_output_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, Config.OUTPUT_DIM))
    def forward(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        encoder_input = x
        if self.rkhs_layer: B, S, F = x.shape; x_flat_features = x.view(B * S, F); encoder_input = self.rkhs_layer(x_flat_features).view(B, S, -1)
        representation = self.encoder(encoder_input)
        if self.ode_func:
            time_grid = torch.tensor([0., 1.], device=representation.device)
            ode_output = odeint(self.ode_func, representation, time_grid, method=self.params.get('ODE_METHOD', 'rk4'), options={'step_size': self.params.get('ODE_STEP_SIZE', 0.1)})
            representation = ode_output[-1]
        return self.classifier_head(representation)

# ==============================================================================
# SECTION B: INTERPRETABILITY SCRIPT LOGIC
# ==============================================================================
CRYPTO_TYPE_TO_ANALYZE: str = sys.argv[1] if len(sys.argv) > 1 else "All"
DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RESULTS_DIR = Path('output_data/ablation_results_17_kan_optimized') # <-- Updated Path
INTERPRET_DIR = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / "interpretability_plots"

def setup_logger() -> logging.Logger:
    log = logging.getLogger(__name__); log.setLevel(logging.INFO)
    if not log.handlers: handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')); log.addHandler(handler)
    return log
logger = setup_logger()

def load_best_model(model: nn.Module, model_dir: Path) -> bool:
    best_model_path = model_dir / 'best_model.pth'
    if not best_model_path.exists(): logger.warning(f"No best model found at: {best_model_path}"); return False
    try: model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True)); model.eval(); logger.info(f"Successfully loaded best model from: {best_model_path}"); return True
    except Exception as e: logger.error(f"Failed to load model from {best_model_path}: {e}"); return False

def get_symbolic_representation(kan_layer: KANLinear, input_vars: list) -> list:
    formulas = []
    with torch.no_grad():
        for out_idx in range(kan_layer.out_features):
            base_formula, spline_formula = 0, 0
            for in_idx in range(kan_layer.in_features):
                weight = kan_layer.base_weight[out_idx, in_idx].item()
                if abs(weight) > 1e-4: base_formula += weight * input_vars[in_idx]
                spline_mag = torch.mean(torch.abs(kan_layer.spline_weight[out_idx, in_idx])).item()
                if spline_mag > 1e-2: spline_formula += sympy.Function(f'φ_{in_idx},{out_idx}')(input_vars[in_idx])
            formulas.append(base_formula + spline_formula)
    return formulas

def interpret_kan_model(model: UnifiedClassifier, model_name: str):
    if not hasattr(model, 'encoder') or not isinstance(model.encoder, LSTM_then_KAN_Encoder):
        logger.warning(f"Model '{model_name}' is not LSTM_then_KAN-based. Skipping."); return
    
    # Access the KAN module within the hybrid encoder
    kan_module = model.encoder.kan
    
    logger.info("--- Plotting Learned Activation Functions from KAN component ---")
    try:
        for i, layer in enumerate(kan_module.layers):
            if not isinstance(layer, KANLinear): continue
            in_features, out_features = layer.in_features, layer.out_features
            max_in_to_plot, max_out_to_plot = min(8, in_features), min(8, out_features) # Plot more connections
            
            fig, axes = plt.subplots(max_out_to_plot, max_in_to_plot, figsize=(4 * max_in_to_plot, 3 * max_out_to_plot), sharex=True, sharey=True, squeeze=False)
            with torch.no_grad():
                for out_idx in range(max_out_to_plot):
                    for in_idx in range(max_in_to_plot):
                        ax = axes[out_idx, in_idx]
                        x_grid = torch.linspace(-2.5, 2.5, 100, device=DEVICE)
                        x_plot = torch.zeros(100, in_features, device=DEVICE); x_plot[:, in_idx] = x_grid
                        
                        y_base_isolated = layer.base_activation(x_plot[:, [in_idx]]) * layer.base_weight[out_idx, in_idx]
                        isolated_spline_bases = layer.b_splines(x_plot)[:, in_idx, :]
                        isolated_spline_weights = layer.spline_weight[out_idx, in_idx, :]
                        y_spline_isolated = torch.einsum('ib,b->i', isolated_spline_bases, isolated_spline_weights)
                        y_total_isolated = y_base_isolated + y_spline_isolated
                        
                        ax.plot(x_grid.cpu().numpy(), y_total_isolated.cpu().numpy(), color='black', linewidth=2)
                        ax.plot(x_grid.cpu().numpy(), y_base_isolated.cpu().numpy(), color='deepskyblue', linestyle='--')
                        ax.plot(x_grid.cpu().numpy(), y_spline_isolated.cpu().numpy(), color='darkorange', linestyle='-.')
                        ax.set_title(f'LSTM_Feat[{in_idx}] -> KAN_Out[{out_idx}]', fontsize=9); ax.grid(True)

            p1 = plt.Line2D([0], [0], color='black', linewidth=2, label='Total φ(x)')
            p2 = plt.Line2D([0], [0], color='deepskyblue', linestyle='--', label='Base (Linear)')
            p3 = plt.Line2D([0], [0], color='darkorange', linestyle='-.', label='Spline (Non-linear)')
            fig.legend(handles=[p1, p2, p3], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
            fig.suptitle(f"KAN Activations for {model_name} - Layer {i}", fontsize=16)
            plt.tight_layout(rect=[0, 0.05, 1, 0.96])
            plot_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_kan_layer_{i}_activations.png"
            fig.savefig(plot_path); plt.close(fig)
            logger.info(f"Saved KAN activation plot for layer {i} to: {plot_path}")
    except Exception as e:
        logger.error(f"Could not generate activation plots for {model_name}: {e}", exc_info=True)

    logger.info("--- Extracting Symbolic Formulas from KAN component ---")
    try:
        # The inputs to the KAN are the features from the LSTM encoder
        num_lstm_features = kan_module.layers[0].in_features
        current_vars = [sympy.Symbol(f'h_lstm_{i}') for i in range(num_lstm_features)]
        
        final_formulas_str = f"Symbolic Representation for KAN component in {model_name}:\n" + "="*60 + "\n"
        final_formulas_str += f"Input variables are the {num_lstm_features} features from the LSTM encoder's output.\n"

        for i, layer in enumerate(kan_module.layers):
            if not isinstance(layer, KANLinear): continue
            layer_formulas = get_symbolic_representation(layer, current_vars)
            final_formulas_str += f"\n--- KAN Layer {i} Formulas ---\n"
            new_vars = [sympy.Symbol(f'h_kan{i}_{j}') for j in range(layer.out_features)]
            for j, formula in enumerate(layer_formulas):
                final_formulas_str += f"{new_vars[j]} = {sympy.N(formula, 3)}\n"
            current_vars = new_vars
            
        formula_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_kan_symbolic_formula.txt"
        with open(formula_path, 'w') as f: f.write(final_formulas_str)
        logger.info(f"Saved symbolic formulas to: {formula_path}")
    except Exception as e:
        logger.error(f"Symbolic analysis failed for {model_name}: {e}", exc_info=True)

def main():
    if not EFFICIENT_KAN_AVAILABLE: logger.error("Cannot run without 'torch-efficient-kan'."); return
    logger.info(f"===== Starting LSTM-KAN Interpretability for Dataset: '{CRYPTO_TYPE_TO_ANALYZE}' =====")
    INTERPRET_DIR.mkdir(parents=True, exist_ok=True)
    
    # Models to analyze, as defined in 17_kan_optimized.py
    models_to_analyze = {
        "LSTM_then_KAN": {"encoder_type": "lstm_then_kan", "use_ode": False, "use_rkhs": False},
        "LSTM_then_KAN+RKHS": {"encoder_type": "lstm_then_kan", "use_ode": False, "use_rkhs": True},
        "LSTM_then_KAN+ODE": {"encoder_type": "lstm_then_kan", "use_ode": True, "use_rkhs": False},
        "LSTM_then_KAN+ODE+RKHS": {"encoder_type": "lstm_then_kan", "use_ode": True, "use_rkhs": True},
    }

    for model_name, config_suffix in models_to_analyze.items():
        logger.info(f"\n{'='*60}\n--- Analyzing Model: {model_name} ---\n{'='*60}")
        full_config = {**Config.MODEL_HYPERPARAMS, **config_suffix}
        try:
            # Use the UnifiedClassifier from script 17
            model = UnifiedClassifier(params=full_config, device=DEVICE)
            model.to(DEVICE) # Ensure model is on the correct device
            
            model_dir = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / model_name.replace('+', '_')
            if load_best_model(model, model_dir):
                interpret_kan_model(model, model_name)
        except Exception as e:
            logger.error(f"Failed to process {model_name}: {e}", exc_info=True)
        finally:
            if 'model' in locals(): del model
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            
    logger.info("\n✅ Interpretability analysis complete.")

if __name__ == '__main__':
    main()













# # filename: 18_interpret_kan_models.py

# import torch
# import torch.nn as nn
# import matplotlib.pyplot as plt
# from pathlib import Path
# import sys
# import logging
# import sympy
# import gc

# # --- 1. وارد کردن کتابخانه‌ها و تعاریف مدل ---
# try:
#     from efficient_kan import KAN as EfficientKAN, KANLinear
#     EFFICIENT_KAN_AVAILABLE = True
# except ImportError:
#     EFFICIENT_KAN_AVAILABLE = False
#     class EfficientKAN(nn.Module):
#         def __init__(self, *args, **kwargs): super().__init__(); raise ImportError("torch-efficient-kan not installed.")
# try:
#     from torchdiffeq import odeint_adjoint as odeint
# except ImportError:
#     print("WARNING: 'torchdiffeq' not found. ODE models will not function.")
#     def odeint(*args, **kwargs): raise ImportError("torchdiffeq is not installed.")

# # ==============================================================================
# # SECTION A: CENTRALIZED DEFINITIONS (برای استقلال اسکریپت)
# # ==============================================================================
# class Config:
#     SEQ_LENGTH: int = 20; NUM_FEATURES: int = 2
#     MODEL_HYPERPARAMS: dict = {
#         "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
#         "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
#         "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
#         "LSTM_NUM_LAYERS": 2, "KAN_GRID_SIZE": 5, "KAN_SPLINE_ORDER": 3,
#         "KAN_INTERNAL_HIDDEN_DIM": 128, "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
#         "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'dopri5', "ODE_STEP_SIZE": 0.1
#     }
#     CLASS_LABELS: dict = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
#     OUTPUT_DIM: int = len(CLASS_LABELS)

# class ODEFunc(nn.Module):
#     def __init__(self, hidden_dim: int, config: dict): super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim))
#     def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)
# class RandomFourierFeatures(nn.Module):
#     def __init__(self, input_dim: int, config: dict): super().__init__(); self.output_dim = config['RKHS_DIM']; w = torch.randn(input_dim, self.output_dim // 2) * config['RKHS_SIGMA']; b = torch.rand(self.output_dim // 2) * 2 * torch.pi; self.register_buffer("w", w); self.register_buffer("b", b)
#     def forward(self, x: torch.Tensor) -> torch.Tensor: x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5
# class MLPEncoder(nn.Module):
#     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['MLP_HIDDEN_DIM']; self.mlp = nn.Sequential(nn.Linear(in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
#     def forward(self, x: torch.Tensor) -> torch.Tensor: return self.mlp(x.view(x.size(0), -1))
# class LSTMEncoder(nn.Module):
#     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['LSTM_HIDDEN_DIM']; self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=config['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True); self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
#     def forward(self, x: torch.Tensor) -> torch.Tensor: lstm_out, _ = self.lstm(x); return self.fc(lstm_out[:, -1, :])
# class KANEncoder(nn.Module):
#     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['KAN_HIDDEN_DIM']; architecture = [in_dim, config.get('KAN_INTERNAL_HIDDEN_DIM', 128), self.output_dim]; self.kan = EfficientKAN(layers_hidden=architecture, grid_size=config['KAN_GRID_SIZE'], spline_order=config['KAN_SPLINE_ORDER'])
#     def forward(self, x: torch.Tensor) -> torch.Tensor: return self.kan(x.view(x.size(0), -1))
# class Conv1DEncoder(nn.Module):
#     def __init__(self, in_dim: int, config: dict): super().__init__(); channels = config['CONV1D_CHANNELS']; kernel = config['CONV1D_KERNEL']; self.output_dim = channels[-1]; self.conv_layers = nn.Sequential(nn.Conv1d(in_dim, channels[0], kernel, padding=kernel//2), nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm1d(channels[1]), nn.ReLU()); self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
#     def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.permute(0, 2, 1); x = self.conv_layers(x); x = self.adaptive_pool(x); return x.squeeze(-1)
# class Conv2DEncoder(nn.Module):
#     def __init__(self, in_dim: int, config: dict):
#         super().__init__(); channels = config['CONV2D_CHANNELS']; kernel = config['CONV2D_KERNEL']; self.output_dim = config['CONV2D_OUTPUT_DIM']
#         self.conv_layers = nn.Sequential(nn.Conv2d(1, channels[0], kernel, padding=kernel//2), nn.BatchNorm2d(channels[0]), nn.ReLU(), nn.MaxPool2d((2,1)), nn.Conv2d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm2d(channels[1]), nn.ReLU(), nn.MaxPool2d((2,1)))
#         with torch.no_grad():
#             dummy_out = self.conv_layers(torch.randn(1, 1, Config.SEQ_LENGTH, in_dim))
#             self.flattened_size = dummy_out.view(1, -1).size(1)
#         self.fc = nn.Linear(self.flattened_size, self.output_dim)
#     def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.unsqueeze(1); x = self.conv_layers(x); x = x.view(x.size(0), -1); return self.fc(x)
# class AblationClassifier(nn.Module):
#     def __init__(self, output_dim: int, device: torch.device, **config: dict):
#         super().__init__(); self.config = config; self.device = device; self.encoder_type = config.get('encoder_type')
#         if self.encoder_type in ['mlp', 'kan']: encoder_input_dim = Config.NUM_FEATURES * Config.SEQ_LENGTH
#         else: encoder_input_dim = Config.NUM_FEATURES
#         self.rkhs_layer = None
#         if config.get('use_rkhs', False):
#             self.rkhs_layer = RandomFourierFeatures(Config.NUM_FEATURES, config)
#             if self.encoder_type in ['mlp', 'kan']: encoder_input_dim = config['RKHS_DIM'] * Config.SEQ_LENGTH
#             else: encoder_input_dim = config['RKHS_DIM']
#         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
#         self.encoder = encoder_map[self.encoder_type](encoder_input_dim, config).to(device)
#         encoder_output_dim = self.encoder.output_dim
#         self.ode_func = ODEFunc(encoder_output_dim, config).to(device) if config.get('use_ode', False) else None
#         self.classifier_head = nn.Sequential(nn.Linear(encoder_output_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)

#     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         if self.encoder_type in ['mlp', 'kan']:
#             encoder_input = x.view(x.size(0), -1)
#         else:
#             encoder_input = x
#         if self.rkhs_layer:
#             B, S, F = x.shape
#             if self.encoder_type in ['mlp', 'kan']:
#                 encoder_input = self.rkhs_layer(x.view(B * S, F)).view(B, -1)
#             else:
#                 encoder_input = self.rkhs_layer(x.view(B * S, F)).view(B, S, -1)
#         initial_representation = self.encoder(encoder_input)
#         final_representation = initial_representation
#         if self.ode_func:
#             time_grid = torch.tensor([0., 1.], device=self.device)
#             ode_output = odeint(self.ode_func, initial_representation, time_grid, method=self.config.get('ODE_METHOD', 'dopri5'), options={'step_size': self.config.get('ODE_STEP_SIZE')})
#             final_representation = ode_output[-1]
#         return self.classifier_head(final_representation)

# # ==============================================================================
# # SECTION B: INTERPRETABILITY SCRIPT LOGIC
# # ==============================================================================
# CRYPTO_TYPE_TO_ANALYZE: str = sys.argv[1] if len(sys.argv) > 1 else "All"
# DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# RESULTS_DIR = Path('output_data/ablation_results_comprehensive_16_kan')
# INTERPRET_DIR = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / "interpretability_plots"

# def setup_logger() -> logging.Logger:
#     log = logging.getLogger(__name__); log.setLevel(logging.INFO)
#     if not log.handlers: handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')); log.addHandler(handler)
#     return log
# logger = setup_logger()

# def load_best_model(model: nn.Module, model_dir: Path) -> bool:
#     best_model_path = model_dir / 'best_model.pth'
#     if not best_model_path.exists(): logger.warning(f"No best model found at: {best_model_path}"); return False
#     try: model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True)); model.eval(); logger.info(f"Successfully loaded best model from: {best_model_path}"); return True
#     except Exception as e: logger.error(f"Failed to load model from {best_model_path}: {e}"); return False

# def get_symbolic_representation(kan_layer: KANLinear, input_vars: list) -> list:
#     formulas = []
#     with torch.no_grad():
#         for out_idx in range(kan_layer.out_features):
#             base_formula, spline_formula = 0, 0
#             for in_idx in range(kan_layer.in_features):
#                 weight = kan_layer.base_weight[out_idx, in_idx].item()
#                 if abs(weight) > 1e-4: base_formula += weight * input_vars[in_idx]
#                 spline_mag = torch.mean(torch.abs(kan_layer.spline_weight[out_idx, in_idx])).item()
#                 if spline_mag > 1e-2: spline_formula += sympy.Function(f'φ_{in_idx},{out_idx}')(input_vars[in_idx])
#             formulas.append(base_formula + spline_formula)
#     return formulas

# def interpret_kan_model(model: AblationClassifier, model_name: str):
#     if not hasattr(model, 'encoder') or not isinstance(model.encoder, KANEncoder):
#         logger.warning(f"Model '{model_name}' is not KAN-based. Skipping."); return
#     kan_module = model.encoder.kan
    
#     logger.info("--- Plotting Learned Activation Functions ---")
#     try:
#         for i, layer in enumerate(kan_module.layers):
#             if not isinstance(layer, KANLinear): continue
#             in_features, out_features = layer.in_features, layer.out_features
#             max_in_to_plot, max_out_to_plot = min(4, in_features), min(4, out_features)
#             fig, axes = plt.subplots(max_out_to_plot, max_in_to_plot, figsize=(5 * max_in_to_plot, 4 * max_out_to_plot), sharex=True, sharey=True, squeeze=False)
#             with torch.no_grad():
#                 for out_idx in range(max_out_to_plot):
#                     for in_idx in range(max_in_to_plot):
#                         ax = axes[out_idx, in_idx]
#                         x_grid = torch.linspace(-2.5, 2.5, 100, device=DEVICE)
#                         x_plot = torch.zeros(100, in_features, device=DEVICE); x_plot[:, in_idx] = x_grid
#                         y_base_isolated = layer.base_activation(x_plot)[:, [in_idx]] * layer.base_weight[out_idx, in_idx]
#                         isolated_spline_bases = layer.b_splines(x_plot)[:, in_idx, :]
#                         isolated_spline_weights = layer.spline_weight[out_idx, in_idx, :]
#                         y_spline_isolated = torch.einsum('ib,b->i', isolated_spline_bases, isolated_spline_weights)
#                         y_total_isolated = y_base_isolated + y_spline_isolated
#                         ax.plot(x_grid.cpu().numpy(), y_total_isolated.cpu().numpy(), color='black', linewidth=2)
#                         ax.plot(x_grid.cpu().numpy(), y_base_isolated.cpu().numpy(), color='deepskyblue', linestyle='--')
#                         ax.plot(x_grid.cpu().numpy(), y_spline_isolated.cpu().numpy(), color='darkorange', linestyle='-.')
#                         ax.set_title(f'In[{in_idx}] -> Out[{out_idx}]', fontsize=10); ax.grid(True)

#             # Create dummy lines for the legend
#             p1 = plt.Line2D([0], [0], color='black', linewidth=2, label='Total φ(x)')
#             p2 = plt.Line2D([0], [0], color='deepskyblue', linestyle='--', label='Base (Linear)')
#             p3 = plt.Line2D([0], [0], color='darkorange', linestyle='-.', label='Spline (Non-linear)')
#             fig.legend(handles=[p1, p2, p3], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
#             fig.suptitle(f"Activations for {model_name} - Layer {i}", fontsize=16)
#             plt.tight_layout(rect=[0, 0.06, 1, 0.96])
#             plot_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_layer_{i}_activations.png"
#             fig.savefig(plot_path); plt.close(fig)
#             logger.info(f"Saved activation plot for layer {i} to: {plot_path}")
#     except Exception as e:
#         logger.error(f"Could not generate activation plots for {model_name}: {e}", exc_info=True)

#     logger.info("--- Extracting Symbolic Formulas ---")
#     try:
#         current_vars = [sympy.Symbol(f'x_{i}') for i in range(kan_module.layers[0].in_features)]
#         final_formulas_str = f"Symbolic Representation for {model_name}:\n" + "="*60 + "\n"
#         for i, layer in enumerate(kan_module.layers):
#             if not isinstance(layer, KANLinear): continue
#             layer_formulas = get_symbolic_representation(layer, current_vars)
#             final_formulas_str += f"\n--- Layer {i} Formulas ---\n"
#             new_vars = [sympy.Symbol(f'h_{i}_{j}') for j in range(layer.out_features)]
#             for j, formula in enumerate(layer_formulas):
#                 final_formulas_str += f"{new_vars[j]} = {sympy.N(formula, 3)}\n"
#             current_vars = new_vars
#         formula_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_symbolic_formula.txt"
#         with open(formula_path, 'w') as f: f.write(final_formulas_str)
#         logger.info(f"Saved symbolic formulas to: {formula_path}")
#     except Exception as e:
#         logger.error(f"Symbolic analysis failed for {model_name}: {e}", exc_info=True)

# def main():
#     if not EFFICIENT_KAN_AVAILABLE: logger.error("Cannot run without 'torch-efficient-kan'."); return
#     logger.info(f"===== Starting KAN Interpretability for Dataset: '{CRYPTO_TYPE_TO_ANALYZE}' =====")
#     INTERPRET_DIR.mkdir(parents=True, exist_ok=True)
    
#     kan_models_to_analyze = {
#         "KAN-Only": {"encoder_type": "kan", "use_ode": False, "use_rkhs": False},
#         "KAN+ODE": {"encoder_type": "kan", "use_ode": True, "use_rkhs": False},
#         "KAN+RKHS": {"encoder_type": "kan", "use_ode": False, "use_rkhs": True},
#         "KAN+ODE+RKHS": {"encoder_type": "kan", "use_ode": True, "use_rkhs": True},
#     }

#     for model_name, config_suffix in kan_models_to_analyze.items():
#         logger.info(f"\n{'='*60}\n--- Analyzing Model: {model_name} ---\n{'='*60}")
#         full_config = {**Config.MODEL_HYPERPARAMS, **config_suffix}
#         try:
#             model = AblationClassifier(output_dim=Config.OUTPUT_DIM, device=DEVICE, **full_config)
#             model_dir = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / model_name.replace('+', '_')
#             if load_best_model(model, model_dir): interpret_kan_model(model, model_name)
#         except Exception as e:
#             logger.error(f"Failed to process {model_name}: {e}")
#         finally:
#             if 'model' in locals(): del model
#             gc.collect();
#             if torch.cuda.is_available(): torch.cuda.empty_cache()
            
#     logger.info("\n✅ Interpretability analysis complete.")

# if __name__ == '__main__':
#     main()







# # # filename: 18_interpret_kan_models.py

# # import torch
# # import torch.nn as nn
# # import matplotlib.pyplot as plt
# # from pathlib import Path
# # import sys
# # import logging
# # import sympy
# # import gc

# # # --- 1. وارد کردن کتابخانه‌ها و تعاریف مدل ---
# # # This part ensures the script is standalone and doesn't need to import from other local files.
# # try:
# #     from efficient_kan import KAN as EfficientKAN, KANLinear
# #     EFFICIENT_KAN_AVAILABLE = True
# # except ImportError:
# #     EFFICIENT_KAN_AVAILABLE = False
# #     class EfficientKAN(nn.Module):
# #         def __init__(self, *args, **kwargs): super().__init__(); raise ImportError("torch-efficient-kan not installed.")
# # try:
# #     from torchdiffeq import odeint_adjoint as odeint
# # except ImportError:
# #     print("WARNING: 'torchdiffeq' not found. ODE models will not function.")
# #     def odeint(*args, **kwargs): raise ImportError("torchdiffeq is not installed.")

# # class Config:
# #     SEQ_LENGTH: int = 20; NUM_FEATURES: int = 2
# #     MODEL_HYPERPARAMS: dict = {
# #         "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
# #         "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
# #         "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
# #         "LSTM_NUM_LAYERS": 2, "KAN_GRID_SIZE": 5, "KAN_SPLINE_ORDER": 3,
# #         "KAN_INTERNAL_HIDDEN_DIM": 128, "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
# #         "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'dopri5', "ODE_STEP_SIZE": 0.1
# #     }
# #     CLASS_LABELS: dict = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
# #     OUTPUT_DIM: int = len(CLASS_LABELS)

# # class ODEFunc(nn.Module):
# #     def __init__(self, hidden_dim: int, config: dict): super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim))
# #     def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)
# # class RandomFourierFeatures(nn.Module):
# #     def __init__(self, input_dim: int, config: dict): super().__init__(); self.output_dim = config['RKHS_DIM']; w = torch.randn(input_dim, self.output_dim // 2) * config['RKHS_SIGMA']; b = torch.rand(self.output_dim // 2) * 2 * torch.pi; self.register_buffer("w", w); self.register_buffer("b", b)
# #     def forward(self, x: torch.Tensor) -> torch.Tensor: x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5
# # class MLPEncoder(nn.Module):
# #     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['MLP_HIDDEN_DIM']; self.mlp = nn.Sequential(nn.Linear(in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
# #     def forward(self, x: torch.Tensor) -> torch.Tensor: return self.mlp(x.view(x.size(0), -1))
# # class LSTMEncoder(nn.Module):
# #     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['LSTM_HIDDEN_DIM']; self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=config['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True); self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
# #     def forward(self, x: torch.Tensor) -> torch.Tensor: lstm_out, _ = self.lstm(x); return self.fc(lstm_out[:, -1, :])
# # class KANEncoder(nn.Module):
# #     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['KAN_HIDDEN_DIM']; architecture = [in_dim, config.get('KAN_INTERNAL_HIDDEN_DIM', 128), self.output_dim]; self.kan = EfficientKAN(layers_hidden=architecture, grid_size=config['KAN_GRID_SIZE'], spline_order=config['KAN_SPLINE_ORDER'])
# #     def forward(self, x: torch.Tensor) -> torch.Tensor: return self.kan(x.view(x.size(0), -1))
# # class Conv1DEncoder(nn.Module):
# #     def __init__(self, in_dim: int, config: dict): super().__init__(); channels = config['CONV1D_CHANNELS']; kernel = config['CONV1D_KERNEL']; self.output_dim = channels[-1]; self.conv_layers = nn.Sequential(nn.Conv1d(in_dim, channels[0], kernel, padding=kernel//2), nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm1d(channels[1]), nn.ReLU()); self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
# #     def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.permute(0, 2, 1); x = self.conv_layers(x); x = self.adaptive_pool(x); return x.squeeze(-1)
# # class Conv2DEncoder(nn.Module):
# #     def __init__(self, in_dim: int, config: dict): super().__init__(); channels = config['CONV2D_CHANNELS']; kernel = config['CONV2D_KERNEL']; self.output_dim = config['CONV2D_OUTPUT_DIM']; self.conv_layers = nn.Sequential(nn.Conv2d(1, channels[0], kernel, padding=kernel//2), nn.BatchNorm2d(channels[0]), nn.ReLU(), nn.MaxPool2d((2,1)), nn.Conv2d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm2d(channels[1]), nn.ReLU(), nn.MaxPool2d((2,1)));
# #     def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.unsqueeze(1); x = self.conv_layers(x); x = x.view(x.size(0), -1); return self.fc(x)
# # class AblationClassifier(nn.Module):
# #     def __init__(self, output_dim: int, device: torch.device, **config: dict):
# #         super().__init__(); self.config = config; self.device = device; self.encoder_type = config.get('encoder_type')
# #         if self.encoder_type in ['mlp', 'kan']: encoder_input_dim = Config.NUM_FEATURES * Config.SEQ_LENGTH
# #         else: encoder_input_dim = Config.NUM_FEATURES
# #         self.rkhs_layer = None
# #         if config.get('use_rkhs', False): self.rkhs_layer = RandomFourierFeatures(Config.NUM_FEATURES, config); encoder_input_dim = config['RKHS_DIM'] * Config.SEQ_LENGTH if self.encoder_type in ['mlp', 'kan'] else config['RKHS_DIM']
# #         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
# #         self.encoder = encoder_map[self.encoder_type](encoder_input_dim, config).to(device); encoder_output_dim = self.encoder.output_dim
# #         self.ode_func = ODEFunc(encoder_output_dim, config).to(device) if config.get('use_ode', False) else None
# #         self.classifier_head = nn.Sequential(nn.Linear(encoder_output_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)
# #     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
# #         if self.encoder_type in ['mlp', 'kan']: encoder_input = x.view(x.size(0), -1)
# #         else: encoder_input = x
# #         if self.rkhs_layer: B,S,F = x.shape; encoder_input = self.rkhs_layer(x.view(B*S,F)).view(B,-1) if self.encoder_type in ['mlp','kan'] else self.rkhs_layer(x.view(B*S,F)).view(B,S,-1)
# #         initial_representation = self.encoder(encoder_input); final_representation = initial_representation
# #         if self.ode_func: ode_output = odeint(self.ode_func, initial_representation, torch.tensor([0., 1.], device=self.device), method=self.config.get('ODE_METHOD'), options={'step_size': self.config.get('ODE_STEP_SIZE')}); final_representation = ode_output[-1]
# #         return self.classifier_head(final_representation)

# # # ==============================================================================
# # # SECTION B: INTERPRETABILITY SCRIPT LOGIC
# # # ==============================================================================
# # CRYPTO_TYPE_TO_ANALYZE: str = sys.argv[1] if len(sys.argv) > 1 else "All"
# # DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # RESULTS_DIR = Path('output_data/ablation_results_comprehensive_16_kan')
# # INTERPRET_DIR = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / "interpretability_plots"

# # def setup_logger() -> logging.Logger:
# #     log = logging.getLogger(__name__); log.setLevel(logging.INFO)
# #     if not log.handlers: handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')); log.addHandler(handler)
# #     return log
# # logger = setup_logger()

# # def load_best_model(model: nn.Module, model_dir: Path) -> bool:
# #     best_model_path = model_dir / 'best_model.pth'
# #     if not best_model_path.exists(): logger.warning(f"No best model found at: {best_model_path}"); return False
# #     try: model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True)); model.eval(); logger.info(f"Successfully loaded best model from: {best_model_path}"); return True
# #     except Exception as e: logger.error(f"Failed to load model from {best_model_path}: {e}"); return False

# # def get_symbolic_representation(kan_layer: KANLinear, input_vars: list) -> list:
# #     formulas = []
# #     with torch.no_grad():
# #         for out_idx in range(kan_layer.out_features):
# #             base_formula = 0
# #             for in_idx in range(kan_layer.in_features):
# #                 weight = kan_layer.base_weight[out_idx, in_idx].item()
# #                 if abs(weight) > 1e-4: base_formula += weight * input_vars[in_idx]
# #             spline_formula = 0
# #             for in_idx in range(kan_layer.in_features):
# #                 spline_mag = torch.mean(torch.abs(kan_layer.spline_weight[out_idx, in_idx])).item()
# #                 if spline_mag > 1e-2: spline_formula += sympy.Function(f'φ_{in_idx},{out_idx}')(input_vars[in_idx])
# #             formulas.append(base_formula + spline_formula)
# #     return formulas

# # # در فایل 18_interpret_kan_models.py، این تابع را جایگزین کنید

# # def interpret_kan_model(model: AblationClassifier, model_name: str):
# #     """
# #     Performs interpretability analysis on a trained KAN-based model
# #     using the methods available in 'torch-efficient-kan'.
# #     """
# #     if not hasattr(model, 'encoder') or not isinstance(model.encoder, KANEncoder):
# #         logger.warning(f"Model '{model_name}' is not KAN-based. Skipping interpretation.")
# #         return

# #     kan_module = model.encoder.kan

# #     # 1. Plotting Learned Activation Functions
# #     logger.info("--- Plotting Learned Activation Functions ---")
# #     try:
# #         for i, layer in enumerate(kan_module.layers):
# #             if not isinstance(layer, KANLinear):
# #                 continue

# #             in_features, out_features = layer.in_features, layer.out_features
# #             max_in_to_plot, max_out_to_plot = min(4, in_features), min(4, out_features)

# #             fig, axes = plt.subplots(max_out_to_plot, max_in_to_plot,
# #                                      figsize=(5 * max_in_to_plot, 4 * max_out_to_plot),
# #                                      sharex=True, sharey=True, squeeze=False)

# #             with torch.no_grad():
# #                 for out_idx in range(max_out_to_plot):
# #                     for in_idx in range(max_in_to_plot):
# #                         ax = axes[out_idx, in_idx]
                        
# #                         x_grid = torch.linspace(-2.5, 2.5, 100, device=DEVICE)
# #                         x_plot = torch.zeros(100, in_features, device=DEVICE)
# #                         x_plot[:, in_idx] = x_grid
                        
# #                         # Isolate the base (linear) contribution
# #                         y_base_isolated = layer.base_activation(x_plot[:, [in_idx]]) * layer.base_weight[out_idx, in_idx]
                        
# #                         # Isolate the spline (non-linear) contribution
# #                         isolated_spline_bases = layer.b_splines(x_plot)[:, in_idx, :]
# #                         isolated_spline_weights = layer.spline_weight[out_idx, in_idx, :]
# #                         y_spline_isolated = torch.einsum('ib,b->i', isolated_spline_bases, isolated_spline_weights)
                        
# #                         # Total activation for this single isolated connection
# #                         y_total_isolated = y_base_isolated + y_spline_isolated

# #                         # Plot the components
# #                         ax.plot(x_grid.cpu().numpy(), y_total_isolated.cpu().numpy(), label='Total φ(x)', color='black', linewidth=2)
# #                         ax.plot(x_grid.cpu().numpy(), y_base_isolated.cpu().numpy(), label='Base (Linear)', color='deepskyblue', linestyle='--')
# #                         ax.plot(x_grid.cpu().numpy(), y_spline_isolated.cpu().numpy(), label='Spline (Non-linear)', color='darkorange', linestyle='-.')
                        
# #                         ax.set_title(f'In[{in_idx}] -> Out[{out_idx}]', fontsize=10)
# #                         ax.grid(True)

# #             # --- CRITICAL FIX for the legend ---
# #             # Create a single legend in a dedicated space instead of for the whole figure
# #             handles, labels = axes[0, 0].get_legend_handles_labels()
# #             fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.01), frameon=False)
            
# #             fig.suptitle(f"Activations for {model_name} - Layer {i}", fontsize=16)
# #             # Adjust layout to make space for the legend at the bottom
# #             plt.tight_layout(rect=[0, 0.06, 1, 0.96])
            
# #             plot_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_layer_{i}_activations.png"
# #             fig.savefig(plot_path)
# #             plt.close(fig)
# #             logger.info(f"Saved activation plot for layer {i} to: {plot_path}")

# #     except Exception as e:
# #         logger.error(f"Could not generate activation plots for {model_name}: {e}", exc_info=True)

# #     # ... The rest of the function for symbolic formula remains the same ...
# #     logger.info("--- Attempting Symbolic Formula Extraction ---")
# #     try:
# #         current_vars = [sympy.Symbol(f'x_{i}') for i in range(kan_module.layers[0].in_features)]
# #         final_formulas_str = f"Symbolic Representation for {model_name}:\n" + "="*60 + "\n"
# #         for i, layer in enumerate(kan_module.layers):
# #             if not isinstance(layer, KANLinear): continue
# #             layer_formulas = get_symbolic_representation(layer, current_vars)
# #             final_formulas_str += f"\n--- Layer {i} Formulas ---\n"
# #             new_vars = [sympy.Symbol(f'h_{i}_{j}') for j in range(layer.out_features)]
# #             for j, formula in enumerate(layer_formulas):
# #                 final_formulas_str += f"{new_vars[j]} = {sympy.N(formula, 3)}\n" # Using N to simplify floats
# #             current_vars = new_vars
# #         formula_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_symbolic_formula.txt"
# #         with open(formula_path, 'w') as f: f.write(final_formulas_str)
# #         logger.info(f"Saved symbolic formulas to: {formula_path}")
# #     except Exception as e:
# #         logger.error(f"Symbolic analysis failed for {model_name}: {e}", exc_info=True)

# # def main():
# #     if not EFFICIENT_KAN_AVAILABLE: logger.error("Cannot run without 'torch-efficient-kan'."); return
# #     logger.info(f"===== Starting KAN Interpretability for Dataset: '{CRYPTO_TYPE_TO_ANALYZE}' =====")
# #     INTERPRET_DIR.mkdir(parents=True, exist_ok=True)
    
# #     kan_models_to_analyze = {
# #         "KAN-Only": {"encoder_type": "kan", "use_ode": False, "use_rkhs": False},
# #         "KAN+ODE": {"encoder_type": "kan", "use_ode": True, "use_rkhs": False},
# #         "KAN+RKHS": {"encoder_type": "kan", "use_ode": False, "use_rkhs": True},
# #         "KAN+ODE+RKHS": {"encoder_type": "kan", "use_ode": True, "use_rkhs": True},
# #     }

# #     for model_name, config_suffix in kan_models_to_analyze.items():
# #         logger.info(f"\n{'='*60}\n--- Analyzing Model: {model_name} ---\n{'='*60}")
# #         full_config = {**Config.MODEL_HYPERPARAMS, **config_suffix}
# #         try:
# #             model = AblationClassifier(output_dim=Config.OUTPUT_DIM, device=DEVICE, **full_config)
# #             model_dir = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / model_name.replace('+', '_')
# #             if load_best_model(model, model_dir): interpret_kan_model(model, model_name)
# #         except Exception as e:
# #             logger.error(f"Failed to process {model_name}: {e}")
# #         finally:
# #             if 'model' in locals(): del model
# #             gc.collect();
# #             if torch.cuda.is_available(): torch.cuda.empty_cache()
# #     logger.info("\n✅ Interpretability analysis complete.")

# # if __name__ == '__main__':
# #     main()

# # # # # filename: 17_interpret_kan_models.py

# # # import torch
# # # import torch.nn as nn
# # # import matplotlib.pyplot as plt
# # # from pathlib import Path
# # # import sys
# # # import logging
# # # import sympy
# # # import gc

# # # # --- 1. وارد کردن کتابخانه‌های مورد نیاز ---
# # # try:
# # #     from efficient_kan import KAN as EfficientKAN, KANLinear
# # #     EFFICIENT_KAN_AVAILABLE = True
# # # except ImportError:
# # #     EFFICIENT_KAN_AVAILABLE = False
# # #     class EfficientKAN(nn.Module):
# # #         def __init__(self, *args, **kwargs): super().__init__(); raise ImportError("torch-efficient-kan not installed.")
# # # try:
# # #     from torchdiffeq import odeint_adjoint as odeint
# # # except ImportError:
# # #     print("WARNING: 'torchdiffeq' not found. ODE models will not function.")
# # #     def odeint(*args, **kwargs): raise ImportError("torchdiffeq is not installed.")


# # # # ==============================================================================
# # # # SECTION A: CENTRALIZED DEFINITIONS (برای استقلال اسکریپت)
# # # # ==============================================================================
# # # class Config:
# # #     SEQ_LENGTH: int = 20; NUM_FEATURES: int = 2
# # #     MODEL_HYPERPARAMS: dict = {
# # #         "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
# # #         "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
# # #         "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
# # #         "LSTM_NUM_LAYERS": 2, "KAN_GRID_SIZE": 5, "KAN_SPLINE_ORDER": 3,
# # #         "KAN_INTERNAL_HIDDEN_DIM": 128, "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
# # #         "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'dopri5', "ODE_STEP_SIZE": 0.1
# # #     }
# # #     CLASS_LABELS: dict = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
# # #     OUTPUT_DIM: int = len(CLASS_LABELS)

# # # # --- کپی کامل کلاس‌های مدل از فایل 16.py برای جلوگیری از خطا ---
# # # class ODEFunc(nn.Module):
# # #     def __init__(self, hidden_dim: int, config: dict): super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim))
# # #     def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)
# # # class RandomFourierFeatures(nn.Module):
# # #     def __init__(self, input_dim: int, config: dict): super().__init__(); self.output_dim = config['RKHS_DIM']; w = torch.randn(input_dim, self.output_dim // 2) * config['RKHS_SIGMA']; b = torch.rand(self.output_dim // 2) * 2 * torch.pi; self.register_buffer("w", w); self.register_buffer("b", b)
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor: x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5
# # # class MLPEncoder(nn.Module):
# # #     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['MLP_HIDDEN_DIM']; self.mlp = nn.Sequential(nn.Linear(in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor: return self.mlp(x.view(x.size(0), -1))
# # # class LSTMEncoder(nn.Module):
# # #     def __init__(self, in_dim: int, config: dict): super().__init__(); self.output_dim = config['LSTM_HIDDEN_DIM']; self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=config['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True); self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor: lstm_out, _ = self.lstm(x); return self.fc(lstm_out[:, -1, :])
# # # class KANEncoder(nn.Module):
# # #     def __init__(self, in_dim: int, config: dict):
# # #         super().__init__(); self.output_dim = config['KAN_HIDDEN_DIM']; architecture = [in_dim, config.get('KAN_INTERNAL_HIDDEN_DIM', 128), self.output_dim]
# # #         self.kan = EfficientKAN(layers_hidden=architecture, grid_size=config['KAN_GRID_SIZE'], spline_order=config['KAN_SPLINE_ORDER'])
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor: return self.kan(x.view(x.size(0), -1))
# # # class Conv1DEncoder(nn.Module):
# # #     def __init__(self, in_dim: int, config: dict): super().__init__(); channels = config['CONV1D_CHANNELS']; kernel = config['CONV1D_KERNEL']; self.output_dim = channels[-1]; self.conv_layers = nn.Sequential(nn.Conv1d(in_dim, channels[0], kernel, padding=kernel//2), nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm1d(channels[1]), nn.ReLU()); self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.permute(0, 2, 1); x = self.conv_layers(x); x = self.adaptive_pool(x); return x.squeeze(-1)
# # # class Conv2DEncoder(nn.Module):
# # #     def __init__(self, in_dim: int, config: dict): super().__init__(); channels = config['CONV2D_CHANNELS']; kernel = config['CONV2D_KERNEL']; self.output_dim = config['CONV2D_OUTPUT_DIM']; self.conv_layers = nn.Sequential(nn.Conv2d(1, channels[0], kernel, padding=kernel//2), nn.BatchNorm2d(channels[0]), nn.ReLU(), nn.MaxPool2d((2,1)), nn.Conv2d(channels[0], channels[1], kernel, padding=kernel//2), nn.BatchNorm2d(channels[1]), nn.ReLU(), nn.MaxPool2d((2,1)));
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.unsqueeze(1); x = self.conv_layers(x); x = x.view(x.size(0), -1); return self.fc(x)
# # # class AblationClassifier(nn.Module):
# # #     def __init__(self, output_dim: int, device: torch.device, **config: dict):
# # #         super().__init__(); self.config = config; self.device = device; self.encoder_type = config.get('encoder_type')
# # #         if self.encoder_type in ['mlp', 'kan']: encoder_input_dim = Config.NUM_FEATURES * Config.SEQ_LENGTH
# # #         else: encoder_input_dim = Config.NUM_FEATURES
# # #         self.rkhs_layer = None
# # #         if config.get('use_rkhs', False): self.rkhs_layer = RandomFourierFeatures(Config.NUM_FEATURES, config); encoder_input_dim = config['RKHS_DIM'] * Config.SEQ_LENGTH if self.encoder_type in ['mlp', 'kan'] else config['RKHS_DIM']
# # #         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
# # #         self.encoder = encoder_map[self.encoder_type](encoder_input_dim, config).to(device); encoder_output_dim = self.encoder.output_dim
# # #         self.ode_func = ODEFunc(encoder_output_dim, config).to(device) if config.get('use_ode', False) else None
# # #         self.classifier_head = nn.Sequential(nn.Linear(encoder_output_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)
# # #     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
# # #         if self.encoder_type in ['mlp', 'kan']: encoder_input = x.view(x.size(0), -1)
# # #         else: encoder_input = x
# # #         if self.rkhs_layer: B,S,F = x.shape; encoder_input = self.rkhs_layer(x.view(B*S,F)).view(B,-1) if self.encoder_type in ['mlp','kan'] else self.rkhs_layer(x.view(B*S,F)).view(B,S,-1)
# # #         initial_representation = self.encoder(encoder_input); final_representation = initial_representation
# # #         if self.ode_func: ode_output = odeint(self.ode_func, initial_representation, torch.tensor([0., 1.], device=self.device), method=self.config.get('ODE_METHOD'), options={'step_size': self.config.get('ODE_STEP_SIZE')}); final_representation = ode_output[-1]
# # #         return self.classifier_head(final_representation)


# # # # ==============================================================================
# # # # SECTION B: INTERPRETABILITY SCRIPT LOGIC
# # # # ==============================================================================
# # # CRYPTO_TYPE_TO_ANALYZE: str = sys.argv[1] if len(sys.argv) > 1 else "All"
# # # DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # RESULTS_DIR = Path('output_data/ablation_results_comprehensive_16_kan')
# # # INTERPRET_DIR = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / "interpretability_plots"

# # # def setup_logger() -> logging.Logger:
# # #     log = logging.getLogger(__name__); log.setLevel(logging.INFO)
# # #     if not log.handlers: handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')); log.addHandler(handler)
# # #     return log
# # # logger = setup_logger()

# # # def load_best_model(model: nn.Module, model_dir: Path) -> bool:
# # #     best_model_path = model_dir / 'best_model.pth'
# # #     if not best_model_path.exists(): logger.warning(f"No best model found at: {best_model_path}"); return False
# # #     try: model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True)); model.eval(); logger.info(f"Successfully loaded best model from: {best_model_path}"); return True
# # #     except Exception as e: logger.error(f"Failed to load model from {best_model_path}: {e}"); return False

# # # # در فایل 18_interpret_kan_models.py، این تابع را جایگزین کنید

# # # def interpret_kan_model(model: AblationClassifier, model_name: str):
# # #     """
# # #     Performs interpretability analysis on a trained KAN-based model
# # #     using the methods available in 'torch-efficient-kan'.
# # #     """
# # #     if not hasattr(model, 'encoder') or not isinstance(model.encoder, KANEncoder):
# # #         logger.warning(f"Model '{model_name}' is not KAN-based. Skipping interpretation.")
# # #         return

# # #     kan_module = model.encoder.kan

# # #     # 1. Plotting Learned Activation Functions
# # #     logger.info("--- 1. Plotting Learned Activation Functions ---")
# # #     try:
# # #         for i, layer in enumerate(kan_module.layers):
# # #             if not isinstance(layer, KANLinear): continue
            
# # #             in_features, out_features = layer.in_features, layer.out_features
# # #             max_in_to_plot, max_out_to_plot = min(4, in_features), min(4, out_features)
            
# # #             fig, axes = plt.subplots(max_out_to_plot, max_in_to_plot, 
# # #                                      figsize=(4 * max_in_to_plot, 4 * max_out_to_plot), 
# # #                                      sharex=True, sharey=True, squeeze=False)

# # #             with torch.no_grad():
# # #                 for in_idx in range(max_in_to_plot):
# # #                     for out_idx in range(max_out_to_plot):
# # #                         ax = axes[out_idx, in_idx]
                        
# # #                         x_grid = torch.linspace(-2.5, 2.5, 100, device=DEVICE)
# # #                         x_plot = torch.zeros(100, in_features, device=DEVICE)
# # #                         x_plot[:, in_idx] = x_grid

# # #                         # --- CORRECTED EINSUM LOGIC ---
# # #                         # 1. Isolate the base (linear) contribution for the specific connection
# # #                         y_base_isolated = layer.base_activation(x_plot[:, [in_idx]]) * layer.base_weight[out_idx, in_idx]

# # #                         # 2. Isolate the spline (non-linear) contribution for the specific connection
# # #                         # b_splines output shape: (n_points, in_features, n_bases)
# # #                         spline_bases = layer.b_splines(x_plot) 
                        
# # #                         # We only need the bases for the input feature we are plotting
# # #                         isolated_spline_bases = spline_bases[:, in_idx, :] # Shape: (100, n_bases)
                        
# # #                         # And the weights for the specific connection (in_idx -> out_idx)
# # #                         isolated_spline_weights = layer.spline_weight[out_idx, in_idx, :] # Shape: (n_bases,)
                        
# # #                         # Correct einsum for 2D and 1D tensors: 'ib,b->i'
# # #                         # This computes the dot product for each point in the grid
# # #                         y_spline_isolated = torch.einsum('ib,b->i', isolated_spline_bases, isolated_spline_weights)

# # #                         # 3. Total activation for this single isolated connection
# # #                         y_total_isolated = y_base_isolated + y_spline_isolated

# # #                         ax.plot(x_grid.cpu().numpy(), y_total_isolated.cpu().numpy(), label='Total φ(x)', color='black')
# # #                         ax.plot(x_grid.cpu().numpy(), y_base_isolated.cpu().numpy(), label='Base', linestyle='--')
# # #                         ax.plot(x_grid.cpu().numpy(), y_spline_isolated.cpu().numpy(), label='Spline', linestyle='-.')
                        
# # #                         ax.set_title(f'In[{in_idx}] -> Out[{out_idx}]', fontsize=10)
# # #                         ax.grid(True)

# # #             handles, labels = axes[0, 0].get_legend_handles_labels()
# # #             fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.05))
# # #             fig.suptitle(f"Activations for {model_name} - Layer {i}", fontsize=16)
# # #             plt.tight_layout(rect=[0, 0.05, 1, 0.97]);
# # #             plot_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_layer_{i}_activations.png"
# # #             fig.savefig(plot_path); plt.close(fig)
# # #             logger.info(f"Saved activation plot for layer {i} to: {plot_path}")

# # #     except Exception as e:
# # #         logger.error(f"Could not generate activation plots for {model_name}: {e}", exc_info=True)

# # #     # ... The rest of the function remains the same ...
# # #     logger.info("--- Attempting Symbolic Formula Extraction ---")
# # #     if hasattr(kan_module, 'symbolic_formula'):
# # #         # ... (code for symbolic formula)
# # #         pass
# # #     else:
# # #         logger.warning("'.symbolic_formula()' method not found in this version of efficient-kan.")
# # # def main():
# # #     if not EFFICIENT_KAN_AVAILABLE: logger.error("Cannot run without 'torch-efficient-kan'."); return
# # #     logger.info(f"===== Starting KAN Interpretability for Dataset: '{CRYPTO_TYPE_TO_ANALYZE}' =====")
# # #     INTERPRET_DIR.mkdir(parents=True, exist_ok=True)
    
# # #     kan_models_to_analyze = {
# # #         "KAN-Only": {"encoder_type": "kan", "use_ode": False, "use_rkhs": False},
# # #         "KAN+ODE": {"encoder_type": "kan", "use_ode": True, "use_rkhs": False},
# # #         "KAN+RKHS": {"encoder_type": "kan", "use_ode": False, "use_rkhs": True},
# # #         "KAN+ODE+RKHS": {"encoder_type": "kan", "use_ode": True, "use_rkhs": True},
# # #     }

# # #     for model_name, config_suffix in kan_models_to_analyze.items():
# # #         logger.info(f"\n{'='*60}\n--- Analyzing Model: {model_name} ---\n{'='*60}")
# # #         full_config = {**Config.MODEL_HYPERPARAMS, **config_suffix}
# # #         try:
# # #             model = AblationClassifier(output_dim=Config.OUTPUT_DIM, device=DEVICE, **full_config)
# # #             model_dir = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / model_name.replace('+', '_')
# # #             if load_best_model(model, model_dir): interpret_kan_model(model, model_name)
# # #         except Exception as e:
# # #             logger.error(f"Failed to process {model_name}: {e}")
# # #         finally:
# # #             if 'model' in locals(): del model
# # #             gc.collect();
# # #             if torch.cuda.is_available(): torch.cuda.empty_cache()
            
# # #     logger.info("\n✅ Interpretability analysis complete.")

# # # if __name__ == '__main__':
# # #     main()