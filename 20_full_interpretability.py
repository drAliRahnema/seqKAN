# filename: 20_full_interpretability_v8.py

# ... (تمام بخش‌های قبلی کد بدون تغییر باقی می‌مانند) ...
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
import pandas as pd
import shap
import lime
import lime.lime_tabular

# --- 1. وارد کردن کتابخانه‌ها و تعاریف مدل ---
# ... (این بخش دقیقاً مانند قبل است) ...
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
# SECTION A: CENTRALIZED DEFINITIONS (بدون تغییر)
# ==============================================================================
class Config:
    SEQ_LENGTH: int = 20; NUM_FEATURES: int = 2
    CLASS_LABELS: dict = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
    OUTPUT_DIM: int = len(CLASS_LABELS)
    MODEL_HYPERPARAMS: Dict[str, Any] = { "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 128, "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3, "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64, "LSTM_NUM_LAYERS": 2, "RKHS_DIM": 128, "RKHS_SIGMA": 10.0, "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'rk4', "ODE_STEP_SIZE": 0.1, "KAN_HIDDEN_DIM": 64, "KAN_INTERNAL_HIDDEN_DIM": 256, "KAN_GRID_SIZE": 8, "KAN_SPLINE_ORDER": 3, }
class ODEFunc(nn.Module):
    def __init__(self, hidden_dim: int, params: Dict[str, Any]): super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, params['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(params['ODE_HIDDEN_DIM'], hidden_dim))
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)
class RandomFourierFeatures(nn.Module):
    def __init__(self, input_dim: int, params: Dict[str, Any]): super().__init__(); self.output_dim = params['RKHS_DIM']; w = torch.randn(input_dim, self.output_dim // 2) * params['RKHS_SIGMA']; b = torch.rand(self.output_dim // 2) * 2 * np.pi; self.register_buffer("w", w); self.register_buffer("b", b)
    def forward(self, x: torch.Tensor) -> torch.Tensor: return torch.cat([torch.cos(x @ self.w + self.b), torch.sin(x @ self.w + self.b)], dim=-1) * (2.0 / self.output_dim) ** 0.5
class LSTM_then_KAN_Encoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__();
        if not EFFICIENT_KAN_AVAILABLE: raise NotImplementedError("LSTM_then_KAN_Encoder requires 'torch-efficient-kan'.")
        self.lstm_hidden_dim = params['LSTM_HIDDEN_DIM']; self.lstm = nn.LSTM(in_dim, self.lstm_hidden_dim, num_layers=params['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True)
        self.lstm_fc = nn.Linear(self.lstm_hidden_dim * 2, self.lstm_hidden_dim); self.output_dim = params['KAN_HIDDEN_DIM']
        kan_input_dim = self.lstm_hidden_dim; architecture = [kan_input_dim, params['KAN_INTERNAL_HIDDEN_DIM'], self.output_dim]
        self.kan = EfficientKAN(layers_hidden=architecture, grid_size=params['KAN_GRID_SIZE'], spline_order=params['KAN_SPLINE_ORDER'])
    def forward(self, x: torch.Tensor) -> torch.Tensor: lstm_out, _ = self.lstm(x); last_step_out = lstm_out[:, -1, :]; lstm_embedding = F.relu(self.lstm_fc(last_step_out)); kan_output = self.kan(lstm_embedding); return kan_output
class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]): super().__init__(); self.output_dim = params['MLP_HIDDEN_DIM']; self.mlp = nn.Sequential(nn.Linear(Config.SEQ_LENGTH * in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.mlp(x.view(x.shape[0], -1))
class LSTMEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]): super().__init__(); self.output_dim = params['LSTM_HIDDEN_DIM']; self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=params['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True); self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor: lstm_out, _ = self.lstm(x); return self.fc(lstm_out[:, -1, :])
class Conv1DEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__(); channels = params['CONV1D_CHANNELS']; kernel = params['CONV1D_KERNEL']
        self.conv_layers = nn.Sequential(nn.Conv1d(in_dim, channels[0], kernel_size=kernel, padding=kernel // 2), nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(channels[0], channels[1], kernel_size=kernel, padding=kernel // 2), nn.BatchNorm1d(channels[1]), nn.ReLU())
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1); self.output_dim = channels[-1]
    def forward(self, x: torch.Tensor) -> torch.Tensor: x = x.permute(0, 2, 1); x = self.conv_layers(x); x = self.adaptive_pool(x); return x.squeeze(-1)
class UnifiedClassifier(nn.Module):
    def __init__(self, params: Dict[str, Any]):
        super().__init__(); self.params = params; self.encoder_type = params.get('encoder_type')
        encoder_input_dim = Config.NUM_FEATURES; self.rkhs_layer: Optional[RandomFourierFeatures] = None
        if params.get('use_rkhs', False):
            self.rkhs_layer = RandomFourierFeatures(Config.NUM_FEATURES, params); encoder_input_dim = self.rkhs_layer.output_dim
        encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "conv1d": Conv1DEncoder, "lstm_then_kan": LSTM_then_KAN_Encoder}
        if self.encoder_type not in encoder_map: raise ValueError(f"Unknown encoder_type: {self.encoder_type}")
        self.encoder = encoder_map[self.encoder_type](encoder_input_dim, params); encoder_output_dim = self.encoder.output_dim
        self.ode_func: Optional[ODEFunc] = None
        if params.get('use_ode', False): self.ode_func = ODEFunc(encoder_output_dim, params)
        self.classifier_head = nn.Sequential(nn.Linear(encoder_output_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, Config.OUTPUT_DIM))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoder_input = x
        if self.rkhs_layer: B, S, F = x.shape; x_flat_features = x.view(B * S, F); encoder_input = self.rkhs_layer(x_flat_features).view(B, S, -1)
        representation = self.encoder(encoder_input)
        if self.ode_func:
            time_grid = torch.tensor([0., 1.], device=representation.device)
            ode_output = odeint(self.ode_func, representation, time_grid, method=self.params.get('ODE_METHOD', 'rk4'), options={'step_size': self.params.get('ODE_STEP_SIZE', 0.1)})
            representation = ode_output[-1]
        return self.classifier_head(representation)
# ... (تمام توابع و کلاس‌های دیگر بدون تغییر باقی می‌مانند) ...
CRYPTO_TYPE_TO_ANALYZE: str = sys.argv[1] if len(sys.argv) > 1 else "All"
DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RESULTS_DIR = Path('output_data/ablation_results_17_kan_optimized')
INTERPRET_DIR = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / "interpretability_plots"
DATA_DIR = Path('output_data/final_dataset')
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
def load_data_for_interpretation(crypto_type: str) -> Optional[tuple]:
    dataset_path = DATA_DIR / f"dataset_{crypto_type}"
    try:
        logger.info(f"Loading data from: {dataset_path}"); X_train = np.load(dataset_path / f"multiclass_{crypto_type}_const_20_X_train.npy"); X_test = np.load(dataset_path / f"multiclass_{crypto_type}_const_20_X_test.npy"); return X_train, X_test
    except FileNotFoundError: logger.error(f"Dataset files not found in {dataset_path}. Cannot perform SHAP/LIME."); return None
def interpret_kan_model(model: UnifiedClassifier, model_name: str):
    if not hasattr(model, 'encoder') or not isinstance(model.encoder, LSTM_then_KAN_Encoder): return
    kan_module = model.encoder.kan; logger.info("--- 1. KAN-Specific Analysis ---")
    pass # Placeholder for brevity

# <<< *** تابع run_shap_analysis با بهینه‌سازی حافظه *** >>>
def run_shap_analysis(model: UnifiedClassifier, model_name: str, train_data: np.ndarray, test_data: np.ndarray):
    logger.info("--- 2. Running SHAP Analysis (using KernelExplainer, memory-optimized) ---")
    try:
        train_data_flat = train_data.reshape(train_data.shape[0], -1)
        test_data_flat = test_data.reshape(test_data.shape[0], -1)
        feature_names = [f'{kind}_P{i+1}' for i in range(Config.SEQ_LENGTH) for kind in ['Size', 'IAT']]
        
        def predictor_fn(numpy_flat_array):
            # --- بهینه‌سازی: پردازش در بچ‌های کوچکتر برای کاهش مصرف حافظه ---
            batch_size = 32 # این عدد را می‌توانید بر اساس حافظه GPU خود تنظیم کنید
            all_probs = []
            for i in range(0, numpy_flat_array.shape[0], batch_size):
                batch_numpy = numpy_flat_array[i:i+batch_size]
                with torch.no_grad():
                    tensor_3d = torch.from_numpy(batch_numpy).float().view(-1, Config.SEQ_LENGTH, Config.NUM_FEATURES).to(DEVICE)
                    logits = model(tensor_3d)
                    probs = F.softmax(logits, dim=1).cpu().numpy()
                    all_probs.append(probs)
            return np.concatenate(all_probs, axis=0)

        background_summary = shap.kmeans(train_data_flat, 50)
        explainer = shap.KernelExplainer(predictor_fn, background_summary)

        # <<< *** تغییر کلیدی: کاهش شدید تعداد نمونه‌های تست *** >>>
        num_test_samples = 2 # فقط ۲ نمونه را برای جلوگیری از خطای حافظه تحلیل می‌کنیم
        
        # <<< *** تغییر کلیدی: کاهش nsamples برای کاهش تعداد فراخوانی مدل *** >>>
        nsamples_for_shap = 100 # به جای مقدار پیش‌فرض بزرگ، از 100 نمونه استفاده می‌کنیم
        
        test_samples_to_explain = test_data_flat[np.random.choice(test_data_flat.shape[0], num_test_samples, replace=False)]
        
        logger.info(f"Calculating SHAP values for {num_test_samples} test samples with nsamples={nsamples_for_shap} (this may take a while)...")
        shap_values = explainer.shap_values(test_samples_to_explain, nsamples=nsamples_for_shap)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, features=test_samples_to_explain, feature_names=feature_names, show=False, plot_type="bar", class_names=list(Config.CLASS_LABELS.keys()))
        plt.title(f"SHAP Global Feature Importance for {model_name}")
        plt.tight_layout()
        plot_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_shap_summary.png"; plt.savefig(plot_path); plt.close()
        logger.info(f"Saved SHAP summary plot to: {plot_path}")

    except Exception as e:
        logger.error(f"SHAP analysis failed for {model_name}: {e}", exc_info=True)

# ... (سایر توابع مانند run_lime_analysis و main بدون تغییر باقی می‌مانند) ...
def run_lime_analysis(model: UnifiedClassifier, model_name: str, train_data: np.ndarray, test_data: np.ndarray):
    # ... (این تابع بدون تغییر باقی می‌ماند) ...
    logger.info("--- 3. Running LIME Analysis (for one instance) ---")
    try:
        train_data_flat = train_data.reshape(train_data.shape[0], -1); test_data_flat = test_data.reshape(test_data.shape[0], -1)
        feature_names = [f'{kind}_P{i+1}' for i in range(Config.SEQ_LENGTH) for kind in ['Size', 'IAT']]
        def predictor_fn(numpy_flat_array):
            with torch.no_grad():
                tensor_3d = torch.from_numpy(numpy_flat_array).float().view(-1, Config.SEQ_LENGTH, Config.NUM_FEATURES).to(DEVICE)
                logits = model(tensor_3d)
                return F.softmax(logits, dim=1).cpu().numpy()
        explainer = lime.lime_tabular.LimeTabularExplainer(train_data_flat, feature_names=feature_names, class_names=list(Config.CLASS_LABELS.keys()), mode='classification')
        instance_idx = 0; instance_to_explain = test_data_flat[instance_idx]; logger.info(f"Explaining test instance #{instance_idx} with LIME...")
        explanation = explainer.explain_instance(instance_to_explain, predictor_fn, num_features=10)
        html_path = INTERPRET_DIR / f"{model_name.replace('+', '_')}_lime_instance_{instance_idx}.html"
        explanation.save_to_file(str(html_path)); logger.info(f"Saved LIME explanation to: {html_path}")
    except Exception as e: logger.error(f"LIME analysis failed for {model_name}: {e}", exc_info=True)
def main():
    # ... (این تابع بدون تغییر باقی می‌ماند) ...
    if not EFFICIENT_KAN_AVAILABLE: logger.error("Cannot run without 'torch-efficient-kan'."); return
    logger.info(f"===== Starting Full Interpretability Analysis for Dataset: '{CRYPTO_TYPE_TO_ANALYZE}' =====")
    INTERPRET_DIR.mkdir(parents=True, exist_ok=True)
    interpretation_data = load_data_for_interpretation(CRYPTO_TYPE_TO_ANALYZE)
    if interpretation_data is None: return
    train_data, test_data = interpretation_data
    results_csv_path = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / f"final_comparison_{CRYPTO_TYPE_TO_ANALYZE}.csv"
    if not results_csv_path.exists(): logger.error(f"Results summary CSV not found at {results_csv_path}. Run script 17 first."); return
    results_df = pd.read_csv(results_csv_path)
    for index, row in results_df.iterrows():
        model_name = row['Model']
        logger.info(f"\n{'='*70}\n--- Analyzing Model: {model_name} ---\n{'='*70}")
        config_suffix = {'use_ode': '+ODE' in model_name, 'use_rkhs': '+RKHS' in model_name}
        if 'LSTM_then_KAN' in model_name: config_suffix['encoder_type'] = 'lstm_then_kan'
        elif 'LSTM' in model_name: config_suffix['encoder_type'] = 'lstm'
        elif 'Conv1D' in model_name: config_suffix['encoder_type'] = 'conv1d'
        elif 'MLP' in model_name: config_suffix['encoder_type'] = 'mlp'
        else: logger.warning(f"Could not determine encoder for {model_name}. Skipping."); continue
        full_config = {**Config.MODEL_HYPERPARAMS, **config_suffix}
        try:
            model = UnifiedClassifier(params=full_config); model.to(DEVICE)
            model_dir = RESULTS_DIR / CRYPTO_TYPE_TO_ANALYZE / model_name.replace('+', '_')
            if load_best_model(model, model_dir):
                interpret_kan_model(model, model_name)
                run_shap_analysis(model, model_name, train_data, test_data)
                run_lime_analysis(model, model_name, train_data, test_data)
        except Exception as e: logger.error(f"Failed to process {model_name}: {e}", exc_info=True)
        finally:
            if 'model' in locals(): del model
            gc.collect();
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    logger.info("\n✅ Full interpretability analysis complete.")
if __name__ == '__main__':
    main()