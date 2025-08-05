# filename: 17_kan_optimized.py (Final, Professional, KAN-Optimized Version)

import gc
import logging
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchdiffeq import odeint_adjoint as odeint
from tqdm import tqdm

from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import torch.amp

# --- ایمپورت کردن کتابخانه KAN ---
try:
    from efficient_kan import KAN as EfficientKAN
    EFFICIENT_KAN_AVAILABLE = True
except ImportError:
    EFFICIENT_KAN_AVAILABLE = False
    class EfficientKAN(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            print("CRITICAL: 'torch-efficient-kan' is not installed. KAN models cannot be used.")
            raise ImportError("Cannot instantiate KAN, 'torch-efficient-kan' is not installed.")

# ======================================================================================
# --- 1. CONFIGURATION (ساختاربندی تنظیمات در یک کلاس) ---
# ======================================================================================
@dataclass
class Config:
    # --- تنظیمات اجرایی ---
    CRYPTO_TYPE_TO_TRAIN: str = sys.argv[1] if len(sys.argv) > 1 else "All"
    BATCH_SIZE: int = 128
    LEARNING_RATE: float = 1e-3
    NUM_WORKERS: int = 2
    CONTINUE_TRAINING: bool = True
    DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- تنظیمات دیتا ---
    SEQ_LENGTH: int = 20
    NUM_FEATURES: int = 2
    CLASS_LABELS: Dict[str, int] = field(default_factory=lambda: {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7})
    
    @property
    def CLASS_NAMES(self) -> List[str]:
        return [k for k, v in sorted(self.CLASS_LABELS.items(), key=lambda item: item[1])]

    @property
    def OUTPUT_DIM(self) -> int:
        return len(self.CLASS_LABELS)

    # --- مسیرها ---
    BASE_DIR: Path = Path(__file__).resolve().parent
    OUTPUT_DIR: Path = BASE_DIR / 'output_data'
    DATASET_DIR: Path = OUTPUT_DIR / 'final_dataset'
    RESULTS_DIR: Path = OUTPUT_DIR / 'ablation_results_17_kan_optimized'
    CHECKPOINT_NAME: str = 'last_checkpoint.pth'
    BEST_MODEL_NAME: str = 'best_model.pth'

    # --- ابرپارامترهای پایه مدل ---
    MODEL_HYPERPARAMS: Dict[str, Any] = field(default_factory=lambda: {
        "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64,
        "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
        "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
        "LSTM_NUM_LAYERS": 2,
        "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
        "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'rk4', "ODE_STEP_SIZE": 0.1,
         # --- ابرپارامترهای بهینه شده مخصوص KAN ---
        "LSTM_HIDDEN_DIM": 128,          # افزایش ظرفیت LSTM اولیه
        "KAN_HIDDEN_DIM": 64,            # خروجی نهایی KAN
        "KAN_INTERNAL_HIDDEN_DIM": 256,  # افزایش ظرفیت لایه میانی KAN
        "KAN_GRID_SIZE": 8,              # افزایش سایز گرید برای دقت بیشتر
        "KAN_SPLINE_ORDER": 3,
    })

# نمونه‌سازی از تنظیمات
config = Config()

# ======================================================================================
# --- 2. UTILS (ابزارهای کمکی) ---
# ======================================================================================
class Utils:
    @staticmethod
    def setup_logger() -> logging.Logger:
        log = logging.getLogger(__name__); log.setLevel(logging.INFO)
        if not log.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('[%(asctime)s - %(levelname)s] - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
            handler.setFormatter(formatter)
            log.addHandler(handler)
        return log

    @staticmethod
    def setup_directories():
        logger.info("Setting up output directories...")
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def plot_training_curves(history: Dict[str, List[float]], save_path: Path):
        # ... (کد این بخش بدون تغییر باقی می‌ماند، کاملاً کاربردی است) ...
        if not history or not history.get('train_loss'):
            logger.warning(f"Skipping plot generation for {save_path.parent.name} due to empty history.")
            return
        num_plots = sum(1 for key in ['val_loss', 'val_accuracy', 'lr'] if key in history and history[key])
        fig, axes = plt.subplots(1, 1 + num_plots, figsize=(8 * (1 + num_plots), 6), squeeze=False)
        axes = axes.flatten()
        epochs = range(1, len(history['train_loss']) + 1)
        axes[0].plot(epochs, history['train_loss'], 'b-o', label='Training Loss')
        axes[0].set_title('Training & Validation Loss', fontsize=14)
        if 'val_loss' in history and history['val_loss']:
            axes[0].plot(epochs, history['val_loss'], 'g-s', label='Validation Loss')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
        plot_idx = 1
        if 'val_accuracy' in history and history['val_accuracy']:
            axes[plot_idx].plot(epochs, history['val_accuracy'], 'r-o', label='Validation Accuracy')
            axes[plot_idx].set_title('Validation Accuracy', fontsize=14)
            axes[plot_idx].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy (%)')
            axes[plot_idx].legend(); axes[plot_idx].grid(True)
            plot_idx += 1
        if 'lr' in history and history['lr']:
            axes[plot_idx].plot(epochs, history['lr'], 'm-^', label='Learning Rate')
            axes[plot_idx].set_yscale('log')
            axes[plot_idx].set_title('Learning Rate Schedule', fontsize=14)
            axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Learning Rate')
            axes[plot_idx].legend(); axes[plot_idx].grid(True)
        fig.suptitle(f'Model Performance: {save_path.parent.name}', fontsize=16, weight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(save_path)
        plt.close()
        logger.info(f"Training curves saved to {save_path}")

    @staticmethod
    def plot_and_save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], save_path: Path):
        # ... (کد این بخش بدون تغییر باقی می‌ماند) ...
        cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix', fontsize=16, weight='bold')
        plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        logger.info(f"Confusion matrix saved to {save_path}")

logger: logging.Logger = Utils.setup_logger()

# ======================================================================================
# --- 3. MODULAR MODEL COMPONENTS (اجزای ماژولار مدل) ---
# ======================================================================================
class ODEFunc(nn.Module):
    def __init__(self, hidden_dim: int, params: Dict[str, Any]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, params['ODE_HIDDEN_DIM']),
            nn.Tanh(),
            nn.Linear(params['ODE_HIDDEN_DIM'], hidden_dim)
        )
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class RandomFourierFeatures(nn.Module):
    def __init__(self, input_dim: int, params: Dict[str, Any]):
        super().__init__()
        self.output_dim = params['RKHS_DIM']
        sigma = params['RKHS_SIGMA']
        w = torch.randn(input_dim, self.output_dim // 2) * sigma
        b = torch.rand(self.output_dim // 2) * 2 * np.pi
        self.register_buffer("w", w)
        self.register_buffer("b", b)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = x @ self.w + self.b
        return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5

# --- انکودرهای بهبود یافته (همه یک خروجی استاندارد (B, D) دارند) ---

class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__()
        self.output_dim = params['MLP_HIDDEN_DIM']
        self.mlp = nn.Sequential(
            nn.Linear(config.SEQ_LENGTH * in_dim, self.output_dim * 2),
            nn.ReLU(),
            nn.Linear(self.output_dim * 2, self.output_dim)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x.view(x.shape[0], -1))

class LSTMEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__()
        self.output_dim = params['LSTM_HIDDEN_DIM']
        self.lstm = nn.LSTM(
            in_dim, self.output_dim, num_layers=params['LSTM_NUM_LAYERS'],
            batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

class Conv1DEncoder(nn.Module):
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__()
        channels = params['CONV1D_CHANNELS']
        kernel = params['CONV1D_KERNEL']
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_dim, channels[0], kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(channels[0], channels[1], kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(channels[1]), nn.ReLU()
        )
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = channels[-1]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1) # (B, S, F) -> (B, F, S)
        x = self.conv_layers(x)
        x = self.adaptive_pool(x)
        return x.squeeze(-1)

# <<< مدل قهرمان ما: انکودر ترکیبی LSTM و KAN >>>
class LSTM_then_KAN_Encoder(nn.Module):
    """
    این انکودر یک معماری دو مرحله‌ای است:
    1. ابتدا از یک LSTM دوطرفه برای پردازش توالی و استخراج یک بردار ویژگی (Embedding) که اطلاعات زمانی را در خود دارد، استفاده می‌کند.
    2. سپس این بردار ویژگی به یک شبکه KAN داده می‌شود تا روابط پیچیده و غیرخطی بین ویژگی‌های استخراج‌شده را بیاموزد.
    این رویکرد بهترین ویژگی‌های هر دو دنیا را ترکیب می‌کند.
    """
    def __init__(self, in_dim: int, params: Dict[str, Any]):
        super().__init__()
        if not EFFICIENT_KAN_AVAILABLE:
            raise NotImplementedError("LSTM_then_KAN_Encoder requires 'torch-efficient-kan'.")
            
        # --- مرحله 1: لایه LSTM برای درک توالی ---
        self.lstm_hidden_dim = params['LSTM_HIDDEN_DIM']
        self.lstm = nn.LSTM(
            in_dim, self.lstm_hidden_dim, num_layers=params['LSTM_NUM_LAYERS'],
            batch_first=True, bidirectional=True
        )
        # یک لایه خطی برای ترکیب خروجی‌های دوطرفه LSTM
        self.lstm_fc = nn.Linear(self.lstm_hidden_dim * 2, self.lstm_hidden_dim)

        # --- مرحله 2: لایه KAN برای یادگیری توابع پیچیده ---
        self.output_dim = params['KAN_HIDDEN_DIM']
        kan_input_dim = self.lstm_hidden_dim # ورودی KAN، خروجی فشرده شده LSTM است
        architecture = [kan_input_dim, params['KAN_INTERNAL_HIDDEN_DIM'], self.output_dim]
        logger.info(f"Initializing LSTM_then_KAN_Encoder with KAN architecture: {architecture}")
        
        self.kan = EfficientKAN(
            layers_hidden=architecture,
            grid_size=params['KAN_GRID_SIZE'],
            spline_order=params['KAN_SPLINE_ORDER'],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, S, F)
        
        # پاس دادن از LSTM برای گرفتن یک نمایش فشرده از توالی
        lstm_out, _ = self.lstm(x)      # -> (B, S, D_lstm * 2)
        last_step_out = lstm_out[:, -1, :] # گرفتن خروجی آخرین گام زمانی -> (B, D_lstm * 2)
        lstm_embedding = F.relu(self.lstm_fc(last_step_out)) # -> (B, D_lstm)

        # پاس دادن بردار خروجی LSTM به KAN برای مدل‌سازی پیشرفته
        kan_output = self.kan(lstm_embedding) # -> (B, D_kan)
        return kan_output

# ======================================================================================
# --- 4. UNIFIED CLASSIFIER (کلاس طبقه‌بند یکپارچه) ---
# ======================================================================================
class UnifiedClassifier(nn.Module):
    """
    این کلاس به صورت یکپارچه با هر نوع انکودری کار می‌کند.
    تمام انکودرها باید یک خروجی استاندارد به شکل یک بردار (B, Hidden_Dim) داشته باشند.
    """
    def __init__(self, params: Dict[str, Any]):
        super().__init__()
        self.params = params
        self.encoder_type = params.get('encoder_type')
        
        encoder_input_dim = config.NUM_FEATURES
        self.rkhs_layer: Optional[RandomFourierFeatures] = None
        if params.get('use_rkhs', False):
            self.rkhs_layer = RandomFourierFeatures(config.NUM_FEATURES, params)
            encoder_input_dim = self.rkhs_layer.output_dim
        
        encoder_map = {
            "mlp": MLPEncoder, 
            "lstm": LSTMEncoder, 
            "conv1d": Conv1DEncoder,
            "lstm_then_kan": LSTM_then_KAN_Encoder
        }
        if self.encoder_type not in encoder_map:
            raise ValueError(f"Unknown encoder_type: '{self.encoder_type}'")
        
        self.encoder = encoder_map[self.encoder_type](encoder_input_dim, params)
        encoder_output_dim = self.encoder.output_dim

        self.ode_func: Optional[ODEFunc] = None
        if params.get('use_ode', False):
            self.ode_func = ODEFunc(encoder_output_dim, params)

        # یک Head طبقه‌بند یکسان برای همه مدل‌ها
        self.classifier_head = nn.Sequential(
            nn.Linear(encoder_output_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, config.OUTPUT_DIM)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x shape: (B, S, F)
        
        # 1. (اختیاری) اعمال RKHS برای بهبود ویژگی‌ها
        if self.rkhs_layer:
            B, S, F = x.shape
            x_flat_features = x.view(B * S, F)
            encoder_input = self.rkhs_layer(x_flat_features).view(B, S, -1)
        else:
            encoder_input = x
        
        # 2. اعمال انکودر (که همیشه یک بردار (B, D) برمی‌گرداند)
        representation = self.encoder(encoder_input)
        
        # 3. (اختیاری) اعمال ODE برای مدل‌سازی دینامیک
        if self.ode_func:
            time_grid = torch.tensor([0., 1.], device=config.DEVICE)
            ode_output = odeint(
                self.ode_func, representation, time_grid,
                method=self.params.get('ODE_METHOD', 'rk4'),
                options={'step_size': self.params.get('ODE_STEP_SIZE', 0.1)} if self.params.get('ODE_METHOD') in ['rk4', 'euler'] else None
            )
            representation = ode_output[-1]
            
        # 4. اعمال Head طبقه‌بند نهایی
        return self.classifier_head(representation)

# ======================================================================================
# --- 5. DATA HANDLING & EXPERIMENT RUNNER ---
# ======================================================================================
class DataHandler:
    @staticmethod
    def get_dataloaders() -> Tuple[Dict[str, DataLoader], int]:
        # ... (کد این بخش بدون تغییر باقی می‌ماند، کاملاً کاربردی است) ...
        data_dir = config.DATASET_DIR / f"dataset_{config.CRYPTO_TYPE_TO_TRAIN}"
        prefix = f"multiclass_{config.CRYPTO_TYPE_TO_TRAIN}_const_{config.SEQ_LENGTH}"
        logger.info("Preparing Sequential DataLoaders...")
        dataloaders, test_dataset_size = {}, 0
        t_tensor_template = torch.linspace(0.0, 1.0, config.SEQ_LENGTH)
        for split in ["train", "val", "test"]:
            X_path = data_dir / f"{prefix}_X_{split}.npy"
            y_path = data_dir / f"{prefix}_y_{split}.npy"
            if not X_path.exists() or not y_path.exists():
                logger.warning(f"Data for '{split}' not found."); continue
            X_raw, y_raw = np.load(X_path, allow_pickle=True), np.load(y_path, allow_pickle=True)
            if len(X_raw) == 0: logger.warning(f"Data file for '{split}' is empty."); continue
            
            sizes, ts = X_raw[:, 0, :], X_raw[:, 1, :]
            MTU = 1500.0
            norm_sizes = (sizes - MTU / 2) / MTU
            iats = np.clip(np.diff(ts, axis=1, prepend=ts[:, 0:1]), 0, 1)
            X_tensor = torch.tensor(np.stack([norm_sizes, iats], axis=2), dtype=torch.float32)
            y_tensor = torch.tensor(y_raw, dtype=torch.long)
            t_tensor = t_tensor_template.unsqueeze(0).repeat(len(X_tensor), 1)

            dataset = TensorDataset(X_tensor, t_tensor, y_tensor)
            is_train = (split == 'train')
            dataloaders[split] = DataLoader(
                dataset, config.BATCH_SIZE, shuffle=is_train,
                pin_memory=(config.DEVICE.type == 'cuda'), num_workers=config.NUM_WORKERS,
                persistent_workers=(config.NUM_WORKERS > 0 and is_train)
            )
            if split == 'test': test_dataset_size = len(dataset)
            del X_raw, y_raw, X_tensor, y_tensor, t_tensor; gc.collect()
        return dataloaders, test_dataset_size

class ExperimentRunner:
    def __init__(self, model_name: str, params: Dict[str, Any], experiment_dir: Path, epochs: int):
        self.model_name = model_name
        self.params = params
        self.experiment_dir = experiment_dir
        self.epochs = epochs
        
        self.dataloaders, self.test_dataset_size = DataHandler.get_dataloaders()
        if 'train' not in self.dataloaders:
            raise RuntimeError("Training data could not be loaded.")
        
        self.model = self._setup_model()
        self.loss_fn = self._setup_loss_fn()
        self.optimizer, self.scheduler = self._setup_optimizer()

        self.use_amp = (config.DEVICE.type == 'cuda')
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
        logger.info(f"AMP enabled: {self.use_amp}")

    def _setup_model(self) -> nn.Module:
        logger.info(f"Setting up model: {self.model_name} with params: {self.params['encoder_type']}")
        model = UnifiedClassifier(self.params).to(config.DEVICE)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model '{self.model_name}' created with {num_params:,} trainable parameters.")
        return model

    def _setup_loss_fn(self) -> nn.CrossEntropyLoss:
        y_train_numpy = self.dataloaders['train'].dataset.tensors[2].numpy()
        unique_classes = np.unique(y_train_numpy)
        if len(unique_classes) > 1:
            weights = compute_class_weight('balanced', classes=unique_classes, y=y_train_numpy)
            class_weights = torch.ones(config.OUTPUT_DIM, dtype=torch.float)
            for i, c in enumerate(unique_classes):
                class_weights[c] = weights[i]
            logger.info(f"Applied weighted loss for {len(unique_classes)} classes.")
            return nn.CrossEntropyLoss(weight=class_weights.to(config.DEVICE))
        logger.warning("Only one class found. Using unweighted loss.")
        return nn.CrossEntropyLoss()

    def _setup_optimizer(self) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
        lr = config.LEARNING_RATE
        weight_decay = 1e-4
        if 'kan' in self.params.get('encoder_type', ''):
            logger.info("Applying KAN-specific optimizer settings (lower LR, higher weight decay).")
            lr = 5e-4 
            weight_decay = 1e-2 

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        # استفاده از یک scheduler بهینه تر
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=1e-6)
        return optimizer, scheduler

    def run(self) -> Dict[str, Any]:
        # ... (کد این بخش بدون تغییر باقی می‌ماند، فقط scheduler.step() در حلقه آموزش فراخوانی می‌شود) ...
        history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
        best_val_accuracy = 0.0
        start_epoch = 1
        checkpoint_path = self.experiment_dir / config.CHECKPOINT_NAME
        best_model_path = self.experiment_dir / config.BEST_MODEL_NAME

        if config.CONTINUE_TRAINING and checkpoint_path.exists():
            logger.info(f"Checkpoint found! Resuming from: {checkpoint_path}")
            try:
                # بارگذاری فایل چک‌پوینت
                checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)

                # بازیابی وضعیت مدل، بهینه‌ساز و زمان‌بند
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

                # بازیابی متغیرهای آموزش
                saved_epoch = checkpoint['epoch']
                start_epoch = saved_epoch + 1
                best_val_accuracy = checkpoint.get('best_val_accuracy', 0.0)
                history = checkpoint.get('history', {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []})

                logger.info(f"Successfully resumed from epoch {saved_epoch}. Training will continue from epoch {start_epoch}.")
                logger.info(f"Previous best validation accuracy was: {best_val_accuracy:.2f}%")

            except Exception as e:
                logger.error(f"ERROR: Failed to load checkpoint, starting from scratch. Reason: {e}")
                # اگر بارگذاری ناموفق بود، متغیرها را به حالت اولیه برمی‌گردانیم تا از خطا جلوگیری شود
                start_epoch = 1
                best_val_accuracy = 0.0
                history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
        
        training_time = 0.0
        start_time = time.time()
        for epoch in range(start_epoch, self.epochs + 1):
            train_loss = self._train_epoch(epoch)
            history['train_loss'].append(train_loss)
            
            val_loss, val_accuracy = self._validate_epoch()
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            
            # scheduler را در هر اپوک آپدیت می‌کنیم
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            history['lr'].append(current_lr)
            
            summary_log = f"Epoch {epoch:02d}/{self.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2f}%"
            
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(self.model.state_dict(), best_model_path)
                summary_log += " | New best model saved!"
            
            checkpoint = { 'epoch': epoch, 'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict(), 'scheduler_state_dict': self.scheduler.state_dict(), 'best_val_accuracy': best_val_accuracy, 'history': history }
            torch.save(checkpoint, checkpoint_path)
            summary_log += f" | LR: {current_lr:.1e}"
            logger.info(summary_log)
        training_time = time.time() - start_time
            
        Utils.plot_training_curves(history, self.experiment_dir / 'training_curves.png')
        final_results = self._test_model(best_model_path)
        if final_results:
            final_results['TrainingTime'] = training_time
        return final_results
    
    def _train_epoch(self, epoch: int) -> float:
        # ... (کد این بخش بدون تغییر باقی می‌ماند) ...
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.dataloaders['train'], desc=f"Epoch {epoch:02d}/{self.epochs} [Train]", unit="batch")
        for x, t, y in pbar:
            x, t, y = x.to(config.DEVICE), t.to(config.DEVICE), y.to(config.DEVICE)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=config.DEVICE.type, dtype=torch.float16, enabled=self.use_amp):
                output = self.model(x, t)
                loss = self.loss_fn(output, y)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{total_loss / (pbar.n + 1):.4f}")
        return total_loss / len(pbar)

    def _validate_epoch(self) -> Tuple[float, float]:
        # ... (کد این بخش بدون تغییر باقی می‌ماند) ...
        self.model.eval()
        total_val_loss, correct, total = 0, 0, 0
        pbar = tqdm(self.dataloaders['val'], desc="  [Validation]", unit="batch", leave=False)
        with torch.no_grad():
            for x, t, y in pbar:
                x, t, y_true = x.to(config.DEVICE), t.to(config.DEVICE), y.to(config.DEVICE)
                with torch.amp.autocast(device_type=config.DEVICE.type, dtype=torch.float16, enabled=self.use_amp):
                    output = self.model(x, t)
                    loss = self.loss_fn(output, y_true)
                total_val_loss += loss.item()
                correct += (output.argmax(1) == y_true).sum().item()
                total += y_true.size(0)
        avg_val_loss = total_val_loss / len(pbar) if len(pbar) > 0 else 0
        accuracy = 100. * correct / total if total > 0 else 0
        return avg_val_loss, accuracy
    
    def _test_model(self, model_path: Path) -> Dict[str, Any]:
        # ... (کد این بخش بدون تغییر باقی می‌ماند) ...
        if not model_path.exists():
            logger.error(f"Cannot evaluate. Best model not found: {model_path}")
            return {}
        
        self.model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
        logger.info(f"--- Final Evaluation on Test Set for {self.model_name} ---")
        self.model.eval()
        all_preds, all_targets = [], []
        start_time = time.time()
        with torch.no_grad():
            for x, t, y in tqdm(self.dataloaders['test'], desc="Final Evaluation", unit="batch"):
                x, t = x.to(config.DEVICE), t.to(config.DEVICE)
                with torch.amp.autocast(device_type=config.DEVICE.type, dtype=torch.float16, enabled=self.use_amp):
                    output = self.model(x, t)
                all_preds.extend(output.argmax(1).cpu().numpy())
                all_targets.extend(y.cpu().numpy())
        inference_time = time.time() - start_time
        
        all_preds, all_targets = np.array(all_preds), np.array(all_targets)
        present_labels = np.unique(np.concatenate((all_targets, all_preds)))
        present_class_names = [config.CLASS_NAMES[i] for i in present_labels if i < len(config.CLASS_NAMES)]
        report_dict = classification_report(all_targets, all_preds, labels=present_labels, target_names=present_class_names, zero_division=0, output_dict=True)
        with open(self.experiment_dir / "classification_report.json", 'w') as f: json.dump(report_dict, f, indent=4)
        Utils.plot_and_save_confusion_matrix(all_targets, all_preds, config.CLASS_NAMES, self.experiment_dir / 'confusion_matrix.png')
        p, r, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
        acc = 100. * (all_preds == all_targets).sum() / len(all_targets) if len(all_targets) > 0 else 0
        
        return {
            "Accuracy": acc, "Precision": p * 100, "Recall": r * 100, "F1-Score": f1 * 100,
            "InferenceTimePerSample_ms": (inference_time / self.test_dataset_size) * 1000 if self.test_dataset_size > 0 else 0
        }

# ======================================================================================
# --- 6. MAIN ORCHESTRATOR (ارکستراتور اصلی) ---
# ======================================================================================
def main():
    Utils.setup_directories()
    logger.info(f"===== Starting KAN-Optimized Study for '{config.CRYPTO_TYPE_TO_TRAIN}' on {config.DEVICE.type.upper()} =====")
    
    target_dataset_dir = config.DATASET_DIR / f"dataset_{config.CRYPTO_TYPE_TO_TRAIN}"
    if not target_dataset_dir.exists():
        logger.error(f"FATAL: Dataset not found: {target_dataset_dir}"); sys.exit(1)
        
    # --- تعریف آزمایش‌ها: مقایسه بهترین مدل قبلی با مدل جدید و بهینه شده ما ---
    MODEL_EPOCHS_CONFIG = {
        "LSTM_then_KAN": 40,          # مدل جدید ما (KAN به اپوک بیشتری برای همگرایی نیاز دارد)
        "LSTM_then_KAN+RKHS": 40,     # مدل جدید به همراه RKHS که ممکن است عملکرد را باز هم بهبود دهد
        "LSTM_then_KAN+ODE": 40,
        "LSTM_then_KAN+ODE+RKHS": 40,
    }
    
    ABLATION_CONFIGS = {
        # "LSTM-Only": {
        #     "encoder_type": "lstm", "use_ode": False, "use_rkhs": False,
        #     **config.MODEL_HYPERPARAMS
        # },
        "LSTM_then_KAN": {
            "encoder_type": "lstm_then_kan", "use_ode": False, "use_rkhs": False,
            **config.MODEL_HYPERPARAMS
        },
        "LSTM_then_KAN+RKHS": {
            "encoder_type": "lstm_then_kan", "use_ode": False, "use_rkhs": True,
            **config.MODEL_HYPERPARAMS
        },
        "LSTM_then_KAN+ODE": {
            "encoder_type": "lstm_then_kan", "use_ode": True, "use_rkhs": False,
            **config.MODEL_HYPERPARAMS
        },
        "LSTM_then_KAN+ODE+RKHS": {
            "encoder_type": "lstm_then_kan", "use_ode": True, "use_rkhs": True,
            **config.MODEL_HYPERPARAMS
        },
    }

    if not EFFICIENT_KAN_AVAILABLE:
        logger.warning("KAN models are being skipped because 'torch-efficient-kan' is not installed.")
        # حذف مدل‌های KAN از لیست آزمایش‌ها
        ABLATION_CONFIGS = {k: v for k, v in ABLATION_CONFIGS.items() if 'kan' not in k.lower()}

    all_results = []
    for model_name, params in ABLATION_CONFIGS.items():
        logger.info(f"\n--- Processing Experiment: {model_name} on {config.CRYPTO_TYPE_TO_TRAIN} ---")
        experiment_dir = config.RESULTS_DIR / config.CRYPTO_TYPE_TO_TRAIN / model_name.replace('+', '_')
        experiment_dir.mkdir(parents=True, exist_ok=True)
        epochs = MODEL_EPOCHS_CONFIG.get(model_name, 30)
        
        runner = None
        try:
            runner = ExperimentRunner(model_name, params, experiment_dir, epochs=epochs)
            metrics = runner.run()
            if metrics:
                metrics["Model"] = model_name
                all_results.append(metrics)
        except Exception as e:
            logger.error(f"An unexpected error occurred in '{model_name}': {e}", exc_info=True)
            continue
        finally:
            del runner; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            
    if not all_results:
        logger.warning("No results were generated. Exiting."); return
        
    results_df = pd.DataFrame(all_results).set_index("Model")
    display_cols = ["Accuracy", "F1-Score", "Precision", "Recall", "TrainingTime", "InferenceTimePerSample_ms"]
    results_df_to_save = results_df[[col for col in display_cols if col in results_df.columns]]
    results_df_to_save = results_df_to_save.sort_values(by="F1-Score", ascending=False)
    
    summary_path = config.RESULTS_DIR / config.CRYPTO_TYPE_TO_TRAIN / f"final_comparison_{config.CRYPTO_TYPE_TO_TRAIN}.csv"
    results_df_to_save.to_csv(summary_path)
    
    logger.info(f"\n--- FINAL COMPARISON RESULTS FOR '{config.CRYPTO_TYPE_TO_TRAIN}' ---")
    try:
        print("\n" + results_df_to_save.to_markdown(floatfmt=".2f") + "\n")
    except ImportError:
        print("\n" + results_df_to_save.to_string() + "\n")
        
    logger.info(f"Study for '{config.CRYPTO_TYPE_TO_TRAIN}' completed. Summary saved to {summary_path}")

if __name__ == "__main__":
    main()

















# # filename: 16.py (Comprehensive, Modular, with KAN Integration)

# import gc
# import logging
# import sys
# import time
# import json
# from pathlib import Path
# from typing import Dict, Any, Tuple, List

# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import seaborn as sns
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader, TensorDataset
# from torchdiffeq import odeint_adjoint as odeint
# from tqdm import tqdm

# from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
# from sklearn.utils.class_weight import compute_class_weight
# import torch.amp

# # --- ایمپورت کردن کتابخانه KAN ---
# try:
#     from efficient_kan import KAN as EfficientKAN
#     EFFICIENT_KAN_AVAILABLE = True
#     print("INFO: 'torch-efficient-kan' library found and will be used for KAN models.")
# except ImportError:
#     EFFICIENT_KAN_AVAILABLE = False
#     print("WARNING: 'torch-efficient-kan' not found. KAN models will be disabled.")
#     # برای جلوگیری از خطا، یک کلاس جایگزین تعریف می‌کنیم
#     class EfficientKAN(nn.Module):
#         def __init__(self, *args, **kwargs):
#             super().__init__()
#             raise ImportError("Cannot instantiate KAN, 'torch-efficient-kan' is not installed.")

# # --- 1. CONFIGURATION ---
# CRYPTO_TYPE_TO_TRAIN: str = sys.argv[1] if len(sys.argv) > 1 else "All"
# BATCH_SIZE: int = 128
# LEARNING_RATE: float = 1e-3 #1e-4
# SEQ_LENGTH: int = 20
# NUM_FEATURES: int = 2
# NUM_WORKERS: int = 2
# CONTINUE_TRAINING: bool = True

# # --- STATIC HYPERPARAMETERS ---
# MODEL_HYPERPARAMS: Dict[str, Any] = {
#     # Encoder Dims
#     "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
#     "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
#     "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
#     "LSTM_NUM_LAYERS": 2,
#     # KAN specific
#     "KAN_GRID_SIZE": 5,
#     "KAN_SPLINE_ORDER": 3,
#     "KAN_INTERNAL_HIDDEN_DIM": 128,
#     # RKHS Module
#     "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
#     # ODE Module
#     "ODE_HIDDEN_DIM": 64,
#     "ODE_TOLERANCE": 1e-3, #  1e-2, # <--- افزایش تلرانس
#     "ODE_METHOD": 'rk4', # 'dopri5',
#     "ODE_STEP_SIZE": 0.1,
#     # <<< ابرپارامترهای بهینه‌سازی شده مخصوص KAN >>>
#     "LSTM_HIDDEN_DIM": 128,          # افزایش ظرفیت LSTM اولیه
#     "KAN_HIDDEN_DIM": 64,            # خروجی نهایی KAN
#     "KAN_INTERNAL_HIDDEN_DIM": 256,  # افزایش ظرفیت لایه میانی KAN برای یادگیری توابع پیچیده‌تر
#     "KAN_GRID_SIZE": 8,              # افزایش سایز گرید برای دقت بیشتر (نیاز به داده بیشتر دارد)
#     "KAN_SPLINE_ORDER": 3,
# }

# # --- CLASS & PATHS ---
# CLASS_LABELS: Dict[str, int] = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
# CLASS_NAMES: List[str] = [k for k, v in sorted(CLASS_LABELS.items(), key=lambda item: item[1])]
# OUTPUT_DIM: int = len(CLASS_LABELS)

# BASE_DIR: Path = Path(__file__).resolve().parent
# OUTPUT_DIR: Path = BASE_DIR / 'output_data'
# DATASET_DIR: Path = OUTPUT_DIR / 'final_dataset'
# RESULTS_DIR: Path = OUTPUT_DIR / 'ablation_results_comprehensive_16_kan'
# CHECKPOINT_NAME: str = 'last_checkpoint.pth'
# BEST_MODEL_NAME: str = 'best_model.pth'

# # --- 2. UTILS ---
# def setup_logger() -> logging.Logger:
#     log = logging.getLogger(__name__); log.setLevel(logging.INFO)
#     if not log.handlers:
#         handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s - %(levelname)s] - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')); log.addHandler(handler)
#     return log
# logger: logging.Logger = setup_logger()

# def setup_directories():
#     logger.info("Setting up output directories...")
#     RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# def plot_training_curves(history: Dict[str, List[float]], save_path: Path):
#     if not history or not history.get('train_loss'):
#         logger.warning(f"Skipping plot generation for {save_path.parent.name} due to empty history.")
#         return
#     num_plots = sum(1 for key in ['val_loss', 'val_accuracy', 'lr'] if key in history and history[key])
#     fig, axes = plt.subplots(1, 1 + num_plots, figsize=(8 * (1 + num_plots), 6), squeeze=False)
#     axes = axes.flatten()
#     epochs = range(1, len(history['train_loss']) + 1)
    
#     axes[0].plot(epochs, history['train_loss'], 'b-o', label='Training Loss')
#     axes[0].set_title('Training & Validation Loss', fontsize=14)
#     if 'val_loss' in history and history['val_loss']:
#         axes[0].plot(epochs, history['val_loss'], 'g-s', label='Validation Loss')
#     axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
    
#     plot_idx = 1
#     if 'val_accuracy' in history and history['val_accuracy']: 
#         axes[plot_idx].plot(epochs, history['val_accuracy'], 'r-o', label='Validation Accuracy')
#         axes[plot_idx].set_title('Validation Accuracy', fontsize=14)
#         axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Accuracy (%)')
#         axes[plot_idx].legend(); axes[plot_idx].grid(True)
#         plot_idx += 1
        
#     if 'lr' in history and history['lr']:
#         axes[plot_idx].plot(epochs, history['lr'], 'm-^', label='Learning Rate')
#         axes[plot_idx].set_yscale('log')
#         axes[plot_idx].set_title('Learning Rate Schedule', fontsize=14)
#         axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Learning Rate')
#         axes[plot_idx].legend(); axes[plot_idx].grid(True)
        
#     fig.suptitle(f'Model Performance: {save_path.parent.name}', fontsize=16, weight='bold')
#     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
#     plt.savefig(save_path)
#     plt.close()
#     logger.info(f"Training curves saved to {save_path}")

# def plot_and_save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], save_path: Path):
#     cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
#     plt.figure(figsize=(12, 10))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
#     plt.title('Confusion Matrix', fontsize=16, weight='bold')
#     plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
#     plt.tight_layout()
#     plt.savefig(save_path)
#     plt.close()
#     logger.info(f"Confusion matrix saved to {save_path}")

# # --- 3. MODULAR MODEL COMPONENTS ---
# class ODEFunc(nn.Module):
#     def __init__(self, hidden_dim: int, config: Dict[str, Any]):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']),
#             nn.Tanh(),
#             nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim)
#         )
#     def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
#         return self.net(x)

# class RandomFourierFeatures(nn.Module):
#     def __init__(self, input_dim: int, config: Dict[str, Any]):
#         super().__init__()
#         self.output_dim = config['RKHS_DIM']
#         sigma = config['RKHS_SIGMA']
#         w = torch.randn(input_dim, self.output_dim // 2) * sigma
#         b = torch.rand(self.output_dim // 2) * 2 * np.pi
#         self.register_buffer("w", w)
#         self.register_buffer("b", b)
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x_proj = x @ self.w + self.b
#         return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5
    

# class MLPEncoder(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         # in_dim in this case will be SEQ_LENGTH * NUM_FEATURES
#         self.output_dim = config['MLP_HIDDEN_DIM']
#         self.mlp = nn.Sequential(
#             nn.Linear(in_dim, self.output_dim * 2),
#             nn.ReLU(),
#             nn.Linear(self.output_dim * 2, self.output_dim)
#         )
#     def forward(self, x):
#         # x shape: (B, S, F)
#         B, S, F = x.shape
#         x_flat = x.view(B, -1) # Flatten the sequence -> (B, S*F)
#         return self.mlp(x_flat) # Returns -> (B, D)

# class MLPEncoder0(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         self.output_dim = config['MLP_HIDDEN_DIM']
#         self.mlp = nn.Sequential(
#             nn.Linear(in_dim, self.output_dim * 2),
#             nn.ReLU(),
#             nn.Linear(self.output_dim * 2, self.output_dim)
#         )
#     def forward(self, x):
#         B, S, _ = x.shape
#         x = x.view(B * S, -1)
#         x = self.mlp(x)
#         return x.view(B, S, -1)


# # در فایل 16.py، این کلاس را جایگزین کنید
# class LSTMEncoder(nn.Module):
#     def __init__(self, in_dim, config): # in_dim here is NUM_FEATURES
#         super().__init__()
#         self.output_dim = config['LSTM_HIDDEN_DIM']
#         self.lstm = nn.LSTM(
#             in_dim,
#             self.output_dim,
#             num_layers=config['LSTM_NUM_LAYERS'],
#             batch_first=True,
#             bidirectional=True
#         )
#         # A linear layer to combine bidirectional outputs
#         self.fc = nn.Linear(self.output_dim * 2, self.output_dim)

#     def forward(self, x):
#         # x shape: (B, S, F)
#         lstm_out, _ = self.lstm(x) # lstm_out shape: (B, S, D*2)
#         # We take the output of the last time step
#         last_step_out = lstm_out[:, -1, :] # -> (B, D*2)
#         return self.fc(last_step_out) # -> (B, D)


# class LSTMEncoder0(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         self.output_dim = config['LSTM_HIDDEN_DIM']
#         self.lstm = nn.LSTM(
#             in_dim,
#             self.output_dim,
#             num_layers=config['LSTM_NUM_LAYERS'],
#             batch_first=True,
#             bidirectional=True
#         )
#         self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
#     def forward(self, x):
#         return self.fc(self.lstm(x)[0])


# class KANEncoder(nn.Module):
#     def __init__(self, in_dim: int, config: Dict[str, Any]):
#         super().__init__()
#         if not EFFICIENT_KAN_AVAILABLE:
#             raise NotImplementedError("KANEncoder requires 'torch-efficient-kan' to be installed.")
        
#         # in_dim for KAN should be the total number of flattened features
#         # e.g., SEQ_LENGTH * NUM_FEATURES = 20 * 2 = 40
#         kan_input_dim = in_dim 
        
#         self.output_dim = config['KAN_HIDDEN_DIM']
#         kan_hidden_layer_dim = config.get('KAN_INTERNAL_HIDDEN_DIM', 128) # A wider internal layer can help

#         # A simple but powerful two-layer KAN architecture
#         architecture = [kan_input_dim, kan_hidden_layer_dim, self.output_dim]
#         logger.info(f"Initializing KANEncoder with efficient architecture: width={architecture}")
        
#         self.kan = EfficientKAN(
#             layers_hidden=architecture,
#             grid_size=config['KAN_GRID_SIZE'],
#             spline_order=config['KAN_SPLINE_ORDER'],
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # This encoder expects a flattened input of shape (B, S*F)
#         # The flattening will be done in the DataHandler or AblationClassifier
#         return self.kan(x)

# class KANEncoder0(nn.Module):
#     def __init__(self, in_dim: int, config: Dict[str, Any]):
#         super().__init__()
#         if not EFFICIENT_KAN_AVAILABLE:
#             raise NotImplementedError("KANEncoder requires 'torch-efficient-kan' to be installed.")
        
#         # *** تغییر کلیدی: ایمپورت کردن KANLinear در داخل متد ***
#         # این کار مشکل NameError را به طور کامل حل می‌کند.
#         from efficient_kan import KANLinear

#         self.output_dim = config['KAN_HIDDEN_DIM']
#         self.seq_len = SEQ_LENGTH
#         kan_input_dim = self.seq_len * in_dim
#         kan_hidden_layer_dim = config.get('KAN_INTERNAL_HIDDEN_DIM', 128)

#         architecture = [kan_input_dim, kan_hidden_layer_dim, self.output_dim]
#         logger.info(f"Initializing KANEncoder with efficient architecture: width={architecture}")
        
#         layers = []
#         for i in range(len(architecture) - 1):
#             in_features = architecture[i]
#             out_features = architecture[i+1]
#             layers.append(
#                 KANLinear(
#                     in_features,
#                     out_features,
#                     grid_size=config['KAN_GRID_SIZE'],
#                     spline_order=config['KAN_SPLINE_ORDER']
#                 )
#             )
        
#         self.kan = nn.Sequential(*layers)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         B, S, _ = x.shape
#         x_flat = x.view(B, -1)
#         return self.kan(x_flat)

# # در فایل 16.py، این کلاس را جایگزین کنید

# class Conv1DEncoder(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         channels = config['CONV1D_CHANNELS']  # مثلا [32, 64]
#         kernel = config['CONV1D_KERNEL']
        
#         # --- لایه‌های کانولوشن ---
#         self.conv_layers = nn.Sequential(
#             nn.Conv1d(in_dim, channels[0], kernel_size=kernel, padding=kernel // 2),
#             nn.BatchNorm1d(channels[0]), # اضافه کردن BatchNorm برای پایداری
#             nn.ReLU(),
#             nn.MaxPool1d(kernel_size=2, stride=2), # اضافه کردن MaxPool برای کاهش ابعاد

#             nn.Conv1d(channels[0], channels[1], kernel_size=kernel, padding=kernel // 2),
#             nn.BatchNorm1d(channels[1]),
#             nn.ReLU(),
#             # نیازی به MaxPool دوم نیست اگر از AdaptiveAvgPool استفاده می‌کنیم
#         )
        
#         # --- لایه تجمیع ---
#         # این لایه خروجی را به یک بردار با اندازه ثابت تبدیل می‌کند (بسیار بهتر از Flatten)
#         self.adaptive_pool = nn.AdaptiveAvgPool1d(1) 
        
#         self.output_dim = channels[-1]

#     def forward(self, x):
#         # x shape: (B, S, F) -> (B, 20, 2)
        
#         # permute برای تطابق با ورودی Conv1d که (B, F, S) است
#         x = x.permute(0, 2, 1) # -> (B, 2, 20)
        
#         x = self.conv_layers(x) # -> (B, 64, 10) بعد از MaxPool
        
#         x = self.adaptive_pool(x) # -> (B, 64, 1)
        
#         # حذف بعد آخر که اندازه آن ۱ است
#         x = x.squeeze(-1) # -> (B, 64)
        
#         return x
        
# class Conv1DEncoder0(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         channels = config['CONV1D_CHANNELS']
#         kernel = config['CONV1D_KERNEL']
#         self.output_dim = channels[-1]
#         self.conv_layers = nn.ModuleList()
#         in_channels = in_dim
#         for out_channels in channels:
#             self.conv_layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2))
#             in_channels = out_channels
#     def forward(self, x):
#         x = x.permute(0, 2, 1)
#         for layer in self.conv_layers:
#             x = F.relu(layer(x))
#         return x.permute(0, 2, 1)

# # در فایل 16.py، این کلاس را جایگزین کنید

# # در فایل 16.py، این کلاس را جایگزین کنید
# class Conv2DEncoder(nn.Module):
#     def __init__(self, in_dim, config): # in_dim = NUM_FEATURES
#         super().__init__()
#         channels = config['CONV2D_CHANNELS'] # e.g., [16, 32]
#         kernel = config['CONV2D_KERNEL']
#         self.output_dim = config['CONV2D_OUTPUT_DIM']

#         self.conv_layers = nn.Sequential(
#             # Input: (B, 1, S, F) e.g., (B, 1, 20, 2)
#             nn.Conv2d(1, channels[0], kernel_size=kernel, padding=kernel//2),
#             nn.BatchNorm2d(channels[0]),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=(2, 1)), # Pool along sequence dim -> (B, 16, 10, 2)

#             nn.Conv2d(channels[0], channels[1], kernel_size=kernel, padding=kernel//2),
#             nn.BatchNorm2d(channels[1]),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=(2, 1)) # -> (B, 32, 5, 2)
#         )
        
#         # Calculate the size of the flattened output from conv layers
#         with torch.no_grad():
#             dummy_input = torch.randn(1, 1, SEQ_LENGTH, in_dim)
#             dummy_output = self.conv_layers(dummy_input)
#             self.flattened_size = dummy_output.view(1, -1).size(1)
            
#         self.fc = nn.Linear(self.flattened_size, self.output_dim)

#     def forward(self, x):
#         # x shape: (B, S, F)
#         x = x.unsqueeze(1)    # Add channel dimension -> (B, 1, S, F)
#         x = self.conv_layers(x)
#         x = x.view(x.size(0), -1) # Flatten
#         return self.fc(x) # Returns -> (B, D)
    

# class Conv2DEncoder0(nn.Module):
#     def __init__(self, in_dim, config): # in_dim = NUM_FEATURES = 2
#         super().__init__()
#         channels = config['CONV2D_CHANNELS'] # [16, 32]
#         kernel = config['CONV2D_KERNEL']
#         self.output_dim = config['CONV2D_OUTPUT_DIM']
        
#         self.conv_layers = nn.ModuleList()
#         in_channels = 1 
#         for out_channels in channels:
#             self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2))
#             in_channels = out_channels
            
#         # --- بخش محاسبه اندازه خروجی برای لایه Linear ---
#         with torch.no_grad():
#             # یک ورودی ساختگی با ابعاد صحیح ایجاد می‌کنیم
#             dummy_input = torch.randn(1, 1, SEQ_LENGTH, in_dim)
#             dummy_output = self._forward_conv(dummy_input)
#             self.flattened_size = dummy_output.view(1, -1).size(1)
            
#         # این لایه باید بعد از محاسبه flattened_size تعریف شود
#         self.fc = nn.Linear(self.flattened_size, self.output_dim * SEQ_LENGTH)

#     def _forward_conv(self, x):
#         # x shape: (B, 1, 20, 2)
        
#         # لایه اول کانولوشن و پولینگ
#         x = self.conv_layers[0](x) # -> (B, 16, 20, 2)
#         # فقط در جهت طول دنباله (Height) پولینگ انجام می‌دهیم
#         x = F.max_pool2d(x, kernel_size=(2, 1)) # -> (B, 16, 10, 2)
#         x = F.relu(x)

#         # لایه دوم کانولوشن و پولینگ
#         x = self.conv_layers[1](x) # -> (B, 32, 10, 2)
#         # دوباره فقط در جهت طول دنباله پولینگ انجام می‌دهیم
#         x = F.max_pool2d(x, kernel_size=(2, 1)) # -> (B, 32, 5, 2)
#         x = F.relu(x)
        
#         return x

#     def forward(self, x):
#         B, S, F = x.shape
#         x = x.unsqueeze(1)    # -> (B, 1, S, F)
#         x = self._forward_conv(x)
#         x = x.view(B, -1)     # Flatten
#         x = self.fc(x)
#         return x.view(B, S, self.output_dim)
    
# class Conv2DEncoder0(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         channels = config['CONV2D_CHANNELS']
#         kernel = config['CONV2D_KERNEL']
#         self.output_dim = config['CONV2D_OUTPUT_DIM']
#         self.conv_layers = nn.ModuleList()
#         in_channels = 1
#         for out_channels in channels:
#             self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2))
#             in_channels = out_channels
#         with torch.no_grad():
#             dummy_input = torch.randn(1, 1, SEQ_LENGTH, in_dim)
#             dummy_output = self._forward_conv(dummy_input)
#             self.flattened_size = dummy_output.view(1, -1).size(1)
#         self.fc = nn.Linear(self.flattened_size, self.output_dim * SEQ_LENGTH)
#     def _forward_conv(self, x):
#         for layer in self.conv_layers:
#             x = F.relu(F.max_pool2d(layer(x), 2))
#         return x
#     def forward(self, x):
#         B, S, F = x.shape
#         x = x.unsqueeze(1)
#         x = self._forward_conv(x)
#         x = x.view(B, -1)
#         x = self.fc(x)
#         return x.view(B, S, self.output_dim)



# # --- این کلاس جدید را به بخش 3 (MODEL COMPONENTS) اضافه کنید ---

# class LSTM_then_KAN_Encoder(nn.Module):
#     def __init__(self, in_dim, config):
#         super().__init__()
#         if not EFFICIENT_KAN_AVAILABLE:
#             raise NotImplementedError("KANEncoder requires 'torch-efficient-kan' to be installed.")
            
#         # 1. لایه LSTM برای درک توالی
#         self.lstm_hidden_dim = config['LSTM_HIDDEN_DIM']
#         self.lstm = nn.LSTM(
#             in_dim,
#             self.lstm_hidden_dim,
#             num_layers=config['LSTM_NUM_LAYERS'],
#             batch_first=True,
#             bidirectional=True
#         )
#         # خروجی دوطرفه LSTM را به یک بردار تبدیل می‌کنیم
#         self.lstm_fc = nn.Linear(self.lstm_hidden_dim * 2, self.lstm_hidden_dim)

#         # 2. لایه KAN برای یادگیری روابط پیچیده
#         self.output_dim = config['KAN_HIDDEN_DIM']
#         kan_input_dim = self.lstm_hidden_dim # ورودی KAN خروجی LSTM است
        
#         # معماری KAN را می‌توانیم عمیق‌تر کنیم
#         architecture = [kan_input_dim, config['KAN_INTERNAL_HIDDEN_DIM'], self.output_dim]
#         logger.info(f"Initializing LSTM_then_KAN_Encoder with architecture: {architecture}")
        
#         self.kan = EfficientKAN(
#             layers_hidden=architecture,
#             grid_size=config['KAN_GRID_SIZE'],
#             spline_order=config['KAN_SPLINE_ORDER'],
#         )

#     def forward(self, x):
#         # x shape: (B, S, F)
        
#         # پاس دادن از LSTM
#         lstm_out, _ = self.lstm(x) # -> (B, S, D*2)
#         last_step_out = lstm_out[:, -1, :] # گرفتن خروجی آخرین گام زمانی -> (B, D*2)
#         lstm_embedding = F.relu(self.lstm_fc(last_step_out)) # -> (B, D)

#         # پاس دادن بردار خروجی LSTM به KAN
#         kan_output = self.kan(lstm_embedding) # -> (B, KAN_HIDDEN_DIM)
#         return kan_output


# # --- 4. THE ABLATION CLASSIFIER ---
# # در فایل 16.py، این کلاس را به طور کامل جایگزین کنید

# # در فایل 16.py، این کلاس را به طور کامل جایگزین کنید
# class AblationClassifier(nn.Module):
#     def __init__(self, output_dim: int, device: torch.device, **config: Any):
#         super().__init__()
#         self.config = config
#         self.device = device
#         self.encoder_type = config.get('encoder_type')
        
#         # --- Determine the input dimension for the encoder ---
#         if self.encoder_type in ['mlp', 'kan']:
#             # These encoders take flattened input
#             encoder_input_dim = NUM_FEATURES * SEQ_LENGTH
#         else:
#             # LSTM, Conv1D, Conv2D take sequential input features
#             encoder_input_dim = NUM_FEATURES
            
#         self.rkhs_layer = None
#         if config.get('use_rkhs', False):
#             # RKHS is applied on the raw features (B*S, F) before encoder
#             self.rkhs_layer = RandomFourierFeatures(NUM_FEATURES, config)
#             # If RKHS is used, the feature dimension for sequential encoders changes
#             if self.encoder_type not in ['mlp', 'kan']:
#                 encoder_input_dim = config['RKHS_DIM']
#             else: # For flat encoders, RKHS output must also be flattened
#                 encoder_input_dim = config['RKHS_DIM'] * SEQ_LENGTH
        
#         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
#         if self.encoder_type not in encoder_map:
#             raise ValueError(f"Unknown encoder_type: '{self.encoder_type}'")
        
#         self.encoder = encoder_map[self.encoder_type](encoder_input_dim, config).to(device)
#         encoder_output_dim = self.encoder.output_dim

#         self.ode_func = None
#         if config.get('use_ode', False):
#             self.ode_func = ODEFunc(encoder_output_dim, config).to(device)

#         # A single, unified classifier head for all models
#         self.classifier_head = nn.Sequential(
#             nn.Linear(encoder_output_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(128, output_dim)
#         ).to(device)

#     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         # x starts as (B, S, F)
        
#         # Prepare input based on encoder type
#         if self.encoder_type in ['mlp', 'kan']:
#             B, S, F = x.shape
#             if self.rkhs_layer:
#                 x_flat_features = x.view(B * S, F)
#                 x_rkhs = self.rkhs_layer(x_flat_features) # -> (B*S, RKHS_DIM)
#                 encoder_input = x_rkhs.view(B, -1) # Flatten to (B, S*RKHS_DIM)
#             else:
#                 encoder_input = x.view(B, -1) # Flatten to (B, S*F)
#         else: # For LSTM, Conv1D, Conv2D
#             if self.rkhs_layer:
#                 B, S, F = x.shape
#                 x_flat_features = x.view(B * S, F)
#                 encoder_input = self.rkhs_layer(x_flat_features).view(B, S, -1)
#             else:
#                 encoder_input = x # Keep as sequence (B, S, F)
        
#         # All encoders are now designed to return a single vector (B, D)
#         initial_representation = self.encoder(encoder_input)
        
#         final_representation = initial_representation
#         if self.ode_func:
#             time_grid = torch.tensor([0., 1.], device=self.device)
#             ode_output = odeint(
#                 self.ode_func, initial_representation, time_grid,
#                 method=self.config.get('ODE_METHOD', 'dopri5'),
#                 options={'step_size': self.config.get('ODE_STEP_SIZE', 0.1)} if self.config.get('ODE_METHOD') in ['rk4', 'euler'] else None
#             )
#             final_representation = ode_output[-1]
            
#         return self.classifier_head(final_representation)
    

# class AblationClassifier1(nn.Module):
#     def __init__(self, output_dim: int, device: torch.device, **config: Any):
#         super().__init__()
#         self.config = config
#         self.device = device
        
#         # Determine input dimension for the encoder
#         encoder_type = config.get('encoder_type')
#         if encoder_type in ['mlp', 'kan']:
#             # These encoders take flattened input
#             encoder_input_dim = NUM_FEATURES * SEQ_LENGTH
#         else:
#             # LSTM, Conv1D, Conv2D take sequential input
#             encoder_input_dim = NUM_FEATURES

#         self.rkhs_layer = None
#         if config.get('use_rkhs', False):
#             # RKHS is applied on the raw features before encoder
#             self.rkhs_layer = RandomFourierFeatures(NUM_FEATURES, config)
#             # If RKHS is used, the feature dimension for sequential encoders changes
#             if encoder_type not in ['mlp', 'kan']:
#                  encoder_input_dim = config['RKHS_DIM']
        
#         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
#         if encoder_type not in encoder_map:
#             raise ValueError(f"Unknown encoder_type: '{encoder_type}'")
        
#         # Initialize the correct encoder
#         self.encoder = encoder_map[encoder_type](encoder_input_dim, config).to(device)
#         encoder_output_dim = self.encoder.output_dim

#         self.ode_func = None
#         if config.get('use_ode', False):
#             self.ode_func = ODEFunc(encoder_output_dim, config).to(device)
#             logger.info(f"ODE layer enabled with method: {config.get('ODE_METHOD', 'dopri5')}")

#         # A single, unified classifier head for all models
#         self.classifier_head = nn.Sequential(
#             nn.Linear(encoder_output_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(128, output_dim)
#         ).to(device)

#     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         # x has shape (B, S, F)
        
#         # Apply RKHS at the feature level if enabled
#         if self.rkhs_layer:
#             B, S, F = x.shape
#             x_flat_features = x.view(B * S, F)
#             x = self.rkhs_layer(x_flat_features).view(B, S, -1)

#         # The encoder now handles its own input shape (flat or sequential)
#         initial_representation = self.encoder(x) # This is now ALWAYS a vector (B, D)
        
#         final_representation = initial_representation
#         if self.ode_func:
#             time_grid = torch.tensor([0., 1.], device=self.device)
#             method = self.config.get('ODE_METHOD', 'dopri5')
#             options = {'step_size': self.config.get('ODE_STEP_SIZE', 0.1)} if method in ['rk4', 'euler'] else None

#             ode_output = odeint(
#                 self.ode_func, 
#                 initial_representation,
#                 time_grid,
#                 rtol=self.config['ODE_TOLERANCE'], 
#                 atol=self.config['ODE_TOLERANCE'],
#                 method=method,
#                 options=options
#             )
#             final_representation = ode_output[-1]
            
#         return self.classifier_head(final_representation)
    

# class AblationClassifier0(nn.Module):
#     def __init__(self, output_dim: int, device: torch.device, **config: Any):
#         super().__init__()
#         self.config = config
#         self.device = device
        
#         current_feature_dim = NUM_FEATURES
#         self.rkhs_layer = None
#         if config.get('use_rkhs', False):
#             self.rkhs_layer = RandomFourierFeatures(NUM_FEATURES, config)
#             current_feature_dim = config['RKHS_DIM']
#             logger.info(f"RKHS layer enabled. Feature dimension is now {current_feature_dim}")

#         encoder_type = config.get('encoder_type')
#         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
#         if encoder_type not in encoder_map:
#             raise ValueError(f"Unknown encoder_type: '{encoder_type}'")
#         self.encoder = encoder_map[encoder_type](current_feature_dim, config).to(device)
#         encoder_output_dim = self.encoder.output_dim

#         self.ode_func = None
#         if config.get('use_ode', False):
#             self.ode_func = ODEFunc(encoder_output_dim, config).to(device)
#             logger.info(f"ODE layer enabled with method: {config['ODE_METHOD']}")

#         # Classifier Head for sequence-output encoders (LSTM, MLP, Conv)
#         classifier_input_dim_seq = SEQ_LENGTH * encoder_output_dim
#         self.classifier_head_seq = nn.Sequential(
#             nn.Linear(classifier_input_dim_seq, 128),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(128, output_dim)
#         ).to(device)

#         # Classifier Head for vector-output encoders (KAN)
#         classifier_input_dim_vec = encoder_output_dim
#         self.classifier_head_vec = nn.Sequential(
#             nn.Linear(classifier_input_dim_vec, 128),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(128, output_dim)
#         ).to(device)

#     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         B, S, F = x.shape
#         if self.rkhs_layer:
#             x_flat = x.view(B * S, F)
#             x = self.rkhs_layer(x_flat).view(B, S, -1)
        
#         encoded_output = self.encoder(x)
        
#         # --- CORRECTED LOGIC ---
        
#         # Check if the encoder returns a single vector (B, D) or a sequence (B, S, D)
#         is_vector_output = isinstance(self.encoder, (KANEncoder, Conv1DEncoder))

#         if is_vector_output:
#             # Encoder returns a single vector per sample
#             current_representation = encoded_output
#         else:
#             # Encoder returns a sequence. We need to aggregate it.
#             # A simple and effective way is to take the last state's representation.
#             current_representation = encoded_output[:, -1, :]

#         # Now, `current_representation` is always a vector (B, D)
#         final_representation = current_representation
        
#         if self.ode_func:
#             time_grid = t[0, :].to(self.device)
#             method = self.config.get('ODE_METHOD', 'dopri5')
#             options = {'step_size': self.config.get('ODE_STEP_SIZE', 0.1)} if method in ['rk4', 'euler'] else None

#             # The input to odeint must be a vector
#             ode_output = odeint(
#                 self.ode_func, 
#                 current_representation,
#                 time_grid,
#                 rtol=self.config['ODE_TOLERANCE'], 
#                 atol=self.config['ODE_TOLERANCE'],
#                 method=method,
#                 options=options
#             )
#             final_representation = ode_output[-1]
                
#         # Always use the vector classifier head now
#         return self.classifier_head_vec(final_representation)

#     def forward1(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         B, S, F = x.shape
#         if self.rkhs_layer:
#             x_flat = x.view(B * S, F)
#             x = self.rkhs_layer(x_flat).view(B, S, -1)
        
#         encoded_output = self.encoder(x)
        
#         # --- منطق اصلاح شده و جدا شده برای هر نوع انکودر ---
        
#         if isinstance(self.encoder, (KANEncoder, Conv1DEncoder)):
#             # انکودر KAN یک بردار (B, D) برمی‌گرداند
#             initial_representation = encoded_output
            
#             if self.ode_func:
#                 time_grid = t[0, :].to(self.device)
                
#                 method = self.config.get('ODE_METHOD', 'dopri5')
#                 options = {'step_size': self.config.get('ODE_STEP_SIZE', 0.1)} if method in ['rk4', 'euler'] else None

#                 ode_output = odeint(
#                     self.ode_func, 
#                     initial_representation, # استفاده از متغیر صحیح
#                     time_grid,
#                     rtol=self.config['ODE_TOLERANCE'], 
#                     atol=self.config['ODE_TOLERANCE'],
#                     method=method,
#                     options=options
#                 )
#                 final_representation = ode_output[-1]
#             else:
#                 final_representation = initial_representation
                
#             return self.classifier_head_vec(final_representation)

#         else:
#             # سایر انکودرها (LSTM, MLP, ...) یک دنباله (B, S, D) برمی‌گردانند
#             final_sequence = encoded_output
            
#             if self.ode_func:
#                 # initial_state در اینجا تعریف می‌شود
#                 initial_state = final_sequence[:, 0, :]
#                 time_grid = t[0, :].to(self.device)

#                 method = self.config.get('ODE_METHOD', 'dopri5')
#                 options = {'step_size': self.config.get('ODE_STEP_SIZE', 0.1)} if method in ['rk4', 'euler'] else None

#                 ode_output = odeint(
#                     self.ode_func, 
#                     initial_state, # استفاده از متغیر صحیح
#                     time_grid,
#                     rtol=self.config['ODE_TOLERANCE'], 
#                     atol=self.config['ODE_TOLERANCE'],
#                     method=method,
#                     options=options
#                 )
#                 final_sequence = ode_output.permute(1, 0, 2)
            
#             final_representation = final_sequence.contiguous().view(B, -1)
#             return self.classifier_head_seq(final_representation)
        
#     def forward0(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         B, S, F = x.shape
#         if self.rkhs_layer:
#             x_flat = x.view(B * S, F)
#             x = self.rkhs_layer(x_flat).view(B, S, -1)
        
#         encoded_output = self.encoder(x)
        
#         if isinstance(self.encoder, KANEncoder):
#             final_representation = encoded_output
#             if self.ode_func:
#                 time_grid = t[0, :].to(self.device)
#                 # ode_output = odeint(
#                 #     self.ode_func, final_representation, time_grid,
#                 #     rtol=self.config['ODE_TOLERANCE'], atol=self.config['ODE_TOLERANCE'],
#                 #     method=self.config['ODE_METHOD']
#                 # )
                
#                 method = self.config.get('ODE_METHOD', 'dopri5')
#                 options = None
#                 if method in ['rk4', 'euler']:
#                     options = {'step_size': self.config.get('ODE_STEP_SIZE', 0.1)}

#                 ode_output = odeint(
#                     self.ode_func, 
#                     initial_state, # یا final_representation برای KAN
#                     time_grid,
#                     rtol=self.config['ODE_TOLERANCE'], 
#                     atol=self.config['ODE_TOLERANCE'],
#                     method=method,
#                     options=options # <--- پاس دادن آپشن‌ها
#                 )
    
#                 final_representation = ode_output[-1]
#             return self.classifier_head_vec(final_representation)
#         else:
#             final_sequence = encoded_output
#             if self.ode_func:
#                 initial_state = final_sequence[:, 0, :]
#                 time_grid = t[0, :].to(self.device)
#                 ode_output = odeint(
#                     self.ode_func, initial_state, time_grid,
#                     rtol=self.config['ODE_TOLERANCE'], atol=self.config['ODE_TOLERANCE'],
#                     method=self.config['ODE_METHOD']
#                 )
#                 final_sequence = ode_output.permute(1, 0, 2)
#             final_representation = final_sequence.contiguous().view(B, -1)
#             return self.classifier_head_seq(final_representation)

# # --- 5. DATA HANDLING & EXPERIMENT RUNNER ---
# class DataHandler:
#     @staticmethod
#     def get_dataloaders(device: torch.device) -> Tuple[Dict[str, DataLoader], int]:
#         data_dir = DATASET_DIR / f"dataset_{CRYPTO_TYPE_TO_TRAIN}"
#         prefix = f"multiclass_{CRYPTO_TYPE_TO_TRAIN}_const_{SEQ_LENGTH}"
#         logger.info("Preparing Sequential DataLoaders...")
#         dataloaders, test_dataset_size = {}, 0
#         t_tensor_template = torch.linspace(0.0, 1.0, SEQ_LENGTH)
#         for split in ["train", "val", "test"]:
#             X_path, y_path = data_dir / f"{prefix}_X_{split}.npy", data_dir / f"{prefix}_y_{split}.npy"
#             if not X_path.exists() or not y_path.exists():
#                 logger.warning(f"Data for '{split}' not found."); continue
#             X_raw, y_raw = np.load(X_path, allow_pickle=True), np.load(y_path, allow_pickle=True)
#             if len(X_raw) == 0:
#                 logger.warning(f"Data file for '{split}' is empty."); continue
            
#             sizes, ts = X_raw[:, 0, :], X_raw[:, 1, :]
#             MTU = 1500.0
#             norm_sizes = (sizes - MTU / 2) / MTU
#             iats = np.clip(np.diff(ts, axis=1, prepend=ts[:, 0:1]), 0, 1)
#             X_tensor = torch.tensor(np.stack([norm_sizes, iats], axis=2), dtype=torch.float32)
#             y_tensor = torch.tensor(y_raw, dtype=torch.long)
#             t_tensor = t_tensor_template.unsqueeze(0).repeat(len(X_tensor), 1)

#             dataset = TensorDataset(X_tensor, t_tensor, y_tensor)
#             is_train = (split == 'train')
#             dataloaders[split] = DataLoader(
#                 dataset, BATCH_SIZE, shuffle=is_train,
#                 pin_memory=(device.type == 'cuda'), num_workers=NUM_WORKERS,
#                 persistent_workers=(NUM_WORKERS > 0 and is_train)
#             )
#             if split == 'test': test_dataset_size = len(dataset)
#             del X_raw, y_raw, X_tensor, y_tensor, t_tensor; gc.collect()
#         return dataloaders, test_dataset_size

# class ExperimentRunner:
#     def __init__(self, model_name: str, config: Dict[str, Any], device: torch.device, experiment_dir: Path, epochs: int):
#         self.model_name = model_name
#         self.config = config
#         self.device = device
#         self.experiment_dir = experiment_dir
#         self.epochs = epochs
        
#         self.dataloaders, self.test_dataset_size = DataHandler.get_dataloaders(self.device)
#         if 'train' not in self.dataloaders:
#             raise RuntimeError("Training data could not be loaded.")
        
#         self.model = self._setup_model()
        
#         y_train_numpy = self.dataloaders['train'].dataset.tensors[2].numpy()
#         unique_classes = np.unique(y_train_numpy)
#         if len(unique_classes) > 1:
#             weights = compute_class_weight('balanced', classes=unique_classes, y=y_train_numpy)
#             class_weights = torch.ones(OUTPUT_DIM, dtype=torch.float)
#             for i, c in enumerate(unique_classes):
#                 class_weights[c] = weights[i]
#             self.loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
#             logger.info(f"Applied weighted loss for {len(unique_classes)} classes.")
#         else:
#             self.loss_fn = nn.CrossEntropyLoss()
#             logger.warning("Only one class found. Using unweighted loss.")
        
#         # self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
#         self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        
#         self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.2)
#         # self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.2, verbose=True)


#         self.use_amp = (self.device.type == 'cuda')
#         self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
#         logger.info(f"AMP enabled: {self.use_amp}")

#     def _setup_model(self) -> nn.Module:
#         logger.info(f"Setting up model: {self.model_name} with effective config: {self.config}")
#         model = AblationClassifier(OUTPUT_DIM, self.device, **self.config).to(self.device)
#         num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#         logger.info(f"Model '{self.model_name}' created with {num_params:,} trainable parameters.")
#         return model
    
#     def run(self) -> Dict[str, Any]:
#         history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
#         best_val_accuracy = 0.0
#         start_epoch = 1
#         checkpoint_path = self.experiment_dir / CHECKPOINT_NAME
#         best_model_path = self.experiment_dir / BEST_MODEL_NAME
        
#         if CONTINUE_TRAINING and checkpoint_path.exists():
#             logger.info(f"Resuming from checkpoint: {checkpoint_path}")
#             try:
#                 checkpoint = torch.load(checkpoint_path, map_location=self.device)
#                 self.model.load_state_dict(checkpoint['model_state_dict'])
#                 self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#                 self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
#                 saved_epoch = checkpoint['epoch']
#                 best_val_accuracy = checkpoint.get('best_val_accuracy', 0.0)
#                 history = checkpoint.get('history', history)
#                 if self.epochs <= saved_epoch:
#                     logger.info(f"Evaluation-only mode: Target epochs ({self.epochs}) <= saved epoch ({saved_epoch}).")
#                     plot_training_curves(history, self.experiment_dir / 'training_curves.png')
#                     return self._test_model(best_model_path)
#                 start_epoch = saved_epoch + 1
#                 logger.info(f"Resumed from epoch {start_epoch}. Best val acc: {best_val_accuracy:.2f}%.")
#             except Exception as e:
#                 logger.error(f"Failed to load checkpoint: {e}. Starting fresh.")
        
#         if self.epochs == 0:
#              if best_model_path.exists():
#                  logger.info("Epochs set to 0. Running evaluation on existing best model.")
#                  return self._test_model(best_model_path)
#              else:
#                  logger.error("Epochs set to 0, but no best_model found to evaluate. Skipping.")
#                  return {}

#         training_time = 0.0
#         if self.epochs >= start_epoch:
#             start_time = time.time()
#             for epoch in range(start_epoch, self.epochs + 1):
#                 train_loss = self._train_epoch(epoch)
#                 history['train_loss'].append(train_loss)
#                 current_lr = self.optimizer.param_groups[0]['lr']
#                 history['lr'].append(current_lr)
                
#                 summary_log = f"Epoch {epoch:02d}/{self.epochs} Summary | Train Loss: {train_loss:.4f}"
#                 if 'val' in self.dataloaders and self.dataloaders['val']:
#                     val_loss, val_accuracy = self._validate_epoch()
#                     history['val_loss'].append(val_loss)
#                     history['val_accuracy'].append(val_accuracy)
#                     self.scheduler.step(val_loss)
#                     summary_log += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2f}%"
                    
#                     if val_accuracy > best_val_accuracy:
#                         best_val_accuracy = val_accuracy
#                         torch.save(self.model.state_dict(), best_model_path)
#                         summary_log += " | New best model saved!"
                
#                 checkpoint = {
#                     'epoch': epoch, 'model_state_dict': self.model.state_dict(),
#                     'optimizer_state_dict': self.optimizer.state_dict(),
#                     'scheduler_state_dict': self.scheduler.state_dict(),
#                     'best_val_accuracy': best_val_accuracy, 'history': history
#                 }
#                 torch.save(checkpoint, checkpoint_path)
#                 summary_log += f" | LR: {current_lr:.1e}"
#                 logger.info(summary_log)
#             training_time = time.time() - start_time
            
#         plot_training_curves(history, self.experiment_dir / 'training_curves.png')
#         if 'test' in self.dataloaders and self.dataloaders['test']:
#             final_results = self._test_model(best_model_path)
#             if final_results:
#                 final_results['TrainingTime'] = training_time
#             return final_results
#         return {'TrainingTime': training_time}
    
#     def _train_epoch(self, epoch: int) -> float:
#         self.model.train()
#         total_loss = 0.0
#         pbar = tqdm(self.dataloaders['train'], desc=f"Epoch {epoch:02d}/{self.epochs} [Train]", unit="batch")
#         for x, t, y in pbar:
#             x, t, y = x.to(self.device), t.to(self.device), y.to(self.device)
#             self.optimizer.zero_grad(set_to_none=True)
#             with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
#                 output = self.model(x, t)
#                 loss = self.loss_fn(output, y)
            
#             self.scaler.scale(loss).backward()
#             self.scaler.unscale_(self.optimizer)
#             torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#             self.scaler.step(self.optimizer)
#             self.scaler.update()

#             total_loss += loss.item()
#             pbar.set_postfix(loss=f"{total_loss / (pbar.n + 1):.4f}")
#         return total_loss / len(pbar)
    
#     def _validate_epoch(self) -> Tuple[float, float]:
#         self.model.eval()
#         total_val_loss, correct, total = 0, 0, 0
#         pbar = tqdm(self.dataloaders['val'], desc="  [Validation]", unit="batch", leave=False)
#         with torch.no_grad():
#             for x, t, y in pbar:
#                 x, t, y_true = x.to(self.device), t.to(self.device), y.to(self.device)
#                 with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
#                     output = self.model(x, t)
#                     loss = self.loss_fn(output, y_true)
#                 total_val_loss += loss.item()
#                 correct += (output.argmax(1) == y_true).sum().item()
#                 total += y_true.size(0)
#         avg_val_loss = total_val_loss / len(pbar) if len(pbar) > 0 else 0
#         accuracy = 100. * correct / total if total > 0 else 0
#         return avg_val_loss, accuracy
    
#     def _test_model(self, model_path: Path) -> Dict[str, Any]:
#         if not model_path.exists():
#             logger.error(f"Cannot evaluate. Best model not found: {model_path}")
#             last_ckpt_path = self.experiment_dir / CHECKPOINT_NAME
#             if last_ckpt_path.exists():
#                 logger.warning(f"Falling back to last checkpoint for evaluation: {last_ckpt_path}")
#                 checkpoint = torch.load(last_ckpt_path, map_location=self.device)
#                 self.model.load_state_dict(checkpoint['model_state_dict'])
#             else:
#                 return {}
#         else:
#             self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        
#         logger.info(f"--- Final Evaluation on Test Set for {self.model_name} ---")
#         self.model.eval()
#         all_preds, all_targets = [], []
#         start_time = time.time()
#         with torch.no_grad():
#             for x, t, y in tqdm(self.dataloaders['test'], desc="Final Evaluation", unit="batch"):
#                 x, t = x.to(self.device), t.to(self.device)
#                 with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
#                     output = self.model(x, t)
#                 all_preds.extend(output.argmax(1).cpu().numpy())
#                 all_targets.extend(y.cpu().numpy())
#         inference_time = time.time() - start_time
        
#         all_preds, all_targets = np.array(all_preds), np.array(all_targets)
#         present_labels = np.unique(np.concatenate((all_targets, all_preds)))
#         present_class_names = [CLASS_NAMES[i] for i in present_labels if i < len(CLASS_NAMES)]
        
#         report_dict = classification_report(all_targets, all_preds, labels=present_labels, target_names=present_class_names, zero_division=0, output_dict=True)
#         with open(self.experiment_dir / "classification_report.json", 'w') as f:
#             json.dump(report_dict, f, indent=4)
#         logger.info(f"Classification report saved to {self.experiment_dir / 'classification_report.json'}")
        
#         plot_and_save_confusion_matrix(all_targets, all_preds, CLASS_NAMES, self.experiment_dir / 'confusion_matrix.png')
        
#         p, r, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
#         acc = 100. * (all_preds == all_targets).sum() / len(all_targets) if len(all_targets) > 0 else 0
        
#         return {
#             "Accuracy": acc,
#             "Precision": p * 100,
#             "Recall": r * 100,
#             "F1-Score": f1 * 100,
#             "InferenceTimePerSample": (inference_time / self.test_dataset_size) * 1000 if self.test_dataset_size > 0 else 0
#         }

# # --- 6. MAIN ORCHESTRATOR ---
# def main():
#     setup_directories()
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logger.info(f"===== Starting Comprehensive Ablation Study for '{CRYPTO_TYPE_TO_TRAIN}' on {device.type.upper()} =====")
#     if not CONTINUE_TRAINING:
#         logger.warning("CONTINUE_TRAINING=False. Checkpoints will be overwritten.")
        
#     target_dataset_dir = DATASET_DIR / f"dataset_{CRYPTO_TYPE_TO_TRAIN}"
#     if not target_dataset_dir.exists():
#         logger.error(f"FATAL: Dataset not found: {target_dataset_dir}")
#         sys.exit(1)
        
#     MODEL_EPOCHS_CONFIG = {
#         "MLP-Only": 5, "LSTM-Only": 5, "Conv50D-Only": 5, "Conv2D-Only": 5,
#         "MLP+ODE": 5, "LSTM+ODE": 5, "Conv50D+ODE": 5, "Conv2D+ODE": 5,
#         "KAN-Only": 20, "KAN+ODE": 20, "Conv50D+RKHS" :5, "KAN+ODE+RKHS": 20, 
#         "LSTM+ODE+RKHS": 5, "Conv50D+ODE+RKHS": 5, "Conv2D+ODE+RKHS": 5, "MLP+RKHS": 5,
#         "LSTM+RKHS":5, "KAN+RKHS":20, "Conv2D+RKHS":5, "MLP+ODE+RKHS":5, 
#     }
#     ABLATION_CONFIGS = {
#         # "MLP-Only":      {"encoder_type": "mlp",    "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "LSTM-Only":     {"encoder_type": "lstm",   "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
#         "KAN-Only":      {"encoder_type": "kan",    "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "Conv1D-Only":   {"encoder_type": "conv1d", "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "Conv2D-Only":   {"encoder_type": "conv2d", "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "MLP+ODE":       {"encoder_type": "mlp",    "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "LSTM+ODE":      {"encoder_type": "lstm",   "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
#         "KAN+ODE":       {"encoder_type": "kan",    "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "Conv1D+ODE":    {"encoder_type": "conv1d", "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "Conv2D+ODE":    {"encoder_type": "conv2d", "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
#         # "MLP+RKHS":      {"encoder_type": "mlp",    "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "LSTM+RKHS":     {"encoder_type": "lstm",   "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         "KAN+RKHS":      {"encoder_type": "kan",    "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "Conv1D+RKHS":   {"encoder_type": "conv1d", "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "Conv2D+RKHS":   {"encoder_type": "conv2d", "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "MLP+ODE+RKHS":  {"encoder_type": "mlp",    "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "LSTM+ODE+RKHS": {"encoder_type": "lstm",   "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         "KAN+ODE+RKHS":  {"encoder_type": "kan",    "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "Conv1D+ODE+RKHS":{"encoder_type": "conv1d", "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
#         # "Conv2D+ODE+RKHS":{"encoder_type": "conv2d", "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
#     }

#     # ABLATION_CONFIGS = {
#     #     # "MLP-Only":      {"encoder_type": "mlp",    "use_ode": False, **MODEL_HYPERPARAMS},
#     #     # "LSTM-Only":     {"encoder_type": "lstm",   "use_ode": False, **MODEL_HYPERPARAMS},
#     #     # "Conv1D-Only":   {"encoder_type": "conv1d", "use_ode": False, **MODEL_HYPERPARAMS},
#     #     # "Conv2D-Only":   {"encoder_type": "conv2d", "use_ode": False, **MODEL_HYPERPARAMS},
#     #     # "MLP+ODE":       {"encoder_type": "mlp",    "use_ode": True,  **MODEL_HYPERPARAMS},
#     #     # "LSTM+ODE":      {"encoder_type": "lstm",   "use_ode": True,  **MODEL_HYPERPARAMS},
#     #     # "Conv1D+ODE":    {"encoder_type": "conv1d", "use_ode": True,  **MODEL_HYPERPARAMS},
#     #     # "Conv2D+ODE":    {"encoder_type": "conv2d", "use_ode": True,  **MODEL_HYPERPARAMS},
#     # }

#     # if EFFICIENT_KAN_AVAILABLE:
#     #     ABLATION_CONFIGS.update({
#     #         "KAN-Only":      {"encoder_type": "kan", "use_ode": False, **MODEL_HYPERPARAMS},
#     #         "KAN+ODE":       {"encoder_type": "kan", "use_ode": True,  **MODEL_HYPERPARAMS},
#     #     })
#     # else:
#     #     logger.warning("KAN models are skipped because 'torch-efficient-kan' is not installed.")
    
#     all_results = []
#     for model_name, config in ABLATION_CONFIGS.items():
#         logger.info(f"\n--- Processing Experiment: {model_name} on {CRYPTO_TYPE_TO_TRAIN} ---")
#         experiment_dir = RESULTS_DIR / CRYPTO_TYPE_TO_TRAIN / model_name.replace('+', '_')
#         experiment_dir.mkdir(parents=True, exist_ok=True)
#         epochs_for_this_run = MODEL_EPOCHS_CONFIG.get(model_name, 50)
        
#         runner = None
#         try:
#             runner = ExperimentRunner(model_name, config, device, experiment_dir, epochs=epochs_for_this_run)
#             metrics = runner.run()
#             if metrics:
#                 metrics["Model"] = model_name
#                 all_results.append(metrics)
#         except Exception as e:
#             logger.error(f"An unexpected error occurred in '{model_name}': {e}", exc_info=True)
#             continue
#         finally:
#             if runner:
#                 del runner
#             gc.collect()
#             if torch.cuda.is_available():
#                 torch.cuda.empty_cache()
            
#     if not all_results:
#         logger.warning("No results were generated. Exiting.")
#         return
        
#     results_df = pd.DataFrame(all_results).set_index("Model")
#     display_cols = ["Accuracy", "F1-Score", "Precision", "Recall", "TrainingTime", "InferenceTimePerSample"]
#     results_df_to_save = results_df[[col for col in display_cols if col in results_df.columns]]
#     results_df_to_save = results_df_to_save.sort_values(by="F1-Score", ascending=False)
    
#     summary_path = RESULTS_DIR / CRYPTO_TYPE_TO_TRAIN / f"ablation_summary_{CRYPTO_TYPE_TO_TRAIN}.csv"
#     results_df_to_save.to_csv(summary_path)
    
#     logger.info(f"\n--- FINAL ABLATION STUDY RESULTS FOR '{CRYPTO_TYPE_TO_TRAIN}' ---")
#     try:
#         print("\n" + results_df_to_save.to_markdown() + "\n")
#     except ImportError:
#         print("\n" + results_df_to_save.to_string() + "\n")
        
#     logger.info(f"Study for '{CRYPTO_TYPE_TO_TRAIN}' completed successfully. Summary saved to {summary_path}")

# if __name__ == "__main__":
#     main()













# # # filename: 15.py (Comprehensive, Modular, and Professional Ablation Study Framework)

# # import gc
# # import logging
# # import sys
# # import time
# # import json
# # from pathlib import Path
# # from typing import Dict, Any, Tuple, List

# # import matplotlib.pyplot as plt
# # import numpy as np
# # import pandas as pd
# # import seaborn as sns
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # from torch.utils.data import DataLoader, TensorDataset
# # from torchdiffeq import odeint_adjoint as odeint
# # from tqdm import tqdm

# # from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
# # from sklearn.utils.class_weight import compute_class_weight
# # import torch.amp

# # try:
# #     from kan import KAN
# # except ImportError:
# #     print("FATAL: 'pykan' library not found. Please install it using: 'pip install pykan'")
# #     sys.exit(1)

# # # --- 1. CONFIGURATION ---
# # CRYPTO_TYPE_TO_TRAIN: str = sys.argv[1] if len(sys.argv) > 1 else "Encrypted_Traffic"
# # BATCH_SIZE: int = 128
# # LEARNING_RATE: float = 1e-4
# # SEQ_LENGTH: int = 20
# # NUM_FEATURES: int = 2
# # NUM_WORKERS: int = 2
# # CONTINUE_TRAINING: bool = True

# # # --- STATIC HYPERPARAMETERS (as requested) ---
# # MODEL_HYPERPARAMS: Dict[str, Any] = {
# #     # Encoder Dims
# #     "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
# #     "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
# #     "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
# #     "LSTM_NUM_LAYERS": 2,
# #     # KAN specific
# #     "KAN_GRID_SIZE": 3, #4,
# #     "KAN_SPLINE_ORDER": 3,
# #     # RKHS Module
# #     "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
# #     # ODE Module
# #     "ODE_HIDDEN_DIM": 64,
# #     "ODE_TOLERANCE": 1e-2,# 1e-3, # برای متدهای گام متغیر
# #     "ODE_METHOD": 'dopri5', # 'rk4',# # استفاده از حل‌کننده‌های سریع‌تر: dopri5 یک حل‌کننده با دقت بالاست. می‌توانید از متدهای سریع‌تر اما با دقت کمتر مانند 'euler' یا 'rk4' (با گام ثابت) استفاده کنید. 'rk4' با گام ثابت می‌تواند بسیار سریع‌تر باشد.
# #     "ODE_STEP_SIZE": 0.1 # <<< گام ثابت برای rk4
# # }

# # # --- CLASS & PATHS ---
# # CLASS_LABELS: Dict[str, int] = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
# # CLASS_NAMES: List[str] = [k for k, v in sorted(CLASS_LABELS.items(), key=lambda item: item[1])]
# # OUTPUT_DIM: int = len(CLASS_LABELS)

# # BASE_DIR: Path = Path(__file__).resolve().parent
# # OUTPUT_DIR: Path = BASE_DIR / 'output_data'
# # DATASET_DIR: Path = OUTPUT_DIR / 'final_dataset'
# # RESULTS_DIR: Path = OUTPUT_DIR / 'ablation_results_comprehensive_16'
# # CHECKPOINT_NAME: str = 'last_checkpoint.pth'
# # BEST_MODEL_NAME: str = 'best_model.pth'

# # # --- 2. UTILS ---
# # def setup_logger() -> logging.Logger:
# #     log = logging.getLogger(__name__); log.setLevel(logging.INFO)
# #     if not log.handlers:
# #         handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s - %(levelname)s] - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')); log.addHandler(handler)
# #     return log
# # logger: logging.Logger = setup_logger()
# # def setup_directories(): logger.info("Setting up output directories..."); RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# # def plot_training_curves(history: Dict[str, List[float]], save_path: Path):
# #     if not history or not history.get('train_loss'): logger.warning(f"Skipping plot generation for {save_path.parent.name} due to empty history."); return
# #     num_plots = sum(1 for key in ['val_loss', 'val_accuracy', 'lr'] if key in history and history[key])
# #     fig, axes = plt.subplots(1, 1 + num_plots, figsize=(9 * (1 + num_plots), 7), squeeze=False); axes = axes.flatten()
# #     epochs = range(1, len(history['train_loss']) + 1)
    
# #     axes[0].plot(epochs, history['train_loss'], 'b-o', label='Training Loss'); axes[0].set_title('Training & Validation Loss', fontsize=14)
# #     if 'val_loss' in history and history['val_loss']: axes[0].plot(epochs, history['val_loss'], 'g-s', label='Validation Loss')
# #     axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
    
# #     plot_idx = 1
# #     if 'val_accuracy' in history and history['val_accuracy']: 
# #         axes[plot_idx].plot(epochs, history['val_accuracy'], 'r-o', label='Validation Accuracy'); axes[plot_idx].set_title('Validation Accuracy', fontsize=14)
# #         axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Accuracy (%)'); axes[plot_idx].legend(); axes[plot_idx].grid(True); plot_idx += 1
        
# #     if 'lr' in history and history['lr']:
# #         axes[plot_idx].plot(epochs, history['lr'], 'm-^', label='Learning Rate'); axes[plot_idx].set_yscale('log')
# #         axes[plot_idx].set_title('Learning Rate Schedule', fontsize=14); axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Learning Rate'); axes[plot_idx].legend(); axes[plot_idx].grid(True)
        
# #     fig.suptitle(f'Model Performance: {save_path.parent.name}', fontsize=18, weight='bold'); plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.savefig(save_path); plt.close(); logger.info(f"Training curves saved to {save_path}")

# # def plot_and_save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], save_path: Path):
# #     cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names))); plt.figure(figsize=(12, 10)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
# #     plt.title('Confusion Matrix', fontsize=16, weight='bold'); plt.ylabel('Actual Label'); plt.xlabel('Predicted Label'); plt.tight_layout(); plt.savefig(save_path); plt.close(); logger.info(f"Confusion matrix saved to {save_path}")

# # # --- 3. MODULAR MODEL COMPONENTS ---
# # class ODEFunc(nn.Module):
# #     def __init__(self, hidden_dim: int, config: Dict[str, Any]): super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim))
# #     def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)

# # class RandomFourierFeatures(nn.Module):
# #     def __init__(self, input_dim: int, config: Dict[str, Any]):
# #         super().__init__(); self.output_dim = config['RKHS_DIM']; sigma = config['RKHS_SIGMA']
# #         w = torch.randn(input_dim, self.output_dim // 2) * sigma; b = torch.rand(self.output_dim // 2) * 2 * np.pi
# #         self.register_buffer("w", w); self.register_buffer("b", b)
# #     def forward(self, x: torch.Tensor) -> torch.Tensor:
# #         x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5

# # class MLPEncoder(nn.Module):
# #     def __init__(self, in_dim, config):
# #         super().__init__(); self.output_dim = config['MLP_HIDDEN_DIM']
# #         self.mlp = nn.Sequential(nn.Linear(in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
# #     def forward(self, x): B, S, _ = x.shape; x = x.view(B * S, -1); x = self.mlp(x); return x.view(B, S, -1)

# # class LSTMEncoder(nn.Module):
# #     def __init__(self, in_dim, config):
# #         super().__init__(); self.output_dim = config['LSTM_HIDDEN_DIM']
# #         self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=config['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True)
# #         self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
# #     def forward(self, x): return self.fc(self.lstm(x)[0])


# # class KANEncoder(nn.Module):
# #     def __init__(self, in_dim: int, config: Dict[str, Any]):
# #         """
# #         این انکودر برای عملکرد بالا و مصرف حافظه بهینه طراحی شده است.
# #         in_dim: تعداد ویژگی‌ها در هر گام زمانی (در اینجا 2 است).
# #         """
# #         super().__init__()
# #         # خروجی این انکودر یک بردار (vector) واحد با ابعاد KAN_HIDDEN_DIM خواهد بود.
# #         self.output_dim = config['KAN_HIDDEN_DIM']  # مثلاً 64
# #         self.seq_len = SEQ_LENGTH  # مثلاً 20

# #         # ابعاد ورودی KAN برابر است با طول دنباله ضربدر تعداد ویژگی‌ها
# #         kan_input_dim = self.seq_len * in_dim  # مثال: 20 * 2 = 40

# #         # ما یک شبکه KAN کوچک و کارآمد تعریف می‌کنیم که کل دنباله را به یک بردار خلاصه می‌کند.
# #         # این معماری دقیقاً مشابه معماری کد سریع شماست.
# #         # توجه: ما دیگر لایه میانی بسیار بزرگ که باعث مشکل حافظه می‌شد را نداریم.
# #         self.kan = KAN(
# #             width=[kan_input_dim, self.output_dim],  # مثال: [40, 64]
# #             grid=config['KAN_GRID_SIZE'],
# #             k=config['KAN_SPLINE_ORDER']
# #             # هیچ آرگومان device در اینجا پاس داده نمی‌شود. اجازه می‌دهیم فریم‌ورک اصلی این کار را انجام دهد.
# #         )
# #         logger.info(f"Initialized KANEncoder with efficient architecture: width=[{kan_input_dim}, {self.output_dim}]")


# #     def forward(self, x: torch.Tensor) -> torch.Tensor:
# #         """
# #         ورودی x: (Batch, SequenceLength, Features) -> مثلاً (128, 20, 2)
# #         خروجی: (Batch, KAN_HIDDEN_DIM) -> مثلاً (128, 64)
# #         """
# #         B, S, _ = x.shape

# #         # مرحله ۱: کل دنباله را به یک بردار بلند تبدیل می‌کنیم (Flatten)
# #         # شکل تنسور: (B, S * F) -> مثلاً (128, 40)
# #         x_flat = x.view(B, -1)

# #         # مرحله ۲: بردار بلند را به KAN می‌دهیم تا یک نمایش فشرده و غنی از آن بسازد.
# #         # این عملیات به دلیل معماری صحیح، بسیار سریع خواهد بود.
# #         # شکل خروجی: (B, KAN_HIDDEN_DIM) -> مثلاً (128, 64)
# #         encoded_vector = self.kan(x_flat)

# #         return encoded_vector

# # class KANEncoder3(nn.Module):
# #     def __init__(self, in_dim: int, config: Dict[str, Any]):
# #         """
# #         in_dim here is the number of features PER TIMESTEP (e.g., 2).
# #         The KAN will be designed to process the entire flattened sequence.
# #         """
# #         super().__init__()
# #         self.output_dim = config['KAN_HIDDEN_DIM']
# #         self.seq_len = SEQ_LENGTH

# #         # --- KEY CHANGE 1: Get the device from the experiment runner ---
# #         # We need to know whether we are on 'cuda' or 'cpu' to pass to the KAN constructor.
# #         # Since this happens before the model is moved to the device, we determine it here.
# #         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# #         # Define KAN dimensions for the FLATTENED sequence
# #         kan_input_dim = self.seq_len * in_dim
# #         kan_output_dim = self.seq_len * self.output_dim

# #         # --- KEY CHANGE 2: Explicitly pass the device to the KAN constructor ---
# #         # This ensures the KAN's internal parameters (spline weights, etc.) are created
# #         # directly on the target device (GPU), preventing slow data transfers.
# #         self.kan = KAN(
# #             width=[kan_input_dim, kan_output_dim],
# #             grid=config['KAN_GRID_SIZE'],
# #             k=config['KAN_SPLINE_ORDER'],
# #             device=self.device  # <-- THIS IS THE CRITICAL FIX
# #         )

# #     def forward(self, x: torch.Tensor) -> torch.Tensor:
# #         """
# #         x has shape (Batch, SequenceLength, Features), e.g., (128, 20, 2)
# #         """
# #         B, S, _ = x.shape

# #         # Flatten the sequence and feature dimensions
# #         # Reshape from (B, S, F) to (B, S * F)
# #         x_flat = x.view(B, -1)

# #         # Apply the KAN once per batch item.
# #         # Since both x_flat and self.kan are on the same device, this will be fast.
# #         kan_output = self.kan(x_flat)

# #         # Reshape the output back into a sequence
# #         # from (B, S * self.output_dim) to (B, S, self.output_dim)
# #         output_sequence = kan_output.view(B, S, self.output_dim)

# #         return output_sequence

# # class KANEncoder2(nn.Module):
# #     def __init__(self, in_dim: int, config: Dict[str, Any]):
# #         """
# #         in_dim: Number of features per timestep (e.g., 2 for size and IAT).
# #         """
# #         super().__init__()
# #         self.output_dim = config['KAN_HIDDEN_DIM']
# #         self.seq_len = SEQ_LENGTH

# #         # 1. Define the dimensions for the flattened sequence processing.
# #         kan_input_dim = self.seq_len * in_dim  # e.g., 20 * 2 = 40
# #         kan_output_dim = self.seq_len * self.output_dim # e.g., 20 * 64 = 1280

# #         # 2. **CRITICAL CHANGE**: We will NOT pass the device to the KAN constructor.
# #         # We will create it as a standard PyTorch submodule and let the main
# #         # ExperimentRunner's `model.to(device)` call handle moving it to the GPU.
# #         # This is the standard, most reliable way to handle submodules.

# #         # 3. **STRUCTURAL CHANGE**: Instead of one very wide layer, let's use two.
# #         # This often provides better expressivity with fewer parameters and can be more stable.
# #         # The intermediate dimension can be a hyperparameter, but let's choose a reasonable value.
# #         intermediate_dim = 256 # A value between input (40) and output (1280)
        
# #         self.kan = KAN(
# #             width=[kan_input_dim, intermediate_dim, kan_output_dim],
# #             grid=config['KAN_GRID_SIZE'],
# #             k=config['KAN_SPLINE_ORDER']
# #             # NO `device` argument here!
# #         )

# #     def forward(self, x: torch.Tensor) -> torch.Tensor:
# #         """
# #         x has shape (Batch, SequenceLength, Features), e.g., (128, 20, 2)
# #         """
# #         B, S, _ = x.shape

# #         # Flatten the sequence and feature dimensions into a single vector per batch item.
# #         # Shape becomes (B, S * F), e.g., (128, 40)
# #         x_flat = x.view(B, -1)

# #         # Apply the KAN. Since the model (and thus self.kan) has been moved to the
# #         # correct device, this operation will happen on that device.
# #         # Output shape: (B, S * self.output_dim), e.g., (128, 1280)
# #         kan_output = self.kan(x_flat)

# #         # Reshape the output back into a sequence for the next layer (ODE or classifier).
# #         # Shape becomes (B, S, self.output_dim), e.g., (128, 20, 64)
# #         output_sequence = kan_output.view(B, S, self.output_dim)

# #         return output_sequence
    
# # class KANEncoder1(nn.Module):
# #     def __init__(self, in_dim, config):
# #         """
# #         in_dim here is the number of features PER TIMESTEP (e.g., 2).
# #         The KAN will be designed to process the entire flattened sequence.
# #         """
# #         super().__init__()
# #         self.output_dim = config['KAN_HIDDEN_DIM']
# #         self.seq_len = SEQ_LENGTH # Need sequence length for correct dimensions

# #         # --- KEY CHANGE 1: Define the KAN for the FLATTENED sequence ---
# #         # The input to the KAN will be the entire sequence flattened into one vector.
# #         # Input dimension = SEQ_LENGTH * NUM_FEATURES
# #         kan_input_dim = self.seq_len * in_dim

# #         # The output of the KAN must be reshaped back into a sequence.
# #         # So, we make the KAN output a vector of size SEQ_LENGTH * KAN_HIDDEN_DIM.
# #         kan_output_dim = self.seq_len * self.output_dim

# #         # Instantiate the single, efficient KAN layer.
# #         self.kan = KAN(
# #             width=[kan_input_dim, kan_output_dim], # A single, wider layer is more efficient
# #             grid=config['KAN_GRID_SIZE'],
# #             k=config['KAN_SPLINE_ORDER']
# #         )
# #         # Note: A deeper KAN like [kan_input_dim, some_intermediate_dim, kan_output_dim] is also possible
# #         # but a single wide layer is a great starting point for performance.

# #     def forward(self, x: torch.Tensor) -> torch.Tensor:
# #         """
# #         x has shape (Batch, SequenceLength, Features), e.g., (128, 20, 2)
# #         """
# #         B, S, F = x.shape
# #         # Ensure the sequence length matches what the model was configured for.
# #         if S != self.seq_len:
# #             raise ValueError(f"Input sequence length {S} does not match model's configured SEQ_LENGTH {self.seq_len}")

# #         # --- KEY CHANGE 2: Flatten the sequence and feature dimensions ---
# #         # Reshape from (B, S, F) to (B, S * F), e.g., (128, 20*2=40)
# #         x_flat = x.view(B, -1)

# #         # --- KEY CHANGE 3: Apply the KAN once per batch item ---
# #         # This is the high-performance step.
# #         # kan_output has shape (B, S * self.output_dim), e.g., (128, 20*64=1280)
# #         kan_output = self.kan(x_flat)

# #         # --- KEY CHANGE 4: Reshape the output back into a sequence ---
# #         # Reshape from (B, S * self.output_dim) to (B, S, self.output_dim)
# #         # e.g., (128, 20, 64). This makes it compatible with the rest of the framework (ODE, classifier).
# #         output_sequence = kan_output.view(B, S, self.output_dim)

# #         return output_sequence

# # class KANEncoder0(nn.Module):
# #     def __init__(self, in_dim, config):
# #         super().__init__(); self.output_dim = config['KAN_HIDDEN_DIM']
# #         self.kan = KAN(width=[in_dim, self.output_dim * 2, self.output_dim], grid=config['KAN_GRID_SIZE'], k=config['KAN_SPLINE_ORDER'])
# #     def forward(self, x): B, S, _ = x.shape; x = x.view(B * S, -1); x = self.kan(x); return x.view(B, S, -1)

# # class Conv1DEncoder(nn.Module):
# #     def __init__(self, in_dim, config):
# #         super().__init__(); channels = config['CONV1D_CHANNELS']; kernel = config['CONV1D_KERNEL']; self.output_dim = channels[-1]
# #         self.conv_layers = nn.ModuleList(); in_channels = in_dim
# #         for out_channels in channels: self.conv_layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)); in_channels = out_channels
# #     def forward(self, x):
# #         x = x.permute(0, 2, 1);
# #         for layer in self.conv_layers: x = F.relu(layer(x))
# #         return x.permute(0, 2, 1)

# # class Conv2DEncoder(nn.Module):
# #     def __init__(self, in_dim, config):
# #         super().__init__(); channels = config['CONV2D_CHANNELS']; kernel = config['CONV2D_KERNEL']; self.output_dim = config['CONV2D_OUTPUT_DIM']
# #         self.conv_layers = nn.ModuleList(); in_channels = 1
# #         for out_channels in channels: self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)); in_channels = out_channels
# #         with torch.no_grad():
# #             dummy_input = torch.randn(1, 1, SEQ_LENGTH, in_dim); dummy_output = self._forward_conv(dummy_input)
# #             self.flattened_size = dummy_output.view(1, -1).size(1)
# #         self.fc = nn.Linear(self.flattened_size, self.output_dim * SEQ_LENGTH)
# #     def _forward_conv(self, x):
# #         for layer in self.conv_layers: x = F.relu(F.max_pool2d(layer(x), 2))
# #         return x
# #     def forward(self, x):
# #         B, S, F = x.shape; x = x.unsqueeze(1); x = self._forward_conv(x); x = x.view(B, -1); x = self.fc(x); return x.view(B, S, self.output_dim)

# # # --- 4. THE ABLATION CLASSIFIER ---
# # # --- در فایل 16.py، کلاس AblationClassifier را با این نسخه جایگزین کنید ---

# # class AblationClassifier(nn.Module):
# #     def __init__(self, output_dim: int, device: torch.device, **config: Any):
# #         super().__init__()
# #         self.config = config
# #         self.device = device
# #         self.encoder_type = config.get('encoder_type')

# #         current_feature_dim = NUM_FEATURES
# #         self.rkhs_layer = None
# #         if config.get('use_rkhs', False):
# #             self.rkhs_layer = RandomFourierFeatures(NUM_FEATURES, config)
# #             current_feature_dim = config['RKHS_DIM']
# #             logger.info(f"RKHS layer enabled. Feature dimension is now {current_feature_dim}")

# #         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
# #         if self.encoder_type not in encoder_map: raise ValueError(f"Unknown encoder_type: '{self.encoder_type}'")
# #         self.encoder = encoder_map[self.encoder_type](current_feature_dim, config).to(device)
# #         encoder_output_dim = self.encoder.output_dim

# #         self.ode_func = None
# #         if config.get('use_ode', False):
# #             self.ode_func = ODEFunc(encoder_output_dim, config).to(device)
# #             logger.info(f"ODE layer enabled with method: {config['ODE_METHOD']}")

# #         # تعریف دو Classifier Head مجزا برای دو نوع خروجی انکودر
# #         # ۱. برای انکودرهایی که دنباله خروجی می‌دهند (MLP, LSTM, Conv)
# #         classifier_input_dim_seq = SEQ_LENGTH * encoder_output_dim
# #         self.classifier_head_seq = nn.Sequential(nn.Linear(classifier_input_dim_seq, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)

# #         # ۲. برای انکودر KAN که یک بردار خروجی می‌دهد
# #         classifier_input_dim_vec = encoder_output_dim
# #         self.classifier_head_vec = nn.Sequential(nn.Linear(classifier_input_dim_vec, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)


# #     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
# #         B, S, F = x.shape
# #         if self.rkhs_layer:
# #             x_flat = x.view(B * S, F)
# #             x = self.rkhs_layer(x_flat).view(B, S, -1)

# #         # گرفتن خروجی از انکودر
# #         encoded_output = self.encoder(x)

# #         # ---- منطق شرطی برای مدیریت خروجی‌های متفاوت ----
# #         if self.encoder_type == 'kan':
# #             # انکودر KAN یک بردار (B, D) برمی‌گرداند.
# #             final_representation = encoded_output

# #             if self.ode_func:
# #                 time_grid = t[0, :].to(self.device)
# #                 # حل ODE از روی بردار اولیه. خروجی (S, B, D) است.
# #                 ode_output = odeint(self.ode_func, final_representation, time_grid, rtol=self.config.get('ODE_TOLERANCE', 1e-3), atol=self.config.get('ODE_TOLERANCE', 1e-3), method=self.config.get('ODE_METHOD', 'dopri5'))
# #                 # آخرین حالت از مسیر ODE را به عنوان نمایش نهایی در نظر می‌گیریم.
# #                 final_representation = ode_output[-1]  # شکل: (B, D)

# #             # استفاده از Classifier Head مخصوص خروجی برداری
# #             return self.classifier_head_vec(final_representation)

# #         else:
# #             # سایر انکودرها یک دنباله (B, S, D) برمی‌گردانند.
# #             final_sequence = encoded_output

# #             if self.ode_func:
# #                 initial_state = final_sequence[:, 0, :]
# #                 time_grid = t[0, :].to(self.device)
# #                 ode_output = odeint(self.ode_func, initial_state, time_grid, rtol=self.config.get('ODE_TOLERANCE', 1e-3), atol=self.config.get('ODE_TOLERANCE', 1e-3), method=self.config.get('ODE_METHOD', 'dopri5'))
# #                 final_sequence = ode_output.permute(1, 0, 2)  # شکل: (B, S, D)

# #             # Flatten کردن دنباله نهایی
# #             final_representation = final_sequence.contiguous().view(B, -1)  # شکل: (B, S*D)
# #             # استفاده از Classifier Head مخصوص خروجی دنباله‌ای
# #             return self.classifier_head_seq(final_representation)
        
# # class AblationClassifier0(nn.Module):
# #     def __init__(self, output_dim: int, device: torch.device, **config: Any):
# #         super().__init__(); self.config = config; self.device = device
        
# #         current_feature_dim = NUM_FEATURES
# #         self.rkhs_layer = None
# #         if config.get('use_rkhs', False):
# #             self.rkhs_layer = RandomFourierFeatures(NUM_FEATURES, config)
# #             current_feature_dim = config['RKHS_DIM']
# #             logger.info(f"RKHS layer enabled. Feature dimension is now {current_feature_dim}")

# #         encoder_type = config.get('encoder_type')
# #         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
# #         if encoder_type not in encoder_map: raise ValueError(f"Unknown encoder_type: '{encoder_type}'")
# #         self.encoder = encoder_map[encoder_type](current_feature_dim, config).to(device)
# #         encoder_output_dim = self.encoder.output_dim

# #         self.ode_func = None
# #         if config.get('use_ode', False):
# #             self.ode_func = ODEFunc(encoder_output_dim, config).to(device)
# #             logger.info(f"ODE layer enabled with method: {config['ODE_METHOD']}")

# #         classifier_input_dim = SEQ_LENGTH * encoder_output_dim
# #         self.classifier_head = nn.Sequential(nn.Linear(classifier_input_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)

# #     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
# #         B, S, F = x.shape
# #         if self.rkhs_layer:
# #             x_flat = x.view(B * S, F); x = self.rkhs_layer(x_flat).view(B, S, -1)
        
# #         encoded_sequence = self.encoder(x)
        
# #         if self.ode_func:
# #             initial_state = encoded_sequence[:, 0, :]; time_grid = t[0, :].to(self.device)
# #             # ode_output = odeint(self.ode_func, initial_state, time_grid, rtol=self.config['ODE_TOLERANCE'], atol=self.config['ODE_TOLERANCE'], method=self.config['ODE_METHOD'])
            
# #             # --- NEW: Conditional ODEINT call ---
# #             method = self.config.get('ODE_METHOD', 'dopri5')
# #             if method in ['rk4', 'euler']: # متدهای گام ثابت
# #                 options = {'step_size': self.config.get('ODE_STEP_SIZE', 0.1)}
# #                 ode_output = odeint(self.ode_func, initial_state, time_grid, 
# #                                     method=method, options=options)
# #             else: # متدهای گام متغیر
# #                 rtol = self.config.get('ODE_TOLERANCE', 1e-3)
# #                 atol = self.config.get('ODE_TOLERANCE', 1e-3)
# #                 ode_output = odeint(self.ode_func, initial_state, time_grid, 
# #                                     rtol=rtol, atol=atol, method=method)            
            
# #             final_sequence = ode_output.permute(1, 0, 2)
# #         else:
# #             final_sequence = encoded_sequence
            
# #         final_representation = final_sequence.contiguous().view(B, -1)
# #         return self.classifier_head(final_representation)

# # # --- 5. DATA HANDLING & EXPERIMENT RUNNER ---
# # class DataHandler:
# #     @staticmethod
# #     def get_dataloaders(device: torch.device) -> Tuple[Dict[str, DataLoader], int]:
# #         data_dir = DATASET_DIR / f"dataset_{CRYPTO_TYPE_TO_TRAIN}"; prefix = f"multiclass_{CRYPTO_TYPE_TO_TRAIN}_const_{SEQ_LENGTH}"
# #         logger.info("Preparing Sequential DataLoaders..."); dataloaders, test_dataset_size = {}, 0
# #         t_tensor_template = torch.linspace(0.0, 1.0, SEQ_LENGTH)
# #         for split in ["train", "val", "test"]:
# #             X_path, y_path = data_dir / f"{prefix}_X_{split}.npy", data_dir / f"{prefix}_y_{split}.npy"
# #             if not X_path.exists() or not y_path.exists(): logger.warning(f"Data for '{split}' not found."); continue
# #             X_raw, y_raw = np.load(X_path, allow_pickle=True), np.load(y_path, allow_pickle=True)
# #             if len(X_raw) == 0: logger.warning(f"Data file for '{split}' is empty."); continue
            
# #             sizes, ts = X_raw[:, 0, :], X_raw[:, 1, :]; MTU = 1500.0
# #             norm_sizes = (sizes - MTU / 2) / MTU; iats = np.clip(np.diff(ts, axis=1, prepend=ts[:, 0:1]), 0, 1)
# #             X_tensor = torch.tensor(np.stack([norm_sizes, iats], axis=2), dtype=torch.float32)
# #             y_tensor = torch.tensor(y_raw, dtype=torch.long)
# #             t_tensor = t_tensor_template.unsqueeze(0).repeat(len(X_tensor), 1)

# #             dataset = TensorDataset(X_tensor, t_tensor, y_tensor)
# #             dataloaders[split] = DataLoader(dataset, BATCH_SIZE, shuffle=(split == 'train'), pin_memory=(device.type == 'cuda'), num_workers=NUM_WORKERS, persistent_workers=(NUM_WORKERS > 0))
# #             if split == 'test': test_dataset_size = len(dataset)
# #             del X_raw, y_raw, X_tensor, y_tensor, t_tensor; gc.collect()
# #         return dataloaders, test_dataset_size

# # class ExperimentRunner:
# #     def __init__(self, model_name: str, config: Dict[str, Any], device: torch.device, experiment_dir: Path, epochs: int):
# #         self.model_name, self.config, self.device, self.experiment_dir, self.epochs = model_name, config, device, experiment_dir, epochs
# #         self.dataloaders, self.test_dataset_size = DataHandler.get_dataloaders(self.device)
# #         if 'train' not in self.dataloaders: raise RuntimeError("Training data could not be loaded.")
# #         self.model = self._setup_model()
        
# #         y_train_numpy = self.dataloaders['train'].dataset.tensors[2].numpy(); unique_classes = np.unique(y_train_numpy)
# #         if len(unique_classes) > 1:
# #             weights = compute_class_weight('balanced', classes=unique_classes, y=y_train_numpy)
# #             class_weights = torch.ones(OUTPUT_DIM, dtype=torch.float);
# #             for i, c in enumerate(unique_classes): class_weights[c] = weights[i]
# #             self.loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
# #             logger.info(f"Applied weighted loss. Weights: {{ {', '.join([f'{CLASS_NAMES[i]}: {w:.2f}' for i, w in enumerate(class_weights) if i in unique_classes])} }}")
# #         else: self.loss_fn = nn.CrossEntropyLoss(); logger.warning("Only one class found. Using unweighted loss.")
        
# #         self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
# #         self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.2)
# #         self.use_amp = (self.device.type == 'cuda') and (self.config.get('encoder_type') != 'kan')
# #         self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
# #         if not self.use_amp and self.config.get('encoder_type') == 'kan' and self.device.type == 'cuda':
# #             logger.warning("Disabling AMP for KAN model to prevent slowdowns.")

# #     def _setup_model(self) -> nn.Module:
# #         logger.info(f"Setting up model: {self.model_name} with effective config: {self.config}")
# #         model = AblationClassifier(OUTPUT_DIM, self.device, **self.config).to(self.device)
# #         logger.info(f"Model '{self.model_name}' created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters.")
# #         return model
    
# #     def run(self) -> Dict[str, Any]:
# #         history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}; best_val_accuracy = 0.0; start_epoch = 1
# #         checkpoint_path = self.experiment_dir / CHECKPOINT_NAME
# #         best_model_path = self.experiment_dir / BEST_MODEL_NAME
        
# #         if CONTINUE_TRAINING and checkpoint_path.exists():
# #             logger.info(f"Resuming from checkpoint: {checkpoint_path}")
# #             try:
# #                 checkpoint = torch.load(checkpoint_path, map_location=self.device)
# #                 self.model.load_state_dict(checkpoint['model_state_dict']); self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# #                 self.scheduler.load_state_dict(checkpoint['scheduler_state_dict']); saved_epoch = checkpoint['epoch']
# #                 best_val_accuracy = checkpoint.get('best_val_accuracy', 0.0); history = checkpoint.get('history', history)
# #                 if self.epochs <= saved_epoch:
# #                     logger.info(f"Evaluation-only mode: Target epochs ({self.epochs}) <= saved epoch ({saved_epoch}).")
# #                     plot_training_curves(history, self.experiment_dir / 'training_curves.png')
# #                     return self._test_model(best_model_path)
# #                 start_epoch = saved_epoch + 1; logger.info(f"Resumed from epoch {start_epoch}. Best val acc: {best_val_accuracy:.2f}%.")
# #             except Exception as e:
# #                 logger.error(f"Failed to load checkpoint: {e}. Starting fresh."); start_epoch = 1; best_val_accuracy = 0.0; history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
        
# #         if self.epochs == 0:
# #              if best_model_path.exists(): logger.info("Epochs set to 0. Running evaluation on existing best model."); return self._test_model(best_model_path)
# #              else: logger.error("Epochs set to 0, but no best_model found to evaluate. Skipping."); return {}

# #         training_time = 0.0
# #         if self.epochs >= start_epoch:
# #             start_time = time.time()
# #             for epoch in range(start_epoch, self.epochs + 1):
# #                 train_loss = self._train_epoch(epoch); history['train_loss'].append(train_loss)
# #                 current_lr = self.optimizer.param_groups[0]['lr']; history['lr'].append(current_lr)
                
# #                 summary_log = f"Epoch {epoch:02d}/{self.epochs} Summary | Train Loss: {train_loss:.4f}"
# #                 if 'val' in self.dataloaders and self.dataloaders['val']:
# #                     val_loss, val_accuracy = self._validate_epoch()
# #                     history['val_loss'].append(val_loss); history['val_accuracy'].append(val_accuracy)
# #                     self.scheduler.step(val_loss)
# #                     summary_log += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2f}%"
                    
# #                     if val_accuracy > best_val_accuracy:
# #                         best_val_accuracy = val_accuracy
# #                         torch.save(self.model.state_dict(), best_model_path)
# #                         summary_log += " | New best model saved!"
                
# #                 checkpoint = {'epoch': epoch, 'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict(), 'scheduler_state_dict': self.scheduler.state_dict(), 'best_val_accuracy': best_val_accuracy, 'history': history}
# #                 torch.save(checkpoint, checkpoint_path)
# #                 summary_log += f" | LR: {current_lr:.1e}"; logger.info(summary_log)
# #             training_time = time.time() - start_time
            
# #         plot_training_curves(history, self.experiment_dir / 'training_curves.png')
# #         if 'test' in self.dataloaders and self.dataloaders['test']:
# #             final_results = self._test_model(best_model_path)
# #             if final_results: final_results['TrainingTime'] = training_time
# #             return final_results
# #         return {'TrainingTime': training_time}
    
# #     def _train_epoch(self, epoch: int) -> float:
# #         self.model.train(); total_loss = 0.0
# #         pbar = tqdm(self.dataloaders['train'], desc=f"Epoch {epoch:02d}/{self.epochs} [Train]", unit="batch")
# #         for x, t, y in pbar:
# #             x, t, y = x.to(self.device), t.to(self.device), y.to(self.device)
# #             self.optimizer.zero_grad(set_to_none=True)
# #             with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
# #                 output = self.model(x, t); loss = self.loss_fn(output, y)
# #             if self.use_amp:
# #                 self.scaler.scale(loss).backward(); self.scaler.unscale_(self.optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0); self.scaler.step(self.optimizer); self.scaler.update()
# #             else:
# #                 loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0); self.optimizer.step()
# #             total_loss += loss.item(); pbar.set_postfix(loss=f"{total_loss / (pbar.n + 1):.4f}")
# #         return total_loss / len(pbar)
    
# #     def _validate_epoch(self) -> Tuple[float, float]:
# #         self.model.eval(); total_val_loss, correct, total = 0, 0, 0
# #         pbar = tqdm(self.dataloaders['val'], desc="  [Validation]", unit="batch", leave=False)
# #         with torch.no_grad():
# #             for x, t, y in pbar:
# #                 x, t, y_true = x.to(self.device), t.to(self.device), y.to(self.device)
# #                 with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
# #                     output = self.model(x, t); loss = self.loss_fn(output, y_true)
# #                 total_val_loss += loss.item(); correct += (output.argmax(1) == y_true).sum().item(); total += y_true.size(0)
# #         avg_val_loss = total_val_loss / len(pbar) if len(pbar) > 0 else 0
# #         accuracy = 100. * correct / total if total > 0 else 0
# #         return avg_val_loss, accuracy
    
# #     def _test_model(self, model_path: Path) -> Dict[str, Any]:
# #         if not model_path.exists():
# #             logger.error(f"Cannot evaluate. Best model not found: {model_path}")
# #             last_ckpt_path = self.experiment_dir / CHECKPOINT_NAME
# #             if last_ckpt_path.exists():
# #                 logger.warning(f"Falling back to last checkpoint for evaluation: {last_ckpt_path}")
# #                 checkpoint = torch.load(last_ckpt_path, map_location=self.device)
# #                 self.model.load_state_dict(checkpoint['model_state_dict'])
# #             else: return {}
# #         else:
# #             # self.model.load_state_dict(torch.load(model_path, map_location=self.device))
# #             # This loads ONLY the model's weights and is the intended use for weights_only=True
# #             self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        
# #         logger.info(f"--- Final Evaluation on Test Set for {self.model_name} ---"); self.model.eval()
# #         all_preds, all_targets = [], []; start_time = time.time()
# #         with torch.no_grad():
# #             for x, t, y in tqdm(self.dataloaders['test'], desc="Final Evaluation", unit="batch"):
# #                 x, t = x.to(self.device), t.to(self.device)
# #                 with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp): output = self.model(x, t)
# #                 all_preds.extend(output.argmax(1).cpu().numpy()); all_targets.extend(y.cpu().numpy())
# #         inference_time = time.time() - start_time
        
# #         all_preds, all_targets = np.array(all_preds), np.array(all_targets)
# #         present_labels = np.unique(np.concatenate((all_targets, all_preds)))
# #         present_class_names = [CLASS_NAMES[i] for i in present_labels if i < len(CLASS_NAMES)]
        
# #         report_dict = classification_report(all_targets, all_preds, labels=present_labels, target_names=present_class_names, zero_division=0, output_dict=True)
# #         with open(self.experiment_dir / "classification_report.json", 'w') as f: json.dump(report_dict, f, indent=4)
# #         logger.info(f"Classification report saved to {self.experiment_dir / 'classification_report.json'}")
        
# #         plot_and_save_confusion_matrix(all_targets, all_preds, CLASS_NAMES, self.experiment_dir / 'confusion_matrix.png')
        
# #         p, r, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
# #         acc = 100. * (all_preds == all_targets).sum() / len(all_targets) if len(all_targets) > 0 else 0
        
# #         return {"Accuracy": acc, "Precision": p * 100, "Recall": r * 100, "F1-Score": f1 * 100, "InferenceTimePerSample": (inference_time / self.test_dataset_size) * 1000 if self.test_dataset_size > 0 else 0}

# # # --- 7. MAIN ORCHESTRATOR ---
# # def main():
# #     setup_directories(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     logger.info(f"===== Starting Comprehensive Ablation Study for '{CRYPTO_TYPE_TO_TRAIN}' on {device.type.upper()} =====")
# #     if not CONTINUE_TRAINING: logger.warning("CONTINUE_TRAINING=False. Checkpoints will be overwritten.")
        
# #     target_dataset_dir = DATASET_DIR / f"dataset_{CRYPTO_TYPE_TO_TRAIN}"
# #     if not target_dataset_dir.exists(): logger.error(f"FATAL: Dataset not found: {target_dataset_dir}"); sys.exit(1)
        
# #     MODEL_EPOCHS_CONFIG = {
# #         "KAN+ODE+RKHS": 10, "KAN+ODE": 10, "KAN-Only": 50, "LSTM+ODE": 10,
# #         "LSTM-Only": 50, "MLP+ODE": 10, "MLP-Only": 50, "Conv1D-Only": 50, "Conv1D+ODE": 10,
# #         "Conv2D-Only": 50, "Conv2D+ODE": 10, "MLP+RKHS": 10, "MLP+ODE+RKHS": 10, "KAN+RKHS": 10,
# #         "Conv1D+RKHS": 10, "Conv1D+ODE+RKHS": 10, "Conv2D+RKHS": 10, "Conv2D+ODE+RKHS": 10
# #     }
    
# #     ABLATION_CONFIGS = {
# #         # "MLP-Only":      {"encoder_type": "mlp",    "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "LSTM-Only":     {"encoder_type": "lstm",   "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         "KAN-Only":      {"encoder_type": "kan",    "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "Conv1D-Only":   {"encoder_type": "conv1d", "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "Conv2D-Only":   {"encoder_type": "conv2d", "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "MLP+ODE":       {"encoder_type": "mlp",    "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "LSTM+ODE":      {"encoder_type": "lstm",   "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "KAN+ODE":       {"encoder_type": "kan",    "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "Conv1D+ODE":    {"encoder_type": "conv1d", "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "Conv2D+ODE":    {"encoder_type": "conv2d", "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# #         # "MLP+RKHS":      {"encoder_type": "mlp",    "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "LSTM+RKHS":     {"encoder_type": "lstm",   "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "KAN+RKHS":      {"encoder_type": "kan",    "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "Conv1D+RKHS":   {"encoder_type": "conv1d", "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "Conv2D+RKHS":   {"encoder_type": "conv2d", "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "MLP+ODE+RKHS":  {"encoder_type": "mlp",    "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "LSTM+ODE+RKHS": {"encoder_type": "lstm",   "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "KAN+ODE+RKHS":  {"encoder_type": "kan",    "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # # LSTM Family
# #         # "Conv1D+ODE+RKHS":{"encoder_type": "conv1d", "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #         # "Conv2D+ODE+RKHS":{"encoder_type": "conv2d", "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# #     }
    
# #     all_results = []
# #     for model_name, config in ABLATION_CONFIGS.items():
# #         logger.info(f"\n--- Processing Experiment: {model_name} on {CRYPTO_TYPE_TO_TRAIN} ---")
# #         experiment_dir = RESULTS_DIR / CRYPTO_TYPE_TO_TRAIN / model_name.replace('+', '_')
# #         experiment_dir.mkdir(parents=True, exist_ok=True)
# #         epochs_for_this_run = MODEL_EPOCHS_CONFIG.get(model_name, 50)
        
# #         runner = None
# #         try:
# #             runner = ExperimentRunner(model_name, config, device, experiment_dir, epochs=epochs_for_this_run)
# #             metrics = runner.run()
# #             if metrics: metrics["Model"] = model_name; all_results.append(metrics)
# #         except (RuntimeError, NotImplementedError) as e:
# #             logger.error(f"Experiment '{model_name}' failed. Reason: {e}", exc_info=False); continue
# #         except Exception as e:
# #             logger.error(f"An unexpected error occurred in '{model_name}': {e}", exc_info=True); continue
# #         finally:
# #             if runner: del runner; runner = None
# #             gc.collect()
# #             if torch.cuda.is_available(): torch.cuda.empty_cache()
            
# #     if not all_results: logger.warning("No results were generated. Exiting."); return
# #     results_df = pd.DataFrame(all_results).set_index("Model")
# #     display_cols = ["Accuracy", "F1-Score", "Precision", "Recall", "TrainingTime", "InferenceTimePerSample"]
# #     results_df_to_save = results_df[[col for col in display_cols if col in results_df.columns]]
# #     results_df_to_save = results_df_to_save.sort_values(by="F1-Score", ascending=False)
    
# #     summary_path = RESULTS_DIR / CRYPTO_TYPE_TO_TRAIN / f"ablation_summary_{CRYPTO_TYPE_TO_TRAIN}.csv"
# #     results_df_to_save.to_csv(summary_path)
# #     logger.info(f"\n--- FINAL ABLATION STUDY RESULTS FOR '{CRYPTO_TYPE_TO_TRAIN}' ---")
# #     print("\n" + results_df_to_save.to_markdown() + "\n")
# #     logger.info(f"Study for '{CRYPTO_TYPE_TO_TRAIN}' completed successfully. Summary saved to {summary_path}")

# # if __name__ == "__main__":
# #     main()


















# # # # filename: 15.py (Comprehensive, Modular, and Professional Ablation Study Framework with Static Configs)

# # # import gc
# # # import logging
# # # import sys
# # # import time
# # # import json
# # # from pathlib import Path
# # # from typing import Dict, Any, Tuple, List

# # # import matplotlib.pyplot as plt
# # # import numpy as np
# # # import pandas as pd
# # # import seaborn as sns
# # # import torch
# # # import torch.nn as nn
# # # import torch.nn.functional as F
# # # from torch.utils.data import DataLoader, TensorDataset
# # # from torchdiffeq import odeint_adjoint as odeint
# # # from tqdm import tqdm

# # # from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
# # # from sklearn.utils.class_weight import compute_class_weight
# # # import torch.amp

# # # try:
# # #     from kan import KAN
# # # except ImportError:
# # #     print("FATAL: 'pykan' library not found. Please install it using: 'pip install pykan'")
# # #     sys.exit(1)

# # # # --- 1. CONFIGURATION ---
# # # CRYPTO_TYPE_TO_TRAIN: str = sys.argv[1] if len(sys.argv) > 1 else "Encrypted_Traffic"
# # # BATCH_SIZE: int = 128
# # # LEARNING_RATE: float = 1e-4
# # # SEQ_LENGTH: int = 20
# # # NUM_FEATURES: int = 2
# # # NUM_WORKERS: int = 2
# # # CONTINUE_TRAINING: bool = True

# # # # --- STATIC HYPERPARAMETERS (as requested) ---
# # # MODEL_HYPERPARAMS: Dict[str, Any] = {
# # #     # Encoder Dims
# # #     "MLP_HIDDEN_DIM": 64, "LSTM_HIDDEN_DIM": 64, "KAN_HIDDEN_DIM": 64,
# # #     "CONV1D_CHANNELS": [32, 64], "CONV1D_KERNEL": 3,
# # #     "CONV2D_CHANNELS": [16, 32], "CONV2D_KERNEL": 3, "CONV2D_OUTPUT_DIM": 64,
# # #     "LSTM_NUM_LAYERS": 2,
# # #     # KAN specific
# # #     "KAN_GRID_SIZE": 4, "KAN_SPLINE_ORDER": 3,
# # #     # RKHS Module
# # #     "RKHS_DIM": 128, "RKHS_SIGMA": 10.0,
# # #     # ODE Module
# # #     "ODE_HIDDEN_DIM": 64, "ODE_TOLERANCE": 1e-3, "ODE_METHOD": 'dopri5',
# # # }

# # # # --- CLASS & PATHS ---
# # # CLASS_LABELS: Dict[str, int] = {"voip": 0, "video": 1, "file_transfer": 2, "chat": 3, "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7}
# # # CLASS_NAMES: List[str] = [k for k, v in sorted(CLASS_LABELS.items(), key=lambda item: item[1])]
# # # OUTPUT_DIM: int = len(CLASS_LABELS)

# # # BASE_DIR: Path = Path(__file__).resolve().parent
# # # OUTPUT_DIR: Path = BASE_DIR / 'output_data'
# # # DATASET_DIR: Path = OUTPUT_DIR / 'final_dataset'
# # # RESULTS_DIR: Path = OUTPUT_DIR / 'ablation_results_comprehensive_16'
# # # CHECKPOINT_NAME: str = 'checkpoint.pth'

# # # # --- 2. UTILS ---
# # # # ... (All utility functions like setup_logger, plot_training_curves, etc., remain the same) ...
# # # def setup_logger() -> logging.Logger:
# # #     log = logging.getLogger(__name__); log.setLevel(logging.INFO)
# # #     if not log.handlers:
# # #         handler = logging.StreamHandler(sys.stdout); handler.setFormatter(logging.Formatter('[%(asctime)s - %(levelname)s] - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')); log.addHandler(handler)
# # #     return log
# # # logger: logging.Logger = setup_logger()
# # # def setup_directories(): logger.info("Setting up output directories..."); RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# # # def plot_training_curves(history: Dict[str, List[float]], save_path: Path):
# # #     if not history or not history.get('train_loss'): logger.warning(f"Skipping plot generation for {save_path.parent.name} due to empty history."); return
# # #     num_plots = sum(1 for key in ['val_loss', 'val_accuracy', 'lr'] if key in history and history[key])
# # #     fig, axes = plt.subplots(1, 1 + num_plots, figsize=(9 * (1 + num_plots), 7), squeeze=False); axes = axes.flatten()
# # #     epochs = range(1, len(history['train_loss']) + 1)
    
# # #     axes[0].plot(epochs, history['train_loss'], 'b-o', label='Training Loss'); axes[0].set_title('Training & Validation Loss', fontsize=14)
# # #     if 'val_loss' in history and history['val_loss']: axes[0].plot(epochs, history['val_loss'], 'g-s', label='Validation Loss')
# # #     axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
    
# # #     plot_idx = 1
# # #     if 'val_accuracy' in history and history['val_accuracy']: 
# # #         axes[plot_idx].plot(epochs, history['val_accuracy'], 'r-o', label='Validation Accuracy'); axes[plot_idx].set_title('Validation Accuracy', fontsize=14)
# # #         axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Accuracy (%)'); axes[plot_idx].legend(); axes[plot_idx].grid(True); plot_idx += 1
        
# # #     if 'lr' in history and history['lr']:
# # #         axes[plot_idx].plot(epochs, history['lr'], 'm-^', label='Learning Rate'); axes[plot_idx].set_yscale('log')
# # #         axes[plot_idx].set_title('Learning Rate Schedule', fontsize=14); axes[plot_idx].set_xlabel('Epoch'); axes[plot_idx].set_ylabel('Learning Rate'); axes[plot_idx].legend(); axes[plot_idx].grid(True)
        
# # #     fig.suptitle(f'Model Performance: {save_path.parent.name}', fontsize=18, weight='bold'); plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.savefig(save_path); plt.close(); logger.info(f"Training curves saved to {save_path}")

# # # def plot_and_save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], save_path: Path):
# # #     cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names))); plt.figure(figsize=(12, 10)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
# # #     plt.title('Confusion Matrix', fontsize=16, weight='bold'); plt.ylabel('Actual Label'); plt.xlabel('Predicted Label'); plt.tight_layout(); plt.savefig(save_path); plt.close(); logger.info(f"Confusion matrix saved to {save_path}")


# # # # --- 3. MODULAR MODEL COMPONENTS ---
# # # class ODEFunc(nn.Module):
# # #     def __init__(self, hidden_dim: int, config: Dict[str, Any]): super().__init__(); self.net = nn.Sequential(nn.Linear(hidden_dim, config['ODE_HIDDEN_DIM']), nn.Tanh(), nn.Linear(config['ODE_HIDDEN_DIM'], hidden_dim))
# # #     def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor: return self.net(x)

# # # class RandomFourierFeatures(nn.Module):
# # #     def __init__(self, input_dim: int, config: Dict[str, Any]):
# # #         super().__init__(); self.output_dim = config['RKHS_DIM']; sigma = config['RKHS_SIGMA']
# # #         w = torch.randn(input_dim, self.output_dim // 2) * sigma; b = torch.rand(self.output_dim // 2) * 2 * np.pi
# # #         self.register_buffer("w", w); self.register_buffer("b", b)
# # #     def forward(self, x: torch.Tensor) -> torch.Tensor:
# # #         x_proj = x @ self.w + self.b; return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1) * (2.0 / self.output_dim) ** 0.5

# # # class MLPEncoder(nn.Module):
# # #     def __init__(self, in_dim, config):
# # #         super().__init__(); self.output_dim = config['MLP_HIDDEN_DIM']
# # #         self.mlp = nn.Sequential(nn.Linear(in_dim, self.output_dim * 2), nn.ReLU(), nn.Linear(self.output_dim * 2, self.output_dim))
# # #     def forward(self, x): B, S, _ = x.shape; x = x.view(B * S, -1); x = self.mlp(x); return x.view(B, S, -1)

# # # class LSTMEncoder(nn.Module):
# # #     def __init__(self, in_dim, config):
# # #         super().__init__(); self.output_dim = config['LSTM_HIDDEN_DIM']
# # #         self.lstm = nn.LSTM(in_dim, self.output_dim, num_layers=config['LSTM_NUM_LAYERS'], batch_first=True, bidirectional=True)
# # #         self.fc = nn.Linear(self.output_dim * 2, self.output_dim)
# # #     def forward(self, x): return self.fc(self.lstm(x)[0])

# # # class KANEncoder(nn.Module):
# # #     def __init__(self, in_dim, config):
# # #         super().__init__(); self.output_dim = config['KAN_HIDDEN_DIM']
# # #         self.kan = KAN(width=[in_dim, self.output_dim * 2, self.output_dim], grid=config['KAN_GRID_SIZE'], k=config['KAN_SPLINE_ORDER'])
# # #     def forward(self, x): B, S, _ = x.shape; x = x.view(B * S, -1); x = self.kan(x); return x.view(B, S, -1)

# # # class Conv1DEncoder(nn.Module):
# # #     def __init__(self, in_dim, config):
# # #         super().__init__(); channels = config['CONV1D_CHANNELS']; kernel = config['CONV1D_KERNEL']; self.output_dim = channels[-1]
# # #         self.conv_layers = nn.ModuleList(); in_channels = in_dim
# # #         for out_channels in channels: self.conv_layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)); in_channels = out_channels
# # #     def forward(self, x):
# # #         x = x.permute(0, 2, 1);
# # #         for layer in self.conv_layers: x = F.relu(layer(x))
# # #         return x.permute(0, 2, 1)

# # # class Conv2DEncoder(nn.Module):
# # #     def __init__(self, in_dim, config):
# # #         super().__init__(); channels = config['CONV2D_CHANNELS']; kernel = config['CONV2D_KERNEL']; self.output_dim = config['CONV2D_OUTPUT_DIM']
# # #         self.conv_layers = nn.ModuleList(); in_channels = 1
# # #         for out_channels in channels: self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)); in_channels = out_channels
# # #         with torch.no_grad():
# # #             dummy_input = torch.randn(1, 1, SEQ_LENGTH, in_dim); dummy_output = self._forward_conv(dummy_input)
# # #             self.flattened_size = dummy_output.view(1, -1).size(1)
# # #         self.fc = nn.Linear(self.flattened_size, self.output_dim * SEQ_LENGTH)
# # #     def _forward_conv(self, x):
# # #         for layer in self.conv_layers: x = F.relu(F.max_pool2d(layer(x), 2))
# # #         return x
# # #     def forward(self, x):
# # #         B, S, F = x.shape; x = x.unsqueeze(1); x = self._forward_conv(x); x = x.view(B, -1); x = self.fc(x); return x.view(B, S, self.output_dim)

# # # # --- 4. THE ABLATION CLASSIFIER ---
# # # class AblationClassifier(nn.Module):
# # #     def __init__(self, output_dim: int, device: torch.device, **config: Any):
# # #         super().__init__(); self.config = config; self.device = device
        
# # #         current_feature_dim = NUM_FEATURES
# # #         self.rkhs_layer = None
# # #         if config.get('use_rkhs', False):
# # #             self.rkhs_layer = RandomFourierFeatures(NUM_FEATURES, config)
# # #             current_feature_dim = config['RKHS_DIM']
# # #             logger.info(f"RKHS layer enabled. Feature dimension is now {current_feature_dim}")

# # #         encoder_type = config.get('encoder_type')
# # #         encoder_map = {"mlp": MLPEncoder, "lstm": LSTMEncoder, "kan": KANEncoder, "conv1d": Conv1DEncoder, "conv2d": Conv2DEncoder}
# # #         if encoder_type not in encoder_map: raise ValueError(f"Unknown encoder_type: '{encoder_type}'")
# # #         self.encoder = encoder_map[encoder_type](current_feature_dim, config).to(device)
# # #         encoder_output_dim = self.encoder.output_dim

# # #         self.ode_func = None
# # #         if config.get('use_ode', False):
# # #             self.ode_func = ODEFunc(encoder_output_dim, config).to(device)
# # #             logger.info(f"ODE layer enabled with method: {config['ODE_METHOD']}")

# # #         classifier_input_dim = SEQ_LENGTH * encoder_output_dim
# # #         self.classifier_head = nn.Sequential(nn.Linear(classifier_input_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, output_dim)).to(device)

# # #     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
# # #         B, S, F = x.shape
# # #         if self.rkhs_layer:
# # #             x_flat = x.view(B * S, F); x = self.rkhs_layer(x_flat).view(B, S, -1)
        
# # #         encoded_sequence = self.encoder(x)
        
# # #         if self.ode_func:
# # #             initial_state = encoded_sequence[:, 0, :]; time_grid = t[0, :].to(self.device)
# # #             ode_output = odeint(self.ode_func, initial_state, time_grid, rtol=self.config['ODE_TOLERANCE'], atol=self.config['ODE_TOLERANCE'], method=self.config['ODE_METHOD'])
# # #             final_sequence = ode_output.permute(1, 0, 2)
# # #         else:
# # #             final_sequence = encoded_sequence
            
# # #         final_representation = final_sequence.contiguous().view(B, -1)
# # #         return self.classifier_head(final_representation)

# # # # --- 5. DATA HANDLING & EXPERIMENT RUNNER ---
# # # class DataHandler:
# # #     @staticmethod
# # #     def get_dataloaders(device: torch.device) -> Tuple[Dict[str, DataLoader], int]:
# # #         data_dir = DATASET_DIR / f"dataset_{CRYPTO_TYPE_TO_TRAIN}"; prefix = f"multiclass_{CRYPTO_TYPE_TO_TRAIN}_const_{SEQ_LENGTH}"
# # #         logger.info("Preparing Sequential DataLoaders..."); dataloaders, test_dataset_size = {}, 0
# # #         t_tensor_template = torch.linspace(0.0, 1.0, SEQ_LENGTH)
# # #         for split in ["train", "val", "test"]:
# # #             X_path, y_path = data_dir / f"{prefix}_X_{split}.npy", data_dir / f"{prefix}_y_{split}.npy"
# # #             if not X_path.exists() or not y_path.exists(): logger.warning(f"Data for '{split}' not found."); continue
# # #             X_raw, y_raw = np.load(X_path, allow_pickle=True), np.load(y_path, allow_pickle=True)
# # #             if len(X_raw) == 0: logger.warning(f"Data file for '{split}' is empty."); continue
            
# # #             sizes, ts = X_raw[:, 0, :], X_raw[:, 1, :]; MTU = 1500.0
# # #             norm_sizes = (sizes - MTU / 2) / MTU; iats = np.clip(np.diff(ts, axis=1, prepend=ts[:, 0:1]), 0, 1)
# # #             X_tensor = torch.tensor(np.stack([norm_sizes, iats], axis=2), dtype=torch.float32)
# # #             y_tensor = torch.tensor(y_raw, dtype=torch.long)
# # #             t_tensor = t_tensor_template.unsqueeze(0).repeat(len(X_tensor), 1)

# # #             dataset = TensorDataset(X_tensor, t_tensor, y_tensor)
# # #             dataloaders[split] = DataLoader(dataset, BATCH_SIZE, shuffle=(split == 'train'), pin_memory=(device.type == 'cuda'), num_workers=NUM_WORKERS, persistent_workers=(NUM_WORKERS > 0))
# # #             if split == 'test': test_dataset_size = len(dataset)
# # #             del X_raw, y_raw, X_tensor, y_tensor, t_tensor; gc.collect()
# # #         return dataloaders, test_dataset_size

# # # class ExperimentRunner:
# # #     def __init__(self, model_name: str, config: Dict[str, Any], device: torch.device, experiment_dir: Path, epochs: int):
# # #         self.model_name, self.config, self.device, self.experiment_dir, self.epochs = model_name, config, device, experiment_dir, epochs
# # #         self.dataloaders, self.test_dataset_size = DataHandler.get_dataloaders(self.device)
# # #         if 'train' not in self.dataloaders: raise RuntimeError("Training data could not be loaded.")
# # #         self.model = self._setup_model()
        
# # #         y_train_numpy = self.dataloaders['train'].dataset.tensors[2].numpy(); unique_classes = np.unique(y_train_numpy)
# # #         if len(unique_classes) > 1:
# # #             weights = compute_class_weight('balanced', classes=unique_classes, y=y_train_numpy)
# # #             class_weights = torch.ones(OUTPUT_DIM, dtype=torch.float)
# # #             for i, c in enumerate(unique_classes): class_weights[c] = weights[i]
# # #             self.loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
# # #             logger.info(f"Applied weighted loss. Weights: {{ {', '.join([f'{CLASS_NAMES[i]}: {w:.2f}' for i, w in enumerate(class_weights) if i in unique_classes])} }}")
# # #         else: self.loss_fn = nn.CrossEntropyLoss(); logger.warning("Only one class found. Using unweighted loss.")
        
# # #         self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
# # #         self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.2)
# # #         self.use_amp = (self.device.type == 'cuda') and (self.config.get('encoder_type') != 'kan')
# # #         self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
# # #         if not self.use_amp and self.config.get('encoder_type') == 'kan' and self.device.type == 'cuda':
# # #             logger.warning("Disabling AMP for KAN model to prevent slowdowns.")

# # #     def _setup_model(self) -> nn.Module:
# # #         logger.info(f"Setting up model: {self.model_name} with effective config: {self.config}")
# # #         model = AblationClassifier(OUTPUT_DIM, self.device, **self.config).to(self.device)
# # #         logger.info(f"Model '{self.model_name}' created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters.")
# # #         return model
    
# # #     def run(self) -> Dict[str, Any]:
# # #         history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}; best_val_accuracy = 0.0; start_epoch = 1
# # #         checkpoint_path = self.experiment_dir / CHECKPOINT_NAME
        
# # #         if CONTINUE_TRAINING and checkpoint_path.exists():
# # #             logger.info(f"Resuming from checkpoint: {checkpoint_path}")
# # #             try:
# # #                 checkpoint = torch.load(checkpoint_path, map_location=self.device)
# # #                 self.model.load_state_dict(checkpoint['model_state_dict']); self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# # #                 self.scheduler.load_state_dict(checkpoint['scheduler_state_dict']); saved_epoch = checkpoint['epoch']
# # #                 best_val_accuracy = checkpoint.get('best_val_accuracy', 0.0); history = checkpoint.get('history', history)
# # #                 if self.epochs <= saved_epoch:
# # #                     logger.info(f"Evaluation-only mode: Target epochs ({self.epochs}) <= saved epoch ({saved_epoch}).")
# # #                     plot_training_curves(history, self.experiment_dir / 'training_curves.png')
# # #                     return self._test_model(checkpoint_path)
# # #                 start_epoch = saved_epoch + 1; logger.info(f"Resumed from epoch {start_epoch}. Best val acc: {best_val_accuracy:.2f}%.")
# # #             except Exception as e:
# # #                 logger.error(f"Failed to load checkpoint: {e}. Starting fresh."); start_epoch = 1; best_val_accuracy = 0.0; history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
        
# # #         if self.epochs == 0:
# # #              if checkpoint_path.exists(): logger.info("Epochs set to 0. Running evaluation only."); return self._test_model(checkpoint_path)
# # #              else: logger.error("Epochs set to 0, but no checkpoint found. Skipping."); return {}

# # #         training_time = 0.0
# # #         if self.epochs >= start_epoch:
# # #             start_time = time.time()
# # #             for epoch in range(start_epoch, self.epochs + 1):
# # #                 train_loss = self._train_epoch(epoch); history['train_loss'].append(train_loss)
# # #                 current_lr = self.optimizer.param_groups[0]['lr']; history['lr'].append(current_lr)
# # #                 if 'val' in self.dataloaders and self.dataloaders['val']:
# # #                     val_loss, val_accuracy, summary_log = self._validate_epoch(epoch, train_loss)
# # #                     history['val_loss'].append(val_loss); history['val_accuracy'].append(val_accuracy)
# # #                     self.scheduler.step(val_loss)
# # #                     if val_accuracy > best_val_accuracy:
# # #                         best_val_accuracy = val_accuracy
# # #                         checkpoint = {'epoch': epoch, 'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict(), 'scheduler_state_dict': self.scheduler.state_dict(), 'best_val_accuracy': best_val_accuracy, 'history': history}
# # #                         torch.save(checkpoint, checkpoint_path); summary_log += " | New best checkpoint saved!"
# # #                 else: summary_log = f"Epoch {epoch:02d}/{self.epochs} Summary | Train Loss: {train_loss:.4f} | No validation set."
# # #                 summary_log += f" | LR: {current_lr:.1e}"; logger.info(summary_log)
# # #             training_time = time.time() - start_time
            
# # #         plot_training_curves(history, self.experiment_dir / 'training_curves.png')
# # #         if 'test' in self.dataloaders and self.dataloaders['test']:
# # #             final_results = self._test_model(checkpoint_path); final_results['TrainingTime'] = training_time; return final_results
# # #         return {'TrainingTime': training_time}
    
# # #     def _train_epoch(self, epoch: int) -> float:
# # #         self.model.train(); total_loss = 0.0
# # #         pbar = tqdm(self.dataloaders['train'], desc=f"Epoch {epoch:02d}/{self.epochs} [Train]", unit="batch")
# # #         for x, t, y in pbar:
# # #             x, t, y = x.to(self.device), t.to(self.device), y.to(self.device)
# # #             self.optimizer.zero_grad(set_to_none=True)
# # #             with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
# # #                 output = self.model(x, t); loss = self.loss_fn(output, y)
# # #             if self.use_amp:
# # #                 self.scaler.scale(loss).backward(); self.scaler.unscale_(self.optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0); self.scaler.step(self.optimizer); self.scaler.update()
# # #             else:
# # #                 loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0); self.optimizer.step()
# # #             total_loss += loss.item(); pbar.set_postfix(loss=f"{total_loss / (pbar.n + 1):.4f}")
# # #         return total_loss / len(pbar)
    
# # #     def _validate_epoch(self, epoch: int, train_loss: float) -> Tuple[float, float, str]:
# # #         self.model.eval(); total_val_loss, correct, total = 0, 0, 0
# # #         pbar = tqdm(self.dataloaders['val'], desc=f"Epoch {epoch:02d}/{self.epochs} [Val]", unit="batch", leave=False)
# # #         with torch.no_grad():
# # #             for x, t, y in pbar:
# # #                 x, t, y_true = x.to(self.device), t.to(self.device), y.to(self.device)
# # #                 with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
# # #                     output = self.model(x, t); loss = self.loss_fn(output, y_true)
# # #                 total_val_loss += loss.item(); correct += (output.argmax(1) == y_true).sum().item(); total += y_true.size(0)
# # #         avg_val_loss = total_val_loss / len(pbar) if len(pbar) > 0 else 0
# # #         accuracy = 100. * correct / total if total > 0 else 0
# # #         summary = f"Epoch {epoch:02d}/{self.epochs} Summary | Train Loss: {train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {accuracy:.2f}%"
# # #         return avg_val_loss, accuracy, summary
    
# # #     def _test_model(self, checkpoint_path: Path) -> Dict[str, Any]:
# # #         if not checkpoint_path.exists(): logger.error(f"Cannot evaluate. Checkpoint not found: {checkpoint_path}"); return {}
# # #         logger.info(f"--- Final Evaluation on Test Set for {self.model_name} ---")
# # #         checkpoint = torch.load(checkpoint_path, map_location=self.device)
# # #         self.model.load_state_dict(checkpoint['model_state_dict']); self.model.eval()
# # #         all_preds, all_targets = [], []; start_time = time.time()
# # #         with torch.no_grad():
# # #             for x, t, y in tqdm(self.dataloaders['test'], desc="Final Evaluation", unit="batch"):
# # #                 x, t = x.to(self.device), t.to(self.device)
# # #                 with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp): output = self.model(x, t)
# # #                 all_preds.extend(output.argmax(1).cpu().numpy()); all_targets.extend(y.cpu().numpy())
# # #         inference_time = time.time() - start_time
# # #         all_preds, all_targets = np.array(all_preds), np.array(all_targets); present_labels = np.unique(np.concatenate((all_targets, all_preds)))
# # #         present_class_names = [CLASS_NAMES[i] for i in present_labels if i < len(CLASS_NAMES)]
# # #         report_dict = classification_report(all_targets, all_preds, labels=present_labels, target_names=present_class_names, zero_division=0, output_dict=True)
# # #         report_path = self.experiment_dir / "classification_report.json";
# # #         with open(report_path, 'w') as f: json.dump(report_dict, f, indent=4)
# # #         logger.info(f"Classification report saved to {report_path}")
# # #         plot_and_save_confusion_matrix(all_targets, all_preds, CLASS_NAMES, self.experiment_dir / 'confusion_matrix.png')
# # #         p, r, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
# # #         acc = 100. * (all_preds == all_targets).sum() / len(all_targets) if len(all_targets) > 0 else 0
# # #         return {"Accuracy": acc, "Precision": p * 100, "Recall": r * 100, "F1-Score": f1 * 100, "InferenceTimePerSample": (inference_time / self.test_dataset_size) * 1000 if self.test_dataset_size > 0 else 0}

# # # # --- 7. MAIN ORCHESTRATOR ---
# # # def main():
# # #     setup_directories(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # #     logger.info(f"===== Starting Comprehensive Ablation Study for '{CRYPTO_TYPE_TO_TRAIN}' on {device.type.upper()} =====")
# # #     if not CONTINUE_TRAINING: logger.warning("CONTINUE_TRAINING=False. Checkpoints will be overwritten.")
        
# # #     target_dataset_dir = DATASET_DIR / f"dataset_{CRYPTO_TYPE_TO_TRAIN}"
# # #     if not target_dataset_dir.exists(): logger.error(f"FATAL: Dataset not found: {target_dataset_dir}"); sys.exit(1)
        
# # #     MODEL_EPOCHS_CONFIG = { "KAN+ODE+RKHS": 10, "KAN+ODE": 50, "KAN-Only": 50, "LSTM+ODE": 50, "LSTM-Only": 50, "MLP+ODE": 50, "MLP-Only": 50, "Conv1D-Only": 50, "Conv1D+ODE": 50, "Conv2D-Only": 50, "Conv2D+ODE": 50 }

# # #     ABLATION_CONFIGS = {
# # #         # MLP Family
# # #         "MLP-Only":      {"encoder_type": "mlp",    "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "MLP+ODE":       {"encoder_type": "mlp",    "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "MLP+RKHS":      {"encoder_type": "mlp",    "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         "MLP+ODE+RKHS":  {"encoder_type": "mlp",    "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         # LSTM Family
# # #         "LSTM-Only":     {"encoder_type": "lstm",   "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "LSTM+ODE":      {"encoder_type": "lstm",   "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "LSTM+RKHS":     {"encoder_type": "lstm",   "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         "LSTM+ODE+RKHS": {"encoder_type": "lstm",   "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         # KAN Family
# # #         "KAN-Only":      {"encoder_type": "kan",    "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "KAN+ODE":       {"encoder_type": "kan",    "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "KAN+RKHS":      {"encoder_type": "kan",    "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         "KAN+ODE+RKHS":  {"encoder_type": "kan",    "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         # Conv1D Family
# # #         "Conv1D-Only":   {"encoder_type": "conv1d", "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "Conv1D+ODE":    {"encoder_type": "conv1d", "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "Conv1D+RKHS":   {"encoder_type": "conv1d", "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         "Conv1D+ODE+RKHS":{"encoder_type": "conv1d", "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         # Conv2D Family
# # #         "Conv2D-Only":   {"encoder_type": "conv2d", "use_ode": False, "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "Conv2D+ODE":    {"encoder_type": "conv2d", "use_ode": True,  "use_rkhs": False, **MODEL_HYPERPARAMS},
# # #         "Conv2D+RKHS":   {"encoder_type": "conv2d", "use_ode": False, "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #         "Conv2D+ODE+RKHS":{"encoder_type": "conv2d", "use_ode": True,  "use_rkhs": True,  **MODEL_HYPERPARAMS},
# # #     }
    
# # #     all_results = []
# # #     for model_name, config in ABLATION_CONFIGS.items():
# # #         logger.info(f"\n--- Processing Experiment: {model_name} on {CRYPTO_TYPE_TO_TRAIN} ---")
# # #         experiment_dir = RESULTS_DIR / CRYPTO_TYPE_TO_TRAIN / model_name.replace('+', '_')
# # #         experiment_dir.mkdir(parents=True, exist_ok=True)
# # #         epochs_for_this_run = MODEL_EPOCHS_CONFIG.get(model_name, 50)
        
# # #         runner = None
# # #         try:
# # #             runner = ExperimentRunner(model_name, config, device, experiment_dir, epochs=epochs_for_this_run)
# # #             metrics = runner.run()
# # #             if metrics: metrics["Model"] = model_name; all_results.append(metrics)
# # #         except (RuntimeError, NotImplementedError) as e:
# # #             logger.error(f"Experiment '{model_name}' failed. Reason: {e}", exc_info=False); continue
# # #         except Exception as e:
# # #             logger.error(f"An unexpected error occurred in '{model_name}': {e}", exc_info=True); continue
# # #         finally:
# # #             if runner: del runner; runner = None
# # #             gc.collect()
# # #             if torch.cuda.is_available(): torch.cuda.empty_cache()
            
# # #     if not all_results: logger.warning("No results were generated. Exiting."); return
# # #     results_df = pd.DataFrame(all_results).set_index("Model")
# # #     display_cols = ["Accuracy", "F1-Score", "Precision", "Recall", "TrainingTime", "InferenceTimePerSample"]
# # #     results_df_to_save = results_df[[col for col in display_cols if col in results_df.columns]]
# # #     results_df_to_save = results_df_to_save.sort_values(by="F1-Score", ascending=False)
    
# # #     summary_path = RESULTS_DIR / CRYPTO_TYPE_TO_TRAIN / f"ablation_summary_{CRYPTO_TYPE_TO_TRAIN}.csv"
# # #     results_df_to_save.to_csv(summary_path)
# # #     logger.info(f"\n--- FINAL ABLATION STUDY RESULTS FOR '{CRYPTO_TYPE_TO_TRAIN}' ---")
# # #     print("\n" + results_df_to_save.to_markdown() + "\n")
# # #     logger.info(f"Study for '{CRYPTO_TYPE_TO_TRAIN}' completed successfully. Summary saved to {summary_path}")

# # # if __name__ == "__main__":
# # #     main()