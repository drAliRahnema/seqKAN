import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import time
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

# تلاش برای ایمپورت کردن کتابخانه‌های مورد نیاز
try:
    from efficient_kan import KAN
except ImportError:
    print("FATAL: 'torch-efficient-kan' library not found.")
    print("Please install it using: pip install torch-efficient-kan")
    exit(1)

# =================================================================================
# 1. CONFIGURATION
# =================================================================================
class Config:
    """Class to hold all hyperparameters and settings."""
    TICKER: str = 'TSLA'
    SEQ_LENGTH: int = 30
    SAMPLES_TO_USE: int = 2000
    BATCH_SIZE: int = 32
    EPOCHS: int = 25
    LEARNING_RATE: float = 1e-3
    DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =================================================================================
# 2. DATA UTILITIES
# =================================================================================
def load_stock_data_from_csv(ticker_symbol: str) -> np.ndarray:
    """
    Loads historical stock price data from a local CSV file.
    """
    csv_path = Path(f"./{ticker_symbol}.csv")
    print(f"Loading historical data for {ticker_symbol} from {csv_path}...")
    if not csv_path.exists():
        print(f"FATAL ERROR: {csv_path} not found.")
        print(f"Please download the CSV file for {ticker_symbol} from Yahoo Finance")
        print("and place it in the same directory as this script.")
        exit(1)
        
    data = pd.read_csv(csv_path)
    data.dropna(subset=['Close'], inplace=True)
    close_prices = data['Close'].values.astype(float)
    print(f"Data loaded successfully. Number of closing prices: {len(close_prices)}")
    return close_prices

def create_sequences(data: np.ndarray, seq_length: int) -> (np.ndarray, np.ndarray):
    """Converts a time series into input sequences and corresponding outputs."""
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# =================================================================================
# 3. MODEL DEFINITIONS
# =================================================================================
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, num_layers=2, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

class KANRegressor(nn.Module):
    def __init__(self, seq_len, features_in, output_size=1):
        super().__init__()
        input_dim = seq_len * features_in
        self.kan = KAN([input_dim, 128, 64, output_size])

    def forward(self, x):
        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)
        return self.kan(x_flat)

# =================================================================================
# 4. TRAINER CLASS
# =================================================================================
class StockPredictorTrainer:
    def __init__(self, model: nn.Module, model_name: str, config: Config):
        self.model = model.to(config.DEVICE)
        self.model_name = model_name
        self.config = config
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    def train_and_evaluate(self, train_loader: DataLoader, test_loader: DataLoader, scaler: MinMaxScaler) -> (float, float):
        print("\n" + "="*50)
        print(f"  Training {self.model_name} Model on {self.config.DEVICE.type.upper()}  ")
        print("="*50)
        
        start_time = time.time()
        for epoch in range(1, self.config.EPOCHS + 1):
            self.model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.config.DEVICE), y_batch.to(self.config.DEVICE)
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()
            
            # Evaluation on test data each epoch
            self.model.eval()
            test_loss = 0
            with torch.no_grad():
                for X_test_batch, y_test_batch in test_loader:
                    X_test_batch, y_test_batch = X_test_batch.to(self.config.DEVICE), y_test_batch.to(self.config.DEVICE)
                    outputs = self.model(X_test_batch)
                    test_loss += self.criterion(outputs, y_test_batch).item()
            
            avg_test_loss = test_loss / len(test_loader)
            # Inverse transform the loss to get a meaningful RMSE in dollars
            # We need to reshape the loss to be 2D for the scaler
            rmse = np.sqrt(scaler.inverse_transform([[avg_test_loss]])[0, 0])
            print(f"Epoch [{epoch}/{self.config.EPOCHS}], Test Loss (MSE): {avg_test_loss:.6f}, Test RMSE (approx $): {rmse:.2f}")
            
        end_time = time.time()
        duration = end_time - start_time
        print(f"Training for {self.model_name} finished in {duration:.2f} seconds.")
        return rmse, duration

# =================================================================================
# 5. MAIN EXECUTION
# =================================================================================
def main():
    """Main script to run the stock prediction experiment."""
    cfg = Config()

    # -- 1. Load and Preprocess Data --
    prices = load_stock_data_from_csv(cfg.TICKER)
    if len(prices) > cfg.SAMPLES_TO_USE:
        prices = prices[-cfg.SAMPLES_TO_USE:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices.reshape(-1, 1))
    
    X, y = create_sequences(scaled_prices, cfg.SEQ_LENGTH)
    
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=cfg.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=cfg.BATCH_SIZE, shuffle=False)
    
    print(f"Data processed. Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # -- 2. Train and Evaluate LSTM Model --
    lstm_model = LSTMRegressor(input_size=1, hidden_size=64)
    lstm_trainer = StockPredictorTrainer(lstm_model, "LSTM", cfg)
    lstm_rmse, lstm_time = lstm_trainer.train_and_evaluate(train_loader, test_loader, scaler)
    
    # -- 3. Train and Evaluate KAN Model --
    kan_model = KANRegressor(seq_len=cfg.SEQ_LENGTH, features_in=1)
    kan_trainer = StockPredictorTrainer(kan_model, "KAN", cfg)
    kan_rmse, kan_time = kan_trainer.train_and_evaluate(train_loader, test_loader, scaler)
    
    # -- 4. Final Comparison --
    print("\n" + "="*50)
    print("  Stock Prediction Test Results  ")
    print("="*50)
    print(f"LSTM Final Test RMSE: ${lstm_rmse:.2f} | Training Time: {lstm_time:.2f}s")
    print(f"KAN  Final Test RMSE: ${kan_rmse:.2f} | Training Time: {kan_time:.2f}s")

    if kan_rmse <= lstm_rmse:
        print("\nConclusion: KAN model showed better or comparable prediction accuracy (lower RMSE).")
    else:
        print("\nConclusion: LSTM model showed better accuracy in this test.")
        
    if kan_time < lstm_time:
         print("KAN model was faster to train.")
    else:
         print("LSTM model was faster to train.")

if __name__ == '__main__':
    main()










# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import numpy as np
# import time
# import pandas as pd
# from sklearn.preprocessing import MinMaxScaler

# # تلاش برای ایمپورت کردن کتابخانه‌های مورد نیاز
# try:
#     from efficient_kan import KAN
# except ImportError:
#     print("FATAL: 'torch-efficient-kan' library not found.")
#     print("Please install it using: pip install torch-efficient-kan")
#     exit(1)

# try:
#     import yfinance as yf
# except ImportError:
#     print("FATAL: 'yfinance' library not found.")
#     print("Please install it using: pip install yfinance")
#     exit(1)

# # =================================================================================
# # 1. تنظیمات و دانلود داده
# # =================================================================================
# # هایپرپارامترها
# TICKER = 'TSLA'       # نماد سهم (مثلاً تسلا)
# SEQ_LENGTH = 30       # استفاده از 30 روز گذشته برای پیش‌بینی
# NUM_SAMPLES_TO_USE = 1500 # تعداد نمونه‌ها برای آموزش و تست
# BATCH_SIZE = 32
# EPOCHS = 20
# LEARNING_RATE = 1e-3
# DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# def download_stock_data(ticker, num_samples):
#     """دانلود داده‌های تاریخی قیمت سهام"""
#     print(f"Downloading historical data for {ticker}...")
#     stock = yf.Ticker(ticker)
#     # دانلود داده‌های ۵ سال گذشته برای اطمینان از وجود نمونه کافی
#     data = stock.history(period="5y")
#     if data.empty:
#         raise ValueError(f"Could not download data for {ticker}. Check the ticker symbol.")
    
#     # ما فقط به قیمت پایانی (Close) نیاز داریم
#     close_prices = data['Close'].values.astype(float)
    
#     # محدود کردن به تعداد نمونه‌های مورد نظر
#     if len(close_prices) > num_samples:
#         close_prices = close_prices[-num_samples:]
    
#     print(f"Data downloaded. Number of closing prices: {len(close_prices)}")
#     return close_prices

# def create_sequences(data, seq_length):
#     """تبدیل داده‌های سری زمانی به دنباله‌های ورودی و خروجی"""
#     xs, ys = [], []
#     for i in range(len(data) - seq_length):
#         x = data[i:(i + seq_length)]
#         y = data[i + seq_length]
#         xs.append(x)
#         ys.append(y)
#     return np.array(xs), np.array(ys)

# # =================================================================================
# # 2. تعریف مدل‌ها (مشابه قبل، اما برای رگرسیون)
# # =================================================================================
# class LSTMRegressor(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size=1):
#         super().__init__()
#         self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, num_layers=2, dropout=0.2)
#         self.fc = nn.Linear(hidden_size, output_size)

#     def forward(self, x):
#         _, (h_n, _) = self.lstm(x)
#         out = self.fc(h_n[-1])
#         return out

# class KANRegressor(nn.Module):
#     def __init__(self, seq_len, features_in, output_size=1):
#         super().__init__()
#         input_dim = seq_len * features_in
#         # یک معماری قوی‌تر برای این مسئله پیچیده‌تر
#         self.kan = KAN([input_dim, 128, 64, output_size])

#     def forward(self, x):
#         batch_size = x.size(0)
#         x_flat = x.view(batch_size, -1)
#         out = self.kan(x_flat)
#         return out

# # =================================================================================
# # 3. حلقه آموزش (برای مسئله رگرسیون)
# # =================================================================================
# def train_model(model, train_loader, test_loader, model_name, scaler):
#     """تابعی برای آموزش و ارزیابی یک مدل رگرسیون"""
#     print("\n" + "="*50)
#     print(f"  Training {model_name} Model on {DEVICE.type.upper()}  ")
#     print("="*50)
    
#     model.to(DEVICE)
#     criterion = nn.MSELoss() # تابع خطا برای رگرسیون
#     optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
#     start_time = time.time()
#     for epoch in range(1, EPOCHS + 1):
#         model.train()
#         for X_batch, y_batch in train_loader:
#             X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
#             optimizer.zero_grad()
#             outputs = model(X_batch)
#             loss = criterion(outputs, y_batch)
#             loss.backward()
#             optimizer.step()
        
#         # ارزیابی روی داده‌های تست در هر اپک
#         model.eval()
#         test_loss = 0
#         with torch.no_grad():
#             for X_test_batch, y_test_batch in test_loader:
#                 X_test_batch, y_test_batch = X_test_batch.to(DEVICE), y_test_batch.to(DEVICE)
#                 outputs = model(X_test_batch)
#                 test_loss += criterion(outputs, y_test_batch).item()
        
#         avg_test_loss = test_loss / len(test_loader)
#         # برای معنادار شدن، loss را به مقیاس واقعی قیمت برمی‌گردانیم (RMSE)
#         rmse = np.sqrt(scaler.inverse_transform([[avg_test_loss]])[0,0])
#         print(f"Epoch [{epoch}/{EPOCHS}], Test Loss (MSE): {avg_test_loss:.6f}, Test RMSE (approx $): {rmse:.2f}")
        
#     end_time = time.time()
#     duration = end_time - start_time
#     print(f"Training for {model_name} finished in {duration:.2f} seconds.")
#     return rmse, duration

# # =================================================================================
# # 4. اجرای اصلی
# # =================================================================================
# if __name__ == '__main__':
#     # -- ۱. دریافت و پیش‌پردازش داده --
#     prices = download_stock_data(TICKER, NUM_SAMPLES_TO_USE)
    
#     # نرمال‌سازی داده‌ها بین 0 و 1
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     scaled_prices = scaler.fit_transform(prices.reshape(-1, 1))
    
#     # ساخت دنباله‌ها
#     X, y = create_sequences(scaled_prices, SEQ_LENGTH)
    
#     # تبدیل به تنسور PyTorch
#     X = torch.tensor(X, dtype=torch.float32)
#     y = torch.tensor(y, dtype=torch.float32)

#     # تقسیم داده به مجموعه‌های آموزشی و تست
#     train_size = int(len(X) * 0.8)
#     X_train, X_test = X[:train_size], X[train_size:]
#     y_train, y_test = y[:train_size], y[train_size:]

#     train_dataset = TensorDataset(X_train, y_train)
#     test_dataset = TensorDataset(X_test, y_test)

#     train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
#     print(f"Data processed. Train samples: {len(X_train)}, Test samples: {len(X_test)}")

#     # -- ۲. آموزش و ارزیابی مدل‌ها --
#     # آزمایش مدل LSTM
#     lstm_model = LSTMRegressor(input_size=1, hidden_size=64)
#     lstm_rmse, lstm_time = train_model(lstm_model, train_loader, test_loader, "LSTM", scaler)
    
#     # آزمایش مدل KAN
#     kan_model = KANRegressor(seq_len=SEQ_LENGTH, features_in=1)
#     kan_rmse, kan_time = train_model(kan_model, train_loader, test_loader, "KAN", scaler)
    
#     # -- ۳. چاپ نتایج نهایی --
#     print("\n" + "="*50)
#     print("  Stock Prediction Test Results  ")
#     print("="*50)
#     print(f"LSTM Final Test RMSE: ${lstm_rmse:.2f} | Training Time: {lstm_time:.2f}s")
#     print(f"KAN  Final Test RMSE: ${kan_rmse:.2f} | Training Time: {kan_time:.2f}s")

#     if kan_rmse <= lstm_rmse:
#         print("\nConclusion: KAN model showed better or comparable prediction accuracy (lower RMSE).")
#     else:
#         print("\nConclusion: LSTM model showed better accuracy in this test.")
        
#     if kan_time < lstm_time:
#          print("KAN model was faster to train.")
#     else:
#          print("LSTM model was faster to train.")











# # # import torch
# # # import torch.nn as nn
# # # import torch.optim as optim
# # # from torch.utils.data import TensorDataset, DataLoader
# # # import numpy as np
# # # import time

# # # try:
# # #     from efficient_kan import KAN
# # # except ImportError:
# # #     print("FATAL: 'torch-efficient-kan' library not found.")
# # #     print("Please install it using: pip install torch-efficient-kan")
# # #     exit(1)

# # # # =================================================================================
# # # # 1. تنظیمات و ساخت دیتاست
# # # # =================================================================================
# # # SEQ_LENGTH = 50
# # # NUM_FEATURES = 1
# # # NUM_SAMPLES = 2000
# # # BATCH_SIZE = 64
# # # EPOCHS = 10
# # # LEARNING_RATE = 1e-3
# # # DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # # def create_sine_cosine_dataset():
# # #     t = torch.linspace(0, 4 * np.pi, SEQ_LENGTH)
# # #     X, y = [], []
# # #     for _ in range(NUM_SAMPLES // 2):
# # #         sine_wave = torch.sin(t + np.random.uniform(-0.1, 0.1)) + torch.randn(SEQ_LENGTH) * 0.05
# # #         X.append(sine_wave.unsqueeze(1))
# # #         y.append(0)
# # #         cosine_wave = torch.cos(t + np.random.uniform(-0.1, 0.1)) + torch.randn(SEQ_LENGTH) * 0.05
# # #         X.append(cosine_wave.unsqueeze(1))
# # #         y.append(1)
# # #     X = torch.stack(X)
# # #     y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
# # #     dataset = TensorDataset(X, y)
# # #     loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
# # #     return loader

# # # # =================================================================================
# # # # 2. تعریف مدل‌ها
# # # # =================================================================================
# # # class LSTMClassifier(nn.Module):
# # #     def __init__(self, input_size, hidden_size, output_size):
# # #         super().__init__()
# # #         self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, num_layers=2, dropout=0.2)
# # #         self.fc = nn.Linear(hidden_size, output_size)
# # #     def forward(self, x):
# # #         _, (h_n, _) = self.lstm(x)
# # #         out = self.fc(h_n[-1])
# # #         return out

# # # class KANClassifier(nn.Module):
# # #     def __init__(self, seq_len, features_in, output_size):
# # #         super().__init__()
# # #         input_dim = seq_len * features_in
# # #         self.kan = KAN([input_dim, 64, output_size])
# # #     def forward(self, x):
# # #         batch_size = x.size(0)
# # #         x_flat = x.view(batch_size, -1)
# # #         out = self.kan(x_flat)
# # #         return out

# # # # =================================================================================
# # # # 3. حلقه آموزش
# # # # =================================================================================
# # # def train_model(model, loader, model_name):
# # #     """تابعی برای آموزش و ارزیابی یک مدل مشخص"""
# # #     print("\n" + "="*50)
# # #     # اصلاح در این خط اعمال شده است
# # #     print(f"  Training {model_name} Model on {DEVICE.type.upper()}  ")
# # #     print("="*50)
    
# # #     model.to(DEVICE)
# # #     criterion = nn.BCEWithLogitsLoss()
# # #     optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
# # #     start_time = time.time()
# # #     for epoch in range(1, EPOCHS + 1):
# # #         total_loss, correct, total = 0, 0, 0
# # #         for X_batch, y_batch in loader:
# # #             X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
# # #             optimizer.zero_grad()
# # #             outputs = model(X_batch)
# # #             loss = criterion(outputs, y_batch)
# # #             loss.backward()
# # #             optimizer.step()
            
# # #             total_loss += loss.item()
# # #             predicted = torch.sigmoid(outputs) > 0.5
# # #             total += y_batch.size(0)
# # #             correct += (predicted == y_batch).sum().item()
            
# # #         avg_loss = total_loss / len(loader)
# # #         accuracy = 100 * correct / total
        
# # #         print(f"Epoch [{epoch}/{EPOCHS}], Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        
# # #     end_time = time.time()
# # #     duration = end_time - start_time
# # #     print(f"Training for {model_name} finished in {duration:.2f} seconds.")
# # #     return accuracy, duration

# # # # =================================================================================
# # # # 4. اجرای اصلی
# # # # =================================================================================
# # # if __name__ == '__main__':
# # #     data_loader = create_sine_cosine_dataset()
# # #     lstm_model = LSTMClassifier(input_size=NUM_FEATURES, hidden_size=64, output_size=1)
# # #     lstm_accuracy, lstm_time = train_model(lstm_model, data_loader, "LSTM")
    
# # #     kan_model = KANClassifier(seq_len=SEQ_LENGTH, features_in=NUM_FEATURES, output_size=1)
# # #     kan_accuracy, kan_time = train_model(kan_model, data_loader, "KAN")
    
# # #     print("\n" + "="*50)
# # #     print("  Feasibility Test Results  ")
# # #     print("="*50)
# # #     print(f"LSTM Final Accuracy: {lstm_accuracy:.2f}% | Training Time: {lstm_time:.2f}s")
# # #     print(f"KAN  Final Accuracy: {kan_accuracy:.2f}% | Training Time: {kan_time:.2f}s")

# # #     if kan_accuracy >= lstm_accuracy:
# # #         print("\nConclusion: KAN model showed better or comparable accuracy.")
# # #     else:
# # #         print("\nConclusion: LSTM model showed better accuracy in this test.")
        
# # #     if kan_time < lstm_time:
# # #          print("KAN model was faster to train.")
# # #     else:
# # #          print("LSTM model was faster to train.")










# # # # # main_mnist_single_file.py
# # # # import torch
# # # # import torch.nn as nn
# # # # import torch.optim as optim
# # # # import torchvision
# # # # import torchvision.transforms as transforms
# # # # from torch.utils.data import DataLoader
# # # # from tqdm import tqdm
# # # # import matplotlib.pyplot as plt
# # # # from pathlib import Path
# # # # from typing import List, Dict

# # # # # تلاش برای ایمپورت کردن کتابخانه مورد نیاز
# # # # try:
# # # #     from efficient_kan import KAN, KANLinear
# # # # except ImportError:
# # # #     print("FATAL: 'torch-efficient-kan' library not found.")
# # # #     print("Please install it using: pip install torch-efficient-kan")
# # # #     exit(1)

# # # # # =================================================================================
# # # # # 1. CONFIGURATION
# # # # # =================================================================================
# # # # class Config:
# # # #     """Class to hold all hyperparameters and settings."""
# # # #     # -- General Settings --
# # # #     DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # #     OUTPUT_DIR: Path = Path("./kan_mnist_plots")
# # # #     SEED: int = 42

# # # #     # -- Dataset Settings --
# # # #     DATA_ROOT: str = "./data"
# # # #     BATCH_SIZE: int = 128

# # # #     # -- Model Architecture --
# # # #     INPUT_DIM: int = 28 * 28
# # # #     MODEL_ARCHITECTURE: List[int] = [INPUT_DIM, 64, 10]
# # # #     GRID_SIZE: int = 5
# # # #     SPLINE_ORDER: int = 3

# # # #     # -- Training Settings --
# # # #     EPOCHS: int = 5
# # # #     LEARNING_RATE: float = 1e-3
# # # #     WEIGHT_DECAY: float = 1e-4
# # # #     SCHEDULER_GAMMA: float = 0.8

# # # # # =================================================================================
# # # # # 2. DATASET UTILITY
# # # # # =================================================================================
# # # # def get_dataloaders(root_path: str, batch_size: int) -> (DataLoader, DataLoader):
# # # #     """Loads the MNIST dataset and prepares DataLoaders."""
# # # #     print("Loading MNIST dataset...")
# # # #     transform = transforms.Compose([
# # # #         transforms.ToTensor(),
# # # #         transforms.Normalize((0.5,), (0.5,))
# # # #     ])
    
# # # #     trainset = torchvision.datasets.MNIST(
# # # #         root=root_path, train=True, download=True, transform=transform
# # # #     )
# # # #     testset = torchvision.datasets.MNIST(
# # # #         root=root_path, train=False, download=True, transform=transform
# # # #     )
    
# # # #     trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
# # # #     testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
# # # #     print("Dataset loaded successfully.")
# # # #     return trainloader, testloader

# # # # # =================================================================================
# # # # # 3. MODEL DEFINITION
# # # # # =================================================================================
# # # # def get_kan_model(config: Config) -> KAN:
# # # #     """Builds the KAN model based on the specified architecture."""
# # # #     # در نسخه‌های جدیدتر efficient-kan، آرگومان layers_hidden به width تغییر کرده است.
# # # #     # برای سازگاری، هر دو را امتحان می‌کنیم.
# # # #     try:
# # # #         model = KAN(
# # # #             width=config.MODEL_ARCHITECTURE,
# # # #             grid=config.GRID_SIZE,
# # # #             k=config.SPLINE_ORDER
# # # #         )
# # # #     except TypeError:
# # # #         model = KAN(
# # # #             layers_hidden=config.MODEL_ARCHITECTURE,
# # # #             grid_size=config.GRID_SIZE,
# # # #             spline_order=config.SPLINE_ORDER
# # # #         )

# # # #     print("KAN model built successfully:")
# # # #     print(model)
# # # #     return model

# # # # # =================================================================================
# # # # # 4. TRAINER CLASS
# # # # # =================================================================================
# # # # class KANTrainer:
# # # #     """A class to handle the training and evaluation loop."""
# # # #     def __init__(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader, config: Config):
# # # #         self.model = model.to(config.DEVICE)
# # # #         self.train_loader = train_loader
# # # #         self.test_loader = test_loader
# # # #         self.config = config
        
# # # #         self.criterion = nn.CrossEntropyLoss()
# # # #         self.optimizer = optim.AdamW(
# # # #             self.model.parameters(), 
# # # #             lr=config.LEARNING_RATE, 
# # # #             weight_decay=config.WEIGHT_DECAY
# # # #         )
# # # #         self.scheduler = optim.lr_scheduler.ExponentialLR(
# # # #             self.optimizer, 
# # # #             gamma=config.SCHEDULER_GAMMA
# # # #         )
        
# # # #         self.train_losses = []
# # # #         self.test_losses = []
# # # #         self.test_accuracies = []

# # # #     def _train_epoch(self, epoch_num: int):
# # # #         self.model.train()
# # # #         total_loss = 0
# # # #         pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_num}/{self.config.EPOCHS} [Train]")
        
# # # #         for images, labels in pbar:
# # # #             images = images.view(-1, self.config.INPUT_DIM).to(self.config.DEVICE)
# # # #             labels = labels.to(self.config.DEVICE)
            
# # # #             self.optimizer.zero_grad()
# # # #             output = self.model(images)
# # # #             loss = self.criterion(output, labels)
# # # #             loss.backward()
# # # #             self.optimizer.step()
            
# # # #             accuracy = (output.argmax(dim=1) == labels).float().mean()
# # # #             total_loss += loss.item()
            
# # # #             pbar.set_postfix(
# # # #                 loss=f"{loss.item():.4f}", 
# # # #                 accuracy=f"{accuracy.item():.4f}", 
# # # #                 lr=f"{self.optimizer.param_groups[0]['lr']:.1e}"
# # # #             )
# # # #         self.train_losses.append(total_loss / len(self.train_loader))

# # # #     def _test_epoch(self, epoch_num: int) -> float:
# # # #         self.model.eval()
# # # #         total_loss = 0
# # # #         correct = 0
# # # #         total = 0
        
# # # #         with torch.no_grad():
# # # #             for images, labels in self.test_loader:
# # # #                 images = images.view(-1, self.config.INPUT_DIM).to(self.config.DEVICE)
# # # #                 labels = labels.to(self.config.DEVICE)
                
# # # #                 output = self.model(images)
# # # #                 loss = self.criterion(output, labels)
                
# # # #                 total_loss += loss.item()
# # # #                 predicted = output.argmax(dim=1)
# # # #                 total += labels.size(0)
# # # #                 correct += (predicted == labels).sum().item()

# # # #         avg_loss = total_loss / len(self.test_loader)
# # # #         avg_accuracy = 100 * correct / total
        
# # # #         self.test_losses.append(avg_loss)
# # # #         self.test_accuracies.append(avg_accuracy)
        
# # # #         print(f"Epoch {epoch_num} Summary -> Test Loss: {avg_loss:.4f}, Test Accuracy: {avg_accuracy:.2f}%")
# # # #         return avg_accuracy

# # # #     def run_training(self):
# # # #         print("\n--- Starting Full Training and Evaluation ---")
# # # #         best_accuracy = 0.0
# # # #         for epoch in range(1, self.config.EPOCHS + 1):
# # # #             self._train_epoch(epoch)
# # # #             accuracy = self._test_epoch(epoch)
# # # #             self.scheduler.step()
            
# # # #             if accuracy > best_accuracy:
# # # #                 best_accuracy = accuracy
# # # #                 print(f"✨ New best accuracy: {best_accuracy:.2f}%.")
        
# # # #         print(f"\nTraining complete. Best Test Accuracy: {best_accuracy:.2f}%")

# # # #     def plot_training_curves(self):
# # # #         print("\n--- Plotting Training Curves ---")
# # # #         fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
# # # #         ax1.plot(self.train_losses, label='Train Loss')
# # # #         ax1.plot(self.test_losses, label='Test Loss')
# # # #         ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Loss vs. Epochs')
# # # #         ax1.legend(); ax1.grid(True)
# # # #         ax2.plot(self.test_accuracies, label='Test Accuracy', color='green')
# # # #         ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)'); ax2.set_title('Test Accuracy vs. Epochs')
# # # #         ax2.legend(); ax2.grid(True)
# # # #         fig.tight_layout()
# # # #         path = self.config.OUTPUT_DIR / "training_curves_mnist.png"
# # # #         plt.savefig(path)
# # # #         print(f"Training curves saved to {path}")
# # # #         plt.show()

# # # #     def plot_feature_importance(self):
# # # #         print("\n--- Plotting Feature Importance ---")
# # # #         self.model.eval()
        
# # # #         # دسترسی به لایه‌ها و وزن‌ها
# # # #         # لایه اول: [784, 64], لایه دوم: [64, 10]
# # # #         layer1_mag = torch.abs(self.model.layers[0].base_weight) + torch.mean(torch.abs(self.model.layers[0].spline_weight), dim=2)
# # # #         layer2_mag = torch.abs(self.model.layers[1].base_weight) + torch.mean(torch.abs(self.model.layers[1].spline_weight), dim=2)

# # # #         # محاسبه اهمیت کلی هر پیکسل (784) با ضرب ماتریسی و گرفتن میانگین روی کلاس‌های خروجی (10)
# # # #         # (10, 64) @ (64, 784) -> (10, 784)
# # # #         feature_importance = torch.matmul(layer2_mag, layer1_mag).mean(dim=0)
        
# # # #         fig, ax = plt.subplots(1, 1, figsize=(6, 6))
# # # #         importance_map = feature_importance.view(28, 28).cpu().detach().numpy()
# # # #         im = ax.imshow(importance_map, cmap='hot')
# # # #         ax.set_title("Overall Pixel Importance Map")
# # # #         ax.axis('off')
# # # #         fig.colorbar(im)
        
# # # #         path = self.config.OUTPUT_DIR / "feature_importance_map.png"
# # # #         plt.savefig(path)
# # # #         print(f"Feature importance map saved to {path}")
# # # #         plt.show()

# # # # # =================================================================================
# # # # # 5. MAIN EXECUTION
# # # # # =================================================================================
# # # # def main():
# # # #     """Main script to run the KAN MNIST experiment."""
# # # #     # -- Setup --
# # # #     cfg = Config()
# # # #     torch.manual_seed(cfg.SEED)
# # # #     cfg.OUTPUT_DIR.mkdir(exist_ok=True)
# # # #     print(f"Using device: {cfg.DEVICE}")
    
# # # #     # -- Data --
# # # #     train_loader, test_loader = get_dataloaders(
# # # #         root_path=cfg.DATA_ROOT, 
# # # #         batch_size=cfg.BATCH_SIZE
# # # #     )
    
# # # #     # -- Model --
# # # #     model = get_kan_model(cfg)
    
# # # #     # -- Training & Evaluation --
# # # #     trainer = KANTrainer(model, train_loader, test_loader, cfg)
# # # #     trainer.run_training()
    
# # # #     # -- Visualization & Interpretation --
# # # #     trainer.plot_training_curves()
# # # #     trainer.plot_feature_importance()
    
# # # #     print("\n--- MNIST Experiment Complete ---")

# # # # if __name__ == '__main__':
# # # #     main()






# # # # # # main_singularity.py
# # # # # import torch
# # # # # import torch.nn as nn
# # # # # import torch.optim as optim
# # # # # import numpy as np
# # # # # import matplotlib.pyplot as plt
# # # # # from tqdm import tqdm
# # # # # from pathlib import Path
# # # # # import sympy
# # # # # from typing import Dict, List, Any

# # # # # # --- 1. کتابخانه‌ها و تنظیمات ---
# # # # # try:
# # # # #     from efficient_kan import KANLinear
# # # # # except ImportError:
# # # # #     print("FATAL: 'torch-efficient-kan' library not found. Install with: pip install torch-efficient-kan")
# # # # #     exit(1)

# # # # # class Config:
# # # # #     DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # # #     OUTPUT_DIR = Path("./kan_singularity_plots")
# # # # #     SEED = 42
# # # # #     N_VAR = 2
# # # # #     TRAIN_NUM = 1000
# # # # #     MODEL_ARCHITECTURE = [2, 5, 1] # یک لایه مخفی با 5 نورون
# # # # #     GRID_SIZE = 5
# # # # #     SPLINE_ORDER = 3
# # # # #     STEPS = 100
# # # # #     LEARNING_RATE = 1e-2
# # # # #     WEIGHT_DECAY = 1e-4

# # # # # # --- 2. توابع دیتاست برای هر دو مثال ---
# # # # # def log_function(x: torch.Tensor, epsilon=1e-8) -> torch.Tensor:
# # # # #     # با افزودن اپسیلون از log(0) جلوگیری می‌کنیم
# # # # #     return torch.sin(2 * (torch.log(x[:, [0]] + epsilon) + torch.log(x[:, [1]] + epsilon)))

# # # # # def sqrt_function(x: torch.Tensor, epsilon=1e-8) -> torch.Tensor:
# # # # #     # با افزودن اپسیلون از sqrt(0) و مشتق تعریف‌نشده در صفر دوری می‌کنیم
# # # # #     return torch.sqrt(x[:, [0]]**2 + x[:, [1]]**2 + epsilon)

# # # # # def create_kan_dataset(f, n_var: int, train_num: int, device: torch.device, ranges=[0.0, 1.0]) -> Dict:
# # # # #     # ایجاد داده در یک دامنه مشخص
# # # # #     min_val, max_val = ranges
# # # # #     train_input = (torch.rand(train_num, n_var, device=device) * (max_val - min_val)) + min_val
# # # # #     train_label = f(train_input)
# # # # #     return {'train_input': train_input, 'train_label': train_label}

# # # # # # --- 3. کلاس‌های کمکی (بدون تغییر) ---
# # # # # # =================================================================================
# # # # # # 3. INTERPRETABILITY UTILITIES (با اصلاح)
# # # # # # =================================================================================
# # # # # class KANInterpreter:
# # # # #     @staticmethod
# # # # #     def plot_model(model: nn.Sequential, title: str, output_dir: Path, filename: str):
# # # # #         print(f"--- Generating plot: {title} ---")
# # # # #         num_layers = len(list(filter(lambda l: isinstance(l, KANLinear), model)))
# # # # #         if num_layers == 0:
# # # # #             print("No KANLinear layers found to plot.")
# # # # #             return
            
# # # # #         # برای هر لایه یک پنجره جداگانه ایجاد می‌کنیم تا واضح‌تر باشد
# # # # #         for l, layer in enumerate(model):
# # # # #             if not isinstance(layer, KANLinear): continue

# # # # #             fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            
# # # # #             in_dim = layer.in_features
            
# # # # #             # ورودی نمونه برای رسم در بازه [-1, 1]
# # # # #             x_eval = torch.linspace(-1, 1, 100).to(next(model.parameters()).device)
            
# # # # #             # *** اصلاح کلیدی در اینجا ***
# # # # #             # یک ورودی با ابعاد صحیح می‌سازیم
# # # # #             # اولین ویژگی را تغییر می‌دهیم و بقیه را صفر نگه می‌داریم
# # # # #             x_plot = torch.zeros(100, in_dim).to(x_eval.device)
# # # # #             x_plot[:, 0] = x_eval
            
# # # # #             with torch.no_grad():
# # # # #                 # محاسبه خروجی کامل لایه برای ورودی نمونه
# # # # #                 # این کار ساده‌تر و دقیق‌تر است تا اینکه بخش‌ها را جداگانه محاسبه کنیم
# # # # #                 total_activation = layer(x_plot).cpu().numpy()
            
# # # # #             # رسم فعال‌سازی برای اولین نورون خروجی
# # # # #             ax.plot(x_eval.cpu().numpy(), total_activation[:, 0])
# # # # #             ax.set_title(f"Layer {l} Activation (Varying Input 0, Output 0)")
# # # # #             ax.grid(True)
# # # # #             ax.set_xlabel("Input Feature 0 Value")
# # # # #             ax.set_ylabel("Activation Output")

# # # # #             fig.suptitle(f"{title} - Layer {l}", fontsize=16)
# # # # #             fig.tight_layout(rect=[0, 0.03, 1, 0.95])
            
# # # # #             # نام فایل را برای هر لایه منحصر به فرد می‌کنیم
# # # # #             layer_filename = filename.replace('.png', f'_layer_{l}.png')
# # # # #             path = output_dir / layer_filename
# # # # #             plt.savefig(path)
# # # # #             print(f"Plot saved to {path}")
# # # # #             plt.show()
            
# # # # # class KANTrainer:
# # # # #     def __init__(self, model: nn.Module, dataset: Dict, config: Config):
# # # # #         self.model = model.to(config.DEVICE)
# # # # #         self.dataset = {k: v.to(config.DEVICE) for k, v in dataset.items()}
# # # # #         self.config = config
# # # # #         self.optimizer = optim.AdamW(
# # # # #             self.model.parameters(), 
# # # # #             lr=config.LEARNING_RATE, 
# # # # #             weight_decay=config.WEIGHT_DECAY
# # # # #         )

# # # # #     def train(self, experiment_name: str):
# # # # #         print(f"\n--- Starting Training for: {experiment_name} ---")
# # # # #         pbar = tqdm(range(self.config.STEPS), desc=f"Training ({experiment_name})")
# # # # #         for step in pbar:
# # # # #             self.optimizer.zero_grad()
# # # # #             output = self.model(self.dataset['train_input'])
# # # # #             loss = torch.mean((output - self.dataset['train_label'])**2)
# # # # #             if torch.isnan(loss):
# # # # #                 print(f"\nNaN loss detected at step {step}. Stopping training.")
# # # # #                 break
# # # # #             total_loss = loss
# # # # #             total_loss.backward()
# # # # #             self.optimizer.step()
# # # # #             pbar.set_postfix(train_loss=loss.item())
# # # # #         print(f"Training finished for {experiment_name}. Final loss: {loss.item():.6f}")

# # # # # # =================================================================================
# # # # # # 4. MAIN EXECUTION
# # # # # # =================================================================================
# # # # # def main():
# # # # #     cfg = Config()
# # # # #     torch.manual_seed(cfg.SEED)
# # # # #     cfg.OUTPUT_DIR.mkdir(exist_ok=True)
# # # # #     print(f"Using device: {cfg.DEVICE}")

# # # # #     # --- آزمایش ۱: تابع لگاریتمی (log) ---
# # # # #     print("\n" + "="*50)
# # # # #     print(" Experiment 1: f(x,y) = sin(log(x)+log(y))")
# # # # #     print("="*50)
# # # # #     # دیتاست با دامنه‌ای که از صفر دور است (مشابه pykan)
# # # # #     log_dataset = create_kan_dataset(
# # # # #         f=log_function, n_var=cfg.N_VAR, train_num=cfg.TRAIN_NUM, 
# # # # #         device=cfg.DEVICE, ranges=[0.2, 5.0]
# # # # #     )
# # # # #     log_model = nn.Sequential(
# # # # #         KANLinear(cfg.N_VAR, 5, grid_size=cfg.GRID_SIZE, spline_order=cfg.SPLINE_ORDER),
# # # # #         KANLinear(5, 1, grid_size=cfg.GRID_SIZE, spline_order=cfg.SPLINE_ORDER)
# # # # #     ).to(cfg.DEVICE)
# # # # #     log_trainer = KANTrainer(log_model, log_dataset, cfg)
# # # # #     log_trainer.train("Log Function")
# # # # #     interpreter = KANInterpreter()
# # # # #     interpreter.plot_model(log_model, "Log Function Model", cfg.OUTPUT_DIR, "log_model.png")
    
# # # # #     # --- آزمایش ۲: تابع ریشه دوم (sqrt) - بدون ترفند ---
# # # # #     print("\n" + "="*50)
# # # # #     print(" Experiment 2: f(x,y) = sqrt(x^2+y^2) - WITHOUT singularity avoidance")
# # # # #     print("="*50)
# # # # #     # در این حالت، تابع هدف ممکن است NaN تولید کند
# # # # #     sqrt_dataset_no_trick = create_kan_dataset(
# # # # #         f=lambda x: sqrt_function(x, epsilon=0), # اپسیلون صفر است
# # # # #         n_var=cfg.N_VAR, train_num=cfg.TRAIN_NUM, 
# # # # #         device=cfg.DEVICE, ranges=[-1.0, 1.0] # دامنه شامل صفر است
# # # # #     )
# # # # #     sqrt_model_no_trick = nn.Sequential(
# # # # #         KANLinear(cfg.N_VAR, 5, grid_size=cfg.GRID_SIZE, spline_order=cfg.SPLINE_ORDER),
# # # # #         KANLinear(5, 1, grid_size=cfg.GRID_SIZE, spline_order=cfg.SPLINE_ORDER)
# # # # #     ).to(cfg.DEVICE)
# # # # #     sqrt_trainer_no_trick = KANTrainer(sqrt_model_no_trick, sqrt_dataset_no_trick, cfg)
# # # # #     sqrt_trainer_no_trick.train("Sqrt Function (No Trick)")
    
# # # # #     # --- آزمایش ۳: تابع ریشه دوم (sqrt) - با ترفند ---
# # # # #     print("\n" + "="*50)
# # # # #     print(" Experiment 3: f(x,y) = sqrt(x^2+y^2) - WITH singularity avoidance (epsilon)")
# # # # #     print("="*50)
# # # # #     # در اینجا از تابع هدف با اپسیلون کوچک استفاده می‌کنیم
# # # # #     sqrt_dataset_with_trick = create_kan_dataset(
# # # # #         f=lambda x: sqrt_function(x, epsilon=1e-8), # اپسیلون کوچک
# # # # #         n_var=cfg.N_VAR, train_num=cfg.TRAIN_NUM, 
# # # # #         device=cfg.DEVICE, ranges=[-1.0, 1.0]
# # # # #     )
# # # # #     sqrt_model_with_trick = nn.Sequential(
# # # # #         KANLinear(cfg.N_VAR, 5, grid_size=cfg.GRID_SIZE, spline_order=cfg.SPLINE_ORDER),
# # # # #         KANLinear(5, 1, grid_size=cfg.GRID_SIZE, spline_order=cfg.SPLINE_ORDER)
# # # # #     ).to(cfg.DEVICE)
# # # # #     sqrt_trainer_with_trick = KANTrainer(sqrt_model_with_trick, sqrt_dataset_with_trick, cfg)
# # # # #     sqrt_trainer_with_trick.train("Sqrt Function (With Trick)")
# # # # #     interpreter.plot_model(sqrt_model_with_trick, "Sqrt Function Model", cfg.OUTPUT_DIR, "sqrt_model.png")

# # # # #     print("\n--- Experiment Complete ---")

# # # # # if __name__ == '__main__':
# # # # #     main()

# # # # # # # main_final_overwrite.py
# # # # # # import torch
# # # # # # import torch.nn as nn
# # # # # # import torch.optim as optim
# # # # # # import numpy as np
# # # # # # import matplotlib.pyplot as plt
# # # # # # from tqdm import tqdm
# # # # # # from pathlib import Path
# # # # # # import sympy
# # # # # # from typing import Dict, List, Any

# # # # # # try:
# # # # # #     from efficient_kan import KANLinear
# # # # # # except ImportError:
# # # # # #     print("FATAL: 'torch-efficient-kan' library not found.")
# # # # # #     print("Please install it using: pip install torch-efficient-kan")
# # # # # #     exit(1)

# # # # # # # =================================================================================
# # # # # # # 1. CONFIGURATION
# # # # # # # =================================================================================
# # # # # # class Config:
# # # # # #     DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # # # #     OUTPUT_DIR: Path = Path("./kan_plots_single_file")
# # # # # #     SEED: int = 42
# # # # # #     N_VAR: int = 1
# # # # # #     TRAIN_NUM: int = 1000
# # # # # #     MODEL_ARCHITECTURE: List[int] = [1, 1, 1, 1]
# # # # # #     GRID_SIZE: int = 5
# # # # # #     SPLINE_ORDER: int = 3
# # # # # #     # ما تابع فعال‌سازی را بعداً جایگزین می‌کنیم
# # # # # #     STEPS: int = 100
# # # # # #     LEARNING_RATE: float = 1e-2
# # # # # #     WEIGHT_DECAY: float = 1e-4
# # # # # #     L1_REG_WEIGHT: float = 1e-3

# # # # # # # =================================================================================
# # # # # # # 2. DATASET UTILITY
# # # # # # # =================================================================================
# # # # # # def target_function(x: torch.Tensor) -> torch.Tensor:
# # # # # #     return torch.sin(torch.pi * x[:, [0]])

# # # # # # def create_kan_dataset(f, n_var: int, train_num: int, device: torch.device) -> Dict[str, torch.Tensor]:
# # # # # #     print(f"Creating dataset with {train_num} training samples...")
# # # # # #     train_input = torch.rand(train_num, n_var, device=device) * 2 - 1
# # # # # #     train_label = f(train_input)
# # # # # #     return {'train_input': train_input, 'train_label': train_label}

# # # # # # # =================================================================================
# # # # # # # 3. INTERPRETABILITY UTILITIES
# # # # # # # =================================================================================
# # # # # # class KANInterpreter:
# # # # # #     @staticmethod
# # # # # #     def plot_model(model: nn.Sequential, title: str, output_dir: Path, filename: str):
# # # # # #         print(f"--- Generating plot: {title} ---")
# # # # # #         num_layers = len(list(filter(lambda l: isinstance(l, KANLinear), model)))
# # # # # #         if num_layers == 0: return
            
# # # # # #         fig, axes = plt.subplots(1, num_layers, figsize=(num_layers * 5, 5), squeeze=False)
# # # # # #         axes = axes.flatten()

# # # # # #         layer_idx = 0
# # # # # #         for layer in model:
# # # # # #             if not isinstance(layer, KANLinear): continue
# # # # # #             in_dim = layer.in_features
# # # # # #             x_eval = torch.linspace(-1, 1, 100).to(next(model.parameters()).device)
# # # # # #             x_plot = x_eval.unsqueeze(1).expand(-1, in_dim)
            
# # # # # #             with torch.no_grad():
# # # # # #                 y_spline_bases = layer.b_splines(x_plot).cpu()
# # # # # #                 spline_weights = layer.spline_weight.cpu()
# # # # # #                 y_base = layer.base_activation(x_eval.unsqueeze(1) @ layer.base_weight.T).cpu()
            
# # # # # #             spline_contribution = torch.einsum('i,ni->n', spline_weights[0, 0, :], y_spline_bases[:, 0, :])
# # # # # #             total_activation = spline_contribution + y_base[:, 0]
            
# # # # # #             ax = axes[layer_idx]
# # # # # #             ax.plot(x_eval.cpu().numpy(), total_activation.numpy())
# # # # # #             ax.set_title(f"Layer {layer_idx} (in:0 -> out:0)")
# # # # # #             ax.grid(True)
# # # # # #             layer_idx += 1

# # # # # #         fig.suptitle(title, fontsize=16)
# # # # # #         fig.tight_layout(rect=[0, 0.03, 1, 0.95])
# # # # # #         path = output_dir / filename
# # # # # #         plt.savefig(path)
# # # # # #         print(f"Plot saved to {path}")
# # # # # #         plt.show()

# # # # # #     @staticmethod
# # # # # #     def get_symbolic_formula(model: nn.Sequential, input_vars: List[sympy.Symbol] = None) -> sympy.Expr:
# # # # # #         print("\n--- Deriving Symbolic Formula Representation ---")
# # # # # #         first_kan_layer = next(filter(lambda l: isinstance(l, KANLinear), model))
# # # # # #         if input_vars is None:
# # # # # #             input_vars = [sympy.Symbol(f'x_{i}') for i in range(first_kan_layer.in_features)]

# # # # # #         current_vars = input_vars
# # # # # #         layer_idx = 0
# # # # # #         for layer in model:
# # # # # #             if not isinstance(layer, KANLinear): continue
# # # # # #             print(f"\nFormulas for Layer {layer_idx}:")
# # # # # #             layer_output_vars = []
# # # # # #             for o in range(layer.out_features):
# # # # # #                 base_formula = sum(layer.base_weight[o, i].item() * current_vars[i] for i in range(layer.in_features))
# # # # # #                 spline_formulas = []
# # # # # #                 for i in range(layer.in_features):
# # # # # #                     spline_mag = torch.mean(torch.abs(layer.spline_weight[o, i])).item()
# # # # # #                     if spline_mag > 1e-2:
# # # # # #                          spline_formulas.append(sympy.Function(f'spline_{layer_idx}_{o}_{i}')(current_vars[i]))
# # # # # #                 total_formula = base_formula + sum(spline_formulas)
# # # # # #                 neuron_output_var = sympy.Symbol(f'h_{layer_idx}_{o}')
# # # # # #                 print(f"  {neuron_output_var} = {total_formula}")
# # # # # #                 layer_output_vars.append(neuron_output_var)
# # # # # #             current_vars = layer_output_vars
# # # # # #             layer_idx += 1

# # # # # #         final_formula = current_vars[0] if current_vars else "N/A"
# # # # # #         print(f"\nFinal Model Output Formula:\n  y = {final_formula}")
# # # # # #         return final_formula

# # # # # # # =================================================================================
# # # # # # # 4. MODEL DEFINITION
# # # # # # # =================================================================================
# # # # # # def build_kan_model(config: Config) -> nn.Sequential:
# # # # # #     """Builds a KAN model and sets the base activation manually."""
# # # # # #     layers = []
# # # # # #     for i in range(len(config.MODEL_ARCHITECTURE) - 1):
# # # # # #         layer = KANLinear(
# # # # # #             config.MODEL_ARCHITECTURE[i], 
# # # # # #             config.MODEL_ARCHITECTURE[i+1], 
# # # # # #             grid_size=config.GRID_SIZE, 
# # # # # #             spline_order=config.SPLINE_ORDER
# # # # # #         )
# # # # # #         # *** تغییر کلیدی: جایگزینی تابع فعال‌سازی بعد از ساخت لایه ***
# # # # # #         layer.base_activation = nn.Identity()
# # # # # #         layers.append(layer)
        
# # # # # #     model = nn.Sequential(*layers)
# # # # # #     print("KAN model built successfully:")
# # # # # #     print(model)
# # # # # #     return model

# # # # # # # =================================================================================
# # # # # # # 5. TRAINER CLASS
# # # # # # # =================================================================================
# # # # # # class KANTrainer:
# # # # # #     def __init__(self, model: nn.Module, dataset: Dict, config: Config):
# # # # # #         self.model = model.to(config.DEVICE)
# # # # # #         self.dataset = {k: v.to(config.DEVICE) for k, v in dataset.items()}
# # # # # #         self.config = config
# # # # # #         self.optimizer = optim.AdamW(
# # # # # #             self.model.parameters(), 
# # # # # #             lr=config.LEARNING_RATE, 
# # # # # #             weight_decay=config.WEIGHT_DECAY
# # # # # #         )

# # # # # #     def train(self):
# # # # # #         print("\n--- Starting Model Training ---")
# # # # # #         pbar = tqdm(range(self.config.STEPS), desc="Training Progress")
# # # # # #         for step in pbar:
# # # # # #             self.optimizer.zero_grad()
# # # # # #             output = self.model(self.dataset['train_input'])
# # # # # #             loss = torch.mean((output - self.dataset['train_label'])**2)
# # # # # #             reg_loss = 0
# # # # # #             for layer in self.model:
# # # # # #                 if isinstance(layer, KANLinear):
# # # # # #                     reg_loss += torch.mean(torch.abs(layer.spline_weight))
# # # # # #             total_loss = loss + self.config.L1_REG_WEIGHT * reg_loss
# # # # # #             total_loss.backward()
# # # # # #             self.optimizer.step()
# # # # # #             pbar.set_postfix(train_loss=loss.item(), reg_loss=reg_loss.item())
# # # # # #         print(f"\nTraining finished. Final loss: {loss.item():.6f}")

# # # # # # # =================================================================================
# # # # # # # 6. MAIN EXECUTION
# # # # # # # =================================================================================
# # # # # # def main():
# # # # # #     cfg = Config()
# # # # # #     torch.manual_seed(cfg.SEED)
# # # # # #     cfg.OUTPUT_DIR.mkdir(exist_ok=True)
# # # # # #     print(f"Using device: {cfg.DEVICE}")
    
# # # # # #     dataset = create_kan_dataset(
# # # # # #         f=target_function, 
# # # # # #         n_var=cfg.N_VAR, 
# # # # # #         train_num=cfg.TRAIN_NUM, 
# # # # # #         device=cfg.DEVICE
# # # # # #     )
    
# # # # # #     model = build_kan_model(cfg)
    
# # # # # #     trainer = KANTrainer(model, dataset, cfg)
# # # # # #     trainer.train()
    
# # # # # #     model.eval()
# # # # # #     interpreter = KANInterpreter()
    
# # # # # #     interpreter.plot_model(
# # # # # #         model, 
# # # # # #         title="Model With Linearity Encouragement", 
# # # # # #         output_dir=cfg.OUTPUT_DIR, 
# # # # # #         filename="linearity_encouraged_model.png"
# # # # # #     )
# # # # # #     interpreter.get_symbolic_formula(model)
    
# # # # # #     print("\n--- Experiment Complete ---")

# # # # # # if __name__ == '__main__':
# # # # # #     main()













# # # # # # # import torch
# # # # # # # import torch.nn as nn
# # # # # # # import torch.optim as optim
# # # # # # # import numpy as np
# # # # # # # import matplotlib.pyplot as plt
# # # # # # # from tqdm import tqdm
# # # # # # # from pathlib import Path
# # # # # # # import sympy # برای کار با عبارات نمادین

# # # # # # # # --- 1. وارد کردن کتابخانه‌های مورد نیاز ---
# # # # # # # from efficient_kan import KAN, KANLinear

# # # # # # # # --- 2. توابع کمکی ---
# # # # # # # def create_dataset_efficient(f, n_var=1, device='cpu', train_num=1000, test_num=1000):
# # # # # # #     train_input = torch.rand(train_num, n_var, device=device) * 2 - 1
# # # # # # #     train_label = f(train_input)
# # # # # # #     return {'train_input': train_input, 'train_label': train_label}

# # # # # # # def custom_plot_kan(model, title="KAN Plot", output_dir=None, filename="custom_plot.png"):
# # # # # # #     print(f"\n--- Generating custom plot: {title} ---")
# # # # # # #     num_layers = len(model.layers)
# # # # # # #     plt.figure(figsize=(num_layers * 5, 5))
    
# # # # # # #     for l, layer in enumerate(model.layers):
# # # # # # #         if not isinstance(layer, KANLinear): continue
# # # # # # #         in_dim, out_dim = layer.in_features, layer.out_features
# # # # # # #         x_eval = torch.linspace(-1, 1, 100).to(next(model.parameters()).device)
# # # # # # #         x_plot = x_eval.unsqueeze(1).expand(-1, in_dim)
# # # # # # #         y_spline_bases = layer.b_splines(x_plot).cpu().detach()
# # # # # # #         spline_weights = layer.spline_weight.cpu().detach()
# # # # # # #         y_base = layer.base_activation(x_eval.unsqueeze(1) @ layer.base_weight.T).cpu().detach()
        
# # # # # # #         # رسم برای اولین ورودی و اولین خروجی
# # # # # # #         spline_contribution = torch.einsum('i,ni->n', spline_weights[0, 0, :], y_spline_bases[:, 0, :])
# # # # # # #         total_activation = spline_contribution + y_base[:, 0]
        
# # # # # # #         ax = plt.subplot(1, num_layers, l + 1)
# # # # # # #         ax.plot(x_eval.cpu().numpy(), total_activation.numpy())
# # # # # # #         ax.set_title(f"Layer {l} (in:0 -> out:0)")
# # # # # # #         ax.grid(True)

# # # # # # #     plt.suptitle(title, fontsize=16)
# # # # # # #     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
# # # # # # #     if output_dir:
# # # # # # #         path = Path(output_dir) / filename
# # # # # # #         plt.savefig(path)
# # # # # # #         print(f"Plot saved to {path}")
# # # # # # #     plt.show()

# # # # # # # # *** تابع جدید برای استخراج فرمول نمادین ***
# # # # # # # def get_symbolic_representation(model, input_vars=None):
# # # # # # #     """
# # # # # # #     یک نمایش نمادین و ساده‌شده از فرمول مدل KAN ایجاد می‌کند.
# # # # # # #     """
# # # # # # #     print("\n--- Deriving Symbolic Formula Representation ---")
    
# # # # # # #     # تعریف متغیرهای ورودی
# # # # # # #     if input_vars is None:
# # # # # # #         num_inputs = model.layers[0].in_features
# # # # # # #         input_vars = [sympy.Symbol(f'x_{i}') for i in range(num_inputs)]

# # # # # # #     # متغیرهای خروجی از لایه قبلی
# # # # # # #     current_vars = input_vars
    
# # # # # # #     for l, layer in enumerate(model.layers):
# # # # # # #         if not isinstance(layer, KANLinear):
# # # # # # #             continue

# # # # # # #         print(f"\nFormulas for Layer {l}:")
# # # # # # #         layer_output_vars = []
# # # # # # #         for o in range(layer.out_features):
# # # # # # #             # بخش خطی (base)
# # # # # # #             base_formula = sum(layer.base_weight[o, i].item() * current_vars[i] for i in range(layer.in_features))
            
# # # # # # #             # بخش غیرخطی (spline) - نمایش ساده‌شده
# # # # # # #             # برای هر ورودی، یک تابع اسپیلاین جداگانه داریم
# # # # # # #             spline_formulas = []
# # # # # # #             for i in range(layer.in_features):
# # # # # # #                 # بزرگی وزن اسپیلاین را بررسی می‌کنیم
# # # # # # #                 spline_mag = torch.mean(torch.abs(layer.spline_weight[o, i])).item()
# # # # # # #                 # اگر وزن‌ها کوچک باشند، این بخش را نادیده می‌گیریم (تشویق به خطی بودن)
# # # # # # #                 if spline_mag > 1e-2:
# # # # # # #                      spline_formulas.append(sympy.Function(f'spline_{l}_{o}_{i}')(current_vars[i]))

# # # # # # #             # ترکیب بخش خطی و غیرخطی
# # # # # # #             total_formula = base_formula
# # # # # # #             if spline_formulas:
# # # # # # #                 total_formula += sum(spline_formulas)

# # # # # # #             # نام‌گذاری خروجی این نورون برای استفاده در لایه بعدی
# # # # # # #             neuron_output_var = sympy.Symbol(f'h_{l}_{o}')
# # # # # # #             print(f"  {neuron_output_var} = {total_formula}")
# # # # # # #             layer_output_vars.append(neuron_output_var)
        
# # # # # # #         # خروجی این لایه، ورودی لایه بعدی است
# # # # # # #         current_vars = layer_output_vars

# # # # # # #     print("\nFinal Model Output Formula:")
# # # # # # #     print(f"  y = {current_vars[0]}")
# # # # # # #     return current_vars[0]


# # # # # # # # --- 3. تعریف مدل و دیتاست ---
# # # # # # # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # # # # # print(f"Using device: {device}")
# # # # # # # f = lambda x: torch.sin(torch.pi * x[:, [0]])
# # # # # # # dataset = create_dataset_efficient(f, n_var=1, device=device)
# # # # # # # output_dir = Path("./kan_linearity_plots")
# # # # # # # output_dir.mkdir(exist_ok=True)
# # # # # # # steps = 50

# # # # # # # # --- 4. آموزش مدل با ترفندهای تشویق به خطی بودن ---
# # # # # # # # ما فقط مدل نهایی را تحلیل می‌کنیم
# # # # # # # print("\n--- Training with Linearity Encouragement ---")
# # # # # # # model_with_tricks = KAN(
# # # # # # #     [1, 1, 1, 1], 
# # # # # # #     grid_size=5, 
# # # # # # #     spline_order=3, 
# # # # # # #     base_activation=nn.Identity
# # # # # # # ).to(device)
# # # # # # # optimizer = optim.AdamW(model_with_tricks.parameters(), lr=1e-2)
# # # # # # # pbar = tqdm(range(steps), desc="With Tricks")
# # # # # # # for step in pbar:
# # # # # # #     optimizer.zero_grad()
# # # # # # #     output = model_with_tricks(dataset['train_input'])
# # # # # # #     loss = torch.mean((output - dataset['train_label'])**2)
# # # # # # #     reg_loss = model_with_tricks.regularization_loss(1.0, 0.0)
# # # # # # #     total_loss = loss + 1e-3 * reg_loss
# # # # # # #     total_loss.backward()
# # # # # # #     optimizer.step()
# # # # # # #     pbar.set_postfix(train_loss=loss.item(), reg_loss=reg_loss.item())

# # # # # # # # --- 5. تحلیل تفسیرپذیری ---
# # # # # # # model_with_tricks.eval()
# # # # # # # custom_plot_kan(model_with_tricks, title="Model With Linearity Tricks", output_dir=output_dir, filename="model_with_tricks.png")
# # # # # # # get_symbolic_representation(model_with_tricks)









# # # # # # # # import torch
# # # # # # # # import torch.nn as nn
# # # # # # # # import torch.optim as optim
# # # # # # # # import numpy as np
# # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # from tqdm import tqdm
# # # # # # # # from pathlib import Path

# # # # # # # # # --- 1. وارد کردن کتابخانه‌های مورد نیاز ---
# # # # # # # # from efficient_kan import KAN, KANLinear

# # # # # # # # # --- 2. توابع کمکی ---
# # # # # # # # def create_dataset_efficient(f, n_var=1, device='cpu', train_num=1000, test_num=1000):
# # # # # # # #     train_input = torch.rand(train_num, n_var, device=device) * 2 - 1
# # # # # # # #     train_label = f(train_input)
# # # # # # # #     return {'train_input': train_input, 'train_label': train_label}

# # # # # # # # def custom_plot_kan(model, title="KAN Plot", output_dir=None, filename="custom_plot.png"):
# # # # # # # #     """
# # # # # # # #     تابع سفارشی برای رسم توابع فعال‌سازی یک مدل KAN از نوع efficient-kan.
# # # # # # # #     """
# # # # # # # #     print(f"\n--- Generating custom plot: {title} ---")
# # # # # # # #     # تعداد لایه‌ها در مدل KAN برابر با len(model.layers) است
# # # # # # # #     num_layers = len(model.layers)
# # # # # # # #     plt.figure(figsize=(num_layers * 5, 5))
    
# # # # # # # #     for l, layer in enumerate(model.layers):
# # # # # # # #         if not isinstance(layer, KANLinear):
# # # # # # # #             continue

# # # # # # # #         in_dim = layer.in_features
        
# # # # # # # #         # ورودی نمونه برای رسم در بازه [-1, 1]
# # # # # # # #         x_eval = torch.linspace(-1, 1, 100).to(next(model.parameters()).device)
        
# # # # # # # #         # *** تغییر کلیدی: استفاده از نام صحیح b_splines ***
# # # # # # # #         # این تابع پایه‌های B-spline را محاسبه می‌کند
# # # # # # # #         # ورودی آن باید شکل (num_points, in_features) داشته باشد
# # # # # # # #         x_plot = x_eval.unsqueeze(1).expand(-1, in_dim)
# # # # # # # #         y_spline_bases = layer.b_splines(x_plot).cpu().detach()
        
# # # # # # # #         spline_weights = layer.spline_weight.cpu().detach()
        
# # # # # # # #         # محاسبه بخش خطی
# # # # # # # #         y_base = layer.base_activation(x_eval.unsqueeze(1) @ layer.base_weight.T).cpu().detach()

# # # # # # # #         # ترکیب وزن‌ها و پایه‌ها برای به دست آوردن بخش اسپیلاین
# # # # # # # #         # ما فقط برای اولین ویژگی ورودی و اولین نورون خروجی رسم می‌کنیم
# # # # # # # #         # spline_weights shape: (out_features, in_features, num_bases)
# # # # # # # #         # y_spline_bases shape: (num_points, in_features, num_bases)
# # # # # # # #         # می‌خواهیم: (num_points,)
# # # # # # # #         spline_contribution = torch.einsum('i,ni->n', spline_weights[0, 0, :], y_spline_bases[:, 0, :])
        
# # # # # # # #         # فعال‌سازی کامل برای اولین ورودی و اولین خروجی
# # # # # # # #         total_activation = spline_contribution + y_base[:, 0]

# # # # # # # #         # رسم
# # # # # # # #         ax = plt.subplot(1, num_layers, l + 1)
# # # # # # # #         ax.plot(x_eval.cpu().numpy(), total_activation.numpy())
# # # # # # # #         ax.set_title(f"Layer {l} (in:0 -> out:0)")
# # # # # # # #         ax.grid(True)

# # # # # # # #     plt.suptitle(title, fontsize=16)
# # # # # # # #     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
# # # # # # # #     if output_dir:
# # # # # # # #         path = Path(output_dir) / filename
# # # # # # # #         plt.savefig(path)
# # # # # # # #         print(f"Plot saved to {path}")
        
# # # # # # # #     plt.show()


# # # # # # # # # --- 3. تعریف مدل و دیتاست ---
# # # # # # # # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # # # # # # print(f"Using device: {device}")

# # # # # # # # f = lambda x: torch.sin(torch.pi * x[:, [0]])
# # # # # # # # dataset = create_dataset_efficient(f, n_var=1, device=device)
# # # # # # # # output_dir = Path("./kan_linearity_plots")
# # # # # # # # output_dir.mkdir(exist_ok=True)
# # # # # # # # steps = 50

# # # # # # # # # --- 4. آزمایش اول: بدون ترفند ---
# # # # # # # # print("\n--- Training without Linearity Encouragement ---")
# # # # # # # # model_no_tricks = KAN([1, 1, 1, 1], grid_size=5, spline_order=3).to(device)
# # # # # # # # optimizer = optim.AdamW(model_no_tricks.parameters(), lr=1e-2)
# # # # # # # # pbar = tqdm(range(steps), desc="Without Tricks")
# # # # # # # # for step in pbar:
# # # # # # # #     optimizer.zero_grad()
# # # # # # # #     output = model_no_tricks(dataset['train_input'])
# # # # # # # #     loss = torch.mean((output - dataset['train_label'])**2)
# # # # # # # #     loss.backward()
# # # # # # # #     optimizer.step()
# # # # # # # #     pbar.set_postfix(train_loss=loss.item())

# # # # # # # # custom_plot_kan(model_no_tricks, title="Model Without Linearity Tricks", output_dir=output_dir, filename="model_without_tricks.png")

# # # # # # # # # --- 5. آزمایش دوم: با ترفند ---
# # # # # # # # print("\n--- Training with Linearity Encouragement ---")
# # # # # # # # model_with_tricks = KAN(
# # # # # # # #     [1, 1, 1, 1], 
# # # # # # # #     grid_size=5, 
# # # # # # # #     spline_order=3, 
# # # # # # # #     base_activation=nn.Identity
# # # # # # # # ).to(device)
# # # # # # # # optimizer_tricks = optim.AdamW(model_with_tricks.parameters(), lr=1e-2)
# # # # # # # # pbar_tricks = tqdm(range(steps), desc="With Tricks")
# # # # # # # # for step in pbar_tricks:
# # # # # # # #     optimizer_tricks.zero_grad()
# # # # # # # #     output = model_with_tricks(dataset['train_input'])
# # # # # # # #     loss = torch.mean((output - dataset['train_label'])**2)
# # # # # # # #     reg_loss = model_with_tricks.regularization_loss(1.0, 0.0)
# # # # # # # #     total_loss = loss + 1e-3 * reg_loss
# # # # # # # #     total_loss.backward()
# # # # # # # #     optimizer_tricks.step()
# # # # # # # #     pbar_tricks.set_postfix(train_loss=loss.item(), reg_loss=reg_loss.item())

# # # # # # # # custom_plot_kan(model_with_tricks, title="Model With Linearity Tricks", output_dir=output_dir, filename="model_with_tricks.png")

# # # # # # # # print("\n--- Analysis ---")
# # # # # # # # print("Compare the two plots. In the second plot (with tricks),")
# # # # # # # # print("you should see that some activation functions are almost perfectly linear.")










# # # # # # # # # import torch
# # # # # # # # # import torch.nn as nn
# # # # # # # # # import torch.optim as optim
# # # # # # # # # import numpy as np
# # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # from tqdm import tqdm
# # # # # # # # # from pathlib import Path
# # # # # # # # # import sympy
# # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # --- 1. وارد کردن کتابخانه ---
# # # # # # # # # from efficient_kan import KANLinear

# # # # # # # # # # --- توابع کمکی ---
# # # # # # # # # def create_dataset_efficient(f, n_var=2, device='cpu', train_num=1000, test_num=1000):
# # # # # # # # #     train_input = torch.rand(train_num, n_var, device=device) * 2 - 1
# # # # # # # # #     train_label = f(train_input)
# # # # # # # # #     test_input = torch.rand(test_num, n_var, device=device) * 2 - 1
# # # # # # # # #     test_label = f(test_input)
# # # # # # # # #     return {
# # # # # # # # #         'train_input': train_input,
# # # # # # # # #         'train_label': train_label,
# # # # # # # # #         'test_input': test_input,
# # # # # # # # #         'test_label': test_label
# # # # # # # # #     }

# # # # # # # # # # --- توابع کمکی جدید برای تفسیرپذیری ---
# # # # # # # # # def plot_model_activations(model, grid_min=-2, grid_max=2, n_points=100):
# # # # # # # # #     """
# # # # # # # # #     توابع فعال‌سازی یادگرفته شده در هر لایه مدل را رسم می‌کند.
# # # # # # # # #     """
# # # # # # # # #     print("\n--- Plotting Learned Activation Functions ---")
# # # # # # # # #     x_grid = torch.linspace(grid_min, grid_max, n_points).to(next(model.parameters()).device)
    
# # # # # # # # #     for i, layer in enumerate(model):
# # # # # # # # #         if not isinstance(layer, KANLinear):
# # # # # # # # #             continue
            
# # # # # # # # #         # شکل ورودی باید با in_features لایه مطابقت داشته باشد
# # # # # # # # #         # ما فقط فعال‌سازی را برای اولین ویژگی ورودی رسم می‌کنیم
# # # # # # # # #         x_plot = torch.zeros(n_points, layer.in_features).to(x_grid.device)
# # # # # # # # #         x_plot[:, 0] = x_grid
        
# # # # # # # # #         # خروجی لایه (شامل بخش خطی و اسپیلاین)
# # # # # # # # #         y_plot = layer(x_plot).detach().cpu().numpy()
        
# # # # # # # # #         # رسم فعال‌سازی برای چند نورون خروجی اول
# # # # # # # # #         plt.figure(figsize=(10, 6))
# # # # # # # # #         out_features_to_plot = min(5, layer.out_features) # حداکثر ۵ نورون
# # # # # # # # #         for j in range(out_features_to_plot):
# # # # # # # # #             plt.plot(x_grid.cpu().numpy(), y_plot[:, j], label=f'Neuron {j}')
            
# # # # # # # # #         plt.title(f'Layer {i}: Learned Activations (input feature 0)')
# # # # # # # # #         plt.xlabel('Input Value')
# # # # # # # # #         plt.ylabel('Activation Output')
# # # # # # # # #         plt.grid(True)
# # # # # # # # #         plt.legend()
# # # # # # # # #         plt.savefig(output_dir / f"layer_{i}_activations.png")
# # # # # # # # #         print(f"Saved layer {i} activation plot.")
# # # # # # # # #         plt.show()

# # # # # # # # # def get_model_formula(model, input_vars=None):
# # # # # # # # #     """
# # # # # # # # #     یک نمایش نمادین از فرمول مدل با استفاده از Sympy ایجاد می‌کند.
# # # # # # # # #     """
# # # # # # # # #     print("\n--- Deriving Symbolic Formula ---")
# # # # # # # # #     if input_vars is None:
# # # # # # # # #         input_vars = [sympy.Symbol(f'x_{i}') for i in range(model[0].in_features)]
    
# # # # # # # # #     current_vars = input_vars
    
# # # # # # # # #     for i, layer in enumerate(model):
# # # # # # # # #         if not isinstance(layer, KANLinear):
# # # # # # # # #             continue
            
# # # # # # # # #         layer_formulas = []
# # # # # # # # #         for j in range(layer.out_features):
# # # # # # # # #             # بخش خطی
# # # # # # # # #             base_term = sum(layer.base_weight[j, k] * current_vars[k] for k in range(layer.in_features))
            
# # # # # # # # #             # بخش اسپیلاین (این بخش را به صورت نمادین نمایش می‌دهیم)
# # # # # # # # #             # نمایش دقیق ریاضی B-spline بسیار پیچیده است.
# # # # # # # # #             # ما آن را به صورت یک تابع کلی f(x) نشان می‌دهیم.
# # # # # # # # #             spline_term = sympy.Function(f'spline_{i}_{j}')(sum(current_vars)) # یک نمایش ساده شده
            
# # # # # # # # #             formula = base_term + spline_term
# # # # # # # # #             layer_formulas.append(formula)
        
# # # # # # # # #         print(f"\nLayer {i} Formulas (Simplified):")
# # # # # # # # #         for j, f_ in enumerate(layer_formulas):
# # # # # # # # #             print(f"  h_{i}_{j} = {f_}")
            
# # # # # # # # #         current_vars = layer_formulas
        
# # # # # # # # #     print("\nFinal Model Formula (Output):")
# # # # # # # # #     return current_vars[0]

# # # # # # # # # # --- 2. تعریف مدل و دیتاست اولیه ---
# # # # # # # # # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # # # # # # # print(f"Using device: {device}")
# # # # # # # # # f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]]**2)
# # # # # # # # # dataset = create_dataset_efficient(f, n_var=2, device=device)
# # # # # # # # # output_dir = Path("./kan_plots")
# # # # # # # # # output_dir.mkdir(exist_ok=True)

# # # # # # # # # # --- 3. حلقه آموزش (برای تست سریع فقط از آخرین grid استفاده می‌کنیم) ---
# # # # # # # # # # برای یک تست کامل، می‌توانید حلقه را برگردانید.
# # # # # # # # # final_grid_size = 10
# # # # # # # # # print(f"\n--- Training with Final Grid Size = {final_grid_size} ---")
# # # # # # # # # steps = 100
# # # # # # # # # k_order = 3
# # # # # # # # # model_architecture = [2, 5, 1] # یک لایه مخفی بزرگتر برای یادگیری بهتر

# # # # # # # # # in_features, hidden_features, out_features = model_architecture
# # # # # # # # # model = nn.Sequential(
# # # # # # # # #     KANLinear(in_features, hidden_features, grid_size=final_grid_size, spline_order=k_order),
# # # # # # # # #     KANLinear(hidden_features, out_features, grid_size=final_grid_size, spline_order=k_order)
# # # # # # # # # ).to(device)
    
# # # # # # # # # optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
# # # # # # # # # pbar = tqdm(range(steps), desc=f"Grid={final_grid_size}")
# # # # # # # # # for step in pbar:
# # # # # # # # #     optimizer.zero_grad()
# # # # # # # # #     output = model(dataset['train_input'])
# # # # # # # # #     loss = torch.mean((output - dataset['train_label'])**2)
# # # # # # # # #     l1_reg = 0
# # # # # # # # #     for layer in model:
# # # # # # # # #         if isinstance(layer, KANLinear):
# # # # # # # # #             l1_reg += torch.mean(torch.abs(layer.base_weight))
# # # # # # # # #             l1_reg += torch.mean(torch.abs(layer.spline_weight))
# # # # # # # # #     total_loss = loss + 1e-4 * l1_reg
# # # # # # # # #     total_loss.backward()
# # # # # # # # #     optimizer.step()
# # # # # # # # #     pbar.set_postfix(train_loss=loss.item(), reg=l1_reg.item())
    
# # # # # # # # # print(f"\nFinal training loss: {loss.item():.6f}")

# # # # # # # # # # --- 4. تفسیرپذیری مدل نهایی آموزش‌دیده ---
# # # # # # # # # model.eval()

# # # # # # # # # # رسم توابع فعال‌سازی یادگرفته شده
# # # # # # # # # plot_model_activations(model)

# # # # # # # # # # استخراج و چاپ فرمول نهایی
# # # # # # # # # final_formula = get_model_formula(model, input_vars=[sympy.Symbol('x_0'), sympy.Symbol('x_1')])
# # # # # # # # # print(f"  y = {final_formula}")












# # # # # # # # # # import torch
# # # # # # # # # # import torch.optim as optim
# # # # # # # # # # import numpy as np
# # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # from tqdm import tqdm

# # # # # # # # # # # --- 1. وارد کردن کتابخانه و تعریف توابع کمکی ---
# # # # # # # # # # from efficient_kan import KAN

# # # # # # # # # # # یک تابع کمکی برای ایجاد دیتاست (معادل create_dataset در pykan)
# # # # # # # # # # def create_dataset_efficient(f, n_var=2, device='cpu', train_num=1000, test_num=1000):
# # # # # # # # # #     # داده‌های آموزشی
# # # # # # # # # #     train_input = torch.rand(train_num, n_var, device=device) * 2 - 1
# # # # # # # # # #     train_label = f(train_input)
# # # # # # # # # #     # داده‌های تست
# # # # # # # # # #     test_input = torch.rand(test_num, n_var, device=device) * 2 - 1
# # # # # # # # # #     test_label = f(test_input)
    
# # # # # # # # # #     return {
# # # # # # # # # #         'train_input': train_input,
# # # # # # # # # #         'train_label': train_label,
# # # # # # # # # #         'test_input': test_input,
# # # # # # # # # #         'test_label': test_label
# # # # # # # # # #     }

# # # # # # # # # # # --- 2. تعریف مدل و دیتاست اولیه ---
# # # # # # # # # # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # # # # # # # # print(f"Using device: {device}")

# # # # # # # # # # # تعریف تابع هدف
# # # # # # # # # # f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]]**2)
# # # # # # # # # # dataset = create_dataset_efficient(f, n_var=2, device=device)

# # # # # # # # # # # --- 3. حلقه آموزش با پالایش شبکه‌ای (Grid Refinement) ---
# # # # # # # # # # grids = [3, 5, 10, 20] # لیست اندازه‌های grid
# # # # # # # # # # steps_per_grid = 50   # تعداد گام‌های آموزشی برای هر grid
# # # # # # # # # # k_order = 3
# # # # # # # # # # model = None
# # # # # # # # # # train_losses = []
# # # # # # # # # # test_losses = []

# # # # # # # # # # for i, grid_size in enumerate(grids):
# # # # # # # # # #     print(f"\n--- Training with Grid Size = {grid_size} ---")
    
# # # # # # # # # #     if i == 0:
# # # # # # # # # #         # در مرحله اول، مدل را می‌سازیم
# # # # # # # # # #         model = KAN(width=[2, 1, 1], grid=grid_size, k=k_order, device=device)
# # # # # # # # # #     else:
# # # # # # # # # #         # در مراحل بعدی، مدل را "پالایش" می‌کنیم
# # # # # # # # # #         # 1. ساخت مدل جدید با grid بزرگ‌تر
# # # # # # # # # #         new_model = KAN(width=[2, 1, 1], grid=grid_size, k=k_order, device=device)
# # # # # # # # # #         # 2. کپی کردن وزن‌ها از مدل قدیمی به جدید
# # # # # # # # # #         # تابع .get_subset() در efficient-kan این کار را برای ما انجام می‌دهد
# # # # # # # # # #         new_model.load_state_dict(model.state_dict())
# # # # # # # # # #         model = new_model

# # # # # # # # # #     # برای efficient-kan استفاده از AdamW معمولاً بهتر از LBFGS است
# # # # # # # # # #     optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
# # # # # # # # # #     scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)
    
# # # # # # # # # #     # حلقه آموزش برای grid فعلی
# # # # # # # # # #     pbar = tqdm(range(steps_per_grid), desc=f"Grid={grid_size}")
# # # # # # # # # #     for step in pbar:
# # # # # # # # # #         optimizer.zero_grad()
        
# # # # # # # # # #         # محاسبه loss روی داده‌های آموزشی
# # # # # # # # # #         output = model(dataset['train_input'])
# # # # # # # # # #         loss = torch.mean((output - dataset['train_label'])**2)
        
# # # # # # # # # #         # اضافه کردن L1-regularization (مشابه پارامتر reg در pykan)
# # # # # # # # # #         # این کار مدل را به سمت سادگی و разреженность (sparsity) سوق می‌دهد
# # # # # # # # # #         l1_reg = sum(torch.mean(torch.abs(layer.weight)) for layer in model.layers)
        
# # # # # # # # # #         total_loss = loss + 1e-5 * l1_reg
# # # # # # # # # #         total_loss.backward()
# # # # # # # # # #         optimizer.step()
        
# # # # # # # # # #         # محاسبه loss روی داده‌های تست برای نمایش
# # # # # # # # # #         with torch.no_grad():
# # # # # # # # # #             test_output = model(dataset['test_input'])
# # # # # # # # # #             test_loss = torch.mean((test_output - dataset['test_label'])**2)
        
# # # # # # # # # #         train_losses.append(loss.item())
# # # # # # # # # #         test_losses.append(test_loss.item())
        
# # # # # # # # # #         pbar.set_postfix(train_loss=loss.item(), test_loss=test_loss.item())
        
# # # # # # # # # #         if (step + 1) % 25 == 0:
# # # # # # # # # #             scheduler.step()

# # # # # # # # # # # --- 4. رسم نمودارها ---
# # # # # # # # # # print("\n--- Plotting Results ---")

# # # # # # # # # # # نمودار ۱: دینامیک آموزش
# # # # # # # # # # plt.figure(figsize=(10, 6))
# # # # # # # # # # plt.plot(train_losses, label='Train Loss')
# # # # # # # # # # plt.plot(test_losses, label='Test Loss')
# # # # # # # # # # plt.ylabel('RMSE (Loss)')
# # # # # # # # # # plt.xlabel('Step')
# # # # # # # # # # plt.yscale('log')
# # # # # # # # # # plt.title('Training Dynamics with Grid Refinement')
# # # # # # # # # # plt.legend()
# # # # # # # # # # # اضافه کردن خطوط عمودی برای نشان دادن محل پالایش grid
# # # # # # # # # # for i in range(1, len(grids)):
# # # # # # # # # #     plt.axvline(x=i * steps_per_grid, color='r', linestyle='--', label=f'Refined to G={grids[i]}' if i==1 else "")
# # # # # # # # # # plt.legend()
# # # # # # # # # # plt.grid(True)
# # # # # # # # # # plt.show()

# # # # # # # # # # # نمودار ۲: قانون مقیاس‌پذیری عصبی (Neural Scaling Law)
# # # # # # # # # # plt.figure(figsize=(10, 6))
# # # # # # # # # # # تعداد پارامترها در efficient-kan به صورت خطی با grid افزایش می‌یابد
# # # # # # # # # # # n_params ≈ (in_features + out_features) * grid_size
# # # # # # # # # # n_params = [(2+1)*g + (1+1)*g for g in grids]
# # # # # # # # # # final_test_losses = [test_losses[i * steps_per_grid - 1] for i in range(1, len(grids) + 1)]

# # # # # # # # # # plt.plot(n_params, final_test_losses, marker="o", label='Test RMSE vs. #Params')
# # # # # # # # # # # رسم خط راهنمای N^{-4} برای مقایسه
# # # # # # # # # # # ضریب 100 فقط برای تنظیم مقیاس است
# # # # # # # # # # plt.plot(n_params, [10 * (p**(-2.0)) for p in n_params], ls="--", color="black", label=r'Reference line $N^{-2}$')

# # # # # # # # # # plt.xscale('log')
# # # # # # # # # # plt.yscale('log')
# # # # # # # # # # plt.legend()
# # # # # # # # # # plt.xlabel('Approximate Number of Parameters')
# # # # # # # # # # plt.ylabel('Final Test RMSE')
# # # # # # # # # # plt.title('Neural Scaling Law for KANs')
# # # # # # # # # # plt.grid(True)
# # # # # # # # # # plt.show()










# # # # # # # # # # # import numpy as np
# # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # --- مرحله 1: تعریف پارامترها و وزن‌ها ---
# # # # # # # # # # # order = 3  # درجه B-spline (cubic)
# # # # # # # # # # # weights = np.array([0.0, 0.1, 0.4, 0.6, 0.3, -0.2, -0.1, 0.0])  # وزن‌های فرضی
# # # # # # # # # # # x_min, x_max = -2, 2  # دامنه ورودی

# # # # # # # # # # # # تعداد پایه‌ها برابر طول weights منهای order
# # # # # # # # # # # n_bases = len(weights) - order

# # # # # # # # # # # # --- مرحله 2: تعریف گره‌ها (knots) ---
# # # # # # # # # # # inner_knots = np.linspace(x_min, x_max, n_bases - order + 2)  # نقاط داخلی گره
# # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # #     np.full(order, x_min),   # تکرار x_min به تعداد order
# # # # # # # # # # #     inner_knots,
# # # # # # # # # # #     np.full(order, x_max)    # تکرار x_max به تعداد order
# # # # # # # # # # # ))

# # # # # # # # # # # # --- مرحله 3: تعریف بردار ورودی برای رسم ---
# # # # # # # # # # # x_vals = np.linspace(x_min, x_max, 500)

# # # # # # # # # # # # --- مرحله 4: رسم و ذخیره توابع پایه B-spline ---
# # # # # # # # # # # plt.figure(figsize=(12, 6))
# # # # # # # # # # # for i in range(len(knots) - order - 1):
# # # # # # # # # # #     c = np.zeros(len(knots) - order - 1)
# # # # # # # # # # #     c[i] = 1
# # # # # # # # # # #     basis = BSpline(knots, c, order)
# # # # # # # # # # #     plt.plot(x_vals, basis(x_vals), label=f'$B_{{{i},{order}}}(x)$')

# # # # # # # # # # # plt.title(f'B-spline Basis Functions of Order {order}')
# # # # # # # # # # # plt.xlabel('x')
# # # # # # # # # # # plt.ylabel('Basis function value')
# # # # # # # # # # # plt.legend()
# # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # plt.tight_layout()
# # # # # # # # # # # plt.savefig("bspline_basis_functions.png")
# # # # # # # # # # # print("Saved B-spline basis functions plot as 'bspline_basis_functions.png'")
# # # # # # # # # # # plt.close()

# # # # # # # # # # # # --- مرحله 5: ساخت تابع فعال‌سازی یادگرفته شده ---
# # # # # # # # # # # activation_spline = BSpline(knots, weights, order)

# # # # # # # # # # # # --- مرحله 6: رسم و ذخیره تابع فعال‌سازی ---
# # # # # # # # # # # plt.figure(figsize=(10, 5))
# # # # # # # # # # # plt.plot(x_vals, activation_spline(x_vals), label='Learned Activation Function', color='red')
# # # # # # # # # # # plt.title('Learned Activation Function as Linear Combination of B-spline Bases')
# # # # # # # # # # # plt.xlabel('x')
# # # # # # # # # # # plt.ylabel('f(x)')
# # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # plt.legend()
# # # # # # # # # # # plt.tight_layout()
# # # # # # # # # # # plt.savefig("learned_activation_function.png")
# # # # # # # # # # # print("Saved learned activation function plot as 'learned_activation_function.png'")
# # # # # # # # # # # plt.close()

# # # # # # # # # # # # --- مرحله 7: چاپ فرمول تابع فعال‌سازی ---
# # # # # # # # # # # terms = [f"{w:.3f}*B_{{{i},{order}}}(x)" for i, w in enumerate(weights)]
# # # # # # # # # # # formula = " + ".join(terms)
# # # # # # # # # # # print("Learned activation function formula:")
# # # # # # # # # # # print(f"f(x) = {formula}")









# # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # فرض داده شده‌ها (مثل مثال قبل)
# # # # # # # # # # # # order = 3
# # # # # # # # # # # # weights = np.array([0.0, 0.1, 0.4, 0.6, 0.3, -0.2, -0.1, 0.0])
# # # # # # # # # # # # x_min, x_max = -2, 2
# # # # # # # # # # # # n_bases = len(weights) - order

# # # # # # # # # # # # inner_knots = np.linspace(x_min, x_max, n_bases - order + 2)
# # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # #     np.full(order, x_min),
# # # # # # # # # # # #     inner_knots,
# # # # # # # # # # # #     np.full(order, x_max)
# # # # # # # # # # # # ))

# # # # # # # # # # # # x_vals = np.linspace(x_min, x_max, 500)

# # # # # # # # # # # # # رسم توابع پایه B-spline
# # # # # # # # # # # # plt.figure(figsize=(12, 6))
# # # # # # # # # # # # for i in range(len(knots) - order - 1):
# # # # # # # # # # # #     c = np.zeros(len(knots) - order -1)
# # # # # # # # # # # #     c[i] = 1
# # # # # # # # # # # #     basis = BSpline(knots, c, order)
# # # # # # # # # # # #     plt.plot(x_vals, basis(x_vals), label=f'$B_{{{i},{order}}}(x)$')
# # # # # # # # # # # # plt.title(f'B-spline Basis Functions of Order {order}')
# # # # # # # # # # # # plt.xlabel('x')
# # # # # # # # # # # # plt.ylabel('Basis function value')
# # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # رسم تابع فعال‌سازی یادگرفته شده
# # # # # # # # # # # # activation_spline = BSpline(knots, weights, order)
# # # # # # # # # # # # plt.figure(figsize=(10, 5))
# # # # # # # # # # # # plt.plot(x_vals, activation_spline(x_vals), label='Learned Activation Function', color='red')
# # # # # # # # # # # # plt.title('Learned Activation Function as Linear Combination of B-spline Bases')
# # # # # # # # # # # # plt.xlabel('x')
# # # # # # # # # # # # plt.ylabel('f(x)')
# # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # چاپ فرمول تابع فعال‌سازی
# # # # # # # # # # # # terms = [f"{w:.3f}*B_{{{i},{order}}}(x)" for i, w in enumerate(weights)]
# # # # # # # # # # # # formula = " + ".join(terms)
# # # # # # # # # # # # print("Learned activation function formula:")
# # # # # # # # # # # # print(f"f(x) = {formula}")









# # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # گره‌ها (knots) و درجه همان مثال قبلی
# # # # # # # # # # # # # order = 3
# # # # # # # # # # # # # x_min, x_max = -2, 2
# # # # # # # # # # # # # n_bases = 8 - order  # تعداد پایه‌ها، مثل مثال قبلی
# # # # # # # # # # # # # inner_knots = np.linspace(x_min, x_max, n_bases - order + 2)
# # # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # # #     np.full(order, x_min),
# # # # # # # # # # # # #     inner_knots,
# # # # # # # # # # # # #     np.full(order, x_max)
# # # # # # # # # # # # # ))

# # # # # # # # # # # # # x_vals = np.linspace(x_min, x_max, 500)

# # # # # # # # # # # # # plt.figure(figsize=(10, 6))

# # # # # # # # # # # # # for i in range(len(knots) - order - 1):
# # # # # # # # # # # # #     # ساخت B-spline پایه‌ای با ضریب 1 در موقعیت i و صفر بقیه
# # # # # # # # # # # # #     c = np.zeros(len(knots) - order -1)
# # # # # # # # # # # # #     c[i] = 1
# # # # # # # # # # # # #     basis_spline = BSpline(knots, c, order)
# # # # # # # # # # # # #     y_vals = basis_spline(x_vals)
# # # # # # # # # # # # #     plt.plot(x_vals, y_vals, label=f'$B_{{{i},{order}}}(x)$')

# # # # # # # # # # # # # plt.title(f'B-spline Basis Functions of Order {order}')
# # # # # # # # # # # # # plt.xlabel('x')
# # # # # # # # # # # # # plt.ylabel('Basis function value')
# # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # plt.show()










# # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # class DummyKANLinear(torch.nn.Module):
# # # # # # # # # # # # # #     def __init__(self):
# # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # #         self.spline_order = 3
# # # # # # # # # # # # # #         self.spline_weight = torch.nn.Parameter(
# # # # # # # # # # # # # #             torch.tensor([[[0.0, 0.1, 0.4, 0.6, 0.3, -0.2, -0.1, 0.0]]]),
# # # # # # # # # # # # # #             requires_grad=False
# # # # # # # # # # # # # #         )
# # # # # # # # # # # # # #         self.linear_weight = torch.nn.Parameter(torch.tensor([1.5]), requires_grad=False)
# # # # # # # # # # # # # #         self.bias = torch.nn.Parameter(torch.tensor([0.0]), requires_grad=False)

# # # # # # # # # # # # # #     def forward(self, x):
# # # # # # # # # # # # # #         weights = self.spline_weight.detach().cpu().numpy()[0, 0]
# # # # # # # # # # # # # #         order = self.spline_order
# # # # # # # # # # # # # #         n_knots = len(weights) - order

# # # # # # # # # # # # # #         x_min, x_max = -2, 2
# # # # # # # # # # # # # #         inner_knots = np.linspace(x_min, x_max, n_knots - order + 2)
# # # # # # # # # # # # # #         knots = np.concatenate((
# # # # # # # # # # # # # #             np.full(order, x_min),
# # # # # # # # # # # # # #             inner_knots,
# # # # # # # # # # # # # #             np.full(order, x_max)
# # # # # # # # # # # # # #         ))
# # # # # # # # # # # # # #         activation_spline = BSpline(knots, weights, order)

# # # # # # # # # # # # # #         lin = self.linear_weight * x + self.bias
# # # # # # # # # # # # # #         lin_np = lin.detach().cpu().numpy()
# # # # # # # # # # # # # #         out_np = activation_spline(lin_np)
# # # # # # # # # # # # # #         out = torch.from_numpy(out_np).to(x.device).float()
# # # # # # # # # # # # # #         return out, knots, weights, order

# # # # # # # # # # # # # # def print_bspline_formula(knots, weights, order):
# # # # # # # # # # # # # #     n = len(weights)
# # # # # # # # # # # # # #     terms = []
# # # # # # # # # # # # # #     for i in range(n):
# # # # # # # # # # # # # #         # به دلیل پیچیدگی نمادگذاری B-spline، ساده می‌نویسیم B_i,k(x)
# # # # # # # # # # # # # #         terms.append(f"{weights[i]:.3f} * B_{{{i},{order}}}(x)")
# # # # # # # # # # # # # #     formula = "f(x) = " + " + ".join(terms)
# # # # # # # # # # # # # #     print("Learned activation function formula:")
# # # # # # # # # # # # # #     print(formula)

# # # # # # # # # # # # # # # داده ورودی
# # # # # # # # # # # # # # x_input = torch.linspace(-2, 2, 500)
# # # # # # # # # # # # # # model = DummyKANLinear()
# # # # # # # # # # # # # # output, knots, weights, order = model(x_input)

# # # # # # # # # # # # # # print_bspline_formula(knots, weights, order)

# # # # # # # # # # # # # # # رسم تابع فعال‌سازی یادگرفته شده
# # # # # # # # # # # # # # activation_spline = BSpline(knots, weights, order)
# # # # # # # # # # # # # # x_vals = np.linspace(-2, 2, 500)
# # # # # # # # # # # # # # y_vals = activation_spline(x_vals)

# # # # # # # # # # # # # # plt.plot(x_vals, y_vals, label="Learned Activation Function")
# # # # # # # # # # # # # # plt.title("KANLinear Learned Activation Function via B-spline")
# # # # # # # # # # # # # # plt.xlabel("Input")
# # # # # # # # # # # # # # plt.ylabel("Activation output")
# # # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # plt.show()














# # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # # # مدل فرضی KANLinear با تابع فعال‌سازی B-spline یادگرفته شده
# # # # # # # # # # # # # # # class DummyKANLinear(torch.nn.Module):
# # # # # # # # # # # # # # #     def __init__(self):
# # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # #         self.spline_order = 3
# # # # # # # # # # # # # # #         self.spline_weight = torch.nn.Parameter(
# # # # # # # # # # # # # # #             torch.tensor([[[0.0, 0.1, 0.4, 0.6, 0.3, -0.2, -0.1, 0.0]]]),
# # # # # # # # # # # # # # #             requires_grad=False
# # # # # # # # # # # # # # #         )
# # # # # # # # # # # # # # #         # وزن خطی فرضی برای اعمال به ورودی
# # # # # # # # # # # # # # #         self.linear_weight = torch.nn.Parameter(torch.tensor([1.5]), requires_grad=False)
# # # # # # # # # # # # # # #         self.bias = torch.nn.Parameter(torch.tensor([0.0]), requires_grad=False)

# # # # # # # # # # # # # # #     def forward(self, x):
# # # # # # # # # # # # # # #         # تبدیل x به B-spline فعال‌سازی
# # # # # # # # # # # # # # #         weights = self.spline_weight.detach().cpu().numpy()[0, 0]
# # # # # # # # # # # # # # #         order = self.spline_order
# # # # # # # # # # # # # # #         n_knots = len(weights) - order

# # # # # # # # # # # # # # #         x_min, x_max = -2, 2
# # # # # # # # # # # # # # #         inner_knots = np.linspace(x_min, x_max, n_knots - order + 2)
# # # # # # # # # # # # # # #         knots = np.concatenate((
# # # # # # # # # # # # # # #             np.full(order, x_min),
# # # # # # # # # # # # # # #             inner_knots,
# # # # # # # # # # # # # # #             np.full(order, x_max)
# # # # # # # # # # # # # # #         ))
# # # # # # # # # # # # # # #         activation_spline = BSpline(knots, weights, order)

# # # # # # # # # # # # # # #         # اعمال تابع فعال‌سازی روی (linear_weight * x + bias)
# # # # # # # # # # # # # # #         lin = self.linear_weight * x + self.bias

# # # # # # # # # # # # # # #         # توجه: تابع BSpline روی numpy کار می‌کند، پس تبدیل torch -> numpy و برعکس لازم است
# # # # # # # # # # # # # # #         lin_np = lin.detach().cpu().numpy()
# # # # # # # # # # # # # # #         out_np = activation_spline(lin_np)
# # # # # # # # # # # # # # #         out = torch.from_numpy(out_np).to(x.device).float()
# # # # # # # # # # # # # # #         return out

# # # # # # # # # # # # # # # # ساخت داده ورودی سینوسی
# # # # # # # # # # # # # # # x_input = torch.linspace(-2, 2, 500)

# # # # # # # # # # # # # # # model = DummyKANLinear()
# # # # # # # # # # # # # # # output = model(x_input)

# # # # # # # # # # # # # # # # رسم ورودی و خروجی مدل
# # # # # # # # # # # # # # # plt.figure(figsize=(10, 5))
# # # # # # # # # # # # # # # plt.plot(x_input.numpy(), output.detach().numpy(), label="Model output (activated)")
# # # # # # # # # # # # # # # plt.plot(x_input.numpy(), x_input.numpy() * model.linear_weight.item(), label="Linear input (before activation)", linestyle="--")
# # # # # # # # # # # # # # # plt.title("Model Output vs Linear Input")
# # # # # # # # # # # # # # # plt.xlabel("Input")
# # # # # # # # # # # # # # # plt.ylabel("Output")
# # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # # # plt.savefig("model_output_vs_linear_input.png")
# # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # print("Plot saved as model_output_vs_linear_input.png")

# # # # # # # # # # # # # # # # رسم تابع فعال‌سازی یادگرفته شده (مثل قبل)
# # # # # # # # # # # # # # # weights = model.spline_weight.detach().cpu().numpy()[0, 0]
# # # # # # # # # # # # # # # order = model.spline_order
# # # # # # # # # # # # # # # n_knots = len(weights) - order
# # # # # # # # # # # # # # # x_min, x_max = -2, 2
# # # # # # # # # # # # # # # inner_knots = np.linspace(x_min, x_max, n_knots - order + 2)
# # # # # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # # # # #     np.full(order, x_min),
# # # # # # # # # # # # # # #     inner_knots,
# # # # # # # # # # # # # # #     np.full(order, x_max)
# # # # # # # # # # # # # # # ))
# # # # # # # # # # # # # # # activation_spline = BSpline(knots, weights, order)
# # # # # # # # # # # # # # # x_vals = np.linspace(x_min, x_max, 500)
# # # # # # # # # # # # # # # y_vals = activation_spline(x_vals)

# # # # # # # # # # # # # # # plt.plot(x_vals, y_vals, label="Learned Activation Function")
# # # # # # # # # # # # # # # plt.title("KANLinear Learned Activation Function via B-spline")
# # # # # # # # # # # # # # # plt.xlabel("Input")
# # # # # # # # # # # # # # # plt.ylabel("Activation output")
# # # # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # plt.savefig("learned_activation_function.png")
# # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # print("Activation function plot saved as learned_activation_function.png")







# # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # # # # مدل نمونه فرضی
# # # # # # # # # # # # # # # # class DummyKANLinear(torch.nn.Module):
# # # # # # # # # # # # # # # #     def __init__(self):
# # # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # # #         self.spline_order = 3
# # # # # # # # # # # # # # # #         self.spline_weight = torch.nn.Parameter(
# # # # # # # # # # # # # # # #             torch.tensor([[[0.0, 0.1, 0.4, 0.6, 0.3, -0.2, -0.1, 0.0]]]),
# # # # # # # # # # # # # # # #             requires_grad=False
# # # # # # # # # # # # # # # #         )

# # # # # # # # # # # # # # # # model = DummyKANLinear()

# # # # # # # # # # # # # # # # # استخراج وزن ها (spline coefficients)
# # # # # # # # # # # # # # # # weights = model.spline_weight.detach().cpu().numpy()[0, 0]

# # # # # # # # # # # # # # # # order = model.spline_order
# # # # # # # # # # # # # # # # n_knots = len(weights) - order

# # # # # # # # # # # # # # # # x_min, x_max = -2, 2
# # # # # # # # # # # # # # # # inner_knots = np.linspace(x_min, x_max, n_knots - order + 2)
# # # # # # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # # # # # #     np.full(order, x_min),
# # # # # # # # # # # # # # # #     inner_knots,
# # # # # # # # # # # # # # # #     np.full(order, x_max)
# # # # # # # # # # # # # # # # ))

# # # # # # # # # # # # # # # # activation_spline = BSpline(knots, weights, order)

# # # # # # # # # # # # # # # # x_vals = np.linspace(x_min, x_max, 500)
# # # # # # # # # # # # # # # # y_vals = activation_spline(x_vals)

# # # # # # # # # # # # # # # # plt.plot(x_vals, y_vals, label="Learned Activation Function")
# # # # # # # # # # # # # # # # plt.title("KANLinear Learned Activation Function via B-spline")
# # # # # # # # # # # # # # # # plt.xlabel("Input")
# # # # # # # # # # # # # # # # plt.ylabel("Activation output")
# # # # # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # # # # plt.legend()

# # # # # # # # # # # # # # # # # ذخیره نمودار در فایل
# # # # # # # # # # # # # # # # plt.savefig("learned_activation_function.png")

# # # # # # # # # # # # # # # # # نمایش نمودار
# # # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # # print("Plot saved as learned_activation_function.png")















# # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # # # # # فرض می‌کنیم model.layers[0] یک KANLinear هست که قبلا آموزش دیده و داریم
# # # # # # # # # # # # # # # # # # من اینجا یه مدل فرضی میسازم فقط برای نمونه

# # # # # # # # # # # # # # # # # class DummyKANLinear(torch.nn.Module):
# # # # # # # # # # # # # # # # #     def __init__(self):
# # # # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # # # #         # فرضی: spline_order=3, 8 نقطه‌ی پایه spline_weight شکل (1, 1, 8)
# # # # # # # # # # # # # # # # #         self.spline_order = 3
# # # # # # # # # # # # # # # # #         # وزن‌ها رو به صورت tensor با قابلیت grad=False می‌سازیم
# # # # # # # # # # # # # # # # #         self.spline_weight = torch.nn.Parameter(torch.tensor([[[0.0, 0.1, 0.4, 0.6, 0.3, -0.2, -0.1, 0.0]]]), requires_grad=False)

# # # # # # # # # # # # # # # # # # مدل نمونه
# # # # # # # # # # # # # # # # # model = DummyKANLinear()

# # # # # # # # # # # # # # # # # # استخراج ضرایب spline_weight (مثلا لایه 0، اولین کانال و اولین فیچر)
# # # # # # # # # # # # # # # # # weights = model.spline_weight.detach().cpu().numpy()[0, 0]

# # # # # # # # # # # # # # # # # # درجه spline
# # # # # # # # # # # # # # # # # order = model.spline_order

# # # # # # # # # # # # # # # # # # تعداد نقاط پایه spline
# # # # # # # # # # # # # # # # # n_knots = len(weights) - order

# # # # # # # # # # # # # # # # # # تعریف grid نقاط گره
# # # # # # # # # # # # # # # # # # برای مثال، بازه [-2, 2] تقسیم شده به تعداد n_knots + 2*order (تا پایه‌های B-spline کامل تشکیل شود)
# # # # # # # # # # # # # # # # # # (scipy BSpline نیاز به knots با طول = n_knots + order + 1 داره)

# # # # # # # # # # # # # # # # # # به طور معمول گره‌ها (knots) را به صورت مرتب و تکراری در ابتدا و انتها قرار می‌دهند
# # # # # # # # # # # # # # # # # # برای درجه 3، ابتدای گره ها 3 بار تکرار و انتهای گره ها 3 بار تکرار
# # # # # # # # # # # # # # # # # x_min, x_max = -2, 2
# # # # # # # # # # # # # # # # # inner_knots = np.linspace(x_min, x_max, n_knots - order + 2)  # نقاط داخلی گره
# # # # # # # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # # # # # # #     np.full(order, x_min),  # تکرار x_min به تعداد order
# # # # # # # # # # # # # # # # #     inner_knots,
# # # # # # # # # # # # # # # # #     np.full(order, x_max)   # تکرار x_max به تعداد order
# # # # # # # # # # # # # # # # # ))

# # # # # # # # # # # # # # # # # # ساخت BSpline با ضرایب وزن ها (weights) و knots و درجه order
# # # # # # # # # # # # # # # # # # این تابع، تابع فعال‌سازی یادگرفته شده است
# # # # # # # # # # # # # # # # # activation_spline = BSpline(knots, weights, order)

# # # # # # # # # # # # # # # # # # حالا تابع را روی بازه می‌کشیم
# # # # # # # # # # # # # # # # # x_vals = np.linspace(x_min, x_max, 500)
# # # # # # # # # # # # # # # # # y_vals = activation_spline(x_vals)

# # # # # # # # # # # # # # # # # # رسم نمودار تابع فعال‌سازی
# # # # # # # # # # # # # # # # # plt.plot(x_vals, y_vals, label="Learned Activation Function")
# # # # # # # # # # # # # # # # # plt.title("KANLinear Learned Activation Function via B-spline")
# # # # # # # # # # # # # # # # # plt.xlabel("Input")
# # # # # # # # # # # # # # # # # plt.ylabel("Activation output")
# # # # # # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # plt.show()











# # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # import torch.nn as nn
# # # # # # # # # # # # # # # # # import torch.optim as optim
# # # # # # # # # # # # # # # # # from efficient_kan.kan import KANLinear  # فرض کردم این لایبرری نصب و import شده

# # # # # # # # # # # # # # # # # # تعریف مدل با ۲ لایه KANLinear
# # # # # # # # # # # # # # # # # class MyModel(nn.Module):
# # # # # # # # # # # # # # # # #     def __init__(self):
# # # # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # # # #         self.layers = nn.ModuleList([
# # # # # # # # # # # # # # # # #             KANLinear(5, 10, spline_order=3),  # ورودی 5 و خروجی 10
# # # # # # # # # # # # # # # # #             KANLinear(10, 1, spline_order=3)   # ورودی 10 و خروجی 1
# # # # # # # # # # # # # # # # #         ])

# # # # # # # # # # # # # # # # #     def forward(self, x):
# # # # # # # # # # # # # # # # #         x = self.layers[0](x)
# # # # # # # # # # # # # # # # #         x = self.layers[1](x)
# # # # # # # # # # # # # # # # #         return x

# # # # # # # # # # # # # # # # # # داده مصنوعی
# # # # # # # # # # # # # # # # # x = torch.randn(100, 5)  # 100 نمونه، 5 ویژگی
# # # # # # # # # # # # # # # # # y = torch.randn(100, 1)  # 100 برچسب

# # # # # # # # # # # # # # # # # model = MyModel()
# # # # # # # # # # # # # # # # # optimizer = optim.Adam(model.parameters(), lr=0.01)
# # # # # # # # # # # # # # # # # criterion = nn.MSELoss()

# # # # # # # # # # # # # # # # # # آموزش ساده
# # # # # # # # # # # # # # # # # for epoch in range(10):
# # # # # # # # # # # # # # # # #     optimizer.zero_grad()
# # # # # # # # # # # # # # # # #     output = model(x)
# # # # # # # # # # # # # # # # #     loss = criterion(output, y)
# # # # # # # # # # # # # # # # #     loss.backward()
# # # # # # # # # # # # # # # # #     optimizer.step()
# # # # # # # # # # # # # # # # #     print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

# # # # # # # # # # # # # # # # # # بررسی ویژگی spline_weight با detach قبل از تبدیل به numpy
# # # # # # # # # # # # # # # # # w1 = model.layers[0].spline_weight[0, 0].detach().cpu().numpy()
# # # # # # # # # # # # # # # # # print("Layer 0 spline_weight slice:", w1)

# # # # # # # # # # # # # # # # # # بررسی حساسیت خروجی نسبت به ورودی
# # # # # # # # # # # # # # # # # x_test = x[0:1].clone().requires_grad_(True)  # یک نمونه با گراد فعال
# # # # # # # # # # # # # # # # # output_test = model(x_test)
# # # # # # # # # # # # # # # # # output_test.backward()

# # # # # # # # # # # # # # # # # print("Input feature sensitivities:", x_test.grad.abs().squeeze())

# # # # # # # # # # # # # # # # # # تغییر یک ویژگی و مشاهده تغییر خروجی
# # # # # # # # # # # # # # # # # with torch.no_grad():
# # # # # # # # # # # # # # # # #     orig_output = model(x[0:1]).item()
# # # # # # # # # # # # # # # # #     x_test_perturbed = x[0:1].clone()
# # # # # # # # # # # # # # # # #     x_test_perturbed[0, 0] += 1.0  # افزایش اولین ویژگی
# # # # # # # # # # # # # # # # #     new_output = model(x_test_perturbed).item()

# # # # # # # # # # # # # # # # # print("Output with original input:", orig_output)
# # # # # # # # # # # # # # # # # print("Output with increased first input feature:", new_output)





# # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # import torch.nn as nn
# # # # # # # # # # # # # # # # # # import torch.optim as optim
# # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt

# # # # # # # # # # # # # # # # # # from efficient_kan.kan import KANLinear

# # # # # # # # # # # # # # # # # # class SimpleKANModel(nn.Module):
# # # # # # # # # # # # # # # # # #     def __init__(self, input_dim, hidden_dim, output_dim):
# # # # # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # # # # #         self.layers = nn.ModuleList([
# # # # # # # # # # # # # # # # # #             KANLinear(input_dim, hidden_dim),
# # # # # # # # # # # # # # # # # #             KANLinear(hidden_dim, output_dim)
# # # # # # # # # # # # # # # # # #         ])
    
# # # # # # # # # # # # # # # # # #     def forward(self, x):
# # # # # # # # # # # # # # # # # #         for layer in self.layers:
# # # # # # # # # # # # # # # # # #             x = layer(x)
# # # # # # # # # # # # # # # # # #         return x

# # # # # # # # # # # # # # # # # # # ساخت مدل
# # # # # # # # # # # # # # # # # # model = SimpleKANModel(input_dim=5, hidden_dim=10, output_dim=1)

# # # # # # # # # # # # # # # # # # # داده نمونه
# # # # # # # # # # # # # # # # # # x = torch.randn(64, 5, requires_grad=True)  # توجه: requires_grad=True برای مشتق‌گیری
# # # # # # # # # # # # # # # # # # y = torch.randn(64, 1)

# # # # # # # # # # # # # # # # # # criterion = nn.MSELoss()
# # # # # # # # # # # # # # # # # # optimizer = optim.Adam(model.parameters(), lr=0.01)

# # # # # # # # # # # # # # # # # # # آموزش کوتاه مدل
# # # # # # # # # # # # # # # # # # model.train()
# # # # # # # # # # # # # # # # # # for epoch in range(10):
# # # # # # # # # # # # # # # # # #     optimizer.zero_grad()
# # # # # # # # # # # # # # # # # #     output = model(x)
# # # # # # # # # # # # # # # # # #     loss = criterion(output, y)
# # # # # # # # # # # # # # # # # #     loss.backward()
# # # # # # # # # # # # # # # # # #     optimizer.step()
# # # # # # # # # # # # # # # # # #     print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

# # # # # # # # # # # # # # # # # # # تحلیل حساسیت: مشتق خروجی نسبت به ورودی‌ها
# # # # # # # # # # # # # # # # # # model.eval()
# # # # # # # # # # # # # # # # # # x.requires_grad_()  # مطمئن می‌شویم گرادیان محاسبه شود
# # # # # # # # # # # # # # # # # # output = model(x)
# # # # # # # # # # # # # # # # # # output_sum = output.sum()  # جمع کل خروجی‌ها برای مشتق‌گیری ساده
# # # # # # # # # # # # # # # # # # output_sum.backward()

# # # # # # # # # # # # # # # # # # # گرادیان ورودی‌ها (حساسیت)
# # # # # # # # # # # # # # # # # # sensitivities = x.grad.abs().mean(dim=0)  # میانگین حساسیت هر ورودی روی کل batch
# # # # # # # # # # # # # # # # # # print("Input feature sensitivities:", sensitivities)

# # # # # # # # # # # # # # # # # # plt.figure()
# # # # # # # # # # # # # # # # # # plt.bar(range(len(sensitivities)), sensitivities.detach().cpu().numpy())
# # # # # # # # # # # # # # # # # # plt.xlabel("Input feature index")
# # # # # # # # # # # # # # # # # # plt.ylabel("Average sensitivity (|dOutput/dInput|)")
# # # # # # # # # # # # # # # # # # plt.title("Sensitivity of output wrt each input feature")
# # # # # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # # # # # همچنین می‌توانیم تغییرات spline_weight لایه اول نسبت به ورودی‌ها بررسی کنیم
# # # # # # # # # # # # # # # # # # # اینجا به عنوان نمونه مقدار spline_weight لایه اول را برای ورودی اول در دو حالت با ورودی های متفاوت مقایسه می‌کنیم

# # # # # # # # # # # # # # # # # # with torch.no_grad():
# # # # # # # # # # # # # # # # # #     x1 = torch.randn(1, 5)
# # # # # # # # # # # # # # # # # #     x2 = x1.clone()
# # # # # # # # # # # # # # # # # #     x2[0, 0] += 1.0  # افزایش ورودی اول

# # # # # # # # # # # # # # # # # #     out1 = model(x1)
# # # # # # # # # # # # # # # # # #     out2 = model(x2)

# # # # # # # # # # # # # # # # # # print("Output with original input:", out1.item())
# # # # # # # # # # # # # # # # # # print("Output with increased first input feature:", out2.item())

# # # # # # # # # # # # # # # # # # # استخراج spline_weight لایه اول (اولین نورون و ورودی اول)
# # # # # # # # # # # # # # # # # # w1 = model.layers[0].spline_weight[0, 0].cpu().numpy()

# # # # # # # # # # # # # # # # # # plt.figure()
# # # # # # # # # # # # # # # # # # plt.title("Spline weights (layer 0, neuron 0, input 0)")
# # # # # # # # # # # # # # # # # # plt.plot(w1, marker='o')
# # # # # # # # # # # # # # # # # # plt.xlabel("Spline coefficient index")
# # # # # # # # # # # # # # # # # # plt.ylabel("Weight value")
# # # # # # # # # # # # # # # # # # plt.grid(True)
# # # # # # # # # # # # # # # # # # plt.show()



# # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # import torch.nn as nn
# # # # # # # # # # # # # # # # # # # import torch.optim as optim
# # # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt

# # # # # # # # # # # # # # # # # # # from efficient_kan.kan import KANLinear

# # # # # # # # # # # # # # # # # # # # تعریف مدل ساده KAN
# # # # # # # # # # # # # # # # # # # class SimpleKANModel(nn.Module):
# # # # # # # # # # # # # # # # # # #     def __init__(self, input_dim, hidden_dim, output_dim):
# # # # # # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # # # # # #         self.layers = nn.ModuleList([
# # # # # # # # # # # # # # # # # # #             KANLinear(input_dim, hidden_dim),
# # # # # # # # # # # # # # # # # # #             KANLinear(hidden_dim, output_dim)
# # # # # # # # # # # # # # # # # # #         ])
    
# # # # # # # # # # # # # # # # # # #     def forward(self, x):
# # # # # # # # # # # # # # # # # # #         for layer in self.layers:
# # # # # # # # # # # # # # # # # # #             x = layer(x)
# # # # # # # # # # # # # # # # # # #         return x

# # # # # # # # # # # # # # # # # # # # ساخت مدل
# # # # # # # # # # # # # # # # # # # model = SimpleKANModel(input_dim=5, hidden_dim=10, output_dim=1)

# # # # # # # # # # # # # # # # # # # # داده نمونه
# # # # # # # # # # # # # # # # # # # x = torch.randn(64, 5)  # batch=64, input_dim=5
# # # # # # # # # # # # # # # # # # # y = torch.randn(64, 1)

# # # # # # # # # # # # # # # # # # # # تعریف loss و optimizer
# # # # # # # # # # # # # # # # # # # criterion = nn.MSELoss()
# # # # # # # # # # # # # # # # # # # optimizer = optim.Adam(model.parameters(), lr=0.01)

# # # # # # # # # # # # # # # # # # # # آموزش ساده (10 epoch)
# # # # # # # # # # # # # # # # # # # model.train()
# # # # # # # # # # # # # # # # # # # for epoch in range(10):
# # # # # # # # # # # # # # # # # # #     optimizer.zero_grad()
# # # # # # # # # # # # # # # # # # #     output = model(x)
# # # # # # # # # # # # # # # # # # #     loss = criterion(output, y)
# # # # # # # # # # # # # # # # # # #     loss.backward()
# # # # # # # # # # # # # # # # # # #     optimizer.step()
# # # # # # # # # # # # # # # # # # #     print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

# # # # # # # # # # # # # # # # # # # # استخراج و ترسیم spline_weight هر لایه
# # # # # # # # # # # # # # # # # # # for i, layer in enumerate(model.layers):
# # # # # # # # # # # # # # # # # # #     weights = layer.spline_weight.detach().cpu()  # Tensor (shape: depends on layer)
# # # # # # # # # # # # # # # # # # #     print(f"\nLayer {i} spline_weight shape: {weights.shape}")

# # # # # # # # # # # # # # # # # # #     # چون spline_weight ابعاد زیادی داره، فرض می‌کنیم وزن‌ها رو فقط برای اولین نورون در نظر می‌گیریم (برای مثال)
# # # # # # # # # # # # # # # # # # #     # shape معمولا: (out_features, in_features, spline_order + 1)
# # # # # # # # # # # # # # # # # # #     # ترسیم ضرایب spline_order + 1 برای اولین نورون و اولین ورودی
# # # # # # # # # # # # # # # # # # #     first_out = weights[0, 0].numpy()  # (spline_order+1,) مثلا (4,)

# # # # # # # # # # # # # # # # # # #     plt.figure()
# # # # # # # # # # # # # # # # # # #     plt.title(f"Layer {i} spline weights for first neuron, first input")
# # # # # # # # # # # # # # # # # # #     plt.plot(first_out, marker='o')
# # # # # # # # # # # # # # # # # # #     plt.xlabel("Spline coefficient index")
# # # # # # # # # # # # # # # # # # #     plt.ylabel("Weight value")
# # # # # # # # # # # # # # # # # # #     plt.grid(True)
# # # # # # # # # # # # # # # # # # #     plt.show()



# # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # import torch.nn as nn
# # # # # # # # # # # # # # # # # # # # import torch.optim as optim

# # # # # # # # # # # # # # # # # # # # # فرض می‌کنیم efficient_kan نصب شده و از اونجا ایمپورت می‌کنیم
# # # # # # # # # # # # # # # # # # # # from efficient_kan.kan import KANLinear

# # # # # # # # # # # # # # # # # # # # # تعریف مدل ساده 2 لایه KAN
# # # # # # # # # # # # # # # # # # # # class SimpleKANModel(nn.Module):
# # # # # # # # # # # # # # # # # # # #     def __init__(self, input_dim, hidden_dim, output_dim):
# # # # # # # # # # # # # # # # # # # #         super().__init__()
# # # # # # # # # # # # # # # # # # # #         self.layers = nn.ModuleList([
# # # # # # # # # # # # # # # # # # # #             KANLinear(input_dim, hidden_dim),
# # # # # # # # # # # # # # # # # # # #             KANLinear(hidden_dim, output_dim)
# # # # # # # # # # # # # # # # # # # #         ])
    
# # # # # # # # # # # # # # # # # # # #     def forward(self, x):
# # # # # # # # # # # # # # # # # # # #         for layer in self.layers:
# # # # # # # # # # # # # # # # # # # #             x = layer(x)
# # # # # # # # # # # # # # # # # # # #         return x

# # # # # # # # # # # # # # # # # # # # # ساخت مدل
# # # # # # # # # # # # # # # # # # # # model = SimpleKANModel(input_dim=5, hidden_dim=10, output_dim=1)

# # # # # # # # # # # # # # # # # # # # # نمونه داده ورودی
# # # # # # # # # # # # # # # # # # # # x = torch.randn(8, 5)  # batch=8, features=5
# # # # # # # # # # # # # # # # # # # # y = torch.randn(8, 1)  # خروجی هدف

# # # # # # # # # # # # # # # # # # # # # تعریف loss و optimizer
# # # # # # # # # # # # # # # # # # # # criterion = nn.MSELoss()
# # # # # # # # # # # # # # # # # # # # optimizer = optim.Adam(model.parameters(), lr=0.01)

# # # # # # # # # # # # # # # # # # # # # یک مرحله آموزش خیلی ساده
# # # # # # # # # # # # # # # # # # # # model.train()
# # # # # # # # # # # # # # # # # # # # optimizer.zero_grad()
# # # # # # # # # # # # # # # # # # # # output = model(x)
# # # # # # # # # # # # # # # # # # # # loss = criterion(output, y)
# # # # # # # # # # # # # # # # # # # # loss.backward()
# # # # # # # # # # # # # # # # # # # # optimizer.step()

# # # # # # # # # # # # # # # # # # # # print("\n=== پارامترهای تفسیرپذیری هر لایه ===")

# # # # # # # # # # # # # # # # # # # # # خواندن پارامتر spline از هر لایه (تفسیر پذیری)
# # # # # # # # # # # # # # # # # # # # for i, layer in enumerate(model.layers):
# # # # # # # # # # # # # # # # # # # #     print(f"\nLayer {i}:")
# # # # # # # # # # # # # # # # # # # #     print(f"  spline_order = {layer.spline_order}")
# # # # # # # # # # # # # # # # # # # #     print(f"  spline_weight shape = {layer.spline_weight.shape}")
# # # # # # # # # # # # # # # # # # # #     print(f"  spline_weight (نمونه مقادیر):\n{layer.spline_weight.data}")

# # # # # # # # # # # # # # # # # # # #     # اگر بخوای می‌تونی ضرایب spline رو هم به صورت numpy برداری برای تحلیل بیرون بریزی:
# # # # # # # # # # # # # # # # # # # #     weights_np = layer.spline_weight.detach().cpu().numpy()
# # # # # # # # # # # # # # # # # # # #     # حالا می‌تونی از weights_np برای مصورسازی یا تحلیل بیشتر استفاده کنی




# # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN

# # # # # # # # # # # # # # # # # # # # # # مدل رو می‌سازیم
# # # # # # # # # # # # # # # # # # # # # model = KAN([28*28, 64, 10])

# # # # # # # # # # # # # # # # # # # # # print(model.layers)  # ببینیم لایه‌ها کجا هستند

# # # # # # # # # # # # # # # # # # # # # layer = model.layers[0]

# # # # # # # # # # # # # # # # # # # # # print("Layer type:", type(layer))
# # # # # # # # # # # # # # # # # # # # # print("Attributes:", dir(layer))
# # # # # # # # # # # # # # # # # # # # # print("spline_order:", getattr(layer, "spline_order", None))  # اگر هست چاپ می‌کنیم


# # # # # # # # # # # # # # # # # # # # # # فرض کنیم model از قبل ساخته شده و لایه‌ها در model.layers هستن

# # # # # # # # # # # # # # # # # # # # # for i, layer in enumerate(model.layers):
# # # # # # # # # # # # # # # # # # # # #     print(f"Layer {i} type: {type(layer)}")
# # # # # # # # # # # # # # # # # # # # #     # اگر لایه spline_order داره چاپش کن
# # # # # # # # # # # # # # # # # # # # #     spline_order = getattr(layer, "spline_order", None)
# # # # # # # # # # # # # # # # # # # # #     print(f"Layer {i} spline_order: {spline_order}")


# # # # # # # # # # # # # # # # # # # # # # for i, layer in enumerate(model.layers):
# # # # # # # # # # # # # # # # # # # # # #     spline_order = getattr(layer, "spline_order", None)
# # # # # # # # # # # # # # # # # # # # # #     print(f"Layer {i} spline_order: {spline_order}")


# # # # # # # # # # # # # # # # # # # # # # for name, layer in model.named_children():
# # # # # # # # # # # # # # # # # # # # # #     print(f"Layer name: {name}")
# # # # # # # # # # # # # # # # # # # # # #     print(f"Attributes: {dir(layer)}")
# # # # # # # # # # # # # # # # # # # # # #     print(f"spline_order: {getattr(layer, 'spline_order', None)}")












# # # # # # # # # # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # # # # # # # # # from scipy.interpolate import BSpline
# # # # # # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt

# # # # # # # # # # # # # # # # # # # # # # degree = layer.spline_order  # 3
# # # # # # # # # # # # # # # # # # # # # # weights = layer.spline_weight[neuron_idx].detach().cpu().numpy()  # shape: (num_basis, knot_dim?)

# # # # # # # # # # # # # # # # # # # # # # print("weights.shape:", weights.shape)

# # # # # # # # # # # # # # # # # # # # # # # فرض می‌کنیم weights فقط یک بعد دارد (مثلاً num_basis)
# # # # # # # # # # # # # # # # # # # # # # # اگر نه، باید به یک بعد تبدیل شود، یا مثلا میانگین گرفته شود:
# # # # # # # # # # # # # # # # # # # # # # if weights.ndim > 1:
# # # # # # # # # # # # # # # # # # # # # #     weights = weights.mean(axis=1)  # میانگین وزن‌ها در هر بیس

# # # # # # # # # # # # # # # # # # # # # # num_basis = len(weights)

# # # # # # # # # # # # # # # # # # # # # # # تعریف knots (گره‌ها) برای bspline
# # # # # # # # # # # # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # # # # # # # # # # # #     np.zeros(degree),
# # # # # # # # # # # # # # # # # # # # # #     np.linspace(0, 1, num_basis - degree + 1),
# # # # # # # # # # # # # # # # # # # # # #     np.ones(degree)
# # # # # # # # # # # # # # # # # # # # # # ))

# # # # # # # # # # # # # # # # # # # # # # x_vals = np.linspace(0, 1, 100)

# # # # # # # # # # # # # # # # # # # # # # plt.figure(figsize=(10,6))

# # # # # # # # # # # # # # # # # # # # # # combined = np.zeros_like(x_vals)

# # # # # # # # # # # # # # # # # # # # # # for i in range(num_basis):
# # # # # # # # # # # # # # # # # # # # # #     c = np.zeros(num_basis)
# # # # # # # # # # # # # # # # # # # # # #     c[i] = 1
# # # # # # # # # # # # # # # # # # # # # #     spline = BSpline(knots, c, degree)
# # # # # # # # # # # # # # # # # # # # # #     y_vals = spline(x_vals)
# # # # # # # # # # # # # # # # # # # # # #     plt.plot(x_vals, y_vals, label=f'Basis {i}')
# # # # # # # # # # # # # # # # # # # # # #     combined += weights[i] * y_vals

# # # # # # # # # # # # # # # # # # # # # # plt.title(f'B-spline Basis Functions (degree={degree})')
# # # # # # # # # # # # # # # # # # # # # # plt.xlabel('Input value')
# # # # # # # # # # # # # # # # # # # # # # plt.ylabel('Basis function output')
# # # # # # # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # # # # # # # # plt.figure(figsize=(8,4))
# # # # # # # # # # # # # # # # # # # # # # plt.plot(x_vals, combined, color='red', label='Learned Activation')
# # # # # # # # # # # # # # # # # # # # # # plt.title(f'Combined Activation Function of Neuron {neuron_idx} in Layer {layer_idx}')
# # # # # # # # # # # # # # # # # # # # # # plt.xlabel('Input value')
# # # # # # # # # # # # # # # # # # # # # # plt.ylabel('Activation output')
# # # # # # # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # # # # # # plt.show()













# # # # # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN
# # # # # # # # # # # # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # # # # # # # # # # model = KAN([28*28, 64, 10])
# # # # # # # # # # # # # # # # # # # # # # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # # # # # # # # # # # # # # # # # # # # # model.to(device)

# # # # # # # # # # # # # # # # # # # # # # # layer_idx = 0
# # # # # # # # # # # # # # # # # # # # # # # neuron_idx = 0

# # # # # # # # # # # # # # # # # # # # # # # layer = model.layers[layer_idx]

# # # # # # # # # # # # # # # # # # # # # # # print("Layer attributes:", dir(layer))
# # # # # # # # # # # # # # # # # # # # # # # print("Layer __dict__:", layer.__dict__)

# # # # # # # # # # # # # # # # # # # # # # # weights = layer.spline_weight[neuron_idx].detach().cpu().numpy()

# # # # # # # # # # # # # # # # # # # # # # # degree = 3  # فرض درجه 3
# # # # # # # # # # # # # # # # # # # # # # # num_basis = weights.shape[0]

# # # # # # # # # # # # # # # # # # # # # # # # تعریف knots یکنواخت
# # # # # # # # # # # # # # # # # # # # # # # knots = np.concatenate((
# # # # # # # # # # # # # # # # # # # # # # #     np.zeros(degree),
# # # # # # # # # # # # # # # # # # # # # # #     np.linspace(0, 1, num_basis - degree + 1),
# # # # # # # # # # # # # # # # # # # # # # #     np.ones(degree)
# # # # # # # # # # # # # # # # # # # # # # # ))

# # # # # # # # # # # # # # # # # # # # # # # plt.figure(figsize=(10,6))
# # # # # # # # # # # # # # # # # # # # # # # for i in range(num_basis):
# # # # # # # # # # # # # # # # # # # # # # #     c = np.zeros(num_basis)
# # # # # # # # # # # # # # # # # # # # # # #     c[i] = 1
# # # # # # # # # # # # # # # # # # # # # # #     spline = BSpline(knots, c, degree)
# # # # # # # # # # # # # # # # # # # # # # #     x_vals = np.linspace(0, 1, 100)
# # # # # # # # # # # # # # # # # # # # # # #     y_vals = spline(x_vals)
# # # # # # # # # # # # # # # # # # # # # # #     plt.plot(x_vals, y_vals, label=f'Basis {i}')

# # # # # # # # # # # # # # # # # # # # # # # plt.title(f'B-spline Basis Functions (degree={degree})')
# # # # # # # # # # # # # # # # # # # # # # # plt.xlabel('Input value')
# # # # # # # # # # # # # # # # # # # # # # # plt.ylabel('Basis function output')
# # # # # # # # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # # # # # # # # # # رسم ترکیب وزن‌ها روی توابع پایه
# # # # # # # # # # # # # # # # # # # # # # # combined = np.zeros(100)
# # # # # # # # # # # # # # # # # # # # # # # for i in range(num_basis):
# # # # # # # # # # # # # # # # # # # # # # #     combined += weights[i] * BSpline(knots, (np.arange(num_basis) == i).astype(float), degree)(x_vals)

# # # # # # # # # # # # # # # # # # # # # # # plt.figure(figsize=(8,4))
# # # # # # # # # # # # # # # # # # # # # # # plt.plot(x_vals, combined, color='red', label='Learned Activation')
# # # # # # # # # # # # # # # # # # # # # # # plt.title(f'Combined Activation Function of Neuron {neuron_idx} in Layer {layer_idx}')
# # # # # # # # # # # # # # # # # # # # # # # plt.xlabel('Input value')
# # # # # # # # # # # # # # # # # # # # # # # plt.ylabel('Activation output')
# # # # # # # # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # # # # # # # plt.show()












# # # # # # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # # # # # # # # # # import numpy as np
# # # # # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN

# # # # # # # # # # # # # # # # # # # # # # # # # مدل را می‌سازیم (فرضاً آموزش داده شده یا وزن‌ها را بارگذاری کردیم)
# # # # # # # # # # # # # # # # # # # # # # # # model = KAN([28*28, 64, 10])
# # # # # # # # # # # # # # # # # # # # # # # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # # # # # # # # # # # # # # # # # # # # # # model.to(device)

# # # # # # # # # # # # # # # # # # # # # # # # # ورودی نمونه: مقادیر بین 0 تا 1 (یا محدوده‌ای که ورودی‌هایت در آن هستند)
# # # # # # # # # # # # # # # # # # # # # # # # x = torch.linspace(0, 1, 100).unsqueeze(1).to(device)  # شکل (100, 1)

# # # # # # # # # # # # # # # # # # # # # # # # # ما فقط می‌خواهیم توابع فعال‌سازی یک لایه و یک نورون را ببینیم
# # # # # # # # # # # # # # # # # # # # # # # # layer_idx = 0
# # # # # # # # # # # # # # # # # # # # # # # # neuron_idx = 0

# # # # # # # # # # # # # # # # # # # # # # # # layer = model.layers[layer_idx]

# # # # # # # # # # # # # # # # # # # # # # # # # وزن‌های B-spline برای نورون انتخاب شده (فرضا shape: [out_features, num_basis])
# # # # # # # # # # # # # # # # # # # # # # # # weights = layer.spline_weight[neuron_idx].detach().cpu().numpy()

# # # # # # # # # # # # # # # # # # # # # # # # # اگر توابع پایه B-spline توسط مدل ارائه شده، فرض کنیم که مدل متدی دارد
# # # # # # # # # # # # # # # # # # # # # # # # # اگر نداره، باید خودمون توابع پایه B-spline را تعریف کنیم یا استخراج کنیم

# # # # # # # # # # # # # # # # # # # # # # # # # در اینجا فرض می‌کنیم توابع پایه B-spline را می‌توان با کد زیر محاسبه کرد
# # # # # # # # # # # # # # # # # # # # # # # # from scipy.interpolate import BSpline

# # # # # # # # # # # # # # # # # # # # # # # # degree = layer.spline_degree  # درجه B-spline، فرض کنیم موجود است
# # # # # # # # # # # # # # # # # # # # # # # # knots = layer.knots.cpu().numpy()  # گره‌ها (knots) - فرض می‌کنیم موجود است

# # # # # # # # # # # # # # # # # # # # # # # # # رسم هر تابع پایه
# # # # # # # # # # # # # # # # # # # # # # # # plt.figure(figsize=(10,6))
# # # # # # # # # # # # # # # # # # # # # # # # for i in range(len(knots) - degree - 1):
# # # # # # # # # # # # # # # # # # # # # # # #     c = np.zeros(len(knots) - degree - 1)
# # # # # # # # # # # # # # # # # # # # # # # #     c[i] = 1
# # # # # # # # # # # # # # # # # # # # # # # #     spline = BSpline(knots, c, degree)
# # # # # # # # # # # # # # # # # # # # # # # #     y = spline(np.linspace(knots[degree], knots[-degree-1], 100))
# # # # # # # # # # # # # # # # # # # # # # # #     plt.plot(np.linspace(knots[degree], knots[-degree-1], 100), y, label=f'Basis {i}')

# # # # # # # # # # # # # # # # # # # # # # # # plt.title(f'B-spline Basis Functions (degree={degree})')
# # # # # # # # # # # # # # # # # # # # # # # # plt.xlabel('Input value')
# # # # # # # # # # # # # # # # # # # # # # # # plt.ylabel('Basis function output')
# # # # # # # # # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # # # # # # # # plt.show()

# # # # # # # # # # # # # # # # # # # # # # # # # حالا وزن‌ها را روی این توابع اعمال می‌کنیم و خروجی ترکیب‌شده نورون را می‌سازیم
# # # # # # # # # # # # # # # # # # # # # # # # combined = np.zeros(100)
# # # # # # # # # # # # # # # # # # # # # # # # for i in range(len(weights)):
# # # # # # # # # # # # # # # # # # # # # # # #     combined += weights[i] * BSpline(knots, (np.arange(len(weights)) == i).astype(float), degree)(np.linspace(knots[degree], knots[-degree-1], 100))

# # # # # # # # # # # # # # # # # # # # # # # # plt.figure(figsize=(8,4))
# # # # # # # # # # # # # # # # # # # # # # # # plt.plot(np.linspace(knots[degree], knots[-degree-1], 100), combined, color='red', label='Learned Activation')
# # # # # # # # # # # # # # # # # # # # # # # # plt.title(f'Combined Activation Function of Neuron {neuron_idx} in Layer {layer_idx}')
# # # # # # # # # # # # # # # # # # # # # # # # plt.xlabel('Input value')
# # # # # # # # # # # # # # # # # # # # # # # # plt.ylabel('Activation output')
# # # # # # # # # # # # # # # # # # # # # # # # plt.legend()
# # # # # # # # # # # # # # # # # # # # # # # # plt.show()






# # # # # # # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN

# # # # # # # # # # # # # # # # # # # # # # # # # # فرض: مدل KAN را با همان ساختار آموزش داده‌ایم یا آن را بارگذاری کرده‌ایم
# # # # # # # # # # # # # # # # # # # # # # # # # model = KAN([28*28, 64, 10])
# # # # # # # # # # # # # # # # # # # # # # # # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # # # # # # # # # # # # # # # # # # # # # # # model.to(device)

# # # # # # # # # # # # # # # # # # # # # # # # # # --- فرضاً مدل را آموزش داده‌ایم یا وزن‌ها را بارگذاری کرده‌ایم ---

# # # # # # # # # # # # # # # # # # # # # # # # # # حالا وزن‌های spline را استخراج و بررسی می‌کنیم
# # # # # # # # # # # # # # # # # # # # # # # # # for layer_idx, layer in enumerate(model.layers):
# # # # # # # # # # # # # # # # # # # # # # # # #     # فرض: هر لایه شامل attribute ای به نام spline_weight است
# # # # # # # # # # # # # # # # # # # # # # # # #     spline_weights = layer.spline_weight.detach().cpu().numpy()
    
# # # # # # # # # # # # # # # # # # # # # # # # #     print(f"Layer {layer_idx} spline weights shape: {spline_weights.shape}")
    
# # # # # # # # # # # # # # # # # # # # # # # # #     # مثلا وزن‌ها را برای اولین نورون رسم کنیم (می‌توانی برای نورون‌های مختلف یا میانگین هم انجام بدهی)
# # # # # # # # # # # # # # # # # # # # # # # # #     plt.figure(figsize=(8,4))
# # # # # # # # # # # # # # # # # # # # # # # # #     for neuron_idx in range(min(5, spline_weights.shape[0])):  # رسم 5 نورون اول یا کمتر
# # # # # # # # # # # # # # # # # # # # # # # # #         plt.plot(spline_weights[neuron_idx], label=f'Neuron {neuron_idx}')
# # # # # # # # # # # # # # # # # # # # # # # # #     plt.title(f'Spline Weights for Layer {layer_idx}')
# # # # # # # # # # # # # # # # # # # # # # # # #     plt.xlabel('Basis Function Index')
# # # # # # # # # # # # # # # # # # # # # # # # #     plt.ylabel('Weight Value')
# # # # # # # # # # # # # # # # # # # # # # # # #     plt.legend()
# # # # # # # # # # # # # # # # # # # # # # # # #     plt.show()



# # # # # # # # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # # # # # # # import torch.nn as nn
# # # # # # # # # # # # # # # # # # # # # # # # # # from tqdm import tqdm

# # # # # # # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN


# # # # # # # # # # # # # # # # # # # # # # # # # # def test_mul():
# # # # # # # # # # # # # # # # # # # # # # # # # #     kan = KAN([2, 2, 1], base_activation=nn.Identity)
# # # # # # # # # # # # # # # # # # # # # # # # # #     optimizer = torch.optim.LBFGS(kan.parameters(), lr=1)
# # # # # # # # # # # # # # # # # # # # # # # # # #     with tqdm(range(100)) as pbar:
# # # # # # # # # # # # # # # # # # # # # # # # # #         for i in pbar:
# # # # # # # # # # # # # # # # # # # # # # # # # #             loss, reg_loss = None, None

# # # # # # # # # # # # # # # # # # # # # # # # # #             def closure():
# # # # # # # # # # # # # # # # # # # # # # # # # #                 optimizer.zero_grad()
# # # # # # # # # # # # # # # # # # # # # # # # # #                 x = torch.rand(1024, 2)
# # # # # # # # # # # # # # # # # # # # # # # # # #                 y = kan(x, update_grid=(i % 20 == 0))

# # # # # # # # # # # # # # # # # # # # # # # # # #                 assert y.shape == (1024, 1)
# # # # # # # # # # # # # # # # # # # # # # # # # #                 nonlocal loss, reg_loss
# # # # # # # # # # # # # # # # # # # # # # # # # #                 u = x[:, 0]
# # # # # # # # # # # # # # # # # # # # # # # # # #                 v = x[:, 1]
# # # # # # # # # # # # # # # # # # # # # # # # # #                 loss = nn.functional.mse_loss(y.squeeze(-1), (u + v) / (1 + u * v))
# # # # # # # # # # # # # # # # # # # # # # # # # #                 reg_loss = kan.regularization_loss(1, 0)
# # # # # # # # # # # # # # # # # # # # # # # # # #                 (loss + 1e-5 * reg_loss).backward()
# # # # # # # # # # # # # # # # # # # # # # # # # #                 return loss + reg_loss

# # # # # # # # # # # # # # # # # # # # # # # # # #             optimizer.step(closure)
# # # # # # # # # # # # # # # # # # # # # # # # # #             pbar.set_postfix(mse_loss=loss.item(), reg_loss=reg_loss.item())
# # # # # # # # # # # # # # # # # # # # # # # # # #     for layer in kan.layers:
# # # # # # # # # # # # # # # # # # # # # # # # # #         print(layer.spline_weight)











# # # # # # # # # # # # # # # # # # # # # # # # # # # import efficient_kan
# # # # # # # # # # # # # # # # # # # # # # # # # # # import inspect

# # # # # # # # # # # # # # # # # # # # # # # # # # # print(f"--- بررسی محتویات کتابخانه efficient_kan ---")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # dir() لیستی از تمام نام‌های موجود در یک ماژول را برمی‌گرداند.
# # # # # # # # # # # # # # # # # # # # # # # # # # # attributes = dir(efficient_kan)
# # # # # # # # # # # # # # # # # # # # # # # # # # # print("\nویژگی‌ها و توابع موجود در سطح بالای ماژول:")
# # # # # # # # # # # # # # # # # # # # # # # # # # # print([attr for attr in attributes if not attr.startswith('__')])

# # # # # # # # # # # # # # # # # # # # # # # # # # # # حالا بررسی می‌کنیم که آیا تابع plot یا symbolic در جایی وجود دارد یا خیر
# # # # # # # # # # # # # # # # # # # # # # # # # # # # معمولاً توابع کمکی به خود کلاس اصلی اضافه می‌شوند.
# # # # # # # # # # # # # # # # # # # # # # # # # # # print("\n--- بررسی متدهای موجود در کلاس KAN ---")

# # # # # # # # # # # # # # # # # # # # # # # # # # # kan_methods = [name for name, func in inspect.getmembers(efficient_kan.KAN, inspect.isfunction) if not name.startswith('_')]
# # # # # # # # # # # # # # # # # # # # # # # # # # # print(kan_methods)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # اگر plot و symbolic_formula در لیست بالا باشند، یعنی به صورت متد به کلاس اضافه شده‌اند.








# # # # # # # # # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # Train on MNIST
# # # # # # # # # # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # # # # # # # # # import torch.nn as nn
# # # # # # # # # # # # # # # # # # # # # # # # # # # # import torch.optim as optim
# # # # # # # # # # # # # # # # # # # # # # # # # # # # import torchvision
# # # # # # # # # # # # # # # # # # # # # # # # # # # # import torchvision.transforms as transforms
# # # # # # # # # # # # # # # # # # # # # # # # # # # # from torch.utils.data import DataLoader
# # # # # # # # # # # # # # # # # # # # # # # # # # # # from tqdm import tqdm

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # Load MNIST
# # # # # # # # # # # # # # # # # # # # # # # # # # # # transform = transforms.Compose(
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
# # # # # # # # # # # # # # # # # # # # # # # # # # # # )
# # # # # # # # # # # # # # # # # # # # # # # # # # # # trainset = torchvision.datasets.MNIST(
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     root="./data", train=True, download=True, transform=transform
# # # # # # # # # # # # # # # # # # # # # # # # # # # # )
# # # # # # # # # # # # # # # # # # # # # # # # # # # # valset = torchvision.datasets.MNIST(
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     root="./data", train=False, download=True, transform=transform
# # # # # # # # # # # # # # # # # # # # # # # # # # # # )
# # # # # # # # # # # # # # # # # # # # # # # # # # # # trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # valloader = DataLoader(valset, batch_size=64, shuffle=False)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # Define model
# # # # # # # # # # # # # # # # # # # # # # # # # # # # model = KAN([28 * 28, 64, 10])
# # # # # # # # # # # # # # # # # # # # # # # # # # # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # model.to(device)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # Define optimizer
# # # # # # # # # # # # # # # # # # # # # # # # # # # # optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # Define learning rate scheduler
# # # # # # # # # # # # # # # # # # # # # # # # # # # # scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # Define loss
# # # # # # # # # # # # # # # # # # # # # # # # # # # # criterion = nn.CrossEntropyLoss()
# # # # # # # # # # # # # # # # # # # # # # # # # # # # for epoch in range(10):
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     # Train
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     model.train()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     with tqdm(trainloader) as pbar:
# # # # # # # # # # # # # # # # # # # # # # # # # # # #         for i, (images, labels) in enumerate(pbar):
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             images = images.view(-1, 28 * 28).to(device)
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             optimizer.zero_grad()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             output = model(images)
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             loss = criterion(output, labels.to(device))
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             loss.backward()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             optimizer.step()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             accuracy = (output.argmax(dim=1) == labels.to(device)).float().mean()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             pbar.set_postfix(loss=loss.item(), accuracy=accuracy.item(), lr=optimizer.param_groups[0]['lr'])

# # # # # # # # # # # # # # # # # # # # # # # # # # # #     # Validation
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     model.eval()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     val_loss = 0
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     val_accuracy = 0
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     with torch.no_grad():
# # # # # # # # # # # # # # # # # # # # # # # # # # # #         for images, labels in valloader:
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             images = images.view(-1, 28 * 28).to(device)
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             output = model(images)
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             val_loss += criterion(output, labels.to(device)).item()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             val_accuracy += (
# # # # # # # # # # # # # # # # # # # # # # # # # # # #                 (output.argmax(dim=1) == labels.to(device)).float().mean().item()
# # # # # # # # # # # # # # # # # # # # # # # # # # # #             )
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     val_loss /= len(valloader)
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     val_accuracy /= len(valloader)

# # # # # # # # # # # # # # # # # # # # # # # # # # # #     # Update learning rate
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     scheduler.step()

# # # # # # # # # # # # # # # # # # # # # # # # # # # #     print(
# # # # # # # # # # # # # # # # # # # # # # # # # # # #         f"Epoch {epoch + 1}, Val Loss: {val_loss}, Val Accuracy: {val_accuracy}"
# # # # # # # # # # # # # # # # # # # # # # # # # # # #     )
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # import torch
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # import time
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # from efficient_kan import KAN
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # import matplotlib.pyplot as plt
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # import sympy

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # --- 1. تنظیمات تست ---
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # STEPS = 100  # تعداد گام‌های تمرینی
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # INPUT_DIM = 2
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # HIDDEN_DIM = 5
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # OUTPUT_DIM = 1

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # --- 2. ساخت دیتاست ساختگی با یک فرمول مشخص ---
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # هدف ما این است که مدل فرمول y = sin(pi * x_0) + x_1^2 را یاد بگیرد
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # print("--- ساخت دیتاست با فرمول y = sin(pi * x_0) + x_1^2 ---")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # dataset_size = 1000
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # ورودی x_0 در بازه [-1, 1] و x_1 در بازه [-1, 1]
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # input_data = torch.rand(dataset_size, INPUT_DIM) * 2 - 1
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # محاسبه خروجی بر اساس فرمول
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # target_data = torch.sin(torch.pi * input_data[:, 0:1]) + input_data[:, 1:2]**2

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # --- 3. ساخت مدل KAN و آموزش آن ---
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # print(f"\n--- ساخت و آموزش مدل KAN روی دستگاه {DEVICE.upper()} ---")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # مدل یک لایه مخفی برای یادگیری روابط پیچیده‌تر دارد: [2, 5, 1]
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # model = KAN([INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM]).to(DEVICE)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # انتقال داده به دستگاه
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # input_data = input_data.to(DEVICE)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # target_data = target_data.to(DEVICE)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # حلقه تمرینی
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # start_time = time.time()
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # for step in range(STEPS):
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     optimizer.zero_grad()
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     output = model(input_data)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     loss = torch.mean((output - target_data)**2)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     loss.backward()
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     optimizer.step()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     if (step + 1) % 25 == 0:
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         print(f"Step: {step+1:03d}/{STEPS} | Loss: {loss.item():.6f}")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         scheduler.step()
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # end_time = time.time()
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # print(f"زمان آموزش: {end_time - start_time:.2f} ثانیه")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # --- 4. بررسی قابلیت تفسیرپذیری (Interpretability) ---
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # print("\n--- شروع تحلیل تفسیرپذیری مدل آموزش‌دیده ---")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # در efficient-kan، توابع نمادین مستقیماً از مدل استخراج می‌شوند.
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # نیازی به prune یا auto_symbolic جداگانه نیست.
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # متد .symbolic_formula() فرمول‌های یادگرفته شده را برمی‌گرداند.
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # خروجی یک لیست از لیست‌هاست، هر لیست داخلی برای یک لایه KAN.
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # try:
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # ورودی‌ها را نام‌گذاری می‌کنیم
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     input_vars = [sympy.Symbol(f'x_{i}') for i in range(INPUT_DIM)]
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # استخراج فرمول
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # این متد ممکن است به نسخه خاصی از sympy نیاز داشته باشد
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     symbolic_formulas = model.symbolic_formula(vars=input_vars)[0]

# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("\nفرمول‌های یاد گرفته شده از لایه ورودی به لایه مخفی:")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     for i, formula in enumerate(symbolic_formulas):
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         # هر formula لیستی از فرمول‌ها برای هر نورون خروجی است
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         for j, sub_formula in enumerate(formula):
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #              print(f"  ارتباط (ورودی {j}) -> (مخفی {i}):  h_{i} = {sympy.simplify(sub_formula)}")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # استخراج فرمول نهایی از لایه مخفی به خروجی
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     hidden_vars = [sympy.Symbol(f'h_{i}') for i in range(HIDDEN_DIM)]
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     final_formula_sympy = model.symbolic_formula(vars=hidden_vars)[1][0][0]
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("\nفرمول یاد گرفته شده از لایه مخفی به لایه خروجی:")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print(f"  y = {sympy.simplify(final_formula_sympy)}")
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # تلاش برای ترکیب فرمول‌ها برای به دست آوردن یک معادله کامل (پیشرفته)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("\nتلاش برای ساخت فرمول کامل (y بر حسب x):")
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # جایگزینی h_i ها با فرمول‌های معادلشان از لایه اول
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     full_formula = final_formula_sympy
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     for i, h_var in enumerate(hidden_vars):
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         # ترکیب تمام فرمول‌هایی که به h_i می‌رسند
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         # (در پیاده‌سازی efficient-kan، هر خروجی ترکیبی از تمام ورودی‌هاست)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         h_formula_parts = [symbolic_formulas[i][j] for j in range(INPUT_DIM)]
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         # به دلیل پیچیدگی، فقط یک بخش را نمایش می‌دهیم
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #         # این بخش در عمل بسیار پیچیده می‌شود
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # به دلیل پیچیدگی ترکیب جبری، معمولاً فرمول‌های هر لایه را جداگانه تحلیل می‌کنند.
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # اما می‌توانیم ببینیم که آیا مدل توابع اصلی را یاد گرفته است یا خیر.
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # با نگاه کردن به فرمول‌ها، باید بتوانیم sin و x^2 را تشخیص دهیم.

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # except Exception as e:
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print(f"\n[خطا] استخراج فرمول نمادین با شکست مواجه شد: {e}")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("این قابلیت ممکن است به نسخه‌های خاصی از کتابخانه‌های sympy یا torch وابسته باشد.")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("یک راه جایگزین، رسم توابع فعال‌سازی است.")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # --- 5. رسم توابع فعال‌سازی (یک راه دیگر برای تفسیر) ---
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # print("\n--- رسم توابع فعال‌سازی یاد گرفته شده ---")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # try:
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # رسم توابع فعال‌سازی برای لایه اول
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.figure(figsize=(12, 5))
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     model.plot(layer_idx=0, scale=0.5)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.suptitle("توابع فعال‌سازی لایه اول (ورودی -> مخفی)", fontsize=16)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.show()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     # رسم توابع فعال‌سازی برای لایه دوم
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.figure(figsize=(12, 5))
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     model.plot(layer_idx=1, scale=0.5)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.suptitle("توابع فعال‌سازی لایه دوم (مخفی -> خروجی)", fontsize=16)
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     plt.show()
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("\nنتیجه: ✅ رسم توابع با موفقیت انجام شد.")
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print("در نمودارها به دنبال شکل‌هایی شبیه به sin(x) و x^2 بگردید.")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # except Exception as e:
# # # # # # # # # # # # # # # # # # # # # # # # # # # # #     print(f"\n[خطا] رسم نمودار با شکست مواجه شد: {e}")