# filename: 04_datasets_generator.py

import numpy as np
import os
import shutil
import time
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys
import pandas as pd
from tqdm import tqdm

# --- Main Parameters ---
CONST_LENGTH = 20
BASE_INPUT_DIR = Path('output_data') / 'npy_temp_files'
BASE_OUTPUT_DIR = Path('output_data') / 'final_dataset'

CLASS_LABELS = {
    "voip": 0, "video": 1, "file_transfer": 2, "chat": 3, 
    "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7,
}
CLASS_NAMES_BY_LABEL = {v: k for k, v in CLASS_LABELS.items()}
TARGET_CLASSES = list(CLASS_LABELS.keys())

TEST_SPLIT_RATIO = 0.2
VALIDATION_SPLIT_RATIO = 0.1
RANDOM_STATE = 42

def load_npy_data(base_npy_path, crypto_status_list, target_classes, const_length):
    """Loads all NPY data for a given list of crypto statuses."""
    all_X, all_y = [], []
    for crypto_status in crypto_status_list:
        for class_name in target_classes:
            label = CLASS_LABELS.get(class_name)
            if label is None: continue
            
            npy_file = base_npy_path / class_name / crypto_status / f"{class_name}_{crypto_status}_ode_const_{const_length}.npy"
            if npy_file.is_file():
                try:
                    data = np.load(str(npy_file), allow_pickle=True)
                    if data.ndim == 3 and data.shape[0] > 0:
                        all_X.append(data)
                        all_y.extend([label] * len(data))
                except Exception as e:
                    print(f"    [WARN] Could not load {npy_file}: {e}")
    
    if not all_X: return None, None
    return np.concatenate(all_X, axis=0), np.array(all_y, dtype=int)

def create_and_save_dataset(base_npy_path, output_dir, crypto_status_list, dataset_name, pbar):
    """
    Creates, splits, and saves a complete dataset (train, val, test) for a given configuration.
    """
    pbar.set_postfix_str(f"Processing: {dataset_name}", refresh=True)
    
    X_final, y_final = load_npy_data(base_npy_path, crypto_status_list, TARGET_CLASSES, CONST_LENGTH)
    
    if X_final is None or y_final is None or X_final.shape[0] == 0:
        pbar.write(f"  [WARN] No data found for dataset '{dataset_name}'. Skipping.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Print Class Distribution ---
    pbar.write(f"\n--- Class Distribution for '{dataset_name}' (Total Samples: {len(y_final)}) ---")
    unique_labels, counts = np.unique(y_final, return_counts=True)
    class_dist_data = {"Class Name": [CLASS_NAMES_BY_LABEL.get(lbl, 'Unknown') for lbl in unique_labels], "Sample Count": counts}
    dist_df = pd.DataFrame(class_dist_data).sort_values(by="Sample Count", ascending=False).reset_index(drop=True)
    pbar.write(dist_df.to_markdown(index=False, numalign="center", stralign="center"))

    # --- Split Data ---
    # Stratify only if all classes have enough samples for splitting
    stratify_option = y_final if all(c >= 2 for c in counts) else None
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_final, y_final, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_STATE, stratify=stratify_option)
    
    # Stratify validation split if possible
    unique_tv, counts_tv = np.unique(y_train_val, return_counts=True)
    stratify_option_val = y_train_val if all(c >= 2 for c in counts_tv) else None
    
    val_size_adjusted = VALIDATION_SPLIT_RATIO / (1.0 - TEST_SPLIT_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size_adjusted, random_state=RANDOM_STATE, stratify=stratify_option_val)

    # --- Save Data ---
    base_filename = f"multiclass_{dataset_name}_const_{CONST_LENGTH}"
    np.save(str(output_dir / f"{base_filename}_X_train.npy"), X_train)
    np.save(str(output_dir / f"{base_filename}_y_train.npy"), y_train)
    np.save(str(output_dir / f"{base_filename}_X_val.npy"), X_val)
    np.save(str(output_dir / f"{base_filename}_y_val.npy"), y_val)
    np.save(str(output_dir / f"{base_filename}_X_test.npy"), X_test)
    np.save(str(output_dir / f"{base_filename}_y_test.npy"), y_test)
    pbar.write(f"✅ Successfully saved dataset for '{dataset_name}'")

def generate_final_datasets():
    """
    Main function to generate all final datasets.
    """
    print(f"\n--- [5/5] Starting Final Dataset Generation ---")
    if not BASE_INPUT_DIR.is_dir():
        print("NPY temp directory not found. Skipping this step.")
        return

    if BASE_OUTPUT_DIR.exists():
        print(f"   - Removing old final dataset directory: {BASE_OUTPUT_DIR}")
        shutil.rmtree(BASE_OUTPUT_DIR)
    BASE_OUTPUT_DIR.mkdir(parents=True)

    datasets_to_create = {
        "NonTor": ["NonTor"],
        "Tor": ["Tor"],
        "NonVPN": ["NonVPN"],
        "VPN": ["VPN"],
        "Encrypted_Traffic": ["Tor", "VPN"], # The combined dataset
        "NonEncrypted_Traffic": ["NonTor", "NonVPN"],
        "All": ["Tor", "VPN","NonTor", "NonVPN"]
    }

    with tqdm(total=len(datasets_to_create), desc="[5/5] Generating Datasets", unit="dset", ncols=100) as pbar:
        for name, crypto_list in datasets_to_create.items():
            current_output_subdir = BASE_OUTPUT_DIR / f"dataset_{name}"
            create_and_save_dataset(BASE_INPUT_DIR, current_output_subdir, crypto_list, name, pbar)
            pbar.update(1)

    print(f"\n--- All dataset generation processes complete. ---")
    print(f"Final datasets are located in: '{BASE_OUTPUT_DIR}'")

if __name__ == '__main__':
    start_time = time.time()
    generate_final_datasets()
    end_time = time.time()
    print(f"--- Step 5 finished in {end_time - start_time:.2f} seconds ---")














# import numpy as np
# import os
# from sklearn.model_selection import train_test_split
# from pathlib import Path
# import sys
# import pandas as pd # --- ADDED: For pretty printing the summary ---

# # --- پارامترهای اصلی ---
# CONST_LENGTH = 20
# BASE_INPUT_DIR = Path('output_data') / 'npy_temp_files'
# BASE_OUTPUT_DIR = Path('output_data') / 'final_dataset'

# CLASS_LABELS = {
#     "voip": 0, "video": 1, "file_transfer": 2, "chat": 3, 
#     "browsing": 4, "email": 5, "p2p": 6, "streaming_audio": 7,
# }
# CLASS_NAMES_BY_LABEL = {v: k for k, v in CLASS_LABELS.items()} # --- ADDED ---

# TARGET_CLASSES = list(CLASS_LABELS.keys())
# CRYPTO_STATUS_TO_PROCESS = ["NonVPN", "VPN", "NonTor", "Tor"] 

# TEST_SPLIT_RATIO = 0.2 
# VALIDATION_SPLIT_RATIO = 0.1
# RANDOM_STATE = 42 

# def load_npy_data_for_crypto_status(base_npy_path: Path, crypto_status: str, target_classes: list, const_length: int):
#     all_X_data, all_y_data = [], []
#     print(f"  Loading data for crypto status: {crypto_status}")
#     for class_name in target_classes:
#         label = CLASS_LABELS.get(class_name)
#         if label is None: continue
        
#         npy_file_path = base_npy_path / class_name / crypto_status / f"{class_name}_{crypto_status}_ode_const_{const_length}.npy"
        
#         if npy_file_path.is_file():
#             try:
#                 data = np.load(str(npy_file_path), allow_pickle=True)
#                 if data.ndim == 3 and data.shape[1] == 2 and data.shape[2] == const_length and data.shape[0] > 0:
#                     all_X_data.append(data)
#                     all_y_data.extend([label] * len(data)) 
#                     # --- CHANGE: More informative log ---
#                     print(f"    Loaded {len(data):>6} samples from {class_name:<15} | Path: {npy_file_path.name}")
#                 elif data.shape[0] == 0:
#                     print(f"    WARNING: Data file for {class_name} is empty. Skipping.")
#             except Exception as e:
#                 print(f"    ERROR loading {npy_file_path}: {e}. Skipping.")
#         # No need to print a warning for not found, as the summary will show it.
            
#     if not all_X_data: return None, None
#     return np.concatenate(all_X_data, axis=0), np.array(all_y_data, dtype=int)

# def create_multiclass_dataset(base_npy_path: Path, output_dir: Path, crypto_status_list: list, target_classes: list, const_length: int):
#     print(f"\nCreating multiclass dataset for crypto statuses: {crypto_status_list}")
#     output_dir.mkdir(parents=True, exist_ok=True) 
    
#     combined_X_all_cryptos, combined_y_all_cryptos = [], []
#     for crypto_status in crypto_status_list:
#         X_crypto, y_crypto = load_npy_data_for_crypto_status(base_npy_path, crypto_status, target_classes, const_length)
#         if X_crypto is not None and y_crypto is not None and X_crypto.shape[0] > 0:
#             combined_X_all_cryptos.append(X_crypto)
#             combined_y_all_cryptos.append(y_crypto)

#     if not combined_X_all_cryptos:
#         print(f"No data found for any specified crypto statuses: {crypto_status_list}. Cannot create dataset.")
#         return

#     X_final = np.concatenate(combined_X_all_cryptos, axis=0)
#     y_final = np.concatenate(combined_y_all_cryptos, axis=0)

#     if X_final.shape[0] == 0:
#         print("Final dataset is empty. No files will be saved.")
#         return

#     # --- ADDED: Detailed class distribution summary BEFORE splitting ---
#     print(f"\n--- Class Distribution for '{'_'.join(crypto_status_list)}' (Total Samples: {len(y_final)}) ---")
#     unique_labels, counts = np.unique(y_final, return_counts=True)
#     class_dist_data = {
#         "Class Name": [CLASS_NAMES_BY_LABEL.get(lbl, 'Unknown') for lbl in unique_labels],
#         "Sample Count": counts
#     }
#     dist_df = pd.DataFrame(class_dist_data).sort_values(by="Sample Count", ascending=False).reset_index(drop=True)
#     print(dist_df.to_markdown(index=False, numalign="center", stralign="center"))
#     print("-" * 60)
#     # --- END ADDED ---

#     min_class_count_for_stratify = 2 
#     if any(c < min_class_count_for_stratify for c in counts):
#         print(f"WARNING: Some classes have fewer than {min_class_count_for_stratify} samples. Stratified splitting might fail.")

#     if X_final.shape[0] < min_class_count_for_stratify * len(unique_labels):
#         print("WARNING: Not enough samples to perform a meaningful train/test/val split. Saving all as training data.")
#         X_train, X_val, X_test = X_final, np.array([]).reshape(0, *X_final.shape[1:]), np.array([]).reshape(0, *X_final.shape[1:])
#         y_train, y_val, y_test = y_final, np.array([], dtype=int), np.array([], dtype=int)
#     else:
#         try:
#             X_train_val, X_test, y_train_val, y_test = train_test_split(
#                 X_final, y_final, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_STATE, stratify=y_final)
            
#             unique_train_val_classes, train_val_counts = np.unique(y_train_val, return_counts=True)
#             if any(c < min_class_count_for_stratify for c in train_val_counts):
#                  print("WARNING: Not enough samples in train/val set for stratified validation split. Skipping validation set.")
#                  X_train, X_val, y_train, y_val = X_train_val, np.array([]).reshape(0, *X_train_val.shape[1:]), y_train_val, np.array([], dtype=int)
#             else:
#                 X_train, X_val, y_train, y_val = train_test_split(
#                     X_train_val, y_train_val, test_size=VALIDATION_SPLIT_RATIO, random_state=RANDOM_STATE, stratify=y_train_val)
#         except ValueError as e:
#             print(f"ERROR during train_test_split: {e}. Saving all data as training set.")
#             X_train, X_val, X_test = X_final, np.array([]).reshape(0, *X_final.shape[1:]), np.array([]).reshape(0, *X_final.shape[1:])
#             y_train, y_val, y_test = y_final, np.array([], dtype=int), np.array([], dtype=int)

#     print(f"\nDataset split for {'_'.join(crypto_status_list)}:")
#     print(f"  Training set:   X_train shape {X_train.shape}, y_train shape {y_train.shape}")
#     print(f"  Validation set: X_val shape {X_val.shape}, y_val shape {y_val.shape}")
#     print(f"  Test set:       X_test shape {X_test.shape}, y_test shape {y_test.shape}")

#     crypto_suffix = "_".join(crypto_status_list)
#     base_filename = f"multiclass_{crypto_suffix}_const_{const_length}"

#     np.save(str(output_dir / f"{base_filename}_X_train.npy"), X_train)
#     np.save(str(output_dir / f"{base_filename}_y_train.npy"), y_train)
#     if X_val.size > 0: np.save(str(output_dir / f"{base_filename}_X_val.npy"), X_val) 
#     if y_val.size > 0: np.save(str(output_dir / f"{base_filename}_y_val.npy"), y_val) 
#     if X_test.size > 0: np.save(str(output_dir / f"{base_filename}_X_test.npy"), X_test)
#     if y_test.size > 0: np.save(str(output_dir / f"{base_filename}_y_test.npy"), y_test)
    
#     print(f"\nSuccessfully saved dataset for '{crypto_suffix}' to: {output_dir}")

# if __name__ == '__main__':
#     if not BASE_INPUT_DIR.is_dir():
#         print(f"Error: NPY input directory '{BASE_INPUT_DIR}' not found.")
#         sys.exit(1)
#     BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     for crypto_type in CRYPTO_STATUS_TO_PROCESS:
#         current_output_subdir = BASE_OUTPUT_DIR / f"dataset_{crypto_type}"
#         create_multiclass_dataset(BASE_INPUT_DIR, current_output_subdir, [crypto_type], TARGET_CLASSES, CONST_LENGTH)
    
#     print(f"\n--- Dataset generation process complete. Check folder: {BASE_OUTPUT_DIR} ---")
























# # # 04_datasets_generator.py
# # import numpy as np
# # import os
# # import glob
# # from sklearn.model_selection import train_test_split
# # from pathlib import Path
# # import sys # برای sys.exit در صورت بروز خطای جدی

# # # --- پارامترهای اصلی ---
# # # این مقادیر باید با مقادیر استفاده شده در 03_traffic_csv_converter.py یکسان باشند
# # CONST_LENGTH = 20 # همان MIN_PACKETS_AFTER_OFFSET

# # BASE_INPUT_DIR = Path('output_data') / 'npy_temp_files'
# # BASE_OUTPUT_DIR = Path('output_data') / 'final_dataset'

# # # تعریف کلاس‌ها و برچسب‌های عددی آنها (مطابق مقاله شما و نیازهایتان)
# # # *** این بخش را با دقت بسیار زیاد بر اساس کلاس‌های نهایی خود تنظیم کنید ***
# # CLASS_LABELS = {
# #     "voip": 0,
# #     "video": 1,
# #     "file_transfer": 2,
# #     "chat": 3,
# #     "browsing": 4,
# #     "email": 5, 
# #     "p2p": 6,
# #     "streaming_audio": 7,
# # }
# # # لیست کلاس‌هایی که می‌خواهید در دیتاست نهایی باشند
# # # *** این لیست را نیز با دقت تنظیم کنید ***
# # TARGET_CLASSES = ["voip", "video", "file_transfer", "chat", "browsing", "email", "p2p", "streaming_audio"]

# # # وضعیت‌های رمزنگاری که می‌خواهید برای آنها دیتاست جداگانه بسازید
# # CRYPTO_STATUS_TO_PROCESS = ["NonVPN", "VPN", "NonTor", "Tor"] 

# # TEST_SPLIT_RATIO = 0.2 
# # VALIDATION_SPLIT_RATIO = 0.1 # از 100% داده‌های آموزشی (نه کل داده‌ها) برای اعتبارسنجی جدا می‌شود
# # RANDOM_STATE = 42 
# # # --- ---


# # def load_npy_data_for_crypto_status(base_npy_path: Path, crypto_status: str, target_classes: list, const_length: int):
# #     """
# #     داده‌های NPY را برای تمام کلاس‌های مشخص شده تحت یک وضعیت رمزنگاری خاص بارگذاری و ترکیب می‌کند.
# #     """
# #     all_X_data = []
# #     all_y_data = []
# #     print(f"  Loading data for crypto status: {crypto_status}")
# #     for class_name in target_classes:
# #         if class_name not in CLASS_LABELS:
# #             print(f"    Warning: Class '{class_name}' is not defined in CLASS_LABELS. Skipping.")
# #             continue
            
# #         label = CLASS_LABELS[class_name]
# #         npy_file_path = base_npy_path / class_name / crypto_status / f"{class_name}_{crypto_status}_ode_const_{const_length}.npy"
        
# #         if npy_file_path.is_file():
# #             try:
# #                 data = np.load(str(npy_file_path), allow_pickle=True)
# #                 if data.ndim == 3 and data.shape[1] == 2 and data.shape[2] == const_length and data.shape[0] > 0:
# #                     all_X_data.append(data)
# #                     all_y_data.extend([label] * len(data)) 
# #                     print(f"    Loaded {len(data)} samples from {npy_file_path}")
# #                 elif data.shape[0] == 0:
# #                     print(f"    Warning: Data file {npy_file_path} is empty. Skipping.")
# #                 else:
# #                     print(f"    Warning: Data in {npy_file_path} has unexpected shape {data.shape}. Expected (N, 2, {const_length}) with N > 0. Skipping.")
# #             except Exception as e:
# #                 print(f"    Error loading or processing {npy_file_path}: {e}. Skipping.")
# #         else:
# #             print(f"    Warning: NPY file not found for {class_name}/{crypto_status}: {npy_file_path}. Skipping.")
            
# #     if not all_X_data: 
# #         return None, None
        
# #     X_combined = np.concatenate(all_X_data, axis=0)
# #     y_combined = np.array(all_y_data, dtype=int)
    
# #     return X_combined, y_combined


# # def create_multiclass_dataset(base_npy_path: Path, output_dir: Path, crypto_status_list: list, target_classes: list, const_length: int):
# #     """
# #     دیتاست چندکلاسه برای وضعیت(های) رمزنگاری مشخص شده ایجاد، تقسیم و ذخیره می‌کند.
# #     """
# #     print(f"\nCreating multiclass dataset for crypto statuses: {crypto_status_list}")
# #     output_dir.mkdir(parents=True, exist_ok=True) 
    
# #     combined_X_all_cryptos = []
# #     combined_y_all_cryptos = []

# #     for crypto_status in crypto_status_list:
# #         X_crypto, y_crypto = load_npy_data_for_crypto_status(base_npy_path, crypto_status, target_classes, const_length)
# #         if X_crypto is not None and y_crypto is not None and X_crypto.shape[0] > 0:
# #             combined_X_all_cryptos.append(X_crypto)
# #             combined_y_all_cryptos.append(y_crypto)
# #         else:
# #             print(f"  No data loaded for crypto status: {crypto_status}. It will be excluded from this combined dataset.")

# #     if not combined_X_all_cryptos:
# #         print(f"No data found for any of the specified crypto statuses: {crypto_status_list}. Cannot create dataset.")
# #         return

# #     X_final = np.concatenate(combined_X_all_cryptos, axis=0)
# #     y_final = np.concatenate(combined_y_all_cryptos, axis=0)

# #     if X_final.shape[0] == 0:
# #         print("Final dataset is empty after combining. No files will be saved.")
# #         return

# #     unique_classes, counts = np.unique(y_final, return_counts=True)
# #     min_class_count_for_stratify = 2 
    
# #     # بررسی اینکه آیا تمام کلاس‌های هدف در دیتاست نهایی وجود دارند
# #     missing_target_classes = [cls for cls in CLASS_LABELS if CLASS_LABELS[cls] not in unique_classes and cls in target_classes]
# #     if missing_target_classes:
# #         print(f"Warning: The following target classes are missing from the combined data for {crypto_status_list}: {missing_target_classes}")

# #     if any(c < min_class_count_for_stratify for c in counts):
# #         print(f"Warning: Some classes have fewer than {min_class_count_for_stratify} samples after combining for {crypto_status_list}.")
# #         print(f"Class distribution: {dict(zip(unique_classes, counts))}")
# #         print("Stratified splitting might fail or be meaningless. Consider adjusting data or using non-stratified split if errors occur.")
    
# #     print(f"\nTotal samples combined for {crypto_status_list}: {X_final.shape[0]}")
# #     print(f"Shape of X_final: {X_final.shape}, Shape of y_final: {y_final.shape}")
# #     print(f"Class distribution in final dataset for {crypto_status_list}: {dict(zip(unique_classes, counts))}")

# #     if X_final.shape[0] < min_class_count_for_stratify * len(unique_classes) and X_final.shape[0] > 0 : 
# #         print(f"Warning: Not enough samples ({X_final.shape[0]}) to perform a meaningful stratified train/test/validation split for {crypto_status_list}. Adjusting to save as a single block (train only) or check data.")
# #         # در این حالت، فقط مجموعه آموزشی را ذخیره می‌کنیم یا کاربر باید تصمیم دیگری بگیرد
# #         X_train, X_val, X_test = X_final, np.array([]).reshape(0, *X_final.shape[1:]), np.array([]).reshape(0, *X_final.shape[1:])
# #         y_train, y_val, y_test = y_final, np.array([], dtype=int), np.array([], dtype=int)
# #     elif X_final.shape[0] == 0:
# #         print("Error: X_final is empty. Cannot proceed with splitting or saving.")
# #         return
# #     else:
# #         try:
# #             X_train_val, X_test, y_train_val, y_test = train_test_split(
# #                 X_final, y_final, 
# #                 test_size=TEST_SPLIT_RATIO, 
# #                 random_state=RANDOM_STATE, 
# #                 stratify=y_final 
# #             )
            
# #             # بررسی مجدد برای مجموعه اعتبارسنجی
# #             unique_train_val_classes, train_val_counts = np.unique(y_train_val, return_counts=True)
# #             if X_train_val.shape[0] < min_class_count_for_stratify * len(unique_train_val_classes) or any(c < min_class_count_for_stratify for c in train_val_counts):
# #                  print(f"Warning: Not enough samples in training/validation set ({X_train_val.shape[0]}) for stratified validation split for {crypto_status_list}. Using all as training data.")
# #                  X_train, X_val, y_train, y_val = X_train_val, np.array([]).reshape(0, *X_train_val.shape[1:]), y_train_val, np.array([], dtype=int)
# #             else:
# #                 val_split_from_train_ratio = VALIDATION_SPLIT_RATIO 
# #                 X_train, X_val, y_train, y_val = train_test_split(
# #                     X_train_val, y_train_val, 
# #                     test_size=val_split_from_train_ratio, 
# #                     random_state=RANDOM_STATE, 
# #                     stratify=y_train_val
# #                 )
# #         except ValueError as e:
# #             print(f"Error during train_test_split for {crypto_status_list}: {e}")
# #             print("This can happen if a class has too few samples for stratified splitting.")
# #             print(f"Class distribution was: {dict(zip(unique_classes, counts))}. Saving all data as training set.")
# #             X_train, X_val, X_test = X_final, np.array([]).reshape(0, *X_final.shape[1:]), np.array([]).reshape(0, *X_final.shape[1:])
# #             y_train, y_val, y_test = y_final, np.array([], dtype=int), np.array([], dtype=int)


# #     print(f"\nDataset split for {crypto_status_list}:")
# #     print(f"  Training set: X_train shape {X_train.shape}, y_train shape {y_train.shape}")
# #     print(f"  Validation set: X_val shape {X_val.shape}, y_val shape {y_val.shape}")
# #     print(f"  Test set: X_test shape {X_test.shape}, y_test shape {y_test.shape}")

# #     crypto_suffix = "_".join(crypto_status_list)
# #     base_filename = f"multiclass_{crypto_suffix}_const_{const_length}"

# #     np.save(str(output_dir / f"{base_filename}_X_train.npy"), X_train)
# #     np.save(str(output_dir / f"{base_filename}_y_train.npy"), y_train)
# #     if X_val.size > 0 : np.save(str(output_dir / f"{base_filename}_X_val.npy"), X_val) 
# #     if y_val.size > 0 : np.save(str(output_dir / f"{base_filename}_y_val.npy"), y_val) 
# #     if X_test.size > 0 : np.save(str(output_dir / f"{base_filename}_X_test.npy"), X_test)
# #     if y_test.size > 0 : np.save(str(output_dir / f"{base_filename}_y_test.npy"), y_test)
    
# #     print(f"\nSuccessfully saved multiclass dataset components for '{crypto_suffix}' to: {output_dir}")
# #     print(f"  Used filename prefix: {base_filename}")


# # if __name__ == '__main__':
# #     if not BASE_INPUT_DIR.is_dir():
# #         print(f"Error: NPY input directory '{BASE_INPUT_DIR}' not found.")
# #         print("Please ensure 03_traffic_csv_converter.py has been run successfully.")
# #         sys.exit(1)

# #     BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# #     for crypto_type in CRYPTO_STATUS_TO_PROCESS:
# #         current_output_subdir = BASE_OUTPUT_DIR / f"dataset_{crypto_type}"
# #         create_multiclass_dataset(BASE_INPUT_DIR, current_output_subdir, [crypto_type], TARGET_CLASSES, CONST_LENGTH)
    
# #     print(f"\n--- Dataset generation process complete. Check folder: {BASE_OUTPUT_DIR} ---")
    
    
# # # # 04_datasets_generator.py
# # # import numpy as np
# # # import os
# # # import glob
# # # from sklearn.model_selection import train_test_split
# # # from pathlib import Path
# # # import sys # برای sys.exit در صورت بروز خطای جدی

# # # # --- پارامترهای اصلی ---
# # # # این مقادیر باید با مقادیر استفاده شده در 03_traffic_csv_converter.py یکسان باشند
# # # CONST_LENGTH = 20 # همان MIN_PACKETS_AFTER_OFFSET

# # # BASE_INPUT_DIR = Path('output_data') / 'npy_temp_files'
# # # BASE_OUTPUT_DIR = Path('output_data') / 'final_dataset'

# # # # تعریف کلاس‌ها و برچسب‌های عددی آنها (مطابق مقاله شما و نیازهایتان)
# # # # *** این بخش را با دقت بسیار زیاد بر اساس کلاس‌های نهایی خود تنظیم کنید ***
# # # CLASS_LABELS = {
# # #     "voip": 0,
# # #     "video": 1,
# # #     "file_transfer": 2,
# # #     "chat": 3,
# # #     "browsing": 4,
# # #     # اگر کلاس‌های دیگری دارید، اینجا با برچسب‌های منحصر به فرد اضافه کنید:
# # #     # "streaming_audio": 5,
# # #     # "p2p": 6,
# # #     # "email": 7,
# # # }
# # # # لیست کلاس‌هایی که می‌خواهید در دیتاست نهایی باشند
# # # # *** این لیست را نیز با دقت تنظیم کنید ***
# # # TARGET_CLASSES = ["voip", "video", "file_transfer", "chat", "browsing"]

# # # # وضعیت‌های رمزنگاری که می‌خواهید برای آنها دیتاست جداگانه بسازید
# # # CRYPTO_STATUS_TO_PROCESS = ["NonVPN", "VPN", "NonTor", "Tor"] 
# # # # یا مثلا فقط CRYPTO_STATUS_TO_PROCESS = ["NonVPN"]

# # # TEST_SPLIT_RATIO = 0.2 
# # # VALIDATION_SPLIT_RATIO = 0.1 # از 100% داده‌های آموزشی (نه کل داده‌ها) برای اعتبارسنجی جدا می‌شود
# # # RANDOM_STATE = 42 
# # # # --- ---


# # # def load_npy_data_for_crypto_status(base_npy_path: Path, crypto_status: str, target_classes: list, const_length: int):
# # #     """
# # #     داده‌های NPY را برای تمام کلاس‌های مشخص شده تحت یک وضعیت رمزنگاری خاص بارگذاری و ترکیب می‌کند.
# # #     """
# # #     all_X_data = []
# # #     all_y_data = []
# # #     print(f"  Loading data for crypto status: {crypto_status}")
# # #     for class_name in target_classes:
# # #         if class_name not in CLASS_LABELS:
# # #             print(f"    Warning: Class '{class_name}' is not defined in CLASS_LABELS. Skipping.")
# # #             continue
            
# # #         label = CLASS_LABELS[class_name]
# # #         npy_file_path = base_npy_path / class_name / crypto_status / f"{class_name}_{crypto_status}_ode_const_{const_length}.npy"
        
# # #         if npy_file_path.is_file():
# # #             try:
# # #                 data = np.load(str(npy_file_path), allow_pickle=True)
# # #                 # بررسی دقیق شکل داده‌ها
# # #                 if data.ndim == 3 and data.shape[1] == 2 and data.shape[2] == const_length and data.shape[0] > 0:
# # #                     all_X_data.append(data)
# # #                     all_y_data.extend([label] * len(data)) # ایجاد برچسب برای هر نمونه
# # #                     print(f"    Loaded {len(data)} samples from {npy_file_path}")
# # #                 elif data.shape[0] == 0:
# # #                     print(f"    Warning: Data file {npy_file_path} is empty. Skipping.")
# # #                 else:
# # #                     print(f"    Warning: Data in {npy_file_path} has unexpected shape {data.shape}. Expected (N, 2, {const_length}) with N > 0. Skipping.")
# # #             except Exception as e:
# # #                 print(f"    Error loading or processing {npy_file_path}: {e}. Skipping.")
# # #         else:
# # #             print(f"    Warning: NPY file not found for {class_name}/{crypto_status}: {npy_file_path}. Skipping.")
            
# # #     if not all_X_data: # اگر هیچ داده‌ای برای این وضعیت رمزنگاری پیدا نشد
# # #         return None, None
        
# # #     X_combined = np.concatenate(all_X_data, axis=0)
# # #     y_combined = np.array(all_y_data, dtype=int)
    
# # #     return X_combined, y_combined


# # # def create_multiclass_dataset(base_npy_path: Path, output_dir: Path, crypto_status_list: list, target_classes: list, const_length: int):
# # #     """
# # #     دیتاست چندکلاسه برای وضعیت(های) رمزنگاری مشخص شده ایجاد، تقسیم و ذخیره می‌کند.
# # #     """
# # #     print(f"\nCreating multiclass dataset for crypto statuses: {crypto_status_list}")
# # #     output_dir.mkdir(parents=True, exist_ok=True) # ایجاد پوشه خروجی اگر وجود ندارد
    
# # #     combined_X_all_cryptos = []
# # #     combined_y_all_cryptos = []

# # #     for crypto_status in crypto_status_list:
# # #         X_crypto, y_crypto = load_npy_data_for_crypto_status(base_npy_path, crypto_status, target_classes, const_length)
# # #         if X_crypto is not None and y_crypto is not None and X_crypto.shape[0] > 0:
# # #             combined_X_all_cryptos.append(X_crypto)
# # #             combined_y_all_cryptos.append(y_crypto)
# # #         else:
# # #             print(f"  No data loaded for crypto status: {crypto_status}. It will be excluded from this combined dataset.")

# # #     if not combined_X_all_cryptos:
# # #         print(f"No data found for any of the specified crypto statuses: {crypto_status_list}. Cannot create dataset.")
# # #         return

# # #     X_final = np.concatenate(combined_X_all_cryptos, axis=0)
# # #     y_final = np.concatenate(combined_y_all_cryptos, axis=0)

# # #     if X_final.shape[0] == 0:
# # #         print("Final dataset is empty after combining. No files will be saved.")
# # #         return

# # #     # بررسی اینکه آیا حداقل نمونه کافی برای تقسیم وجود دارد
# # #     unique_classes, counts = np.unique(y_final, return_counts=True)
# # #     min_class_count_for_stratify = 2 # train_test_split برای stratify حداقل به ۲ نمونه از هر کلاس نیاز دارد
# # #     if any(c < min_class_count_for_stratify for c in counts):
# # #         print(f"Warning: Some classes have fewer than {min_class_count_for_stratify} samples after combining for {crypto_status_list}.")
# # #         print(f"Class distribution: {dict(zip(unique_classes, counts))}")
# # #         print("Stratified splitting might fail or be meaningless. Proceeding with non-stratified split if necessary or consider adjusting data.")
# # #         # اگر تعداد نمونه‌های یک کلاس کم باشد، stratify ممکن است خطا بدهد یا نتایج تقسیم نامطلوب باشد
# # #         # در این حالت، می‌توانید stratify را None قرار دهید، اما نسبت کلاس‌ها حفظ نمی‌شود.
# # #         # فعلا با stratify ادامه می‌دهیم و در صورت بروز خطا، کاربر باید داده‌ها را بررسی کند.
    
# # #     print(f"\nTotal samples combined for {crypto_status_list}: {X_final.shape[0]}")
# # #     print(f"Shape of X_final: {X_final.shape}, Shape of y_final: {y_final.shape}")
# # #     print(f"Class distribution in final dataset for {crypto_status_list}: {dict(zip(unique_classes, counts))}")

# # #     # تقسیم داده‌ها به آموزشی و تست (مجموعه اعتبارسنجی از آموزشی جدا خواهد شد)
# # #     # اگر تعداد کل نمونه‌ها خیلی کم باشد، ممکن است تقسیم با خطا مواجه شود
# # #     if X_final.shape[0] < min_class_count_for_stratify * len(unique_classes) : # یک بررسی اولیه
# # #         print(f"Error: Not enough samples ({X_final.shape[0]}) to perform a meaningful stratified train/test/validation split for {crypto_status_list}. Please check your input data.")
# # #         return

# # #     try:
# # #         X_train_val, X_test, y_train_val, y_test = train_test_split(
# # #             X_final, y_final, 
# # #             test_size=TEST_SPLIT_RATIO, 
# # #             random_state=RANDOM_STATE, 
# # #             stratify=y_final # اصلاح شده
# # #         )
        
# # #         # محاسبه نسبت برای تقسیم اعتبارسنجی از مجموعه آموزشی
# # #         # اگر X_train_val خیلی کوچک شود، این تقسیم هم ممکن است مشکل‌ساز شود
# # #         if X_train_val.shape[0] < min_class_count_for_stratify * len(np.unique(y_train_val)):
# # #              print(f"Warning: Not enough samples in training/validation set ({X_train_val.shape[0]}) for stratified validation split for {crypto_status_list}. Validation set will be small or empty.")
# # #              # در این حالت، می‌توان X_val و y_val را خالی در نظر گرفت یا تمام X_train_val را به X_train اختصاص داد
# # #              X_train, X_val, y_train, y_val = X_train_val, np.array([]).reshape(0, *X_train_val.shape[1:]), y_train_val, np.array([], dtype=int)

# # #         else:
# # #             val_split_from_train_ratio = VALIDATION_SPLIT_RATIO # VALIDATION_SPLIT_RATIO از X_train_val گرفته می‌شود
# # #             X_train, X_val, y_train, y_val = train_test_split(
# # #                 X_train_val, y_train_val, 
# # #                 test_size=val_split_from_train_ratio, 
# # #                 random_state=RANDOM_STATE, 
# # #                 stratify=y_train_val
# # #             )
# # #     except ValueError as e:
# # #         print(f"Error during train_test_split for {crypto_status_list}: {e}")
# # #         print("This can happen if a class has too few samples for stratified splitting.")
# # #         print(f"Class distribution was: {dict(zip(unique_classes, counts))}")
# # #         return


# # #     print(f"\nDataset split for {crypto_status_list}:")
# # #     print(f"  Training set: X_train shape {X_train.shape}, y_train shape {y_train.shape}")
# # #     print(f"  Validation set: X_val shape {X_val.shape}, y_val shape {y_val.shape}")
# # #     print(f"  Test set: X_test shape {X_test.shape}, y_test shape {y_test.shape}")

# # #     # ذخیره دیتاست‌ها
# # #     crypto_suffix = "_".join(crypto_status_list)
# # #     base_filename = f"multiclass_{crypto_suffix}_const_{const_length}"

# # #     np.save(str(output_dir / f"{base_filename}_X_train.npy"), X_train)
# # #     np.save(str(output_dir / f"{base_filename}_y_train.npy"), y_train)
# # #     if X_val.size > 0 : np.save(str(output_dir / f"{base_filename}_X_val.npy"), X_val) # فقط اگر خالی نباشد
# # #     if y_val.size > 0 : np.save(str(output_dir / f"{base_filename}_y_val.npy"), y_val) # فقط اگر خالی نباشد
# # #     np.save(str(output_dir / f"{base_filename}_X_test.npy"), X_test)
# # #     np.save(str(output_dir / f"{base_filename}_y_test.npy"), y_test)
    
# # #     print(f"\nSuccessfully saved multiclass dataset components for '{crypto_suffix}' to: {output_dir}")
# # #     print(f"  Used filename prefix: {base_filename}")


# # # if __name__ == '__main__':
# # #     if not BASE_INPUT_DIR.is_dir():
# # #         print(f"Error: NPY input directory '{BASE_INPUT_DIR}' not found.")
# # #         print("Please ensure 03_traffic_csv_converter.py has been run successfully and NPY files are in the correct location.")
# # #         sys.exit(1)

# # #     BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # #     # --- سناریوی ۱: ایجاد یک دیتاست چندکلاسه برای هر وضعیت رمزنگاری به طور جداگانه ---
# # #     for crypto_type in CRYPTO_STATUS_TO_PROCESS:
# # #         # ایجاد یک زیرپوشه برای هر دیتاست در مسیر خروجی نهایی
# # #         current_output_subdir = BASE_OUTPUT_DIR / f"dataset_{crypto_type}"
# # #         create_multiclass_dataset(BASE_INPUT_DIR, current_output_subdir, [crypto_type], TARGET_CLASSES, CONST_LENGTH)

# # #     # --- سناریوی ۲ (اختیاری): ایجاد یک دیتاست چندکلاسه کلی با ترکیب تمام وضعیت‌های رمزنگاری ---
# # #     # print("\nCreating a combined multiclass dataset for all specified crypto statuses...")
# # #     # combined_output_subdir = BASE_OUTPUT_DIR / "dataset_all_cryptos_combined"
# # #     # create_multiclass_dataset(BASE_INPUT_DIR, combined_output_subdir, CRYPTO_STATUS_TO_PROCESS, TARGET_CLASSES, CONST_LENGTH)
    
# # #     print(f"\n--- Dataset generation process complete. Check folder: {BASE_OUTPUT_DIR} ---")