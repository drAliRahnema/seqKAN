# filename: 03_traffic_csv_converter.py

import numpy as np
import os
import csv
import sys
import time
import shutil
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Increase the CSV field size limit for very long flow data
max_int_val = sys.maxsize
while True:
    try:
        csv.field_size_limit(max_int_val)
        break
    except OverflowError:
        max_int_val //= 10

# --- Main Parameters ---
OFFSET_PACKETS = 15
MIN_PACKETS_AFTER_OFFSET = 20
MIN_TOTAL_FLOW_LENGTH = OFFSET_PACKETS + MIN_PACKETS_AFTER_OFFSET

BASE_OUTPUT_DIR = Path('output_data')
CSV_INPUT_BASE_DIR = BASE_OUTPUT_DIR / 'csv_files_organized_for_converter'
NPY_OUTPUT_BASE_DIR = BASE_OUTPUT_DIR / 'npy_temp_files'

def convert_csv_rows_to_npy_segments(rows_list):
    """
    Converts a list of flow rows (from CSV) into NPY segments of a fixed length.
    """
    dataset_segments = []
    
    for row in rows_list:
        try:
            if len(row) < 10: continue
            original_length = int(row[7])
            if original_length < MIN_TOTAL_FLOW_LENGTH: continue

            timestamps_str = row[8].split(',')
            sizes_str = row[9].split(',')
            if len(timestamps_str) != original_length or len(sizes_str) != original_length: continue

            ts_full = np.array([float(t) for t in timestamps_str], dtype=float)
            sizes_full = np.array([int(s) for s in sizes_str], dtype=int)

            ts_offsetted = ts_full[OFFSET_PACKETS:]
            sizes_offsetted = sizes_full[OFFSET_PACKETS:]
            
            current_len_after_offset = len(ts_offsetted)
            if current_len_after_offset < MIN_PACKETS_AFTER_OFFSET: continue

            for start_idx in range(0, current_len_after_offset, MIN_PACKETS_AFTER_OFFSET):
                end_idx = start_idx + MIN_PACKETS_AFTER_OFFSET
                if end_idx <= current_len_after_offset:
                    segment_ts = ts_offsetted[start_idx:end_idx]
                    segment_sizes = sizes_offsetted[start_idx:end_idx]
                    if len(segment_ts) == MIN_PACKETS_AFTER_OFFSET:
                        dataset_segments.append([segment_sizes, segment_ts])
        except (ValueError, IndexError): continue
            
    if not dataset_segments: return np.array([]), 0
    return np.asarray(dataset_segments), len(dataset_segments)

def convert_all_csv_to_npy():
    """
    Main function to find all organized CSVs and convert them to NPY files.
    """
    print(f"\n--- [4/5] Starting CSV to NPY Conversion ---")
    if not CSV_INPUT_BASE_DIR.is_dir():
        print("Organized CSV directory not found. Skipping this step.")
        return

    if NPY_OUTPUT_BASE_DIR.exists():
        print(f"   - Removing old NPY temp directory: {NPY_OUTPUT_BASE_DIR}")
        shutil.rmtree(NPY_OUTPUT_BASE_DIR)
    NPY_OUTPUT_BASE_DIR.mkdir(parents=True)

    categories_to_process = [
        (class_obj.name, crypto_obj.name)
        for class_obj in CSV_INPUT_BASE_DIR.iterdir() if class_obj.is_dir()
        for crypto_obj in class_obj.iterdir() if crypto_obj.is_dir()
    ]
    
    conversion_summary = {}
    with tqdm(total=len(categories_to_process), desc="[4/5] Converting Categories", unit="cat", ncols=100) as pbar_main:
        for class_name, crypto_name in categories_to_process:
            pbar_main.set_postfix_str(f"{class_name}/{crypto_name}", refresh=True)
            
            crypto_dir_path = CSV_INPUT_BASE_DIR / class_name / crypto_name
            all_rows = []
            csv_files = list(crypto_dir_path.glob('*.csv'))
            
            for csv_file in csv_files:
                try:
                    with open(csv_file, 'r', newline='', encoding='utf-8') as f:
                        all_rows.extend(list(csv.reader(f)))
                except Exception as e:
                    pbar_main.write(f"  [ERROR] reading {csv_file.name}: {e}")

            if all_rows:
                dataset_npy, num_segments = convert_csv_rows_to_npy_segments(all_rows)
                if num_segments > 0:
                    npy_out_dir = NPY_OUTPUT_BASE_DIR / class_name / crypto_name
                    npy_out_dir.mkdir(parents=True, exist_ok=True)
                    output_filename = f"{class_name}_{crypto_name}_ode_const_{MIN_PACKETS_AFTER_OFFSET}.npy"
                    np.save(npy_out_dir / output_filename, dataset_npy)
                    
                    if class_name not in conversion_summary: conversion_summary[class_name] = {}
                    conversion_summary[class_name][crypto_name] = num_segments
            pbar_main.update(1)

    print("\n--- [Step 4] NPY Conversion Summary ---")
    if conversion_summary:
        summary_df = pd.DataFrame.from_dict(conversion_summary).fillna(0).astype(int).sort_index()
        summary_df = summary_df.reindex(sorted(summary_df.columns), axis=1)
        print("Number of NPY segments generated per category:")
        print(summary_df.to_markdown(numalign="center", stralign="center"))
    else:
        print("No NPY segments were generated.")

if __name__ == '__main__':
    start_time = time.time()
    convert_all_csv_to_npy()
    end_time = time.time()
    print(f"--- Step 4 finished in {end_time - start_time:.2f} seconds ---")










# import numpy as np
# import os
# import csv
# import sys
# from pathlib import Path
# import pandas as pd # --- ADDED: For pretty printing the summary ---

# # --- بخش اضافه شده برای افزایش حد اندازه فیلد ---
# max_int_val = sys.maxsize
# while True:
#     try:
#         csv.field_size_limit(max_int_val)
#         break
#     except OverflowError:
#         max_int_val //= 10
#         if max_int_val == 0:
#             print("Error: Could not set a valid csv.field_size_limit.")
#             sys.exit(1)

# # --- پارامترهای اصلی ---
# OFFSET_PACKETS = 15
# MIN_PACKETS_AFTER_OFFSET = 20
# MIN_TOTAL_FLOW_LENGTH = OFFSET_PACKETS + MIN_PACKETS_AFTER_OFFSET

# BASE_OUTPUT_DIR = Path('output_data')
# CSV_INPUT_BASE_DIR = BASE_OUTPUT_DIR / 'csv_files_organized_for_converter'
# NPY_OUTPUT_BASE_DIR = BASE_OUTPUT_DIR / 'npy_temp_files'

# DEBUG_THIS_RUN = False 

# def convert_csv_rows_to_npy_segments(rows_list, csv_file_path_for_log="UNKNOWN_CSV"):
#     dataset_segments = []
#     # ... (بقیه تابع بدون تغییر است) ...
#     processed_rows_count = 0
#     valid_segments_count = 0
#     skipped_rows_due_to_length = 0
#     skipped_rows_due_to_format = 0

#     for i, row_str_list in enumerate(rows_list):
#         try:
#             if len(row_str_list) < 10:
#                 skipped_rows_due_to_format += 1
#                 continue

#             original_length_str = row_str_list[7]
#             timestamps_str_list = row_str_list[8].split(',')
#             sizes_str_list = row_str_list[9].split(',')

#             if not original_length_str.isdigit():
#                 skipped_rows_due_to_format += 1
#                 continue
            
#             original_length = int(original_length_str)
#             processed_rows_count += 1

#             if original_length < MIN_TOTAL_FLOW_LENGTH:
#                 skipped_rows_due_to_length += 1
#                 continue
            
#             if len(timestamps_str_list) != original_length or len(sizes_str_list) != original_length:
#                 skipped_rows_due_to_format += 1
#                 continue
            
#             ts_full = np.array([float(t) for t in timestamps_str_list if t], dtype=float)
#             sizes_full = np.array([int(s) for s in sizes_str_list if s], dtype=int)

#             if len(ts_full) != original_length or len(sizes_full) != original_length:
#                 skipped_rows_due_to_format += 1
#                 continue

#             ts_offsetted = ts_full[OFFSET_PACKETS:]
#             sizes_offsetted = sizes_full[OFFSET_PACKETS:]
#             current_flow_length_after_offset = len(ts_offsetted)

#             if current_flow_length_after_offset < MIN_PACKETS_AFTER_OFFSET:
#                 continue

#             for t_start_index in range(0, current_flow_length_after_offset, MIN_PACKETS_AFTER_OFFSET):
#                 t_end_index = t_start_index + MIN_PACKETS_AFTER_OFFSET
#                 if t_end_index <= current_flow_length_after_offset:
#                     segment_ts = ts_offsetted[t_start_index:t_end_index]
#                     segment_sizes = sizes_offsetted[t_start_index:t_end_index]

#                     if len(segment_ts) == MIN_PACKETS_AFTER_OFFSET:
#                         dataset_segments.append([segment_sizes, segment_ts])
#                         valid_segments_count += 1
#         except (ValueError, IndexError):
#             skipped_rows_due_to_format += 1
#             continue
    
#     # --- CHANGE: More detailed summary log ---
#     if processed_rows_count > 0:
#         print(f"    Summary for {os.path.basename(str(csv_file_path_for_log))}:")
#         print(f"      Rows processed: {processed_rows_count} | Rows skipped (short): {skipped_rows_due_to_length} | Rows skipped (format): {skipped_rows_due_to_format}")
#         print(f"      ---> Generated {valid_segments_count} valid NPY segments.")

#     if not dataset_segments:
#         return np.array([]), 0
#     return np.asarray(dataset_segments), valid_segments_count

# def process_and_save_class_npy(class_name, crypto_name):
#     crypto_dir_path = CSV_INPUT_BASE_DIR / class_name / crypto_name
#     all_rows_for_this_category = []
    
#     csv_files_in_category = list(crypto_dir_path.glob('*.csv'))
#     if not csv_files_in_category:
#         return 0

#     for csv_file_path_obj in csv_files_in_category:
#         try:
#             with open(csv_file_path_obj, 'r', newline='', encoding='utf-8') as f_csv:
#                 reader = csv.reader(f_csv)
#                 all_rows_for_this_category.extend(list(reader))
#         except Exception as e:
#             print(f"Error reading CSV file {csv_file_path_obj}: {e}")
#             continue 

#     if not all_rows_for_this_category:
#         return 0

#     print(f"  Processing {len(all_rows_for_this_category)} flow rows from {class_name}/{crypto_name}...")
#     dataset_npy_segments, num_segments = convert_csv_rows_to_npy_segments(all_rows_for_this_category, str(crypto_dir_path))

#     if num_segments == 0:
#         print(f"  No NPY segments created for {class_name}/{crypto_name}. Skipping save.")
#         return 0

#     npy_output_category_dir = NPY_OUTPUT_BASE_DIR / class_name / crypto_name
#     npy_output_category_dir.mkdir(parents=True, exist_ok=True)
#     output_npy_filename = f"{class_name}_{crypto_name}_ode_const_{MIN_PACKETS_AFTER_OFFSET}.npy"
#     output_npy_path = npy_output_category_dir / output_npy_filename
    
#     try:
#         np.save(str(output_npy_path), dataset_npy_segments)
#         print(f"  Saved NPY: {output_npy_path} with shape {dataset_npy_segments.shape}")
#         return num_segments
#     except Exception as e:
#         print(f"  Error saving NPY file {output_npy_path}: {e}")
#         return 0

# if __name__ == '__main__':
#     if not CSV_INPUT_BASE_DIR.is_dir():
#         print(f"Error: CSV input directory '{CSV_INPUT_BASE_DIR}' not found.")
#         sys.exit(1)
    
#     NPY_OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
#     print(f"\nStarting CSV to NPY conversion from: {CSV_INPUT_BASE_DIR}")
    
#     # --- ADDED: Detailed summary dictionary ---
#     conversion_summary = {}

#     for class_folder_obj in sorted(CSV_INPUT_BASE_DIR.iterdir()):
#         if class_folder_obj.is_dir():
#             class_name = class_folder_obj.name
#             conversion_summary[class_name] = {}
#             for crypto_folder_obj in sorted(class_folder_obj.iterdir()):
#                 if crypto_folder_obj.is_dir():
#                     crypto_name = crypto_folder_obj.name
#                     print(f"\nProcessing Category: '{class_name}' / '{crypto_name}'")
#                     segments_count = process_and_save_class_npy(class_name, crypto_name)
#                     conversion_summary[class_name][crypto_name] = segments_count
    
#     # --- ADDED: Print a final summary table to easily spot issues ---
#     print("\n\n--- CSV to NPY Conversion Final Summary ---")
#     summary_df = pd.DataFrame.from_dict(conversion_summary).fillna(0).astype(int)
#     if not summary_df.empty:
#         print("Number of segments generated per category:")
#         print(summary_df.to_markdown(numalign="center", stralign="center"))
#     else:
#         print("No segments were generated.")
    
#     print(f"\n--- Conversion complete. Check folder: {NPY_OUTPUT_BASE_DIR} ---")























# # # 03_traffic_csv_converter.py
# # import numpy as np
# # import os
# # import csv
# # import glob
# # import sys
# # from pathlib import Path

# # # --- بخش اضافه شده برای افزایش حد اندازه فیلد ---
# # max_int_val = sys.maxsize
# # while True:
# #     try:
# #         csv.field_size_limit(max_int_val)
# #         break
# #     except OverflowError:
# #         max_int_val //= 10
# #         if max_int_val == 0:
# #             print("Error: Could not set a valid csv.field_size_limit.")
# #             sys.exit(1)
# # # --- ---

# # # --- پارامترهای اصلی ---
# # OFFSET_PACKETS = 15
# # MIN_PACKETS_AFTER_OFFSET = 20
# # MIN_TOTAL_FLOW_LENGTH = OFFSET_PACKETS + MIN_PACKETS_AFTER_OFFSET

# # BASE_OUTPUT_DIR = Path('output_data')
# # CSV_INPUT_BASE_DIR = BASE_OUTPUT_DIR / 'csv_files_organized_for_converter'
# # NPY_OUTPUT_BASE_DIR = BASE_OUTPUT_DIR / 'npy_temp_files'

# # DEBUG_THIS_RUN = False # این را برای چاپ لاگ‌های دیباگ دقیق فعال کنید
# # # --- ---

# # def convert_csv_rows_to_npy_segments(rows_list, csv_file_path_for_log="UNKNOWN_CSV"):
# #     dataset_segments = []
# #     processed_rows_count = 0
# #     valid_segments_count = 0
# #     skipped_rows_due_to_length = 0
# #     skipped_rows_due_to_format = 0
# #     skipped_rows_due_to_insufficient_segments = 0

# #     if DEBUG_THIS_RUN:
# #         print(f"    DEBUG: Starting conversion for {len(rows_list)} rows from {csv_file_path_for_log}")

# #     for i, row_str_list in enumerate(rows_list):
# #         segments_from_this_row = 0
# #         try:
# #             if len(row_str_list) < 10:
# #                 if DEBUG_THIS_RUN: print(f"    DEBUG: Row {i} in {csv_file_path_for_log} has insufficient columns ({len(row_str_list)}). Skipping.")
# #                 skipped_rows_due_to_format += 1
# #                 continue

# #             original_length_str = row_str_list[7]
# #             timestamps_str_list = row_str_list[8].split(',')
# #             sizes_str_list = row_str_list[9].split(',')

# #             if not original_length_str.isdigit():
# #                 if DEBUG_THIS_RUN: print(f"    DEBUG: Invalid packet_count '{original_length_str}' in row {i} of {csv_file_path_for_log}. Skipping.")
# #                 skipped_rows_due_to_format += 1
# #                 continue
            
# #             original_length = int(original_length_str)
# #             processed_rows_count += 1

# #             if original_length < MIN_TOTAL_FLOW_LENGTH:
# #                 if DEBUG_THIS_RUN: print(f"    DEBUG: Row {i} (len: {original_length}) too short, min_total_len: {MIN_TOTAL_FLOW_LENGTH}. Skipping.")
# #                 skipped_rows_due_to_length += 1
# #                 continue
            
# #             if len(timestamps_str_list) != original_length or len(sizes_str_list) != original_length:
# #                 if DEBUG_THIS_RUN: print(f"    DEBUG: Mismatch in parsed lengths for row {i} in {csv_file_path_for_log}. Expected {original_length}, got ts:{len(timestamps_str_list)}, sizes:{len(sizes_str_list)}. Skipping.")
# #                 skipped_rows_due_to_format += 1
# #                 continue
            
# #             ts_full = np.array([float(t) for t in timestamps_str_list if t], dtype=float)
# #             sizes_full = np.array([int(s) for s in sizes_str_list if s], dtype=int)

# #             # بررسی مجدد طول پس از حذف رشته‌های خالی احتمالی
# #             if len(ts_full) != original_length or len(sizes_full) != original_length:
# #                 if DEBUG_THIS_RUN: print(f"    DEBUG: Mismatch after converting to numpy for row {i}. Expected {original_length}, got ts:{len(ts_full)}, sizes:{len(sizes_full)}. Skipping.")
# #                 skipped_rows_due_to_format += 1
# #                 continue

# #             ts_offsetted = ts_full[OFFSET_PACKETS:]
# #             sizes_offsetted = sizes_full[OFFSET_PACKETS:]
# #             current_flow_length_after_offset = len(ts_offsetted)

# #             if current_flow_length_after_offset < MIN_PACKETS_AFTER_OFFSET:
# #                 if DEBUG_THIS_RUN: print(f"    DEBUG: Row {i} too short after offset ({current_flow_length_after_offset} packets < {MIN_PACKETS_AFTER_OFFSET}). No segments generated.")
# #                 skipped_rows_due_to_insufficient_segments +=1
# #                 continue


# #             for t_start_index in range(0, current_flow_length_after_offset, MIN_PACKETS_AFTER_OFFSET):
# #                 t_end_index = t_start_index + MIN_PACKETS_AFTER_OFFSET
# #                 if t_end_index <= current_flow_length_after_offset:
# #                     segment_ts = ts_offsetted[t_start_index:t_end_index]
# #                     segment_sizes = sizes_offsetted[t_start_index:t_end_index]

# #                     if len(segment_ts) == MIN_PACKETS_AFTER_OFFSET and \
# #                        (len(segment_ts) <= 1 or np.all(np.diff(segment_ts) > 0.00000001)):
# #                         dataset_segments.append([segment_sizes, segment_ts])
# #                         valid_segments_count += 1
# #                         segments_from_this_row += 1
# #                     # elif DEBUG_THIS_RUN:
# #                         # print(f"    DEBUG: Row {i}, segment start_idx {t_start_index}: Invalid segment. len(ts)={len(segment_ts)} (expected {MIN_PACKETS_AFTER_OFFSET}), or timestamp issue.")
# #             if DEBUG_THIS_RUN and segments_from_this_row == 0 and current_flow_length_after_offset >= MIN_PACKETS_AFTER_OFFSET :
# #                  print(f"    DEBUG: Row {i} (len after offset: {current_flow_length_after_offset}) produced 0 segments despite having enough packets. Check segmenting logic or ts validity.")


# #         except ValueError as ve:
# #             if DEBUG_THIS_RUN: print(f"    DEBUG: ValueError processing row {i} in {csv_file_path_for_log} (content: {str(row_str_list)[:100]}...): {ve}. Skipping row.")
# #             skipped_rows_due_to_format += 1
# #             continue
# #         except IndexError as ie:
# #             if DEBUG_THIS_RUN: print(f"    DEBUG: IndexError processing row {i} in {csv_file_path_for_log} (content: {str(row_str_list)[:100]}...): {ie}. Skipping row.")
# #             skipped_rows_due_to_format += 1
# #             continue
# #         except Exception as e:
# #             if DEBUG_THIS_RUN: print(f"    DEBUG: Unexpected error processing row {i} in {csv_file_path_for_log} (content: {str(row_str_list)[:100]}...): {e}. Skipping row.")
# #             skipped_rows_due_to_format += 1 # یا یک شمارنده خطای عمومی
# #             continue
    
# #     if DEBUG_THIS_RUN or processed_rows_count > 0 : # چاپ خلاصه اگر دیباگ فعال است یا حداقل یک ردیف پردازش شده
# #         print(f"    Summary for {csv_file_path_for_log}:")
# #         print(f"      Total rows input: {len(rows_list)}")
# #         print(f"      Rows processed (met basic criteria): {processed_rows_count}")
# #         print(f"      Rows skipped (too short before offset): {skipped_rows_due_to_length}")
# #         print(f"      Rows skipped (format/conversion error): {skipped_rows_due_to_format}")
# #         print(f"      Rows skipped (too short after offset or no valid segments): {skipped_rows_due_to_insufficient_segments + (processed_rows_count - skipped_rows_due_to_length - skipped_rows_due_to_format - (1 if valid_segments_count > 0 and segments_from_this_row == 0 else 0) )}") # تخمینی
# #         print(f"      Total valid NPY segments generated: {valid_segments_count}")

# #     if not dataset_segments:
# #         return np.array([])
# #     return np.asarray(dataset_segments)

# # def process_and_save_class_npy(class_name, crypto_name):
# #     crypto_dir_path = CSV_INPUT_BASE_DIR / class_name / crypto_name
# #     all_rows_for_this_category = []
    
# #     csv_files_in_category = list(crypto_dir_path.glob('*.csv'))
# #     if not csv_files_in_category:
# #         print(f"No CSV files found in {crypto_dir_path}. Skipping NPY generation for {class_name}/{crypto_name}.")
# #         return

# #     for csv_file_path_obj in csv_files_in_category:
# #         csv_file_path_str = str(csv_file_path_obj)
# #         if DEBUG_THIS_RUN: print(f"    DEBUG: Reading CSV file: {csv_file_path_str}")
# #         try:
# #             with open(csv_file_path_obj, 'r', newline='', encoding='utf-8') as f_csv:
# #                 reader = csv.reader(f_csv)
# #                 all_rows_for_this_category.extend(list(reader))
# #         except Exception as e:
# #             print(f"Error reading CSV file {csv_file_path_str}: {e}")
# #             continue 

# #     if not all_rows_for_this_category:
# #         print(f"No data rows could be read for NPY conversion in {class_name}/{crypto_name}. Skipping.")
# #         return

# #     print(f"  Processing {len(all_rows_for_this_category)} flow rows from {class_name}/{crypto_name} for NPY segments...")
# #     dataset_npy_segments = convert_csv_rows_to_npy_segments(all_rows_for_this_category, str(crypto_dir_path))

# #     if dataset_npy_segments.size == 0:
# #         print(f"  No NPY segments created for {class_name}/{crypto_name} after processing. Skipping save.")
# #         return

# #     npy_output_category_dir = NPY_OUTPUT_BASE_DIR / class_name / crypto_name
# #     npy_output_category_dir.mkdir(parents=True, exist_ok=True)

# #     output_npy_filename = f"{class_name}_{crypto_name}_ode_const_{MIN_PACKETS_AFTER_OFFSET}.npy"
# #     output_npy_path = npy_output_category_dir / output_npy_filename
    
# #     try:
# #         np.save(str(output_npy_path), dataset_npy_segments)
# #         print(f"  Saved NPY: {output_npy_path} with shape {dataset_npy_segments.shape}")
# #     except Exception as e:
# #         print(f"  Error saving NPY file {output_npy_path}: {e}")

# # if __name__ == '__main__':
# #     if not CSV_INPUT_BASE_DIR.is_dir():
# #         print(f"Error: CSV input directory '{CSV_INPUT_BASE_DIR}' not found.")
# #         print("Please ensure 01_generic_parser.py and 02_csv_organizer.py have been run successfully.")
# #         sys.exit(1)
    
# #     NPY_OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

# #     print(f"\nStarting CSV to NPY conversion from: {CSV_INPUT_BASE_DIR}")
# #     print(f"Parameters: OFFSET_PACKETS={OFFSET_PACKETS}, MIN_PACKETS_AFTER_OFFSET={MIN_PACKETS_AFTER_OFFSET}, MIN_TOTAL_FLOW_LENGTH={MIN_TOTAL_FLOW_LENGTH}")
# #     if DEBUG_THIS_RUN:
# #         print("DEBUG MODE IS ON: Detailed logs will be printed.")
    
# #     for class_folder_obj in CSV_INPUT_BASE_DIR.iterdir():
# #         if class_folder_obj.is_dir():
# #             class_name = class_folder_obj.name
# #             for crypto_folder_obj in class_folder_obj.iterdir():
# #                 if crypto_folder_obj.is_dir():
# #                     crypto_name = crypto_folder_obj.name
# #                     print(f"\nProcessing CSVs for Category: '{class_name}' / '{crypto_name}' from path: {crypto_folder_obj}")
# #                     process_and_save_class_npy(class_name, crypto_name)
    
# #     print(f"\n--- CSV to NPY conversion complete. Check folder: {NPY_OUTPUT_BASE_DIR} ---")

# # # # 03_traffic_csv_converter.py
# # # import numpy as np
# # # import os
# # # import csv
# # # import glob
# # # import sys
# # # from pathlib import Path # برای مدیریت بهتر مسیرها

# # # # --- بخش اضافه شده برای افزایش حد اندازه فیلد ---
# # # # سعی می‌کنیم حد را به مقدار بسیار بزرگی افزایش دهیم.
# # # max_int_val = sys.maxsize
# # # while True:
# # #     try:
# # #         csv.field_size_limit(max_int_val)
# # #         break
# # #     except OverflowError:
# # #         max_int_val //= 10 # تقسیم صحیح برای کاهش سریع‌تر
# # #         if max_int_val == 0: # جلوگیری از حلقه بی‌نهایت اگر به صفر برسد
# # #             print("Error: Could not set a valid csv.field_size_limit.")
# # #             sys.exit(1) # خروج از برنامه اگر نتوانیم حد را تنظیم کنیم
# # # # --- پایان بخش اضافه شده ---

# # # # --- پارامترهای اصلی ---
# # # OFFSET_PACKETS = 15
# # # MIN_PACKETS_AFTER_OFFSET = 20
# # # MIN_TOTAL_FLOW_LENGTH = OFFSET_PACKETS + MIN_PACKETS_AFTER_OFFSET

# # # BASE_OUTPUT_DIR = Path('output_data')
# # # CSV_INPUT_BASE_DIR = BASE_OUTPUT_DIR / 'csv_files_organized_for_converter'
# # # NPY_OUTPUT_BASE_DIR = BASE_OUTPUT_DIR / 'npy_temp_files'
# # # # --- ---

# # # def convert_csv_rows_to_npy_segments(rows_list, csv_file_path_for_log=""):
# # #     """
# # #     ردیف‌های خوانده شده از یک یا چند فایل CSV را به سگمنت‌های NPY تبدیل می‌کند.
# # #     """
# # #     dataset_segments = []
# # #     processed_rows_count = 0
# # #     valid_segments_count = 0

# # #     for i, row_str_list in enumerate(rows_list):
# # #         try:
# # #             # انتظار می‌رود هر ردیف حداقل 10 ستون داشته باشد:
# # #             # pcap_name, src_ip, src_port, dst_ip, dst_port, protocol, start_ts, packet_count, timestamps_str, sizes_str
# # #             if len(row_str_list) < 10:
# # #                 # print(f"Warning: Row {i} in {csv_file_path_for_log} has insufficient columns ({len(row_str_list)}). Skipping.")
# # #                 continue

# # #             original_length_str = row_str_list[7]
# # #             timestamps_str = row_str_list[8]
# # #             sizes_str = row_str_list[9]

# # #             if not original_length_str.isdigit():
# # #                 # print(f"Warning: Invalid packet_count '{original_length_str}' in row {i} of {csv_file_path_for_log}. Skipping.")
# # #                 continue
            
# # #             original_length = int(original_length_str)
# # #             processed_rows_count += 1

# # #             if original_length < MIN_TOTAL_FLOW_LENGTH:
# # #                 continue

# # #             # تبدیل رشته‌های کاما-جدا به لیست و سپس به آرایه‌های numpy
# # #             # این بخش می‌تواند منبع خطا باشد اگر رشته‌ها خالی یا با فرمت نادرست باشند
# # #             ts_list = [float(t) for t in timestamps_str.split(',') if t] # حذف رشته‌های خالی احتمالی
# # #             sizes_list = [int(s) for s in sizes_str.split(',') if s]   # حذف رشته‌های خالی احتمالی

# # #             if len(ts_list) != original_length or len(sizes_list) != original_length:
# # #                 # print(f"Warning: Mismatch in parsed lengths for row {i} in {csv_file_path_for_log}. Expected {original_length}, got ts:{len(ts_list)}, sizes:{len(sizes_list)}. Skipping.")
# # #                 continue
            
# # #             ts_full = np.array(ts_list, dtype=float)
# # #             sizes_full = np.array(sizes_list, dtype=int)

# # #             ts_offsetted = ts_full[OFFSET_PACKETS:]
# # #             sizes_offsetted = sizes_full[OFFSET_PACKETS:]
# # #             current_flow_length_after_offset = len(ts_offsetted)

# # #             for t_start_index in range(0, current_flow_length_after_offset, MIN_PACKETS_AFTER_OFFSET):
# # #                 t_end_index = t_start_index + MIN_PACKETS_AFTER_OFFSET
# # #                 if t_end_index <= current_flow_length_after_offset:
# # #                     segment_ts = ts_offsetted[t_start_index:t_end_index]
# # #                     segment_sizes = sizes_offsetted[t_start_index:t_end_index]

# # #                     if len(segment_ts) == MIN_PACKETS_AFTER_OFFSET and \
# # #                        (len(segment_ts) <= 1 or np.all(np.diff(segment_ts) > 0.00000001)):
# # #                         dataset_segments.append([segment_sizes, segment_ts])
# # #                         valid_segments_count += 1
# # #         except ValueError as ve:
# # #             # print(f"ValueError processing row {i} in {csv_file_path_for_log} (content: {str(row_str_list)[:100]}...): {ve}. Skipping row.")
# # #             continue
# # #         except IndexError as ie:
# # #             # print(f"IndexError processing row {i} in {csv_file_path_for_log} (content: {str(row_str_list)[:100]}...): {ie}. Skipping row.")
# # #             continue
# # #         except Exception as e:
# # #             # print(f"Unexpected error processing row {i} in {csv_file_path_for_log} (content: {str(row_str_list)[:100]}...): {e}. Skipping row.")
# # #             continue
            
# # #     # print(f"  From {processed_rows_count} processed flow rows, generated {valid_segments_count} valid NPY segments.")
# # #     if not dataset_segments:
# # #         return np.array([]) # برگرداندن آرایه خالی اگر هیچ سگمنتی تولید نشد
# # #     return np.asarray(dataset_segments)

# # # def process_and_save_class_npy(class_name, crypto_name):
# # #     """
# # #     فایل‌های CSV برای یک ترکیب کلاس/کریپتو را می‌خواند، به NPY تبدیل می‌کند و ذخیره می‌نماید.
# # #     """
# # #     crypto_dir_path = CSV_INPUT_BASE_DIR / class_name / crypto_name
# # #     all_rows_for_this_category = []
    
# # #     csv_files_in_category = list(crypto_dir_path.glob('*.csv'))
# # #     if not csv_files_in_category:
# # #         print(f"No CSV files found in {crypto_dir_path}. Skipping NPY generation for {class_name}/{crypto_name}.")
# # #         return

# # #     for csv_file_path_obj in csv_files_in_category:
# # #         csv_file_path_str = str(csv_file_path_obj)
# # #         try:
# # #             with open(csv_file_path_obj, 'r', newline='', encoding='utf-8') as f_csv:
# # #                 reader = csv.reader(f_csv)
# # #                 all_rows_for_this_category.extend(list(reader))
# # #         except Exception as e:
# # #             print(f"Error reading CSV file {csv_file_path_str}: {e}")
# # #             # اگر یک فایل CSV مشکل داشت، ادامه می‌دهیم با بقیه فایل‌ها در همان دسته
# # #             continue 

# # #     if not all_rows_for_this_category:
# # #         print(f"No data rows could be read for NPY conversion in {class_name}/{crypto_name}. Skipping.")
# # #         return

# # #     print(f"  Processing {len(all_rows_for_this_category)} flow rows from {class_name}/{crypto_name} for NPY segments...")
# # #     dataset_npy_segments = convert_csv_rows_to_npy_segments(all_rows_for_this_category, str(crypto_dir_path))

# # #     if dataset_npy_segments.size == 0:
# # #         print(f"  No NPY segments created for {class_name}/{crypto_name} after processing. Skipping save.")
# # #         return

# # #     npy_output_category_dir = NPY_OUTPUT_BASE_DIR / class_name / crypto_name
# # #     npy_output_category_dir.mkdir(parents=True, exist_ok=True) # ایجاد پوشه‌ها در صورت نیاز

# # #     output_npy_filename = f"{class_name}_{crypto_name}_ode_const_{MIN_PACKETS_AFTER_OFFSET}.npy"
# # #     output_npy_path = npy_output_category_dir / output_npy_filename
    
# # #     try:
# # #         np.save(str(output_npy_path), dataset_npy_segments)
# # #         print(f"  Saved NPY: {output_npy_path} with shape {dataset_npy_segments.shape}")
# # #     except Exception as e:
# # #         print(f"  Error saving NPY file {output_npy_path}: {e}")


# # # if __name__ == '__main__':
# # #     if not CSV_INPUT_BASE_DIR.is_dir():
# # #         print(f"Error: CSV input directory not found: {CSV_INPUT_BASE_DIR}")
# # #         print("Please ensure 01_generic_parser.py and 02_csv_organizer.py have been run successfully.")
# # #         sys.exit(1) # خروج اگر پوشه ورودی وجود ندارد
    
# # #     NPY_OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True) # ایجاد پوشه خروجی اصلی

# # #     print(f"\nStarting CSV to NPY conversion from: {CSV_INPUT_BASE_DIR}")
    
# # #     # پیمایش پوشه‌های کلاس‌ها
# # #     for class_folder_obj in CSV_INPUT_BASE_DIR.iterdir():
# # #         if class_folder_obj.is_dir():
# # #             class_name = class_folder_obj.name
# # #             # پیمایش پوشه‌های وضعیت رمزنگاری
# # #             for crypto_folder_obj in class_folder_obj.iterdir():
# # #                 if crypto_folder_obj.is_dir():
# # #                     crypto_name = crypto_folder_obj.name
# # #                     print(f"\nProcessing CSVs for Category: '{class_name}' / '{crypto_name}' from path: {crypto_folder_obj}")
# # #                     process_and_save_class_npy(class_name, crypto_name)
    
# # #     print(f"\n--- CSV to NPY conversion complete. Check folder: {NPY_OUTPUT_BASE_DIR} ---")
    
    
    

# # # # # 03_traffic_csv_converter.py
# # # # import numpy as np
# # # # import os
# # # # import csv
# # # # import glob # برای پیمایش فایل‌ها

# # # # # مقادیر زیر را مطابق نیازتان تنظیم کنید
# # # # OFFSET_PACKETS = 15  # تعداد بسته‌های اولیه که نادیده گرفته می‌شوند
# # # # MIN_PACKETS_AFTER_OFFSET = 20 # تعداد بسته‌های متوالی برای هر نمونه (همان LENGTH مقاله شما)
# # # # MIN_TOTAL_FLOW_LENGTH = OFFSET_PACKETS + MIN_PACKETS_AFTER_OFFSET 

# # # # # مسیر ورودی CSV های سازماندهی شده (خروجی مرحله 2)
# # # # CSV_INPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')
# # # # # مسیر خروجی برای فایل‌های NPY موقت (ورودی مرحله 4)
# # # # NPY_OUTPUT_BASE_DIR = os.path.join('output_data', 'npy_temp_files')


# # # # def convert_csv_rows_to_npy_segments(rows_list):
# # # #     dataset_segments = []
# # # #     segments_counter = 0

# # # #     for i, row_str_list in enumerate(rows_list):
# # # #         try:
# # # #             original_length = int(row_str_list[7]) # ستون هشتم (ایندکس 7) تعداد بسته‌هاست
            
# # # #             if original_length < MIN_TOTAL_FLOW_LENGTH:
# # # #                 continue

# # # #             ts_full_str = row_str_list[8].split(',') # ستون نهم (ایندکس 8) زمان‌های نسبی
# # # #             sizes_full_str = row_str_list[9].split(',') # ستون دهم (ایندکس 9) اندازه‌ها
            
# # # #             if len(ts_full_str) != original_length or len(sizes_full_str) != original_length:
# # # #                 # print(f"Warning: Mismatch in length for row {i} in current CSV. Expected {original_length}, got ts:{len(ts_full_str)}, sizes:{len(sizes_full_str)}. Skipping row.")
# # # #                 continue
            
# # # #             ts_full = np.array(ts_full_str, dtype=float)
# # # #             sizes_full = np.array(sizes_full_str, dtype=int)

# # # #             ts_offsetted = ts_full[OFFSET_PACKETS:]
# # # #             sizes_offsetted = sizes_full[OFFSET_PACKETS:]
# # # #             current_flow_length_after_offset = len(ts_offsetted)

# # # #             for t_start_index in range(0, current_flow_length_after_offset, MIN_PACKETS_AFTER_OFFSET):
# # # #                 t_end_index = t_start_index + MIN_PACKETS_AFTER_OFFSET
# # # #                 if t_end_index <= current_flow_length_after_offset:
# # # #                     segment_ts = ts_offsetted[t_start_index:t_end_index]
# # # #                     segment_sizes = sizes_offsetted[t_start_index:t_end_index]

# # # #                     if len(segment_ts) == MIN_PACKETS_AFTER_OFFSET and \
# # # #                        (len(segment_ts) <= 1 or np.all(np.diff(segment_ts) > 0.00000001)):
# # # #                         dataset_segments.append([segment_sizes, segment_ts])
# # # #                         segments_counter += 1
# # # #         except ValueError as ve:
# # # #             # print(f"ValueError processing row {i} (content: {row_str_list[:10]}...): {ve}. Skipping row.")
# # # #             continue
# # # #         except IndexError as ie:
# # # #             # print(f"IndexError processing row {i} (content: {row_str_list[:10]}...): {ie}. Ensure CSV format is correct. Skipping row.")
# # # #             continue
# # # #         except Exception as e:
# # # #             # print(f"Unexpected error processing row {i} (content: {row_str_list[:10]}...): {e}. Skipping row.")
# # # #             continue
            
# # # #     if not dataset_segments:
# # # #         return np.array([])
# # # #     return np.asarray(dataset_segments)

# # # # def process_and_save_class_npy(class_dir_abs, crypto_dir_abs, class_name, crypto_name):
# # # #     all_rows_for_this_crypto_class = []
    
# # # #     for csv_file_path in glob.glob(os.path.join(crypto_dir_abs, '*.csv')):
# # # #         try:
# # # #             with open(csv_file_path, 'r', newline='') as f_csv:
# # # #                 reader = csv.reader(f_csv)
# # # #                 # از هدر صرف نظر نمی‌کنیم چون فایل‌های CSV ما هدر ندارند (بر اساس خروجی 01_generic_parser.py)
# # # #                 all_rows_for_this_crypto_class.extend(list(reader))
# # # #         except Exception as e:
# # # #             print(f"Error reading CSV file {csv_file_path}: {e}")
# # # #             continue

# # # #     if not all_rows_for_this_crypto_class:
# # # #         print(f"No data rows found for NPY conversion in {class_name}/{crypto_name}. Skipping.")
# # # #         return

# # # #     print(f"  Processing {len(all_rows_for_this_crypto_class)} flow rows from {class_name}/{crypto_name} for NPY segments...")
# # # #     dataset_npy_segments = convert_csv_rows_to_npy_segments(all_rows_for_this_crypto_class)

# # # #     if dataset_npy_segments.size == 0:
# # # #         print(f"  No NPY segments created for {class_name}/{crypto_name} after processing. Skipping save.")
# # # #         return

# # # #     npy_output_class_dir = os.path.join(NPY_OUTPUT_BASE_DIR, class_name)
# # # #     npy_output_crypto_dir = os.path.join(npy_output_class_dir, crypto_name)
# # # #     if not os.path.exists(npy_output_crypto_dir):
# # # #         os.makedirs(npy_output_crypto_dir)

# # # #     # نامگذاری مشابه ODE-Flow برای سازگاری با datasets_generator در مرحله بعد
# # # #     # ما دیگر _train و _test را در این مرحله جدا نمی‌کنیم. این کار در 04_datasets_generator.py انجام می‌شود.
# # # #     output_npy_filename = f"{class_name}_{crypto_name}_ode_const_{MIN_PACKETS_AFTER_OFFSET}.npy"
# # # #     output_npy_path = os.path.join(npy_output_crypto_dir, output_npy_filename)
    
# # # #     try:
# # # #         np.save(output_npy_path, dataset_npy_segments)
# # # #         print(f"  Saved NPY: {output_npy_path} with shape {dataset_npy_segments.shape}")
# # # #     except Exception as e:
# # # #         print(f"  Error saving NPY file {output_npy_path}: {e}")


# # # # if __name__ == '__main__':
# # # #     if not os.path.isdir(CSV_INPUT_BASE_DIR):
# # # #         print(f"Error: CSV input directory not found: {CSV_INPUT_BASE_DIR}")
# # # #         print("Please run 01_generic_parser.py and 02_csv_organizer.py first.")
# # # #     else:
# # # #         if not os.path.exists(NPY_OUTPUT_BASE_DIR):
# # # #             os.makedirs(NPY_OUTPUT_BASE_DIR)

# # # #         print(f"\nStarting CSV to NPY conversion from: {CSV_INPUT_BASE_DIR}")
# # # #         for class_folder_name in os.listdir(CSV_INPUT_BASE_DIR):
# # # #             class_folder_path_abs = os.path.join(CSV_INPUT_BASE_DIR, class_folder_name)
# # # #             if os.path.isdir(class_folder_path_abs):
# # # #                 for crypto_folder_name in os.listdir(class_folder_path_abs):
# # # #                     crypto_folder_path_abs = os.path.join(class_folder_path_abs, crypto_folder_name)
# # # #                     if os.path.isdir(crypto_folder_path_abs):
# # # #                         print(f"\nProcessing CSVs in: {crypto_folder_path_abs} for class '{class_folder_name}', crypto '{crypto_folder_name}'")
# # # #                         process_and_save_class_npy(class_folder_path_abs, crypto_folder_path_abs, 
# # # #                                                    class_folder_name, crypto_folder_name)
        
# # # #         print(f"\n--- CSV to NPY conversion complete. Check folder: {NPY_OUTPUT_BASE_DIR} ---")