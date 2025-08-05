# filename: 00-convert_pcap.py

import os
import subprocess
import time
import sys
from tqdm import tqdm

def convert_all_pcapng_to_pcap(base_directory="ds"):
    """
    Recursively finds all .pcapng files and converts them to the .pcap format using 'editcap'.
    This step is crucial for compatibility with some parsing libraries.
    """
    print(f"--- [1/5] Starting PCAPNG to PCAP Conversion ---")
    print(f"Base Directory: '{base_directory}'")

    try:
        subprocess.run(['editcap', '-h'], capture_output=True, check=True)
        print("✅ 'editcap' command found and working correctly.")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("\n❌ --- FATAL ERROR ---")
        print("'editcap' command not found. Please ensure Wireshark is installed and its")
        print("command-line tools directory is included in your system's PATH variable.")
        return False

    print("\nScanning for .pcapng files...")
    pcapng_files_to_process = [
        os.path.join(root, f)
        for root, _, files in os.walk(base_directory)
        for f in files if f.lower().endswith(".pcapng")
    ]

    if not pcapng_files_to_process:
        print("No .pcapng files found to convert. Skipping this step.")
        return True

    print(f"Found {len(pcapng_files_to_process)} .pcapng files to process.")

    log_file_path = "00-convert_pcap_log.txt"
    converted_count, failed_count, skipped_count = 0, 0, 0

    with open(log_file_path, "w") as log_file:
        log_file.write(f"Conversion Log - {time.ctime()}\n" + "="*40 + "\n")
        print(f"Starting conversion... (Details will be saved to '{log_file_path}')")

        with tqdm(total=len(pcapng_files_to_process), desc="[1/5] Converting PCAPNG", unit="file", ncols=100) as pbar:
            for pcapng_path in pcapng_files_to_process:
                pbar.set_postfix_str(os.path.basename(pcapng_path), refresh=True)
                pcap_path = os.path.splitext(pcapng_path)[0] + '.pcap'

                if os.path.exists(pcap_path):
                    log_file.write(f"[SKIPPED] Output file already exists: {pcap_path}\n")
                    skipped_count += 1
                else:
                    command = ['editcap', '-F', 'pcap', pcapng_path, pcap_path]
                    try:
                        subprocess.run(command, check=True, capture_output=True, text=True)
                        log_file.write(f"[SUCCESS] Converted '{pcapng_path}' to '{pcap_path}'\n")
                        converted_count += 1
                    except subprocess.CalledProcessError as e:
                        log_file.write(f"[FAILED] Could not convert '{pcapng_path}'.\n     Error: {e.stderr.strip()}\n")
                        failed_count += 1
                pbar.update(1)

    print("\n--- [Step 1] Conversion Summary ---")
    print(f"   Successfully converted: {converted_count}")
    print(f"   Files failed to convert: {failed_count}")
    print(f"   Skipped (already converted): {skipped_count}")
    if failed_count > 0:
        print(f"⚠️  Check '{log_file_path}' for details on failures.")
    
    return failed_count == 0

if __name__ == "__main__":
    start_time = time.time()
    success = convert_all_pcapng_to_pcap(base_directory="ds")
    end_time = time.time()
    print(f"--- Step 1 finished in {end_time - start_time:.2f} seconds ---")
    if not success:
        sys.exit(1)












# # filename: 00_convert_pcap.py

# import os
# import subprocess
# import time
# from tqdm import tqdm

# def convert_all_pcapng_to_pcap(base_directory="ds"):
#     """
#     Recursively finds all .pcapng files in the specified directory and converts
#     them to the .pcap format using the 'editcap' command-line tool.

#     This step is crucial for compatibility with some parsing libraries that
#     struggle with the pcapng format.

#     Args:
#         base_directory (str): The root directory of the dataset.
#     """
#     print(f"--- [1/5] Starting PCAPNG to PCAP Conversion ---")
#     print(f"Base Directory: '{base_directory}'")

#     try:
#         subprocess.run(['editcap', '-h'], capture_output=True, check=True)
#         print("✅ 'editcap' command found and working correctly.")
#     except (FileNotFoundError, subprocess.CalledProcessError):
#         print("\n❌ --- FATAL ERROR ---")
#         print("'editcap' command not found. Please ensure Wireshark is installed and its")
#         print("command-line tools directory is included in your system's PATH variable.")
#         return False # Indicate failure

#     print("\nScanning for .pcapng files...")
#     pcapng_files_to_process = [
#         os.path.join(root, f)
#         for root, _, files in os.walk(base_directory)
#         for f in files if f.lower().endswith(".pcapng")
#     ]

#     if not pcapng_files_to_process:
#         print("No .pcapng files found to convert. Skipping this step.")
#         return True # Indicate success (nothing to do)

#     print(f"Found {len(pcapng_files_to_process)} .pcapng files to process.")

#     log_file_path = "00_convert_pcap_log.txt"
#     converted_count, failed_count, skipped_count = 0, 0, 0

#     with open(log_file_path, "w") as log_file:
#         log_file.write(f"Conversion Log - {time.ctime()}\n" + "="*40 + "\n")
#         print(f"Starting conversion... (Details will be saved to '{log_file_path}')")

#         with tqdm(total=len(pcapng_files_to_process), desc="[1/5] Converting PCAPNG", unit="file", ncols=100) as pbar:
#             for pcapng_path in pcapng_files_to_process:
#                 pbar.set_postfix_str(os.path.basename(pcapng_path), refresh=True)
#                 pcap_path = os.path.splitext(pcapng_path)[0] + '.pcap'

#                 if os.path.exists(pcap_path):
#                     log_file.write(f"[SKIPPED] Output file already exists: {pcap_path}\n")
#                     skipped_count += 1
#                 else:
#                     command = ['editcap', '-F', 'pcap', pcapng_path, pcap_path]
#                     try:
#                         subprocess.run(command, check=True, capture_output=True, text=True)
#                         log_file.write(f"[SUCCESS] Converted '{pcapng_path}' to '{pcap_path}'\n")
#                         converted_count += 1
#                     except subprocess.CalledProcessError as e:
#                         log_file.write(f"[FAILED] Could not convert '{pcapng_path}'.\n     Error: {e.stderr.strip()}\n")
#                         failed_count += 1
#                 pbar.update(1)

#     print("\n--- [Step 1] Conversion Summary ---")
#     print(f"   Successfully converted: {converted_count}")
#     print(f"   Files failed to convert: {failed_count}")
#     print(f"   Skipped (already converted): {skipped_count}")
#     if failed_count > 0:
#         print(f"⚠️  Check '{log_file_path}' for details on failures.")
    
#     return failed_count == 0

# if __name__ == "__main__":
#     start_time = time.time()
#     success = convert_all_pcapng_to_pcap(base_directory="ds")
#     end_time = time.time()
#     print(f"--- Step 1 finished in {end_time - start_time:.2f} seconds ---")
#     if not success:
#         sys.exit(1)
        
        
# # # 00-convert_pcap.py
# # import os
# # import subprocess
# # import time
# # from tqdm import tqdm

# # def convert_all_pcapng_to_pcap(base_directory="ds"):
# #     """
# #     به صورت بازگشتی در دایرکتوری مشخص شده جستجو کرده و تمام فایل‌های
# #     .pcapng را با استفاده از ابزار editcap به فرمت .pcap تبدیل می‌کند.
# #     """
# #     print(f"--- 1. Starting PCAPNG to PCAP Conversion ---")
# #     print(f"Base Directory: '{base_directory}'")
    
# #     try:
# #         subprocess.run(['editcap', '-h'], capture_output=True, check=True)
# #         print("✅ 'editcap' command found and working correctly.")
# #     except (FileNotFoundError, subprocess.CalledProcessError):
# #         print("\n❌ --- FATAL ERROR --- 'editcap' command not found. Please install Wireshark.")
# #         return

# #     print("\nScanning for .pcapng files to process...")
# #     pcapng_files_to_process = [os.path.join(root, f) for root, _, files in os.walk(base_directory) for f in files if f.lower().endswith(".pcapng")]
    
# #     if not pcapng_files_to_process:
# #         print("No .pcapng files found to convert. Skipping this step.")
# #         return
        
# #     print(f"Found {len(pcapng_files_to_process)} .pcapng files.")
    
# #     log_file_path = "00-convert_pcap_log.txt"
# #     converted_count, failed_count, skipped_count = 0, 0, 0
# #     with open(log_file_path, "w") as log_file:
# #         log_file.write(f"Conversion Log - {time.ctime()}\n" + "="*40 + "\n")
        
# #         print(f"\nStarting conversion... (Details in '{log_file_path}')")
        
# #         with tqdm(total=len(pcapng_files_to_process), desc="[1/5] Converting PCAPNG", unit="file", ncols=100) as pbar:
# #             for pcapng_path in pcapng_files_to_process:
# #                 pbar.set_postfix_str(os.path.basename(pcapng_path), refresh=True)
# #                 pcap_path = os.path.splitext(pcapng_path)[0] + '.pcap'

# #                 if os.path.exists(pcap_path):
# #                     log_file.write(f"[SKIPPED] Output file already exists: {pcap_path}\n")
# #                     skipped_count += 1
# #                     pbar.update(1)
# #                     continue

# #                 command = ['editcap', '-F', 'pcap', pcapng_path, pcap_path]
# #                 try:
# #                     subprocess.run(command, check=True, capture_output=True, text=True)
# #                     log_file.write(f"[SUCCESS] Converted '{pcapng_path}' to '{pcap_path}'\n")
# #                     converted_count += 1
# #                 except subprocess.CalledProcessError as e:
# #                     log_file.write(f"[FAILED] Could not convert '{pcapng_path}'.\n     Error: {e.stderr.strip()}\n")
# #                     failed_count += 1
# #                 pbar.update(1)

# #     print("\n--- [Step 1] Conversion Summary ---")
# #     print(f"   Successfully converted: {converted_count}")
# #     print(f"   Failed to convert:      {failed_count}")
# #     print(f"   Skipped (already done): {skipped_count}")
# #     if failed_count > 0: print(f"⚠️  Check '{log_file_path}' for details on failures.")

# # # import os
# # # import subprocess
# # # import time
# # # from tqdm import tqdm

# # # def convert_all_pcapng_to_pcap(base_directory="ds", delete_original=False):
# # #     """
# # #     به صورت بازگشتی در دایرکتوری مشخص شده جستجو کرده و تمام فایل‌های
# # #     .pcapng را با استفاده از ابزار editcap به فرمت .pcap تبدیل می‌کند.
# # #     - از tqdm برای نمایش نوار پیشرفت استفاده می‌کند.
# # #     - لاگ‌های دقیق برای هر عملیات چاپ می‌کند.
# # #     """
# # #     print(f"--- Starting PCAPNG to PCAP Conversion ---")
# # #     print(f"Base Directory: '{base_directory}'")
    
# # #     # ------------------ بررسی اولیه ------------------
# # #     try:
# # #         # با استفاده از capture_output=True خروجی‌های استاندارد را مخفی نگه می‌داریم
# # #         subprocess.run(['editcap', '-h'], capture_output=True, check=True)
# # #         print("✅ 'editcap' command found and working correctly.")
# # #     except (FileNotFoundError, subprocess.CalledProcessError):
# # #         print("\n❌ --- FATAL ERROR ---")
# # #         print("'editcap' command not found or not working correctly.")
# # #         print("Please ensure Wireshark is installed and its command-line tools")
# # #         print("directory is included in your system's PATH environment variable.")
# # #         print("Aborting script.")
# # #         return

# # #     # ------------------ مرحله 1: پیدا کردن تمام فایل‌های .pcapng ------------------
# # #     print("\nScanning for .pcapng files to process...")
# # #     pcapng_files_to_process = []
# # #     for root, _, files in os.walk(base_directory):
# # #         for filename in files:
# # #             if filename.lower().endswith(".pcapng"):
# # #                 pcapng_files_to_process.append(os.path.join(root, filename))
    
# # #     if not pcapng_files_to_process:
# # #         print("No .pcapng files found to convert. Exiting.")
# # #         return
        
# # #     print(f"Found {len(pcapng_files_to_process)} .pcapng files.")

# # #     # ------------------ مرحله 2: شروع فرآیند تبدیل با نوار پیشرفت ------------------
# # #     converted_count = 0
# # #     failed_count = 0
# # #     skipped_count = 0
    
# # #     # ایجاد یک فایل لاگ برای ذخیره جزئیات
# # #     log_file_path = "00-convert_pcap_log.txt"
# # #     with open(log_file_path, "w") as log_file:
# # #         log_file.write(f"Conversion Log - {time.ctime()}\n")
# # #         log_file.write("="*40 + "\n")
        
# # #         print(f"\nStarting conversion process... (Details will be saved to '{log_file_path}')")
        
# # #         # استفاده از tqdm برای نمایش نوار پیشرفت
# # #         with tqdm(total=len(pcapng_files_to_process), desc="Converting files", unit="file") as pbar:
# # #             for pcapng_path in pcapng_files_to_process:
# # #                 pbar.set_postfix_str(os.path.basename(pcapng_path), refresh=True)
                
# # #                 # ساخت نام فایل خروجی با پسوند .pcap
# # #                 pcap_path = os.path.splitext(pcapng_path)[0] + '.pcap'

# # #                 # اگر فایل .pcap از قبل وجود داشت، از تبدیل مجدد آن صرف نظر کن
# # #                 if os.path.exists(pcap_path):
# # #                     log_entry = f"[SKIPPED] Output file already exists: {pcap_path}\n"
# # #                     log_file.write(log_entry)
# # #                     skipped_count += 1
# # #                     pbar.update(1)
# # #                     continue

# # #                 # ساخت و اجرای دستور editcap
# # #                 command = [
# # #                     'editcap',
# # #                     '-F', 'pcap',  # فرمت خروجی را pcap تعیین کن
# # #                     pcapng_path,   # فایل ورودی
# # #                     pcap_path      # فایل خروجی
# # #                 ]

# # #                 try:
# # #                     # اجرای دستور در خط فرمان
# # #                     result = subprocess.run(command, check=True, capture_output=True, text=True)
# # #                     log_entry = f"[SUCCESS] Converted '{pcapng_path}' to '{pcap_path}'\n"
# # #                     log_file.write(log_entry)
# # #                     converted_count += 1

# # #                     if delete_original:
# # #                         os.remove(pcapng_path)
# # #                         log_file.write(f"  [DELETED] Original file: {pcapng_path}\n")

# # #                 except subprocess.CalledProcessError as e:
# # #                     log_entry = f"[FAILED] Could not convert '{pcapng_path}'.\n     Error: {e.stderr.strip()}\n"
# # #                     log_file.write(log_entry)
# # #                     failed_count += 1
                
# # #                 # به‌روزرسانی نوار پیشرفت
# # #                 pbar.update(1)

# # #     # ------------------ نمایش خلاصه نهایی ------------------
# # #     print("\n--- Conversion Summary ---")
# # #     print(f"   Successfully converted: {converted_count} files")
# # #     print(f"   Failed to convert:      {failed_count} files")
# # #     print(f"   Skipped (already done): {skipped_count} files")
# # #     print(f"   Total files scanned:    {len(pcapng_files_to_process)}")
# # #     print("--------------------------")
# # #     if failed_count > 0:
# # #         print(f"⚠️  {failed_count} files failed to convert. Please check '{log_file_path}' for details.")

# # # if __name__ == "__main__":
# # #     start_time = time.time()
    
# # #     # نام پوشه اصلی دیتاست شما
# # #     dataset_folder = 'ds'
    
# # #     # اگر می‌خواهید فایل‌های .pcapng اصلی بعد از تبدیل موفق حذف شوند، این را True کنید
# # #     # هشدار: این کار غیرقابل بازگشت است!
# # #     DELETE_ORIGINAL_PCAPNG = False
    
# # #     if not os.path.isdir(dataset_folder):
# # #         print(f"Error: Directory '{dataset_folder}' not found. Make sure this script is in the same directory as your 'ds' folder.")
# # #     else:
# # #         convert_all_pcapng_to_pcap(dataset_folder, delete_original=DELETE_ORIGINAL_PCAPNG)
            
# # #     total_time = time.time() - start_time
# # #     print(f"\n--- Total conversion process finished in {total_time:.2f} seconds ---")






# # # # import os
# # # # import subprocess

# # # # def convert_all_pcapng_to_pcap(base_directory="ds"):
# # # #     """
# # # #     به صورت بازگشتی در دایرکتوری مشخص شده جستجو کرده و تمام فایل‌های
# # # #     .pcapng را با استفاده از ابزار editcap به فرمت .pcap تبدیل می‌کند.
# # # #     """
# # # #     print(f"Starting conversion process in directory: '{base_directory}'...")
    
# # # #     converted_count = 0
# # # #     failed_count = 0
# # # #     skipped_count = 0
    
# # # #     # بررسی وجود editcap قبل از شروع
# # # #     try:
# # # #         subprocess.run(['editcap', '-h'], capture_output=True, check=True)
# # # #     except (FileNotFoundError, subprocess.CalledProcessError):
# # # #         print("\n--- ERROR ---")
# # # #         print("'editcap' command not found or not working correctly.")
# # # #         print("Please ensure Wireshark is installed and its command-line tools")
# # # #         print("directory is included in your system's PATH environment variable.")
# # # #         print("Aborting script.")
# # # #         return

# # # #     # شروع جستجو و تبدیل فایل‌ها
# # # #     for root, _, files in os.walk(base_directory):
# # # #         for filename in files:
# # # #             if filename.endswith(".pcapng"):
# # # #                 pcapng_path = os.path.join(root, filename)
# # # #                 # ساخت نام فایل خروجی با پسوند .pcap
# # # #                 pcap_path = os.path.splitext(pcapng_path)[0] + '.pcap'

# # # #                 # اگر فایل .pcap از قبل وجود داشت، از تبدیل مجدد آن صرف نظر کن
# # # #                 if os.path.exists(pcap_path):
# # # #                     print(f"Skipping: {pcap_path} (already exists)")
# # # #                     skipped_count += 1
# # # #                     continue

# # # #                 print(f"Converting: {pcapng_path}")

# # # #                 # ساخت و اجرای دستور editcap
# # # #                 command = [
# # # #                     'editcap',
# # # #                     '-F', 'pcap',  # فرمت خروجی را pcap تعیین کن
# # # #                     pcapng_path,   # فایل ورودی
# # # #                     pcap_path      # فایل خروجی
# # # #                 ]

# # # #                 try:
# # # #                     # اجرای دستور در خط فرمان
# # # #                     result = subprocess.run(command, check=True, capture_output=True, text=True)
# # # #                     print(f"  -> Successfully created {pcap_path}")
# # # #                     converted_count += 1
                    
# # # #                     # (اختیاری) اگر می‌خواهید فایل .pcapng اصلی بعد از تبدیل حذف شود، این خط را از کامنت خارج کنید
# # # #                     # os.remove(pcapng_path)
# # # #                     # print(f"  -> Removed original file: {pcapng_path}")

# # # #                 except subprocess.CalledProcessError as e:
# # # #                     print(f"  -> FAILED to convert {pcapng_path}")
# # # #                     print(f"     Error from editcap: {e.stderr.strip()}")
# # # #                     failed_count += 1

# # # #     print("\n--- Conversion Summary ---")
# # # #     print(f"Successfully converted: {converted_count} files")
# # # #     print(f"Failed to convert:      {failed_count} files")
# # # #     print(f"Skipped (already done): {skipped_count} files")
# # # #     print("--------------------------")

# # # # if __name__ == "__main__":
# # # #     # نام پوشه اصلی دیتاست خود را اینجا وارد کنید
# # # #     dataset_folder = 'ds'
# # # #     if not os.path.isdir(dataset_folder):
# # # #         print(f"Error: Directory '{dataset_folder}' not found. Make sure this script is in the same directory as your 'ds' folder.")
# # # #     else:
# # # #         convert_all_pcapng_to_pcap(dataset_folder)