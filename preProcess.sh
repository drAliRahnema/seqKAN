#!/bin/bash

# This script runs the entire data preprocessing pipeline from start to finish.
# It should be executed from the root of the project directory.

echo "--- Starting the Full Data Preprocessing Pipeline ---"
set -e # Exit immediately if a command exits with a non-zero status.

# --- Step 0: Cleanup ---
echo -e "\n[Step 0] Cleaning up artifacts from previous runs..."
rm -f ./*_log.txt
if [ -d "output_data" ]; then
    rm -rf ./output_data
    echo "   - Removed 'output_data' directory."
fi
# Optional: remove all generated .pcap files to force re-conversion
# find ./ds -type f -name "*.pcap" -delete -print
echo "Cleanup complete."

# --- Step 1: Convert PCAPNG to PCAP ---
python3 00-convert_pcap.py

# --- Step 2: Parse PCAP to CSV ---
python3 01_generic_parser.py

# --- Step 3: Organize CSV files ---
python3 02_csv_organizer.py

# --- Step 4: Convert CSV to NPY ---
python3 03_traffic_csv_converter.py

# --- Step 5: Generate Final Datasets ---
python3 04_datasets_generator.py

echo -e "\n\n✅ --- Pipeline Finished Successfully! --- ✅"
echo "Your final datasets are ready in the 'output_data/final_dataset' directory."
















# # گام اول: فایل‌های .pcapng را به .pcap تبدیل می‌کند (فایل‌های اصلی دست نخورده باقی می‌مانند)
# python3 00-convert_pcap.py

# # گام دوم: فایل‌های pcap را به csv تبدیل می‌کند (با منطق جدید برای جلوگیری از تکرار)
# python3 01_generic_parser.py

# # گام سوم: فایل‌های csv را بر اساس کلاس و وضعیت رمزنگاری سازماندهی می‌کند
# python3 02_csv_organizer.py

# # گام چهارم: فایل‌های csv را به فرمت npy تبدیل می‌کند
# # (نام فایل را به 03_csv_to_npy.py تغییر دادم تا با بقیه هماهنگ باشد)
# python3 03_csv_to_npy.py

# # گام پنجم: دیتاست‌های نهایی را می‌سازد (شامل دیتاست ترکیبی)
# # (نام فایل را به 04_dataset_generator.py تغییر دادم)
# python3 04_dataset_generator.py


# # python 05_model_trainer.py