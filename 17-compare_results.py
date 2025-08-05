# filename: compare_results.py

import pandas as pd
from pathlib import Path

# مسیر پوشه نتایج را مشخص کنید
# (مطمئن شوید با نام پوشه در اسکریپت 15.py یکی باشد)
RESULTS_DIR = Path('output_data/ablation_results_optimized')

# نام دو دیتاستی که می‌خواهیم مقایسه کنیم
DATASET_1_NAME = "NonEncrypted_Traffic"
DATASET_2_NAME = "Encrypted_Traffic"

# مسیر فایل‌های خلاصه نتایج
file1_path = RESULTS_DIR / DATASET_1_NAME / f"ablation_summary_{DATASET_1_NAME}.csv"
file2_path = RESULTS_DIR / DATASET_2_NAME / f"ablation_summary_{DATASET_2_NAME}.csv"

# بررسی وجود فایل‌ها
if not file1_path.exists() or not file2_path.exists():
    print("Error: One or both summary CSV files not found.")
    print(f"Please ensure these files exist:\n1. {file1_path}\n2. {file2_path}")
    exit()

# خواندن فایل‌های CSV
try:
    df1 = pd.read_csv(file1_path).set_index("Model")
    df2 = pd.read_csv(file2_path).set_index("Model")
except Exception as e:
    print(f"Error reading CSV files: {e}")
    exit()

# تغییر نام ستون‌ها برای واضح‌تر شدن مقایسه
df1 = df1.rename(columns=lambda x: f"{x} ({DATASET_1_NAME})")
df2 = df2.rename(columns=lambda x: f"{x} ({DATASET_2_NAME})")

# ترکیب دو دیتافریم بر اساس نام مدل
comparison_df = pd.concat([df1, df2], axis=1)

# مرتب‌سازی ستون‌ها برای مقایسه بهتر (مثلاً دقت هر دو کنار هم)
cols_to_compare = ["Accuracy", "F1-Score", "Precision", "Recall"]
ordered_cols = []
for col in cols_to_compare:
    if f"{col} ({DATASET_1_NAME})" in comparison_df.columns:
        ordered_cols.append(f"{col} ({DATASET_1_NAME})")
    if f"{col} ({DATASET_2_NAME})" in comparison_df.columns:
        ordered_cols.append(f"{col} ({DATASET_2_NAME})")

# محاسبه افت عملکرد
for col in cols_to_compare:
    col1 = f"{col} ({DATASET_1_NAME})"
    col2 = f"{col} ({DATASET_2_NAME})"
    if col1 in comparison_df.columns and col2 in comparison_df.columns:
        comparison_df[f"{col}_Drop (%)"] = comparison_df[col1] - comparison_df[col2]

# نمایش نتایج در ترمینال
print("--- Performance Comparison: Non-Encrypted vs. Encrypted Traffic ---")
print(comparison_df.to_markdown(floatfmt=".2f"))

# ذخیره نتایج مقایسه در یک فایل CSV جدید
output_comparison_file = RESULTS_DIR / "final_comparison_report.csv"
comparison_df.to_csv(output_comparison_file)
print(f"\n✅ Detailed comparison report saved to: {output_comparison_file}")