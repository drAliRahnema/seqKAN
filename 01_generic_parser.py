# filename: 01_generic_parser.py

import dpkt
import os
import socket
import time
import csv
import sys
from tqdm import tqdm

def inet_to_str(inet):
    """Convert inet object to a string."""
    try:
        return socket.inet_ntop(socket.AF_INET, inet)
    except ValueError:
        return socket.inet_ntop(socket.AF_INET6, inet)

PROTO_DICT = {dpkt.tcp.TCP: "TCP", dpkt.udp.UDP: "UDP"}

def parse_pcap_and_write_csv(pcap_reader, pcap_filepath, file_name_only, pbar):
    """
    Parses packets from a pcap_reader object, aggregates them into flows,
    and writes the flow data to a CSV file.
    """
    pcap_dict = {}
    rows_written = 0
    try:
        for ts, packet_data in pcap_reader:
            try:
                eth = dpkt.ethernet.Ethernet(packet_data)
            except (dpkt.dpkt.NeedData, Exception):
                continue

            if not isinstance(eth.data, dpkt.ip.IP):
                continue
            
            ip_packet = eth.data
            proto_data = ip_packet.data

            if type(proto_data) in PROTO_DICT:
                proto_str = PROTO_DICT[type(proto_data)]
                try:
                    src_ip = inet_to_str(ip_packet.src)
                    dst_ip = inet_to_str(ip_packet.dst)
                    src_port = proto_data.sport
                    dst_port = proto_data.dport
                except AttributeError:
                    continue
                
                session_tuple_key = (src_ip, src_port, dst_ip, dst_port, proto_str)
                if session_tuple_key not in pcap_dict:
                    pcap_dict[session_tuple_key] = (ts, [], [])
                
                start_ts_session, relative_ts_list, size_list = pcap_dict[session_tuple_key]
                relative_ts_list.append(round(ts - start_ts_session, 6))
                size_list.append(len(ip_packet))

    except Exception as e:
        pbar.write(f"  [ERROR] processing packets in {file_name_only}: {e}")

    if pcap_dict:
        csv_file_path = os.path.splitext(pcap_filepath)[0] + ".csv"
        try:
            with open(csv_file_path, 'w', newline='') as csv_file:
                writer = csv.writer(csv_file)
                for key, value in pcap_dict.items():
                    pcap_name_only_base = os.path.splitext(file_name_only)[0]
                    start_ts, rel_ts_list, sizes_list = value
                    if rel_ts_list:
                        rel_ts_str = ",".join(map(str, rel_ts_list))
                        sizes_str = ",".join(map(str, sizes_list))
                        writer.writerow([pcap_name_only_base] + list(key) + [start_ts, len(rel_ts_list), rel_ts_str, sizes_str])
                        rows_written += 1
        except IOError as e:
            pbar.write(f"  [ERROR] Could not write CSV file {csv_file_path}: {e}")
            
    return rows_written

def process_all_pcap_files(base_directory="ds"):
    """
    Processes all pcap files, with intelligent logic to avoid duplicates:
    - If 'file.pcap' and 'file.pcapng' both exist, ONLY 'file.pcap' is processed.
    - Otherwise, any file ending in .pcap or .pcapng is processed.
    """
    print(f"\n--- [2/5] Starting PCAP to CSV Parsing ---")
    
    files_to_process = []
    for root, _, files in os.walk(base_directory):
        file_groups = {}
        for file_name in files:
            if file_name.lower().endswith(('.pcap', '.pcapng')):
                base_name = os.path.splitext(file_name)[0]
                extension = os.path.splitext(file_name)[1].lower()
                if base_name not in file_groups:
                    file_groups[base_name] = []
                file_groups[base_name].append(extension)

        for base_name, exts in file_groups.items():
            chosen_filename = None
            if '.pcap' in exts:
                # Prioritize .pcap if it exists
                for f in files:
                    if os.path.splitext(f)[0] == base_name and f.lower().endswith('.pcap'):
                        chosen_filename = f
                        break
            elif '.pcapng' in exts:
                # Otherwise, use .pcapng
                for f in files:
                    if os.path.splitext(f)[0] == base_name and f.lower().endswith('.pcapng'):
                        chosen_filename = f
                        break
            
            if chosen_filename:
                files_to_process.append(os.path.join(root, chosen_filename))

    print(f"Found {len(files_to_process)} unique PCAP files to process.")
    
    processed_count, skipped_count, error_count = 0, 0, 0
    with tqdm(total=len(files_to_process), desc="[2/5] Parsing PCAPs", unit="file", ncols=100) as pbar:
        for pcap_full_path in files_to_process:
            file_name_only = os.path.basename(pcap_full_path)
            pbar.set_postfix_str(file_name_only, refresh=True)
            
            csv_equivalent_path = os.path.splitext(pcap_full_path)[0] + ".csv"
            if os.path.exists(csv_equivalent_path):
                skipped_count += 1
                pbar.update(1)
                continue
            
            try:
                with open(pcap_full_path, 'rb') as f:
                    pcap_reader = None
                    try:
                        pcap_reader = dpkt.pcap.Reader(f)
                    except (dpkt.dpkt.NeedData, dpkt.dpkt.Error):
                        f.seek(0)
                        try:
                            pcap_reader = dpkt.pcapng.Reader(f)
                        except Exception as e_pcapng:
                            pbar.write(f"  [ERROR] Failed to read {file_name_only} as pcap or pcapng: {e_pcapng}")
                            error_count += 1
                            pbar.update(1)
                            continue
                    
                    rows_written = parse_pcap_and_write_csv(pcap_reader, pcap_full_path, file_name_only, pbar)
                    if rows_written == 0:
                        pbar.write(f"  [WARN] No processable flows found in {file_name_only}")
                    processed_count += 1

            except Exception as e:
                pbar.write(f"  [FATAL] Unexpected error with {file_name_only}: {e}")
                error_count += 1
            pbar.update(1)

    print("\n--- [Step 2] Parsing Summary ---")
    print(f"   Files newly processed:  {processed_count}")
    print(f"   Skipped (CSV existed):  {skipped_count}")
    print(f"   Errors during parsing:  {error_count}")

if __name__ == '__main__':
    start_time = time.time()
    process_all_pcap_files(base_directory="ds")
    end_time = time.time()
    print(f"--- Step 2 finished in {end_time - start_time:.2f} seconds ---")









# # 01_generic_parser.py
# import dpkt
# import os
# import socket
# import time
# import csv
# from tqdm import tqdm

# # ... (توابع inet_to_str و parse_pcap بدون تغییر باقی می‌مانند) ...
# def inet_to_str(inet):
#     try:
#         return socket.inet_ntop(socket.AF_INET, inet)
#     except ValueError:
#         return socket.inet_ntop(socket.AF_INET6, inet)

# PROTO_DICT = {dpkt.tcp.TCP: "TCP", dpkt.udp.UDP: "UDP"}

# def parse_pcap(pcap_reader, pcap_filepath, file_name_only, pbar):
#     pcap_dict = {} 
#     rows_written = 0
#     try:
#         for ts, packet_data in pcap_reader:
#             try:
#                 eth = dpkt.ethernet.Ethernet(packet_data)
#             except (dpkt.dpkt.NeedData, Exception):
#                 continue
#             if not isinstance(eth.data, dpkt.ip.IP): continue 
#             ip_packet = eth.data
#             proto_data = ip_packet.data
#             if type(proto_data) in PROTO_DICT:
#                 proto_str = PROTO_DICT[type(proto_data)]
#                 try:
#                     src_ip = inet_to_str(ip_packet.src)
#                     dst_ip = inet_to_str(ip_packet.dst)
#                     src_port = proto_data.sport
#                     dst_port = proto_data.dport
#                 except AttributeError:
#                     continue 
#                 session_tuple_key = (src_ip, src_port, dst_ip, dst_port, proto_str)
#                 if session_tuple_key not in pcap_dict:
#                     pcap_dict[session_tuple_key] = (ts, [], []) 
#                 start_ts_session, relative_ts_list, size_list = pcap_dict[session_tuple_key]
#                 relative_ts_list.append(round(ts - start_ts_session, 6))
#                 size_list.append(len(ip_packet))
#     except Exception as e:
#          pbar.write(f"  [ERROR] processing packets in {file_name_only}: {e}")

#     if pcap_dict:
#         csv_file_path = os.path.splitext(pcap_filepath)[0] + ".csv"
#         try:
#             with open(csv_file_path, 'w', newline='') as csv_file:
#                 writer = csv.writer(csv_file)
#                 for key, value in pcap_dict.items():
#                     pcap_name_only_base = os.path.splitext(file_name_only)[0]
#                     start_ts, rel_ts_list, sizes_list = value
#                     if rel_ts_list:
#                         rel_ts_str = ",".join(map(str, rel_ts_list))
#                         sizes_str = ",".join(map(str, sizes_list))
#                         writer.writerow([pcap_name_only_base] + list(key) + [start_ts, len(rel_ts_list), rel_ts_str, sizes_str])
#                         rows_written +=1
#         except IOError as e:
#             pbar.write(f"  [ERROR] Could not write CSV file {csv_file_path}: {e}")
#     return rows_written

# def process_all_pcap_files_recursively(base_directory):
#     print(f"\n--- 2. Starting PCAP to CSV Parsing ---")
#     files_to_process = []
#     for root, _, files in os.walk(base_directory):
#         file_groups = {}
#         for file_name in files:
#             if file_name.lower().endswith(('.pcap', '.pcapng')):
#                 base_name, extension = os.path.splitext(file_name)
#                 if base_name not in file_groups: file_groups[base_name] = []
#                 file_groups[base_name].append(extension.lower())
#         for base_name, exts in file_groups.items():
#             chosen_file = None
#             if '.pcap' in exts:
#                 for f in files:
#                     if os.path.splitext(f)[0] == base_name and f.lower().endswith('.pcap'):
#                         chosen_file = f
#                         break
#             elif '.pcapng' in exts:
#                 for f in files:
#                     if os.path.splitext(f)[0] == base_name and f.lower().endswith('.pcapng'):
#                         chosen_file = f
#                         break
#             if chosen_file: files_to_process.append(os.path.join(root, chosen_file))

#     processed_count, skipped_count, error_count = 0, 0, 0
#     with tqdm(total=len(files_to_process), desc="[2/5] Parsing PCAPs", unit="file", ncols=100) as pbar:
#         for pcap_full_path in files_to_process:
#             file_name_only = os.path.basename(pcap_full_path)
#             pbar.set_postfix_str(file_name_only, refresh=True)
#             csv_equivalent_path = os.path.splitext(pcap_full_path)[0] + ".csv"
#             if os.path.exists(csv_equivalent_path):
#                 skipped_count += 1
#                 pbar.update(1)
#                 continue
#             try:
#                 with open(pcap_full_path, 'rb') as f:
#                     pcap_reader = None
#                     try:
#                         pcap_reader = dpkt.pcap.Reader(f)
#                     except (dpkt.dpkt.NeedData, dpkt.dpkt.Error):
#                         f.seek(0)
#                         try:
#                             pcap_reader = dpkt.pcapng.Reader(f)
#                         except Exception as e_pcapng:
#                             pbar.write(f"  [ERROR] reading {file_name_only}: {e_pcapng}")
#                             error_count += 1
#                             pbar.update(1)
#                             continue
                    
#                     rows_written = parse_pcap(pcap_reader, pcap_full_path, file_name_only, pbar)
#                     if rows_written == 0:
#                         pbar.write(f"  [WARN] No processable flows found in {file_name_only}")
#                     processed_count += 1
#             except Exception as e:
#                 pbar.write(f"  [FATAL] Unexpected error with {file_name_only}: {e}")
#                 error_count += 1
#             pbar.update(1)

#     print("\n--- [Step 2] Parsing Summary ---")
#     print(f"   Successfully processed: {processed_count} files")
#     print(f"   Skipped (CSV existed):  {skipped_count} files")
#     print(f"   Errors during parsing:  {error_count} files")













# # # 01_generic_parser.py
# # import dpkt
# # import os
# # import socket
# # import time
# # import csv

# # # تابع تبدیل آدرس IP به رشته
# # def inet_to_str(inet):
# #     try:
# #         return socket.inet_ntop(socket.AF_INET, inet)
# #     except ValueError:
# #         return socket.inet_ntop(socket.AF_INET6, inet)

# # PROTO_DICT = {dpkt.tcp.TCP: "TCP", dpkt.udp.UDP: "UDP"}

# # def parse_pcap(pcap_reader, pcap_filepath, file_name_only):
# #     """
# #     فایل pcap را پردازش کرده و اطلاعات جریان‌ها را استخراج می‌کند.
# #     خروجی را در یک فایل CSV در کنار فایل pcap ذخیره می‌کند.
# #     """
# #     print(f"Processing pcap: {pcap_filepath}")
# #     packets_parsed_count = 0
# #     ip_packets_count = 0
# #     flow_packets_count = 0
    
# #     pcap_dict = {} 

# #     for ts, packet_data in pcap_reader:
# #         packets_parsed_count += 1
# #         try:
# #             eth = dpkt.ethernet.Ethernet(packet_data)
# #         except dpkt.dpkt.NeedData:
# #             continue
# #         except Exception:
# #             continue

# #         if not isinstance(eth.data, dpkt.ip.IP):
# #             continue 
# #         ip_packets_count +=1
# #         ip_packet = eth.data
# #         proto_data = ip_packet.data

# #         if type(proto_data) in PROTO_DICT:
# #             proto_str = PROTO_DICT[type(proto_data)]
# #             try:
# #                 src_ip = inet_to_str(ip_packet.src)
# #                 dst_ip = inet_to_str(ip_packet.dst)
# #                 src_port = proto_data.sport
# #                 dst_port = proto_data.dport
# #             except AttributeError:
# #                 continue 

# #             session_tuple_key = (src_ip, src_port, dst_ip, dst_port, proto_str)
            
# #             if session_tuple_key not in pcap_dict:
# #                 pcap_dict[session_tuple_key] = (ts, [], []) 
            
# #             start_ts_session, relative_ts_list, size_list = pcap_dict[session_tuple_key]
            
# #             relative_ts_list.append(round(ts - start_ts_session, 6))
# #             size_list.append(len(ip_packet)) 
# #             flow_packets_count += 1

# #     # print(f"  Total packets read from pcap: {packets_parsed_count}") # لاگ‌های جزئی‌تر ممکن است در این مرحله خیلی زیاد باشند
# #     # print(f"  Total IP packets processed: {ip_packets_count}")
# #     # print(f"  Total packets assigned to TCP/UDP flows: {flow_packets_count}")
# #     # print(f"  Number of unique flows identified: {len(pcap_dict)}")

# #     if not pcap_dict:
# #         print(f"  No processable TCP/UDP flows found in {pcap_filepath}.")
# #         return

# #     # مسیر فایل CSV در کنار فایل pcap اصلی خواهد بود
# #     csv_file_path = os.path.splitext(pcap_filepath)[0] + ".csv"
# #     rows_written = 0
# #     try:
# #         with open(csv_file_path, 'w', newline='') as csv_file:
# #             writer = csv.writer(csv_file)
# #             for key, value in pcap_dict.items():
# #                 pcap_name_only = os.path.splitext(file_name_only)[0]
# #                 start_ts, rel_ts_list, sizes_list = value
                
# #                 if not rel_ts_list: 
# #                     continue

# #                 rel_ts_str = ",".join(map(str, rel_ts_list))
# #                 sizes_str = ",".join(map(str, sizes_list))
                
# #                 writer.writerow([pcap_name_only] + list(key) + [start_ts, len(rel_ts_list), rel_ts_str, sizes_str])
# #                 rows_written +=1
# #         print(f"  Successfully wrote {rows_written} flows to CSV: {csv_file_path}")
# #     except IOError as e:
# #         print(f"  Could not write CSV file {csv_file_path}: {e}")

# # # در فایل 01_generic_parser.py، این تابع را جایگزین کنید

# # def process_all_pcap_files_recursively(base_directory):
# #     """
# #     تمام فایل‌های pcap را پردازش می‌کند با یک منطق هوشمند برای جلوگیری از تکرار:
# #     - اگر 'file.pcap' و 'file.pcapng' هر دو وجود دارند، فقط 'file.pcap' پردازش می‌شود.
# #     - در غیر این صورت، هر فایلی که پسوند .pcap یا .pcapng دارد پردازش می‌شود.
# #     """
# #     processed_files_count = 0
# #     skipped_files_count = 0
    
# #     # مرحله اول: شناسایی تمام فایل‌ها و اولویت‌بندی آن‌ها
# #     files_to_process = []
# #     for root, _, files in os.walk(base_directory):
# #         # ایجاد یک دیکشنری برای گروه‌بندی فایل‌ها بر اساس نام پایه
# #         # مثال: {'file1': ['.pcap', '.pcapng'], 'file2': ['.pcap']}
# #         file_groups = {}
# #         for file_name in files:
# #             if file_name.lower().endswith(('.pcap', '.pcapng')):
# #                 base_name = os.path.splitext(file_name)[0]
# #                 extension = os.path.splitext(file_name)[1].lower()
# #                 if base_name not in file_groups:
# #                     file_groups[base_name] = []
# #                 file_groups[base_name].append(extension)

# #         # مرحله دوم: انتخاب فایل مناسب برای پردازش از هر گروه
# #         for base_name, exts in file_groups.items():
# #             chosen_file = None
# #             if '.pcap' in exts:
# #                 # اگر نسخه .pcap وجود دارد، همیشه آن را انتخاب کن
# #                 chosen_file = base_name + '.pcap' 
# #                 # Wireshark ممکن است در ویندوز پسوند را تغییر دهد، پس به حروف بزرگ و کوچک حساس نباشیم
# #                 # با جستجوی واقعی فایل، نام دقیق را پیدا می‌کنیم
# #                 for f in files:
# #                     if f.lower() == (base_name + '.pcap').lower():
# #                         chosen_file = f
# #                         break
# #             elif '.pcapng' in exts:
# #                 # اگر فقط نسخه .pcapng وجود دارد، آن را انتخاب کن
# #                 chosen_file = base_name + '.pcapng'
# #                 for f in files:
# #                      if f.lower() == (base_name + '.pcapng').lower():
# #                         chosen_file = f
# #                         break
            
# #             if chosen_file:
# #                 files_to_process.append(os.path.join(root, chosen_file))

# #     # مرحله سوم: پردازش فایل‌های انتخاب شده
# #     for pcap_full_path in files_to_process:
# #         csv_equivalent_path = os.path.splitext(pcap_full_path)[0] + ".csv"

# #         if os.path.exists(csv_equivalent_path):
# #             # print(f"CSV file already exists for {pcap_full_path}. Skipping.")
# #             skipped_files_count += 1
# #             continue
        
# #         # اگر فایل CSV وجود ندارد، pcap را پردازش کن
# #         try:
# #             with open(pcap_full_path, 'rb') as f:
# #                 file_name_only = os.path.basename(pcap_full_path)
# #                 try:
# #                     # اول با فرمت pcap تلاش کن (چون اولویت ماست)
# #                     pcap_reader = dpkt.pcap.Reader(f)
# #                 except (dpkt.dpkt.NeedData, dpkt.dpkt.Error):
# #                     f.seek(0)
# #                     try:
# #                         # اگر نشد با pcapng تلاش کن
# #                         pcap_reader = dpkt.pcapng.Reader(f)
# #                     except Exception as e_pcapng:
# #                         print(f"Error: Could not read {pcap_full_path} as pcap or pcapng: {e_pcapng}")
# #                         continue
                
# #                 parse_pcap(pcap_reader, pcap_full_path, file_name_only)
# #                 processed_files_count += 1

# #         except FileNotFoundError:
# #             print(f"Error: File not found - {pcap_full_path}")
# #         except Exception as e:
# #             print(f"An unexpected error occurred with file {pcap_full_path}: {e}")
            
# #     print(f"\n--- Pcap to CSV Processing Summary ---")
# #     print(f"Total PCAP files processed in this run: {processed_files_count}")
# #     print(f"Total PCAP files skipped (CSV already existed): {skipped_files_count}")
    
# # def process_all_pcap_files_recursively0(base_directory):
# #     """
# #     تمام فایل‌های pcap (.pcap, .pcapng) را در یک دایرکتوری و زیردایرکتوری‌های آن به صورت بازگشتی پردازش می‌کند.
# #     اگر فایل CSV متناظر از قبل وجود داشته باشد، از پردازش آن pcap صرف نظر می‌کند.
# #     """
# #     processed_files_count = 0
# #     skipped_files_count = 0

# #     for root, _, files in os.walk(base_directory):
# #         for file_name in files:
# #             if file_name.lower().endswith(('.pcap', '.pcapng')):
# #                 pcap_full_path = os.path.join(root, file_name)
# #                 csv_equivalent_path = os.path.splitext(pcap_full_path)[0] + ".csv"

# #                 if os.path.exists(csv_equivalent_path):
# #                     # print(f"CSV file already exists for {pcap_full_path}. Skipping.")
# #                     skipped_files_count += 1
# #                     continue
                
# #                 # اگر فایل CSV وجود ندارد، pcap را پردازش کن
# #                 try:
# #                     with open(pcap_full_path, 'rb') as f:
# #                         try:
# #                             pcap_reader = dpkt.pcap.Reader(f)
# #                         except (dpkt.dpkt.NeedData, dpkt.dpkt.Error) as e_pcap:
# #                             f.seek(0) 
# #                             try:
# #                                 pcap_reader = dpkt.pcapng.Reader(f)
# #                             except Exception as e_pcapng:
# #                                 print(f"Error: Could not read {pcap_full_path} as pcap or pcapng: {e_pcapng}")
# #                                 continue
                        
# #                         parse_pcap(pcap_reader, pcap_full_path, file_name)
# #                         processed_files_count += 1

# #                 except FileNotFoundError:
# #                     print(f"Error: File not found - {pcap_full_path}")
# #                 except Exception as e:
# #                     print(f"An unexpected error occurred with file {pcap_full_path}: {e}")
    
# #     print(f"\n--- Pcap to CSV Processing Summary ---")
# #     print(f"Total PCAP files processed in this run: {processed_files_count}")
# #     print(f"Total PCAP files skipped (CSV already existed): {skipped_files_count}")


# # if __name__ == '__main__':
# #     start_time = time.time()
    
# #     # مسیر پایه دیتاست شما که حاوی تمام زیرپوشه‌ها است
# #     dataset_main_dir = 'ds' 
    
# #     if os.path.isdir(dataset_main_dir):
# #         print(f"Starting PCAP to CSV conversion for all files in: {dataset_main_dir} and its subdirectories.")
# #         process_all_pcap_files_recursively(dataset_main_dir)
# #     else:
# #         print(f"Error: Base dataset directory not found - {dataset_main_dir}")
            
# #     total_time = time.time() - start_time
# #     print(f"\n--- Total PCAP to CSV processing finished in {total_time:.2f} seconds ---")
    
# # # # 01_generic_parser.py
# # # import dpkt
# # # import os
# # # import socket
# # # import time # argparse دیگر لازم نیست اگر مسیرها را دستی وارد می‌کنیم
# # # import csv

# # # # تابع تبدیل آدرس IP به رشته
# # # def inet_to_str(inet):
# # #     try:
# # #         return socket.inet_ntop(socket.AF_INET, inet)
# # #     except ValueError:
# # #         return socket.inet_ntop(socket.AF_INET6, inet)

# # # PROTO_DICT = {dpkt.tcp.TCP: "TCP", dpkt.udp.UDP: "UDP"}

# # # def parse_pcap(pcap_reader, pcap_filepath, file_name_only):
# # #     """
# # #     فایل pcap را پردازش کرده و اطلاعات جریان‌ها را استخراج می‌کند.
# # #     خروجی را در یک فایل CSV در کنار فایل pcap ذخیره می‌کند.
# # #     """
# # #     print(f"Processing pcap: {pcap_filepath}")
# # #     packets_parsed_count = 0 # شمارنده برای بسته‌های موفقیت‌آمیز خوانده شده از pcap_reader
# # #     ip_packets_count = 0     # شمارنده برای بسته‌های IP
# # #     flow_packets_count = 0   # شمارنده برای بسته‌هایی که به یک جریان تعلق دارند
    
# # #     pcap_dict = {} # { (src_ip, src_port, dst_ip, dst_port, proto_str): (start_ts, [relative_ts_list], [size_list]) }

# # #     for ts, packet_data in pcap_reader:
# # #         packets_parsed_count += 1
# # #         try:
# # #             eth = dpkt.ethernet.Ethernet(packet_data)
# # #         except dpkt.dpkt.NeedData:
# # #             # print(f"NeedData error in {pcap_filepath}, packet {packets_parsed_count}. Skipping packet.")
# # #             continue
# # #         except Exception as e:
# # #             # print(f"Error decoding Ethernet frame in {pcap_filepath}, packet {packets_parsed_count}: {e}. Skipping packet.")
# # #             continue

# # #         if not isinstance(eth.data, dpkt.ip.IP):
# # #             continue 
# # #         ip_packets_count +=1
# # #         ip_packet = eth.data
# # #         proto_data = ip_packet.data

# # #         if type(proto_data) in PROTO_DICT:
# # #             proto_str = PROTO_DICT[type(proto_data)]
# # #             try:
# # #                 src_ip = inet_to_str(ip_packet.src)
# # #                 dst_ip = inet_to_str(ip_packet.dst)
# # #                 src_port = proto_data.sport
# # #                 dst_port = proto_data.dport
# # #             except AttributeError:
# # #                 # این معمولا برای بسته‌هایی مثل ICMP یا فرگمنت‌های IP رخ می‌دهد که پورت ندارند
# # #                 # print(f"Packet {packets_parsed_count} in {pcap_filepath} (IP packet {ip_packets_count}) is {proto_str} but lacks sport/dport. Skipping flow processing for this packet.")
# # #                 continue 

# # #             session_tuple_key = (src_ip, src_port, dst_ip, dst_port, proto_str)
            
# # #             if session_tuple_key not in pcap_dict:
# # #                 pcap_dict[session_tuple_key] = (ts, [], []) 
            
# # #             start_ts_session, relative_ts_list, size_list = pcap_dict[session_tuple_key]
            
# # #             relative_ts_list.append(round(ts - start_ts_session, 6))
# # #             size_list.append(len(ip_packet)) 
# # #             flow_packets_count += 1

# # #     print(f"  Total packets read from pcap: {packets_parsed_count}")
# # #     print(f"  Total IP packets processed: {ip_packets_count}")
# # #     print(f"  Total packets assigned to TCP/UDP flows: {flow_packets_count}")
# # #     print(f"  Number of unique flows identified: {len(pcap_dict)}")

# # #     if not pcap_dict:
# # #         print(f"No processable TCP/UDP flows found in {pcap_filepath}.")
# # #         return

# # #     csv_file_path = os.path.splitext(pcap_filepath)[0] + ".csv"
# # #     rows_written = 0
# # #     try:
# # #         with open(csv_file_path, 'w', newline='') as csv_file:
# # #             writer = csv.writer(csv_file)
# # #             for key, value in pcap_dict.items():
# # #                 pcap_name_only = os.path.splitext(file_name_only)[0]
# # #                 start_ts, rel_ts_list, sizes_list = value
                
# # #                 # فقط جریان‌هایی که حداقل یک بسته دارند را می‌نویسیم (باید همیشه درست باشد اگر در pcap_dict آمده)
# # #                 if not rel_ts_list: 
# # #                     continue

# # #                 rel_ts_str = ",".join(map(str, rel_ts_list))
# # #                 sizes_str = ",".join(map(str, sizes_list))
                
# # #                 writer.writerow([pcap_name_only] + list(key) + [start_ts, len(rel_ts_list), rel_ts_str, sizes_str])
# # #                 rows_written +=1
# # #         print(f"  Successfully wrote {rows_written} flows to CSV: {csv_file_path}")
# # #     except IOError as e:
# # #         print(f"  Could not write CSV file {csv_file_path}: {e}")


# # # def process_pcap_files_in_directory(base_directory):
# # #     """
# # #     تمام فایل‌های pcap در یک دایرکتوری و زیردایرکتوری‌های آن را پردازش می‌کند.
# # #     """
# # #     for root, _, files in os.walk(base_directory):
# # #         for file_name in files:
# # #             if file_name.lower().endswith(('.pcap', '.pcapng')):
# # #                 pcap_full_path = os.path.join(root, file_name)
# # #                 try:
# # #                     with open(pcap_full_path, 'rb') as f:
# # #                         # ابتدا سعی می‌کنیم با dpkt.pcap.Reader باز کنیم
# # #                         try:
# # #                             pcap_reader = dpkt.pcap.Reader(f)
# # #                         except (dpkt.dpkt.NeedData, dpkt.dpkt.Error) as e_pcap:
# # #                             # اگر با pcap.Reader خطا داد (ممکن است pcapng باشد یا فرمت دیگری)
# # #                             # print(f"Info: Could not read {pcap_full_path} with dpkt.pcap.Reader ({e_pcap}). Trying pcapng.Reader.")
# # #                             f.seek(0) # برگرداندن به ابتدای فایل
# # #                             try:
# # #                                 pcap_reader = dpkt.pcapng.Reader(f)
# # #                             except Exception as e_pcapng:
# # #                                 print(f"Error: Could not read {pcap_full_path} as pcap or pcapng: {e_pcapng}")
# # #                                 continue
                        
# # #                         parse_pcap(pcap_reader, pcap_full_path, file_name)

# # #                 except FileNotFoundError:
# # #                     print(f"Error: File not found - {pcap_full_path}")
# # #                 except Exception as e:
# # #                     print(f"An unexpected error occurred with file {pcap_full_path}: {e}")

# # # if __name__ == '__main__':
# # #     start_time = time.time()
    
# # #     dataset_base_dir = 'ds' 
    
# # #     pcap_folders_to_process = [
# # #         os.path.join(dataset_base_dir, 'ISCX-Tor-NonTor', 'NonTor'),
# # #         os.path.join(dataset_base_dir, 'ISCX-Tor-NonTor', 'Tor'),
# # #         os.path.join(dataset_base_dir, 'ISCX-VPN-NonVPN', 'NonVPN-PCAPS-01'),
# # #         os.path.join(dataset_base_dir, 'ISCX-VPN-NonVPN', 'NonVPN-PCAPS-02'),
# # #         os.path.join(dataset_base_dir, 'ISCX-VPN-NonVPN', 'NonVPN-PCAPS-03'),
# # #         os.path.join(dataset_base_dir, 'ISCX-VPN-NonVPN', 'VPN-PCAPS-01'),
# # #         os.path.join(dataset_base_dir, 'ISCX-VPN-NonVPN', 'VPN-PCAPS-02'),
# # #     ]

# # #     for folder_path in pcap_folders_to_process:
# # #         if os.path.isdir(folder_path):
# # #             print(f"\nProcessing PCAP files in directory: {folder_path}")
# # #             process_pcap_files_in_directory(folder_path)
# # #         else:
# # #             print(f"Warning: Directory not found, skipping - {folder_path}")
            
# # #     total_time = time.time() - start_time
# # #     print(f"\n--- Total PCAP to CSV processing finished in {total_time:.2f} seconds ---")