# filename: 02_csv_organizer.py

import os
import shutil
import sys
import time
from tqdm import tqdm

PCAP_AND_CSV_BASE_DIR = 'ds'
ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# This dictionary is crucial. Update it if you have unknown files.
FILENAME_KEYWORDS_TO_CLASS = {
    # Chat
    'facebook_chat_4a': 'chat', 'facebook_chat_4b': 'chat', 'hangouts_chat_4a': 'chat', 'hangout_chat_4b': 'chat', 'skype_chat1a': 'chat','skype_chat1b': 'chat',
    'aim_chat_3a': 'chat','aim_chat_3b': 'chat', 'icq_chat_3a': 'chat','icq_chat_3b': 'chat', 'facebookchat': 'chat', 'hangoutschat': 'chat', 'skypechat': 'chat',
    'aimchat': 'chat', 'icqchat': 'chat', 'whatsapp_chat':'chat', 'gmailchat': 'chat', 'chat': 'chat', 
    # Email
    'email_imap_filetransfer': 'email', 'workstation_thunderbird_imap': 'email', 'workstation_thunderbird_pop': 'email', 'mail_gateway_thunderbird_imap': 'email',
    'mail_gateway_thunderbird_pop': 'email', 'mail_gate_email_imap_filetransfer': 'email', 'email1a': 'email', 'email1b': 'email', 'email2a': 'email', 'email2b': 'email', 'email': 'email',
    # File Transfer
    'scp1': 'file_transfer', 'sftp1': 'file_transfer', # Fix for previously unknown files
    'ftp_filetransfer': 'file_transfer', 'pop_filetransfer': 'file_transfer', 'sftp_filetransfer': 'file_transfer', 'skype_transfer': 'file_transfer', 'skype_file1': 'file_transfer',
    'skype_file2': 'file_transfer','skype_file3': 'file_transfer', 'skype_file4': 'file_transfer','skype_file5': 'file_transfer','skype_file6': 'file_transfer','skype_file7': 'file_transfer','skype_file8': 'file_transfer',
    'scpdown1':'file_transfer', 'scpdown2':'file_transfer', 'scpdown3':'file_transfer','scpdown4':'file_transfer','scpdown5':'file_transfer','scpdown6':'file_transfer', 
    'scpup1':'file_transfer', 'scpup2':'file_transfer', 'scpup3':'file_transfer','scpup5':'file_transfer','scpup6':'file_transfer', 
    'sftpdown1':'file_transfer', 'sftpdown2':'file_transfer', 'sftpup1':'file_transfer', 'ftps_down_1a':'file_transfer', 'ftps_down_1b':'file_transfer','ftps_up_2a':'file_transfer',
    'ftps_up_2b':'file_transfer', 'sftp_down_3a':'file_transfer','sftp_down_3b':'file_transfer','sftp_up_2a':'file_transfer','sftp_up_2b':'file_transfer', 'file_transfer_gate_ftp_transfer': 'file_transfer',
    'file_transfer_gate_sftp_filetransfer': 'file_transfer', 'file_transfer_tor_skype_transfer': 'file_transfer', 'mail_gate_pop_filetransfer': 'file_transfer',
    'skype_file': 'file_transfer', 'scpdown': 'file_transfer', 'scpup': 'file_transfer', 'sftpdown': 'file_transfer', 'sftpup': 'file_transfer',
    # VoIP
    'hangouts_voice_workstation': 'voip', 'facebook_voice_workstation': 'voip', 'skype_voice_workstation': 'voip', 'facebook_audio1a': 'voip', 'facebook_audio2a': 'voip',
    'facebook_audio1b': 'voip', 'facebook_audio2b': 'voip', 'hangouts_audio1a': 'voip', 'hangouts_audio2a': 'voip', 'hangouts_audio1b': 'voip', 'hangouts_audio2b': 'voip',
    'skype_audio1a': 'voip', 'skype_audio2a': 'voip', 'skype_audio1b': 'voip', 'skype_audio2b': 'voip', 'voipbuster_4a': 'voip', 'voipbuster_4b': 'voip', 'vpn_voipbuster1a': 'voip',
    'vpn_voipbuster1b': 'voip', 'hangout_audio': 'voip', 'skype_audio': 'voip', 'facebook_audio': 'voip', 'voipbuster': 'voip','voice': 'voip', 'audio': 'voip', 
    # Video
    'youtube_flash_workstation': 'video', 'youtube_html5_workstation': 'video', 'facebook_video1a': 'video', 'facebook_video2a': 'video', 'facebook_video1b': 'video',
    'facebook_video2b': 'video', 'hangouts_video1b': 'video', 'hangouts_video2a': 'video', 'hangouts_video2b': 'video', 'skype_video1a': 'video', 'skype_video2a': 'video',
    'skype_video1b': 'video', 'skype_video2b': 'video', 'torvimeo1': 'video', 'torvimeo2': 'video', 'torvimeo3': 'video', 'toryoutube1': 'video','toryoutube2': 'video',
    'toryoutube3': 'video', 'vimeo_workstation': 'video', 'video_vimeo_gateway': 'video', 'youtube1': 'video','youtube2': 'video','youtube3': 'video', 'youtube4': 'video',
    'youtube5': 'video','youtube6': 'video', 'youtubehtml5_1': 'video', 'vimeo1': 'video', 'vimeo2': 'video','vimeo3': 'video','vimeo4': 'video', 'netflix1': 'video',
    'netflix2': 'video','netflix3': 'video','netflix4': 'video', 'facebook_video': 'video', 'hangouts_video': 'video','skype_video': 'video', 'vimeo': 'video', 'youtube': 'video', 'netflix': 'video', 'video': 'video', 
    # Browsing
    'ssl_browsing': 'browsing','browsing_gate_ssl_browsing': 'browsing', 'browsing_ssl_browsing_gateway': 'browsing', 'torfacebook': 'browsing', 'torgoogle': 'browsing',
    'tortwitter': 'browsing', 'browsing_ara': 'browsing','browsing_ara2': 'browsing','browsing_ger': 'browsing', 'browsing_mam': 'browsing', 'browsing_mam2': 'browsing',
    'browsing2_1': 'browsing', 'browsing2_2': 'browsing', 'browsing2': 'browsing', 'ssl': 'browsing', 'browsing': 'browsing', 
    # P2P
    'p2p_multiplespeed2_1': 'p2p', 'p2p_vuze2_1': 'p2p', 'tor_p2p_multiplespeed2_1': 'p2p', 'tor_p2p_vuze_2_1': 'p2p', 'p2p_multiplespeed': 'p2p',
    'p2p_vuze': 'p2p', 'tor_p2p_multiplespeed': 'p2p', 'tor_p2p_vuze': 'p2p', 'torrent': 'p2p', 'bittorrent': 'p2p', 
    # Streaming Audio
    'spotifyandrew': 'streaming_audio', 'audio_spotifygateway': 'streaming_audio', 'audio_tor_spotify2': 'streaming_audio', 'audio_tor_spotify': 'streaming_audio', 
    'tor_spotify2_1': 'streaming_audio','tor_spotify2_2': 'streaming_audio', 'spotify1': 'streaming_audio', 'spotify2_1': 'streaming_audio', 'spotify2_2': 'streaming_audio', 
    'spotify2': 'streaming_audio', 'spotify3': 'streaming_audio','spotify4': 'streaming_audio', 'spotify': 'streaming_audio', 
}

def get_class_and_crypto(filename_with_ext, original_file_root_path):
    """
    Determines the traffic class and crypto status based on the filename and its directory path.
    """
    filename_base = os.path.splitext(filename_with_ext)[0]
    filename_normalized_lower = filename_base.lower().replace('-', '_').replace(' ', '_')
    traffic_class, crypto_status = "unknown_class", "unknown_crypto"
    
    status_folder_name = os.path.basename(original_file_root_path).lower()
    dataset_folder_name = os.path.basename(os.path.dirname(original_file_root_path)).lower()

    if 'iscx-vpn-nonvpn' in dataset_folder_name:
        if status_folder_name.startswith('nonvpn-pcaps'): crypto_status = "NonVPN"
        elif status_folder_name.startswith('vpn-pcaps'): crypto_status = "VPN"
    elif 'iscx-tor-nontor' in dataset_folder_name:
        if status_folder_name == 'nontor': crypto_status = "NonTor"
        elif status_folder_name == 'tor': crypto_status = "Tor"

    sorted_keywords = sorted(FILENAME_KEYWORDS_TO_CLASS.keys(), key=len, reverse=True)
    for keyword_orig in sorted_keywords:
        keyword_normalized = keyword_orig.lower().replace('-', '_').replace(' ', '_')
        if keyword_normalized in filename_normalized_lower:
            traffic_class = FILENAME_KEYWORDS_TO_CLASS[keyword_orig]
            break
            
    return traffic_class, crypto_status

def organize_csv_files():
    """
    Finds all generated CSV files and copies them into an organized
    directory structure: output_data/class/crypto/file.csv
    """
    print(f"\n--- [3/5] Starting CSV File Organization ---")
    if os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
        print(f"   - Removing old organized directory: {ORGANIZED_CSV_OUTPUT_BASE_DIR}")
        shutil.rmtree(ORGANIZED_CSV_OUTPUT_BASE_DIR)
    os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR)

    csv_files = [
        (os.path.join(r, f), f, r) 
        for r, _, fs in os.walk(PCAP_AND_CSV_BASE_DIR) 
        for f in fs if f.lower().endswith('.csv')
    ]
    if not csv_files:
        print("No .csv files found to organize. Skipping this step.")
        return

    print(f"Found {len(csv_files)} CSV files to organize.")
    organized_count, skipped_count = 0, 0
    unknown_logs = []

    with tqdm(total=len(csv_files), desc="[3/5] Organizing CSVs", unit="file", ncols=100) as pbar:
        for full_path, filename, root_path in csv_files:
            pbar.set_postfix_str(filename, refresh=True)
            t_class, c_status = get_class_and_crypto(filename, root_path)
            
            if t_class == "unknown_class" or c_status == "unknown_crypto":
                log_msg = f"Skipping '{filename}': Class='{t_class}', Crypto='{c_status}'"
                if log_msg not in unknown_logs:
                    unknown_logs.append(log_msg)
                    pbar.write(f"  [WARN] {log_msg}")
                skipped_count += 1
            else:
                target_dir = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, t_class, c_status)
                os.makedirs(target_dir, exist_ok=True)
                try:
                    shutil.copy(full_path, os.path.join(target_dir, filename))
                    organized_count += 1
                except Exception as e:
                    pbar.write(f"  [ERROR] copying '{filename}': {e}")
                    skipped_count += 1
            pbar.update(1)

    print(f"\n--- [Step 3] Organization Summary ---")
    print(f"   Successfully organized: {organized_count} files")
    print(f"   Skipped (unknown/error): {skipped_count} files")
    if unknown_logs:
        print("   (Check logs above for details on unknown/skipped files)")

if __name__ == '__main__':
    start_time = time.time()
    organize_csv_files()
    end_time = time.time()
    print(f"--- Step 3 finished in {end_time - start_time:.2f} seconds ---")













# # 02_csv_organizer.py
# import os
# import shutil
# import re

# PCAP_AND_CSV_BASE_DIR = 'ds'
# ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# # *** FILENAME_KEYWORDS_TO_CLASS را با دقت بسیار زیاد بازبینی و تکمیل کنید ***
# # (این بخش را همانطور که در پاسخ قبلی کامل کرده بودید، نگه دارید)
# FILENAME_KEYWORDS_TO_CLASS = {
#     # Chat
#     'facebook_chat_4a': 'chat', 'facebook_chat_4b': 'chat', 
#     'hangouts_chat_4a': 'chat', 'hangout_chat_4b': 'chat',
#     'skype_chat1a': 'chat','skype_chat1b': 'chat',
#     'aim_chat_3a': 'chat','aim_chat_3b': 'chat',
#     'icq_chat_3a': 'chat','icq_chat_3b': 'chat',
#     'facebook_chat': 'chat', 'hangouts_chat': 'chat', 'skype_chat': 'chat',
#     'aimchat': 'chat', 'icqchat': 'chat', 'whatsapp_chat':'chat',
#     'facebookchat': 'chat', 'hangoutschat': 'chat', 'skypechat': 'chat', 
#     'chat': 'chat', 

#     # Email
#     'email_imap_filetransfer': 'email', 'workstation_thunderbird_imap': 'email',
#     'workstation_thunderbird_pop': 'email', 'mail_gateway_thunderbird_imap': 'email',
#     'mail_gateway_thunderbird_pop': 'email', 'mail_gate_email_imap_filetransfer': 'email',
#     'email1a': 'email', 'email1b': 'email', 'email2a': 'email', 'email2b': 'email', 'email': 'email',

#     # File Transfer
#     'ftp_filetransfer': 'file_transfer', 'pop_filetransfer': 'file_transfer', 
#     'sftp_filetransfer': 'file_transfer', 'skype_transfer': 'file_transfer', 
#     'skype_file1': 'file_transfer','skype_file2': 'file_transfer','skype_file3': 'file_transfer', 
#     'scpdown1':'file_transfer', 'scpdown2':'file_transfer', 'scpdown3':'file_transfer','scpdown4':'file_transfer','scpdown5':'file_transfer','scpdown6':'file_transfer', 
#     'scpup1':'file_transfer', 'scpup2':'file_transfer', 'scpup3':'file_transfer','scpup5':'file_transfer','scpup6':'file_transfer', 
#     'sftpdown1':'file_transfer', 'sftpdown2':'file_transfer', 
#     'sftpup1':'file_transfer', 
#     'ftps_down_1a':'file_transfer', 'ftps_down_1b':'file_transfer','ftps_up_2a':'file_transfer','ftps_up_2b':'file_transfer',
#     'sftp_down_3a':'file_transfer','sftp_down_3b':'file_transfer','sftp_up_2a':'file_transfer','sftp_up_2b':'file_transfer',
#     'file_transfer_gate_ftp_transfer': 'file_transfer',
#     'file_transfer_gate_sftp_filetransfer': 'file_transfer',
#     'file_transfer_tor_skype_transfer': 'file_transfer',
#     'mail_gate_pop_filetransfer': 'file_transfer',
#     'skype_file': 'file_transfer', 'scpdown': 'file_transfer', 'scpup': 'file_transfer',
#     'sftpdown': 'file_transfer', 'sftpup': 'file_transfer',


#     # VoIP
#     'hangouts_voice_workstation': 'voip', 'facebook_voice_workstation': 'voip', 'skype_voice_workstation': 'voip',
#     'facebook_audio1a': 'voip', 'facebook_audio2a': 'voip', 
#     'hangouts_audio1a': 'voip', 'hangouts_audio2a': 'voip', 
#     'skype_audio1a': 'voip', 'skype_audio2a': 'voip', 
#     'voipbuster_4a': 'voip', 'voipbuster_4b': 'voip',
#     'vpn_voipbuster1a': 'voip', 'vpn_voipbuster1b': 'voip',
#     'hangout_audio': 'voip', 'skype_audio': 'voip', 'facebook_audio': 'voip', 
#     'voipbuster': 'voip','voice': 'voip', 'audio': 'voip', 

#     # Video
#     'youtube_flash_workstation': 'video', 'youtube_html5_workstation': 'video',
#     'facebook_video1a': 'video', 'facebook_video2a': 'video', 
#     'hangouts_video2a': 'video', 
#     'skype_video1a': 'video', 'skype_video2a': 'video', 
#     'torvimeo1': 'video', 'torvimeo2': 'video', 'torvimeo3': 'video', 
#     'toryoutube1': 'video','toryoutube2': 'video','toryoutube3': 'video',
#     'vimeo_workstation': 'video', 'video_vimeo_gateway': 'video',
#     'youtube1': 'video','youtube2': 'video','youtube3': 'video', 'youtube4': 'video','youtube5': 'video','youtube6': 'video',
#     'youtubehtml5_1': 'video', 
#     'vimeo1': 'video', 'vimeo2': 'video','vimeo3': 'video','vimeo4': 'video',
#     'netflix1': 'video', 'netflix2': 'video','netflix3': 'video','netflix4': 'video',
#     'facebook_video': 'video', 'hangouts_video': 'video','skype_video': 'video',
#     'vimeo': 'video', 'youtube': 'video', 'netflix': 'video', 'video': 'video', 

#     # Browsing
#     'ssl_browsing': 'browsing','browsing_gate_ssl_browsing': 'browsing', 'browsing_ssl_browsing_gateway': 'browsing',
#     'torfacebook': 'browsing', 'torgoogle': 'browsing','tortwitter': 'browsing',
#     'browsing_ara': 'browsing','browsing_ara2': 'browsing','browsing_ger': 'browsing',
#     'browsing_mam': 'browsing', 'browsing_mam2': 'browsing',
#     'browsing2_1': 'browsing', 'browsing2_2': 'browsing', 'browsing2': 'browsing', 
#     'ssl': 'browsing', 'browsing': 'browsing', 
    
#     # P2P
#     'p2p_multiplespeed2_1': 'p2p', 
#     'p2p_vuze2_1': 'p2p',          
#     'tor_p2p_multiplespeed2_1': 'p2p', 
#     'tor_p2p_vuze_2_1': 'p2p',      
#     'p2p_multiplespeed': 'p2p',
#     'p2p_vuze': 'p2p',          
#     'tor_p2p_multiplespeed': 'p2p',
#     'tor_p2p_vuze': 'p2p', 
#     'torrent': 'p2p', 'bittorrent': 'p2p', 
    
#     # Streaming Audio
#     'spotifyandrew': 'streaming_audio', 'audio_spotifygateway': 'streaming_audio',
#     'audio_tor_spotify2': 'streaming_audio', 'audio_tor_spotify': 'streaming_audio', 
#     'tor_spotify2_1': 'streaming_audio','tor_spotify2_2': 'streaming_audio',
#     'spotify1': 'streaming_audio', 'spotify2_1': 'streaming_audio', 'spotify2_2': 'streaming_audio', 
#     'spotify2': 'streaming_audio',   'spotify3': 'streaming_audio','spotify4': 'streaming_audio',
#     'spotify': 'streaming_audio', 
# }


# def get_class_and_crypto(filename_with_ext, original_file_root_path): # original_file_root_path is the directory containing the csv
#     filename_base = os.path.splitext(filename_with_ext)[0]
#     filename_normalized_lower = filename_base.lower().replace('-', '_').replace(' ', '_') 
    
#     traffic_class = "unknown_class"
#     crypto_status = "unknown_crypto"

#     # استخراج نام پوشه والد (که وضعیت رمزنگاری یا بخشی از آن را دارد)
#     # و پوشه پدربزرگ (که نام دیتاست را دارد)
#     status_folder_name = os.path.basename(original_file_root_path).lower() # e.g., nontor, tor, nonvpn-pcaps-01
    
#     dataset_folder_abs = os.path.dirname(original_file_root_path)
#     dataset_folder_name = os.path.basename(dataset_folder_abs).lower() # e.g., iscx-tor-nontor, iscx-vpn-nonvpn

#     # 1. تشخیص وضعیت رمزنگاری بر اساس نام پوشه‌ها
#     if dataset_folder_name == 'iscx-vpn-nonvpn':
#         if status_folder_name.startswith('nonvpn-pcaps'):
#             crypto_status = "NonVPN"
#         elif status_folder_name.startswith('vpn-pcaps'):
#             crypto_status = "VPN"
#     elif dataset_folder_name == 'iscx-tor-nontor':
#         if status_folder_name == 'nontor':
#             crypto_status = "NonTor"
#         elif status_folder_name == 'tor':
#             crypto_status = "Tor"
        
#     # 2. تشخیص کلاس ترافیکی از نام فایل
#     sorted_keywords = sorted(FILENAME_KEYWORDS_TO_CLASS.keys(), key=len, reverse=True)
#     for keyword_orig in sorted_keywords:
#         keyword_normalized = keyword_orig.lower().replace('-', '_').replace(' ', '_')
#         if keyword_normalized in filename_normalized_lower:
#             traffic_class = FILENAME_KEYWORDS_TO_CLASS[keyword_orig]
#             break 
    
#     # بخش پشتیبان برای crypto_status از نام فایل (اگر از مسیر تشخیص داده نشد)
#     # این بخش باید کمتر مورد نیاز باشد اگر منطق بالا درست کار کند
#     if crypto_status == "unknown_crypto":
#         if "nonvpn" in filename_normalized_lower or "regular" in filename_normalized_lower:
#              crypto_status = "NonVPN"
#         elif "vpn" in filename_normalized_lower and "nonvpn" not in filename_normalized_lower :
#              crypto_status = "VPN"
#         elif "nontor" in filename_normalized_lower and "torrent" not in filename_normalized_lower:
#              crypto_status = "NonTor"
#         elif ("_tor_" in filename_normalized_lower or filename_normalized_lower.startswith("tor_")) and \
#              "nontor" not in filename_normalized_lower and "torrent" not in filename_normalized_lower and \
#              not filename_normalized_lower.startswith("tor_p2p"): 
#              crypto_status = "Tor"
                 
#     return traffic_class, crypto_status

# if __name__ == '__main__':
#     if not os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
#         os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR, exist_ok=True)

#     print(f"Searching for .csv files in base directory: {PCAP_AND_CSV_BASE_DIR}")
    
#     csv_files_to_organize = []
#     # original_file_root_path در اینجا مسیر پوشه‌ای است که فایل csv در آن قرار دارد
#     for root, _, files in os.walk(PCAP_AND_CSV_BASE_DIR):
#         for file_name in files:
#             if file_name.lower().endswith('.csv'):
#                 csv_files_to_organize.append((os.path.join(root, file_name), file_name, root))

#     if not csv_files_to_organize:
#         print("No .csv files found. Please ensure 01_generic_parser.py has been run successfully.")
#         sys.exit(1) 
        
#     print(f"Found {len(csv_files_to_organize)} .csv files. Starting organization process...")

#     organized_count = 0
#     skipped_count = 0
#     unknown_files_log = []
    
#     DEBUG_THIS_RUN = True # برای چاپ لاگ‌های دیباگ این را True کنید

#     for csv_full_path, csv_filename, original_file_root_path in csv_files_to_organize:
        
#         traffic_class, crypto_status = get_class_and_crypto(csv_filename, original_file_root_path)
        
#         if DEBUG_THIS_RUN:
#             print(f"\n--- DEBUG INFO ---")
#             print(f"File: {csv_filename}, Original CSV Dir (original_file_root_path): {original_file_root_path}")
#             filename_base_debug = os.path.splitext(csv_filename)[0]
#             filename_normalized_lower_debug = filename_base_debug.lower().replace('-', '_').replace(' ', '_')
#             print(f"  Normalized Filename Base for Class Matching: '{filename_normalized_lower_debug}'")
            
#             status_folder_name_dbg = os.path.basename(original_file_root_path).lower()
#             dataset_folder_abs_dbg = os.path.dirname(original_file_root_path)
#             dataset_folder_name_dbg = os.path.basename(dataset_folder_abs_dbg).lower()
#             print(f"  Status Folder Name for Crypto Logic: '{status_folder_name_dbg}'")
#             print(f"  Dataset Folder Name for Crypto Logic: '{dataset_folder_name_dbg}'")
#             print(f"  Determined Class: '{traffic_class}', Crypto: '{crypto_status}'")
#             print("-" * 20)

#         if traffic_class == "unknown_class" or crypto_status == "unknown_crypto":
#             log_message = f"  Skipping: Could not determine class/crypto for '{csv_full_path}' (Filename: {csv_filename}, Original Path: {original_file_root_path}) -> Detected: Class='{traffic_class}', Crypto='{crypto_status}'"
#             unknown_files_log.append(log_message)
#             skipped_count += 1
#             continue

#         target_class_folder = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, traffic_class)
#         target_crypto_folder = os.path.join(target_class_folder, crypto_status)
        
#         os.makedirs(target_crypto_folder, exist_ok=True)
        
#         destination_csv_path = os.path.join(target_crypto_folder, csv_filename)
        
#         try:
#             shutil.copy(csv_full_path, destination_csv_path)
#             organized_count += 1
#         except Exception as e:
#             print(f"  Error copying '{csv_full_path}' to '{destination_csv_path}': {e}")
#             skipped_count += 1
            
#     print(f"\n--- CSV Organization Complete ---")
#     print(f"Total files processed: {len(csv_files_to_organize)}")
#     print(f"Successfully organized: {organized_count} files into '{ORGANIZED_CSV_OUTPUT_BASE_DIR}'")
#     print(f"Skipped due to unknown class/crypto or errors: {skipped_count} files")

#     if unknown_files_log:
#         print("\n--- Details for skipped files (could not determine class/crypto) ---")
#         unique_log_entries = sorted(list(set(unknown_files_log)))
#         for log_entry in unique_log_entries:
#             print(log_entry)
#         print(f"Consider updating FILENAME_KEYWORDS_TO_CLASS or the logic in get_class_and_crypto for these {len(unique_log_entries)} unique skipped patterns.")

# # # 02_csv_organizer.py
# # import os
# # import shutil
# # import re

# # PCAP_AND_CSV_BASE_DIR = 'ds'
# # ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# # # *** این بخش باید توسط شما با دقت بسیار زیاد بازبینی و تکمیل شود ***
# # FILENAME_KEYWORDS_TO_CLASS = {
# #     # Chat
# #     'facebook_chat_4a': 'chat', 'facebook_chat_4b': 'chat', 
# #     'hangouts_chat_4a': 'chat', 'hangout_chat_4b': 'chat',
# #     'skype_chat1a': 'chat','skype_chat1b': 'chat',
# #     'aim_chat_3a': 'chat','aim_chat_3b': 'chat',
# #     'icq_chat_3a': 'chat','icq_chat_3b': 'chat',
# #     'facebook_chat': 'chat', 'hangouts_chat': 'chat', 'skype_chat': 'chat',
# #     'aimchat': 'chat', 'icqchat': 'chat', 'whatsapp_chat':'chat',
# #     'facebookchat': 'chat', 'hangoutschat': 'chat', 'skypechat': 'chat', 
# #     'chat': 'chat', 

# #     # Email
# #     'email_imap_filetransfer': 'email', 'workstation_thunderbird_imap': 'email',
# #     'workstation_thunderbird_pop': 'email', 'mail_gateway_thunderbird_imap': 'email',
# #     'mail_gateway_thunderbird_pop': 'email', 'mail_gate_email_imap_filetransfer': 'email',
# #     'email1a': 'email', 'email1b': 'email', 'email2a': 'email', 'email2b': 'email', 'email': 'email',

# #     # File Transfer
# #     'ftp_filetransfer': 'file_transfer', 'pop_filetransfer': 'file_transfer', 
# #     'sftp_filetransfer': 'file_transfer', 'skype_transfer': 'file_transfer', 
# #     'skype_file1': 'file_transfer','skype_file2': 'file_transfer','skype_file3': 'file_transfer', 
# #     'scpdown1':'file_transfer', 'scpdown2':'file_transfer', 'scpdown3':'file_transfer','scpdown4':'file_transfer','scpdown5':'file_transfer','scpdown6':'file_transfer', 
# #     'scpup1':'file_transfer', 'scpup2':'file_transfer', 'scpup3':'file_transfer','scpup5':'file_transfer','scpup6':'file_transfer', 
# #     'sftpdown1':'file_transfer', 'sftpdown2':'file_transfer', 
# #     'sftpup1':'file_transfer', 
# #     'ftps_down_1a':'file_transfer', 'ftps_down_1b':'file_transfer','ftps_up_2a':'file_transfer','ftps_up_2b':'file_transfer',
# #     'sftp_down_3a':'file_transfer','sftp_down_3b':'file_transfer','sftp_up_2a':'file_transfer','sftp_up_2b':'file_transfer',
# #     'file_transfer_gate_ftp_transfer': 'file_transfer',
# #     'file_transfer_gate_sftp_filetransfer': 'file_transfer',
# #     'file_transfer_tor_skype_transfer': 'file_transfer',
# #     'mail_gate_pop_filetransfer': 'file_transfer',
# #     'skype_file': 'file_transfer', 'scpdown': 'file_transfer', 'scpup': 'file_transfer',
# #     'sftpdown': 'file_transfer', 'sftpup': 'file_transfer',

# #     # VoIP
# #     'hangouts_voice_workstation': 'voip', 'facebook_voice_workstation': 'voip', 'skype_voice_workstation': 'voip',
# #     'facebook_audio1a': 'voip', 'facebook_audio2a': 'voip', 
# #     'hangouts_audio1a': 'voip', 'hangouts_audio2a': 'voip', 
# #     'skype_audio1a': 'voip', 'skype_audio2a': 'voip', 
# #     'voipbuster_4a': 'voip', 'voipbuster_4b': 'voip',
# #     'vpn_voipbuster1a': 'voip', 'vpn_voipbuster1b': 'voip',
# #     'hangout_audio': 'voip', 'skype_audio': 'voip', 'facebook_audio': 'voip', 
# #     'voipbuster': 'voip','voice': 'voip', 'audio': 'voip', 

# #     # Video
# #     'youtube_flash_workstation': 'video', 'youtube_html5_workstation': 'video',
# #     'facebook_video1a': 'video', 'facebook_video2a': 'video', 
# #     'hangouts_video2a': 'video', 
# #     'skype_video1a': 'video', 'skype_video2a': 'video', 
# #     'torvimeo1': 'video', 'torvimeo2': 'video', 'torvimeo3': 'video', 
# #     'toryoutube1': 'video','toryoutube2': 'video','toryoutube3': 'video',
# #     'vimeo_workstation': 'video', 'video_vimeo_gateway': 'video',
# #     'youtube1': 'video','youtube2': 'video','youtube3': 'video', 'youtube4': 'video','youtube5': 'video','youtube6': 'video',
# #     'youtubehtml5_1': 'video', 
# #     'vimeo1': 'video', 'vimeo2': 'video','vimeo3': 'video','vimeo4': 'video',
# #     'netflix1': 'video', 'netflix2': 'video','netflix3': 'video','netflix4': 'video',
# #     'facebook_video': 'video', 'hangouts_video': 'video','skype_video': 'video',
# #     'vimeo': 'video', 'youtube': 'video', 'netflix': 'video', 'video': 'video', 

# #     # Browsing
# #     'ssl_browsing': 'browsing','browsing_gate_ssl_browsing': 'browsing', 'browsing_ssl_browsing_gateway': 'browsing',
# #     'torfacebook': 'browsing', 'torgoogle': 'browsing','tortwitter': 'browsing',
# #     'browsing_ara': 'browsing','browsing_ara2': 'browsing','browsing_ger': 'browsing',
# #     'browsing_mam': 'browsing', 'browsing_mam2': 'browsing',
# #     'browsing2_1': 'browsing', 'browsing2_2': 'browsing', 'browsing2': 'browsing', 
# #     'ssl': 'browsing', 'browsing': 'browsing', 
    
# #     # P2P
# #     'p2p_multiplespeed2_1': 'p2p', 
# #     'p2p_vuze2_1': 'p2p',          
# #     'tor_p2p_multiplespeed2_1': 'p2p', 
# #     'tor_p2p_vuze_2_1': 'p2p', # برای tor_p2p_vuze-2-1.csv      
# #     'p2p_multiplespeed': 'p2p',
# #     'p2p_vuze': 'p2p',          
# #     'tor_p2p_multiplespeed': 'p2p',
# #     'tor_p2p_vuze': 'p2p', 
# #     'torrent': 'p2p', 'bittorrent': 'p2p', 
    
# #     # Streaming Audio
# #     'spotifyandrew': 'streaming_audio', 'audio_spotifygateway': 'streaming_audio',
# #     'audio_tor_spotify2': 'streaming_audio', 'audio_tor_spotify': 'streaming_audio', 
# #     'tor_spotify2_1': 'streaming_audio','tor_spotify2_2': 'streaming_audio',
# #     'spotify1': 'streaming_audio', 'spotify2_1': 'streaming_audio', 'spotify2_2': 'streaming_audio', 
# #     'spotify2': 'streaming_audio',   'spotify3': 'streaming_audio','spotify4': 'streaming_audio',
# #     'spotify': 'streaming_audio', 
# # }


# # def get_class_and_crypto(filename_with_ext, original_filepath_absolute):
# #     filename_base = os.path.splitext(filename_with_ext)[0]
# #     filename_normalized_lower = filename_base.lower().replace('-', '_').replace(' ', '_')
    
# #     traffic_class = "unknown_class"
# #     crypto_status = "unknown_crypto"

# #     # بخش‌های مسیر را برای تشخیص وضعیت رمزنگاری استخراج می‌کنیم
# #     path_parts = []
# #     temp_path = original_filepath_absolute
# #     while True:
# #         parts = os.path.split(temp_path)
# #         if parts[1]: # اگر نام فایل/پوشه وجود دارد
# #             path_parts.insert(0, parts[1].lower()) # به ابتدای لیست اضافه کن و با حروف کوچک
# #         if parts[0] == temp_path: # به ریشه رسیده‌ایم
# #             break
# #         temp_path = parts[0]
    
# #     # معمولاً 'ds' آخرین بخش مشترک قبل از نام دیتاست است.
# #     # ما به دو بخش بعد از 'ds' علاقه‌مندیم (نام دیتاست و نام زیرپوشه وضعیت)
# #     # مثال: path_parts = ['ds', 'iscx-tor-nontor', 'nontor', 'aimchat.csv']
# #     # یا ['ds', 'iscx-vpn-nonvpn', 'nonvpn-pcaps-01', 'aim_chat_3a.csv']
    
# #     try:
# #         ds_index = path_parts.index('ds')
# #         if len(path_parts) > ds_index + 2: # باید حداقل دو سطح بعد از 'ds' داشته باشیم
# #             dataset_name_part = path_parts[ds_index + 1] # مثلا 'iscx-vpn-nonvpn' یا 'iscx-tor-nontor'
# #             status_folder_part = path_parts[ds_index + 2]  # مثلا 'nonvpn-pcaps-01' یا 'nontor'

# #             if dataset_name_part == 'iscx-vpn-nonvpn':
# #                 if status_folder_part.startswith('nonvpn-pcaps'):
# #                     crypto_status = "NonVPN"
# #                 elif status_folder_part.startswith('vpn-pcaps'):
# #                     crypto_status = "VPN"
# #             elif dataset_name_part == 'iscx-tor-nontor':
# #                 if status_folder_part == 'nontor':
# #                     crypto_status = "NonTor"
# #                 elif status_folder_part == 'tor':
# #                     crypto_status = "Tor"
# #     except ValueError:
# #         # 'ds' در مسیر پیدا نشد، ممکن است ساختار متفاوت باشد یا مسیر ریشه باشد
# #         pass # crypto_status همان unknown_crypto باقی می‌ماند

# #     # 2. تشخیص کلاس ترافیکی از نام فایل (با اولویت طولانی‌ترین تطابق)
# #     sorted_keywords = sorted(FILENAME_KEYWORDS_TO_CLASS.keys(), key=len, reverse=True)
# #     for keyword_orig in sorted_keywords:
# #         keyword_normalized = keyword_orig.lower().replace('-', '_').replace(' ', '_')
# #         if keyword_normalized in filename_normalized_lower:
# #             traffic_class = FILENAME_KEYWORDS_TO_CLASS[keyword_orig]
# #             break 
    
# #     # بخش پشتیبان برای crypto_status از نام فایل (اگر از مسیر تشخیص داده نشد)
# #     if crypto_status == "unknown_crypto":
# #         if "nonvpn" in filename_normalized_lower or "regular" in filename_normalized_lower:
# #              crypto_status = "NonVPN"
# #         elif "vpn" in filename_normalized_lower and "nonvpn" not in filename_normalized_lower :
# #              crypto_status = "VPN"
# #         elif "nontor" in filename_normalized_lower and "torrent" not in filename_normalized_lower:
# #              crypto_status = "NonTor"
# #         elif ("_tor_" in filename_normalized_lower or filename_normalized_lower.startswith("tor_")) and \
# #              "nontor" not in filename_normalized_lower and "torrent" not in filename_normalized_lower and \
# #              not filename_normalized_lower.startswith("tor_p2p"): 
# #              crypto_status = "Tor"
                 
# #     return traffic_class, crypto_status

# # if __name__ == '__main__':
# #     if not os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
# #         os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR, exist_ok=True)

# #     print(f"Searching for .csv files in base directory: {PCAP_AND_CSV_BASE_DIR}")
    
# #     csv_files_to_organize = []
# #     for root, _, files in os.walk(PCAP_AND_CSV_BASE_DIR):
# #         for file_name in files:
# #             if file_name.lower().endswith('.csv'):
# #                 csv_files_to_organize.append((os.path.join(root, file_name), file_name, root))

# #     if not csv_files_to_organize:
# #         print("No .csv files found. Please ensure 01_generic_parser.py has been run successfully.")
# #     else:
# #         print(f"Found {len(csv_files_to_organize)} .csv files. Starting organization process...")

# #     organized_count = 0
# #     skipped_count = 0
# #     unknown_files_log = []
    
# #     # فعال کردن دیباگ برای بررسی دقیق‌تر
# #     DEBUG_MODE = False # این را به True تغییر دهید تا لاگ‌های دیباگ چاپ شوند

# #     for csv_full_path, csv_filename, original_file_root_path in csv_files_to_organize:
# #         traffic_class, crypto_status = get_class_and_crypto(csv_filename, original_file_root_path)
        
# #         if DEBUG_MODE:
# #             print(f"\n--- DEBUG ---")
# #             print(f"File: {csv_filename}, Original Path: {original_file_root_path}")
# #             print(f"  Normalized Filename Base: {os.path.splitext(csv_filename)[0].lower().replace('-', '_').replace(' ', '_')}")
            
# #             # نمایش path_parts برای بررسی منطق تشخیص crypto
# #             path_parts_debug = []
# #             temp_path_debug = original_file_root_path
# #             while True:
# #                 parts_debug = os.path.split(temp_path_debug)
# #                 if parts_debug[1]: path_parts_debug.insert(0, parts_debug[1].lower())
# #                 if parts_debug[0] == temp_path_debug: break
# #                 temp_path_debug = parts_debug[0]
# #             # اگر 'ds' وجود دارد، آن را هم اضافه می‌کنیم اگر در root اولیه نبوده
# #             if not original_file_root_path.lower().startswith(os.path.join('ds','').lower()) and 'ds' not in path_parts_debug :
# #                 path_parts_debug.insert(0,'ds')

# #             print(f"  Path Parts for Crypto Logic: {path_parts_debug}")
# #             print(f"  Determined Class: '{traffic_class}', Crypto: '{crypto_status}'")
# #             print("-" * 30)

# #         if traffic_class == "unknown_class" or crypto_status == "unknown_crypto":
# #             log_message = f"  Skipping: Could not determine class/crypto for '{csv_full_path}' (Filename: {csv_filename}, Original Path: {original_file_root_path}) -> Detected: Class='{traffic_class}', Crypto='{crypto_status}'"
# #             unknown_files_log.append(log_message)
# #             skipped_count += 1
# #             continue

# #         target_class_folder = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, traffic_class)
# #         target_crypto_folder = os.path.join(target_class_folder, crypto_status)
        
# #         os.makedirs(target_crypto_folder, exist_ok=True)
        
# #         destination_csv_path = os.path.join(target_crypto_folder, csv_filename)
        
# #         try:
# #             shutil.copy(csv_full_path, destination_csv_path)
# #             organized_count += 1
# #         except Exception as e:
# #             print(f"  Error copying '{csv_full_path}' to '{destination_csv_path}': {e}")
# #             skipped_count += 1
            
# #     print(f"\n--- CSV Organization Complete ---")
# #     print(f"Total files processed: {len(csv_files_to_organize)}")
# #     print(f"Successfully organized: {organized_count} files into '{ORGANIZED_CSV_OUTPUT_BASE_DIR}'")
# #     print(f"Skipped due to unknown class/crypto or errors: {skipped_count} files")

# #     if unknown_files_log:
# #         print("\n--- Details for skipped files (could not determine class/crypto) ---")
# #         unique_log_entries = sorted(list(set(unknown_files_log)))
# #         for log_entry in unique_log_entries:
# #             print(log_entry)
# #         print(f"Consider updating FILENAME_KEYWORDS_TO_CLASS or the logic in get_class_and_crypto for these {len(unique_log_entries)} unique skipped patterns.")
        
        
# # # # 02_csv_organizer.py
# # # import os
# # # import shutil
# # # import re

# # # PCAP_AND_CSV_BASE_DIR = 'ds'
# # # ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# # # # *** FILENAME_KEYWORDS_TO_CLASS را با دقت بسیار زیاد بازبینی و تکمیل کنید ***
# # # FILENAME_KEYWORDS_TO_CLASS = {
# # #     # Chat
# # #     'facebook_chat_4a': 'chat', 'facebook_chat_4b': 'chat', 
# # #     'hangouts_chat_4a': 'chat', 'hangout_chat_4b': 'chat',
# # #     'skype_chat1a': 'chat','skype_chat1b': 'chat',
# # #     'aim_chat_3a': 'chat','aim_chat_3b': 'chat',
# # #     'icq_chat_3a': 'chat','icq_chat_3b': 'chat',
# # #     'facebook_chat': 'chat', 'hangouts_chat': 'chat', 'skype_chat': 'chat',
# # #     'aimchat': 'chat', 'icqchat': 'chat', 'whatsapp_chat':'chat',
# # #     'facebookchat': 'chat', 'hangoutschat': 'chat', 'skypechat': 'chat', 
# # #     'chat': 'chat', 

# # #     # Email
# # #     'email_imap_filetransfer': 'email', 'workstation_thunderbird_imap': 'email',
# # #     'workstation_thunderbird_pop': 'email', 'mail_gateway_thunderbird_imap': 'email',
# # #     'mail_gateway_thunderbird_pop': 'email', 'mail_gate_email_imap_filetransfer': 'email',
# # #     'email1a': 'email', 'email1b': 'email', 'email2a': 'email', 'email2b': 'email', 'email': 'email',

# # #     # File Transfer
# # #     'ftp_filetransfer': 'file_transfer', 'pop_filetransfer': 'file_transfer', 
# # #     'sftp_filetransfer': 'file_transfer', 'skype_transfer': 'file_transfer', 
# # #     'skype_file1': 'file_transfer','skype_file2': 'file_transfer','skype_file3': 'file_transfer', 
# # #     'scpdown1':'file_transfer', 'scpdown2':'file_transfer', 'scpdown3':'file_transfer','scpdown4':'file_transfer','scpdown5':'file_transfer','scpdown6':'file_transfer', 
# # #     'scpup1':'file_transfer', 'scpup2':'file_transfer', 'scpup3':'file_transfer','scpup5':'file_transfer','scpup6':'file_transfer', 
# # #     'sftpdown1':'file_transfer', 'sftpdown2':'file_transfer', 
# # #     'sftpup1':'file_transfer', 
# # #     'ftps_down_1a':'file_transfer', 'ftps_down_1b':'file_transfer','ftps_up_2a':'file_transfer','ftps_up_2b':'file_transfer',
# # #     'sftp_down_3a':'file_transfer','sftp_down_3b':'file_transfer','sftp_up_2a':'file_transfer','sftp_up_2b':'file_transfer',
# # #     'file_transfer_gate_ftp_transfer': 'file_transfer',
# # #     'file_transfer_gate_sftp_filetransfer': 'file_transfer',
# # #     'file_transfer_tor_skype_transfer': 'file_transfer',
# # #     'mail_gate_pop_filetransfer': 'file_transfer',
# # #     'skype_file': 'file_transfer', 'scpdown': 'file_transfer', 'scpup': 'file_transfer',
# # #     'sftpdown': 'file_transfer', 'sftpup': 'file_transfer',


# # #     # VoIP
# # #     'hangouts_voice_workstation': 'voip', 'facebook_voice_workstation': 'voip', 'skype_voice_workstation': 'voip',
# # #     'facebook_audio1a': 'voip', 'facebook_audio2a': 'voip', 
# # #     'hangouts_audio1a': 'voip', 'hangouts_audio2a': 'voip', 
# # #     'skype_audio1a': 'voip', 'skype_audio2a': 'voip', 
# # #     'voipbuster_4a': 'voip', 'voipbuster_4b': 'voip',
# # #     'vpn_voipbuster1a': 'voip', 'vpn_voipbuster1b': 'voip',
# # #     'hangout_audio': 'voip', 'skype_audio': 'voip', 'facebook_audio': 'voip', 
# # #     'voipbuster': 'voip','voice': 'voip', 'audio': 'voip', 

# # #     # Video
# # #     'youtube_flash_workstation': 'video', 'youtube_html5_workstation': 'video',
# # #     'facebook_video1a': 'video', 'facebook_video2a': 'video', 
# # #     'hangouts_video2a': 'video', 
# # #     'skype_video1a': 'video', 'skype_video2a': 'video', 
# # #     'torvimeo1': 'video', 'torvimeo2': 'video', 'torvimeo3': 'video', 
# # #     'toryoutube1': 'video','toryoutube2': 'video','toryoutube3': 'video',
# # #     'vimeo_workstation': 'video', 'video_vimeo_gateway': 'video',
# # #     'youtube1': 'video','youtube2': 'video','youtube3': 'video', 'youtube4': 'video','youtube5': 'video','youtube6': 'video',
# # #     'youtubehtml5_1': 'video', 
# # #     'vimeo1': 'video', 'vimeo2': 'video','vimeo3': 'video','vimeo4': 'video',
# # #     'netflix1': 'video', 'netflix2': 'video','netflix3': 'video','netflix4': 'video',
# # #     'facebook_video': 'video', 'hangouts_video': 'video','skype_video': 'video',
# # #     'vimeo': 'video', 'youtube': 'video', 'netflix': 'video', 'video': 'video', 

# # #     # Browsing
# # #     'ssl_browsing': 'browsing','browsing_gate_ssl_browsing': 'browsing', 'browsing_ssl_browsing_gateway': 'browsing',
# # #     'torfacebook': 'browsing', 'torgoogle': 'browsing','tortwitter': 'browsing',
# # #     'browsing_ara': 'browsing','browsing_ara2': 'browsing','browsing_ger': 'browsing',
# # #     'browsing_mam': 'browsing', 'browsing_mam2': 'browsing',
# # #     'browsing2_1': 'browsing', 'browsing2_2': 'browsing', 'browsing2': 'browsing', 
# # #     'ssl': 'browsing', 'browsing': 'browsing', 
    
# # #     # P2P
# # #     'p2p_multiplespeed2_1': 'p2p', 
# # #     'p2p_vuze2_1': 'p2p',          
# # #     'tor_p2p_multiplespeed2_1': 'p2p', 
# # #     'tor_p2p_vuze_2_1': 'p2p',      
# # #     'p2p_multiplespeed': 'p2p',
# # #     'p2p_vuze': 'p2p',          
# # #     'tor_p2p_multiplespeed': 'p2p',
# # #     'tor_p2p_vuze': 'p2p', 
# # #     'torrent': 'p2p', 'bittorrent': 'p2p', 
    
# # #     # Streaming Audio
# # #     'spotifyandrew': 'streaming_audio', 'audio_spotifygateway': 'streaming_audio',
# # #     'audio_tor_spotify2': 'streaming_audio', 'audio_tor_spotify': 'streaming_audio', 
# # #     'tor_spotify2_1': 'streaming_audio','tor_spotify2_2': 'streaming_audio',
# # #     'spotify1': 'streaming_audio', 'spotify2_1': 'streaming_audio', 'spotify2_2': 'streaming_audio', 
# # #     'spotify2': 'streaming_audio',   'spotify3': 'streaming_audio','spotify4': 'streaming_audio',
# # #     'spotify': 'streaming_audio', 
# # # }


# # # def get_class_and_crypto(filename_with_ext, original_filepath_absolute):
# # #     filename_base = os.path.splitext(filename_with_ext)[0]
# # #     # نرمال سازی: تبدیل به حروف کوچک، جایگزینی '-' و ' ' با '_'
# # #     filename_normalized_lower = filename_base.lower().replace('-', '_').replace(' ', '_') 
    
# # #     traffic_class = "unknown_class"
# # #     crypto_status = "unknown_crypto"

# # #     # استخراج نام پوشه والد و پدربزرگ
# # #     parent_dir_abs = os.path.dirname(original_filepath_absolute)
# # #     parent_dir_name = os.path.basename(parent_dir_abs).lower()
    
# # #     grandparent_dir_abs = os.path.dirname(parent_dir_abs)
# # #     grandparent_dir_name = os.path.basename(grandparent_dir_abs).lower()

# # #     # 1. تشخیص وضعیت رمزنگاری بر اساس نام پوشه‌ها
# # #     if grandparent_dir_name == 'iscx-vpn-nonvpn':
# # #         if parent_dir_name.startswith('nonvpn-pcaps'): # e.g., nonvpn-pcaps-01
# # #             crypto_status = "NonVPN"
# # #         elif parent_dir_name.startswith('vpn-pcaps'):  # e.g., vpn-pcaps-01
# # #             crypto_status = "VPN"
# # #     elif grandparent_dir_name == 'iscx-tor-nontor':
# # #         if parent_dir_name == 'nontor':
# # #             crypto_status = "NonTor"
# # #         elif parent_dir_name == 'tor':
# # #             crypto_status = "Tor"
        
# # #     # 2. تشخیص کلاس ترافیکی از نام فایل (با اولویت طولانی‌ترین تطابق)
# # #     # مرتب‌سازی کلمات کلیدی بر اساس طول به صورت نزولی
# # #     sorted_keywords = sorted(FILENAME_KEYWORDS_TO_CLASS.keys(), key=len, reverse=True)

# # #     for keyword_orig in sorted_keywords:
# # #         keyword_normalized = keyword_orig.lower().replace('-', '_').replace(' ', '_')
# # #         # تطابق ساده: آیا کلمه کلیدی نرمال شده در نام فایل نرمال شده وجود دارد؟
# # #         if keyword_normalized in filename_normalized_lower:
# # #             traffic_class = FILENAME_KEYWORDS_TO_CLASS[keyword_orig]
# # #             break # اولین و طولانی‌ترین تطابق کافی است
    
# # #     # بخش پشتیبان برای crypto_status از نام فایل (اگر از مسیر تشخیص داده نشد)
# # #     # این بخش باید کمتر مورد نیاز باشد اگر منطق بالا درست کار کند
# # #     if crypto_status == "unknown_crypto":
# # #         # print(f"    DEBUG Fallback: Trying to detect crypto from filename: {filename_normalized_lower} for path {original_filepath_absolute}")
# # #         if "nonvpn" in filename_normalized_lower or "regular" in filename_normalized_lower:
# # #              crypto_status = "NonVPN"
# # #         elif "vpn" in filename_normalized_lower and "nonvpn" not in filename_normalized_lower :
# # #              crypto_status = "VPN"
# # #         elif "nontor" in filename_normalized_lower and "torrent" not in filename_normalized_lower:
# # #              crypto_status = "NonTor"
# # #         # برای tor، باید مراقب باشیم با torrent اشتباه نشود.
# # #         # و همچنین فایل‌هایی که مستقیماً با "tor" شروع می‌شوند مثل "torFacebook.csv"
# # #         elif (filename_normalized_lower.startswith("tor_") and not filename_normalized_lower.startswith("tor_p2p")) or \
# # #              (filename_normalized_lower.startswith("tor") and not any(kw in filename_normalized_lower for kw in ['torrent', 'p2p', 'nontor'])):
# # #              crypto_status = "Tor"
                 
# # #     return traffic_class, crypto_status

# # # # ... (بقیه کد if __name__ == '__main__': بدون تغییر باقی می‌ماند)
# # # if __name__ == '__main__':
# # #     if not os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
# # #         os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR, exist_ok=True)

# # #     print(f"Searching for .csv files in base directory: {PCAP_AND_CSV_BASE_DIR}")
    
# # #     csv_files_to_organize = []
# # #     for root, _, files in os.walk(PCAP_AND_CSV_BASE_DIR):
# # #         for file_name in files:
# # #             if file_name.lower().endswith('.csv'):
# # #                 # original_file_root_path شامل مسیر کامل تا پوشه حاوی فایل csv است
# # #                 csv_files_to_organize.append((os.path.join(root, file_name), file_name, root))

# # #     if not csv_files_to_organize:
# # #         print("No .csv files found. Please ensure 01_generic_parser.py has been run successfully.")
# # #     else:
# # #         print(f"Found {len(csv_files_to_organize)} .csv files. Starting organization process...")

# # #     organized_count = 0
# # #     skipped_count = 0
# # #     unknown_files_log = []

# # #     for csv_full_path, csv_filename, original_file_root_path in csv_files_to_organize:
        
# # #         traffic_class, crypto_status = get_class_and_crypto(csv_filename, original_file_root_path)
        
# # #         # # --- برای دیباگ کردن تشخیص کلاس و کریپتو ---
# # #         # print(f"File: {csv_filename}, Path: {original_file_root_path}")
# # #         # print(f"  Normalized Filename Base: {os.path.splitext(csv_filename)[0].lower().replace('-', '_').replace(' ', '_')}")
# # #         # print(f"  Determined Class: {traffic_class}, Crypto: {crypto_status}")
# # #         # print("-" * 30)
# # #         # # --- پایان بخش دیباگ ---

# # #         if traffic_class == "unknown_class" or crypto_status == "unknown_crypto":
# # #             log_message = f"  Skipping: Could not determine class/crypto for '{csv_full_path}' (Filename: {csv_filename}, Original Path: {original_file_root_path}) -> Detected: Class='{traffic_class}', Crypto='{crypto_status}'"
# # #             unknown_files_log.append(log_message)
# # #             skipped_count += 1
# # #             continue

# # #         target_class_folder = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, traffic_class)
# # #         target_crypto_folder = os.path.join(target_class_folder, crypto_status)
        
# # #         os.makedirs(target_crypto_folder, exist_ok=True)
        
# # #         destination_csv_path = os.path.join(target_crypto_folder, csv_filename)
        
# # #         try:
# # #             shutil.copy(csv_full_path, destination_csv_path)
# # #             organized_count += 1
# # #         except Exception as e:
# # #             print(f"  Error copying '{csv_full_path}' to '{destination_csv_path}': {e}")
# # #             skipped_count += 1
            
# # #     print(f"\n--- CSV Organization Complete ---")
# # #     print(f"Total files processed: {len(csv_files_to_organize)}")
# # #     print(f"Successfully organized: {organized_count} files into '{ORGANIZED_CSV_OUTPUT_BASE_DIR}'")
# # #     print(f"Skipped due to unknown class/crypto or errors: {skipped_count} files")

# # #     if unknown_files_log:
# # #         print("\n--- Details for skipped files (could not determine class/crypto) ---")
# # #         # نمایش موارد یونیک و مرتب شده از لاگ خطا
# # #         unique_log_entries = sorted(list(set(unknown_files_log)))
# # #         for log_entry in unique_log_entries:
# # #             print(log_entry)
# # #         print(f"Consider updating FILENAME_KEYWORDS_TO_CLASS or the logic in get_class_and_crypto for these {len(unique_log_entries)} unique skipped patterns.")
        
        
# # # # # 02_csv_organizer.py
# # # # import os
# # # # import shutil
# # # # import re

# # # # PCAP_AND_CSV_BASE_DIR = 'ds'
# # # # ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# # # # # *** این بخش باید توسط شما با دقت بسیار زیاد بازبینی و تکمیل شود ***
# # # # FILENAME_KEYWORDS_TO_CLASS = {
# # # #     # Chat
# # # #     'facebook_chat_4a': 'chat', 'facebook_chat_4b': 'chat', 
# # # #     'hangouts_chat_4a': 'chat', 'hangout_chat_4b': 'chat',
# # # #     'skype_chat1a': 'chat','skype_chat1b': 'chat',
# # # #     'aim_chat_3a': 'chat','aim_chat_3b': 'chat',
# # # #     'icq_chat_3a': 'chat','icq_chat_3b': 'chat',
# # # #     'facebook_chat': 'chat', 'hangouts_chat': 'chat', 'skype_chat': 'chat',
# # # #     'aimchat': 'chat', 'icqchat': 'chat', 'whatsapp_chat':'chat',
# # # #     'facebookchat': 'chat', 'hangoutschat': 'chat', 'skypechat': 'chat', 
# # # #     'chat': 'chat', 

# # # #     # Email
# # # #     'email_imap_filetransfer': 'email', 'workstation_thunderbird_imap': 'email',
# # # #     'workstation_thunderbird_pop': 'email', 'mail_gateway_thunderbird_imap': 'email',
# # # #     'mail_gateway_thunderbird_pop': 'email', 'mail_gate_email_imap_filetransfer': 'email',
# # # #     'email1a': 'email', 'email1b': 'email', 'email2a': 'email', 'email2b': 'email', 'email': 'email',

# # # #     # File Transfer
# # # #     'ftp_filetransfer': 'file_transfer', 'pop_filetransfer': 'file_transfer', 
# # # #     'sftp_filetransfer': 'file_transfer', 'skype_transfer': 'file_transfer', 
# # # #     'skype_file1': 'file_transfer','skype_file2': 'file_transfer','skype_file3': 'file_transfer', 
# # # #     'scpdown1':'file_transfer', 'scpdown2':'file_transfer', 'scpdown3':'file_transfer','scpdown4':'file_transfer','scpdown5':'file_transfer','scpdown6':'file_transfer', 
# # # #     'scpup1':'file_transfer', 'scpup2':'file_transfer', 'scpup3':'file_transfer','scpup5':'file_transfer','scpup6':'file_transfer', 
# # # #     'sftpdown1':'file_transfer', 'sftpdown2':'file_transfer', 
# # # #     'sftpup1':'file_transfer', 
# # # #     'ftps_down_1a':'file_transfer', 'ftps_down_1b':'file_transfer','ftps_up_2a':'file_transfer','ftps_up_2b':'file_transfer',
# # # #     'sftp_down_3a':'file_transfer','sftp_down_3b':'file_transfer','sftp_up_2a':'file_transfer','sftp_up_2b':'file_transfer',
# # # #     'file_transfer_gate_ftp_transfer': 'file_transfer',
# # # #     'file_transfer_gate_sftp_filetransfer': 'file_transfer',
# # # #     'file_transfer_tor_skype_transfer': 'file_transfer',
# # # #     'mail_gate_pop_filetransfer': 'file_transfer',
# # # #     # کلمات کلیدی پایه برای scp و sftp هم اضافه شوند
# # # #     'skype_file': 'file_transfer', 'scpdown': 'file_transfer', 'scpup': 'file_transfer',
# # # #     'sftpdown': 'file_transfer', 'sftpup': 'file_transfer',


# # # #     # VoIP
# # # #     'hangouts_voice_workstation': 'voip', 'facebook_voice_workstation': 'voip', 'skype_voice_workstation': 'voip',
# # # #     'facebook_audio1a': 'voip', 'facebook_audio2a': 'voip', 
# # # #     'hangouts_audio1a': 'voip', 'hangouts_audio2a': 'voip', 
# # # #     'skype_audio1a': 'voip', 'skype_audio2a': 'voip', 
# # # #     'voipbuster_4a': 'voip', 'voipbuster_4b': 'voip',
# # # #     'vpn_voipbuster1a': 'voip', 'vpn_voipbuster1b': 'voip',
# # # #     'hangout_audio': 'voip', 'skype_audio': 'voip', 'facebook_audio': 'voip', 
# # # #     'voipbuster': 'voip','voice': 'voip', 'audio': 'voip', 

# # # #     # Video
# # # #     'youtube_flash_workstation': 'video', 'youtube_html5_workstation': 'video',
# # # #     'facebook_video1a': 'video', 'facebook_video2a': 'video', 
# # # #     'hangouts_video2a': 'video', 
# # # #     'skype_video1a': 'video', 'skype_video2a': 'video', 
# # # #     'torvimeo1': 'video', 'torvimeo2': 'video', 'torvimeo3': 'video', 
# # # #     'toryoutube1': 'video','toryoutube2': 'video','toryoutube3': 'video',
# # # #     'vimeo_workstation': 'video', 'video_vimeo_gateway': 'video',
# # # #     'youtube1': 'video','youtube2': 'video','youtube3': 'video', 'youtube4': 'video','youtube5': 'video','youtube6': 'video',
# # # #     'youtubehtml5_1': 'video', 
# # # #     'vimeo1': 'video', 'vimeo2': 'video','vimeo3': 'video','vimeo4': 'video',
# # # #     'netflix1': 'video', 'netflix2': 'video','netflix3': 'video','netflix4': 'video',
# # # #     'facebook_video': 'video', 'hangouts_video': 'video','skype_video': 'video',
# # # #     'vimeo': 'video', 'youtube': 'video', 'netflix': 'video', 'video': 'video', 

# # # #     # Browsing
# # # #     'ssl_browsing': 'browsing','browsing_gate_ssl_browsing': 'browsing', 'browsing_ssl_browsing_gateway': 'browsing',
# # # #     'torfacebook': 'browsing', 'torgoogle': 'browsing','tortwitter': 'browsing',
# # # #     'browsing_ara': 'browsing','browsing_ara2': 'browsing','browsing_ger': 'browsing',
# # # #     'browsing_mam': 'browsing', 'browsing_mam2': 'browsing',
# # # #     'browsing2_1': 'browsing', 'browsing2_2': 'browsing', 'browsing2': 'browsing', 
# # # #     'ssl': 'browsing', 'browsing': 'browsing', 
    
# # # #     # P2P
# # # #     'p2p_multiplespeed2_1': 'p2p', # برای p2p_multipleSpeed2-1.csv
# # # #     'p2p_vuze2_1': 'p2p',           # برای p2p_vuze2-1.csv
# # # #     'tor_p2p_multiplespeed2_1': 'p2p', # برای tor_p2p_multipleSpeed2-1.csv
# # # #     'tor_p2p_vuze_2_1': 'p2p',      # برای tor_p2p_vuze-2-1.csv (با دو آندرلاین)
# # # #     'p2p_multiplespeed': 'p2p',
# # # #     'p2p_vuze': 'p2p',          
# # # #     'tor_p2p_multiplespeed': 'p2p',
# # # #     'tor_p2p_vuze': 'p2p', 
# # # #     'torrent': 'p2p', 'bittorrent': 'p2p', 
    
# # # #     # Streaming Audio
# # # #     'spotifyandrew': 'streaming_audio', 'audio_spotifygateway': 'streaming_audio',
# # # #     'audio_tor_spotify2': 'streaming_audio', 'audio_tor_spotify': 'streaming_audio', 
# # # #     'tor_spotify2_1': 'streaming_audio','tor_spotify2_2': 'streaming_audio',
# # # #     'spotify1': 'streaming_audio', 'spotify2_1': 'streaming_audio', 'spotify2_2': 'streaming_audio', 
# # # #     'spotify2': 'streaming_audio',   'spotify3': 'streaming_audio','spotify4': 'streaming_audio',
# # # #     'spotify': 'streaming_audio', 
# # # # }


# # # # def get_class_and_crypto(filename_with_ext, original_filepath_absolute):
# # # #     filename_base = os.path.splitext(filename_with_ext)[0]
# # # #     filename_normalized_lower = filename_base.lower().replace('-', '_').replace(' ', '_') 
    
# # # #     traffic_class = "unknown_class"
# # # #     crypto_status = "unknown_crypto"

# # # #     parent_dir_name_abs = os.path.dirname(original_filepath_absolute)
# # # #     parent_dir_name = os.path.basename(parent_dir_name_abs).lower()
# # # #     grandparent_dir_name_abs = os.path.dirname(parent_dir_name_abs)
# # # #     grandparent_dir_name = os.path.basename(grandparent_dir_name_abs).lower()

# # # #     if grandparent_dir_name == 'iscx-vpn-nonvpn':
# # # #         if parent_dir_name.startswith('nonvpn-pcaps'):
# # # #             crypto_status = "NonVPN"
# # # #         elif parent_dir_name.startswith('vpn-pcaps'):
# # # #             crypto_status = "VPN"
# # # #     elif grandparent_dir_name == 'iscx-tor-nontor':
# # # #         if parent_dir_name == 'nontor':
# # # #             crypto_status = "NonTor"
# # # #         elif parent_dir_name == 'tor':
# # # #             crypto_status = "Tor"
        
# # # #     # مرتب‌سازی کلمات کلیدی بر اساس طول به صورت نزولی
# # # #     sorted_keywords = sorted(FILENAME_KEYWORDS_TO_CLASS.keys(), key=len, reverse=True)

# # # #     for keyword_orig in sorted_keywords:
# # # #         keyword_normalized = keyword_orig.lower().replace('-', '_').replace(' ', '_')
# # # #         # تطابق ساده: آیا کلمه کلیدی نرمال شده در نام فایل نرمال شده وجود دارد؟
# # # #         if keyword_normalized in filename_normalized_lower:
# # # #             traffic_class = FILENAME_KEYWORDS_TO_CLASS[keyword_orig]
# # # #             break # اولین و طولانی‌ترین تطابق کافی است
    
# # # #     # بخش پشتیبان برای crypto_status از نام فایل (اگر از مسیر تشخیص داده نشد)
# # # #     if crypto_status == "unknown_crypto":
# # # #         if "nonvpn" in filename_normalized_lower or "regular" in filename_normalized_lower:
# # # #              crypto_status = "NonVPN"
# # # #         elif "vpn" in filename_normalized_lower and "nonvpn" not in filename_normalized_lower :
# # # #              crypto_status = "VPN"
# # # #         elif "nontor" in filename_normalized_lower and "torrent" not in filename_normalized_lower:
# # # #              crypto_status = "NonTor"
# # # #         elif ("_tor_" in filename_normalized_lower or filename_normalized_lower.startswith("tor_")) and \
# # # #              "nontor" not in filename_normalized_lower and "torrent" not in filename_normalized_lower and \
# # # #              not filename_normalized_lower.startswith("tor_p2p"): 
# # # #              crypto_status = "Tor"
                 
# # # #     return traffic_class, crypto_status

# # # # # ... (بقیه کد if __name__ == '__main__': بدون تغییر باقی می‌ماند)
# # # # if __name__ == '__main__':
# # # #     if not os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
# # # #         os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR, exist_ok=True)

# # # #     print(f"Searching for .csv files in base directory: {PCAP_AND_CSV_BASE_DIR}")
    
# # # #     csv_files_to_organize = []
# # # #     for root, _, files in os.walk(PCAP_AND_CSV_BASE_DIR):
# # # #         for file_name in files:
# # # #             if file_name.lower().endswith('.csv'):
# # # #                 csv_files_to_organize.append((os.path.join(root, file_name), file_name, root))

# # # #     if not csv_files_to_organize:
# # # #         print("No .csv files found. Please ensure 01_generic_parser.py has been run successfully.")
# # # #     else:
# # # #         print(f"Found {len(csv_files_to_organize)} .csv files. Starting organization process...")

# # # #     organized_count = 0
# # # #     skipped_count = 0
# # # #     unknown_files_log = []

# # # #     for csv_full_path, csv_filename, original_file_root_path in csv_files_to_organize:
# # # #         traffic_class, crypto_status = get_class_and_crypto(csv_filename, original_file_root_path)
        
# # # #         # # --- برای دیباگ کردن ---
# # # #         # print(f"File: {csv_filename}, Path: {original_file_root_path}")
# # # #         # print(f"  Normalized Filename Base: {os.path.splitext(csv_filename)[0].lower().replace('-', '_').replace(' ', '_')}")
# # # #         # print(f"  Determined Class: {traffic_class}, Crypto: {crypto_status}")
# # # #         # print("-" * 30)
# # # #         # # --- ---

# # # #         if traffic_class == "unknown_class" or crypto_status == "unknown_crypto":
# # # #             log_message = f"  Skipping: Could not determine class/crypto for '{csv_full_path}' (Filename: {csv_filename}, Original Path: {original_file_root_path}) -> Detected: Class='{traffic_class}', Crypto='{crypto_status}'"
# # # #             unknown_files_log.append(log_message)
# # # #             skipped_count += 1
# # # #             continue

# # # #         target_class_folder = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, traffic_class)
# # # #         target_crypto_folder = os.path.join(target_class_folder, crypto_status)
        
# # # #         os.makedirs(target_crypto_folder, exist_ok=True)
        
# # # #         destination_csv_path = os.path.join(target_crypto_folder, csv_filename)
        
# # # #         try:
# # # #             shutil.copy(csv_full_path, destination_csv_path)
# # # #             organized_count += 1
# # # #         except Exception as e:
# # # #             print(f"  Error copying '{csv_full_path}' to '{destination_csv_path}': {e}")
# # # #             skipped_count += 1
            
# # # #     print(f"\n--- CSV Organization Complete ---")
# # # #     print(f"Total files processed: {len(csv_files_to_organize)}")
# # # #     print(f"Successfully organized: {organized_count} files into '{ORGANIZED_CSV_OUTPUT_BASE_DIR}'")
# # # #     print(f"Skipped due to unknown class/crypto or errors: {skipped_count} files")

# # # #     if unknown_files_log:
# # # #         print("\n--- Details for skipped files (could not determine class/crypto) ---")
# # # #         for log_entry in sorted(list(set(unknown_files_log))):
# # # #             print(log_entry)
# # # #         print(f"Consider updating FILENAME_KEYWORDS_TO_CLASS or the logic in get_class_and_crypto for these {len(set(unknown_files_log))} unique skipped patterns.")
        
        
# # # # # 02_csv_organizer.py
# # # # import os
# # # # import shutil
# # # # import re

# # # # # مسیر پایه که فایل‌های pcap (و اکنون csv های تولید شده در مرحله 1) شما در آن قرار دارند
# # # # PCAP_AND_CSV_BASE_DIR = 'ds'
# # # # # مسیر پایه برای ذخیره CSV های سازماندهی شده که ورودی مرحله بعد خواهند بود
# # # # ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# # # # # نگاشت کلمات کلیدی در نام فایل به کلاس ترافیکی
# # # # # *** این بخش نیاز به تنظیم دقیق و کامل توسط شما بر اساس نام فایل‌هایتان دارد ***
# # # # # کلمات کلیدی باید با حروف کوچک باشند. اولویت با تطابق‌های طولانی‌تر و دقیق‌تر است.
# # # # # نام فایل‌ها پس از حذف پسوند، تبدیل به حروف کوچک و جایگزینی '-' و ' ' با '_' نرمال‌سازی می‌شوند.
# # # # FILENAME_KEYWORDS_TO_CLASS = {
# # # #     # Chat (کلمات کلیدی خاص‌تر اول)
# # # #     'facebook_chat': 'chat', 
# # # #     'hangouts_chat': 'chat', 
# # # #     'skype_chat': 'chat',
# # # #     'aimchat': 'chat', 
# # # #     'icqchat': 'chat', 
# # # #     'whatsapp_chat':'chat',
# # # #     'facebookchat': 'chat', # برای facebookchat.pcap
# # # #     'hangoutschat': 'chat', # برای hangoutschat.pcap
# # # #     'skypechat': 'chat',   # برای skypechat.pcap
# # # #     'chat': 'chat', 

# # # #     # Email
# # # #     'email_imap_filetransfer': 'email', 
# # # #     'workstation_thunderbird_imap': 'email',
# # # #     'workstation_thunderbird_pop': 'email',
# # # #     'mail_gateway_thunderbird_imap': 'email',
# # # #     'mail_gateway_thunderbird_pop': 'email',
# # # #     'mail_gate_email_imap_filetransfer': 'email',
# # # #     'email1a': 'email', # از email1a.pcap
# # # #     'email1b': 'email',
# # # #     'email2a': 'email',
# # # #     'email2b': 'email',
# # # #     'email': 'email',

# # # #     # File Transfer
# # # #     'ftp_filetransfer': 'file_transfer',
# # # #     'pop_filetransfer': 'file_transfer', 
# # # #     'sftp_filetransfer': 'file_transfer',
# # # #     'skype_transfer': 'file_transfer', 
# # # #     'skype_file': 'file_transfer',
# # # #     'scpdown': 'file_transfer', 
# # # #     'scpup': 'file_transfer',
# # # #     'sftpdown': 'file_transfer',
# # # #     'sftpup': 'file_transfer',
# # # #     'ftps_down': 'file_transfer',
# # # #     'ftps_up': 'file_transfer',
# # # #     'sftp_down': 'file_transfer', 
# # # #     'sftp_up': 'file_transfer',
# # # #     'file_transfer_gate_ftp_transfer': 'file_transfer',
# # # #     'file_transfer_gate_sftp_filetransfer': 'file_transfer',
# # # #     'file_transfer_tor_skype_transfer': 'file_transfer',
# # # #     'mail_gate_pop_filetransfer': 'file_transfer',

# # # #     # VoIP (کلمات کلیدی خاص‌تر اول)
# # # #     'hangouts_voice_workstation': 'voip',
# # # #     'facebook_voice_workstation': 'voip', 
# # # #     'skype_voice_workstation': 'voip',
# # # #     'facebook_audio': 'voip', 
# # # #     'hangout_audio': 'voip', 
# # # #     'skype_audio': 'voip',
# # # #     'voipbuster_4a': 'voip', 
# # # #     'voipbuster_4b': 'voip',
# # # #     'vpn_voipbuster1a': 'voip', # از vpn_voipbuster1a.pcap
# # # #     'vpn_voipbuster1b': 'voip',
# # # #     'voipbuster': 'voip',
# # # #     'voice': 'voip', 
# # # #     'audio': 'voip', 

# # # #     # Video (کلمات کلیدی خاص‌تر اول)
# # # #     'youtube_flash_workstation': 'video',
# # # #     'youtube_html5_workstation': 'video',
# # # #     'facebook_video': 'video', 
# # # #     'hangouts_video': 'video',
# # # #     'skype_video': 'video',
# # # #     'torvimeo1': 'video', 
# # # #     'torvimeo2': 'video', 
# # # #     'torvimeo3': 'video', 
# # # #     'toryoutube1': 'video',
# # # #     'toryoutube2': 'video',
# # # #     'toryoutube3': 'video',
# # # #     'vimeo_workstation': 'video',
# # # #     'video_vimeo_gateway': 'video',
# # # #     'youtube1': 'video', 
# # # #     'youtube2': 'video',
# # # #     'youtube3': 'video',
# # # #     'youtube4': 'video',
# # # #     'youtube5': 'video',
# # # #     'youtube6': 'video',
# # # #     'youtubehtml5_1': 'video', 
# # # #     'vimeo1': 'video', 
# # # #     'vimeo2': 'video',
# # # #     'vimeo3': 'video',
# # # #     'vimeo4': 'video',
# # # #     'netflix1': 'video', 
# # # #     'netflix2': 'video',
# # # #     'netflix3': 'video',
# # # #     'netflix4': 'video',
# # # #     'vimeo': 'video', 
# # # #     'youtube': 'video', 
# # # #     'netflix': 'video', 
# # # #     'video': 'video', 

# # # #     # Browsing
# # # #     'ssl_browsing': 'browsing',
# # # #     'browsing_gate_ssl_browsing': 'browsing',
# # # #     'browsing_ssl_browsing_gateway': 'browsing',
# # # #     'torfacebook': 'browsing', 
# # # #     'torgoogle': 'browsing',
# # # #     'tortwitter': 'browsing',
# # # #     'browsing_ara': 'browsing',
# # # #     'browsing_ara2': 'browsing',
# # # #     'browsing_ger': 'browsing',
# # # #     'browsing_mam': 'browsing', 
# # # #     'browsing_mam2': 'browsing',
# # # #     'browsing2_1': 'browsing', 
# # # #     'browsing2_2': 'browsing',
# # # #     'browsing2': 'browsing', 
# # # #     'ssl': 'browsing', 
# # # #     'browsing': 'browsing', 
    
# # # #     # P2P
# # # #     'p2p_multiplespeed': 'p2p', # برای p2p_multipleSpeed.csv و p2p_multipleSpeed2_1.csv
# # # #     'p2p_vuze': 'p2p',           # برای p2p_vuze.csv و p2p_vuze2_1.csv
# # # #     'tor_p2p_multiplespeed': 'p2p', # برای tor_p2p_multipleSpeed2-1.csv
# # # #     'tor_p2p_vuze': 'p2p',          # برای tor_p2p_vuze-2-1.csv
# # # #     'torrent': 'p2p', 
# # # #     'bittorrent': 'p2p', 
    
# # # #     # Streaming Audio
# # # #     'spotifyandrew': 'streaming_audio', 
# # # #     'audio_spotifygateway': 'streaming_audio',
# # # #     'audio_tor_spotify': 'streaming_audio', # برای AUDIO_tor_spotify.csv و AUDIO_tor_spotify2.csv
# # # #     'tor_spotify2_1': 'streaming_audio',
# # # #     'tor_spotify2_2': 'streaming_audio',
# # # #     'spotify1': 'streaming_audio', 
# # # #     'spotify2_1': 'streaming_audio', 
# # # #     'spotify2_2': 'streaming_audio', 
# # # #     'spotify2': 'streaming_audio',   
# # # #     'spotify3': 'streaming_audio',
# # # #     'spotify4': 'streaming_audio',
# # # #     'spotify': 'streaming_audio', 
# # # # }


# # # # # ... (بخش FILENAME_KEYWORDS_TO_CLASS بدون تغییر باقی می‌ماند، مگر اینکه بخواهید اصلاحش کنید)
# # # # # ... (ثابت‌های PCAP_AND_CSV_BASE_DIR و ORGANIZED_CSV_OUTPUT_BASE_DIR بدون تغییر)

# # # # def get_class_and_crypto(filename_with_ext, original_filepath_absolute):
# # # #     filename_base = os.path.splitext(filename_with_ext)[0]
# # # #     filename_normalized_lower = filename_base.lower().replace('-', '_').replace(' ', '_')
    
# # # #     traffic_class = "unknown_class"
# # # #     crypto_status = "unknown_crypto"

# # # #     # 1. تشخیص وضعیت رمزنگاری از مسیر کامل فایل
# # # #     # مسیر را نرمالایز و با حروف کوچک می‌کنیم
# # # #     # همچنین جداکننده‌های مسیر را به یک استاندارد (مثلاً '/') تبدیل می‌کنیم برای مقایسه راحت‌تر
# # # #     path_parts = os.path.normpath(original_filepath_absolute.lower()).split(os.sep)
# # # #     # path_parts اکنون لیستی از تمام اجزای مسیر است، مثلاً:
# # # #     # ['ds', 'iscx-vpn-nonvpn', 'nonvpn-pcaps-01', 'aim_chat_3a.csv'] (البته نام فایل در filename_with_ext است)
# # # #     # یا ['ds', 'iscx-tor-nontor', 'nontor', 'aimchat.csv']

# # # #     # بررسی بر اساس بخش‌های کلیدی مسیر
# # # #     if 'iscx-vpn-nonvpn' in path_parts:
# # # #         if 'nonvpn-pcaps-01' in path_parts or \
# # # #            'nonvpn-pcaps-02' in path_parts or \
# # # #            'nonvpn-pcaps-03' in path_parts:
# # # #             crypto_status = "NonVPN"
# # # #         elif 'vpn-pcaps-01' in path_parts or \
# # # #              'vpn-pcaps-02' in path_parts:
# # # #             crypto_status = "VPN"
# # # #     elif 'iscx-tor-nontor' in path_parts:
# # # #         if 'nontor' in path_parts: # بررسی وجود 'nontor' در مسیر
# # # #             crypto_status = "NonTor"
# # # #         elif 'tor' in path_parts:   # بررسی وجود 'tor' در مسیر
# # # #             crypto_status = "Tor"
        
# # # #     # 2. تشخیص کلاس ترافیکی از نام فایل (همانند قبل، اما مطمئن شوید FILENAME_KEYWORDS_TO_CLASS کامل است)
# # # #     best_match_len = 0
# # # #     # مرتب‌سازی کلمات کلیدی بر اساس طول به صورت نزولی برای اطمینان از تطابق دقیق‌تر اول
# # # #     sorted_keywords = sorted(FILENAME_KEYWORDS_TO_CLASS.keys(), key=len, reverse=True)

# # # #     for keyword_orig in sorted_keywords:
# # # #         keyword_normalized = keyword_orig.lower().replace('-', '_').replace(' ', '_')
# # # #         # استفاده از regex برای تطابق دقیق‌تر کلمات کلیدی کامل
# # # #         if re.search(r'(?:^|_)' + re.escape(keyword_normalized) + r'(?:_|$|\.)', filename_normalized_lower):
# # # #             traffic_class = FILENAME_KEYWORDS_TO_CLASS[keyword_orig] # استفاده از کلید اصلی برای گرفتن نام کلاس
# # # #             best_match_len = len(keyword_normalized) 
# # # #             break 
    
# # # #     # اگر وضعیت رمزنگاری هنوز نامشخص است و از نام فایل قابل تشخیص است (به عنوان پشتیبان)
# # # #     # این بخش را با احتیاط بیشتری استفاده می‌کنیم چون ممکن است با کلمات کلیدی کلاس تداخل کند
# # # #     if crypto_status == "unknown_crypto":
# # # #         # print(f"    DEBUG Fallback: Trying to detect crypto from filename: {filename_normalized_lower}")
# # # #         if "nonvpn" in filename_normalized_lower or "regular" in filename_normalized_lower:
# # # #              crypto_status = "NonVPN"
# # # #         elif "vpn" in filename_normalized_lower and "nonvpn" not in filename_normalized_lower :
# # # #              crypto_status = "VPN"
# # # #         # برای Tor و NonTor از نام فایل، فقط اگر از مسیر تشخیص داده نشده باشد و الگو خیلی خاص باشد
# # # #         elif "nontor" in filename_normalized_lower and "_tor_" not in filename_normalized_lower and not filename_normalized_lower.startswith("tor_"):
# # # #              crypto_status = "NonTor"
# # # #         elif ("_tor_" in filename_normalized_lower or filename_normalized_lower.startswith("tor_")) and \
# # # #              "nontor" not in filename_normalized_lower and "torrent" not in filename_normalized_lower :
# # # #              crypto_status = "Tor"
                 
# # # #     return traffic_class, crypto_status

# # # # # ... (بقیه کد if __name__ == '__main__': بدون تغییر)

# # # # if __name__ == '__main__':
# # # #     if not os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
# # # #         os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR, exist_ok=True)

# # # #     print(f"Searching for .csv files in base directory: {PCAP_AND_CSV_BASE_DIR}")
    
# # # #     csv_files_to_organize = []
# # # #     for root, _, files in os.walk(PCAP_AND_CSV_BASE_DIR):
# # # #         for file_name in files:
# # # #             if file_name.lower().endswith('.csv'):
# # # #                 csv_files_to_organize.append((os.path.join(root, file_name), file_name, root))

# # # #     if not csv_files_to_organize:
# # # #         print("No .csv files found. Please ensure 01_generic_parser.py has been run successfully.")
# # # #     else:
# # # #         print(f"Found {len(csv_files_to_organize)} .csv files. Starting organization process...")

# # # #     organized_count = 0
# # # #     skipped_count = 0
# # # #     unknown_files_log = []

# # # #     for csv_full_path, csv_filename, original_file_root_path in csv_files_to_organize:
        
# # # #         traffic_class, crypto_status = get_class_and_crypto(csv_filename, original_file_root_path)
        
# # # #         # # --- برای دیباگ کردن تشخیص کلاس و کریپتو ---
# # # #         # print(f"File: {csv_filename}, Path: {original_file_root_path}")
# # # #         # print(f"  Normalized Filename Base: {os.path.splitext(csv_filename)[0].lower().replace('-', '_').replace(' ', '_')}")
# # # #         # print(f"  Determined Class: {traffic_class}, Crypto: {crypto_status}")
# # # #         # print("-" * 30)
# # # #         # # --- پایان بخش دیباگ ---

# # # #         if traffic_class == "unknown_class" or crypto_status == "unknown_crypto":
# # # #             log_message = f"  Skipping: Could not determine class/crypto for '{csv_full_path}' (Filename: {csv_filename}, Original Path: {original_file_root_path}) -> Detected: Class='{traffic_class}', Crypto='{crypto_status}'"
# # # #             unknown_files_log.append(log_message)
# # # #             skipped_count += 1
# # # #             continue

# # # #         target_class_folder = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, traffic_class)
# # # #         target_crypto_folder = os.path.join(target_class_folder, crypto_status)
        
# # # #         os.makedirs(target_crypto_folder, exist_ok=True)
        
# # # #         destination_csv_path = os.path.join(target_crypto_folder, csv_filename)
        
# # # #         try:
# # # #             shutil.copy(csv_full_path, destination_csv_path)
# # # #             organized_count += 1
# # # #         except Exception as e:
# # # #             print(f"  Error copying '{csv_full_path}' to '{destination_csv_path}': {e}")
# # # #             skipped_count += 1
            
# # # #     print(f"\n--- CSV Organization Complete ---")
# # # #     print(f"Total files processed: {len(csv_files_to_organize)}")
# # # #     print(f"Successfully organized: {organized_count} files into '{ORGANIZED_CSV_OUTPUT_BASE_DIR}'")
# # # #     print(f"Skipped due to unknown class/crypto or errors: {skipped_count} files")

# # # #     if unknown_files_log:
# # # #         print("\n--- Details for skipped files (could not determine class/crypto) ---")
# # # #         for log_entry in sorted(list(set(unknown_files_log))): # نمایش موارد یونیک و مرتب شده
# # # #             print(log_entry)
# # # #         print(f"Consider updating FILENAME_KEYWORDS_TO_CLASS or the logic in get_class_and_crypto for these {len(set(unknown_files_log))} unique skipped patterns.")
        
        
        
        
        
        
        
        
        
# # # # # # 02_csv_organizer.py
# # # # # import os
# # # # # import shutil
# # # # # import re

# # # # # # مسیر پایه که فایل‌های pcap (و اکنون csv) شما در آن قرار دارند
# # # # # PCAP_AND_CSV_BASE_DIR = 'ds'
# # # # # # مسیر پایه برای ذخیره CSV های سازماندهی شده که ورودی مرحله بعد خواهند بود
# # # # # ORGANIZED_CSV_OUTPUT_BASE_DIR = os.path.join('output_data', 'csv_files_organized_for_converter')

# # # # # # نگاشت کلمات کلیدی در نام فایل/مسیر به کلاس ترافیکی
# # # # # # این بخش نیاز به تنظیم دقیق بر اساس نام فایل‌ها و ساختار پوشه شما دارد
# # # # # # مثال: 'AIMchat' -> 'chat', 'facebookchat' -> 'chat', 'ftps' -> 'file_transfer'
# # # # # # کلمات کلیدی باید با حروف کوچک باشند تا جستجو غیرحساس به بزرگی و کوچکی حروف باشد
# # # # # FILENAME_KEYWORDS_TO_CLASS = {
# # # # #     'chat': 'chat',  # برای فایل‌هایی که مستقیماً کلمه chat دارند
# # # # #     'aim': 'chat', 'facebook_chat': 'chat', 'hangouts_chat': 'chat', 'icq': 'chat', 'skype_chat': 'chat', 'whatsapp_chat':'chat', # جزئیات بیشتر
# # # # #     'email': 'email', 
# # # # #     'sftp': 'file_transfer', 'ftps': 'file_transfer', 'scp': 'file_transfer', 'skype_file': 'file_transfer',
# # # # #     'voip': 'voip', 'facebook_audio': 'voip', 'hangouts_audio': 'voip', 'skype_voice': 'voip', 'skypeaudio': 'voip',
# # # # #     'video': 'video', 'vimeo': 'video', 'youtube': 'video', 'netflix': 'video', 'facebook_video': 'video', 'hangouts_video': 'video', 'skype_video': 'video',
# # # # #     'browsing': 'browsing', 'browser': 'browsing',
# # # # #     'p2p': 'p2p', 'bittorrent': 'p2p', 'torrent': 'p2p',
# # # # #     # ... سایر کلاس‌ها و کلمات کلیدی مربوطه را اضافه کنید
# # # # # }

# # # # # # نگاشت بخشی از مسیر به وضعیت رمزنگاری
# # # # # # کلمات کلیدی باید با حروف کوچک باشند
# # # # # PATH_KEYWORDS_TO_CRYPTO = {
# # # # #     'nonvpn': 'NonVPN', 
# # # # #     'vpn-pcaps': 'VPN', # برای پوشه‌های VPN-PCAPS-01, VPN-PCAPS-02
# # # # #     'nontor': 'NonTor', 
# # # # #     'tor': 'Tor'
# # # # #     # کلمه "regular" در دیتاست ISCX معمولا به معنای non-vpn یا non-tor است
# # # # # }


# # # # # def get_class_and_crypto(filename, original_filepath):
# # # # #     """
# # # # #     تلاش می‌کند کلاس ترافیکی و وضعیت رمزنگاری را از نام فایل و مسیر استخراج کند.
# # # # #     """
# # # # #     filename_lower = filename.lower()
# # # # #     original_path_lower = original_filepath.lower()
    
# # # # #     traffic_class = "unknown_class"
# # # # #     crypto_status = "unknown_crypto"

# # # # #     # 1. تشخیص وضعیت رمزنگاری از مسیر فایل
# # # # #     # این اولویت دارد چون ساختار پوشه معمولا گویاتر است
# # # # #     for keyword, crypto_name in PATH_KEYWORDS_TO_CRYPTO.items():
# # # # #         if keyword in original_path_lower:
# # # # #             # اگر کلمه کلیدی در بخشی از مسیر بود، وضعیت رمزنگاری را تعیین کن
# # # # #             # مثال: اگر 'vpn-pcaps' در مسیر بود -> VPN
# # # # #             # مثال: اگر 'nontor' در مسیر بود -> NonTor
# # # # #             # برای پوشه‌های NonVPN-PCAPS-01/02/03، کلمه کلیدی 'nonvpn' استفاده می‌شود
# # # # #             if "nonvpn-pcaps" in original_path_lower:
# # # # #                  crypto_status = "NonVPN"
# # # # #             elif "vpn-pcaps" in original_path_lower:
# # # # #                  crypto_status = "VPN"
# # # # #             elif "nontor" in original_path_lower and "/tor/" not in original_path_lower : # اطمینان از اینکه زیرپوشه Tor نیست
# # # # #                  crypto_status = "NonTor"
# # # # #             elif "/tor/" in original_path_lower: # بررسی دقیق‌تر برای پوشه Tor
# # # # #                  crypto_status = "Tor"
            
# # # # #             if crypto_status != "unknown_crypto":
# # # # #                 break 
    
# # # # #     # 2. تشخیص کلاس ترافیکی از نام فایل
# # # # #     # این بخش نیاز به دقت و تنظیم کلمات کلیدی بر اساس نامگذاری فایل‌های شما دارد
# # # # #     best_match_len = 0
# # # # #     for keyword, class_name in FILENAME_KEYWORDS_TO_CLASS.items():
# # # # #         if keyword in filename_lower:
# # # # #             # انتخاب طولانی‌ترین کلمه کلیدی منطبق برای جلوگیری از تطبیق‌های جزئی اشتباه
# # # # #             # (مثلا 'skype_video' به جای 'video' اگر هر دو کلمه کلیدی باشند)
# # # # #             if len(keyword) > best_match_len:
# # # # #                 traffic_class = class_name
# # # # #                 best_match_len = len(keyword)
    
# # # # #     # اگر از نام فایل کلاسی پیدا نشد و وضعیت NonVPN/NonTor بود، ممکن است نام فایل فقط وضعیت را نشان دهد
# # # # #     # در این حالت، فرض می‌کنیم دیتاست ISCX برای هر اپلیکیشن فایل جدا دارد
# # # # #     if traffic_class == "unknown_class":
# # # # #         # این بخش را باید بر اساس نام فایل‌هایتان تکمیل کنید
# # # # #         # برای مثال، اگر نام فایل ChatAIMRegular.pcap بود، باید AIM را به chat نگاشت دهید
# # # # #         # اگر نام فایل Browsing_Morning.pcap بود، باید Browsing را به browsing نگاشت دهید
# # # # #         # در کد اولیه، من سعی کردم با FILENAME_KEYWORDS_TO_CLASS این کار را انجام دهم.
# # # # #         # اگر این کافی نیست، باید منطق پیچیده‌تری اینجا اضافه کنید.
# # # # #         # print(f"Debug: Could not determine class from filename: {filename_lower}")
# # # # #         pass


# # # # #     # یک قاعده خاص برای دیتاست ISCX: اگر Tor یا VPN بود، معمولا وضعیت در نام فایل نمی‌آید
# # # # #     # و باید از کلمات کلیدی مربوط به اپلیکیشن برای تشخیص کلاس استفاده کرد.
# # # # #     # برای NonVPN و NonTor، خود این کلمات ممکن است در نام فایل باشند.

# # # # #     # برگرداندن کلاس و وضعیت شناسایی شده
# # # # #     return traffic_class, crypto_status

# # # # # if __name__ == '__main__':
# # # # #     if not os.path.exists(ORGANIZED_CSV_OUTPUT_BASE_DIR):
# # # # #         os.makedirs(ORGANIZED_CSV_OUTPUT_BASE_DIR, exist_ok=True)

# # # # #     print(f"Searching for .csv files in base directory: {PCAP_AND_CSV_BASE_DIR}")
    
# # # # #     csv_files_to_organize = []
# # # # #     for root, _, files in os.walk(PCAP_AND_CSV_BASE_DIR):
# # # # #         for file_name in files:
# # # # #             if file_name.lower().endswith('.csv'):
# # # # #                 # `root` اینجا مسیر پوشه‌ای است که فایل csv در آن قرار دارد
# # # # #                 # (همان مسیری که pcap اصلی بوده)
# # # # #                 csv_files_to_organize.append((os.path.join(root, file_name), file_name, root))

# # # # #     if not csv_files_to_organize:
# # # # #         print("No .csv files found. Please ensure 01_generic_parser.py has been run successfully.")
# # # # #     else:
# # # # #         print(f"Found {len(csv_files_to_organize)} .csv files. Starting organization process...")

# # # # #     organized_count = 0
# # # # #     skipped_count = 0
# # # # #     for csv_full_path, csv_filename, original_file_root_path in csv_files_to_organize:
        
# # # # #         traffic_class, crypto_status = get_class_and_crypto(csv_filename, original_file_root_path)
        
# # # # #         # print(f"File: {csv_filename}, Path: {original_file_root_path} -> Class: {traffic_class}, Crypto: {crypto_status}")


# # # # #         if traffic_class == "unknown_class" or crypto_status == "unknown_crypto":
# # # # #             print(f"  Skipping: Could not determine class/crypto for '{csv_full_path}' (Filename: {csv_filename}, Original Path: {original_file_root_path})")
# # # # #             skipped_count += 1
# # # # #             continue

# # # # #         # ایجاد پوشه‌های مقصد در صورت نیاز
# # # # #         target_class_folder = os.path.join(ORGANIZED_CSV_OUTPUT_BASE_DIR, traffic_class)
# # # # #         target_crypto_folder = os.path.join(target_class_folder, crypto_status)
        
# # # # #         os.makedirs(target_crypto_folder, exist_ok=True)
        
# # # # #         # نام فایل مقصد (می‌توانید نام فایل اصلی را حفظ کنید یا یک نام جدید بسازید)
# # # # #         # برای سادگی، نام فایل اصلی را حفظ می‌کنیم.
# # # # #         destination_csv_path = os.path.join(target_crypto_folder, csv_filename)
        
# # # # #         try:
# # # # #             shutil.copy(csv_full_path, destination_csv_path)
# # # # #             # print(f"  Organized: '{csv_full_path}'  =>  '{destination_csv_path}'")
# # # # #             organized_count += 1
# # # # #         except Exception as e:
# # # # #             print(f"  Error copying '{csv_full_path}' to '{destination_csv_path}': {e}")
# # # # #             skipped_count += 1
            
# # # # #     print(f"\n--- CSV Organization Complete ---")
# # # # #     print(f"Total files processed: {len(csv_files_to_organize)}")
# # # # #     print(f"Successfully organized: {organized_count} files into '{ORGANIZED_CSV_OUTPUT_BASE_DIR}'")
# # # # #     print(f"Skipped due to unknown class/crypto: {skipped_count} files")