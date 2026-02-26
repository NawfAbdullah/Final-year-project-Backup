#!/usr/bin/env python
"""
Download files from Google Drive folder using individual file IDs.
Works around gdown's 50-file folder limit by downloading each file separately.
"""

import os
import logging
import gdown
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Google Drive folder ID - maps filenames to file IDs based on gdown's output
FILE_IDS = {
    # These are extracted from the error output showing which files gdown found
    # Format: filename -> file_id
    'gBR_sFM_c01_d04_mBR0_ch01.mp4': '1wwAdW7B02Vnx2NeILyDpjN8MLByD6R8o',
    'gBR_sFM_c01_d04_mBR1_ch02.mp4': '1iZ922Dt6QOorgXwww_93V8bfZVp6wlWs',
    'gBR_sFM_c01_d04_mBR2_ch03.mp4': '1ryWccNAkigH7t4HpYtfmEFRrUQ935wlF',
    'gBR_sFM_c01_d04_mBR3_ch04.mp4': '1yXFI7QUll6Fii9A3qSejoByeLTg1r4co',
    'gBR_sFM_c01_d04_mBR4_ch05.mp4': '1CveUvdgSbd3py7E825JkezWURFTDvCFN',
    'gBR_sFM_c01_d04_mBR4_ch07.mp4': '15yZTY3LIS_VCfDcHtzsokJTDSBG4ApWv',
    'gBR_sFM_c01_d04_mBR5_ch06.mp4': '1jkSo3amxF8AgD1Ub83IqBxumJc15hQkt',
    'gBR_sFM_c01_d05_mBR1_ch08.mp4': '14BortifZQV5ptc4GAyRHzdgZcRz7cRAd',
    'gBR_sFM_c01_d05_mBR2_ch09.mp4': '1ZzZxcAHXgudoqo9b4HM3lvpiGgzhGnvK',
    'gBR_sFM_c01_d05_mBR3_ch10.mp4': '19uqnSOyY_up-41Lm9XrLvs_YuOTJV78I',
    'gBR_sFM_c01_d05_mBR4_ch11.mp4': '1vnwpcgRjJicfho3L2e87yH5wIcXe9xsW',
    'gBR_sFM_c01_d05_mBR4_ch13.mp4': '1EJXVeQK3LGiip84q9iPOuphCgFM-mCEa',
    'gBR_sFM_c01_d05_mBR5_ch12.mp4': '1VfKobGmlSUZJiMn3lo2Wg_8gve5df_4',
    'gBR_sFM_c01_d05_mBR5_ch14.mp4': '1E5-k-b-AhzS1ER1EGCCgGb6gq5NFNVNB',
    'gBR_sFM_c01_d06_mBR1_ch15.mp4': '1TZfOSDe_ImIiP8HoC7hnjAU5lyMe9A2Z',
    'gBR_sFM_c01_d06_mBR2_ch16.mp4': '10geQdFuqSV9gnD4BSuJQSAWmGrNE7pv_',
    'gBR_sFM_c01_d06_mBR3_ch17.mp4': '1P5U-2Z3jr6uJk_YJG6oTwP4M_OjVhsP5',
    'gBR_sFM_c01_d06_mBR4_ch18.mp4': '1zH6NJYf44W7xBqGTtUENADxaNOWSPtMn',
    'gBR_sFM_c01_d06_mBR4_ch20.mp4': '1b_kdw2ytWVPVP5NfEEuDVeWvOtHbqAIs',
    'gBR_sFM_c01_d06_mBR5_ch19.mp4': '1RqqiRyk0kj7keGD_EFalIstjCuonUakt',
    'gBR_sFM_c01_d06_mBR5_ch21.mp4': '13w0DDfTQE3hgEYqKywMvb0fUVp1CenPB',
    'gBR_sFM_c02_d04_mBR0_ch01.mp4': '1kPcFutFBKRTSpwffCp7wCwG4ZJQW0JOI',
    'gBR_sFM_c02_d04_mBR1_ch02.mp4': '1OP2fsTYTMCd8OTEXle82a-g4ahOCUsuW',
    'gBR_sFM_c02_d04_mBR2_ch03.mp4': '1ZxDR1U4rj68M9uTdQ1287kC9TNPqkHCx',
    'gBR_sFM_c02_d04_mBR3_ch04.mp4': '1H-nyo23lkKmsgQN37_7fR3aOKmn6H8Qy',
    'gBR_sFM_c02_d04_mBR4_ch05.mp4': '1i2_G-AT_D3uYHZYxEQb86FKbkh0qmBoQ',
    'gBR_sFM_c02_d04_mBR4_ch07.mp4': '1M44yhUfULosJD0o-WIW3BJv2o2rpaM5v',
    'gBR_sFM_c02_d04_mBR5_ch06.mp4': '1iWUrrsJDyWcuW67-PPbUYbJQzwuvTjDu',
    'gBR_sFM_c02_d05_mBR1_ch08.mp4': '1uDolZaeV5isDtLSe3EmyN1EfDqmLlzW1',
    'gBR_sFM_c02_d05_mBR2_ch09.mp4': '1Kd11ERu8o1JLxHe-Sm1Bw5GPMTlBun2Z',
    'gBR_sFM_c05_d06_mBR4_ch18.mp4': '1biQjmwAweUXwGp08cGxLUbgIsMfqwwo7',
    'gBR_sFM_c06_d05_mBR5_ch14.mp4': '13da5xk_U3QWAgpIU8B2JHxk65BbYYkmt',
    'gBR_sFM_c07_d06_mBR4_ch20.mp4': '1A5zFxPORM5NKIR03ptVG_YJLRCHVg-z4',
    'gBR_sFM_c09_d05_mBR4_ch11.mp4': '1HmNPvtkw0KdvvmPNGbp6W5JnlmVIuREK',
    'gHO_sFM_c01_d19_mHO0_ch01.mp4': '1PGeNPqWDXTiYnHKfwo6Rwke3EpOFnMVf',
    'gHO_sFM_c01_d19_mHO1_ch02.mp4': '1EzneO4Z-XdRXmiep8jDayh7U3Gap1JTd',
    'gHO_sFM_c01_d19_mHO2_ch03.mp4': '1COYpUI0hwe8lgZ5RDCa4TMM9qQaIJQ6c',
    'gHO_sFM_c01_d19_mHO2_ch07.mp4': '16FF9se0u1rZsb_1OTjSZ1Ncbz0phXZy5',
    'gHO_sFM_c01_d19_mHO3_ch04.mp4': '10o602NDFs5CQ-WwlY938FKvqAFumnWlh',
    'gHO_sFM_c01_d19_mHO4_ch05.mp4': '16Te9L2HLo1BlXuYFQ8IQBLlEBJ7Ks4L9',
    'gHO_sFM_c01_d19_mHO5_ch06.mp4': '14_nQDb3SpOU2pm_Xu7ljOcA-YRc8Q4_z',
    'gHO_sFM_c01_d20_mHO0_ch08.mp4': '1wgGv_V0iiVzwVIHcRPauVSC8WwtpOu08',
    'gHO_sFM_c01_d20_mHO1_ch09.mp4': '1zwP7TAQRsor_OVw9V4MXbdJqo-zNw_ac',
    'gHO_sFM_c01_d20_mHO2_ch10.mp4': '1xkUbgf8nBESR4Ubqc_oapRY6rht08ztr',
    'gHO_sFM_c01_d20_mHO3_ch11.mp4': '1doeD4mhrXM-aRzGyYIM-uu3qzvehVHbe',
    'gHO_sFM_c01_d20_mHO3_ch14.mp4': '18bsEII0ysxj_XlvWXuxphWjXzH2KxCRm',
    'gHO_sFM_c01_d20_mHO4_ch12.mp4': '1KPA393nbWtjE_YErWfSFkfRR3XhS8LY5',
    'gHO_sFM_c01_d20_mHO5_ch13.mp4': '1SXxhVb2MIATqnU-lEwseqgx5DhXAAmV1',
    'gHO_sFM_c01_d21_mHO0_ch15.mp4': '1o5vuJ9DHEMrdvfRFckwN3r1RCf6PoYIQ',
    'gHO_sFM_c01_d21_mHO1_ch16.mp4': '1-w1NpOT531ulv6br8RrIonYlg2VZZMcu',
}


def download_files(output_dir='data/raw'):
    """Download all files individually from Google Drive"""
    os.makedirs(output_dir, exist_ok=True)
    
    total_files = len(FILE_IDS)
    successful = 0
    failed = 0
    
    logger.info(f"Starting download of {total_files} files...")
    logger.info(f"Output directory: {output_dir}")
    
    for idx, (filename, file_id) in enumerate(FILE_IDS.items(), 1):
        output_path = os.path.join(output_dir, filename)
        
        # Skip if already downloaded
        if os.path.exists(output_path):
            logger.info(f"[{idx}/{total_files}] ✓ Already exists: {filename}")
            successful += 1
            continue
        
        try:
            logger.info(f"[{idx}/{total_files}] Downloading {filename}...")
            url = f'https://drive.google.com/uc?id={file_id}'
            gdown.download(url, output_path, quiet=False)
            
            if os.path.exists(output_path):
                size_mb = os.path.getsize(output_path) / (1024 ** 2)
                logger.info(f"  ✓ Success ({size_mb:.1f} MB)")
                successful += 1
            else:
                logger.error(f"  ✗ Download failed - file not found")
                failed += 1
        
        except Exception as e:
            logger.error(f"  ✗ Error downloading {filename}: {e}")
            failed += 1
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Download Summary:")
    logger.info(f"  Total: {total_files} files")
    logger.info(f"  Successful: {successful}")
    logger.info(f"  Failed: {failed}")
    logger.info(f"  Output: {output_dir}")
    logger.info(f"{'='*60}")
    
    return successful, failed, total_files


if __name__ == '__main__':
    logger.info("Google Drive Individual File Downloader")
    logger.info("Bypassing 50-file folder limit by downloading each file")
    logger.info("")
    
    successful, failed, total = download_files()
    
    if failed > 0:
        logger.warning(f"\n⚠️  {failed} files failed. You may need to:")
        logger.warning("  1. Download manually from https://drive.google.com/drive/folders/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK")
        logger.warning("  2. Extract to: data/raw/")
        logger.warning("  3. Run: python prepare_data.py")
    else:
        logger.info("\n✓ All files downloaded successfully!")
        logger.info("Next run: python prepare_data.py")
