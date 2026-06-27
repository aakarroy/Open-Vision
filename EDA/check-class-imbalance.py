import os
import cv2
import numpy as np
from tqdm import tqdm

MASKS_DIR = r'raw_data\masks'

def check_class_imbalance(masks_dir):
    print(f"Scanning masks in: {masks_dir}")
    
    mask_files = [f for f in os.listdir(masks_dir) if f.endswith(('.png', '.tif', '.jpg'))]
    
    if not mask_files:
        print("No mask files found in the directory!")
        return

    total_background_pixels = 0
    total_turf_pixels = 0
    total_images_with_no_turf = 0
    
    # Iterate through all masks with a progress bar
    for file_name in tqdm(mask_files, desc="Analyzing Pixels"):
        file_path = os.path.join(masks_dir, file_name)
        
        # Read the mask in grayscale
        mask = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            continue
            
        # Count pixels
        # Background is 0. Turf is anything > 0 (handles both 1 and 255 formats)
        bg_pixels = np.sum(mask == 0)
        turf_pixels = np.sum(mask > 0)
        
        total_background_pixels += bg_pixels
        total_turf_pixels += turf_pixels
        
        # Track completely empty patches
        if turf_pixels == 0:
            total_images_with_no_turf += 1

    # --- Analytics & Reporting ---
    total_pixels = total_background_pixels + total_turf_pixels
    
    if total_pixels == 0:
        print("Error: Total pixel count is zero.")
        return

    turf_percentage = (total_turf_pixels / total_pixels) * 100
    bg_percentage = (total_background_pixels / total_pixels) * 100
    
    print("\n" + "="*40)
    print("DATASET IMBALANCE REPORT")
    print("="*40)
    print(f"Total Patches Scanned  : {len(mask_files)}")
    print(f"Patches with ZERO Turf : {total_images_with_no_turf} ({(total_images_with_no_turf/len(mask_files))*100:.1f}%)")
    print("-" * 40)
    print(f"Total Background Pixels: {total_background_pixels:,}")
    print(f"Total Turf Pixels      : {total_turf_pixels:,}")
    print("-" * 40)
    print(f"Background Ratio       : {bg_percentage:.2f}%")
    print(f"Turf Ratio             : {turf_percentage:.2f}%")
    print("="*40)
    
    # Simple diagnostic message
    if turf_percentage < 10:
        print("SEVERE IMBALANCE DETECTED: Turf represents less than 10% of your data.")
        print("Recommendation: Use aggressive loss weighting or oversample turf patches.")
    elif turf_percentage < 25:
        print("MODERATE IMBALANCE: Turf represents a small portion of your data.")
        print("Recommendation: Monitor False Negatives closely.")
    else:
        print("BALANCED: Your dataset has a healthy representation of both classes.")

# Run the analyzer
check_class_imbalance(MASKS_DIR)