import os
import cv2
import shutil
import numpy as np
from sklearn.model_selection import train_test_split

# --- Configuration ---
INPUT_IMAGES = r"dataset_patches\images"
INPUT_MASKS = r"dataset_patches\masks"
OUTPUT_DIR = r"data"

# YOLO requires 0-indexed classes. Turf will be Class 0.
CLASS_ID = 0 

def setup_yolo_dirs():
    for split in ['train', 'val']:
        os.makedirs(f"{OUTPUT_DIR}/images/{split}", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/labels/{split}", exist_ok=True)

def mask_to_yolo_polygons(mask_path, txt_path):
    # Read mask as grayscale
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    h, w = mask.shape
    
    # Extract contours (polygons) from the mask
    # Since we saved masks as 0 and 255 (or 1 depending on Phase 1), we threshold > 0
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    with open(txt_path, 'w') as f:
        for cnt in contours:
            # Filter out tiny noise polygons
            if cv2.contourArea(cnt) > 50: 
                # YOLO format: normalized x, y
                poly_coords = []
                for point in cnt:
                    x, y = point[0]
                    poly_coords.append(f"{x/w:.6f} {y/h:.6f}")
                
                # Write: class_id x1 y1 x2 y2...
                if poly_coords:
                    f.write(f"{CLASS_ID} {' '.join(poly_coords)}\n")

# 1. Setup Directories
setup_yolo_dirs()

# 2. Get files and Split 80/20
all_images = [f for f in os.listdir(INPUT_IMAGES) if f.endswith('.png')]
train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)

print(f"Splitting data: {len(train_imgs)} Train | {len(val_imgs)} Val")

# 3. Process and Move
def process_split(img_list, split_name):
    for img_name in img_list:
        base_name = img_name.replace('.png', '')
        
        src_img = os.path.join(INPUT_IMAGES, img_name)
        src_mask = os.path.join(INPUT_MASKS, img_name)
        
        dst_img = os.path.join(OUTPUT_DIR, "images", split_name, img_name)
        dst_label = os.path.join(OUTPUT_DIR, "labels", split_name, base_name + '.txt')
        
        # Copy image
        shutil.copy(src_img, dst_img)
        # Convert mask to polygons
        mask_to_yolo_polygons(src_mask, dst_label)

process_split(train_imgs, 'train')
process_split(val_imgs, 'val')

print("YOLO dataset preparation complete.")