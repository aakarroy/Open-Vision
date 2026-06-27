import os
import rasterio
from rasterio.transform import from_bounds
from rasterio.features import rasterize
import geopandas as gpd
import numpy as np
import cv2
import albumentations as A

# --- Binary Configuration ---
# 0: Background, 1: Turf / Grass
PATCH_SIZE = (512, 512)
OVERLAP = 0.25 
OUTPUT_DIR = "raw_data"

transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
])

def prepare_data(image_path, geojson_path):
    os.makedirs(f"{OUTPUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/masks", exist_ok=True)

    ext = os.path.splitext(image_path)[1].lower()
    
    # 1. Load Imagery
    if ext in ['.tif', '.tiff']:
        with rasterio.open(image_path) as src:
            image = src.read()
            image = np.moveaxis(image, 0, -1)
            out_shape = (src.height, src.width)
    else:
        bgr_img = cv2.imread(image_path)
        image = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        out_shape = (image.shape[0], image.shape[1])

    # 2. Read Vector Annotations & Assign Class 1
    gdf = gpd.read_file(geojson_path)
    shapes = [(geom, 1) for geom in gdf['geometry']]

    # 3. Create the Custom Geographic-to-Pixel Transform Bridge
    minx, miny, maxx, maxy = gdf.total_bounds
    h, w = out_shape
    
    # This maps the real-world bounding box to the exact pixel dimensions of the image
    custom_transform = from_bounds(minx, miny, maxx, maxy, w, h)

    # 4. Burn the Mask
    mask = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=custom_transform,
        fill=0, 
        dtype=np.uint8
    )

    # 5. Tiling & Augmentation
    stride_y = int(PATCH_SIZE[0] * (1 - OVERLAP))
    stride_x = int(PATCH_SIZE[1] * (1 - OVERLAP))
    
    patch_idx = 0
    
    for y in range(0, h - PATCH_SIZE[0] + 1, stride_y):
        for x in range(0, w - PATCH_SIZE[1] + 1, stride_x):
            
            img_patch = image[y:y+PATCH_SIZE[0], x:x+PATCH_SIZE[1]]
            mask_patch = mask[y:y+PATCH_SIZE[0], x:x+PATCH_SIZE[1]]
            
            # Skip if 100% background
            if np.all(mask_patch == 0):
                continue
                
            augmented = transform(image=img_patch, mask=mask_patch)
            aug_img = augmented['image']
            aug_mask = augmented['mask']
            
            base_name = f"patch_{os.path.basename(image_path).split('.')[0]}_{patch_idx}"
            cv2.imwrite(f"{OUTPUT_DIR}/images/{base_name}.png", cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
            # Multiply mask by 255 so it is visible to the human eye when you inspect the files
            cv2.imwrite(f"{OUTPUT_DIR}/masks/{base_name}.png", aug_mask * 255) 
            
            patch_idx += 1
            
    print(f"Generated {patch_idx} valid patches from {image_path}")

for i,j in zip(os.listdir(r"aerial_imagery_pack\aerial_imagery_pack"),os.listdir(r"feature_layers\feature_layers\GeoJSON")):
    prepare_data(os.path.join("aerial_imagery_pack/aerial_imagery_pack",i), os.path.join("feature_layers/feature_layers/GeoJSON",j))