import argparse
import os
import cv2
import torch
import numpy as np
import rasterio
import rasterio.features
import segmentation_models_pytorch as smp
import geopandas as gpd
from shapely.geometry import shape

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_inference_with_gis_export(image_path, model_path=r"Unet\Unet-4\Unet-04.pth", output_dir=r"new_results", threshold=0.5):
    # 1. Setup Output Directory
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(image_path).split('.')[0]
    print(f"\nLoading U-Net weights from: {model_path} onto {DEVICE}")
    
    # Initialize model (Ensure this matches your training backbone e.g., efficientnet-b4)
    try:
        model = smp.Unet("efficientnet-b2", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Read Image and Extract Geospatial Metadata
    print(f"Reading geospatial image from: {image_path}")
    try:
        with rasterio.open(image_path) as src:
            img_arr = src.read()
            meta = src.meta.copy()  # Metadata profile for saving mask tiff
            transform = src.transform  # Spatial transform mapping pixel (x,y) -> CRS (X,Y)
            crs = src.crs  # Coordinate reference system (e.g., EPSG:4326)
            
            # Ensure it is 3-channel RGB
            if img_arr.shape[0] >= 3:
                img_arr = img_arr[:3, :, :]
            else:
                img_arr = np.repeat(img_arr, 3, axis=0)
                
            orig_img_rgb = np.transpose(img_arr, (1, 2, 0))
    except Exception as e:
        print(f"Error reading image with rasterio: {e}")
        return

    # 3. Preprocess for U-Net (Divisible by 32 padding)
    h, w = orig_img_rgb.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    
    padded_img = np.pad(orig_img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
    input_tensor = torch.from_numpy(padded_img / 255.0).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

    # 4. Run Prediction
    print("Running neural network prediction...")
    with torch.no_grad():
        pred = model(input_tensor)
        pred_sigmoid = torch.sigmoid(pred).squeeze().cpu().numpy()
        
    # Crop the padding back off to match the original image scale
    pred_cropped = pred_sigmoid[:h, :w]
    mask_binary = (pred_cropped > threshold).astype(np.uint8)

    # 5. --- GIS Vector Export Pipeline ---
    print("Vectorizing predictions for GIS serialization...")
    
    # Extract structural vector shapes directly out of the binary pixel matrix
    # rasterio.features.shapes natively converts groups of '1' pixels to polygons
    shape_generator = rasterio.features.shapes(
        mask_binary, 
        mask=(mask_binary == 1), 
        transform=transform
    )
    
    # Parse vector objects into shapely geometries
    polygons = []
    for geo_dict, value in shape_generator:
        polygons.append(shape(geo_dict))
        
    if len(polygons) > 0:
        # Construct a GeoDataFrame container with structural CRS tracking
        gdf = gpd.GeoDataFrame({'geometry': polygons}, crs=crs)
        
        # Format A: GeoJSON Serialization
        geojson_path = os.path.join(output_dir, f"{base_name}_predictions.geojson")
        gdf.to_file(geojson_path, driver='GeoJSON')
        print(f"Vector GeoJSON saved: {geojson_path}")
        
        # Format B: ESRI Shapefile Serialization
        shapefile_dir = os.path.join(output_dir, f"{base_name}_shapefile")
        gdf.to_file(shapefile_dir, driver='ESRI Shapefile')
        print(f"Vector Shapefile saved to folder: {shapefile_dir}")
    else:
        print("No turf features detected above the threshold. Skipping vector generation.")

    # Format C: Georeferenced TIF Polygon Mask
    meta.update({
        "count": 1,
        "dtype": "uint8",
        "nodata": 0,
        "compress": "lzw"
    })
    mask_tif_path = os.path.join(output_dir, f"{base_name}_mask.tif")
    with rasterio.open(mask_tif_path, "w", **meta) as dst:
        dst.write(mask_binary, 1)
    print(f"Georeferenced TIF mask saved: {mask_tif_path}")

    # 6. Generate and Save Visual Overlay (Standard JPEG)
    print("Generating diagnostic visual overlay...")
    overlay = orig_img_rgb.copy()
    overlay[mask_binary == 1] = [0, 255, 0] 
    blended = cv2.addWeighted(orig_img_rgb, 0.6, overlay, 0.4, 0)
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    overlay_path = os.path.join(output_dir, f"{base_name}_overlay.jpg")
    cv2.imwrite(overlay_path, blended_bgr)
    print(f"Visual preview overlay saved: {overlay_path}")


if __name__ == "__main__":
    # Setup Argument Parser
    parser = argparse.ArgumentParser(description="Ottermap U-Net GIS Inference Script")
    
    # Mutually exclusive group: user must provide EITHER --image OR --input_dir
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single input image (.tif, .jpg, .png)")
    group.add_argument("--input_dir", type=str, help="Path to a directory containing input images")
    
    # Optional parameters with default fallbacks
    parser.add_argument("--model", type=str, default=r"Unet\Unet-4\Unet-04.pth", help="Path to the trained U-Net weights")
    parser.add_argument("--output", type=str, default="results", help="Directory to save the GIS outputs")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for the mask (0.0 to 1.0)")
    
    args = parser.parse_args()
    
    # Execution Logic: Single Image
    if args.image:
        if os.path.exists(args.image):
            print(f"Starting single-file inference mode...")
            run_inference_with_gis_export(
                args.image, 
                model_path=args.model, 
                output_dir=args.output, 
                threshold=args.threshold
            )
        else:
            print(f"Error: Image file '{args.image}' not found.")
            
    # Execution Logic: Batch Directory
    elif args.input_dir:
        if os.path.exists(args.input_dir):
            print(f"Starting batch directory inference mode...")
            for file_name in os.listdir(args.input_dir):
                if file_name.lower().endswith(('.tif', '.tiff', '.png', '.jpg')):
                    img_path = os.path.join(args.input_dir, file_name)
                    run_inference_with_gis_export(
                        img_path, 
                        model_path=args.model, 
                        output_dir=args.output, 
                        threshold=args.threshold
                    )
            print(f"\nBatch processing complete. All outputs saved to: {args.output}/")
        else:
            print(f"Error: Directory '{args.input_dir}' not found.")