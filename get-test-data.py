import os
import math
import cv2
import numpy as np
import requests

# --- Configuration ---
OUTPUT_DIR = 'test_data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# List of target center-points (Latitude, Longitude)
target_locations = [
    (41.8383, -88.0163),  # Suburban Chicago, IL
    (33.0031, -96.7329),  # Plano, Texas
    (28.4173, -81.4721),  # Orlando, Florida
    (33.5021, -82.0226),  # Augusta National Golf Club, GA (Ultra-manicured)
    (38.8895, -77.0353),  # National Mall, Washington D.C. (Sharp geometric turf)
    (33.6402, -111.9102), # TPC Scottsdale, AZ (High contrast desert turf)
    (28.9255, -81.9767),  # The Villages, FL (Dense golf/suburban community)
]

ZOOM_LEVEL = 18 
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

def deg2num(lat_deg, lon_deg, zoom):
    """Calculates the baseline X, Y tile index for a given coordinate."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile

def download_tile_as_array(x, y, zoom):
    """Fetches a single tile and decodes it directly into an OpenCV image matrix."""
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
    response = requests.get(url, headers=HEADERS)
    
    if response.status_code == 200:
        # Convert raw binary payload into a numpy array for OpenCV decoding
        tile_arr = np.asarray(bytearray(response.content), dtype=np.uint8)
        img = cv2.imdecode(tile_arr, cv2.IMREAD_COLOR)
        return img
    else:
        print(f"Failed to fetch tile X:{x}, Y:{y} (Status: {response.status_code})")
        return None

print("Starting 2x2 tile stitching pipeline to generate 512x512 patches...")

for i, (lat, lon) in enumerate(target_locations):
    # Get base top-left tile coordinates
    base_x, base_y = deg2num(lat, lon, ZOOM_LEVEL)
    print(f"\nProcessing Location {i+1}: Lat {lat}, Lon {lon} -> Base Tile({base_x}, {base_y})")
    
    # Download the 2x2 grid components
    top_left  = download_tile_as_array(base_x,     base_y,     ZOOM_LEVEL)
    top_right = download_tile_as_array(base_x + 1, base_y,     ZOOM_LEVEL)
    bottom_left  = download_tile_as_array(base_x,     base_y + 1, ZOOM_LEVEL)
    bottom_right = download_tile_as_array(base_x + 1, base_y + 1, ZOOM_LEVEL)
    
    # Ensure all segments downloaded perfectly before attempting construction
    if any(tile is None for tile in [top_left, top_right, bottom_left, bottom_right]):
        print(f"Aborting location {i+1} due to missing image tiles.")
        continue
        
    # Stitch horizontally first
    top_row = np.hstack((top_left, top_right))        # Combines into a 256x512 matrix
    bottom_row = np.hstack((bottom_left, bottom_right)) # Combines into a 256x512 matrix
    
    # Stitch vertically to finish the patch
    stitched_patch = np.vstack((top_row, bottom_row)) # Combines into a 512x512 matrix
    
    # Save final assembled patch
    file_path = os.path.join(OUTPUT_DIR, f"stitched_patch_{i}_lat{lat}_lon{lon}.jpg")
    cv2.imwrite(file_path, stitched_patch)
    print(f"Successfully written 512x512 asset: {file_path}")

print("\nAll patches successfully created and saved.")