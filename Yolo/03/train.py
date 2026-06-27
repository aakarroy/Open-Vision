from ultralytics import YOLO

def main():
    # Loading the Medium model - excellent balance of speed and accuracy
    model = YOLO(r'Yolo\02\results\weights\best.pt')

    print("[INFO] Starting Optimized YOLOv8 Segmentation Training...")
    results = model.train(
        data='/kaggle/working/ottermap_kaggle.yaml',
        epochs=100,                  
        imgsz=512,                  # INCREASED: 640 catches finer grass edges than 512
        batch=8,                    # Keep at 8. Drop to 4 if Kaggle throws a CUDA Out of Memory error
        patience=20,                # INCREASED: Give the model more time to recover from plateaus
        save=True,                  
        
        # --- MASK & OPTIMIZATION TWEAKS ---
        retina_masks=True,          # CRITICAL: Renders high-res masks instead of downsampling them. Massive mAP boost for edges.
        optimizer='AdamW',          # AdamW handles weight decay better for fine-tuning segmentation tasks.
        cos_lr=True,                # Uses a cosine curve to smoothly lower learning rate, preventing overfitting.
        lr0=0.0001,                 # Slightly lower initial learning rate for stable transfer learning.
        
        # --- AERIAL-SPECIFIC AUGMENTATIONS ---
        degrees=90.0,               # Aerial images are rotation-invariant. Grass looks like grass upside down.
        fliplr=0.5,                 # 50% chance to flip horizontally.
        flipud=0.5,                 # 50% chance to flip vertically (Valid ONLY for top-down satellite/aerial views).
        mosaic=1.0,                 # 100% chance to stitch 4 images together. Forces model to learn different scales.
        mixup=0.1                   # 10% mixup blends images slightly, acting as regularization against noise.
    )

    print("[INFO] Training complete. Best weights saved in Otter_Internship/Turf_01/weights/best.pt")

if __name__ == '__main__':
    main()