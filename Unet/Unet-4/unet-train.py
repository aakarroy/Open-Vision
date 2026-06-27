import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt

history = []
   
def plot_training_results(csv_path):
    df = pd.read_csv(csv_path)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Loss Trend
    axes[0].plot(df['epoch'], df['train_loss'], label='Train Loss')
    axes[0].plot(df['epoch'], df['val_loss'], label='Val Loss')
    axes[0].set_title('Loss vs. Epochs')
    axes[0].legend()
    
    # 2. IoU Trend
    axes[1].plot(df['epoch'], df['val_iou'], label='IoU', color='green')
    axes[1].set_title('Validation IoU')
    
    # 3. Precision/Recall Trend
    axes[2].plot(df['epoch'], df['val_precision'], label='Precision')
    axes[2].plot(df['epoch'], df['val_recall'], label='Recall')
    axes[2].set_title('Precision & Recall')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(r"Unet\Unet-4\training_summary.png")
    plt.show()

def calculate_segmentation_metrics(predictions, masks, threshold=0.5):
    """
    Calculates Precision, Recall, and IoU for binary semantic segmentation.
    """
    preds_binary = (torch.sigmoid(predictions) > threshold).float()
    masks_binary = masks.float()

    tp = (preds_binary * masks_binary).sum().item()
    fp = (preds_binary * (1.0 - masks_binary)).sum().item()
    fn = ((1.0 - preds_binary) * masks_binary).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)

    return precision, recall, iou

# Point this BASE_DIR to where your Unet-DataSet folder is located
BASE_DIR = r'Unet\Unet-DataSet' #Create your own dataset folder using data-prep.py

TRAIN_IMG_DIR = os.path.join(BASE_DIR, 'train', 'images')
TRAIN_MASK_DIR = os.path.join(BASE_DIR, 'train', 'masks')
VAL_IMG_DIR = os.path.join(BASE_DIR, 'val', 'images')
VAL_MASK_DIR = os.path.join(BASE_DIR, 'val', 'masks')

BATCH_SIZE = 8
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Custom Dataset Class (Updated for Directory Structure) ---
class TurfDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        # Dynamically grab all PNGs in the specified directory
        self.image_files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        # Load image and mask using the instance directories
        image = cv2.imread(os.path.join(self.images_dir, img_name))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(os.path.join(self.masks_dir, img_name), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype(np.float32) 

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        mask = mask.unsqueeze(0)
        return image, mask

# --- 2. Augmentations ---
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2()
])

valid_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# --- 3. Setup Data Loaders (Direct Directory Mapping) ---
train_dataset = TurfDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=train_transform)
val_dataset = TurfDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=valid_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 4. Initialize Model, Loss, and Optimizer ---
model = smp.Unet(
    encoder_name="efficientnet-b2",        
    encoder_weights="imagenet",     
    in_channels=3,                  
    classes=1                       
).to(DEVICE)

dice_loss = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
focal_loss = smp.losses.FocalLoss(smp.losses.BINARY_MODE)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

# --- 5. Training Loop ---
print(f"Starting U-Net Training on {DEVICE}...")
best_val_loss = float('inf')
patience = 20
counter = 0
best_val_iou = 0.0
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    
    # Training pass
    for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        predictions = model(images)
        loss = dice_loss(predictions, masks) + (0.5 * focal_loss(predictions, masks))
        
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        
    # Validation pass
    val_loss, val_iou, val_precision, val_recall = 0.0, 0.0, 0.0, 0.0
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Valid]"):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            predictions = model(images)
            loss = dice_loss(predictions, masks) + (0.5 * focal_loss(predictions, masks))
            val_loss += loss.item()
            batch_prec, batch_rec, batch_iou = calculate_segmentation_metrics(predictions, masks)
            val_precision += batch_prec
            val_recall += batch_rec
            val_iou += batch_iou
            
    # Calculate averages for the epoch
    avg_val_loss = val_loss / len(val_loader)
    avg_iou = val_iou / len(val_loader)
    avg_prec = val_precision / len(val_loader)
    avg_rec = val_recall / len(val_loader)      
    avg_train_loss = train_loss / len(train_loader)
    scheduler.step()

    epoch_data = {
        'epoch': epoch + 1,
        'train_loss': avg_train_loss,
        'val_loss': avg_val_loss,
        'val_iou': avg_iou,
        'val_precision': avg_prec,
        'val_recall': avg_rec
    }
    history.append(epoch_data)

    # Save to CSV every epoch
    df = pd.DataFrame(history)
    df.to_csv(r"Unet\Unet-4\results.csv", index=False)

    print(f"Epoch {epoch+1} Results:")
    print(f"Loss: {avg_val_loss:.4f} | IoU: {avg_iou:.4f} | Precision: {avg_prec:.4f} | Recall: {avg_rec:.4f}")
    print(f"Train Dice Loss: {avg_train_loss:.4f} | Val Dice Loss: {avg_val_loss:.4f}")
    
    # Save the best model
    if avg_iou > best_val_iou:
        best_val_iou = avg_iou
        counter = 0
        torch.save(model.state_dict(), r"Unet\Unet-4\Unet-04.pth")
        print(f"New best model saved. (IoU: {best_val_iou:.4f})")
    else:  
        counter += 1
        print(f"No IoU improvement for {counter} epoch(s).")
        
    if counter >= patience:
        print(f"Early stopping triggered after {epoch+1} epochs.")
        break 

print("U-Net Training Complete.")
plot_training_results(r"Unet\Unet-4\results.csv")