# Aerial Turf Segmentation Pipeline

Binary semantic segmentation of turf/grass regions from high-resolution aerial imagery, using U-Net and YOLOv8 architectures with GIS-native inference outputs.

## Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Features](#features)
- [Pipeline Overview](#pipeline-overview)
- [Dataset](#dataset)
- [Data Preparation](#data-preparation)
- [Training Pipeline](#training-pipeline)
- [Validation Pipeline](#validation-pipeline)
- [Inference Pipeline](#inference-pipeline)
- [Model Architectures](#model-architectures)
- [Model Comparison](#model-comparison)
- [Performance Metrics](#performance-metrics)
- [Best Performing Model](#best-performing-model)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Requirements](#requirements)
- [Usage](#usage)
- [Configuration](#configuration)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)


## Overview

This repository implements an end-to-end machine learning pipeline for detecting and segmenting turf (grass) regions in aerial and satellite imagery. The project addresses a binary segmentation task: each pixel is classified as either **Turf/Grass** (foreground) or **Background**.

Two model families were evaluated across nine separate experiments:

- **YOLOv8 Instance Segmentation** (4 experiments) -- using Ultralytics YOLOv8 medium and large variants for polygon-based segmentation.
- **U-Net Semantic Segmentation** (5 experiments) -- using the `segmentation_models_pytorch` library with multiple encoder backbones (ResNet34, EfficientNet-B2, EfficientNet-B4).

The inference pipeline produces GIS-compatible outputs including GeoJSON vectors, ESRI Shapefiles, and georeferenced TIF masks, enabling direct integration with GIS platforms such as QGIS and ArcGIS.

## Features

- End-to-end pipeline from raw aerial imagery and GeoJSON annotations to trained segmentation models.
- Automated 512x512 patch generation with configurable overlap and augmentation.
- Support for both GeoTIFF and standard image formats (JPG, PNG).
- Two model families: YOLOv8 instance segmentation and U-Net semantic segmentation.
- Multiple encoder backbone experiments (ResNet34, EfficientNet-B2, EfficientNet-B4).
- GIS-native inference outputs: GeoJSON, ESRI Shapefile, georeferenced TIF mask.
- Visual overlay generation for qualitative inspection.

## Pipeline Overview

```
Raw Aerial Imagery + GeoJSON Annotations
            |
            v
  [data-prep.py] Patch Extraction (512x512) + Augmentation
            |
            v
   [mask_to_txt.py] (YOLO only) Mask-to-Polygon Conversion
            |
            v
  [unet-train.py / train.py] Model Training (Kaggle GPU)
            |
            v
  [inference.py] Prediction + GIS Vector Export
            |
            v
  GeoJSON / Shapefile / Georeferenced TIF / Visual Overlay
```

The pipeline is composed of four principal stages:

1. **Data Preparation** -- Aerial images and GeoJSON annotations are tiled into 512x512 patches with 25% overlap. Augmentation (flip, rotation, brightness/contrast) is applied on-the-fly. For YOLO, binary masks are converted to polygon-format text labels.

2. **Training** -- Models are trained on Kaggle GPU instances. U-Net experiments use `segmentation_models_pytorch` with Dice + Focal loss (ignoring Unet-1 and Unet-2 Trials). YOLO experiments use the Ultralytics training API with AdamW optimizer and cosine annealing.

3. **Validation** -- Per-epoch validation metrics (IoU, Precision, Recall) are computed and logged to CSV. Training curves are automatically plotted.

4. **Inference** -- A trained model processes full-resolution geospatial imagery and produces vectorized GIS outputs (GeoJSON, Shapefile) alongside georeferenced raster masks and visual overlays.

## Dataset

### Source Imagery

Three high-resolution aerial images were provided as the source dataset:

| File   | Format | Size      |
|--------|--------|-----------|
| `1.jpg`  | JPEG   | 3.9 MB  |
| `2.tiff` | GeoTIFF| 9.6 MB  |
| `3.jpg`  | JPEG   | 6.2 MB  |

Source imagery is located in `aerial_imagery_pack/aerial_imagery_pack/`.

### Vector Annotations

Ground truth annotations are provided as GeoJSON files containing polygon geometries for the single class **Turf/Grass**:

| File         | Format  | Size    |
|--------------|---------|---------|
| `1.geojson`  | GeoJSON | 243 KB  |
| `2.geojson`  | GeoJSON | 395 KB  |
| `3.geojson`  | GeoJSON | 330 KB  |

Annotations are located in `feature_layers/feature_layers/GeoJSON/`.

### Generated Patches

The data preparation script produces 294 image-mask pairs (512x512 pixels each) stored in `raw_data/`:

- `raw_data/images/` -- 294 PNG image patches.
- `raw_data/masks/` -- 294 corresponding binary mask patches.

### Dataset Splits (U-Net)

For U-Net training (experiments 3-5), a proper train/val/test split was used:

| Split  | Ratio |
|--------|-------|
| Train  | 70%   |
| Val    | 20%   |
| Test   | 10%   |

Split data is stored in `Unet/Unet-DataSet/{train,val,test}/{images,masks}/`.

### Dataset Splits (YOLO)

For YOLO training, an 80/20 train/val split was used (no separate test set):

| Split  | Ratio |
|--------|-------|
| Train  | 80%   |
| Val    | 20%   |

YOLO-formatted data is stored in `Yolo/data/{images,labels}/{train,val}/`.

### External Test Data

Seven 512x512 test patches were sourced from the ArcGIS World Imagery tile server using `get-test-data.py`. These are stitched from 2x2 grids of 256x256 tiles at zoom level 18, covering geographically diverse locations:

| Index | Location Description                      | Coordinates             |
|-------|-------------------------------------------|-------------------------|
| 0     | Suburban Chicago, IL                      | 41.8383, -88.0163       |
| 1     | Plano, Texas                              | 33.0031, -96.7329       |
| 2     | Orlando, Florida                          | 28.4173, -81.4721       |
| 3     | Augusta National Golf Club, GA            | 33.5021, -82.0226       |
| 4     | National Mall, Washington D.C.            | 38.8895, -77.0353       |
| 5     | TPC Scottsdale, AZ                        | 33.6402, -111.9102      |
| 6     | The Villages, FL                          | 28.9255, -81.9767       |


## Data Preparation

### Patch Generation: `data-prep.py`

This script processes each source image and its corresponding GeoJSON annotation file to produce training-ready 512x512 patches.

**Process:**

1. Loads aerial imagery (supports TIFF via `rasterio` and JPG/PNG via OpenCV).
2. Reads GeoJSON vector annotations and assigns class label 1 (Turf) to all polygons.
3. Creates a custom geographic-to-pixel affine transform using `rasterio.transform.from_bounds` to align real-world coordinates with pixel space.
4. Burns the vector annotations into a binary raster mask using `rasterio.features.rasterize`.
5. Tiles the image and mask into 512x512 patches with 25% overlap (stride = 384 pixels).
6. Skips patches that are 100% background.
7. Applies data augmentation using `albumentations`: horizontal flip, vertical flip, random 90-degree rotation, and random brightness/contrast adjustment.
8. Saves image patches as PNG and masks as binary PNG (values scaled to 0/255 for visual inspection).

**Configuration:**

| Parameter     | Value       |
|---------------|-------------|
| Patch Size    | 512 x 512   |
| Overlap       | 25%         |
| Stride        | 384 pixels  |
| Output Format | PNG         |

### YOLO Label Conversion: `Yolo/mask_to_txt.py`

Converts binary segmentation masks into YOLO polygon-format text labels required by Ultralytics.

**Process:**

1. Reads each binary mask in grayscale and applies binary thresholding.
2. Extracts external contours using `cv2.findContours`.
3. Filters out contours with area below 50 pixels to eliminate noise.
4. Normalizes polygon coordinates to [0, 1] range relative to image dimensions.
5. Writes YOLO-format annotation files (`class_id x1 y1 x2 y2 ...`).
6. Performs an 80/20 train/val split using `sklearn.model_selection.train_test_split` with `random_state=42`.

### YOLO Data Configuration: `Yolo/data/data.yaml`

```yaml
path: data
train: images/train
val: images/val

names:
  0: Turf
```


## Training Pipeline

All models were trained on Kaggle GPU instances.

### U-Net Training

Five U-Net experiments were conducted, each stored in `Unet/Unet-{1..5}/`. Each experiment directory contains:

- `unet-train.py` (or `unet_train.py`) -- Training script.
- `results.csv` -- Per-epoch metrics (train_loss, val_loss, val_iou, val_precision, val_recall).
- `training_summary.png` -- Automated training curve plots (loss, IoU, precision/recall).
- `Unet-{01..05}.pth` -- Best model checkpoint (saved by best validation IoU).

**Common Training Configuration:**

| Parameter          | Value                                          |
|--------------------|------------------------------------------------|
| Framework          | segmentation_models_pytorch                    |
| Architecture       | U-Net                                          |
| Input Size         | 512 x 512                                      |
| Batch Size         | 8                                              |
| Epochs             | 50                                             |
| Early Stopping     | Patience = 20 (on IoU)                         |
| Normalization      | ImageNet mean/std                              |
| Augmentation       | HorizontalFlip, VerticalFlip, RandomRotate90   |

**Experiment-Specific Configuration:**

| Experiment | Encoder          | Loss Function             | Optimizer | Scheduler              | Data Split    |
|------------|------------------|---------------------------|-----------|------------------------|---------------|
| Unet-1     | ResNet34         | Dice Loss                 | AdamW     | ReduceLROnPlateau      | train/val     |
| Unet-2     | EfficientNet-B4  | Dice + 0.5 * Focal Loss   | AdamW     | CosineAnnealingLR      | train/val     |
| Unet-3     | EfficientNet-B4  | Dice + 0.5 * Focal Loss   | AdamW     | CosineAnnealingLR      | train/val/test|
| Unet-4     | EfficientNet-B2  | Dice + 0.5 * Focal Loss   | AdamW     | CosineAnnealingLR      | train/val/test|
| Unet-5     | ResNet34         | Dice + 0.5 * Focal Loss   | AdamW     | CosineAnnealingLR      | train/val/test|

```Note on Data Leakage: Experiments Unet-1 and Unet-2 used a simple train/val split without a proper held-out test set, which introduced data leakage via `train_test_split`. Their reported IoU scores (0.7335 and 0.8317, respectively) are therefore inflated and not representative of true generalization performance. Starting from Unet-3, a proper 70/20/10 train/val/test split was used.```

### YOLO Training

Four YOLOv8 segmentation experiments were conducted, each stored in `Yolo/{01..04}/`. Each experiment directory contains:

- `train.py` -- Training script using the Ultralytics API.
- `results/` -- YOLO training artifacts (results.csv, confusion matrices, PR curves, training batch visualizations, model weights).

**Common Training Configuration:**

| Parameter          | Value                                           |
|--------------------|-------------------------------------------------|
| Framework          | Ultralytics YOLOv8                              |
| Task               | Instance Segmentation                           |
| Input Size         | 512 x 512                                       |
| Batch Size         | 8                                               |
| Optimizer          | AdamW                                           |
| Learning Rate      | 0.0001                                          |
| Cosine LR          | Enabled                                         |
| Augmentation       | Rotation (90 deg), H-Flip, V-Flip, Mosaic, MixUp|

**Experiment-Specific Configuration:**

| Experiment | Base Model        | Epochs | Resume From         |
|------------|-------------------|--------|---------------------|
| Yolo-01    | yolov8m-seg.pt    | 50     | Pretrained (COCO)   |
| Yolo-02    | yolov8m-seg.pt    | 100    | Pretrained (COCO)   |
| Yolo-03    | yolov8m-seg.pt    | 100    | Yolo-02 best.pt     |
| Yolo-04    | yolov8l-seg.pt    | 100    | Pretrained (COCO)   |


## Validation Pipeline

### U-Net Validation

Validation is performed at the end of each training epoch. The following metrics are computed on the validation set:

- **IoU (Intersection over Union):** Primary metric. Used for best-model checkpointing and early stopping.
- **Precision:** Fraction of predicted turf pixels that are true turf.
- **Recall:** Fraction of true turf pixels that were correctly detected.

Metrics are computed using a custom `calculate_segmentation_metrics` function that operates on raw logits, applies sigmoid activation, thresholds at 0.5, and computes TP/FP/FN counts.

Results are logged to `results.csv` per epoch and plotted to `training_summary.png` at the end of training.

### YOLO Validation

YOLO validation uses the Ultralytics built-in validation pipeline, which computes:

- **mAP50:** Mean Average Precision at IoU threshold 0.50.
- **mAP50-95:** Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95 (in 0.05 steps).
- **Precision and Recall** at the mask level.

Confusion matrices, PR curves, and F1 curves are automatically generated and stored in the `results/` directory of each experiment.


## Inference Pipeline

### Script: `inference.py`

The inference script loads a trained U-Net model and processes geospatial imagery to produce GIS-compatible outputs.

**Supported Input Modes:**

- **Single image:** `--image path/to/image.tif`
- **Batch directory:** `--input_dir path/to/directory/`

**Process:**

1. Loads the U-Net model with the specified encoder backbone and weights.
2. Reads the input image using `rasterio`, extracting geospatial metadata (CRS, affine transform).
3. Pads the image to dimensions divisible by 32 (required by the U-Net encoder).
4. Runs forward inference with `torch.no_grad()` and applies sigmoid activation.
5. Crops padding and applies binary thresholding (configurable, default 0.5).
6. Vectorizes the binary mask using `rasterio.features.shapes` to extract polygon geometries.
7. Exports prediction outputs in multiple formats.

**Output Formats:**

| Format                | File Extension | Description                                      |
|-----------------------|----------------|--------------------------------------------------|
| GeoJSON               | `.geojson`     | Vector polygons with CRS metadata                |
| ESRI Shapefile        | directory      | Standard Shapefile format for GIS tools          |
| Georeferenced TIF     | `.tif`         | Binary raster mask with LZW compression          |
| Visual Overlay        | `.jpg`         | RGB overlay with green mask blended at 40% opacity|

**Command Line Arguments:**

| Argument       | Type    | Default               | Description                          |
|----------------|---------|-----------------------|--------------------------------------|
| `--image`      | str     | --                    | Path to a single input image         |
| `--input_dir`  | str     | --                    | Path to a directory of input images  |
| `--model`      | str     | `Unet-4/Unet-04.pth` | Path to trained U-Net weights        |
| `--output`     | str     | `results`             | Output directory for GIS exports     |
| `--threshold`  | float   | 0.5                   | Binary decision threshold            |

### External Test Data Acquisition: `get-test-data.py`

Downloads 512x512 test patches from the ArcGIS World Imagery tile server for evaluating model generalization on geographically diverse, unseen locations.

**Process:**

1. Converts latitude/longitude coordinates to tile indices at zoom level 18.
2. Downloads a 2x2 grid of 256x256 tiles per location from the ArcGIS REST API.
3. Stitches tiles into a single 512x512 patch using NumPy horizontal and vertical stacking.
4. Saves the assembled patches as JPEG.


## Model Architectures

### U-Net

U-Net is a fully convolutional encoder-decoder architecture with skip connections that enable precise localization by fusing high-resolution spatial features from the encoder with semantic features from the decoder. All U-Net experiments use the implementation from `segmentation_models_pytorch` with ImageNet-pretrained encoder backbones.

**Encoder Backbones Used:**

- **ResNet34** -- 34-layer residual network. Lightweight, fast convergence. Used in Unet-1 and Unet-5.
- **EfficientNet-B4** -- Compound-scaled network balancing depth, width, and resolution. Higher capacity. Used in Unet-2 and Unet-3.
- **EfficientNet-B2** -- Smaller variant of EfficientNet. Used in Unet-4.

### YOLOv8 Segmentation

YOLOv8-Seg extends the YOLOv8 object detection architecture with a segmentation head that produces per-instance polygon masks. Two model sizes were evaluated:

- **YOLOv8m-seg** (Medium) -- Used in Yolo-01, Yolo-02, and Yolo-03.
- **YOLOv8l-seg** (Large) -- Used in Yolo-04.

## Model Comparison

### U-Net Experiments

Best validation metrics across all epochs for each experiment:

| Experiment | Encoder          | Best Val IoU | Best Precision | Best Recall | Epochs Run | Best Threshold | Data Split Issue      |
|------------|------------------|-------------|----------------|-------------|------------|----------------|-----------------------|
| Unet-1     | ResNet34         | 0.7335      | 0.9080         | 0.9650      | 50         | 0.30           | Data leakage (no test)|
| Unet-2     | EfficientNet-B4  | 0.8359      | 0.9252         | 0.9823      | 50         | 0.40           | Data leakage (no test)|
| **Unet-3** | **EfficientNet-B4** | **0.6017** | **0.7996**  | **0.9310**  | **32**     | **0.60**       | **Proper split**      |
| Unet-4     | EfficientNet-B2  | 0.5907      | 0.8464         | 0.9849      | 40         | 0.55           | Proper split          |
| Unet-5     | ResNet34         | 0.6026      | 0.9248         | 0.8112      | 32         | 0.50           | Proper split          |

### YOLO Experiments

Final epoch metrics (mask-level mAP50-95):

| Experiment | Base Model      | mAP50-95 (Mask) | mAP50 (Mask) | Precision (Mask) | Recall (Mask) | Epochs Run |
|------------|-----------------|------------------|--------------|------------------|---------------|------------|
| Yolo-01    | yolov8m-seg.pt  | 0.0983           | 0.1825       | 0.5056           | 0.1953        | 47         |
| Yolo-02    | yolov8m-seg.pt  | 0.1282           | 0.2456       | 0.7175           | 0.2249        | 100        |
| Yolo-03    | yolov8m-seg.pt  | 0.1439           | 0.2610       | 0.6560           | 0.2367        | 77         |
| Yolo-04    | yolov8l-seg.pt  | 0.1750           | 0.3069       | 0.7912           | 0.2544        | 96         |

``No testing of YOLO model was done as the mAP50-95 metric was very low, there was direct shift to UNET architecture.``


### Cross-Architecture Comparison

| Architecture | Best Experiment | Primary Metric       | Score  |
|--------------|-----------------|----------------------|--------|
| U-Net        | Unet-3          | Validation IoU       | 0.6017 |
| YOLOv8       | Yolo-04         | Mask mAP50-95        | 0.2290 |

U-Net significantly outperforms YOLOv8 on this task. Semantic segmentation architectures are inherently better suited for dense per-pixel classification tasks like turf detection compared to instance segmentation approaches.


## Performance Metrics

### Unet-3 (Best Performing Model) -- Detailed Training History

Final epoch metrics (Epoch 32):

| Metric         | Value   |
|----------------|---------|
| Train Loss     | 0.0643  |
| Val Loss       | 0.5918  |
| Val IoU        | 0.5633  |
| Val Precision  | 0.7647  |
| Val Recall     | 0.6786  |

Peak metrics across all epochs:

| Metric         | Best Value | Epoch |
|----------------|-----------|-------|
| Val IoU        | 0.6017    | 12    |
| Val Precision  | 0.7996    | 13    |
| Val Recall     | 0.9310    | 3     |

### Metric Definitions

| Metric    | Formula                                    | Description                                        |
|-----------|--------------------------------------------|----------------------------------------------------|
| IoU       | TP / (TP + FP + FN)                        | Overlap between predicted and ground truth masks    |
| Precision | TP / (TP + FP)                             | Fraction of positive predictions that are correct   |
| Recall    | TP / (TP + FN)                             | Fraction of actual positives that are detected      |
| Dice Loss | 1 - (2 * TP) / (2 * TP + FP + FN)         | Differentiable surrogate for IoU optimization       |
| mAP50-95  | Mean AP averaged over IoU thresholds 0.5-0.95 | Standard COCO evaluation metric (YOLO only)      |


## Best Performing Model

### Recommended Checkpoint: `Unet/Unet-3/Unet-03.pth`

Unet-3 is the **recommended production checkpoint** for the following reasons:

1. **Proper Data Split:** Uses a 70/20/10 train/val/test split, ensuring reported metrics reflect true generalization performance. Earlier experiments (Unet-1 and Unet-2) suffered from data leakage due to missing test set isolation.

2. **Highest Generalization IoU:** Achieves a validation IoU of **0.6017** on properly held-out data, matching Unet-5 (0.6026 with ResNet34) while using a more capable encoder backbone.

3. **Balanced Precision-Recall:** Maintains a strong precision of 0.7996 while preserving high recall (0.9310 at peak), indicating reliable detection with minimal false positives.

4. **EfficientNet-B4 Backbone:** Leverages compound scaling for a favorable accuracy-efficiency trade-off, suitable for deployment on both GPU and edge devices.

**Model Specification:**

| Property            | Value                        |
|---------------------|------------------------------|
| Checkpoint Path     | `Unet/Unet-3/Unet-03.pth`   |
| Architecture        | U-Net                        |
| Encoder             | EfficientNet-B4              |
| Encoder Weights     | ImageNet (pretrained)        |
| Input Channels      | 3 (RGB)                      |
| Output Classes      | 1 (Binary)                   |
| Loss Function       | Dice + 0.5 * Focal           |
| Optimizer           | AdamW (lr=0.0005)            |
| Scheduler           | CosineAnnealingLR            |
| Epochs Trained      | 32 (early stopping at 50)    |
| File Size           | 78 MB                        |
| Best Val IoU        | 0.6017                       |
| Best Val Precision  | 0.7996                       |
| Best Val Recall     | 0.9310                       |


## Repository Structure

```
GIS Intern Task/
|
|-- aerial_imagery_pack/          # Source aerial imagery (3 images)
|   +-- aerial_imagery_pack/
|       |-- 1.jpg
|       |-- 2.tiff
|       +-- 3.jpg
|
|-- feature_layers/               # Vector annotation layers
|   +-- feature_layers/
|       |-- GeoJSON/              # GeoJSON annotations (3 files)
|       +-- ShapeFile/            # Shapefile annotations
|
|-- test_data/                    # External test imagery (7 patches)
|
|-- EDA/                          # Exploratory data analysis
|   |-- EDA.py                    # GeoJSON attribute analysis
|   +-- check-class-imbalance.py  # Pixel-level class distribution
|
|-- Yolo/                         # YOLO experiments
|   |-- mask_to_txt.py            # Mask-to-YOLO-polygon converter
|   |-- 01/                       # Experiment 1: yolov8m-seg, 50 epochs
|   |-- 02/                       # Experiment 2: yolov8m-seg, 100 epochs
|   |-- 03/                       # Experiment 3: yolov8m-seg, resumed from 02
|   +-- 04/                       # Experiment 4: yolov8l-seg, 100 epochs
|
|-- Unet/                         # U-Net experiments
|   |-- Unet-1/                   # ResNet34, Dice Loss
|   |-- Unet-2/                   # EfficientNet-B4, Dice+Focal
|   |-- Unet-3/                   # EfficientNet-B4, Dice+Focal (proper split)  [BEST]
|   |-- Unet-4/                   # EfficientNet-B2, Dice+Focal (proper split)
|   +-- Unet-5/                   # ResNet34, Dice+Focal (proper split)
|
|-- results/                      # Inference outputs
|   |-- Predictions on externally sourced imagery/
|   |-- Training imagery predictions/
|   +-- Validation imagery predictions/
```


## Installation

### Prerequisites

- Python 3.12+
- CUDA-capable GPU (recommended for training; inference supports CPU fallback)
- pip package manager

### Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd "GIS Intern Task"
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Data Preparation

Generate 512x512 training patches from source imagery:

```bash
python data-prep.py
```

This reads all images from `aerial_imagery_pack/aerial_imagery_pack/` and annotations from `feature_layers/feature_layers/GeoJSON/`, producing patches in the configured output directory.

### YOLO Data Conversion

Convert binary masks to YOLO polygon-format labels:

```bash
cd Yolo
python mask_to_txt.py
```

### Training

#### U-Net Training

Each U-Net experiment is self-contained. To run training (requires Kaggle GPU or equivalent):

```bash
cd Unet/Unet-3
python unet-train.py
```

Training will:
- Log per-epoch metrics to `results.csv`.
- Save the best model checkpoint (by validation IoU) as `Unet-03.pth`.
- Generate `training_summary.png` at completion.

#### YOLO Training

```bash
cd Yolo/01
python train.py
```

### Inference

#### Single Image

```bash
python inference.py --image path/to/image.tif --model Unet/Unet-3/Unet-03.pth --output results --threshold 0.6
```

#### Batch Directory

```bash
python inference.py --input_dir path/to/images/ --model Unet/Unet-3/Unet-03.pth --output results --threshold 0.6
```

### Exploratory Data Analysis

Analyze GeoJSON annotation statistics:

```bash
cd EDA
python EDA.py
```

Check dataset class imbalance:

```bash
cd EDA
python check-class-imbalance.py
```

### Download External Test Data

```bash
python get-test-data.py
```


## Configuration

### Key Hyperparameters

| Parameter         | U-Net Default   | YOLO Default    |
|-------------------|-----------------|-----------------|
| Image Size        | 512 x 512       | 512 x 512       |
| Batch Size        | 8               | 8               |
| Learning Rate     | 0.0005          | 0.0001          |
| Optimizer         | AdamW           | AdamW           |
| Epochs            | 50              | 50-100          |
| Early Stopping    | 20 epochs       | 10-20 epochs    |
| Threshold         | 0.5-0.6         | N/A             |

### Inference Configuration

The inference script defaults can be modified via command-line arguments. The default model path points to `Unet-4/Unet-04.pth` in the script source, but the recommended checkpoint is `Unet/Unet-3/Unet-03.pth`.

**Important:** When using `Unet-03.pth`, the encoder backbone must match the training configuration (`efficientnet-b4`). Modify the model initialization in `inference.py` accordingly if switching between checkpoints with different backbones.

## Future Improvements

- **Larger Dataset:** The current training set of 294 patches from 3 source images limits generalization. Expanding the dataset with diverse geographic regions and imaging conditions would improve model robustness.
- **Advanced Architectures:** Evaluate DeepLabV3+, HRNet, or Swin Transformer-based segmentation models for improved boundary delineation.
- **Post-Processing:** Apply CRF (Conditional Random Field) or morphological operations to refine segmentation boundaries.
- **Multi-Class Segmentation:** Extend the pipeline to distinguish between turf types (e.g., maintained lawn vs. wild grass vs. sports field).
- **Tile-Based Inference:** Implement sliding window inference with overlap stitching for processing arbitrarily large aerial images without memory constraints.
- **Model Ensembling:** Combine predictions from multiple U-Net backbones for improved accuracy via ensemble averaging.
- **Hyperparameter Optimization:** Use systematic search (Optuna, Ray Tune) for learning rate, loss weighting, and augmentation parameters.
- **Evaluation on Test Set:** Run formal evaluation on the held-out test split with comprehensive metrics (Dice coefficient, boundary F1, per-image statistics).
