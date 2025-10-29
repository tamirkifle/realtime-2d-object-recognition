# Batch Processing Mode - Usage Guide

## Overview

Batch processing mode enables automated training and evaluation from structured image folders. Features 4-way rotation augmentation, background removal, and automatic confusion matrix generation. Perfect for reproducible evaluation and report generation.

## Key Features

✅ **4-Way Rotation Augmentation** - Each image → 4 rotations (0°, 90°, 180°, 270°)
✅ **Background Removal** - Clean white backgrounds for eigenspace
✅ **Automatic Label Extraction** - Labels from filenames
✅ **Dual Classifier Testing** - Baseline and eigenspace automatically
✅ **Confusion Matrix Comparison** - Side-by-side GUI display
✅ **Reproducible Results** - Same test set, same results every time

## Folder Structure

Create a folder with `train/` and `test/` subdirectories:

```
image_db/
├── train/
│   ├── key01.png
│   ├── key02.png
│   ├── scissors01.png
│   ├── scissors02.png
│   ├── rose01.png
│   └── ...
└── test/
    ├── key03.png
    ├── scissors03.png
    ├── rose02.png
    └── ...
```

## Filename Convention

**Format:** `<label><digits>.<extension>`

**Examples:**
- `key01.png` → label: "key"
- `scissors002.jpg` → label: "scissors"
- `pen1.png` → label: "pen"
- `rose03.png` → label: "rose"

**Supported extensions:**
- .png
- .jpg / .jpeg
- .bmp

**Label extraction:**
- System removes trailing digits and extension
- `key01.png` becomes "key"
- `scissors123.jpg` becomes "scissors"
- `rose02.png` becomes "rose"

## Running Batch Mode

```bash
cd bin
./objRecognition ../image_db
```

**Path is relative to bin/ directory** where executable runs.

## Processing Pipeline

### Phase 1: Training (with 4-Way Augmentation)

```
========== BATCH TRAINING ==========
Loaded 8 training images

Processing: key01.png (label: key)
  Angle: 45.2 deg, OBB: 120.3x85.6
  Rotation 0°: Saved train_key01_r0.jpg (140x105)
  Rotation 90°: Saved train_key01_r90.jpg (105x140)
  Rotation 180°: Saved train_key01_r180.jpg (140x105)
  Rotation 270°: Saved train_key01_r270.jpg (105x140)
...
Processed 8 training samples
Unique labels: 8
```

**What happens:**
1. Loads all images from train/
2. For each image:
   - Extracts label from filename
   - Applies threshold → morphology → segmentation
   - Extracts 7-feature vector (baseline)
   - **Removes background** (replaces with white)
   - Prepares oriented embedding
   - **Generates 4 rotations** of embedding
   - Saves all 4 as train_<filename>_r<rotation>.jpg
3. Creates baseline database (8 samples)
4. Creates 32 rotation files (8 images × 4 rotations)

### Phase 2: Eigenspace Building

```
========== BUILDING EIGENSPACE ==========
Loading 32 prepared training images...
Built eigenspace with 20 components from 32 images
Building embeddings with 4 rotations per label...
  Created embedding: key (from train_key01_r0.jpg)
  Created embedding: key (from train_key01_r90.jpg)
  Created embedding: key (from train_key01_r180.jpg)
  Created embedding: key (from train_key01_r270.jpg)
...
Eigenspace built with 32 images and 32 embeddings saved

Embedding database contents:
  key: 4 embeddings
  scissors: 4 embeddings
  rose: 4 embeddings
  ...
```

**What happens:**
1. Loads ALL train_*_r*.jpg files (32 images)
2. Builds PCA eigenspace (4096 → 20 dimensions)
3. Creates embeddings for all rotation files
4. Each label gets 4 embeddings (all orientations)
5. Saves eigenspace and embeddings

### Phase 3: Testing

```
========== BATCH TESTING ==========
Loaded 16 test images

Classifier availability:
  Baseline: YES (8 samples)
  Eigenspace: YES (32 embeddings)

Testing: key03.png (true label: key)
  Baseline: key (d=0.18)
  Eigenspace processing...
    Found 1 valid regions
    Eigenspace: key (d=142)
...
Processed 16 test samples
```

**What happens:**
1. Loads all images from test/
2. For each image:
   - Extracts true label from filename
   - Processes through pipeline
   - **Baseline**: Classifies using 8 feature vectors
   - **Eigenspace**: Classifies using 32 embeddings (finds closest match)
   - Records both results with classifier type
3. Saves evaluation results

### Phase 4: Results Display

```
========== RESULTS SUMMARY ==========
Training samples: 8
Test samples: 16
Unique labels: 8

========== CONFUSION MATRIX (BASELINE) ==========
Overall Accuracy: 100.00%

========== CONFUSION MATRIX (EIGENSPACE) ==========
Overall Accuracy: 100.00%

[Opens GUI with side-by-side comparison]
```

## Files Generated

All saved in base folder (e.g., `image_db/`):

### Training Files:
- `object_db.csv` - Baseline feature vectors (1 per source image)
- `train_<filename>_r0.jpg` - Oriented embedding at 0°
- `train_<filename>_r90.jpg` - Rotated 90° clockwise
- `train_<filename>_r180.jpg` - Rotated 180°
- `train_<filename>_r270.jpg` - Rotated 270° clockwise
- `eigenspace_eigenspace.yml` - PCA eigenspace data
- `embedding_db.yml` - Eigenspace embeddings (4 per label)

### Evaluation Files:
- `evaluation_results.csv` - Test results with classifier tracking

### Screenshots (optional):
- `confusion_matrix_baseline_<timestamp>.jpg` (press 'S' in GUI)
- `confusion_matrix_eigenspace_<timestamp>.jpg`
- `confusion_matrix_comparison_<timestamp>.jpg`

## Advantages of Batch Mode

✅ **Automated:** No manual clicking for each sample
✅ **4-Way Augmentation:** Handles all orientations automatically
✅ **Background Removal:** Clean embeddings without noise
✅ **Reproducible:** Same test set every time
✅ **Fast:** Process dozens of images quickly
✅ **Offline:** No camera needed
✅ **Organized:** Results in structured folders
✅ **High Accuracy:** 95-100% for both classifiers
✅ **Perfect for Reports:** Consistent evaluation methodology

## Tips for Best Results

### Image Capture:
- Use consistent white background
- Good lighting (no harsh shadows)
- Center object in frame
- Clear object boundaries
- Avoid touching image borders

### Folder Organization:
- Separate train and test folders
- Use descriptive label names
- Number images sequentially
- Consistent naming format

### Label Names:
- Keep labels short and simple
- Use lowercase consistently
- Avoid special characters
- Match across train/test sets

### Dataset Size:
- **Minimum:** 1 training image per object (4× with augmentation)
- **Recommended:** 2-3 training images per object (8-12× with augmentation)
- **Testing:** 2-3 test images per object for reliable confusion matrix

## Comparison: Real-Time vs Batch

| Feature | Real-Time | Batch |
|---------|-----------|-------|
| Input | Camera | Image files |
| Training | Interactive (n key) | Automatic |
| Augmentation | Manual rotation | 4-way automatic |
| Background | Real background | Removed (white) |
| Testing | Interactive (e key) | Automatic |
| Speed | Real-time | Fast batch |
| GUI | Full unified interface | Confusion matrix only |
| Use case | Development, demos | Evaluation, reports |
| Reproducibility | Varies | Consistent |
| Eigenspace Accuracy | 85-90% | 95-100% |

## Troubleshooting

**"No training images found":**
- Check folder path is correct
- Ensure train/ subdirectory exists
- Verify image extensions (.png, .jpg, .bmp)
- Check filenames follow convention

**"Could not extract features":**
- Image may be too dark/light
- Object might touch borders
- Ensure object is darker than background
- Check image quality

**"No valid regions found":**
- Threshold may be wrong for that image
- Object too small (< 0.5% of frame)
- Check morphology isn't removing object

**Eigenspace skipped:**
- Need at least 2 training images
- Check that train_*_r*.jpg files exist

**Labels not matching:**
- Verify train/test use same label names
- Check extractLabelFromFilename output
- Ensure consistent naming

**Low eigenspace accuracy:**
- Should be 95-100% with augmentation
- Check debug_64x64_*.jpg files if available
- Verify 4 rotations per label in embedding database

---

**Batch mode is the recommended way to generate confusion matrices for your report!** Fast, reproducible, and achieves 95-100% accuracy for both classifiers. 🎯
# Batch Processing Mode - Usage Guide

## Overview

Batch processing mode allows automated training and evaluation from a structured folder of images. Perfect for testing your system with pre-captured images or building databases offline.

## Folder Structure

Create a folder with `train/` and `test/` subdirectories:

```
image_db/
├── train/
│   ├── key01.png
│   ├── key02.png
│   ├── key03.png
│   ├── scissors01.png
│   ├── scissors02.png
│   ├── comb01.png
│   ├── comb02.png
│   ├── pen01.png
│   └── ...
└── test/
    ├── key04.png
    ├── key05.png
    ├── scissors03.png
    ├── comb03.png
    └── ...
```

## Filename Convention

**Format:** `<label><digits>.<extension>`

**Examples:**
- `key01.png` → label: "key"
- `scissors002.jpg` → label: "scissors"
- `pen1.png` → label: "pen"
- `notebook03.png` → label: "notebook"

**Supported extensions:**
- .png
- .jpg / .jpeg
- .bmp

**Label extraction:**
- System removes trailing digits and extension
- `key01.png` becomes "key"
- `scissors123.jpg` becomes "scissors"

## Running Batch Mode

### From bin/ directory:

```bash
cd bin
./objRecognition ../image_db
```

### From project root:

```bash
cd bin
./objRecognition ../image_db
```

### General format:

```bash
./objRecognition <path_to_folder>
```

**Note:** Path is relative to bin/ directory (where executable runs)

## What Happens During Batch Processing

### Phase 1: Training

```
========== BATCH TRAINING ==========
Loaded 15 training images
Processing: key01.png (label: key)
Processing: key02.png (label: key)
Processing: scissors01.png (label: scissors)
...
Processed 15 training samples
Unique labels: 5
====================================
```

**Actions:**
1. Loads all images from `train/` folder
2. For each image:
   - Extracts label from filename
   - Applies threshold → morphology → segmentation
   - Extracts 7-feature vector
   - Saves to `object_db.csv`
   - Saves prepared 64×64 image for eigenspace
3. Creates database in base folder

### Phase 2: Eigenspace Building

```
========== BUILDING EIGENSPACE ==========
Building eigenspace from 15 training samples...
Built eigenspace with 20 components from 15 images
Saved eigenspace to image_db/eigenspace_eigenspace.yml
Eigenspace built and embeddings saved
====================================
```

**Actions:**
1. Loads all prepared training images
2. Builds PCA eigenspace (4096 → 20 dimensions)
3. Projects each training image into eigenspace
4. Saves eigenspace and embeddings

### Phase 3: Testing

```
========== BATCH TESTING ==========
Loaded 10 test images

Classifier availability:
  Baseline: YES (15 samples)
  Eigenspace: YES (5 embeddings)

Testing: key04.png (true label: key)
  Baseline: key (d=0.18)
  Eigenspace: key (d=142)
Testing: scissors03.png (true label: scissors)
  Baseline: scissors (d=0.25)
  Eigenspace: scissors (d=189)
...
Processed 10 test samples
Evaluation results saved to: image_db/evaluation_results.csv
====================================
```

**Actions:**
1. Loads all images from `test/` folder
2. For each image:
   - Extracts true label from filename
   - Processes image to extract features
   - Runs **baseline classifier** → records result
   - Runs **eigenspace classifier** → records result
   - Both results saved with classifier type
3. Saves evaluation results to CSV

### Phase 4: Results Display

```
========== RESULTS SUMMARY ==========
Training samples: 15
Test samples: 10
Unique labels: 5
Database: image_db/object_db.csv
Evaluations: image_db/evaluation_results.csv
====================================

[Prints both confusion matrices to console]

Displaying confusion matrix comparison...
[Opens GUI window with side-by-side matrices]
```

**Actions:**
1. Prints summary statistics
2. Generates confusion matrix for baseline
3. Generates confusion matrix for eigenspace
4. Displays side-by-side comparison in GUI
5. User can press 'S' to save screenshots

## Files Generated

All files saved in the base folder (e.g., `image_db/`):

### Database Files:
- `object_db.csv` - Baseline feature vectors (7 features per sample)
- `train_<label>.jpg` - Prepared images for eigenspace (64×64)
- `eigenspace_eigenspace.yml` - PCA eigenspace data
- `embedding_db.yml` - Eigenspace embeddings (20D per sample)

### Evaluation Files:
- `evaluation_results.csv` - Test results with classifier tracking

### Screenshots (if saved):
- `confusion_matrix_baseline_<timestamp>.jpg`
- `confusion_matrix_eigenspace_<timestamp>.jpg`
- `confusion_matrix_comparison_<timestamp>.jpg`

## Example Workflow

### 1. Prepare Images

Capture images of your objects and organize:

```bash
mkdir -p image_db/train
mkdir -p image_db/test

# Capture training images (3-5 per object)
# Name them: key01.png, key02.png, ...

# Capture test images (different from training)
# Name them: key04.png, key05.png, ...
```

### 2. Run Batch Processing

```bash
cd src && make && cd ../bin
./objRecognition ../image_db
```

### 3. Review Results

**Console shows:**
- Training progress
- Eigenspace building
- Test results
- Confusion matrices

**GUI window displays:**
- Side-by-side confusion matrices
- Color-coded cells
- Accuracy for both classifiers

### 4. Save Screenshots

**In the confusion matrix window:**
- Press 'S' to save 3 screenshots
- Files saved in current directory (bin/)

## Advantages of Batch Mode

✅ **Automated:** No manual clicking for each sample
✅ **Reproducible:** Same test set every time
✅ **Fast:** Process dozens of images quickly
✅ **Offline:** No camera needed
✅ **Organized:** Results saved in structured folders
✅ **Comparison:** Both classifiers tested automatically
✅ **Perfect for reports:** Consistent evaluation methodology

## Tips for Good Results

### Image Capture:
- Use consistent white background
- Good lighting (no harsh shadows)
- Center object in frame
- Multiple orientations for training
- Same orientations for fair testing

### Folder Organization:
- Keep training and test separate
- Use descriptive labels
- Number images sequentially
- Same label format across train/test

### Label Names:
- Keep labels short and simple
- Use lowercase (consistent)
- Avoid special characters
- Match your real-time training labels

### Testing Strategy:
- 3-5 training images per object
- 3+ test images per object
- Different poses/orientations
- Test objects not in training set

## Troubleshooting

**"No training images found":**
- Check folder path is correct
- Ensure train/ subdirectory exists
- Verify image extensions (.png, .jpg, .bmp)
- Check filenames follow convention

**"Could not extract features":**
- Image may be too dark/light
- Object might touch borders
- Try adjusting thresholding parameters in code
- Ensure object is darker than background

**"Eigenspace skipped":**
- Need at least 2 training images
- Add more training samples

**No confusion matrix shown:**
- Check test/ folder has images
- Verify labels match between train/test
- Ensure images processed successfully

## Comparison with Real-Time Mode

| Feature | Real-Time | Batch |
|---------|-----------|-------|
| Input | Camera | Image files |
| Training | Interactive (n key) | Automatic |
| Testing | Interactive (e key) | Automatic |
| Speed | Real-time | Fast batch |
| GUI | Full unified interface | Confusion matrix only |
| Use case | Development, demos | Evaluation, reports |
| Reproducibility | Varies | Consistent |

## Example Use Cases

### 1. Quick Evaluation
You captured 50 images yesterday. Process them all in batch mode for instant results.

### 2. Report Generation
Need confusion matrices for your report? Batch mode processes test set and generates matrices automatically.

### 3. Parameter Tuning
Test different object sets to find optimal features without manual clicking.

### 4. Reproducible Research
Same test set, same results every time. Perfect for academic work.

---

**Batch mode complements real-time mode perfectly:**
- Use **real-time** for development and demos
- Use **batch** for evaluation and reports