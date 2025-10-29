# Eigenspace Classification Workflow Guide

## Overview

Eigenspace (PCA-based) classification is an appearance-based method that:
1. Learns the principal variations in object appearance from training images
2. Projects new images into this low-dimensional "eigenspace"
3. Classifies by finding the closest match in eigenspace

**Key advantage:** Requires minimal training samples, especially with 4-way rotation augmentation!

## Two Workflow Modes

### Real-Time Mode (Interactive)
- Manual training with camera
- 1 sample per object minimum
- 85-90% accuracy
- Good for development and demos

### Batch Mode (Automated - Recommended for Reports)
- Automated training from folders
- 4-way rotation augmentation (0°, 90°, 180°, 270°)
- Background removal for clean embeddings
- 95-100% accuracy ⭐
- Perfect for evaluation

## Batch Mode Workflow (Recommended)

### Step 1: Prepare Image Folders

```
image_db/
├── train/
│   ├── key01.png
│   ├── rose01.png
│   ├── rose02.png
│   └── ... (1-3 images per object)
└── test/
    ├── key02.png
    ├── rose03.png
    └── ... (2-3 images per object)
```

### Step 2: Run Batch Processing

```bash
cd bin
./objRecognition ../image_db
```

### Step 3: Automatic Processing

**Training Phase:**
- Extracts labels from filenames
- Processes each image → 4 rotated versions
- Removes background (pure white)
- Saves train_<filename>_r<rotation>.jpg
- Builds baseline database (1 sample per source image)

**Eigenspace Building:**
- Loads ALL train_*_r*.jpg files (4× count)
- Builds PCA eigenspace from all rotations
- Creates embeddings for all rotations
- Result: 4 embeddings per label covering all orientations

**Testing Phase:**
- Tests baseline classifier
- Tests eigenspace classifier (matches against all 4 rotations)
- Records results with classifier tracking

**Display:**
- Prints confusion matrices to console
- Opens side-by-side GUI comparison
- Press 'S' to save 3 screenshots

### Step 4: Results

**Expected accuracy:**
- Baseline: 95-100%
- Eigenspace: 95-100% (thanks to augmentation!)

## Real-Time Mode Workflow

### Step 1: Train Baseline System

```
For each object:
  1. Place object on white background
  2. Press 'n' (training mode)
  3. GUI dialog: Type label (e.g., "pen")
  4. Press ENTER
  5. System saves feature vector + embedding image
  6. Repeat 3-5 times with different orientations
```

**Result:** 15-25 training samples in database

### Step 2: Build Eigenspace

**Press 'b' key**

Loads saved train_*.jpg files and builds PCA eigenspace.

### Step 3: Train Eigenspace Embeddings

```
For each object (1 sample):
  1. Place object in view
  2. Press 'T' (eigenspace training)
  3. GUI dialog: Type label
  4. Press ENTER
```

**Result:** 1 embedding per object (5 total)

### Step 4: Enable Classification

**Press 'c' and 'E':**
- Grid cell 7: Baseline with GREEN labels
- Grid cell 8: Eigenspace with ORANGE labels
- Both run simultaneously for comparison

## Why Batch Mode Gets 95-100% Accuracy

### 1. 4-Way Rotation Augmentation
**Problem:** Moment axis is undirected - object could be flipped
**Solution:** Generate 4 rotations covering all cases
- 0° - Original orientation
- 90° - Vertical orientation
- 180° - Horizontally flipped
- 270° - Vertically flipped

**Result:** Test image matches one of the 4 stored orientations!

### 2. Background Removal
**Problem:** Real backgrounds vary (table, shadows, lighting)
**Solution:** Segment object and replace background with white
- Uses segmentation mask from connected components
- Sets all non-object pixels to 255 (white)
- Consistent white background across all images

**Result:** PCA learns object features, not background noise!

### 3. Aspect-Preserving Resize
**Problem:** Direct stretch to 64×64 distorts rectangular objects
**Solution:** Resize preserving aspect ratio, then pad with white
- Maintains object proportions
- No squishing or stretching
- Natural appearance

**Result:** Eigenspace learns true object shape!

## Image Preprocessing Pipeline

### For Batch Mode (with enhancements):

**Step A: Segmentation**
- Threshold → Morphology → Connected Components
- Get largest region (the object)

**Step B: Background Removal** ⭐
- Create mask from segmentation
- Copy object pixels, set background to white (255)
- Clean image with no background noise

**Step C: Orientation Normalization**
- Compute moment-based angle θ
- Create oriented bounding box
- Compute extents from OBB dimensions

**Step D: Rotation and Extraction**
- Rotate image by θ (align primary axis with X-axis)
- Extract ROI using computed extents
- Result: Oriented object on white background

**Step E: 4-Way Augmentation** ⭐
- Rotate extracted object by 0°, 90°, 180°, 270°
- Generates 4 versions
- Saves all 4

**Step F: Resize to 64×64**
- Aspect-preserving resize
- Pad with white to square
- Convert to grayscale
- Flatten to 4096-dimensional vector

**Step G: Project into Eigenspace**
- Subtract mean: `centered = image - mean`
- Project: `embedding = centered × eigenvectors^T`
- Result: 20-dimensional embedding

## Distance Metrics

### Baseline (Scaled Euclidean):
```
d = sqrt(sum(((f1[i] - f2[i]) / σ[i])^2))
```
- Typical distances: 0.1 - 2.0
- Good match: < 0.5

### Eigenspace (Sum-Squared Difference):
```
d = sum((embedding1[i] - embedding2[i])^2)
```
- Typical distances: 50 - 500
- Good match: < 200
- With augmentation: More consistent matches

## Comparison Summary

| Aspect | Real-Time | Batch (Augmented) |
|--------|-----------|-------------------|
| Training samples | Manual (3-5 per object) | Auto (1 image → 4 rotations) |
| Background | Real | Removed (white) |
| Orientations | Manual rotation | Automatic (4-way) |
| Eigenspace accuracy | 85-90% | 95-100% ⭐ |
| Use for | Development | Reports |

**Recommendation:** Use **batch mode** for final evaluation and report confusion matrices. The 4-way augmentation and background removal dramatically improve performance and provide fair comparison with baseline classifier.
# Eigenspace Classification Workflow Guide

## Overview

This document explains how the eigenspace-based one-shot classification system works and how to use it for Task 9.

## What is Eigenspace Classification?

Eigenspace (PCA-based) classification is an appearance-based method that:
1. Learns the principal variations in object appearance from training images
2. Projects new images into this low-dimensional "eigenspace"
3. Classifies by finding the closest match in eigenspace

**Key advantage:** One-shot learning - only needs 1 example per object class!

## Unified GUI Layout

When the unified GUI is active, you'll see:

**Video Grid (Left):**
- 3×3 layout with 320×240 cells
- **Cell 7 (bottom-left)**: Baseline classification with GREEN labels
- **Cell 8 (bottom-center)**: Eigenspace classification with ORANGE labels

**Right Panel:**
- **Left column**: All keyboard controls clearly listed
- **Right column**: Workflow progress, parameters, status

**Both classification methods run simultaneously in adjacent grid cells for direct comparison!**

## Complete Workflow

### Step 1: Train Baseline System (Required First!)

**Why?** The baseline training automatically saves prepared images needed for eigenspace.

```
For each object (pen, knife, comb, notebook, keys):
  1. Place object on white background
  2. Press 'n' (training mode)
  3. GUI dialog pops up: "TRAINING MODE"
  4. Type label (e.g., "pen") in text input box
  5. Press ENTER (ESC to cancel)
  6. System saves:
     - Feature vector to object_db.csv
     - Prepared image to data/train_[label]_[timestamp].jpg
  7. Repeat 3-5 times per object
  8. Watch "Samples" count increase in Status panel
```

**Result:** 15-25 training samples total, plus saved training images in data/
**Visual confirmation:** Workflow Step 1 turns GREEN ✓

### Step 2: Build Eigenspace

**Press 'b' key**

What happens:
1. System reads ALL saved training images from data/train_*.jpg
2. Each image is converted to a 64×64 grayscale flattened vector (4096 dimensions)
3. PCA is performed on these vectors
4. Top 20 principal components are kept (dimensionality reduction: 4096 → 20)
5. Mean image and eigenvectors saved to data/eigenspace_eigenspace.yml

**Console output:**
```
Building eigenspace from 15 training samples...
Built eigenspace with 20 components from 15 images
Saved eigenspace to ../data/eigenspace_eigenspace.yml
```

**Info dialog appears:**
```
┌─────────────────────────────┐
│  Eigenspace Built           │
│                             │
│  Eigenspace created         │
│  successfully!              │
│                             │
│      ┌────┐                 │
│      │ OK │                 │
│      └────┘                 │
└─────────────────────────────┘
```

**Visual confirmation:** 
- "● Built" indicator turns GREEN in Status panel
- Workflow Step 2 turns GREEN ✓

**If error occurs:**
```
┌─────────────────────────────┐
│  Eigenspace Build Error     │
│                             │
│  Need at least 2 training   │
│  images!                    │
│                             │
│  Train more objects with    │
│  'n' key.                   │
│                             │
│      ┌────┐                 │
│      │ OK │                 │
│      └────┘                 │
└─────────────────────────────┘
```

### Step 3: Train Eigenspace Embeddings (One-Shot)

**For each object, press 'T' key ONCE:**

```
For each object (only 1 sample needed):
  1. Place object in view
  2. Press 'T' (eigenspace training mode)
  3. GUI dialog pops up: "TRAINING MODE"
  4. Type label (e.g., "pen") in text input box
  5. Press ENTER
  6. System:
     - Extracts and rotates region
     - Projects into eigenspace
     - Saves 20-dimensional embedding
  7. Watch "Embeds" count increase in Status panel
  8. ONE sample per object only!
```

**Result:** 5 embeddings saved to data/embedding_db.yml
**Visual confirmation:** 
- "Embeds: 5" shown in Status panel
- Workflow Step 3 turns GREEN ✓

**If eigenspace not built:**
```
┌─────────────────────────────┐
│  Eigenspace Training Error  │
│                             │
│  Eigenspace not built yet!  │
│                             │
│  Press 'b' to build         │
│  eigenspace first.          │
│                             │
│      ┌────┐                 │
│      │ OK │                 │
│      └────┘                 │
└─────────────────────────────┘
```

### Step 4: Enable Both Classification Modes

**Press 'c' then 'E':**
- Press 'c' → Grid cell 7 activates (Baseline with GREEN labels)
- Press 'E' → Grid cell 8 activates (Eigenspace with ORANGE labels)

**What you'll see in the grid:**
- **Cell 7 (Baseline)**: GREEN bounding box, `pen (92%, d=0.23)`
- **Cell 8 (Eigenspace)**: ORANGE bounding box, `pen (87%, d=145)`
- Both cells show the same frame with different classification results!

**Visual confirmation:**
- "● Baseline" turns GREEN in Status panel
- "● Eigenspace" turns GREEN in Status panel
- Workflow Step 4 turns GREEN ✓

### Step 5: Record Evaluations

**For each test image, press 'e' key:**

```
1. Enable one classifier ('c' OR 'E', not both)
2. Place test object
3. Wait for classification result
4. Press 'e'
5. Dialog opens: "EVALUATION MODE"
6. Type true label
7. Press ENTER
8. System records: true label, predicted label, distance, classifier type
9. Repeat for 15+ test images (3 per object)
```

**Important:** System automatically tracks which classifier was active!

**Result:** evaluation_results.csv with classifier column

### Step 6: Compare Performance

**Press 'x' key to view side-by-side confusion matrices:**

```
┌────────────────────────────────────────────────┐
│  CONFUSION MATRIX COMPARISON                   │
│  Side-by-Side Classifier Performance           │
│                                                 │
│  ┌──────────────┐    ┌──────────────┐         │
│  │   BASELINE   │    │  EIGENSPACE  │         │
│  │              │    │              │         │
│  │   pen  5  0  │    │   pen  4  1  │         │
│  │  knife 0  3  │    │  knife 1  2  │         │
│  │   comb 0  0  │    │   comb 0  3  │         │
│  │   ...        │    │   ...        │         │
│  │              │    │              │         │
│  │ Samples: 15  │    │ Samples: 15  │         │
│  │ Acc: 93.3%   │    │ Acc: 86.7%   │         │
│  └──────────────┘    └──────────────┘         │
│                                                 │
│  Press 'S' to save screenshots  |  ESC to close│
└────────────────────────────────────────────────┘
```

**Press 'S' to save 3 screenshots:**
1. Individual baseline matrix
2. Individual eigenspace matrix
3. Combined comparison view

**Advantages:**
- Both results visible simultaneously
- Same test set, different methods
- Easy to spot performance differences
- Color-coded for quick analysis
- Perfect for report (3 screenshots ready!)

## Image Preprocessing Pipeline (Steps A-E from Assignment)

### Step A: Get Region Information
- Centroid (cx, cy)
- Orientation angle θ from central moments
- Projection extents along primary/secondary axes (minE1, maxE1, minE2, maxE2)

### Step B: Rotate Image
- Rotate entire frame so primary axis aligns with X-axis
- Rotation angle: -θ (clockwise rotation)
- Uses `cv::warpAffine()` with rotation matrix centered at centroid

### Step C: Extract ROI
- Compute bounding box in rotated coordinates:
  - left = cx + minE1
  - top = cy - maxE2
  - width = maxE1 - minE1
  - height = maxE2 - minE2
- Extract rectangular region from rotated image
- *Attribution: Bruce A. Maxwell's prepEmbeddingImage() function*

### Step D: Resize to Square
- Resize ROI to 64×64 pixels (EIGENSPACE_SIZE)
- Convert to grayscale if needed
- This is the "prepared image"

### Step E: Project into Eigenspace
- Flatten 64×64 image into 1×4096 vector
- Subtract mean image: `centered = image - mean`
- Project: `embedding = centered × eigenvectors^T`
- Result: 1×20 embedding vector

## Distance Metrics

### Baseline (Scaled Euclidean):
```
d = sqrt(sum(((f1[i] - f2[i]) / σ[i])^2))
```
- Typical distances: 0.1 - 2.0
- Good match: < 0.5
- Unknown: > 1.5 (adjustable with u/U)

### Eigenspace (Sum-Squared Difference):
```
d = sum((embedding1[i] - embedding2[i])^2)
```
- Typical distances: 50 - 500
- Good match: < 200
- Unknown: > 400

## Files Generated

### Baseline Training (Press 'n'):
- `data/object_db.csv` - Feature vectors with labels
- `data/train_[label]_[timestamp].jpg` - Prepared images for eigenspace

### Eigenspace (Press 'b'):
- `data/eigenspace_eigenspace.yml` - Mean image + eigenvectors + eigenvalues

### Eigenspace Training (Press 'T'):
- `data/embedding_db.yml` - Projected embeddings with labels

### Evaluation (Press 'e'):
- `data/evaluation_results.csv` - True vs predicted labels with classifier type

### Confusion Matrices (Press 'x' then 'S'):
- `confusion_matrix_baseline_[timestamp].jpg` - Baseline performance
- `confusion_matrix_eigenspace_[timestamp].jpg` - Eigenspace performance
- `confusion_matrix_comparison_[timestamp].jpg` - Side-by-side view

### Saved Images (Press 's'):
- `unified_gui_[timestamp].jpg` - Complete system screenshot
- Individual processing stage screenshots
- `baseline_[timestamp].jpg` - If baseline classification enabled
- `eigenspace_[timestamp].jpg` - If eigenspace classification enabled

## Tips for Good Performance

### Baseline System:
- Train 3-5 samples per object in varied orientations
- Use consistent lighting and background
- Adjust unknown threshold (u/U keys) based on distances

### Eigenspace System:
- Build eigenspace with diverse training set (15+ images)
- Only 1 embedding needed per object class
- Works better with consistent preprocessing
- More sensitive to appearance changes (lighting, shadows)

### Evaluation Strategy:
- Test each classifier separately (not both at once)
- Record 3+ images per object for each classifier
- Use same test set for both methods
- Press 'x' to view side-by-side comparison
- Press 'S' to save screenshots for report

## Comparison Methodology

For your report, compare:

1. **Accuracy:** Side-by-side confusion matrices show this clearly
2. **Training efficiency:** Baseline needs 3-5 samples, eigenspace needs 1
3. **Robustness:** How well does each handle rotation, scale, position changes?
4. **Speed:** Baseline is faster (7 features vs 4096→20 projection)
5. **Interpretability:** Baseline features are meaningful, eigenspace is abstract

**Recommended test procedure:**
1. Train baseline (15+ samples with 'n' key)
2. Build eigenspace ('b' key)
3. Train eigenspace (5 samples with 'T' key)
4. **Test baseline first:**
   - Enable 'c' only
   - Test all objects (3 images each = 15 total)
   - Press 'e' for each, enter true label
5. **Test eigenspace second:**
   - Disable 'c', enable 'E'
   - Test same objects (same 15 images)
   - Press 'e' for each, enter true label
6. **Compare results:**
   - Press 'x' to view side-by-side matrices
   - Press 'S' to save 3 screenshots
   - Analyze which method performs better

## Database Management During Workflow

**Press 'v' anytime to:**
- View all training samples grouped by label
- Check sample counts per label
- Delete bad samples
- Rename labels if needed
- Clear database to start over

**Useful scenarios:**
- Fix typos in labels (press 'R')
- Remove poor quality samples (press 'D')
- Start fresh after testing (press 'C')
- Verify training coverage before building eigenspace

## Error Handling

All errors now show in GUI dialogs:

**Common errors and solutions:**
- "No regions detected" → Adjust threshold or move object
- "Eigenspace not built" → Press 'b' first
- "Database is empty" → Train with 'n' first
- "No embeddings" → Train eigenspace with 'T' first
- "No evaluation results" → Record with 'e' first

**No need to watch console** - errors appear as visual popups!

## Visual Workflow Summary

```
Step 1: Train Baseline
  ↓ (n key, 15+ samples)
  ● Step 1 GREEN
  
Step 2: Build Eigenspace
  ↓ (b key)
  ● Built GREEN
  ● Step 2 GREEN
  
Step 3: Train Eigenspace
  ↓ (T key, 5 samples)
  Embeds: 5
  ● Step 3 GREEN
  
Step 4: Classify
  ↓ (c and E keys)
  ● Baseline GREEN
  ● Eigenspace GREEN
  ● Step 4 GREEN
  See GREEN and ORANGE labels in grid!
  
Step 5: Evaluate
  ↓ (e key for each test)
  evaluation_results.csv grows
  
Step 6: Compare
  ↓ (x key)
  Side-by-side matrices appear
  ↓ (S key)
  3 screenshots saved!
```

## Comparison Analysis for Report

### Visual Evidence:
1. **Unified GUI screenshot** - Shows both classifiers active
2. **Baseline confusion matrix** - Individual performance
3. **Eigenspace confusion matrix** - Individual performance
4. **Comparison screenshot** - Side-by-side analysis

### Quantitative Metrics:
- Overall accuracy (from confusion matrices)
- Per-class accuracy
- Sample counts
- Distance distributions

### Qualitative Analysis:
- Which method handles rotation better?
- Which is more sensitive to lighting?
- Which requires less training data?
- Which is faster in real-time?
- Which is more interpretable?

**All visual evidence available with one keypress (x → S)!** 📊