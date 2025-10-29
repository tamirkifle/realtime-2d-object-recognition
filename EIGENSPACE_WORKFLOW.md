# Eigenspace Classification Workflow Guide

## Overview

This document explains how the eigenspace-based one-shot classification system works and how to use it for Task 9.

## What is Eigenspace Classification?

Eigenspace (PCA-based) classification is an appearance-based method that:
1. Learns the principal variations in object appearance from training images
2. Projects new images into this low-dimensional "eigenspace"
3. Classifies by finding the closest match in eigenspace

**Key advantage:** One-shot learning - only needs 1 example per object class!

## Window Layout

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
Eigenspace built successfully!
```

**Visual confirmation:** 
- "● Built" indicator turns GREEN in Status panel
- Workflow Step 2 turns GREEN ✓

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

### Step 5: Compare Performance

**Test all objects and observe:**
- Grid cells 7 and 8 side-by-side showing both methods
- Do both methods agree on the label?
- Which has higher confidence percentage?
- Which has lower distance values?
- Are there any disagreements?

**Advantages of grid comparison:**
- Both results visible simultaneously
- Same frame, different methods
- Easy to spot differences
- Professional presentation
- Perfect for report screenshots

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
- `data/evaluation_results.csv` - True vs predicted labels for confusion matrix

### Saved Images (Press 's'):
- `baseline_[timestamp].jpg` - If baseline classification enabled
- `eigenspace_[timestamp].jpg` - If eigenspace classification enabled
- Plus 6 base processing images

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

## Comparison Methodology

For your report, compare:

1. **Accuracy:** Test both on same test set
2. **Training efficiency:** Baseline needs 3-5 samples, eigenspace needs 1
3. **Robustness:** How well does each handle rotation, scale, position changes?
4. **Speed:** Baseline is faster (7 features vs 4096→20 projection)
5. **Interpretability:** Baseline features are meaningful, eigenspace is abstract

**Recommended test:**
- Use 3 test images per object (15 total)
- Enable both 'c' and 'E' modes
- Observe both classification windows side-by-side
- Record which method is correct for each test
- Compare confusion matrices
- Discuss which works better and why
# Eigenspace Classification Workflow Guide

## Overview

This document explains how the eigenspace-based one-shot classification system works and how to use it for Task 9.

## What is Eigenspace Classification?

Eigenspace (PCA-based) classification is an appearance-based method that:
1. Learns the principal variations in object appearance from training images
2. Projects new images into this low-dimensional "eigenspace"
3. Classifies by finding the closest match in eigenspace

**Key advantage:** One-shot learning - only needs 1 example per object class!

## Complete Workflow

### Step 1: Train Baseline System (Required First!)

**Why?** The baseline training automatically saves prepared images needed for eigenspace.

```
For each object (pen, knife, comb, notebook, keys):
  1. Place object on white background
  2. Press 'n' (training mode)
  3. Enter label (e.g., "pen")
  4. System saves:
     - Feature vector to object_db.csv
     - Prepared image to data/train_[label]_[timestamp].jpg
  5. Repeat 3-5 times per object
```

**Result:** 15-25 training samples total, plus saved training images in data/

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
Eigenspace built successfully!
```

### Step 3: Train Eigenspace Embeddings (One-Shot)

**For each object, press 'T' key ONCE:**

```
For each object (only 1 sample needed):
  1. Place object in view
  2. Press 'T' (eigenspace training mode)
  3. Enter label (e.g., "pen")
  4. System:
     - Extracts and rotates region
     - Projects into eigenspace
     - Saves 20-dimensional embedding
  5. ONE sample per object!
```

**Result:** 5 embeddings saved to data/embedding_db.yml

### Step 4: Enable Eigenspace Classification

**Press 'E' key**

What happens:
- System loads eigenspace and embeddings
- Real-time classification begins
- For each detected region:
  1. Prepare image (rotate, crop, resize to 64×64)
  2. Project into eigenspace (get 20-D vector)
  3. Compute sum-squared difference to all stored embeddings
  4. Return label of closest match

**Display:** Orange text showing "Eigen: [label] (d=[distance])"

### Step 5: Compare Both Methods

**Enable both classification modes:**
1. Press 'c' for baseline (green text)
2. Press 'E' for eigenspace (orange text)

**Annotated view shows both:**
```
Base: pen (d=0.23)      <- Green text (7 hand-crafted features)
Eigen: pen (d=145)      <- Orange text (20 PCA components)
```

## Image Preprocessing Pipeline (Steps A-E from Assignment)

### Step A: Get Region Information
- Centroid (cx, cy)
- Orientation angle θ from central moments
- Projection extents along primary/secondary axes

### Step B: Rotate Image
- Rotate entire frame so primary axis aligns with X-axis
- Rotation angle: -θ (clockwise rotation)
- Uses `cv::warpAffine()` with rotation matrix

### Step C: Extract ROI
- Compute bounding box in rotated coordinates:
  - left = cx + minE1
  - top = cy - maxE2
  - width = maxE1 - minE1
  - height = maxE2 - minE2
- Extract rectangular region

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
- Unknown: > 1.5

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
- `data/evaluation_results.csv` - True vs predicted labels for confusion matrix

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

## Comparison Methodology

For your report, compare:

1. **Accuracy:** Test both on same test set
2. **Training efficiency:** Baseline needs 3-5 samples, eigenspace needs 1
3. **Robustness:** How well does each handle rotation, scale, position changes?
4. **Speed:** Baseline is faster (7 features vs 4096→20 projection)
5. **Interpretability:** Baseline features are meaningful, eigenspace is abstract

**Recommended test:**
- Use 3 test images per object (15 total)
- Record results for both methods
- Compare confusion matrices
- Discuss which works better and why