# Project 2: Real-time 2D Object Recognition System

**Author:** Tamir Yirga  
**Course:** CS 5330 Computer Vision  
**Date:** October 2025

## Overview

Real-time object recognition system built with C++14 and OpenCV 4.9.0. The system performs:
- Video thresholding to separate objects from background
- Morphological filtering for noise reduction
- Connected components analysis for segmentation
- Feature extraction (moments, bounding boxes, shape descriptors)
- Nearest-neighbor classification using trained object database

## Display Windows

The system can show up to 8 simultaneous windows:

1. **Original** - Clean camera feed (always visible)
2. **Thresholded** - Binary threshold result (toggle: 't')
3. **Cleaned** - Morphologically filtered (toggle: 'm')
4. **Regions** - Colored region map (toggle: 'r')
5. **Annotated** - Region info overlay (toggle: 'o')
6. **Features** - Orientation axis + oriented bbox (toggle: 'f')
7. **Baseline Classification** - Hand-crafted features, green labels (toggle: 'c')
8. **Eigenspace Classification** - PCA embeddings, orange labels (toggle: 'E')

Windows 7 and 8 enable side-by-side comparison of both classification methods.

## Target Objects

1. Gold metal keys
2. Knife (black handle, silver blade)
3. Grey comb
4. Black spiral notebook
5. Black pen

## Build Instructions

```bash
cd src
make
```

## Run Instructions

```bash
cd bin
./objRecognition
```

## Workflow

### 1. Training (Baseline System)
- Place object on white background
- Press `n` to enter training mode
- Enter object label (e.g., "pen")
- System saves feature vector AND prepared training image
- Repeat 3-5 times per object in different orientations

### 2. Classification (Baseline)
- Press `c` to enable baseline classification
- System uses 7-feature nearest-neighbor with scaled Euclidean distance
- Results shown in GREEN on annotated view

### 3. Build Eigenspace (One-Shot System)
- After training all objects with `n` key
- Press `b` to build eigenspace from saved training images
- System performs PCA on 64×64 prepared images
- Eigenspace saved to data/eigenspace_eigenspace.yml

### 4. Training (Eigenspace System)
- Press `T` to enter eigenspace training mode
- Enter object label
- System projects image into eigenspace and saves embedding
- **One-shot:** Only need 1 sample per object!

### 5. Classification (Eigenspace)
- Press `E` to enable eigenspace classification
- System uses eigenspace projection + sum-squared difference
- Results shown in ORANGE on annotated view

### 6. Comparison
- Enable both `c` and `E` simultaneously
- See baseline (green) and eigenspace (orange) side-by-side
- Compare distances and accuracy

### Controls

- `q` - Quit application
- `t` - Toggle threshold view
- `m` - Toggle morphology (cleaned) view
- `r` - Toggle regions view (colored region map)
- `o` - Toggle annotated view (with bounding boxes and labels)
- `f` - Toggle features view (orientation axis and oriented bounding box)
- `i` - Toggle region info overlay on annotated view
- `p` - Print feature vectors to console
- `n` - **Training mode**: Save labeled feature vector to database (also saves prepared image for eigenspace)
- `c` - **Toggle classification mode** (baseline nearest-neighbor)
- `e` - **Evaluation mode**: Record classification result with true label for confusion matrix
- `v` - View database contents
- `x` - **Generate and display confusion matrix** from evaluation results
- `b` - **Build eigenspace** from training images using PCA
- `T` - **Training mode for eigenspace**: Save eigenspace embeddings to database
- `E` - **Toggle eigenspace classification mode** (PCA-based one-shot)
- `s` - Save all frames (6 base + classification windows if enabled)
- `a` - Toggle saturation enhancement
- `d` - Toggle dynamic threshold (auto-compute vs manual)
- `+/-` - Increase/decrease manual threshold value
- `[/]` - Decrease/increase morphological closing size (fill holes)
- `{/}` - Decrease/increase morphological opening size (remove noise)
- `</>` - Decrease/increase minimum region area threshold (as % of frame)
- `u/U` - **Decrease/increase unknown object threshold** (default 1.5)

## Project Structure

```
project2/
├── include/          # Header files
├── src/              # Source files
│   ├── objRecognition.cpp
│   └── Makefile
├── data/             # Training database
├── bin/              # Compiled executables
└── README.md
```

## Requirements

- C++14 compiler (g++)
- OpenCV 4.9.0
- macOS (tested on Apple Silicon)
- pkg-config

## Attribution

The `prepEmbeddingImage()` function in `src/utilities.cpp` is based on code by Bruce A. Maxwell, used with attribution.

## Status

**Current Milestone:** Task 3 - Connected Components Segmentation  
**Completed:** 
- Basic video capture framework
- Enhanced thresholding with Gaussian blur preprocessing
- Dynamic threshold using ISODATA (k-means with k=2)
- Saturation-based enhancement for colored objects
- Interactive threshold adjustment
- Morphological filtering (erosion, dilation, opening, closing)
- Configurable cleanup pipeline (closing then opening)
- Interactive morphology parameter adjustment
- Connected components analysis using OpenCV
- Region filtering by minimum area (percentage-based: default 0.5% of frame)
- Region statistics extraction (area, centroid, bounding box, border detection)
- Colored region map visualization with centroid-based color tracking
- Color persistence across frames (tracks regions by centroid proximity)
- Region info overlay (bounding boxes, centroids, area labels)
- Interactive minimum area adjustment
- Separate windows for original and annotated views
- Save all 5 processing stages with single keypress

**Next:** Task 4 - Feature extraction (moments, oriented bounding box)