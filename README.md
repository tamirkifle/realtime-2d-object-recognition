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

### Controls

- `q` - Quit application
- `t` - Toggle threshold view
- `m` - Toggle morphology (cleaned) view
- `r` - Toggle regions view (colored region map)
- `o` - Toggle annotated view (with bounding boxes and labels)
- `f` - Toggle features view (orientation axis and oriented bounding box)
- `i` - Toggle region info overlay on annotated view
- `p` - Print feature vectors to console
- `n` - **Training mode**: Save labeled feature vector to database
- `c` - **Toggle classification mode** (real-time object recognition)
- `e` - **Evaluation mode**: Record classification result with true label for confusion matrix
- `v` - View database contents
- `x` - **Generate and display confusion matrix** from evaluation results
- `s` - Save all 6 frames (original, thresholded, cleaned, regions, annotated, features) + feature vectors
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