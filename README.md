# Project 2: Real-time 2D Object Recognition System

**Author:** Tamir Yirga  
**Course:** CS 5330 Computer Vision  
**Date:** October 2025

## 📚 Documentation Quick Links

- **README.md** (this file) - Overview and quick start
- **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)** - One-page cheat sheet with all keys and workflow ⭐
- **[GUI_GUIDE.md](GUI_GUIDE.md)** - Detailed unified GUI user guide
- **[EIGENSPACE_WORKFLOW.md](EIGENSPACE_WORKFLOW.md)** - Complete eigenspace method guide
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Comprehensive project overview
- **[COMMIT_HISTORY.md](COMMIT_HISTORY.md)** - Development history and design decisions

## Overview

Real-time object recognition system built with C++14 and OpenCV 4.9.0. Features a **unified GUI with embedded video grid** in a single professional window. The system performs:
- Video thresholding to separate objects from background
- Morphological filtering for noise reduction
- Connected components analysis for segmentation
- Feature extraction (moments, bounding boxes, shape descriptors)
- Dual classification systems:
  - **Baseline**: Nearest-neighbor with 7 hand-crafted features
  - **Eigenspace**: PCA-based one-shot learning with 20 components
- **Single-window GUI** (1560×720) with 3×3 video grid + two-column control panel
- **Visual input dialogs** for fully GUI-based training workflow

## Unified GUI Interface

The system features a **single window** with embedded video grid (1360×720 pixels):

### Layout:
```
┌─────────────────────────────────────────────┬──────────────┐
│         3×3 VIDEO GRID (960×720)            │   CONTROL    │
│  ┌────────┬────────┬────────┐               │    PANEL     │
│  │Original│Thresh  │Cleaned │               │   (400px)    │
│  ├────────┼────────┼────────┤               │              │
│  │Regions │Annotate│Features│               │  Workflow    │
│  ├────────┼────────┼────────┤               │  Progress    │
│  │Baseline│Eigenspc│ Empty  │               │              │
│  └────────┴────────┴────────┘               │  Parameters  │
│                                              │              │
│  Each cell: 320×240 pixels                  │  Status      │
└─────────────────────────────────────────────┴──────────────┘
```

### Video Grid (Left Side - 9 cells):
1. **Original** - Clean camera feed (always visible)
2. **Thresholded** - Binary threshold result (toggle: 't')
3. **Cleaned** - Morphologically filtered (toggle: 'm')
4. **Regions** - Colored region map (toggle: 'r')
5. **Annotated** - Region info overlay (toggle: 'o')
6. **Features** - Orientation axis + oriented bbox (toggle: 'f')
7. **Baseline** - Baseline classification, green labels (toggle: 'c')
8. **Eigenspace** - Eigenspace classification, orange labels (toggle: 'E')
9. **Empty** - Reserved for future expansion

### Control Panel (Right Side):

**Workflow Section:**
- Visual progress indicators for 4-step workflow
- Green checkmarks for completed steps
- Real-time workflow guidance

**Parameters Section:**
- Real-time display of all adjustable parameters
- Current threshold mode and values
- Morphology settings
- Area filtering percentage
- Unknown object threshold

**Status Section:**
- Active classifier indicators (Baseline/Eigenspace)
- Training database statistics
- Embedding database statistics
- Current region count
- Last classification result with distance

**Benefits:**
- ✅ All information in one window
- ✅ Easy to arrange and screenshot
- ✅ Professional grid layout
- ✅ Real-time status monitoring
- ✅ Disabled views show as grayed-out cells
- ✅ Clean, organized presentation

## Quick Start Guide (With Unified GUI)

### 1. Launch System
```bash
cd src && make && cd ../bin
./objRecognition
```

**What you'll see:**
- **Single 1360×720 window** titled "Object Recognition System"
- **Left side**: 3×3 grid of video feeds (each 320×240)
- **Right side**: Control panel (400px wide)
- All views embedded in one professional interface

### 2. Follow GUI Workflow Indicators

The Control Panel (right side) shows a 4-step workflow. Follow the steps in order:

**Step 1: Train Baseline** (Green when >0 samples)
```
Place object → Press 'n' → Enter "pen" → Repeat 3-5 times
Watch "Samples: 15" count increase in Status Section
Watch top-left of grid (Original) for video feed
Repeat for all 5 objects
```

**Step 2: Build Eigenspace** (Green when built)
```
Press 'b'
Watch "● Eigen Built" indicator turn green in Status Section
Console shows: "Built eigenspace with 20 components from 15 images"
```

**Step 3: Train Eigenspace** (Green when >0 embeddings)
```
Place object → Press 'T' → Enter "pen" (once per object)
Watch "Embeddings: 5" count increase in Status Section
Repeat for all 5 objects (1 sample each)
```

**Step 4: Classify Objects** (Green when classifiers active)
```
Press 'c' for baseline → Grid cell 7 (bottom-left) activates with GREEN labels
Press 'E' for eigenspace → Grid cell 8 (bottom-center) activates with ORANGE labels
Watch both classifier indicators turn green in Status Section
Test all objects and compare results side-by-side in the grid!
```

### 3. Monitor Status in Real-Time

The Control Panel Status Section shows:
- ● Baseline / ● Eigenspace (green when active)
- Training database size
- Current detections
- Last classification result

All updates happen automatically as you use the system!

### 4. Capture Results

Press 's' to save:
- Individual frames for each active view
- **Unified GUI screenshot** (entire window with grid + panel)

Perfect for report - one screenshot shows everything! 📸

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
- `s` - Save unified GUI screenshot + all individual frames
- `a` - Toggle saturation enhancement
- `d` - Toggle dynamic threshold (auto-compute vs manual)
- `+/-` - Increase/decrease manual threshold value
- `[/]` - Decrease/increase morphological closing size (fill holes)
- `{/}` - Decrease/increase morphological opening size (remove noise)
- `</>` - Decrease/increase minimum region area threshold (as % of frame)
- `g` - **Toggle GUI control panel** (shows/hides interactive control panel)
- `u/U` - **Decrease/increase unknown object threshold** (default 1.5)

### GUI Control Panel

Press `g` to toggle the interactive control panel window. The GUI displays:

The control panel is **always visible** on the right side of the unified window and displays:

**Workflow Section:**
- Visual progress indicators for 4-step workflow
- Green checkmarks for completed steps
- Real-time workflow guidance

**Parameters Section:**
- Real-time display of all adjustable parameters
- Current threshold mode and values
- Morphology settings
- Area filtering percentage
- Unknown object threshold

**Status Section:**
- Active classifier indicators (Baseline/Eigenspace)
- Training database statistics
- Embedding database statistics
- Current region count
- Last classification result with distance

All keyboard controls remain functional. Toggling views with 't', 'm', 'r', 'o', 'f' will enable/disable the corresponding grid cell.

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