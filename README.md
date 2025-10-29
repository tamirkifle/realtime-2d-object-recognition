# Project 2: Real-time 2D Object Recognition System

**Author:** Tamir Yirga  
**Course:** CS 5330 Computer Vision  
**Date:** October 2025

## 📚 Documentation Quick Links

- **README.md** (this file) - Overview and quick start
- **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)** - One-page cheat sheet with all keys and workflow ⭐
- **[GUI_GUIDE.md](GUI_GUIDE.md)** - Detailed unified GUI user guide
- **[EIGENSPACE_WORKFLOW.md](EIGENSPACE_WORKFLOW.md)** - Complete eigenspace method guide
- **[BATCH_MODE_USAGE.md](BATCH_MODE_USAGE.md)** - Automated batch processing guide
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Comprehensive project overview
- **[COMMIT_HISTORY.md](COMMIT_HISTORY.md)** - Development history and design decisions

## Overview

Real-time object recognition system built with C++14 and OpenCV 4.9.0. Features:
- **Real-time video mode** with unified GUI for interactive training and classification
- **Batch processing mode** for automated training and evaluation from image folders
- **Custom implementations** of thresholding, Gaussian blur, and morphological operations (no OpenCV morphology functions)
- Video thresholding with ISODATA algorithm (custom k-means implementation)
- Custom morphological filtering (erosion, dilation, opening, closing from scratch)
- Connected components analysis for segmentation
- Feature extraction (moments, bounding boxes, shape descriptors)
- Dual classification systems:
  - **Baseline**: Nearest-neighbor with 7 hand-crafted features
  - **Eigenspace**: PCA-based classification with 20 components
- **Single-window GUI** (1560×720) with 3×3 video grid + two-column control panel
- **Visual input dialogs** for fully GUI-based workflow
- **Database management GUI** for viewing, deleting, and renaming samples
- **Side-by-side confusion matrix comparison** with screenshot capability
- **2D embedding visualization** for eigenspace analysis
- **GUI error dialogs** for user-friendly error reporting
- **4-way rotation augmentation** for robust eigenspace learning
- **Background removal** for clean eigenspace embeddings

## Two Operating Modes

### Real-Time Video Mode (Interactive)
```bash
cd bin
./objRecognition
```
- Interactive training with camera
- Visual GUI with 3×3 grid
- Manual object capture
- Real-time classification

### Batch Processing Mode (Automated)
```bash
cd bin
./objRecognition ../image_db
```
- Automated training from folder
- Processes train/ and test/ directories
- 4-way rotation augmentation
- Automatic confusion matrix generation
- Perfect for evaluation and reports

## Quick Start - Real-Time Mode

### 1. Launch System
```bash
cd src && make && cd ../bin
./objRecognition
```

### 2. Follow Workflow
1. **Train Baseline** (n key, 3-5 samples per object)
2. **Build Eigenspace** (b key)
3. **Train Eigenspace** (T key, 1 sample per object)
4. **Classify** (c and/or E keys)

### 3. Manage Database
- Press 'v' for database management
- View, delete, rename samples
- Fix mistakes without manual CSV editing

### 4. Evaluate Performance
- Press 'e' to record evaluations
- Press 'x' for side-by-side confusion matrices
- Press 'S' in matrix window for screenshots

## Quick Start - Batch Mode

### 1. Prepare Folder Structure
```
image_db/
├── train/
│   ├── key01.png
│   ├── key02.png
│   ├── pen01.png
│   └── ...
└── test/
    ├── key03.png
    ├── pen02.png
    └── ...
```

### 2. Run Batch Processing
```bash
cd bin
./objRecognition ../image_db
```

### 3. Results
- Automatically trains both classifiers
- Tests on all test images
- Displays confusion matrix comparison
- Saves results in image_db/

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

## Controls (Real-Time Mode)

### Training & Classification
- `n` - Train baseline (saves feature vector + embedding image)
- `c` - Toggle baseline classification
- `b` - Build eigenspace from training images
- `T` - Train eigenspace (saves embedding)
- `E` - Toggle eigenspace classification

### Database & Analysis
- `v` - Open database management GUI
- `e` - Record evaluation result
- `x` - Show confusion matrix comparison (side-by-side)
- `z` - **Visualize embeddings in 2D space** (PCA projection of eigenspace embeddings)

### Views
- `t` - Toggle threshold view
- `m` - Toggle morphology view
- `r` - Toggle regions view
- `o` - Toggle annotated view
- `f` - Toggle features view

### Utilities
- `s` - Save all frames
- `p` - Print features
- `l` - Load static image from file
- `q` - Quit

### Parameters
- `+/-` - Adjust threshold
- `d` - Toggle dynamic threshold
- `a` - Toggle saturation enhancement
- `[/]` - Adjust morphology closing
- `{/}` - Adjust morphology opening
- `</>` - Adjust minimum region area
- `u/U` - Adjust unknown object threshold

## Key Features

### Unified GUI
- Single 1560×720 window
- 3×3 video grid (960×720)
- Two-column control panel (600px)
- All controls and status visible

### Database Management
- View samples grouped by label
- Delete samples/labels with confirmation
- Rename labels across all samples
- Clear database

### Confusion Matrix Comparison
- Side-by-side baseline and eigenspace
- Color-coded cells
- Individual + comparison screenshots
- Accuracy display

### Batch Processing
- Automated training and testing
- 4-way rotation augmentation (0°, 90°, 180°, 270°)
- Background removal for clean embeddings
- Handles all orientations automatically
- 95-100% eigenspace accuracy

### Error Handling
- All errors in GUI dialogs
- Clear, actionable messages
- No console monitoring needed

## Project Structure

```
project2/
├── include/          # Header files
├── src/              # Source files
│   ├── objRecognition.cpp
│   ├── batch.cpp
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

The `prepEmbeddingImage()` function in `src/utilities.cpp` is based on code by Bruce A. Maxwell, modified for correct coordinate handling in OpenCV's Y-down coordinate system.

## Status

**All 9 tasks completed** with professional extensions:
- ✅ Dynamic thresholding (ISODATA with custom k-means implementation)
- ✅ Custom Gaussian blur (separable filter)
- ✅ Custom morphological operations (erosion, dilation, opening, closing)
- ✅ Custom BGR to grayscale and HSV conversions
- ✅ Connected components segmentation
- ✅ 7 rotation/scale/translation invariant features
- ✅ Nearest-neighbor classification
- ✅ Eigenspace classification with PCA
- ✅ 2D embedding visualization
- ✅ Confusion matrix with side-by-side comparison
- ✅ Unified GUI with visual dialogs
- ✅ Database management
- ✅ Batch processing mode
- ✅ 4-way rotation augmentation
- ✅ Background removal for eigenspace

**Ready for submission!** ✅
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
- **Database management GUI** for viewing, deleting, and renaming samples
- **Side-by-side confusion matrix comparison** with screenshot capability
- **GUI error dialogs** for user-friendly error reporting

## Unified GUI Interface

The system features a **single window** with embedded video grid (1560×720 pixels):

### Layout:
```
┌─────────────────────────────────────────────┬──────────────┐
│         3×3 VIDEO GRID (960×720)            │   CONTROL    │
│  ┌────────┬────────┬────────┐               │    PANEL     │
│  │Original│Thresh  │Cleaned │               │   (600px)    │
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

**Left Column (300px):**
- Complete keyboard controls reference
- Organized by category (Training, Views, Utils, Adjust)
- Always visible for easy reference

**Right Column (300px):**
- **Workflow Section**: Visual progress indicators for 4-step workflow
- **Parameters Section**: Real-time display of all adjustable parameters
- **Status Section**: Active classifier indicators, training statistics, last classification

**Benefits:**
- ✅ All information in one window
- ✅ Easy to arrange and screenshot
- ✅ Professional grid layout
- ✅ Real-time status monitoring
- ✅ Disabled views show as grayed-out cells
- ✅ Clean, organized presentation

## Quick Start Guide

### 1. Launch System
```bash
cd src && make && cd ../bin
./objRecognition
```

**What you'll see:**
- Single 1560×720 window titled "Object Recognition System"
- Left side: 3×3 grid of video feeds (each 320×240)
- Right side: Control panel (600px wide)
- All views embedded in one professional interface

### 2. Follow GUI Workflow Indicators

The Control Panel (right side) shows a 4-step workflow. Follow the steps in order:

**Step 1: Train Baseline** (Green when >0 samples)
```
Place object → Press 'n' → Enter "pen" → Repeat 3-5 times
Watch "Samples: 15" count increase in Status Section
Repeat for all 5 objects
```

**Step 2: Build Eigenspace** (Green when built)
```
Press 'b'
Watch "● Eigen Built" indicator turn green in Status Section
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
Test all objects and compare results side-by-side in the grid!
```

### 3. Database Management

Press 'v' to open database management GUI:
- View all training samples grouped by label
- Navigate with UP/DOWN arrow keys
- Delete samples: Press 'D' (with confirmation)
- Rename labels: Press 'R' (with text input)
- Clear all: Press 'C' (with confirmation)
- ESC to close

### 4. Confusion Matrix Comparison

Press 'x' to view confusion matrices:
- Side-by-side display of baseline and eigenspace results
- Color-coded cells (green diagonal, red errors)
- Overall accuracy and sample counts
- Press 'S' to save 3 screenshots:
  - Individual baseline matrix
  - Individual eigenspace matrix
  - Combined comparison view

### 5. Capture Results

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
- Enter object label (e.g., "pen") in GUI dialog
- System saves feature vector AND prepared training image
- Repeat 3-5 times per object in different orientations

### 2. Classification (Baseline)
- Press `c` to enable baseline classification
- System uses 7-feature nearest-neighbor with scaled Euclidean distance
- Results shown in GREEN in grid cell 7

### 3. Build Eigenspace (One-Shot System)
- After training all objects with `n` key
- Press `b` to build eigenspace from saved training images
- System performs PCA on 64×64 prepared images
- Eigenspace saved to data/eigenspace_eigenspace.yml

### 4. Training (Eigenspace System)
- Press `T` to enter eigenspace training mode
- Enter object label in GUI dialog
- System projects image into eigenspace and saves embedding
- **One-shot:** Only need 1 sample per object!

### 5. Classification (Eigenspace)
- Press `E` to enable eigenspace classification
- System uses eigenspace projection + sum-squared difference
- Results shown in ORANGE in grid cell 8

### 6. Comparison
- Enable both `c` and `E` simultaneously
- See baseline (green) and eigenspace (orange) side-by-side in grid
- Compare distances and accuracy
- Press 'x' for detailed confusion matrix comparison

### 7. Database Management
- Press `v` to open database management GUI
- View all samples grouped by label with counts
- Delete unwanted samples or entire labels
- Rename labels to fix typos
- Clear entire database if needed

### 8. Performance Evaluation
- Press `e` to record evaluation results
- Enter true label in GUI dialog
- Automatically tracks which classifier was active
- Press `x` to view side-by-side confusion matrices
- Press `S` in matrix window to save screenshots

## Controls

### Training & Classification
- `n` - **Training mode**: Save labeled feature vector to database (opens GUI dialog)
- `c` - **Toggle baseline classification mode**
- `b` - **Build eigenspace** from training images using PCA
- `T` - **Training mode for eigenspace**: Save eigenspace embeddings (opens GUI dialog)
- `E` - **Toggle eigenspace classification mode** (PCA-based one-shot)

### Database Management
- `v` - **Open database management GUI** (view, delete, rename samples)

### Evaluation & Analysis
- `e` - **Evaluation mode**: Record classification result with true label (opens GUI dialog)
- `x` - **Generate and show confusion matrix comparison** (side-by-side GUI with screenshots)

### View Toggles
- `t` - Toggle threshold view
- `m` - Toggle morphology (cleaned) view
- `r` - Toggle regions view (colored region map)
- `o` - Toggle annotated view (with bounding boxes and labels)
- `f` - Toggle features view (orientation axis and oriented bounding box)
- `p` - Print feature vectors to console

### Utilities
- `s` - Save unified GUI screenshot + all individual frames
- `q` - Quit application

### Parameter Adjustments
- `a` - Toggle saturation enhancement
- `d` - Toggle dynamic threshold (auto-compute vs manual)
- `+/-` - Increase/decrease manual threshold value
- `[/]` - Decrease/increase morphological closing size (fill holes)
- `{/}` - Decrease/increase morphological opening size (remove noise)
- `</>` - Decrease/increase minimum region area threshold (as % of frame)
- `u/U` - **Decrease/increase unknown object threshold** (default 1.5)

## GUI Features

### Visual Dialogs
All user input is through GUI dialogs (no console interaction):
- **Training Mode**: Text input for object labels
- **Evaluation Mode**: Text input for true labels
- **Database Management**: Interactive selection and editing
- **Error Messages**: Clear, actionable error dialogs
- **Info Messages**: Success confirmations

### Error Handling
- GUI error dialogs for all error conditions
- Clear, actionable error messages
- Helpful details on how to fix issues
- No need to monitor console for errors

### Database Management Features
- View all samples grouped by label with counts
- Navigate with arrow keys
- Delete individual samples or entire labels
- Rename labels across all samples
- Clear entire database
- Confirmation dialogs for destructive operations

### Confusion Matrix Features
- Side-by-side comparison of baseline and eigenspace
- Color-coded cells (green diagonal, red errors)
- Cell values with percentages
- Overall accuracy display
- Triple screenshot save:
  - `confusion_matrix_baseline_TIMESTAMP.jpg`
  - `confusion_matrix_eigenspace_TIMESTAMP.jpg`
  - `confusion_matrix_comparison_TIMESTAMP.jpg`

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

## Features Summary

**Completed:**
- ✅ Dynamic thresholding (ISODATA)
- ✅ Morphological cleanup (closing + opening)
- ✅ Connected components with stable colors
- ✅ 7 rotation/scale/translation invariant features
- ✅ Nearest-neighbor classification (scaled Euclidean)
- ✅ Eigenspace one-shot learning (PCA with 20 components)
- ✅ Confusion matrix generation with side-by-side comparison
- ✅ Unified GUI with visual dialogs
- ✅ Database management GUI
- ✅ Real-time workflow monitoring
- ✅ GUI error dialogs
- ✅ Side-by-side method comparison in grid
- ✅ Triple screenshot capability for confusion matrices

**Status: COMPLETE ✅**

All 9 required tasks implemented with professional unified GUI extensions and comprehensive documentation.