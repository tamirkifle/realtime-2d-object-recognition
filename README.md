# Real-time 2D Object Recognition System

This document outlines the structure, setup, and usage of a real-time 2D object recognition system built with C++ and OpenCV.

***

### System Requirements

* **OS:** macOS, Linux, or Windows
* **Compiler:** Modern C++ compiler with C++14 support  
  * macOS: Apple Clang 14.0.0+ (or compatible `g++`)  
  * Linux: `g++` 9+ or Clang 10+  
  * Windows: MSVC 2019+ or MinGW-w64 (with Make/pkg-config equivalents)
* **OpenCV:** 4.9.0+ (built with core, imgproc, highgui, and videoio modules)
* **Build Tools:** `make` and `pkg-config` (for the provided Makefile-based build on Unix-like systems)

### Setup Instructions

1. **Install OpenCV 4.9.0+**
   - macOS: via Homebrew (`brew install opencv`) or from source  
   - Linux: via your distribution’s package manager or from source  
   - Windows: install official OpenCV binaries and ensure the libraries and headers are discoverable by your compiler

2. **Build (macOS/Linux or Windows with Make toolchain):**
   ```bash
   cd src
   make all
   ```
   This produces the `objRecognition` executable in the `bin/` directory.

> **Note (Windows users):**  
> The provided build system is a Unix-style `Makefile`. On Windows you can either:
> - Use WSL, MSYS2, or Cygwin to get a Unix-like environment with `make` and `pkg-config`, or  
> - Create a Visual Studio / CMake project that mirrors the sources and include paths from `src/Makefile`.

### Project Structure

```
├── src/              # Source files for recognition system
├── include/          # Header files
├── data/             # Database files and training data
│   ├── object_db.csv
│   ├── eigenspace_eigenspace.yml
│   ├── embedding_db.yml
│   ├── evaluation_results.csv
│   └── train_images/
├── screenshots/      # Saved frame captures
└── bin/              # Compiled executables
```


### Key Files

| File | Purpose |
|------|---------|
| **Core System** ||
| `objRecognition.cpp` | Main entry point, video loop, keyboard routing |
| `application_controller.cpp` | Workflow coordination across classifiers |
| `video_processor.cpp` | Frame processing pipeline |
| `gui.cpp` | 3×3 grid + control panel rendering |
| **Feature Extraction & Classification** ||
| `threshold.cpp` | Custom thresholding (ISODATA, blur, conversions) |
| `morphology.cpp` | Custom erosion, dilation, opening, closing |
| `segmentation.cpp` | Connected components, region filtering |
| `features.cpp` | Seven geometric features (rotation/scale invariant) |
| `recognition.cpp` | Baseline nearest-neighbor with scaled distance |
| `eigenspace.cpp` | PCA one-shot learning with canonical orientation |
| **Database & Evaluation** ||
| `database.cpp` | CSV I/O for feature vectors |
| `evaluation.cpp` | Confusion matrices, accuracy, results |
| `database_gui.cpp` | Interactive database management |
| `confusion_matrix_gui.cpp` | Side-by-side matrix visualization |
| **Batch Processing** ||
| `batch.cpp` | Automated train/test orchestration |
| `batch_training.cpp` | Feature extraction, embedding generation |
| `batch_testing.cpp` | Automated testing with both classifiers |
| `embedding_viz.cpp` | 2D PCA embedding visualization |
| **Utilities** ||
| `utilities.cpp` | Embedding preparation (attr: B. Maxwell) |


### Usage

The system operates in two modes: real-time video recognition and automated batch processing.

#### Real-Time Video Mode (Default)

Run the main executable to start the unified GUI with live video feed:

```bash
cd bin
./objRecognition
```

The system displays a 3×3 video grid showing all processing stages (original, thresholded, cleaned, regions, annotated, features, baseline classification, eigenspace classification, embedding debug) with a dual-column control panel.

**Keyboard Controls:**

**Training & Classification:**
* `n` - Train baseline classifier (save features + embedding)
* `T` - Train eigenspace classifier (save embedding to database)
* `c` - Toggle baseline classification mode
* `E` - Toggle eigenspace classification mode
* `b` - Build eigenspace from all training images

**View Toggles:**
* `t` - Toggle threshold view
* `m` - Toggle morphology (cleaned) view
* `r` - Toggle regions view
* `o` - Toggle annotated view
* `f` - Toggle features view

**Database & Analysis:**
* `v` - Open database management GUI (view/edit/delete/rename samples)
* `e` - Record evaluation result (prompts for true label)
* `x` - Display confusion matrix comparison (baseline vs eigenspace)
* `z` - Visualize embeddings in 2D via PCA projection

**Utilities:**
* `s` - Save all 9 frames as screenshots with timestamp
* `p` - Print feature vectors to console
* `l` - Load static image (for non-webcam testing)

**Parameter Adjustment:**
* `+/-` - Adjust manual threshold (±5)
* `d` - Toggle dynamic threshold (ISODATA)
* `a` - Toggle saturation enhancement
* `[/]` - Adjust closing kernel size (±2)
* `{/}` - Adjust opening kernel size (±2)
* `</>`  - Adjust minimum area percentage (±0.1%)
* `u/U` - Adjust baseline unknown threshold (±0.1)
* `i/I` - Adjust eigenspace confidence threshold (±0.05)
* `y/Y` - Adjust softmax temperature (±100)
* `q` - Quit

#### Batch Processing Mode

Process structured train/test folders automatically:

```bash
cd bin
./objRecognition /path/to/folder
```

The folder must contain `train/` and `test/` subdirectories with labeled images (e.g., `object01.jpg`, `object02.jpg`).

**What it does:**
1. Processes all training images (extracts features, saves canonical 64×64 embeddings)
2. Builds eigenspace via PCA with 20 principal components
3. Generates one-shot prototype embeddings
4. Processes all test images through both classifiers
5. Generates evaluation results CSV with ground truth labels
6. Displays side-by-side confusion matrices with accuracy metrics

**Example with sample dataset:**
```bash
./objRecognition ../data
```

This processes the sample training (54 images, 8 objects) and test (16 images) datasets shipped with the repository (see the `data/` or `image_db/` folders).

### Testing Extensions

**Multi-Object Classification:**
Place 3-4 different trained objects in the camera view simultaneously. Both classifiers will detect, segment, and label all objects with individual bounding boxes, confidence scores, and distance metrics.

**Unknown Object Detection:**
1. Train the system on 3-5 objects
2. Enable classification (`c` or `E`)
3. Present a novel object (never trained)
4. System displays "UNKNOWN" with red bounding box
5. Adjust thresholds with `u/U` (baseline) or `i/I` (eigenspace) to tune sensitivity

**Database Management:**
1. Press `v` to open the database GUI
2. Navigate with arrow keys
3. Press `D` to delete selected label (with confirmation)
4. Press `R` to rename selected label across all samples
5. Press `C` to clear entire database (with confirmation)

**2D Embedding Visualization:**
1. Train multiple objects with eigenspace (`T` key)
2. Build eigenspace (`b` key)
3. Press `z` to view 2D PCA projection
4. Each object class appears as a distinct colored cluster
5. Press `S` to save screenshot

**Confusion Matrix Comparison:**
1. Record multiple evaluation results using `e` key during classification
2. Press `x` to display side-by-side matrices (baseline vs eigenspace)
3. View color-coded cells with accuracy metrics
4. Press `S` to save individual matrices and comparison view

**Custom Morphological Operations:**
1. Adjust closing size with `[/]` keys
2. Adjust opening size with `{/}` keys
3. Observe cleaned view updating in real-time
4. Compare effects on region segmentation and classification accuracy

**Screenshot Capture:**
Press `s` to save all 9 video feeds simultaneously to `screenshots/` with timestamp: `unified_gui_YYYYMMDD_HHMMSS.jpg`, `original_YYYYMMDD_HHMMSS.jpg`, etc.

### Video Demo

https://youtu.be/xzrkeZ7salo

### Notes

* The system requires a webcam for real-time mode. Use `l` key to load static images if no webcam is available.
* Training images are automatically saved to `data/train_images/` as 64×64 canonical embeddings.
* The eigenspace must be built (`b` key) before eigenspace training (`T` key) or classification (`E` key) can be used.
* Database files are stored in `data/`: `object_db.csv` (baseline features), `eigenspace_eigenspace.yml` (PCA basis), `embedding_db.yml` (eigenspace embeddings), `evaluation_results.csv` (test results).