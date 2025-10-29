# Project 2 - Commit History Summary

## Milestone-by-Milestone Development

### MILESTONE 1: Thresholding (Task 1)

**Commit 1:** `Initial project setup with video capture framework`
- Created directory structure (include/, src/, data/, bin/)
- Added .gitignore and README.md
- Implemented basic video capture in objRecognition.cpp
- Added Makefile with build targets

**Commit 2:** `Add dynamic thresholding with blur preprocessing, saturation enhancement, and timestamp-based saving`
- Created threshold.h and threshold.cpp
- Implemented ISODATA dynamic threshold (k-means with k=2)
- Added Gaussian blur preprocessing
- Added saturation-based enhancement for colored objects
- Added timestamp-based file saving (YYYYMMDD_HHMMSS)
- Interactive threshold adjustment (+/-, 'd' for dynamic toggle)

---

### MILESTONE 2: Morphological Filtering (Task 2)

**Commit 3:** `Add morphological operations for cleaning thresholded images`
- Created morphology.h and morphology.cpp
- Implemented erosion, dilation, opening, closing
- Added morphCleanup pipeline (closing then opening)
- Interactive morphology parameter adjustment ([/] for closing, {/} for opening)
- Added "Cleaned" window display

---

### MILESTONE 3: Connected Components (Task 3)

**Commit 4:** `Add connected components segmentation with colored region maps`
- Created segmentation.h and segmentation.cpp
- Implemented connectedComponentsWithStats wrapper
- Added region filtering by percentage-based area threshold
- Implemented RegionStats structure with centroid, bbox, border detection
- Created colored region map with centroid-based color tracking
- Added "Regions" window with stable colors across frames
- Interactive minimum area adjustment (</>)

**Commit 4 Updates:**
- Fixed region map visualization (was showing black screen)
- Changed from fixed 500px to percentage-based area filtering (0.5% default)
- Implemented centroid-based color persistence to prevent flickering
- Added separate "Annotated" window (keeps "Original" clean)
- Now saves 5 images: original, threshold, cleaned, regions, annotated

---

### MILESTONE 4: Feature Extraction (Task 4)

**Commit 5:** `Add feature extraction with axis of least moment, oriented bounding box, and shape features`
- Created features.h and features.cpp
- Implemented central moments computation
- Computed axis of least central moment (orientation angle)
- Implemented oriented bounding box using cv::minAreaRect (optimized)
- Extracted 7 translation/scale/rotation invariant features:
  1. Percent filled (using oriented bbox for rotation invariance)
  2. Aspect ratio
  3-5. Hu moments (first 3)
  6. Compactness
  7. Extent
- Added "Features" window with magenta orientation axis and cyan OBB
- Feature vector printing to console

**Commit 5 Fixes:**
- Fixed const qualifier issues in function parameters
- Fixed oriented bounding box rotation direction
- Optimized OBB computation using cv::minAreaRect instead of manual iteration
- Fixed percent filled to use oriented bbox (critical for rotation invariance!)

---

### MILESTONE 5: Training Database (Task 5)

**Commit 6:** `Add training mode to collect and store labeled feature vectors in CSV database`
- Created database.h and database.cpp
- Implemented CSV database storage for feature vectors
- Added writeFeatureToDatabase and readDatabase functions
- Interactive label entry via promptForLabel
- Automatic database creation with header row
- Training mode with 'n' key
- Database viewing with 'v' key
- Saves prepared training images for eigenspace

**Commit 6 Fix:**
- Fixed const reference issue in printFeatureVector

---

### MILESTONE 6: Classification (Task 6)

**Commit 7:** `Add nearest-neighbor classification using scaled Euclidean distance metric`
- Created recognition.h and recognition.cpp
- Implemented standard deviation computation across training database
- Implemented scaled Euclidean distance: sqrt(sum(((f1[i]-f2[i])/σ[i])^2))
- Added nearest-neighbor classifier
- Unknown object detection with adjustable threshold
- Confidence scoring using exp(-distance)
- K-nearest neighbors implementation
- Real-time classification mode with 'c' key
- Separate classification windows (baseline and eigenspace)

**Commit 7 Updates:**
- Lowered unknown threshold from 3.0 to 1.5
- Added adjustable unknown threshold (u/U keys)
- Display distance metric on labels for debugging
- Fixed rotation invariance by using oriented bbox for percent filled
- Added database reload when entering classification mode
- Separate windows for baseline (green) and eigenspace (orange)

---

### MILESTONE 7: Performance Evaluation (Task 7)

**Commit 8:** `Add evaluation mode to facilitate confusion matrix generation`
- Created evaluation.h and evaluation.cpp
- Implemented recordEvaluation for storing test results
- Implemented buildConfusionMatrix and printConfusionMatrix
- Added accuracy computation
- Evaluation results saved to CSV
- Interactive evaluation mode with 'e' key
- Confusion matrix generation with 'x' key

---

### MILESTONE 8: Demo Video (Task 8)

**No code commit - Documentation Only**
- Created comprehensive demo video recording guide
- Outlined what to capture: training, classification, multiple objects, unknown detection
- Provided script/sequence suggestions
- Tips for professional video recording

---

### MILESTONE 9: Eigenspace One-Shot Classification (Task 9)

**Commit 9:** `Add eigenspace-based classification using PCA embeddings for comparison`
- Created eigenspace.h and eigenspace.cpp
- Created utilities.cpp with Bruce Maxwell's prepEmbeddingImage (with attribution)
- Implemented image preprocessing pipeline (rotate, crop, resize to 64×64)
- Implemented PCA eigenspace construction (4096 → 20 dimensions)
- Implemented projection into eigenspace
- Implemented sum-squared difference classification
- Added eigenspace training mode ('T' key)
- Added eigenspace classification mode ('E' key)
- Side-by-side comparison with baseline
- Embedding database storage in YAML format
- Baseline training automatically saves prepared images for eigenspace

---

### EXTENSION: Professional Unified GUI

**Commit 10:** `Add unified GUI with embedded video grid, visual dialogs, and two-column control panel`
- Created gui.h and gui.cpp
- Implemented single-window interface (1560×720)
- 3×3 video grid (960×720) with embedded feeds
- Two-column right panel (600px):
  - Left column (300px): Complete keyboard controls reference
  - Right column (300px): Workflow + Parameters + Status
- Visual input dialogs for training and evaluation
  - "TRAINING MODE" dialog with text input box
  - "EVALUATION MODE" dialog with text input box
  - Real-time text display, ENTER to confirm, ESC to cancel
- Removed separate windows - all embedded in grid
- Classification windows (cells 7 & 8) with bounding boxes and confidence %
- Annotated view always shows region info (removed 'i' toggle)
- Professional dark theme with color-coded indicators
- Complete visual workflow - no console input required

**Commit 11:** `Update documentation for unified GUI interface and visual input dialogs`
- Updated README.md with unified GUI layout and visual dialogs
- Updated GUI_GUIDE.md with complete two-column panel documentation
- Updated EIGENSPACE_WORKFLOW.md to reference unified interface
- Updated PROJECT_SUMMARY.md with GUI enhancements
- Created QUICK_REFERENCE.md as one-page cheat sheet
- Created COMMIT_HISTORY.md (this file)

---

## Total Commits: 11

**Milestones:** 9 (all required tasks)  
**Extensions:** 1 (unified GUI with visual dialogs)  
**Documentation Updates:** Multiple (comprehensive guides)  

## Development Statistics

**Lines of Code:** ~3,000+
- C++ implementation: ~2,500 lines
- Headers: ~500 lines

**Modules:** 11
1. threshold (thresholding algorithms)
2. morphology (morphological filtering)
3. segmentation (connected components)
4. features (moment-based feature extraction)
5. database (CSV storage for features)
6. recognition (baseline nearest-neighbor)
7. evaluation (confusion matrix, accuracy)
8. eigenspace (PCA-based classification)
9. utilities (Bruce Maxwell's code, attributed)
10. gui (unified interface)
11. objRecognition (main program)

**Documentation:** 6 files
1. README.md (overview and quick start)
2. QUICK_REFERENCE.md (one-page cheat sheet)
3. GUI_GUIDE.md (unified GUI user guide)
4. EIGENSPACE_WORKFLOW.md (eigenspace method details)
5. PROJECT_SUMMARY.md (comprehensive overview)
6. COMMIT_HISTORY.md (this file)

**Features Implemented:**
- Dynamic thresholding (ISODATA)
- Morphological cleanup (closing + opening)
- Connected components with stable colors
- 7 rotation/scale/translation invariant features
- Nearest-neighbor classification (scaled Euclidean)
- Eigenspace one-shot learning (PCA with 20 components)
- Confusion matrix generation
- Unified GUI with visual dialogs
- Real-time workflow monitoring
- Side-by-side method comparison

**Classification Methods:** 2
- Baseline: 7 hand-crafted features
- Eigenspace: 20 PCA components

**Display:** Unified window with:
- 8 active video feeds in 3×3 grid
- Two-column control panel
- Visual input dialogs
- Real-time status monitoring

---

## Key Design Decisions

1. **Percentage-based area filtering** - Resolution-independent
2. **Centroid tracking for colors** - Prevents region map flickering
3. **Oriented bbox for percent filled** - Ensures rotation invariance
4. **cv::minAreaRect optimization** - Faster than manual iteration
5. **Separate classification windows** → **Unified grid** - Better organization
6. **Console input** → **Visual dialogs** - Professional user experience
7. **Single control panel** → **Two-column layout** - Better information density
8. **Timestamp-based saving** - Natural chronological ordering

## Attribution

- `prepEmbeddingImage()` function in src/utilities.cpp based on code by Bruce A. Maxwell
- OpenCV library for computer vision operations
- Assignment specifications and guidance from CS 5330 course

---

**Project Status: COMPLETE ✅**

All 9 required tasks implemented with professional unified GUI extension and comprehensive documentation.