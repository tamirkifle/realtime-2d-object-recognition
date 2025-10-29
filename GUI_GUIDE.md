# Unified GUI User Guide

## Overview

The system features a **single unified window** (1360×720 pixels) containing a 3×3 video grid and an integrated control panel. All video feeds, status information, and controls are embedded in one professional interface.

## Window Layout

```
┌──────────────────────────────────────┬─────────────────┐
│                                      │                 │
│         3×3 VIDEO GRID               │    CONTROL      │
│         (960 × 720)                  │     PANEL       │
│                                      │   (400 × 720)   │
│  ┌─────────┬─────────┬─────────┐    │                 │
│  │Original │Threshold│ Cleaned │    │  ┌───────────┐  │
│  │ 320×240 │ 320×240 │ 320×240 │    │  │ WORKFLOW  │  │
│  ├─────────┼─────────┼─────────┤    │  ├───────────┤  │
│  │ Regions │Annotated│Features │    │  │● Step 1   │  │
│  │ 320×240 │ 320×240 │ 320×240 │    │  │● Step 2   │  │
│  ├─────────┼─────────┼─────────┤    │  │○ Step 3   │  │
│  │Baseline │Eigenspc │ Empty   │    │  │○ Step 4   │  │
│  │ 320×240 │ 320×240 │ 320×240 │    │  └───────────┘  │
│  └─────────┴─────────┴─────────┘    │                 │
│                                      │  ┌───────────┐  │
│  Toggle views: t,m,r,o,f             │  │PARAMETERS │  │
│  Enable classifiers: c,E             │  ├───────────┤  │
│                                      │  │ Settings  │  │
│                                      │  └───────────┘  │
│                                      │                 │
│                                      │  ┌───────────┐  │
│                                      │  │  STATUS   │  │
│                                      │  ├───────────┤  │
│                                      │  │● Base: ON │  │
│                                      │  │● Eigen:ON │  │
│                                      │  │Samples:15 │  │
│                                      │  └───────────┘  │
└──────────────────────────────────────┴─────────────────┘
         Total Window: 1360 × 720 pixels
```

## Accessing the GUI

**Launch:**
```bash
./objRecognition
```

The unified GUI opens automatically as the main window titled **"Object Recognition System"**.

**No toggle needed** - the GUI is always visible and contains everything!

## Video Grid Layout (Left Side)

The 3×3 grid contains 8 active video feeds + 1 empty cell:

### Row 1: Basic Processing
- **Cell (0,0) - Original**: Raw camera feed (always enabled)
- **Cell (0,1) - Thresholded**: Binary threshold output (toggle: 't')
- **Cell (0,2) - Cleaned**: Morphologically filtered (toggle: 'm')

### Row 2: Analysis
- **Cell (1,0) - Regions**: Colored region map (toggle: 'r')
- **Cell (1,1) - Annotated**: Bounding boxes + labels (toggle: 'o')
- **Cell (1,2) - Features**: Orientation axis + bbox (toggle: 'f')

### Row 3: Classification
- **Cell (2,0) - Baseline**: GREEN labels, 7-feature method (toggle: 'c')
- **Cell (2,1) - Eigenspace**: ORANGE labels, PCA method (toggle: 'E')
- **Cell (2,2) - Empty**: Reserved for future features

### Cell Appearance:

**Enabled Cell:**
- Full-color video feed
- Label at top (white text on dark background)
- Border highlighting active feed

**Disabled Cell:**
- Gray filled rectangle
- Label showing "[Name] (disabled)"
- Muted appearance

**Example:**
```
Press 't' → Thresholded cell shows video
Press 't' again → Thresholded cell shows gray "(disabled)"
```

Visual progress tracking for the complete workflow:

```
✓ 1. Train Baseline (n)         [GREEN = Complete, GRAY = Pending]
✓ 2. Build Eigenspace (b)
✓ 3. Train Eigenspace (T)
✓ 4. Classify Objects (c/E)
```

**Indicators:**
- **Green circle** = Step completed
- **Gray circle** = Step not yet completed
- Automatically updates as you progress through training

### 3. View Controls Section

Grid of toggle buttons showing which windows are currently visible:

```
┌──────────────┬──────────────┐
│ Threshold(t) │ Cleaned (m)  │
│ Regions (r)  │ Annotated(o) │
│ Features (f) │ RegionInfo(i)│
└──────────────┴──────────────┘
```

**Colors:**
- **Green** = View is active (window open)
- **Gray** = View is inactive (window closed)

**Note:** Currently display-only. Use keyboard shortcuts to toggle views.

### 4. Parameters Section

Real-time display of all adjustable parameters:

```
Threshold:        Dynamic (auto)  OR  128 (manual)
Saturation:       ON / OFF
Morphology:       C:5 O:3  (Close:5, Open:3)
Min Area:         0.5%
Unknown Thresh:   1.5
```

**Parameter meanings:**
- **Threshold**: Current threshold mode and value
- **Saturation**: Whether saturation enhancement is enabled
- **Morphology**: Closing (C) and Opening (O) kernel sizes
- **Min Area**: Minimum region size as percentage of frame
- **Unknown Thresh**: Distance threshold for unknown object detection

### 5. System Status Section

Real-time system status and statistics:

```
● Baseline Classifier      [GREEN = ON, GRAY = OFF]
● Eigenspace Classifier
● Eigenspace Built

Training Samples: 15
Embeddings: 5
Regions Detected: 2

Last: pen (d=0.23)         [GREEN = last classification]
```

**Status Indicators:**
- **Green circle** = System active
- **Gray circle** = System inactive

**Statistics:**
- **Training Samples**: Total feature vectors in baseline database
- **Embeddings**: Total eigenspace embeddings stored
- **Regions Detected**: Number of valid regions in current frame

**Last Classification:**
- Shows most recent classification result
- Displays label and distance value
- Updates in real-time during classification mode

## Typical Usage Patterns

### For Training:
1. Watch **Workflow Section** - shows what step you're on
2. Check **System Status** - confirms samples are being saved
3. Monitor **Regions Detected** - ensures object is visible

### For Classification:
1. Enable modes with 'c' and/or 'E' keys
2. Watch **System Status** indicators turn green
3. Monitor **Last Classification** for results
4. Check **Regions Detected** to ensure object is segmented

### For Parameter Tuning:
1. Adjust parameters with keyboard shortcuts
2. Watch **Parameters Section** update in real-time
3. See immediate effect in other windows
4. Use displayed values to document optimal settings for report

### For Debugging:
1. Check **Workflow Section** - which steps are complete?
2. Check **System Status** - are classifiers loaded?
3. Check **Regions Detected** - is object being segmented?
4. Check **Parameters** - are thresholds reasonable?

## Keyboard Shortcuts Quick Reference

**Training:**
- `n` - Train baseline (adds to Training Samples count)
- `b` - Build eigenspace (turns on "Eigenspace Built" indicator)
- `T` - Train eigenspace (adds to Embeddings count)

**Classification:**
- `c` - Toggle baseline (watch "Baseline Classifier" indicator)
- `E` - Toggle eigenspace (watch "Eigenspace Classifier" indicator)

**Views:**
- `t`, `m`, `r`, `o`, `f`, `i` - Toggle views (watch View Controls section)

**Parameters:**
- `+/-`, `d`, `a`, `[/]`, `{/}`, `</>`, `u/U` - Adjust (watch Parameters section)

**Utilities:**
- `s` - Save frames
- `p` - Print features
- `v` - View database
- `x` - Show confusion matrix
- `e` - Record evaluation
- `g` - Toggle this GUI

## Advantages of Unified GUI

### For Users:
- **Single window** - No managing multiple windows
- **Organized layout** - Everything in logical grid
- **Quick overview** - See entire system at a glance
- **Easy screenshots** - One capture gets everything
- **Professional** - Looks like production software

### For Demonstrations:
- **Clean presentation** - Unified, organized interface
- **Easy to record** - One window to capture
- **Clear workflow** - Visual progress indicators
- **Status transparency** - All information visible

### For Report:
- **Perfect screenshots** - Grid + control panel in one image
- **Documentation** - Shows current configuration
- **Validation** - Proves all steps working
- **Comparison** - Baseline and eigenspace side-by-side in grid

### Technical:
- **Efficient** - Single render call
- **Scalable** - Easy to add more grid cells
- **Modular** - Each feed independent
- **Extensible** - Ready for future features (9th cell available!)

## Saving Screenshots

Press `s` key to save:

### 1. Unified GUI Screenshot
- **File**: `unified_gui_[timestamp].jpg`
- **Content**: Entire window (1360×720) with grid + control panel
- **Perfect for**: Report cover image, system overview demonstrations

### 2. Individual Feed Screenshots
- **Files**: `original_[timestamp].jpg`, `threshold_[timestamp].jpg`, etc.
- **Content**: Each active feed saved separately at full resolution
- **Perfect for**: Detailed analysis, comparing individual processing steps

### 3. Classification Results (if enabled)
- **Files**: `baseline_[timestamp].jpg`, `eigenspace_[timestamp].jpg`
- **Content**: Classification window with labels and distances
- **Perfect for**: Method comparison, accuracy demonstration

**Console output shows all saved files:**
```
Saved unified GUI: unified_gui_20251028_143052.jpg
Saved individual frames:
  - original_20251028_143052.jpg
  - threshold_20251028_143052.jpg
  - cleaned_20251028_143052.jpg
  - regions_20251028_143052.jpg
  - annotated_20251028_143052.jpg
  - features_20251028_143052.jpg
  - baseline_20251028_143052.jpg (baseline classification)
  - eigenspace_20251028_143052.jpg (eigenspace classification)
```

One keypress gives you everything you need for your report! 📸

## Technical Details

**Implementation:**
- Built using OpenCV drawing functions (no external GUI libraries)
- Updates at video frame rate (real-time)
- Non-blocking (doesn't interfere with main processing)
- Lightweight (minimal performance impact)

**Extensibility:**
- New parameters: Add to Parameters Section
- New modes: Add to Workflow Section
- New statistics: Add to System Status Section
- New controls: Add to View Controls Section

## Tips for Best Experience

1. **Window arrangement**: Arrange windows in a grid for easy viewing
2. **Keep GUI visible**: Place Control Panel where you can always see it
3. **Use for training**: Follow workflow steps in order
4. **Monitor statistics**: Watch counts increase as you train
5. **Check status**: Verify modes are enabled before testing

## Future Enhancements (Extensible Design)

The GUI is designed to easily accommodate:
- Additional classification methods (e.g., SVM, Random Forest)
- More feature types
- Advanced parameter controls with sliders
- Performance metrics display
- Real-time accuracy tracking
- Confusion matrix visualization
- Training progress bars
- Object category management
- Database statistics and visualization

## Troubleshooting

**GUI not updating:**
- Ensure 'g' key was pressed to enable
- Check console for "GUI Control Panel: ON" message

**Status not matching actual state:**
- Parameters update immediately
- Statistics update each frame
- Some values only update on mode changes

**Workflow indicators not green:**
- Train baseline first (step 1)
- Build eigenspace requires training images (step 2)
- Train eigenspace requires built eigenspace (step 3)
- Classification requires training data (step 4)