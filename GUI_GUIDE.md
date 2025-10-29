# Unified GUI User Guide

## Overview

The system features a **single unified window** (1560×720 pixels) containing a 3×3 video grid and a two-column control panel. All video feeds, keyboard controls, status information, and workflow guidance are embedded in one professional interface.

## Quick Access

**Launch:**
```bash
./objRecognition
```

The unified GUI opens automatically as the main window titled **"Object Recognition System"**.

**No separate windows** - everything is embedded in the grid layout!

## Window Layout

```
┌────────────────────────────┬──────────────┬──────────────┐
│                            │              │              │
│   VIDEO GRID (960×720)     │   CONTROLS   │  WORKFLOW +  │
│       3×3 Layout           │   (300px)    │  PARAMS +    │
│                            │              │  STATUS      │
│  ┌──────┬──────┬──────┐   │              │  (300px)     │
│  │ Orig │Thresh│Clean │   │  Training:   │              │
│  │320x24│      │      │   │   n Train    │  Workflow:   │
│  ├──────┼──────┼──────┤   │   c Base     │  ● Step 1    │
│  │Region│Annot │Feat  │   │   b Build    │  ○ Step 2    │
│  │      │      │      │   │   T Train    │  ○ Step 3    │
│  ├──────┼──────┼──────┤   │   E Eigen    │  ○ Step 4    │
│  │ Base │Eigen │Empty │   │              │              │
│  │GREEN │ORANGE│      │   │  Views:      │  Params:     │
│  └──────┴──────┴──────┘   │   t Thresh   │  Thresh:128  │
│                            │   m Clean    │  Morph: C:5  │
│  Cell labels at top        │   r Region   │  MinArea:0.5%│
│  Disabled = grayed out     │   o Annot    │  UnkThr: 1.5 │
│                            │   f Feat     │              │
│                            │              │  Status:     │
│                            │  Utils:      │  ● Baseline  │
│                            │   s Save     │  ● Eigen     │
│                            │   e Eval     │  ○ Built     │
│                            │   x Matrix   │              │
│                            │   v ViewDB   │  Samples: 15 │
│                            │   p Print    │  Embeds: 5   │
│                            │              │  Regions: 2  │
│                            │  Adjust:     │              │
│                            │   +/- Thr    │  Last:       │
│                            │   d Dyn      │  pen (0.23)  │
│                            │   a Sat      │              │
│                            │   [/] Close  │              │
│                            │   {/} Open   │              │
│                            │   </> Area   │              │
│                            │   u/U Unk    │              │
│                            │              │              │
│                            │   q Quit     │              │
└────────────────────────────┴──────────────┴──────────────┘
              Total: 1560 × 720 pixels
```

## Video Grid Layout (Left Side)

The 3×3 grid contains 8 active video feeds + 1 reserved cell:

### Row 1: Basic Processing
- **Cell (0,0) - Original**: Raw camera feed (always enabled)
- **Cell (0,1) - Thresholded**: Binary threshold output (toggle: 't')
- **Cell (0,2) - Cleaned**: Morphologically filtered (toggle: 'm')

### Row 2: Analysis
- **Cell (1,0) - Regions**: Colored region map (toggle: 'r')
- **Cell (1,1) - Annotated**: Bounding boxes + centroids + area labels (toggle: 'o')
  - **Note:** Region info is ALWAYS shown when Annotated view is enabled
- **Cell (1,2) - Features**: Orientation axis (magenta) + oriented bbox (cyan) (toggle: 'f')

### Row 3: Classification (Side-by-Side Comparison!)
- **Cell (2,0) - Baseline**: GREEN bounding boxes + labels with confidence (toggle: 'c')
  - Shows: `pen (92%, d=0.23)` where 92% = confidence, 0.23 = distance
  - Uses 7 hand-crafted features
- **Cell (2,1) - Eigenspace**: ORANGE bounding boxes + labels with confidence (toggle: 'E')
  - Shows: `pen (87%, d=145)` where 87% = confidence, 145 = distance
  - Uses 20 PCA components
- **Cell (2,2) - Empty**: Reserved for future features

### Cell Visual States:

**Enabled Cell:**
- Full-color video feed at 320×240
- Dark header bar with white label text
- Gray border (2px)
- Real-time updates

**Disabled Cell:**
- Filled with dark gray (50,50,50)
- Text: "[Name] (disabled)" in gray
- Lighter border
- No video content

**Example:**
```
Original cell:      Always shows live video
Press 't':          Thresholded cell activates → shows binary image
Press 't' again:    Thresholded cell → grayed out "(disabled)"
Press 'c':          Baseline cell activates → shows GREEN classification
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

## Advantages of Unified GUI with Dialogs

### For Users:
- ✅ **Single window** - No managing 9 separate windows
- ✅ **Organized layout** - Grid keeps everything aligned
- ✅ **Quick overview** - See entire pipeline at a glance
- ✅ **Easy screenshots** - One capture shows complete system state
- ✅ **Visual input** - No console interruption, GUI dialogs for all input
- ✅ **Complete reference** - All keyboard shortcuts visible in Controls panel
- ✅ **Professional** - Looks like production software

### For Training:
- ✅ **GUI dialogs** - Type labels in popup windows
- ✅ **Visual feedback** - See typed text before confirming
- ✅ **Error prevention** - ESC to cancel if you make a mistake
- ✅ **No console switching** - Stay focused on video
- ✅ **Progress tracking** - Watch sample counts increase
- ✅ **Workflow guidance** - Follow green indicators

### For Classification:
- ✅ **Side-by-side comparison** - Baseline and eigenspace in adjacent cells
- ✅ **Color-coded results** - Green vs orange, easy to distinguish
- ✅ **Bounding boxes** - Clear visual indication of detected objects
- ✅ **Confidence display** - Percentage + distance shown
- ✅ **Real-time updates** - See classifications as objects move

### For Demonstrations:
- ✅ **Clean presentation** - Unified, organized interface
- ✅ **Easy to record** - One window captures everything
- ✅ **Clear workflow** - Visual progress indicators guide viewers
- ✅ **Status transparency** - All information visible
- ✅ **Professional appearance** - Grid layout, color-coded panels

### For Report:
- ✅ **Perfect screenshots** - Grid + controls + status in one image
- ✅ **Documentation** - Shows current configuration and workflow state
- ✅ **Validation** - Proves all steps working correctly
- ✅ **Comparison** - Both methods visible simultaneously
- ✅ **Statistics** - Training counts, detection counts all visible

### Technical:
- ✅ **Efficient** - Single render call, optimized grid drawing
- ✅ **Scalable** - Easy to add more grid cells (9th cell ready!)
- ✅ **Modular** - Each feed independent, easy to modify
- ✅ **Extensible** - Two-column panel design accommodates future additions
- ✅ **No window management** - OpenCV handles single window automatically

## Saving Screenshots

Press `s` key to capture everything:

### Files Saved:

**1. Unified GUI Screenshot** ⭐
- **Filename**: `unified_gui_[timestamp].jpg`
- **Size**: 1560×720 pixels
- **Content**: Complete window with:
  - All active grid cells
  - Controls panel with shortcuts
  - Workflow/Parameters/Status panels
  - Classification results (if active)
- **Use for**: Report cover, system overview, demonstrations

**2. Individual Feed Screenshots**
- **Filenames**: `original_[timestamp].jpg`, `threshold_[timestamp].jpg`, etc.
- **Size**: Original resolution (640×360 or as captured)
- **Content**: Each processing stage saved separately
- **Use for**: Detailed analysis, comparing specific steps

**3. Classification Results** (if modes enabled)
- **Filenames**: `baseline_[timestamp].jpg`, `eigenspace_[timestamp].jpg`
- **Content**: Full-resolution classification windows with labels
- **Use for**: Method comparison, accuracy demonstration

**Console Output:**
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
  Found 2 regions (min area: 1152 pixels = 0.5%)
```

**One keypress** gives you everything needed for your report! 📸

## Tips for Best Experience

### Window Arrangement:
- System opens at 1560×720 - fits most screens
- Use fullscreen mode if needed
- Grid cells auto-scale video feeds

### During Training:
- Watch "Samples" count in Status panel
- Green workflow indicator confirms progress
- Use Controls panel reference for quick key lookup
- Dialog provides visual feedback for typing

### During Classification:
- Enable both 'c' and 'E' to compare methods
- Watch grid cells 7 and 8 for side-by-side results
- Check Status panel for classifier indicators
- Monitor "Last" result for distance values

### Parameter Tuning:
- Adjust parameters with keyboard
- Watch Parameters panel update in real-time
- See immediate effect in grid cells
- Document optimal values from panel for report

### For Demos/Presentations:
- All information visible in single window
- No need to arrange multiple windows
- Professional grid layout impresses viewers
- Easy to explain workflow using visual indicators
- Status panel shows system is working correctly

## Troubleshooting

**GUI not showing/black screen:**
- Check window size: 1560×720 requires reasonable screen resolution
- Resize window if needed (it's set to WINDOW_NORMAL)

**Grid cells showing "disabled":**
- Use keyboard toggles (t, m, r, o, f, c, E) to enable views
- Check Controls panel for which key enables which view

**Dialog not responding:**
- Dialog is modal - must close it before continuing
- Press ESC to cancel, ENTER to confirm
- Type normally - letters, numbers, common symbols accepted

**Classification not appearing:**
- Check Status panel: Are classifiers green?
- Verify database has samples: Check "Samples" count
- For eigenspace: Verify "● Built" is green

**Workflow steps not turning green:**
- Train baseline first (Step 1) - press 'n' at least once
- Build eigenspace (Step 2) - press 'b' after training
- Train eigenspace (Step 3) - press 'T' at least once  
- Enable classification (Step 4) - press 'c' and/or 'E'

## Summary

The unified GUI transforms the object recognition system into a professional, easy-to-use application:

- **Single window** contains everything
- **Visual dialogs** for all user input
- **Grid layout** shows all processing stages
- **Two-column panel** organizes controls and information
- **Real-time feedback** on all actions
- **Professional presentation** perfect for academic demonstrations

No more juggling windows or console input - everything is visual and organized! 🎯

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