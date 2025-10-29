# GUI Control Panel User Guide

## Overview

The Control Panel provides a visual interface for monitoring and controlling the object recognition system. It displays real-time status, workflow progress, and system parameters in an intuitive layout.

## Accessing the GUI

**Toggle:** Press `g` key to show/hide the Control Panel window

The GUI is **non-blocking** - all keyboard controls continue to work while the GUI is displayed.

## GUI Layout

### 1. Header Section
- System title and version
- Quick identification of the control panel

### 2. Workflow Section (Step Progress)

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

## Advantages of GUI Control Panel

### For Development:
- **Visual debugging** - See all system state at a glance
- **Parameter monitoring** - Track all adjustable values
- **Workflow guidance** - Know what step comes next

### For Demonstrations:
- **Professional appearance** - Clean, organized interface
- **Status transparency** - Viewers can see system state
- **Progress tracking** - Clear workflow visualization

### For Report:
- **Screenshots** - Professional GUI images for report
- **Documentation** - GUI shows current configuration
- **Validation** - Proves system is working correctly

### For Future Extensions:
- **Modular design** - Easy to add new sections
- **Scalable layout** - Can accommodate more features
- **Consistent styling** - Professional appearance maintained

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