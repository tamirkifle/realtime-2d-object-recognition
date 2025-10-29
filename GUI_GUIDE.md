# Unified GUI User Guide

## Overview

The system features a **single unified window** (1560×720 pixels) containing a 3×3 video grid and a two-column control panel. All video feeds, keyboard controls, status information, workflow guidance, database management, and error handling are embedded in one professional interface.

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
│  │GREEN │ORANGE│      │   │  Database:   │  Params:     │
│  └──────┴──────┴──────┘   │   v Manage   │  Thresh:128  │
│                            │              │  Morph: C:5  │
│  Cell labels at top        │  Analysis:   │  MinArea:0.5%│
│  Disabled = grayed out     │   x Matrix   │  UnkThr: 1.5 │
│                            │   e Eval     │              │
│                            │              │  Status:     │
│                            │  Views:      │  ● Baseline  │
│                            │   t Thresh   │  ● Eigen     │
│                            │   m Clean    │  ○ Built     │
│                            │   r Region   │              │
│                            │   o Annot    │  Samples: 15 │
│                            │   f Feat     │  Embeds: 5   │
│                            │   p Print    │  Regions: 2  │
│                            │              │              │
│                            │  Utils:      │  Last:       │
│                            │   s Save     │  pen (0.23)  │
│                            │              │              │
│                            │  Adjust:     │              │
│                            │   +/- Thr    │              │
│                            │   d Dyn      │              │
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

## Right Panel: Two-Column Layout

The right panel (600px wide) is split into two columns:

### Left Column (300px): Complete Controls Reference

All keyboard shortcuts organized by category, always visible:

**Training:**
- `n` - Train baseline
- `c` - Baseline classify
- `b` - Build eigenspace
- `T` - Train eigenspace
- `E` - Eigen classify

**Database:**
- `v` - Manage database

**Views:**
- `t` - Toggle threshold
- `m` - Toggle cleaned
- `r` - Toggle regions
- `o` - Toggle annotated
- `f` - Toggle features

**Analysis:**
- `s` - Save frames
- `e` - Record eval
- `x` - Compare matrix
- `p` - Print features

**Adjust:**
- `+/-` - Threshold
- `d` - Dynamic thresh
- `a` - Saturation
- `[/]` - Close size
- `{/}` - Open size
- `</>` - Min area %
- `u/U` - Unk threshold

**System:**
- `q` - Quit

### Right Column (300px): Workflow + Parameters + Status

#### 1. Workflow Section

Visual progress tracking for the complete workflow:

```
✓ 1. Train Baseline (n)         [GREEN = Complete, GRAY = Pending]
✓ 2. Build Eigenspace (b)
✓ 3. Train Eigenspace (T)
✓ 4. Classify Objects (c/E)
```

**Indicators:**
- **Green circle** ● = Step completed
- **Gray circle** ○ = Step not yet completed
- Automatically updates as you progress through training

#### 2. Parameters Section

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

#### 3. System Status Section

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
- **Green circle** ● = System active
- **Gray circle** ○ = System inactive

**Statistics:**
- **Training Samples**: Total feature vectors in baseline database
- **Embeddings**: Total eigenspace embeddings stored
- **Regions Detected**: Number of valid regions in current frame

**Last Classification:**
- Shows most recent classification result
- Displays label and distance value
- Updates in real-time during classification mode

## GUI Dialogs and Windows

### Training Dialog (n or T key)

```
┌─────────────────────────────┐
│   TRAINING MODE             │
│ Enter object label:         │
│ ┌────────────────────────┐  │
│ │ pen___                 │  │ ← Real-time text display
│ └────────────────────────┘  │
│ ENTER=save  ESC=cancel      │
│ Type: Backspace to delete   │
└─────────────────────────────┘
```

**Features:**
- Blue header for training mode
- Text input box with real-time display
- ENTER to confirm and save
- ESC to cancel
- Backspace to edit
- Max 20 characters

### Evaluation Dialog (e key)

```
┌─────────────────────────────┐
│   EVALUATION MODE           │
│ Enter TRUE label:           │
│ ┌────────────────────────┐  │
│ │ pen___                 │  │
│ └────────────────────────┘  │
│ ENTER=save  ESC=cancel      │
│ Type: Backspace to delete   │
└─────────────────────────────┘
```

**Features:**
- Orange header for evaluation mode
- Same input functionality as training
- Records true label with predicted result
- Automatically tracks which classifier was active

### Database Management Window (v key)

```
┌─────────────────────────────────┐
│  DATABASE MANAGEMENT            │
│  Total samples: 15              │
│  ┌──────────────────────────┐   │
│  │ pen (5 samples)          │◄─ Selected (blue)
│  │ knife (3 samples)        │   │
│  │ comb (3 samples)         │   │
│  │ notebook (2 samples)     │   │
│  │ keys (2 samples)         │   │
│  └──────────────────────────┘   │
│                                  │
│  Controls:                       │
│  UP/DOWN - Navigate              │
│  D - Delete selected label       │
│  R - Rename selected label       │
│  C - Clear entire database       │
│  ESC - Close                     │
└─────────────────────────────────┘
```

**Features:**
- View all labels with sample counts
- Arrow key navigation
- Selected item highlighted in blue
- Delete with confirmation dialog
- Rename with text input dialog
- Clear all with confirmation
- Automatic database reload

**Delete Confirmation:**
```
┌─────────────────────────────┐
│  CONFIRM DELETE             │
│                             │
│  Delete all 'pen' samples?  │
│                             │
│  Y - Yes, delete            │
│  N - Cancel                 │
└─────────────────────────────┘
```

**Rename Dialog:**
```
┌─────────────────────────────┐
│  RENAME LABEL               │
│  Current: pen               │
│  New label:                 │
│  ┌──────────────────────┐   │
│  │ pencil___            │   │
│  └──────────────────────┘   │
│  ENTER - Confirm            │
│  ESC - Cancel               │
└─────────────────────────────┘
```

### Confusion Matrix Comparison Window (x key)

```
┌────────────────────────────────────────────────┐
│  CONFUSION MATRIX COMPARISON                   │
│  Side-by-Side Classifier Performance           │
│                                                 │
│  ┌──────────────┐    ┌──────────────┐         │
│  │   BASELINE   │    │  EIGENSPACE  │         │
│  │              │    │              │         │
│  │   5×5 Grid   │    │   5×5 Grid   │         │
│  │   Colored    │    │   Colored    │         │
│  │   Cells      │    │   Cells      │         │
│  │              │    │              │         │
│  │ Samples: 15  │    │ Samples: 15  │         │
│  │ Acc: 93.3%   │    │ Acc: 86.7%   │         │
│  └──────────────┘    └──────────────┘         │
│                                                 │
│  Press 'S' to save screenshots  |  ESC to close│
└────────────────────────────────────────────────┘
```

**Features:**
- Side-by-side comparison (or single matrix if only one classifier has data)
- Each matrix labeled with classifier name
- Color-coded cells:
  - Green diagonal (correct classifications)
  - Red off-diagonal (misclassifications)
  - Gray for zero counts
- Cell values with percentages
- Accuracy displayed for each classifier
- Press 'S' to save 3 screenshots

**Screenshot Save Confirmation:**
```
┌─────────────────────────────┐
│        SAVED!               │
│                             │
│     3 files saved           │
│                             │
│ confusion_matrix_           │
│ comparison_20251028...jpg   │
└─────────────────────────────┘
```

**Files saved:**
1. `confusion_matrix_baseline_TIMESTAMP.jpg`
2. `confusion_matrix_eigenspace_TIMESTAMP.jpg`
3. `confusion_matrix_comparison_TIMESTAMP.jpg`

### Error Dialogs

All errors shown in GUI (no console monitoring needed):

```
┌─────────────────────────────┐
│  Training Error             │
│                             │
│  No regions detected!       │
│                             │
│  Place an object in view    │
│  and try again.             │
│                             │
│      ┌────┐                 │
│      │ OK │                 │
│      └────┘                 │
└─────────────────────────────┘
```

**Error types handled:**
- No regions detected (training/evaluation)
- Database empty (classification)
- Eigenspace not built
- No embeddings (eigenspace classification)
- No evaluation results
- Multiple regions detected (info dialog)

### Info Dialogs

Success confirmations and notifications:

```
┌─────────────────────────────┐
│  Eigenspace Built           │
│                             │
│  Eigenspace created         │
│  successfully!              │
│                             │
│      ┌────┐                 │
│      │ OK │                 │
│      └────┘                 │
└─────────────────────────────┘
```

## Typical Usage Patterns

### For Training:
1. Watch **Workflow Section** - shows what step you're on
2. Check **System Status** - confirms samples are being saved
3. Monitor **Regions Detected** - ensures object is visible
4. Use **visual dialogs** for all input (no console)

### For Classification:
1. Enable modes with 'c' and/or 'E' keys
2. Watch **System Status** indicators turn green
3. Monitor **Last Classification** for results
4. Check **Regions Detected** to ensure object is segmented
5. View both results in grid cells 7 and 8

### For Database Management:
1. Press 'v' to open manager
2. Navigate with arrow keys
3. Delete, rename, or clear as needed
4. ESC to close (automatic reload)

### For Performance Evaluation:
1. Enable classifier(s)
2. Press 'e' to record each test
3. Press 'x' to view comparison
4. Press 'S' to save screenshots

### For Parameter Tuning:
1. Adjust parameters with keyboard
2. Watch **Parameters Section** update in real-time
3. See immediate effect in grid cells
4. Document optimal values from panel for report

### For Debugging:
1. Check **Workflow Section** - which steps are complete?
2. Check **System Status** - are classifiers loaded?
3. Check **Regions Detected** - is object being segmented?
4. Check **Parameters** - are thresholds reasonable?
5. Watch for **GUI error dialogs** - clear, actionable messages

## Keyboard Shortcuts Quick Reference

**Training:**
- `n` - Train baseline (adds to Training Samples count)
- `b` - Build eigenspace (turns on "Eigenspace Built" indicator)
- `T` - Train eigenspace (adds to Embeddings count)

**Classification:**
- `c` - Toggle baseline (watch "Baseline Classifier" indicator)
- `E` - Toggle eigenspace (watch "Eigenspace Classifier" indicator)

**Database:**
- `v` - Open database manager (view, delete, rename)

**Views:**
- `t`, `m`, `r`, `o`, `f` - Toggle views (watch grid cells)

**Analysis:**
- `e` - Record evaluation (opens dialog)
- `x` - Show confusion matrix comparison
- `z` - Visualize embeddings in 2D
- `p` - Print features to console

**Parameters:**
- `+/-`, `d`, `a`, `[/]`, `{/}`, `</>`, `u/U` - Adjust (watch Parameters section)

**Utilities:**
- `s` - Save frames
- `l` - Load static image
- `q` - Quit

## 2D Embedding Visualization ('z' key)

Visualizes eigenspace embeddings in 2D space using PCA projection:

```
┌──────────────────────────────────────┐
│ Eigenspace Embeddings - 2D Projection│
│                                      │
│  Second PC                           │
│   ▲                                  │
│   │    ● ● compass                   │
│   │  ● ●  cookie                     │
│   │        ●                         │
│   │      ● ● ● key                   │
│   │          ●                       │
│   └────────────────► First PC        │
│                                      │
│  Legend:                             │
│  ● compass  ● cookie  ● key          │
│  ● pen      ● scissors               │
│                                      │
│  Press 'S' to save | ESC to close    │
└──────────────────────────────────────┘
```

**Features:**
- Projects high-dimensional (20D) embeddings to 2D for visualization
- Each point = one embedding
- Color-coded by object label
- Shows how well objects cluster in eigenspace
- Helps diagnose classification issues
- Press 'S' to save plot as image

**Use cases:**
- Verify eigenspace separation
- Identify confused object pairs (close in 2D space)
- Validate training quality
- Generate report figures
- Understand why classifications succeed/fail

**Requirements:**
- Must have embeddings (press 'T' to train first)
- Loads from embedding_db.yml
- Minimum 2 embeddings needed

## Static Image Loading ('l' key)

Load any image file for testing without needing a camera:

```
┌─────────────────────────────┐
│  LOAD IMAGE                 │
│  Enter image path:          │
│  ┌──────────────────────┐   │
│  │ ../test_db/train/    │   │
│  │ compass01.png___     │   │
│  └──────────────────────┘   │
│  ENTER - Load               │
│  ESC - Cancel               │
└─────────────────────────────┘
```

**Usage:**
1. Press 'l'
2. Type path to image (relative to bin/, e.g., `../image_db/train/key01.png`)
3. Press ENTER - system switches from camera to static image
4. Process normally - all features work
5. Press 'l' with empty path to return to camera

**Use cases:**
- Test batch images in interactive mode
- Debug specific problematic images
- Train from pre-captured images
- Compare with batch mode results

## Advantages of Unified GUI

### For Users:
- ✅ **Single window** - No managing 9 separate windows
- ✅ **Organized layout** - Grid keeps everything aligned
- ✅ **Quick overview** - See entire pipeline at a glance
- ✅ **Easy screenshots** - One capture shows complete system state
- ✅ **Visual input** - No console interruption, GUI dialogs for all input
- ✅ **Complete reference** - All keyboard shortcuts visible in Controls panel
- ✅ **Error handling** - Clear GUI dialogs instead of console messages
- ✅ **Database management** - Easy visual interface for editing
- ✅ **Professional** - Looks like production software

### For Training:
- ✅ **GUI dialogs** - Type labels in popup windows
- ✅ **Visual feedback** - See typed text before confirming
- ✅ **Error prevention** - ESC to cancel if you make a mistake
- ✅ **No console switching** - Stay focused on video
- ✅ **Progress tracking** - Watch sample counts increase
- ✅ **Workflow guidance** - Follow green indicators
- ✅ **Database editing** - Fix mistakes without manual CSV editing

### For Classification:
- ✅ **Side-by-side comparison** - Baseline and eigenspace in adjacent cells
- ✅ **Color-coded results** - Green vs orange, easy to distinguish
- ✅ **Bounding boxes** - Clear visual indication of detected objects
- ✅ **Confidence display** - Percentage + distance shown
- ✅ **Real-time updates** - See classifications as objects move
- ✅ **Matrix comparison** - Side-by-side performance analysis

### For Demonstrations:
- ✅ **Clean presentation** - Unified, organized interface
- ✅ **Easy to record** - One window captures everything
- ✅ **Clear workflow** - Visual progress indicators guide viewers
- ✅ **Status transparency** - All information visible
- ✅ **Professional appearance** - Grid layout, color-coded panels
- ✅ **Error handling** - No embarrassing console errors

### For Report:
- ✅ **Perfect screenshots** - Grid + controls + status in one image
- ✅ **Documentation** - Shows current configuration and workflow state
- ✅ **Validation** - Proves all steps working correctly
- ✅ **Comparison** - Both methods visible simultaneously
- ✅ **Statistics** - Training counts, detection counts all visible
- ✅ **Confusion matrices** - 3 screenshots (2 individual + 1 comparison)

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

**4. Confusion Matrix Screenshots** (press 'S' in matrix window)
- **Filenames**: 
  - `confusion_matrix_baseline_[timestamp].jpg`
  - `confusion_matrix_eigenspace_[timestamp].jpg`
  - `confusion_matrix_comparison_[timestamp].jpg`
- **Use for**: Performance analysis, report figures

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
- Use database manager ('v') to fix mistakes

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

### Database Management:
- Press 'v' anytime to review training data
- Delete bad samples immediately
- Rename labels to fix typos
- Clear all to start fresh

### Error Handling:
- All errors show in GUI dialogs
- Read error messages carefully
- Follow suggested fixes
- No need to monitor console

### For Demos/Presentations:
- All information visible in single window
- No need to arrange multiple windows
- Professional grid layout impresses viewers
- Easy to explain workflow using visual indicators
- Status panel shows system is working correctly
- No embarrassing console errors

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

**Error message in console instead of GUI:**
- This shouldn't happen - all errors now show in GUI
- Report if you see console-only errors

**Classification not appearing:**
- Check Status panel: Are classifiers green?
- Verify database has samples: Check "Samples" count
- For eigenspace: Verify "● Built" is green
- Error dialog will explain if something is wrong

**Workflow steps not turning green:**
- Train baseline first (Step 1) - press 'n' at least once
- Build eigenspace (Step 2) - press 'b' after training
- Train eigenspace (Step 3) - press 'T' at least once  
- Enable classification (Step 4) - press 'c' and/or 'E'

**Database manager shows empty:**
- Train some samples first with 'n' key
- Check if object_db.csv exists in data/ folder
- Dialog will inform if database is empty

**Confusion matrix doesn't show:**
- Record evaluations first with 'e' key
- Need at least one evaluation result
- Error dialog will explain if no results found

## Summary

The unified GUI transforms the object recognition system into a professional, easy-to-use application:

- **Single window** contains everything
- **Visual dialogs** for all user input
- **Grid layout** shows all processing stages
- **Two-column panel** organizes controls and information
- **Real-time feedback** on all actions
- **Professional presentation** perfect for academic demonstrations
- **Database management** for easy editing
- **Error handling** with clear GUI dialogs
- **Confusion matrix comparison** for performance analysis

No more juggling windows, monitoring console, or editing CSV files - everything is visual and organized! 🎯