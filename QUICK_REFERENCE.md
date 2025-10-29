# Quick Reference Card - Object Recognition System

## Launch
```bash
cd src && make && cd ../bin
./objRecognition
```

## Unified GUI Layout (1560×720)

```
┌──────────────┬─────────┬──────────┐
│ VIDEO GRID   │CONTROLS │WORKFLOW+ │
│   (960x720)  │ (300px) │STATUS    │
│              │         │ (300px)  │
│ Orig|Thrs|Cln│ n Train │ ●●○○     │
│ Regn|Anot|Fea│ c Base  │ Steps    │
│ Base|Eign|Emp│ T Train │          │
│ (3x3 grid)   │ E Eigen │ Params   │
│              │ + more  │ Stats    │
└──────────────┴─────────┴──────────┘
```

## Essential Keys (Training & Classification)

| Key | Action | Dialog? | Result |
|-----|--------|---------|--------|
| `n` | Train baseline | ✅ Yes | Saves 7-feature vector |
| `c` | Enable baseline | No | GREEN labels in cell 7 |
| `b` | Build eigenspace | No | Creates PCA space |
| `T` | Train eigenspace | ✅ Yes | Saves 20D embedding |
| `E` | Enable eigenspace | No | ORANGE labels in cell 8 |

## Workflow (4 Steps)

1. **Train Baseline** (n key, 3-5 samples per object) → Samples: 15+
2. **Build Eigenspace** (b key) → ● Built turns green
3. **Train Eigenspace** (T key, 1 sample per object) → Embeds: 5
4. **Classify** (c and/or E keys) → See results in grid!

## View Toggles

| Key | Grid Cell | Shows |
|-----|-----------|-------|
| `t` | (0,1) | Binary threshold |
| `m` | (0,2) | Morphologically cleaned |
| `r` | (1,0) | Colored regions |
| `o` | (1,1) | Bounding boxes + info |
| `f` | (1,2) | Orientation axis + OBB |

## Utilities

| Key | Function |
|-----|----------|
| `s` | Save unified GUI + all frames |
| `e` | Record evaluation (opens dialog) |
| `x` | Show confusion matrix |
| `v` | View database |
| `p` | Print features |
| `q` | Quit |

## Parameter Adjustments

| Keys | Adjust | Range |
|------|--------|-------|
| `+/-` | Threshold | 0-255 |
| `d` | Dynamic/Manual | Toggle |
| `a` | Saturation | ON/OFF |
| `[/]` | Morphology Close | 0-21 |
| `{/}` | Morphology Open | 0-21 |
| `</>` | Min Area % | 0.1-10% |
| `u/U` | Unknown Threshold | 0.5-5.0 |

## Status Panel (Right Column)

**Workflow Indicators:**
- ● = Green (completed)
- ○ = Gray (pending)

**Classifier Status:**
- ● Baseline (green when 'c' enabled)
- ● Eigenspace (green when 'E' enabled)
- ● Built (green when eigenspace ready)

**Statistics:**
- Samples: [training database size]
- Embeds: [eigenspace embeddings]
- Regions: [currently detected]
- Last: [most recent classification]

## Classification Display

**Baseline (Cell 7 - GREEN):**
```
pen (92%, d=0.23)
└─┬─┘ └─┬┘  └──┬──┘
  │    │      └─ Scaled Euclidean distance
  │    └──────── Confidence percentage
  └───────────── Predicted label
```

**Eigenspace (Cell 8 - ORANGE):**
```
pen (87%, d=145)
└─┬─┘ └─┬┘  └─┬─┘
  │    │     └─ Sum-squared difference
  │    └─────── Confidence percentage
  └──────────── Predicted label
```

## Training Dialogs (GUI Input)

**Training Mode (n or T):**
```
┌─────────────────────────┐
│   TRAINING MODE         │
│ Enter object label:     │
│ ┌────────────────────┐  │
│ │ pen___             │  │
│ └────────────────────┘  │
│ ENTER=save  ESC=cancel  │
└─────────────────────────┘
```

**Evaluation Mode (e):**
```
┌─────────────────────────┐
│   EVALUATION MODE       │
│ Enter TRUE label:       │
│ ┌────────────────────┐  │
│ │ pen___             │  │
│ └────────────────────┘  │
│ ENTER=save  ESC=cancel  │
└─────────────────────────┘
```

## Object Labels (Your 5 Objects)

1. `pen` - Black pen
2. `knife` - Knife with black handle
3. `comb` - Grey comb
4. `notebook` - Black spiral notebook
5. `keys` - Gold metal keys

## Comparison Checklist

- [ ] Train baseline: 15+ samples (3 per object)
- [ ] Build eigenspace: Press 'b'
- [ ] Train eigenspace: 5 samples (1 per object)
- [ ] Enable both: Press 'c' and 'E'
- [ ] Test all objects: Compare green vs orange
- [ ] Record evaluations: Press 'e' for 15+ test images
- [ ] Generate matrix: Press 'x'
- [ ] Screenshot: Press 's' for unified GUI image

## Files Generated

| File | Created By | Purpose |
|------|-----------|---------|
| `object_db.csv` | 'n' key | Baseline features |
| `train_*.jpg` | 'n' key | Eigenspace training images |
| `eigenspace_*.yml` | 'b' key | PCA eigenspace |
| `embedding_db.yml` | 'T' key | Eigenspace embeddings |
| `evaluation_results.csv` | 'e' key | Confusion matrix data |
| `unified_gui_*.jpg` | 's' key | Complete system screenshot |

## Quick Troubleshooting

| Problem | Solution |
|---------|----------|
| No regions detected | Adjust threshold (+/-) or min area (</ >) |
| Wrong classification | Check distance values, adjust unknown threshold (u/U) |
| Can't build eigenspace | Train baseline first (need 15+ images) |
| Dialog not appearing | Ensure object is visible (check Regions count) |
| Workflow not green | Follow steps in order (1→2→3→4) |

## Report Screenshot Checklist

✅ Unified GUI showing:
- [ ] All workflow steps GREEN
- [ ] Both classifiers active (green indicators)
- [ ] Classification results in cells 7 & 8
- [ ] Training statistics visible (Samples, Embeds)
- [ ] Object correctly classified with confidence %
- [ ] Controls panel showing all shortcuts
- [ ] Professional, complete system view

**One screenshot shows everything!** Perfect for report cover page. 📸

---

**System Ready!** Follow the workflow, use the visual dialogs, and compare both methods in the grid! 🚀