# Skin pipeline (R&D)

Experiments in carrying an alternate skin, painted on a few frames, onto every frame of a pixel-art moveset. Test case: a 128×128 knight with ~1,250 cels per moveset across sword, staff and fists movesets.

No generative AI. The only learned model is a scikit-learn ExtraTrees classifier trained on the artist's own cels; it can only output colours it has seen in them.

![Base knight and four skins, each painted on one pose](images/skin-pipeline-input.png)
![Those skins carried onto the walk cycle](images/skin-pipeline-walk.gif)

*Top: the base pose and four skins painted on it. Bottom: the walk cycle, predicted from those single paintings. No frame of the walk was painted.*

## How it works

```mermaid
flowchart LR
    A[Painted examples<br/>base cel + skin cel] --> L[Lookup<br/>base shade → skin colour]
    A --> F[Forest<br/>per-pixel classifier]
    A --> R[Rigid copy<br/>shift / flip / rotate]
    B[Base cel to skin] --> L --> F
    B --> R
    F --> M{Rigid fit<br/>within 5%?}
    R --> M
    M -- yes --> O1[Painted cel placed,<br/>forest fills the misfit]
    M -- no --> O2[Forest output]
    O1 --> T[Flag pixels with<br/>confidence < 0.6]
    O2 --> T
```

Per layer and per unique base cel:

| Stage | What it does |
|---|---|
| Lookup | Majority vote of skin colour per base shade. Exact, no ML. |
| Forest | Per-pixel ExtraTrees. Features: 7×7 window of base shades, lookup colour and confidence, signed distance to the outline, position relative to the part's centroid, bounding box and main axis, part size and elongation. Trained with flips and ±30° rotations. May paint 3 px outside the base outline (new shape). |
| Rigid copy | If a painted example's base matches the target base after shift, flip or rotation (48 orientations, then ±2 px) within 5% mismatch, the painted cel is copied in that pose. |
| Triage | Pixels below 0.6 confidence are flagged red for the artist. |

`--no-forest` runs lookup and rigid copies only, with no ML.

## Results

Each skin was learned from one painted pose and applied to all 447 frames of the sword moveset. There is no ground truth for other poses yet, so these numbers are self-checks.

| Skin | Pixels flagged | Forest error on its own example (torso) |
|---|---|---|
| Cape and chainmail | 19% | 2% |
| Olive plate | 21% | 2% |
| Hooded robe | — | ~20% |
| Tunic | 7% | 19% |

- **Works well:** limbs, hands, shield and weapon (mostly recolour and rigid copies).
- **Struggles:** new shapes on torso and head (capes, hoods, skirts).
- **Without the forest:** 65–90% of the forest's pixels are reproduced. Anything outside the base outline and any detail inside a single base shade is lost.
- **More painted frames:** they mostly help rigid parts. Rigid-copy coverage of the offhand layer goes from 57 to 307 of 447 frames with five more painted frames; limbs barely change.

**Leg detailing** (`fists_legs.py`): apply finished leg detail to two-tone draft legs. Held-out sword legs, pixels wrong:

| Method | Left leg | Right leg |
|---|---|---|
| Checker script alone | 32.7% | 32.8% |
| Bands rule (stripes from the knee, dark rim) | 21.4% | 19.8% |
| Forest | 8.4% | 6.6% |

The forest is most accurate but speckled; the bands rule looks cleaner.

## Usage

Needs Python 3.10+ with numpy, scipy, scikit-learn and Pillow (`pip install numpy scipy scikit-learn Pillow`). Run from the repo root. Inputs are never modified; each run checks their SHA-256 before and after.

```
python -m skin_assistant.experiments.skintest_bakeoff --skins 1 2 3 4
python -m skin_assistant.experiments.skintest_bakeoff --skins 4 --tags idle,walk --no-forest
python -m skin_assistant.experiments.make_template --masters a.aseprite b.aseprite --frames 6
python -m skin_assistant.experiments.skintest_bakeoff --skins 4 --template painted-template.aseprite
python -m skin_assistant.experiments.fists_legs --curve
```

| Script | Purpose |
|---|---|
| `skintest_bakeoff.py` | The pipeline. Writes per-layer PNGs, GIFs and ablation sheets (lookup → forest → full → flags). |
| `make_template.py` | Writes a template `.aseprite`: the N frames least like the painted pose (across all given movesets), the base in a locked group and an empty `skin` group above it. |
| `fists_legs.py` | The leg-detailing experiment. |

**Template workflow:**
1. Paint one skin on the template's `skin` layers.
2. Run with `--template` and `--skins N` for that same skin.
3. Read the two scores it prints: each template frame predicted from the original pose alone, then from all the other painted frames (leave-one-out).

The template picks frames by farthest-point sampling over per-layer shapes. It skips smear frames (any layer over 2.5× its usual size) and frames showing under half the character.

## Limits

- The `.aseprite` reader handles compressed and linked cels only (no raw or tilemap cels).
- The template writes every cel at z-index 0.
- With one painted pose, the forest over-trusts the lookup feature; more painted frames fix this.
- Flags from all layers are combined, so a flag can show on a pixel hidden by an upper layer.
- New layers added to the template's `skin` group are kept but not learned.
