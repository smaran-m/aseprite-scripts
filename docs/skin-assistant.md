# Skin assistant plugin (R&D)

`skin_assistant.lua` is an Aseprite panel for reskinning one layer at a time. It finds each unique drawing on the layer, asks the artist to draw the skin on one, and offers the closest finished drawing as an editable base for the next. Python does the analysis; no ML.

Superseded in testing by the [skin pipeline](skin-pipeline.md), which predicts the skin rather than retrieving finished drawings. In artist testing only 24 of 652 retrieved bases were used unchanged.

## How it works

```mermaid
sequenceDiagram
    participant A as Artist
    participant L as skin_assistant.lua
    participant P as Python backend
    L->>L: Copy source to a new skin_work workspace
    L->>P: Unique-cel PNGs + manifest
    P->>P: Snapshot source, describe and rank cels
    P-->>L: Next cel + best finished base
    A->>L: Draw / correct, then Record & Next
    L->>P: New result PNG
    P->>P: Record provenance, re-rank
    P-->>L: Next cel
```

- **Lua** owns Aseprite objects, layers and the panel. **Python** owns files, source snapshots, descriptors, ranking and provenance.
- Each recorded result is pasted onto every frame where that drawing occurs, keeping each occurrence's position, opacity and z-index.
- Bases are ranked by how many pixels the artist had to change on earlier bases, measured independent of position.

## Safety

- The source file is never saved or modified. Work happens in a copy under a new `skin_work/` folder; Python checks the source's SHA-256, size and mtime before and after each step.
- Every result is written to a new PNG first, so the result layer can be rebuilt after a crash.
- Assistant layers carry ownership metadata (owner, workspace, session, role). Nothing is replaced or deleted unless all of it matches.
- **Record & Next** is a single Aseprite undo step; if the backend cannot follow an undo, the document change is reversed too.
- State is written atomically (temp file, fsync, replace).

## Use

1. Keep `skin_assistant.lua`, `skin_assistant_cli.py` and `skin_assistant/` together. Python 3.10+, no packages needed.
2. Open a saved sprite, select one image layer, run the script.
3. **Safe Start** asks for the Python executable once.
4. **Analyze Layer**, paint on `SA Edit - <layer>`, **Record & Next**. Repeat.
5. **Finish Layer** removes temporary layers and keeps `SA Result - <layer>`.

Work reports are written to `metadata/manual_work_report.csv` in each layer's session folder.

## Limits

- On Windows, the Python call goes through `os.execute()`, so a console window can flash during Analyze and Record.
- Bases are copies of finished drawings: no new structure, no mirror matching, no position learning.
- Contour-spline warping was tried and over-deformed small cels; it is kept only as an offline experiment (`experiments/spline_predictions.py`, `contour-evaluate` CLI command).

Tests (synthetic fixtures only): `python -m unittest discover`.
