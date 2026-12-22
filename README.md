# Aseprite Scripts

Lua scripts for [Aseprite](https://www.aseprite.org/) animation work.

| Script | What it does |
|---|---|
| [`batch_edit.lua`](scripts/batch_edit.lua) | Edit every unique drawing on a layer at once, across the whole animation |
| [`layer_pattern_applier.lua`](scripts/layer_pattern_applier.lua) | Replace one colour on a layer with a repeating pattern, on every frame |
| [`move_color_to_other_layer.lua`](scripts/move_color_to_other_layer.lua) | Move every pixel of one colour from one layer to another, on every frame |

## Install

1. Download the script from [`scripts/`](scripts/).
2. In Aseprite: **File > Scripts > Open Scripts Folder**, and copy it in.
3. **File > Scripts > Rescan Scripts Folder**, then run it from **File > Scripts**.

## Batch edit

Finds each unique drawing on a layer, including copies that were moved, and lays them out for editing. Your edits are then written back to every frame where that drawing appears, at its original position.

![Before batch editing](docs/images/batch-edit-before.gif)
![After batch editing](docs/images/batch-edit-after.gif)

*242-frame animation, 33 frames edited.*

1. Select a layer and run the script.
2. **Prepare Batch Edit Layer** creates `_Editing - <layer>` with one copy of each unique drawing.
3. Edit those drawings. **Dim Other Layers** helps focus.
4. **Apply Batch Edits** writes the result to `_Applied - <layer>`.

The original layer is never changed. The `_` prefix keeps the helper layers out of exporters such as AsepriteWizard.

## Layer pattern applier

Replaces one exact colour on a layer with an N×N pattern you draw in the dialog: left-click paints, right-click keeps the original colour. The pattern is aligned to the canvas, not the cel, so it stays put as cels move between frames. **Checker** fills a checkerboard. RGB sprites only.

## Move colour to other layer

Moves every pixel of a chosen colour from a source layer to a destination layer on every frame, keeping canvas positions. Layers inside groups are listed. RGB sprites only.

## Experimental: skin pipeline

Work in progress on carrying an alternate skin, painted on a few frames, onto a whole moveset. No generative AI; the only learned model is a small classifier trained on the artist's own cels.

![Base knight and four skins, each painted on one pose](docs/images/skin-pipeline-input.png)
![Those skins carried onto the walk cycle](docs/images/skin-pipeline-walk.gif)

*Each skin was painted on one pose (top); the walk cycle (bottom) is predicted.*
