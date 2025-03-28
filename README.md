# Aseprite Scripts Collection

A collection of utility scripts for [Aseprite](https://www.aseprite.org/) that enhance animation workflow.

## Unique Cel Batch Editor

Because anchors and joints for pixel art is too much work. Edit multiple identical drawings across an animation at once, while maintaining their relative positions.

### Before/After:

![Before batch editing](batchedit-demo-1.gif)
![After batch editing](batchedit-demo-2.gif)

242 frame animation, 33 frames edited.

### Purpose

This script identifies unique drawings (cels) in an animation layer, allowing you to edit them all at once. Perfect for:

- Fixing mistakes that appear in multiple frames
- Adjusting details across an entire animation
- Adding elements to repeated drawings
- Fine-tuning character details consistently

### Features

- Automatically detects unique drawings, even if they appear in multiple frames and are shifted
- Creates separate editing and output layers, preserving your original artwork
- Relative position of every cel are saved, so you can shift everything equally by a given amount if you wanted to
- Uses underscore prefixed naming (`_Editing - layername`, `_Applied - layername`) to clearly mark utility layers that shouldn't be exported in something like AsepriteWizard
- Layers are preserved if you want to return and make tweaks at any stage

### How to Use

1. **Select a layer** containing animation frames
2. **Run the script** via Aseprite's Scripts menu
3. **Click "Prepare Batch Edit Layer"** - this creates a temporary `_Editing - [layername]` layer with each unique drawing
4. **Edit your drawings** on the editing layer (you can move them, modify them, etc.)
5. **Click "Apply Batch Edits"** - changes are applied to a new `_Applied - [layername]` layer

**Tip:** Use "Dim Other Layers" for better focus while editing.

### Installation

1. Download `batch_edit.lua`
2. In Aseprite, go to File > Scripts > Open Scripts Folder
3. Copy the script into the opened folder
4. Restart Aseprite or use File > Scripts > Rescan Scripts Folder
5. Run via File > Scripts > batch_edit

### Notes

- Works best with simple animations with many reused frames
- Underscore-prefixed layers (`_Editing`, `_Applied`) are created to prevent them from being exported by other plugins
- All edits are applied to a new layer, keeping your original artwork intact

---