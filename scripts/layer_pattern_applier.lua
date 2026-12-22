local sprite = app.activeSprite

if not sprite then
  app.alert("No sprite is open.")
  return
end

if sprite.colorMode ~= ColorMode.RGB then
  app.alert("This script currently supports RGB sprites only.")
  return
end

local layers = {}
local layerLabels = {}

local function collectLayers(parentLayers, prefix)
  for _, layer in ipairs(parentLayers) do
    local path =
      prefix == ""
      and layer.name
      or (prefix .. " / " .. layer.name)

    if layer.isGroup then
      collectLayers(layer.layers, path)
    elseif not layer.isReference then
      table.insert(layers, layer)
      table.insert(
        layerLabels,
        string.format("%s  [%d]", path, #layers)
      )
    end
  end
end

collectLayers(sprite.layers, "")

if #layers == 0 then
  app.alert("No drawable layers were found.")
  return
end

local defaultLayer = 1

if app.activeLayer then
  for i, layer in ipairs(layers) do
    if layer == app.activeLayer then
      defaultLayer = i
      break
    end
  end
end

local MAX_SIZE = 16
local patternSize = 4

local pattern = {}

local function initializePattern()
  pattern = {}

  for y = 1, MAX_SIZE do
    pattern[y] = {}

    for x = 1, MAX_SIZE do
      pattern[y][x] = nil
    end
  end
end

initializePattern()

local CANVAS_SIZE = 320
local PADDING = 6

local dlg

local function getCellAt(mx, my)
  local usable = CANVAS_SIZE - PADDING * 2
  local cellSize = usable / patternSize

  local x =
    math.floor((mx - PADDING) / cellSize) + 1

  local y =
    math.floor((my - PADDING) / cellSize) + 1

  if x < 1 or
     x > patternSize or
     y < 1 or
     y > patternSize then
    return nil, nil
  end

  return x, y
end

local function copyColor(c)
  return Color {
    r = c.red,
    g = c.green,
    b = c.blue,
    a = c.alpha
  }
end

local function clearPattern()
  for y = 1, patternSize do
    for x = 1, patternSize do
      pattern[y][x] = nil
    end
  end

  dlg:repaint()
end

local function fillPattern()
  local color = copyColor(dlg.data.patternColor)

  for y = 1, patternSize do
    for x = 1, patternSize do
      pattern[y][x] = copyColor(color)
    end
  end

  dlg:repaint()
end

local function checkerPattern()
  local color = copyColor(dlg.data.patternColor)

  for y = 1, patternSize do
    for x = 1, patternSize do
      if (x + y) % 2 == 0 then
        pattern[y][x] = copyColor(color)
      else
        pattern[y][x] = nil
      end
    end
  end

  dlg:repaint()
end

dlg = Dialog {
  title = "Replace Color With Pattern"
}

dlg:combobox {
  id = "layer",
  label = "Layer:",
  options = layerLabels,
  option = layerLabels[defaultLayer]
}

dlg:color {
  id = "targetColor",
  label = "Replace:",
  color = app.fgColor
}

dlg:slider {
  id = "size",
  label = "Pattern Size:",
  min = 1,
  max = MAX_SIZE,
  value = patternSize,

  onchange = function()
    patternSize = dlg.data.size
    dlg:repaint()
  end
}

dlg:separator {
  text = "Pattern Editor"
}

dlg:color {
  id = "patternColor",
  label = "Paint Color:",
  color = app.bgColor
}

dlg:canvas {
  id = "editor",
  width = CANVAS_SIZE,
  height = CANVAS_SIZE,
  autoscaling = true,

  onpaint = function(ev)
    local gc = ev.context

    gc.antialias = false

    local usable =
      CANVAS_SIZE - PADDING * 2

    local cellSize =
      usable / patternSize

    local targetColor =
      dlg.data.targetColor

    for y = 1, patternSize do
      for x = 1, patternSize do

        local x1 =
          math.floor(
            PADDING +
            (x - 1) * cellSize
          )

        local y1 =
          math.floor(
            PADDING +
            (y - 1) * cellSize
          )

        local x2 =
          math.floor(
            PADDING +
            x * cellSize
          )

        local y2 =
          math.floor(
            PADDING +
            y * cellSize
          )

        local rect =
          Rectangle(
            x1,
            y1,
            x2 - x1,
            y2 - y1
          )

        local cellColor =
          pattern[y][x]

        if cellColor then
          gc.color = cellColor
          gc:fillRect(rect)
        else
          gc.color = targetColor
          gc:fillRect(rect)

          gc.color = Color {
            r = 80,
            g = 80,
            b = 80,
            a = 255
          }

          gc.strokeWidth = 1

          gc:strokeRect(rect)
        end

        gc.color = Color {
          r = 70,
          g = 70,
          b = 70,
          a = 255
        }

        gc.strokeWidth = 1
        gc:strokeRect(rect)
      end
    end

    gc.color = Color {
      r = 180,
      g = 180,
      b = 180,
      a = 255
    }

    gc.strokeWidth = 1

    gc:strokeRect(
      Rectangle(
        PADDING,
        PADDING,
        usable,
        usable
      )
    )
  end,

  onmousedown = function(ev)
    local x, y =
      getCellAt(ev.x, ev.y)

    if not x then
      return
    end

    if ev.button == MouseButton.LEFT then
      pattern[y][x] =
        copyColor(dlg.data.patternColor)

    elseif ev.button == MouseButton.RIGHT then
      pattern[y][x] = nil
    end

    dlg:repaint()
  end,

  onmousemove = function(ev)
    if not ev.button then
      return
    end

    local x, y =
      getCellAt(ev.x, ev.y)

    if not x then
      return
    end

    if ev.button == MouseButton.LEFT then
      pattern[y][x] =
        copyColor(dlg.data.patternColor)

      dlg:repaint()

    elseif ev.button == MouseButton.RIGHT then
      pattern[y][x] = nil
      dlg:repaint()
    end
  end
}

dlg:button {
  text = "Fill",
  onclick = fillPattern
}

dlg:button {
  text = "Checker",
  onclick = checkerPattern
}

dlg:button {
  text = "Clear",
  onclick = clearPattern
}

dlg:separator()

dlg:button {
  id = "apply",
  text = "Apply"
}

dlg:button {
  id = "cancel",
  text = "Cancel"
}

dlg:show {
  autoscrollbars = true
}

local data = dlg.data

if not data.apply then
  return
end

local selectedLayer = nil

for i, label in ipairs(layerLabels) do
  if label == data.layer then
    selectedLayer = layers[i]
    break
  end
end

if not selectedLayer then
  app.alert("Could not find selected layer.")
  return
end

if selectedLayer.isBackground then
  app.alert(
    "Background layers are not supported.\n" ..
    "Convert it to a normal layer first."
  )
  return
end

local target = data.targetColor

local targetPixel =
  app.pixelColor.rgba(
    target.red,
    target.green,
    target.blue,
    target.alpha
  )

local function colorToPixel(color)
  return app.pixelColor.rgba(
    color.red,
    color.green,
    color.blue,
    color.alpha
  )
end

local changedPixels = 0
local changedFrames = 0

app.transaction(
  "Replace Color With Pattern",
  function()

    for _, frame in ipairs(sprite.frames) do

      local cel =
        selectedLayer:cel(frame)

      if cel then

        local sourceImage =
          cel.image

        local image =
          sourceImage:clone()

        local celX =
          cel.position.x

        local celY =
          cel.position.y

        local frameChanged =
          false

        for it in image:pixels() do

          if it() == targetPixel then

            local canvasX =
              celX + it.x

            local canvasY =
              celY + it.y

            local px =
              (canvasX % patternSize) + 1

            local py =
              (canvasY % patternSize) + 1

            local replacement =
              pattern[py][px]

            if replacement then
              it(
                colorToPixel(
                  replacement
                )
              )

              changedPixels =
                changedPixels + 1

              frameChanged =
                true
            end
          end
        end

        if frameChanged then
          cel.image = image
          changedFrames =
            changedFrames + 1
        end
      end
    end
  end
)

app.refresh()

app.alert(
  string.format(
    "Done.\n\nChanged %d pixels across %d frames.",
    changedPixels,
    changedFrames
  )
)
