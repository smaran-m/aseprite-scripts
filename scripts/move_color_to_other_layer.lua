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
  for i, layer in ipairs(parentLayers) do
    local name = layer.name
    local path

    if prefix == "" then
      path = name
    else
      path = prefix .. " / " .. name
    end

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

if #layers < 2 then
  app.alert("The sprite needs at least two drawable layers.")
  return
end

local defaultSource = 1
local defaultDestination = math.min(2, #layers)

if app.activeLayer then
  for i, layer in ipairs(layers) do
    if layer == app.activeLayer then
      defaultSource = i

      if i < #layers then
        defaultDestination = i + 1
      elseif i > 1 then
        defaultDestination = i - 1
      end

      break
    end
  end
end

local dlg = Dialog {
  title = "Move Color Between Layers"
}

dlg:combobox {
  id = "source",
  label = "Source:",
  options = layerLabels,
  option = layerLabels[defaultSource]
}

dlg:combobox {
  id = "destination",
  label = "Destination:",
  options = layerLabels,
  option = layerLabels[defaultDestination]
}

dlg:color {
  id = "color",
  label = "Color:",
  color = app.fgColor
}

dlg:separator()

dlg:button {
  id = "ok",
  text = "Move"
}

dlg:button {
  id = "cancel",
  text = "Cancel"
}

dlg:show()

local data = dlg.data

if not data.ok then
  return
end

local function getLayerIndex(label)
  for i, value in ipairs(layerLabels) do
    if value == label then
      return i
    end
  end

  return nil
end

local sourceIndex = getLayerIndex(data.source)
local destinationIndex = getLayerIndex(data.destination)

if not sourceIndex or not destinationIndex then
  app.alert("Could not resolve the selected layers.")
  return
end

local sourceLayer = layers[sourceIndex]
local destinationLayer = layers[destinationIndex]

if sourceLayer == destinationLayer then
  app.alert("Source and destination layers must be different.")
  return
end

if sourceLayer.isBackground or destinationLayer.isBackground then
  app.alert(
    "Background layers are not supported.\n" ..
    "Convert them to normal layers first."
  )
  return
end

local selectedColor = data.color

local targetPixel = app.pixelColor.rgba(
  selectedColor.red,
  selectedColor.green,
  selectedColor.blue,
  selectedColor.alpha
)

local transparentPixel = app.pixelColor.rgba(0, 0, 0, 0)

local movedPixelCount = 0
local affectedFrames = 0

app.transaction("Move Color Between Layers", function()

  for _, frame in ipairs(sprite.frames) do

    local sourceCel = sourceLayer:cel(frame)

    if sourceCel then
      local sourceImage = sourceCel.image
      local sourcePosition = sourceCel.position

      local newSourceImage = sourceImage:clone()

      local movedPixels = {}

      local minX = nil
      local minY = nil
      local maxX = nil
      local maxY = nil

      for y = 0, sourceImage.height - 1 do
        for x = 0, sourceImage.width - 1 do

          local pixel = sourceImage:getPixel(x, y)

          if pixel == targetPixel then

            local canvasX = sourcePosition.x + x
            local canvasY = sourcePosition.y + y

            table.insert(movedPixels, {
              x = canvasX,
              y = canvasY,
              pixel = pixel
            })

            newSourceImage:drawPixel(
              x,
              y,
              transparentPixel
            )

            if not minX or canvasX < minX then minX = canvasX end
            if not minY or canvasY < minY then minY = canvasY end
            if not maxX or canvasX > maxX then maxX = canvasX end
            if not maxY or canvasY > maxY then maxY = canvasY end
          end
        end
      end

      if #movedPixels > 0 then

        local destinationCel = destinationLayer:cel(frame)

        if destinationCel then
          local b = destinationCel.bounds

          if b.x < minX then minX = b.x end
          if b.y < minY then minY = b.y end

          local right = b.x + b.width - 1
          local bottom = b.y + b.height - 1

          if right > maxX then maxX = right end
          if bottom > maxY then maxY = bottom end
        end

        local width = maxX - minX + 1
        local height = maxY - minY + 1

        local spec = ImageSpec {
          width = width,
          height = height,
          colorMode = sprite.colorMode
        }

        local destinationImage = Image(spec)

        if destinationCel then
          local dp = destinationCel.position

          destinationImage:drawImage(
            destinationCel.image,
            Point(
              dp.x - minX,
              dp.y - minY
            )
          )
        end

        for _, p in ipairs(movedPixels) do
          destinationImage:drawPixel(
            p.x - minX,
            p.y - minY,
            p.pixel
          )
        end

        sourceCel.image = newSourceImage

        if destinationCel then
          destinationCel.image = destinationImage
          destinationCel.position = Point(minX, minY)
        else
          sprite:newCel(
            destinationLayer,
            frame,
            destinationImage,
            Point(minX, minY)
          )
        end

        movedPixelCount = movedPixelCount + #movedPixels
        affectedFrames = affectedFrames + 1
      end
    end
  end
end)

app.refresh()

app.alert(
  string.format(
    "Done.\n\nMoved %d pixels across %d frames.",
    movedPixelCount,
    affectedFrames
  )
)
