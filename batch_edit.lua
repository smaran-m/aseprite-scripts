-- Unique Cel Batch Editor for Aseprite
-- Goal: Identify unique drawings on a layer, allow batch editing on a temporary layer,
--       and apply edits non-destructively to a new layer, preserving relative positioning.

--region Configuration
local DIM_OPACITY = 64 -- Opacity for dimmed layers (0-255)
local STATIC_BATCH_LAYER_NAME = "_BATCH_EDIT"
local APPLIED_LAYER_PREFIX = "_Applied - " -- Using underscore prefix for safety
--endregion

--region Utility Functions

--- Calculates a string hash based on image dimensions, color mode, and pixel data.
-- @param img The Aseprite Image object.
-- @return string A hash string representing the image content, or "nil" if img is nil.
local function hashImage(img)
    if not img then return "nil" end

    local B = nil
    local success, bytesModuleOrError = pcall(require, "bytes")

    if success and bytesModuleOrError then
      B = bytesModuleOrError
      local bufSize = (img.width * img.height * 4) + 12
      if img.width == 0 or img.height == 0 then bufSize = 12 end
      local buf = B.new(bufSize)
      buf:write_uint32(img.width or 0)
      buf:write_uint32(img.height or 0)
      buf:write_uint32(img.colorMode or 0)
      if img.width > 0 and img.height > 0 then
          for y = 0, img.height-1 do
              for x = 0, img.width-1 do
                  buf:write_uint32(img:getPixel(x,y))
              end
          end
      end
      return buf:string()
    else
      if not success then
        print("Warning: Error requiring 'bytes' module: " .. tostring(bytesModuleOrError) .. ". Using slower image hashing.")
      else
        -- This warning is expected on older Aseprite versions
        -- print("Warning: 'bytes' module not found (likely Aseprite version < 1.3). Using slower image hashing.")
      end
      local pixels = {}
      local header = string.format("%d|%d|%d|", img.width or 0, img.height or 0, img.colorMode or 0)
      if img.width and img.height and img.width > 0 and img.height > 0 then
        for y = 0, img.height - 1 do
            for x = 0, img.width - 1 do
                table.insert(pixels, img:getPixel(x, y))
            end
        end
      end
      return header .. table.concat(pixels, ",")
    end
end


--- Finds a layer within a sprite by its exact name.
-- @param sprite The Aseprite Sprite object.
-- @param name The exact name of the layer to find.
-- @return Layer The found layer object, or nil if not found.
local function findLayerByName(sprite, name)
  if not sprite or not name then return nil end
  for _, layer in ipairs(sprite.layers) do
    -- Check if layer is still valid before accessing name
    if layer and layer.name == name then
      return layer
    end
  end
  return nil
end

--- Safely deletes a layer from a sprite if it exists.
-- @param sprite The Aseprite Sprite object.
-- @param layer The Layer object to delete, or nil.
local function safeDeleteLayer(sprite, layer)
  if sprite and layer and layer.sprite == sprite then
    local found = false
    for _, l in ipairs(sprite.layers) do
        if l == layer then
            found = true
            break
        end
    end
    if found then
        local layerName = layer.name
        sprite:deleteLayer(layer)
        print("Deleted layer: " .. layerName)
    else
        -- Don't print warning if layer object was valid but just not in the list anymore
        -- print("Layer already deleted or not found in sprite's current layers: " .. (layer.name or "unknown"))
    end
  elseif layer then
     print("Layer provided to safeDeleteLayer does not belong to the expected sprite or is invalid.")
  end
end

--- Shows a confirmation dialog to the user.
-- @param title The title of the dialog.
-- @param text The message to display.
-- @return boolean True if the user clicked "Yes", false otherwise.
local function confirmDialog(title, text)
    local confirmDlg = Dialog(title)
    confirmDlg:label{ text = text }
    confirmDlg:button{ id="yes", text="&Yes", focus=true }
    confirmDlg:button{ id="no", text="&No" }
    confirmDlg:show{ wait = true }
    return confirmDlg.data.yes ~= nil
end

--- Shows a simple confirmation for replacing a layer.
-- @param layerName The name of the layer to be replaced.
-- @return boolean True if the user confirms replacement, false otherwise.
local function confirmReplace(layerName)
  return confirmDialog("Confirm Replace", string.format("Layer '%s' already exists.\nThis will delete any previous edits on it.\nDo you want to delete it and continue?", layerName))
end
--endregion

--region Core Logic Functions

--- Analyzes the selected layer to find unique images and their occurrences.
-- @param sprite The Aseprite Sprite object.
-- @param layer The target Layer object.
-- @return table The imageGroups map, or nil if error. table The count of unique images.
local function analyzeLayer(sprite, layer)
  if not sprite or not layer then return nil, 0 end

  local imageGroups = {}
  print("Analyzing layer: " .. layer.name)
  local celCount = 0

  for frameIndex = 1, #sprite.frames do
    local cel = layer:cel(frameIndex)
    if cel and cel.image then
      celCount = celCount + 1
      local img = cel.image
      local pos = cel.position
      local hash = hashImage(img)

      if hash ~= "nil" then
        if not imageGroups[hash] then
          imageGroups[hash] = {
            hash = hash,
            representativeImage = img:clone(),
            occurrences = { { frame = frameIndex, position = pos } }
          }
        else
          table.insert(imageGroups[hash].occurrences, { frame = frameIndex, position = pos })
        end
      end
    end
  end
  local uniqueCount = 0
  for _ in pairs(imageGroups) do uniqueCount = uniqueCount + 1 end
  print(string.format("Analysis complete. Processed %d cels. Found %d unique images.", celCount, uniqueCount))
  return imageGroups, uniqueCount
end

--- Stores the current opacity of visible layers.
-- @param sprite The Aseprite Sprite object.
-- @param excludeLayer Optional: A Layer object to exclude from dimming/storing.
-- @return table A map where keys are Layer objects and values are their original opacities.
local function storeOpacities(sprite, excludeLayer)
  local originalOpacities = {}
  if not sprite then return originalOpacities end
  for _, l in ipairs(sprite.layers) do
    if l and l.sprite == sprite and l.isVisible and l ~= excludeLayer and l.opacity > 0 then
      originalOpacities[l] = l.opacity
    end
  end
  return originalOpacities
end

--- Restores layer opacities from a stored map.
-- @param sprite The Aseprite Sprite object.
-- @param originalOpacities The map returned by storeOpacities.
local function restoreOpacities(sprite, originalOpacities)
  if not sprite or not originalOpacities then return end
  print("Restoring opacities...")
  local restoredCount = 0
  for layer, opacity in pairs(originalOpacities) do
     if layer and layer.sprite == sprite then
        local found = false
        for _, l in ipairs(sprite.layers) do if l == layer then found = true break end end
        if found then
            if type(opacity) == "number" and opacity >= 0 and opacity <= 255 then
                layer.opacity = opacity
                restoredCount = restoredCount + 1
            else
                print("Warning: Invalid opacity value stored for layer " .. layer.name)
            end
        else
             -- Warning is less useful if the layer was intentionally deleted
             -- print("Warning: Layer " .. (layer.name or "unknown") .. " not found during opacity restore.")
        end
     else
         -- print("Warning: Invalid layer object encountered during opacity restore.")
     end
  end
  print(string.format("Attempted to restore opacity for %d layers.", restoredCount))
end

--- Dims layers based on a stored opacity map.
-- @param sprite The Aseprite Sprite object.
-- @param originalOpacities The map returned by storeOpacities.
-- @param dimLevel The opacity level to set dimmed layers to (0-255).
local function dimLayers(sprite, originalOpacities, dimLevel)
    if not sprite or not originalOpacities then return end
    print("Dimming layers...")
    local dimmedCount = 0
    for layer, _ in pairs(originalOpacities) do
        if layer and layer.sprite == sprite then
            local found = false
            for _, l in ipairs(sprite.layers) do if l == layer then found = true break end end
            if found then
                layer.opacity = dimLevel
                dimmedCount = dimmedCount + 1
            end
        end
    end
    print(string.format("Dimmed %d layers.", dimmedCount))
end


--- Populates the provided Batch Edit Layer.
-- @param sprite The Sprite.
-- @param originalLayer The original target layer.
-- @param imageGroups The result from analyzeLayer.
-- @param batchLayer The Layer object to populate.
-- @return table batchFrameMap or nil, number imagesAdded
local function populateBatchEditLayer(sprite, originalLayer, imageGroups, batchLayer)
    if not batchLayer then
        print("Error: populateBatchEditLayer called with nil batchLayer")
        return nil, 0
    end

    local batchFrameMap = {}
    local batchFrameIndex = 1
    local firstOrigFrameForContext = 1
    local imagesAdded = 0

    print("Populating Batch Edit Layer: " .. batchLayer.name)
    for hash, groupData in pairs(imageGroups) do
        if groupData and groupData.occurrences and #groupData.occurrences > 0 then
            local firstOccurrence = groupData.occurrences[1]
            local initialPos = firstOccurrence.position
            if groupData.representativeImage then
                 local clonedImage = groupData.representativeImage:clone()
                 local cel = sprite:newCel(batchLayer, batchFrameIndex, clonedImage, initialPos)
                 if not cel then
                     print(string.format("Warning: Failed to create cel on batch layer at frame %d", batchFrameIndex))
                     goto continue_loop
                 end

                 batchFrameMap[batchFrameIndex] = { hash = hash, initialPos = initialPos, originalFrame = firstOccurrence.frame }

                 if imagesAdded == 0 then firstOrigFrameForContext = firstOccurrence.frame end
                 imagesAdded = imagesAdded + 1
                 batchFrameIndex = batchFrameIndex + 1
             else
                 print("Warning: Invalid representative image for hash " .. hash)
            end
        else
             print("Warning: Image group with hash " .. hash .. " has no occurrences or is invalid.")
        end
        ::continue_loop::
    end

    if imagesAdded == 0 then
        app.alert("No unique images found or could be added to the batch layer.")
        return nil, 0
    end

    print("Batch Edit Layer populated with " .. imagesAdded .. " images.")
    batchLayer.isVisible = true
    if originalLayer and originalLayer.sprite == sprite then originalLayer.isVisible = false end
    app.activeLayer = batchLayer

    local contextFrameNumber = firstOrigFrameForContext
    local editFrameNumber = 1

    if contextFrameNumber >= 1 and contextFrameNumber <= #sprite.frames then
        app.frame = contextFrameNumber
        print(string.format("Set context frame to %d.", contextFrameNumber))
        app.refresh()
        app.frame = editFrameNumber
        print("Set active frame to 1 for editing.")
    else
         print("Warning: Invalid original context frame number " .. contextFrameNumber .. ". Setting active frame to 1.")
         app.frame = editFrameNumber
    end

    return batchFrameMap, imagesAdded
end -- End of populateBatchEditLayer


--- Applies edits from the Batch Edit Layer to a new Applied Layer.
-- @param sprite The Sprite.
-- @param batchLayer The temporary Batch Edit Layer object.
-- @param outputLayerName The desired name for the output layer.
-- @param imageGroups The original analysis result.
-- @param batchFrameMap The map linking batch frames to original data.
-- @return Layer The created outputLayer, or nil if error.
local function applyBatchEdits(sprite, batchLayer, outputLayerName, imageGroups, batchFrameMap)
    if not sprite or not batchLayer or batchLayer.sprite ~= sprite or not imageGroups or not batchFrameMap then
        app.alert("Cannot apply edits: Missing required data or invalid batch layer.")
        return nil
    end

    local existingLayer = findLayerByName(sprite, outputLayerName)
    if existingLayer then
        if not confirmReplace(outputLayerName) then
            app.alert("Operation cancelled.")
            return nil
        end
        safeDeleteLayer(sprite, existingLayer)
    end

    print("Creating Applied Layer...")
    local outputLayer = sprite:newLayer() -- Create layer first
    if not outputLayer then
        app.alert("Failed to create applied layer object.")
        return nil
    end
    outputLayer.name = outputLayerName -- Set name after creation
    print("Set applied layer name to: " .. outputLayer.name)


    local originalLayerName = string.gsub(outputLayerName, APPLIED_LAYER_PREFIX, "")
    local originalLayer = findLayerByName(sprite, originalLayerName)
    if originalLayer then
       outputLayer.stackIndex = originalLayer.stackIndex + 1
    else
       local currentBatchLayer = findLayerByName(sprite, batchLayer.name)
       if currentBatchLayer then
            outputLayer.stackIndex = currentBatchLayer.stackIndex + 1
       else
            print("Warning: Cannot determine optimal position for applied layer, placing at top.")
            outputLayer.stackIndex = #sprite.layers
       end
    end

    print("Applying edits...")
    local editsAppliedCount = 0
    local celsCreatedCount = 0

    local maxBatchFrame = 0
    for i = 1, #sprite.frames do
        if batchLayer:cel(i) then maxBatchFrame = i else break end
    end

    if maxBatchFrame == 0 then
         app.alert("Batch layer '" .. batchLayer.name .. "' appears empty. Nothing to apply.")
         safeDeleteLayer(sprite, outputLayer)
         return nil
    end
    print(string.format("Processing %d frames from batch layer '%s'.", maxBatchFrame, batchLayer.name))

    -- Start transaction for applying edits (makes undo faster)
    app.transaction(function()
        for batchFrameIndex = 1, maxBatchFrame do
            local mapping = batchFrameMap[batchFrameIndex]
            local editedCel = batchLayer:cel(batchFrameIndex)

            if mapping and editedCel and editedCel.image then
                local editedImage = editedCel.image
                local finalBatchPos = editedCel.position
                local initialBatchPos = mapping.initialPos
                local originalHash = mapping.hash

                if not initialBatchPos or type(initialBatchPos.x) ~= "number" or type(initialBatchPos.y) ~= "number" then
                    print(string.format("Warning: Invalid initial position data for batch frame %d. Skipping.", batchFrameIndex))
                    goto continue_loop_apply -- Use different label
                end
                if not finalBatchPos or type(finalBatchPos.x) ~= "number" or type(finalBatchPos.y) ~= "number" then
                    print(string.format("Warning: Invalid final position data for edited cel on batch frame %d. Skipping.", batchFrameIndex))
                    goto continue_loop_apply
                end

                local deltaX = finalBatchPos.x - initialBatchPos.x
                local deltaY = finalBatchPos.y - initialBatchPos.y

                local groupData = imageGroups[originalHash]
                if groupData and groupData.occurrences then
                    editsAppliedCount = editsAppliedCount + 1

                    for _, occ in ipairs(groupData.occurrences) do
                        local originalPos = occ.position
                        if originalPos and type(originalPos.x) == "number" and type(originalPos.y) == "number" then
                            local newPosX = originalPos.x + deltaX
                            local newPosY = originalPos.y + deltaY
                            local newPosition = { x = newPosX, y = newPosY }

                            local newCel = sprite:newCel(outputLayer, occ.frame, editedImage, newPosition)
                            if newCel then
                               celsCreatedCount = celsCreatedCount + 1
                            else
                               print(string.format("Warning: Failed to create output cel at frame %d for hash ...%s", occ.frame, string.sub(originalHash,-6)))
                            end
                        else
                            print(string.format("Warning: Invalid original occurrence position at frame %d for hash ...%s", occ.frame, string.sub(originalHash, -6)))
                        end
                    end
                else
                    print(string.format("Warning: Could not find original image group data for batch frame %d (Hash: ...%s)", batchFrameIndex, string.sub(originalHash,-6)))
                end
            else
               print(string.format("Warning: Skipping batch frame %d. Missing mapping or edited cel/image.", batchFrameIndex))
            end
            ::continue_loop_apply:: -- Unique label for this loop
        end
    end) -- End transaction

    print(string.format("Applied edits for %d unique images, creating %d cels on '%s'.", editsAppliedCount, celsCreatedCount, outputLayerName))
    outputLayer.isVisible = true

    return outputLayer
end

--endregion

--region Main Execution Block

local spr = app.sprite
if not spr then app.alert("No sprite open."); return end

local currentOriginalLayer = app.activeLayer
if not currentOriginalLayer or not currentOriginalLayer.isImage then
    app.alert("Please select a valid image layer before running the script.")
    return
end
local layerStillExists = false
for _, l in ipairs(spr.layers) do if l == currentOriginalLayer then layerStillExists = true break end end
if not layerStillExists then
    app.alert("The selected layer seems to no longer exist in the sprite.")
    return
end

local state = {
    sprite = spr,
    originalLayer = currentOriginalLayer,
    imageGroups = nil,
    uniqueImageCount = 0,
    batchFrameMap = {},
    batchLayer = nil,
    outputLayer = nil,
    originalOpacities = {},
    isDimmed = false
}

local BATCH_LAYER_NAME = STATIC_BATCH_LAYER_NAME
local APPLIED_LAYER_NAME = APPLIED_LAYER_PREFIX .. state.originalLayer.name

state.batchLayer = findLayerByName(state.sprite, BATCH_LAYER_NAME)
state.outputLayer = findLayerByName(state.sprite, APPLIED_LAYER_NAME)

--region Dialog Definition
local dlg = Dialog("Unique Cel Batch Editor")

dlg:label{ label="Target Layer:", text=state.originalLayer.name }
dlg:label{
    id="statusLabel",
    text=string.format("Ready. Found '%s': %s, Found '%s': %s",
             BATCH_LAYER_NAME, (state.batchLayer and "Yes" or "No"),
             APPLIED_LAYER_NAME, (state.outputLayer and "Yes" or "No"))
}
dlg:separator()

-- Prepare Button
dlg:button{
    id="prepareBtn",
    text="Prepare Batch Edit Layer (" .. BATCH_LAYER_NAME .. ")",
    onclick=function()
        local origLayerValid = false
        for _, l in ipairs(state.sprite.layers) do if l == state.originalLayer then origLayerValid = true break end end
        if not origLayerValid then
           app.alert("Original layer is no longer valid.")
           dlg:modify{id="statusLabel", text="Error: Original layer invalid."}
           return
        end

        dlg:modify{id="statusLabel", text="Analyzing layer..."}
        app.refresh()

        local timer
        timer = Timer{
            interval = 0.001,
            ontick = function()
                if timer then timer:stop() end

                local groups, count = analyzeLayer(state.sprite, state.originalLayer)
                if not groups or count == 0 then
                    app.alert("Analysis failed or no unique images found on layer '" .. state.originalLayer.name .. "'.")
                    dlg:modify{id="statusLabel", text="Analysis failed or no unique images."}
                    return
                end
                state.imageGroups = groups
                state.uniqueImageCount = count
                dlg:modify{id="statusLabel", text=string.format("Found %d unique images. Preparing '%s'...", count, BATCH_LAYER_NAME)}
                app.refresh()

                -- Create the layer HERE using the working pattern
                local existingLayer = findLayerByName(state.sprite, BATCH_LAYER_NAME)
                local batchLyr = nil

                if existingLayer then
                    if not confirmReplace(BATCH_LAYER_NAME) then
                        app.alert("Operation cancelled.")
                        dlg:modify{id="statusLabel", text="Operation cancelled."}
                        return
                    end
                    local currentFrame = app.activeFrame
                    local currentLayer = app.activeLayer
                    safeDeleteLayer(state.sprite, existingLayer)
                    if currentFrame and currentFrame.sprite == state.sprite then app.frame = currentFrame.frameNumber end
                    if currentLayer and currentLayer.sprite == state.sprite then app.activeLayer = currentLayer end
                end

                print("Timer Ontick: Creating layer...")
                batchLyr = state.sprite:newLayer() -- Create without name
                if batchLyr then
                    batchLyr.name = BATCH_LAYER_NAME -- Set name AFTER
                    print("Set layer name to: " .. batchLyr.name)
                else
                    app.alert("Failed to create batch layer object!")
                    dlg:modify{id="statusLabel", text="Failed to create batch layer."}
                    return
                end

                print("Timer Ontick: Created layer named: " .. batchLyr.name)
                 -- Position layer
                 if state.originalLayer and state.originalLayer.sprite == state.sprite then
                     local foundOriginal = false
                     for _, l in ipairs(state.sprite.layers) do if l == state.originalLayer then foundOriginal = true break end end
                     -- Place above original layer if found, otherwise place at top
                     if foundOriginal then batchLyr.stackIndex = state.originalLayer.stackIndex + 1
                     else batchLyr.stackIndex = #state.sprite.layers end
                 else
                    batchLyr.stackIndex = #state.sprite.layers
                 end

                state.originalOpacities = storeOpacities(state.sprite, batchLyr)

                -- Populate the created layer
                local batchMap, imagesAdded = populateBatchEditLayer(state.sprite, state.originalLayer, state.imageGroups, batchLyr)

                if batchMap and batchLyr then
                    state.batchFrameMap = batchMap
                    state.batchLayer = batchLyr
                    dlg:modify{id="statusLabel", text=string.format("Layer '%s' ready (%d images). Edit frames 1-%d.", BATCH_LAYER_NAME, imagesAdded, imagesAdded)}
                    dlg:modify{id="prepareBtn", enabled=false}
                    dlg:modify{id="applyBtn", enabled=true}
                    dlg:modify{id="deleteBatchBtn", enabled=true}
                    dlg:modify{id="deleteAppliedBtn", enabled=(state.outputLayer ~= nil)}

                    dimLayers(state.sprite, state.originalOpacities, DIM_OPACITY)
                    state.isDimmed = true
                    dlg:modify{id="dimBtn", text="Restore Opacities"}
                    app.refresh()
                else
                    dlg:modify{id="statusLabel", text="Failed to populate batch layer."}
                    safeDeleteLayer(state.sprite, batchLyr)
                    restoreOpacities(state.sprite, state.originalOpacities)
                    state.originalOpacities = {}
                    state.isDimmed = false
                    dlg:modify{id="dimBtn", text="Dim Other Layers"}
                end
            end
        }
        timer:start()
    end
}

-- Apply Button
dlg:button{
    id="applyBtn",
    text="Apply Batch Edits",
    enabled=(state.batchLayer ~= nil),
    onclick=function()
        local currentBatchLayer = findLayerByName(state.sprite, BATCH_LAYER_NAME)
        if not currentBatchLayer then
             app.alert("Batch layer '".. BATCH_LAYER_NAME .."' not found or invalid. Please Prepare first.")
             state.batchLayer = nil
             dlg:modify{id="applyBtn", enabled=false}
             dlg:modify{id="deleteBatchBtn", enabled=false}
             dlg:modify{id="prepareBtn", enabled=true}
             return
        end
        state.batchLayer = currentBatchLayer

        if not state.imageGroups or not state.batchFrameMap or next(state.batchFrameMap) == nil then
             app.alert("Missing analysis data or batch map is empty. Please Prepare first.")
              dlg:modify{id="applyBtn", enabled=false}
              dlg:modify{id="prepareBtn", enabled=true}
             return
        end

        local currentAppliedLayerName = APPLIED_LAYER_PREFIX .. state.originalLayer.name

        dlg:modify{id="statusLabel", text="Applying edits..."}
        app.refresh()

        local timer
        timer = Timer{
            interval = 0.001,
            ontick=function()
                if timer then timer:stop() end

                if state.isDimmed then
                    restoreOpacities(state.sprite, state.originalOpacities)
                    state.originalOpacities = {}
                    state.isDimmed = false
                    dlg:modify{id="dimBtn", text="Dim Other Layers"}
                end

                local outputLyr = applyBatchEdits(state.sprite, state.batchLayer, currentAppliedLayerName, state.imageGroups, state.batchFrameMap)

                if outputLyr then
                    state.outputLayer = outputLyr
                    dlg:modify{id="statusLabel", text="Edits applied to layer '" .. currentAppliedLayerName .. "'."}
                    dlg:modify{id="applyBtn", enabled=false}
                    dlg:modify{id="prepareBtn", enabled=true}
                    dlg:modify{id="deleteAppliedBtn", enabled=true}

                    if state.batchLayer and state.batchLayer.sprite == state.sprite then state.batchLayer.isVisible = false end
                    local origLayer = findLayerByName(state.sprite, state.originalLayer.name)
                    if origLayer then origLayer.isVisible = true end
                    state.outputLayer.isVisible = true
                    app.activeLayer = state.outputLayer

                else
                    dlg:modify{id="statusLabel", text="Failed to apply edits."}
                    dlg:modify{id="applyBtn", enabled=true}
                end
                app.refresh()
            end
        }
        timer:start()
    end
}

dlg:separator()

-- Dim Button
dlg:button{
    id="dimBtn",
    text= (state.isDimmed and "Restore Opacities" or "Dim Other Layers"),
    onclick=function()
        if state.isDimmed then
            restoreOpacities(state.sprite, state.originalOpacities)
            state.originalOpacities = {}
            state.isDimmed = false
            dlg:modify{id="dimBtn", text="Dim Other Layers"}
            print("Opacities restored by button.")
        else
             local currentBatch = findLayerByName(state.sprite, BATCH_LAYER_NAME)
             local currentOriginal = findLayerByName(state.sprite, state.originalLayer.name)
             local layerToExclude = currentBatch or currentOriginal

            if not layerToExclude then
                print("Warning: Cannot determine layer to exclude for dimming.")
                return
            end

            state.originalOpacities = storeOpacities(state.sprite, layerToExclude)
            dimLayers(state.sprite, state.originalOpacities, DIM_OPACITY)
            state.isDimmed = true
            dlg:modify{id="dimBtn", text="Restore Opacities"}
            print("Layers dimmed by button.")
        end
         app.refresh()
    end
}

-- Delete Batch Button
dlg:button{
    id="deleteBatchBtn",
    text="Delete Batch Layer (".. BATCH_LAYER_NAME ..")",
    enabled=(state.batchLayer ~= nil),
    onclick=function()
        local layerToDelete = findLayerByName(state.sprite, BATCH_LAYER_NAME)
        if layerToDelete then
            if confirmDialog("Confirm Delete", string.format("Delete the layer '%s'?\nAny unsaved edits on it will be lost.", BATCH_LAYER_NAME)) then
                safeDeleteLayer(state.sprite, layerToDelete)
                state.batchLayer = nil
                state.batchFrameMap = {}
                dlg:modify{id="deleteBatchBtn", enabled=false}
                dlg:modify{id="applyBtn", enabled=false}
                dlg:modify{id="prepareBtn", enabled=true}
                dlg:modify{id="statusLabel", text="Batch layer deleted. Ready to Prepare."}
                app.refresh()
            end
        else
            app.alert("Batch layer '" .. BATCH_LAYER_NAME .. "' not found.")
            state.batchLayer = nil
            dlg:modify{id="deleteBatchBtn", enabled=false}
            dlg:modify{id="applyBtn", enabled=false}
            dlg:modify{id="prepareBtn", enabled=true}
        end
    end
}

-- Delete Applied Button
dlg:button{
    id="deleteAppliedBtn",
    text="Delete Applied Layer",
    enabled=(state.outputLayer ~= nil),
    onclick=function()
       local currentAppliedName = APPLIED_LAYER_PREFIX .. state.originalLayer.name
       local layerToDelete = findLayerByName(state.sprite, currentAppliedName)
        if layerToDelete then
            if confirmDialog("Confirm Delete", string.format("Delete the layer '%s'?", currentAppliedName)) then
                safeDeleteLayer(state.sprite, layerToDelete)
                state.outputLayer = nil
                dlg:modify{id="deleteAppliedBtn", enabled=false}
                dlg:modify{id="statusLabel", text="Applied layer deleted."}
                app.refresh()
            end
        else
            app.alert("Applied layer '" .. currentAppliedName .. "' not found.")
            state.outputLayer = nil
            dlg:modify{id="deleteAppliedBtn", enabled=false}
        end
    end
}

dlg:separator()
dlg:button{
    id="closeBtn",
    text="&Close",
    focus=true,
    onclick=function()
        print("Close button clicked.")
        if state.isDimmed then
            print("Restoring opacities on close...")
            restoreOpacities(state.sprite, state.originalOpacities)
            state.originalOpacities = {}
            state.isDimmed = false
            app.refresh()
        end
        dlg:close()
    end
}

-- Show Dialog
print("Showing Unique Cel Batch Editor dialog for layer: " .. state.originalLayer.name)
dlg:show{ wait = false }

--endregion