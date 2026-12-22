local OWNER = "pixel-art-skin-assistant"
local VERSION = 1
local RECOMMENDATION_SCHEMA_VERSION = 9
local UI_STATE_SCHEMA_VERSION = 2
local REF_OPACITY = 64
local ROLE_NAMES = {
  reference = "SA Ref",
  prediction = "SA Base",
  edit = "SA Edit",
  result = "SA Result",
  highlight = "SA Context"
}

if not app.isUIAvailable then
  return
end
if not json then
  app.alert("Pixel-Art Skin Assistant requires Aseprite 1.3-rc5 or newer (JSON API).")
  return
end

local scriptSource = debug.getinfo(1, "S").source
local scriptPath = string.sub(scriptSource, 1, 1) == "@" and string.sub(scriptSource, 2) or scriptSource
local scriptDir = app.fs.filePath(scriptPath)
local backendPath = app.fs.joinPath(scriptDir, "skin_assistant_cli.py")

local function defaultPythonExecutable()
  local candidates = {}
  local configured = os.getenv("SKIN_ASSISTANT_PYTHON")
  if configured and configured ~= "" then table.insert(candidates, configured) end
  table.insert(candidates, "C:\\Python313\\python.exe")
  table.insert(candidates, "C:\\Python312\\python.exe")
  table.insert(candidates, "C:\\Python311\\python.exe")
  for _, candidate in ipairs(candidates) do
    if candidate and candidate ~= "" and app.fs.isFile(candidate) then return candidate end
  end
  return "python"
end

local function readJson(path)
  local handle = io.open(path, "rb")
  if not handle then return nil end
  local text = handle:read("*a")
  handle:close()
  local ok, value = pcall(json.decode, text)
  return ok and value or nil
end

local function writeNewJson(path, value)
  if app.fs.isFile(path) then
    error("Refusing to overwrite existing manifest: " .. path)
  end
  local handle, message = io.open(path, "wb")
  if not handle then error("Cannot create manifest: " .. tostring(message)) end
  handle:write(json.encode(value))
  handle:close()
end

local function quote(value)
  value = tostring(value)
  if string.find(value, '"', 1, true) then error("Paths containing quote characters are unsupported.") end
  if app.fs.pathSeparator == "\\" and string.match(value, "^[%w%._%-%:\\\\/]+$") then return value end
  return '"' .. value .. '"'
end

local function runBackend(python, arguments, sessionRoot)
  local command = quote(python) .. " " .. quote(backendPath)
  for _, argument in ipairs(arguments) do command = command .. " " .. quote(argument) end
  local responsePath
  if sessionRoot then
    responsePath = app.fs.joinPath(sessionRoot, "metadata", "backend-response.txt")
    if app.fs.isFile(responsePath) then os.remove(responsePath) end
    command = command .. " > " .. quote(responsePath) .. " 2>&1"
  end
  local ok, why, code = os.execute(command)
  local response
  if responsePath then
    local handle = io.open(responsePath, "rb")
    if handle then
      response = handle:read("*a")
      handle:close()
    end
    os.remove(responsePath)
  end
  if ok == true or ok == 0 then return true, response end
  local detail = "os.execute returned " .. tostring(ok) .. ", " .. tostring(why) .. ", " .. tostring(code) ..
                 "\nCommand: " .. command
  if response and response ~= "" then detail = detail .. "\nBackend message: " .. response end
  return false, detail
end

local function decodeMarker(data)
  if not data or data == "" then return nil end
  local ok, marker = pcall(json.decode, data)
  if ok and marker and marker.owner == OWNER and marker.schema_version == VERSION then return marker end
  return nil
end

local function layerMarker(layer)
  return layer and decodeMarker(layer.data)
end

local function markerMatchesSession(owned, workspaceId, session, role)
  return owned and owned.workspace_id == workspaceId and
         owned.session_id == session.id and owned.session_key == session.key and
         owned.source_layer_path == session.layer_path and
         owned.session_root == session.root and owned.role == role
end

local function isOwnedSessionLayer(layer, workspaceId, session, role)
  return markerMatchesSession(layerMarker(layer), workspaceId, session, role)
end

local function isOwnedSessionCel(cel, workspaceId, session, role, uniqueId)
  local owned = cel and decodeMarker(cel.data) or nil
  return markerMatchesSession(owned, workspaceId, session, role) and
         (uniqueId == nil or owned.unique_id == uniqueId)
end

local function flattenLayers(layers, output, parentPath)
  output = output or {}
  parentPath = parentPath or ""
  for index, layer in ipairs(layers) do
    local path = parentPath == "" and tostring(index) or (parentPath .. "." .. tostring(index))
    table.insert(output, { layer=layer, path=path })
    if layer.isGroup then flattenLayers(layer.layers, output, path) end
  end
  return output
end

local function flattenSourceLayers(layers, output, parentPath)
  output = output or {}
  parentPath = parentPath or ""
  local sourceIndex = 0
  for _, layer in ipairs(layers) do
    if not layerMarker(layer) then
      sourceIndex = sourceIndex + 1
      local path = parentPath == "" and tostring(sourceIndex) or
                   (parentPath .. "." .. tostring(sourceIndex))
      table.insert(output, { layer=layer, path=path })
      if layer.isGroup then flattenSourceLayers(layer.layers, output, path) end
    end
  end
  return output
end

local function findSourceLayerPath(sprite, target)
  for _, entry in ipairs(flattenSourceLayers(sprite.layers)) do
    if entry.layer == target then return entry.path end
  end
  return nil
end

local function resolveSourceLayerPath(sprite, path)
  local layers = sprite.layers
  local current = nil
  for number in string.gmatch(path, "[^.]+") do
    local originals = {}
    for _, layer in ipairs(layers) do
      if not layerMarker(layer) then table.insert(originals, layer) end
    end
    current = originals[tonumber(number)]
    if not current then return nil end
    layers = current.layers
  end
  return current
end

local function snapshotLayers(sprite)
  local result = {}
  for _, entry in ipairs(flattenLayers(sprite.layers)) do
    local layer = entry.layer
    table.insert(result, {
      layer=layer,
      visible=layer.isVisible,
      opacity=layer.opacity,
      editable=layer.isEditable,
      stackIndex=layer.stackIndex
    })
  end
  return result
end

local function liveLayerSet(sprite)
  local result = {}
  for _, entry in ipairs(flattenLayers(sprite.layers)) do result[entry.layer] = true end
  return result
end

local function restoreLayers(snapshot)
  local live = app.sprite and liveLayerSet(app.sprite) or {}
  for _, state in ipairs(snapshot or {}) do
    local layer = state.layer
    if layer and live[layer] then
      if layer.isVisible ~= state.visible then layer.isVisible = state.visible end
      if state.opacity ~= nil and layer.opacity ~= nil and layer.opacity ~= state.opacity then
        layer.opacity = state.opacity
      end
      if layer.isEditable ~= state.editable then layer.isEditable = state.editable end
      if layer.stackIndex ~= state.stackIndex then
        error("Layer stack changed during save; refusing unsafe restoration.")
      end
    end
  end
end

local function currentTag(sprite, frameNumber)
  local names = {}
  for _, tag in ipairs(sprite.tags) do
    if frameNumber >= tag.fromFrame.frameNumber and frameNumber <= tag.toFrame.frameNumber then
      table.insert(names, tag.name)
    end
  end
  return #names > 0 and table.concat(names, ", ") or nil
end

local function hashImage(image)
  if not image then return "nil" end
  return tostring(image.width) .. "x" .. tostring(image.height) .. ":" ..
         tostring(image.colorMode) .. ":" .. image.bytes
end

local function nextAvailableFile(directory, stem, extension)
  local index = 0
  while true do
    local suffix = index == 0 and "" or ("_" .. tostring(index))
    local path = app.fs.joinPath(directory, stem .. suffix .. extension)
    if not app.fs.isFile(path) and not app.fs.isDirectory(path) then return path end
    index = index + 1
  end
end

local function ensureDirectories(root)
  for _, name in ipairs({ "input", "metadata", "examples", "previews", "cache" }) do
    local path = app.fs.joinPath(root, name)
    if not app.fs.isDirectory(path) and not app.fs.makeAllDirectories(path) then
      error("Cannot create assistant output directory: " .. path)
    end
  end
end

local function sessionLayerName(role, targetName)
  return ROLE_NAMES[role] .. " - " .. targetName
end

local function findOwnedLayer(sprite, workspaceId, session, role)
  for _, entry in ipairs(flattenLayers(sprite.layers)) do
    if isOwnedSessionLayer(entry.layer, workspaceId, session, role) then return entry.layer end
  end
  return nil
end

local function findOrCreateOwnedLayer(sprite, workspaceId, session, role, targetName)
  for _, entry in ipairs(flattenLayers(sprite.layers)) do
    if isOwnedSessionLayer(entry.layer, workspaceId, session, role) then
      if role ~= "result" or #entry.layer.cels == 0 then
        entry.layer.name = sessionLayerName(role, targetName)
      end
      return entry.layer
    end
  end
  if session.legacy then
    for _, entry in ipairs(flattenLayers(sprite.layers)) do
      local owned = layerMarker(entry.layer)
      if owned and owned.workspace_id == workspaceId and owned.role == role and not owned.session_id then
        entry.layer.data = json.encode({
          owner=OWNER, schema_version=VERSION, workspace_id=workspaceId,
          session_id=session.id, session_key=session.key, session_root=session.root,
          source_layer_path=session.layer_path, role=role
        })
        entry.layer.name = sessionLayerName(role, targetName)
        if role == "result" then
          for _, cel in ipairs(entry.layer.cels) do
            local celOwner = decodeMarker(cel.data)
            if celOwner and celOwner.workspace_id == workspaceId and celOwner.role == "result" and not celOwner.session_id then
              celOwner.session_id = session.id
              celOwner.session_key = session.key
              celOwner.session_root = session.root
              celOwner.source_layer_path = session.layer_path
              cel.data = json.encode(celOwner)
            end
          end
        end
        return entry.layer
      end
    end
  end
  local desired = sessionLayerName(role, targetName)
  local used = {}
  for _, entry in ipairs(flattenLayers(sprite.layers)) do used[entry.layer.name] = true end
  local name, suffix = desired, 1
  while used[name] do
    name = desired .. "_" .. tostring(suffix)
    suffix = suffix + 1
  end
  local layer = sprite:newLayer()
  layer.name = name
  layer.data = json.encode({
    owner=OWNER, schema_version=VERSION, workspace_id=workspaceId,
    session_id=session.id, session_key=session.key, session_root=session.root,
    source_layer_path=session.layer_path, role=role
  })
  return layer
end

local function placeWorkingLayersAboveSource(target, orderedTopToBottom)
  app.transaction("Place Skin Assistant layers", function()
    for _, layer in ipairs(orderedTopToBottom) do
      if layer.parent ~= target.parent then layer.parent = target.parent end
      layer.stackIndex = target.stackIndex + 1
    end
  end)
end

local function clearOwnedLayer(sprite, layer, workspaceId, session, role)
  if not isOwnedSessionLayer(layer, workspaceId, session, role) or layer.sprite ~= sprite then
    error("Refusing to clear a layer without matching assistant ownership metadata.")
  end
  local cels = {}
  for _, cel in ipairs(layer.cels) do table.insert(cels, cel) end
  for _, cel in ipairs(cels) do sprite:deleteCel(cel) end
end

local function safeSessionStem(name, path)
  local stem = string.gsub(string.lower(name or "layer"), "[^%w%-_]+", "-")
  stem = string.gsub(stem, "^-+", "")
  stem = string.gsub(stem, "-+$", "")
  if stem == "" then stem = "layer" end
  return stem .. "-" .. string.gsub(path, "[^%w]+", "_")
end

local function makeSession(marker, layer)
  if layerMarker(layer) then
    error("Select an original copied source layer, not an assistant-generated layer.")
  end
  local path = findSourceLayerPath(layer.sprite, layer)
  if not path then error("Cannot identify the selected source layer.") end
  local legacy = path == marker.source_layer_path
  local key = safeSessionStem(layer.name, path)
  local id = marker.workspace_id .. "::source::" .. key
  local root = marker.assistant_root
  if not legacy then
    root = app.fs.joinPath(root, "layers", key)
  end
  local function rootBelongsToSession(candidate)
    local candidateState = app.fs.joinPath(candidate, "metadata", "state.json")
    if not app.fs.isFile(candidateState) then return true end
    local existing = readJson(candidateState)
    return existing and existing.workspace_id == id
  end
  if not rootBelongsToSession(root) then
    legacy = false
    local stableBase = app.fs.joinPath(marker.assistant_root, "layers", key .. "-stable")
    root = stableBase
    local suffix = 1
    while not rootBelongsToSession(root) do
      root = stableBase .. "-" .. tostring(suffix)
      suffix = suffix + 1
    end
  end
  return {
    id=id,
    key=key,
    root=root,
    layer_path=path,
    layer_name=layer.name,
    legacy=legacy
  }
end

local function prepareWorkspace(source, sourceLayer, pythonExecutable)
  local existingMarker = decodeMarker(source.data)
  if existingMarker then
    if source.filename == existingMarker.source_asset_path then
      error("Workspace marker points at its own source path; refusing to continue.")
    end
    if not sourceLayer or not sourceLayer.isImage then error("Select one image layer.") end
    local selectedOwner = layerMarker(sourceLayer)
    if selectedOwner then
      error("Select the original copied source layer, not an assistant-generated or renamed result layer.")
    end
    local session = makeSession(existingMarker, sourceLayer)
    ensureDirectories(session.root)
    local guardPath = app.fs.joinPath(session.root, "metadata", "source_guard.json")
    if not app.fs.isFile(guardPath) then
      local guardOk, guardError = runBackend(pythonExecutable, {
        "guard", "--source", existingMarker.source_asset_path, "--output-dir", session.root
      }, session.root)
      if not guardOk then error("Could not establish this layer's source guard.\n\n" .. tostring(guardError)) end
    end
    existingMarker.backend_python = pythonExecutable
    existingMarker.layer_identity_version = 2
    source.data = json.encode(existingMarker)
    return source, sourceLayer, existingMarker, session
  end
  if source.filename == "" or not app.fs.isFile(source.filename) then
    error("Save the source asset first. The assistant will only work from a stable read-only file.")
  end
  if source.isModified then
    error("The source has unsaved changes. Save or discard them before starting so the guarded file and workspace agree.")
  end
  local layerPath = findSourceLayerPath(source, sourceLayer)
  if not layerPath then error("Cannot identify the selected layer.") end
  local sourcePath = app.fs.normalizePath(source.filename)
  local sourceDirectory = app.fs.filePath(sourcePath)
  local workDirectory = app.fs.joinPath(sourceDirectory, "skin_work")
  if not app.fs.isDirectory(workDirectory) and not app.fs.makeAllDirectories(workDirectory) then
    error("Cannot create workspace directory: " .. workDirectory)
  end
  local workspacePath = nextAvailableFile(workDirectory, app.fs.fileTitle(sourcePath) .. "_skin_WORKING", ".aseprite")
  if app.fs.normalizePath(workspacePath) == sourcePath then error("Workspace path equals source path.") end
  local workspaceId = app.fs.fileTitle(workspacePath) .. "-" .. tostring(os.time())
  local assistantRoot = app.fs.joinPath(workDirectory, ".skin-assistant", workspaceId)
  ensureDirectories(assistantRoot)

  local guardOk, guardError = runBackend(
    pythonExecutable,
    { "guard", "--source", sourcePath, "--output-dir", assistantRoot },
    assistantRoot
  )
  if not guardOk then
    error("Could not establish the pre-workspace source immutability guard. No workspace was created.\n\n" .. tostring(guardError))
  end

  local workspace = Sprite(source)
  local marker = {
    owner=OWNER,
    schema_version=VERSION,
    workspace_id=workspaceId,
    source_asset_path=sourcePath,
    workspace_file=workspacePath,
    assistant_root=assistantRoot,
    source_layer_path=layerPath,
    layer_identity_version=2,
    backend_python=pythonExecutable
  }
  workspace.data = json.encode(marker)
  local saved, saveError = pcall(function() workspace:saveAs(workspacePath) end)
  if not saved or not app.fs.isFile(workspacePath) then
    error("Failed to create workspace copy: " .. tostring(saveError))
  end
  local workspaceLayer = resolveSourceLayerPath(workspace, layerPath)
  if not workspaceLayer or not workspaceLayer.isImage then error("Selected layer was not preserved in workspace copy.") end
  return workspace, workspaceLayer, marker, makeSession(marker, workspaceLayer)
end

local function extractUniqueCels(workspace, targetLayer, session)
  local groupsByHash, ordered = {}, {}

  for frameNumber = 1, #workspace.frames do
    local cel = targetLayer:cel(frameNumber)
    if cel and cel.image and not cel.image:isEmpty() then
      local cropBounds = cel.image:shrinkBounds()
      local crop = Image(cel.image, cropBounds)
      local key = hashImage(crop)
      local group = groupsByHash[key]
      if not group then
        local id = string.format("u%04d", #ordered + 1)
        local pngPath = nextAvailableFile(app.fs.joinPath(session.root, "input"), id, ".png")
        if workspace.colorMode == ColorMode.INDEXED then
          crop:saveAs{ filename=pngPath, palette=workspace.palettes[1] }
        else
          crop:saveAs(pngPath)
        end
        group = {
          id=id,
          source_png=pngPath,
          bbox={ x=cel.position.x + cropBounds.x, y=cel.position.y + cropBounds.y, width=crop.width, height=crop.height },
          occurrences={},
          representativeImage=crop
        }
        groupsByHash[key] = group
        table.insert(ordered, group)
      end
      local cropPosition = { x=cel.position.x + cropBounds.x, y=cel.position.y + cropBounds.y }
      table.insert(group.occurrences, {
        frame=frameNumber,
        position=cropPosition,
        cel_opacity=cel.opacity,
        cel_z_index=cel.zIndex,
        tag=currentTag(workspace, frameNumber)
      })
    end
  end
  return ordered
end

local function manifestGroups(groups)
  local result = {}
  for _, group in ipairs(groups) do
    table.insert(result, {
      id=group.id,
      source_png=group.source_png,
      bbox=group.bbox,
      occurrences=group.occurrences
    })
  end
  return result
end

local source = app.sprite
local selectedLayer = app.layer
if not source or not selectedLayer or not selectedLayer.isImage then
  app.alert("Open a saved sprite and select one semantic image layer.")
  return
end

local configuredPython
local existingWorkspaceMarker = decodeMarker(source.data)
if existingWorkspaceMarker and existingWorkspaceMarker.backend_python and
   existingWorkspaceMarker.backend_python ~= "" then
  configuredPython = existingWorkspaceMarker.backend_python
else
  local startDialog = Dialog("Pixel-Art Skin Assistant - Safe Start")
  startDialog:label{ text="Choose Python before the source guard and workspace are created." }
  startDialog:file{
    id="python",
    title="Select Python executable",
    filename=defaultPythonExecutable(),
    open=true,
    entry=true
  }
  startDialog:button{ id="start", text="Start Safely", focus=true }
  startDialog:button{ id="cancel", text="Cancel" }
  startDialog:show{ wait=true }
  if not startDialog.data.start then return end
  configuredPython = startDialog.data.python
  if not configuredPython or configuredPython == "" then
    app.alert("Choose a Python executable. No files were changed.")
    return
  end
end

local initialOk, workspace, targetLayer, marker, session = pcall(prepareWorkspace, source, selectedLayer, configuredPython)
if not initialOk then app.alert("Safety check stopped the assistant:\n" .. tostring(workspace)); return end
app.sprite = workspace

local baseline = snapshotLayers(workspace)
local groups = extractUniqueCels(workspace, targetLayer, session)
if #groups == 0 then app.alert("The selected layer has no non-empty cels."); return end
local groupById = {}
for _, group in ipairs(groups) do groupById[group.id] = group end

local layers = {
  reference=findOrCreateOwnedLayer(workspace, marker.workspace_id, session, "reference", targetLayer.name),
  edit=findOrCreateOwnedLayer(workspace, marker.workspace_id, session, "edit", targetLayer.name),
  result=findOrCreateOwnedLayer(workspace, marker.workspace_id, session, "result", targetLayer.name),
  prediction=findOwnedLayer(workspace, marker.workspace_id, session, "prediction"),
  highlight=findOwnedLayer(workspace, marker.workspace_id, session, "highlight")
}
placeWorkingLayersAboveSource(targetLayer, { layers.edit, layers.result, layers.reference })
layers.reference.opacity = REF_OPACITY
layers.edit.opacity = 255
layers.result.opacity = 255
layers.reference.isEditable = false
layers.result.isEditable = false
if layers.prediction then layers.prediction.isVisible = false end
if layers.highlight then layers.highlight.isVisible = false end
for _, entry in ipairs(baseline) do entry.layer.isEditable = false end
layers.edit.isEditable = true

local state = {
  python=marker.backend_python or configuredPython,
  metadata=nil,
  current=nil,
  currentPrediction=nil,
  includeBasePixels=false,
  currentMode=nil,
  currentInitialEditHash=nil,
  currentInitialEditPosition=nil,
  recordBusy=false,
  recordUnlockTimer=nil,
  historySyncBusy=false,
  historyListener=nil,
  recoveryChanges=0,
}

local function statePath()
  return app.fs.joinPath(session.root, "metadata", "state.json")
end

local function uiStatePath()
  return app.fs.joinPath(session.root, "metadata", "ui_state.json")
end

local function loadState()
  state.metadata = readJson(uiStatePath())
  if app.fs.isFile(statePath()) and
     (not state.metadata or state.metadata.ui_state_schema_version ~= UI_STATE_SCHEMA_VERSION) then
    local ok, projectionError = runBackend(
      state.python, { "ui-state", "--state", statePath() }, session.root
    )
    if not ok then error("Could not create the compact UI state.\n\n" .. tostring(projectionError)) end
    state.metadata = readJson(uiStatePath())
  end
  if state.metadata and
     (not state.metadata.completion or
      state.metadata.recommendation_schema_version ~= RECOMMENDATION_SCHEMA_VERSION) then
    local ok, refreshError = runBackend(
      state.python, { "refresh", "--state", statePath() }, session.root
    )
    if not ok then error("Could not migrate the existing layer analysis.\n\n" .. tostring(refreshError)) end
    state.metadata = readJson(uiStatePath())
  end
  if state.metadata and
     (state.metadata.workspace_id ~= session.id or
      not state.metadata.semantic_layer or
      state.metadata.semantic_layer.path ~= session.layer_path) then
    error("Existing analysis belongs to a different source-layer session; no result cels were touched.")
  end
  return state.metadata
end

local function restoreSourceVisuals()
  local live = liveLayerSet(workspace)
  for _, entry in ipairs(baseline) do
    local layer = entry.layer
    if layer and live[layer] and not layerMarker(layer) then
      if layer.isVisible ~= entry.visible then layer.isVisible = entry.visible end
      if entry.opacity ~= nil and layer.opacity ~= nil and layer.opacity ~= entry.opacity then
        layer.opacity = entry.opacity
      end
      if layer.isEditable ~= entry.editable then layer.isEditable = entry.editable end
    end
  end
end

local function saveWorkspaceSafely()
  if workspace.filename ~= marker.workspace_file then
    return false, "Workspace filename no longer matches its ownership marker."
  end
  local current = snapshotLayers(workspace)
  restoreSourceVisuals()
  local saved, saveError = pcall(function()
    workspace:saveAs(marker.workspace_file)
  end)
  restoreLayers(current)
  return saved, saveError
end

local function clearWorkingCels()
  clearOwnedLayer(workspace, layers.reference, marker.workspace_id, session, "reference")
  clearOwnedLayer(workspace, layers.edit, marker.workspace_id, session, "edit")
  if layers.prediction then
    clearOwnedLayer(workspace, layers.prediction, marker.workspace_id, session, "prediction")
  end
  if layers.highlight then
    clearOwnedLayer(workspace, layers.highlight, marker.workspace_id, session, "highlight")
  end
  state.currentPrediction = nil
end

local dlg
local function updateProgressLabels()
  if not dlg or not state.metadata then return end
  local completion = state.metadata.completion
  if completion then
    dlg:modify{ id="completionLabel", text=string.format("%d/%d unique, %d/%d frame occurrences",
      completion.completed_unique_cels, completion.total_unique_cels,
      completion.completed_occurrences, completion.total_occurrences) }
  end
end

local function currentEditIsPristine()
  if not state.current or not state.currentInitialEditHash or not state.currentInitialEditPosition then return false end
  local occurrence = state.current.occurrences[1]
  local cel = layers.edit:cel(occurrence.frame)
  return cel and hashImage(cel.image) == state.currentInitialEditHash and
         cel.position.x == state.currentInitialEditPosition.x and
         cel.position.y == state.currentInitialEditPosition.y
end

local function updateLabels()
  if not dlg then return end
  local group = state.current
  if not group then
    dlg:modify{ id="requestLabel", text="No current request" }
    dlg:modify{ id="diagnosticLabel", text="Run Analyze Layer" }
    return
  end
  local occurrence = group.occurrences[1]
  local tag = occurrence.tag or "(no tag)"
  dlg:modify{ id="requestLabel", text=targetLayer.name .. "  |  Frame " .. occurrence.frame .. "  |  " .. tag }
  dlg:modify{ id="diagnosticLabel", text=state.currentPrediction and
    "Suggestion loaded. Edit it normally, then record." or
    "Paint this cel normally, then record." }
end

local function predictionPosition(group, occurrence, predictionImage, prediction)
  if prediction.position_policy == "absolute-generated-position" and prediction.target_position then
    return Point(prediction.target_position.x, prediction.target_position.y)
  end
  if prediction.position_policy == "temporal-source-delta" then
    local candidate = groupById[prediction.example_id]
    local example = state.metadata.examples[prediction.example_id]
    if candidate and example then
      local representative = candidate.occurrences[1]
      return Point(
        example.target_position.x + occurrence.position.x - representative.position.x,
        example.target_position.y + occurrence.position.y - representative.position.y
      )
    end
  end
  return Point(
    occurrence.position.x + math.floor((group.representativeImage.width - predictionImage.width) / 2 + 0.5),
    occurrence.position.y + math.floor((group.representativeImage.height - predictionImage.height) / 2 + 0.5)
  )
end

local function predictionState(group, prediction)
  local occurrence = group.occurrences[1]
  local predictionImage = Image{ fromFile=prediction.target_png }
  local position = predictionPosition(group, occurrence, predictionImage, prediction)
  return {
    example_id=prediction.example_id,
    supporting_example_ids=prediction.supporting_example_ids or { prediction.example_id },
    method=prediction.method,
    source_distance=prediction.source_distance,
    confidence_band=prediction.confidence_band,
    estimated_correction_pixels=prediction.estimated_correction_pixels,
    position_policy=prediction.position_policy,
    target_png=prediction.target_png,
    position={ x=position.x, y=position.y },
    hash=hashImage(predictionImage)
  }, predictionImage, position
end

local function loadBaseOption(group, prediction)
  local occurrence = group.occurrences[1]
  local existing = layers.edit:cel(occurrence.frame)
  if existing then workspace:deleteCel(existing) end
  local value, predictionImage, position = predictionState(group, prediction)
  local editCel = workspace:newCel(layers.edit, occurrence.frame, predictionImage:clone(), position)
  state.currentPrediction = value
  state.currentMode = "prediction"
  state.currentInitialEditHash = hashImage(editCel.image)
  state.currentInitialEditPosition = { x=editCel.position.x, y=editCel.position.y }
  app.layer = layers.edit
end

local function displayCandidate(id)
  local group = groupById[id]
  if not group then error("Backend recommended unknown cel " .. tostring(id)) end
  clearWorkingCels()
  state.current = group
  local occurrence = group.occurrences[1]
  workspace:newCel(layers.reference, occurrence.frame, group.representativeImage:clone(), Point(occurrence.position.x, occurrence.position.y))
  local recommendation = state.metadata and state.metadata.recommend_next
  state.currentMode = recommendation and recommendation.mode or "manual"
  if recommendation and recommendation.id == id and recommendation.mode == "prediction" and recommendation.prediction then
    loadBaseOption(group, recommendation.prediction)
  else
    local editImage = state.includeBasePixels and group.representativeImage:clone() or Image(group.representativeImage.spec)
    local editCel = workspace:newCel(layers.edit, occurrence.frame, editImage, Point(occurrence.position.x, occurrence.position.y))
    state.currentInitialEditHash = hashImage(editCel.image)
    state.currentInitialEditPosition = { x=editCel.position.x, y=editCel.position.y }
  end
  layers.reference.isVisible = true
  layers.edit.isVisible = true
  app.frame = occurrence.frame
  app.layer = layers.edit
  updateLabels()
  app.refresh()
end

local function applyBasePixelPreference()
  state.includeBasePixels = dlg.data.includeBasePixels
  if not state.current or state.currentMode ~= "manual" then
    dlg:modify{ id="diagnosticLabel", text="Base-pixel preference applies to future manual requests; predictions keep their proposed pixels." }
    return
  end
  local occurrence = state.current.occurrences[1]
  local cel = layers.edit:cel(occurrence.frame)
  local pristine = cel and state.currentInitialEditHash and
                   hashImage(cel.image) == state.currentInitialEditHash and
                   cel.position.x == state.currentInitialEditPosition.x and
                   cel.position.y == state.currentInitialEditPosition.y
  if not pristine then
    dlg:modify{ id="diagnosticLabel", text="Edit already changed; base-pixel preference will apply to the next manual request." }
    return
  end
  workspace:deleteCel(cel)
  local image = state.includeBasePixels and state.current.representativeImage:clone() or
                Image(state.current.representativeImage.spec)
  local replacement = workspace:newCel(
    layers.edit, occurrence.frame, image, Point(occurrence.position.x, occurrence.position.y)
  )
  state.currentInitialEditHash = hashImage(replacement.image)
  state.currentInitialEditPosition = { x=replacement.position.x, y=replacement.position.y }
  app.layer = layers.edit
  dlg:modify{ id="diagnosticLabel", text=state.includeBasePixels and
    "Manual edit reset with source pixels included." or
    "Manual edit reset clean; source pixels remain only on the reference layer." }
  app.refresh()
end

local function analyze()
  dlg:modify{ id="diagnosticLabel", text="Analyzing " .. tostring(#groups) .. " unique cels..." }
  app.refresh()
  local manifestPath = nextAvailableFile(app.fs.joinPath(session.root, "input"), "manifest", ".json")
  writeNewJson(manifestPath, {
    schema_version=VERSION,
    workspace_id=session.id,
    source_asset={ path=marker.source_asset_path },
    workspace_file=marker.workspace_file,
    semantic_layer={ name=targetLayer.name, path=session.layer_path },
    canvas={ width=workspace.width, height=workspace.height },
    unique_cels=manifestGroups(groups)
  })
  local ok, backendError = runBackend(state.python, {
    "analyze", "--manifest", manifestPath,
    "--output-dir", session.root,
    "--budget", "8"
  }, session.root)
  if not ok then app.alert("Python analysis failed.\n\n" .. tostring(backendError)); return end
  if not loadState() then app.alert("Analysis completed but state.json could not be read."); return end
  local nextRequest = state.metadata.recommend_next
  if nextRequest then displayCandidate(nextRequest.id) end
  updateProgressLabels()
end

local function uniqueExamplePath(id)
  local directory = app.fs.joinPath(session.root, "examples")
  return nextAvailableFile(directory, id .. "-manual", ".png")
end

local function ensureExactDuplicateResults(group, editedCel)
  if not isOwnedSessionLayer(layers.result, marker.workspace_id, session, "result") then
    error("Result layer ownership check failed.")
  end
  local initial = group.occurrences[1].position
  local deltaX = editedCel.position.x - initial.x
  local deltaY = editedCel.position.y - initial.y
  for _, occurrence in ipairs(group.occurrences) do
    local existing = layers.result:cel(occurrence.frame)
    local position = Point(occurrence.position.x + deltaX, occurrence.position.y + deltaY)
    if existing then
      if not isOwnedSessionCel(existing, marker.workspace_id, session, "result", group.id) then
        error("Refusing to replace an existing result cel without matching ownership metadata.")
      end
      if hashImage(existing.image) ~= hashImage(editedCel.image) or
         existing.position.x ~= position.x or existing.position.y ~= position.y or
         existing.opacity ~= (occurrence.cel_opacity or 255) or
         existing.zIndex ~= (occurrence.cel_z_index or 0) then
        workspace:deleteCel(existing)
        existing = nil
      end
    end
    if not existing then
      local resultCel = workspace:newCel(layers.result, occurrence.frame, editedCel.image:clone(), position)
      resultCel.opacity = occurrence.cel_opacity or 255
      resultCel.zIndex = occurrence.cel_z_index or 0
      resultCel.data = json.encode({
        owner=OWNER,
        schema_version=VERSION,
        workspace_id=marker.workspace_id,
        session_id=session.id,
        session_key=session.key,
        session_root=session.root,
        source_layer_path=session.layer_path,
        role="result",
        unique_id=group.id
      })
    end
  end
  layers.result.isVisible = true
end

local function ensureResultsFromExample(group, example)
  if not isOwnedSessionLayer(layers.result, marker.workspace_id, session, "result") then
    error("Result layer ownership check failed during recovery.")
  end
  local targetImage = Image{ fromFile=example.target_png }
  local representative = group.occurrences[1]
  local deltaX = example.target_position.x - representative.position.x
  local deltaY = example.target_position.y - representative.position.y
  local changed = 0
  app.transaction("Synchronize recorded Skin Assistant result", function()
    for _, occurrence in ipairs(group.occurrences) do
      local expectedPosition = Point(occurrence.position.x + deltaX, occurrence.position.y + deltaY)
      local existing = layers.result:cel(occurrence.frame)
      if existing then
        if not isOwnedSessionCel(existing, marker.workspace_id, session, "result", group.id) then
          error("Recovery found a conflicting result cel without exact ownership metadata.")
        end
        if hashImage(existing.image) ~= hashImage(targetImage) or
           existing.position.x ~= expectedPosition.x or existing.position.y ~= expectedPosition.y or
           existing.opacity ~= (occurrence.cel_opacity or 255) or
           existing.zIndex ~= (occurrence.cel_z_index or 0) then
          workspace:deleteCel(existing)
          existing = nil
          changed = changed + 1
        end
      end
      if not existing then
        local resultCel = workspace:newCel(layers.result, occurrence.frame, targetImage:clone(), expectedPosition)
        resultCel.opacity = occurrence.cel_opacity or 255
        resultCel.zIndex = occurrence.cel_z_index or 0
        resultCel.data = json.encode({
          owner=OWNER, schema_version=VERSION, workspace_id=marker.workspace_id,
          session_id=session.id, session_key=session.key, session_root=session.root,
          source_layer_path=session.layer_path, role="result", unique_id=group.id
        })
        changed = changed + 1
      end
    end
  end)
  layers.result.isVisible = true
  return changed
end

local function synchronizeRecordedResults()
  if not state.metadata then return 0 end
  if not isOwnedSessionLayer(layers.result, marker.workspace_id, session, "result") then
    error("Result recovery stopped: result layer is not bound to the selected source session.")
  end
  local examples = state.metadata.examples or {}
  local stale = {}
  for _, cel in ipairs(layers.result.cels) do
    local owner = decodeMarker(cel.data)
    if not isOwnedSessionCel(cel, marker.workspace_id, session, "result", nil) then
      error("Result recovery stopped: the assistant-owned result layer contains a cel without matching ownership metadata.")
    end
    local example = examples[owner.unique_id]
    if not example or example.tier == "D" then table.insert(stale, cel) end
  end
  local changed = 0
  if #stale > 0 then
    error("Result recovery found cels absent from this session's metadata; no cels were removed.")
  end
  for uniqueId, example in pairs(examples) do
    if example.tier ~= "D" then
      local group = groupById[uniqueId]
      if not group then error("Recorded result refers to an unknown source cel: " .. tostring(uniqueId)) end
      changed = changed + ensureResultsFromExample(group, example)
    end
  end
  return changed
end

local function recordAndNext(forcedTier, forcedMethod)
  if not state.current then app.alert("Analyze the layer first."); return end
  local occurrence = state.current.occurrences[1]
  local cel = layers.edit:cel(occurrence.frame)
  if not cel or not cel.image then app.alert("The editable result cel is missing."); return end
  if cel.image:isEmpty() then
    dlg:modify{ id="diagnosticLabel", text="Result is blank. Draw the reskin before recording this non-empty source cel." }
    return
  end
  local tier = forcedTier or "A"
  local method = forcedMethod or "manual"
  local trustedExamples = nil
  if not forcedTier and state.currentPrediction then
    trustedExamples = state.currentPrediction.supporting_example_ids or { state.currentPrediction.example_id }
    local unchangedPixels = hashImage(cel.image) == state.currentPrediction.hash
    local unchangedPosition = cel.position.x == state.currentPrediction.position.x and
                              cel.position.y == state.currentPrediction.position.y
    if unchangedPixels and unchangedPosition then
      tier = "C"
      if state.currentPrediction.method == "temporal-adjacent-copy-v1" then
        method = "prediction-temporal-adjacent-accepted"
      else
        method = "prediction-accepted"
      end
    else
      tier = "B"
      if state.currentPrediction.method == "temporal-adjacent-copy-v1" then
        method = "prediction-temporal-adjacent-corrected"
      else
        method = "prediction-corrected"
      end
    end
  end
  local targetPath = uniqueExamplePath(state.current.id)
  if workspace.colorMode == ColorMode.INDEXED then
    cel.image:saveAs{ filename=targetPath, palette=workspace.palettes[1] }
  else
    cel.image:saveAs(targetPath)
  end
  local recordArguments = {
    "record", "--state", statePath(), "--unique-id", state.current.id,
    "--target", targetPath, "--tier", tier, "--generation-method", method,
    "--target-x", tostring(cel.position.x), "--target-y", tostring(cel.position.y)
  }
  if trustedExamples then
    for _, trustedExample in ipairs(trustedExamples) do
      table.insert(recordArguments, "--trusted-example")
      table.insert(recordArguments, trustedExample)
    end
    table.insert(recordArguments, "--prediction-distance")
    table.insert(recordArguments, tostring(state.currentPrediction.source_distance))
    table.insert(recordArguments, "--prediction-confidence")
    table.insert(recordArguments, state.currentPrediction.confidence_band)
    table.insert(recordArguments, "--prediction-target")
    table.insert(recordArguments, state.currentPrediction.target_png)
    table.insert(recordArguments, "--prediction-x")
    table.insert(recordArguments, tostring(state.currentPrediction.position.x))
    table.insert(recordArguments, "--prediction-y")
    table.insert(recordArguments, tostring(state.currentPrediction.position.y))
  end
  local ok, backendError = runBackend(state.python, recordArguments, session.root)
  if not ok then app.alert("Could not record the example. The exported PNG was kept for recovery.\n\n" .. tostring(backendError)); return end
  loadState()
  local activity = state.metadata.activity_log or {}
  local recorded = activity[#activity]
  if not recorded or recorded.unique_id ~= state.current.id then
    error("Recorded metadata did not identify the cel that was just exported.")
  end
  local nextRequest = state.metadata.recommend_next
  local completed = nextRequest == nil
  local documentOk, documentError = pcall(function()
    app.transaction("Skin Assistant: Record & Next", function()
      ensureExactDuplicateResults(state.current, cel)
      if nextRequest then
        displayCandidate(nextRequest.id)
      else
        state.current = nil
        clearWorkingCels()
      end
    end)
  end)
  if not documentOk then
    runBackend(state.python, {
      "undo-last", "--state", statePath(), "--unique-id", recorded.unique_id,
      "--recorded-at", recorded.recorded_at
    }, session.root)
    loadState()
    error("Aseprite rolled back Record & Next: " .. tostring(documentError))
  end
  if completed then app.alert("This layer is complete: every unique drawing has a recorded result.") end
  updateLabels()
  updateProgressLabels()
end

local function unlockRecordButtonsSoon()
  state.recordUnlockTimer = Timer{ interval=0.75, ontick=function()
    state.recordUnlockTimer:stop()
    state.recordBusy = false
    dlg:modify{ id="nextBtn", enabled=state.current ~= nil }
    updateLabels()
    updateProgressLabels()
  end }
  state.recordUnlockTimer:start()
end

local function withRecordLock(callback)
  if state.recordBusy then return end
  state.recordBusy = true
  dlg:modify{ id="nextBtn", enabled=false }
  local ok, callbackError = pcall(callback)
  if not ok then
    dlg:modify{ id="diagnosticLabel", text="Record action failed: " .. tostring(callbackError) }
  end
  unlockRecordButtonsSoon()
end

local function resultPresence(group, uniqueId)
  local found = 0
  for _, occurrence in ipairs(group.occurrences) do
    local cel = layers.result:cel(occurrence.frame)
    if cel then
      if not isOwnedSessionCel(cel, marker.workspace_id, session, "result", uniqueId) then
        return "conflict"
      end
      found = found + 1
    end
  end
  if found == 0 then return "none" end
  if found == #group.occurrences then return "all" end
  return "partial"
end

local function bindCurrentRecommendation()
  local recommendation = state.metadata and state.metadata.recommend_next
  if not recommendation then
    state.current = nil
    state.currentPrediction = nil
    state.currentMode = nil
    state.currentInitialEditHash = nil
    state.currentInitialEditPosition = nil
    app.layer = layers.result
    dlg:modify{ id="nextBtn", enabled=false }
    updateLabels()
    return
  end
  local group = groupById[recommendation.id]
  if not group then error("History refers to an unknown recommended cel.") end
  state.current = group
  state.currentMode = recommendation.mode
  state.currentPrediction = nil
  if recommendation.mode == "prediction" and recommendation.prediction then
    state.currentPrediction = predictionState(group, recommendation.prediction)
  end
  local occurrence = group.occurrences[1]
  local editCel = layers.edit:cel(occurrence.frame)
  if editCel then
    state.currentInitialEditHash = hashImage(editCel.image)
    state.currentInitialEditPosition = { x=editCel.position.x, y=editCel.position.y }
    app.frame = occurrence.frame
    app.layer = layers.edit
  else
    state.currentInitialEditHash = nil
    state.currentInitialEditPosition = nil
  end
  dlg:modify{ id="nextBtn", enabled=(state.current ~= nil and not state.recordBusy) }
  updateLabels()
end

local function bindUndoneRecord(group, example)
  state.current = group
  state.currentMode = "manual"
  state.currentPrediction = nil
  if example and string.find(example.generation_method or "", "prediction", 1, true) == 1 then
    local contributors = example.trusted_examples_used or {}
    local contributor = contributors[1]
    local targetPng = example.prediction_target_png
    if not targetPng and contributor and state.metadata.examples[contributor] then
      targetPng = state.metadata.examples[contributor].target_png
    end
    if targetPng then
      local method = string.find(example.generation_method or "", "temporal-adjacent", 1, true) and
                     "temporal-adjacent-copy-v1" or "whole-cel-learned-base-v1"
      local prediction = {
        example_id=contributor,
        supporting_example_ids=contributors,
        method=method,
        source_distance=example.prediction_source_distance or 1.0,
        confidence_band=example.prediction_confidence_band or "weak",
        target_png=targetPng,
        target_position=example.prediction_target_position,
        position_policy=example.prediction_target_position and
                        "absolute-generated-position" or
                        "center-target-on-current-source-bbox"
      }
      state.currentPrediction = predictionState(group, prediction)
      state.currentMode = "prediction"
    end
  end
  state.currentInitialEditHash = nil
  state.currentInitialEditPosition = nil
  local occurrence = group.occurrences[1]
  app.frame = occurrence.frame
  app.layer = layers.edit
  dlg:modify{ id="nextBtn", enabled=not state.recordBusy }
  updateLabels()
end

local function onHistoryCommand(ev)
  if state.historySyncBusy or app.sprite ~= workspace or not state.metadata then return end
  if ev.name == "Undo" then
    local activity = state.metadata.activity_log or {}
    local last = activity[#activity]
    if not last then return end
    local group = groupById[last.unique_id]
    if not group then return end
    local presence = resultPresence(group, last.unique_id)
    if presence == "all" then return end
    if presence ~= "none" then
      app.alert("Undo left a partial Skin Assistant result. Metadata was not changed; redo immediately.")
      return
    end
    state.historySyncBusy = true
    local ok, backendError = runBackend(state.python, {
      "undo-last", "--state", statePath(), "--unique-id", last.unique_id,
      "--recorded-at", last.recorded_at
    }, session.root)
    if not ok then
      app.redo()
      state.historySyncBusy = false
      app.alert("Skin Assistant metadata could not follow Undo, so Aseprite restored the record.\n\n" .. tostring(backendError))
      return
    end
    loadState()
    local redo = state.metadata.redo_stack or {}
    local entry = redo[#redo]
    bindUndoneRecord(group, entry and entry.example or nil)
    state.historySyncBusy = false
    updateProgressLabels()
    app.refresh()
  elseif ev.name == "Redo" then
    local redo = state.metadata.redo_stack or {}
    local entry = redo[#redo]
    if not entry then return end
    local group = groupById[entry.unique_id]
    if not group then return end
    local presence = resultPresence(group, entry.unique_id)
    if presence == "none" then return end
    if presence ~= "all" then
      app.alert("Redo restored a partial Skin Assistant result. Metadata was not changed; undo immediately.")
      return
    end
    state.historySyncBusy = true
    local ok, backendError = runBackend(state.python, {
      "redo-last", "--state", statePath(), "--unique-id", entry.unique_id,
      "--recorded-at", entry.recorded_at
    }, session.root)
    if not ok then
      app.undo()
      state.historySyncBusy = false
      app.alert("Skin Assistant metadata could not follow Redo, so Aseprite returned to the undone state.\n\n" .. tostring(backendError))
      return
    end
    loadState()
    bindCurrentRecommendation()
    state.historySyncBusy = false
    updateProgressLabels()
    app.refresh()
  end
end

local function finishAndCleanTemporaryLayers()
  if state.current and not currentEditIsPristine() then
    dlg:modify{ id="diagnosticLabel", text="Finish stopped: record the current edit before removing temporary layers." }
    return
  end
  dlg:modify{ id="diagnosticLabel", text="Cleaning verified temporary layers..." }
  app.refresh()
  local temporary = {
    { layer=layers.reference, role="reference" },
    { layer=layers.edit, role="edit" }
  }
  if layers.prediction then table.insert(temporary, { layer=layers.prediction, role="prediction" }) end
  if layers.highlight then table.insert(temporary, { layer=layers.highlight, role="highlight" }) end
  for _, value in ipairs(temporary) do
    if not isOwnedSessionLayer(value.layer, marker.workspace_id, session, value.role) then
      dlg:modify{ id="diagnosticLabel", text="Cleanup stopped: ownership check failed for " .. value.role }
      return
    end
  end
  restoreSourceVisuals()
  app.layer = layers.result
  local cleaned, cleanupError = pcall(function()
    for _, value in ipairs(temporary) do workspace:deleteLayer(value.layer) end
    for _, entry in ipairs(flattenLayers(workspace.layers)) do
      local owned = layerMarker(entry.layer)
      if markerMatchesSession(owned, marker.workspace_id, session, owned and owned.role) and
         (owned.role == "reference" or owned.role == "prediction" or owned.role == "edit" or owned.role == "highlight") then
        error("A verified temporary layer remained after deletion: " .. entry.layer.name)
      end
    end
    layers.result.isVisible = true
    layers.result.isEditable = true
    local saved, saveError = saveWorkspaceSafely()
    if not saved then error("Final workspace save failed: " .. tostring(saveError)) end
  end)
  if not cleaned then
    app.refresh()
    local message = "Cleanup failed (result was not targeted): " .. tostring(cleanupError)
    dlg:modify{ id="diagnosticLabel", text=message }
    return
  end
  app.refresh()
  dlg:close()
end

local resumedState = loadState()
if resumedState then
  local synchronized, recoveryOrError = pcall(synchronizeRecordedResults)
  if not synchronized then
    app.alert("Result recovery stopped safely:\n" .. tostring(recoveryOrError))
    return
  end
  state.recoveryChanges = recoveryOrError or 0
end
dlg = Dialog{ title="Skin Assistant", onclose=function()
  if state.historyListener then
    app.events:off(state.historyListener)
    state.historyListener = nil
  end
  restoreSourceVisuals()
  app.refresh()
end }
dlg:label{ id="requestLabel", label="Requested:", text="Ready to analyze " .. targetLayer.name }
dlg:label{ id="completionLabel", label="Finished:", text="Not analyzed" }
dlg:label{ id="diagnosticLabel", label="Status:", text="Ready" }
dlg:separator()
dlg:button{ id="analyzeBtn", text=resumedState and "Analysis Loaded" or "Analyze Layer", enabled=not resumedState, onclick=analyze }
dlg:button{ id="nextBtn", text="Record & Next", onclick=function() withRecordLock(function() recordAndNext(nil, nil) end) end }
dlg:newrow()
dlg:check{ id="sourceGhost", text="Source Ghost", selected=true, onclick=function() layers.reference.isVisible = dlg.data.sourceGhost; app.refresh() end }
dlg:check{ id="includeBasePixels", text="Start Manual Cels From Source", selected=false, onclick=applyBasePixelPreference }
dlg:slider{ id="referenceOpacity", label="Reference Opacity:", min=0, max=255, value=REF_OPACITY,
  onchange=function() layers.reference.opacity = dlg.data.referenceOpacity; app.refresh() end }
dlg:separator()
dlg:button{ text="Finish Layer & Clean Temporary Layers", onclick=finishAndCleanTemporaryLayers }
dlg:button{ text="Close", onclick=function() dlg:close() end }
state.historyListener = app.events:on("aftercommand", onHistoryCommand)
dlg:show{ wait=false, autoscrollbars=true }
if resumedState then
  local nextRequest = resumedState.recommend_next
  updateProgressLabels()
  if nextRequest then displayCandidate(nextRequest.id) end
end
