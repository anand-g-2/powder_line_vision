(() => {
  "use strict";


  const REGION_STEPS = {
    station1: [
      { field: "weighing_region", label: "WEIGHING region" },
      { field: "display_region", label: "DISPLAY region" },
    ],
    station2: [{ field: "pour_zone", label: "POUR ZONE" }],
  };

  // Scoped to .page, not a bare [data-page="calibration"] -- the sidebar
  // nav button (app.js's navButtons) carries the same data-page value and
  // comes first in document order, so an unscoped selector here would
  // silently grab the button instead of this section.
  const root = document.querySelector('.page[data-page="calibration"]');
  if (!root) return; // page not present in this build -- nothing to wire up

  const cameraButtons = root.querySelectorAll('[data-role="camera-select"] .segmented-btn');
  const deviceAssignPanel = root.querySelector('[data-role="device-assign-panel"]');
  const deviceAssignMessage = root.querySelector('[data-role="device-assign-message"]');
  const detectCamerasBtn = root.querySelector('[data-role="detect-cameras-btn"]');
  const deviceGrid = root.querySelector('[data-role="device-grid"]');
  const mjpegImg = root.querySelector('[data-role="calib-mjpeg-src"]');
  const canvas = root.querySelector('[data-role="calib-canvas"]');
  const placeholder = root.querySelector('[data-role="calib-placeholder"]');
  const reassignBtn = root.querySelector('[data-role="reassign-btn"]');
  const captureBtn = root.querySelector('[data-role="capture-btn"]');
  const redoBtn = root.querySelector('[data-role="redo-btn"]');
  const saveRegionsBtn = root.querySelector('[data-role="save-regions-btn"]');
  const stepStatus = root.querySelector('[data-role="calib-step-status"]');
  const errorBox = root.querySelector('[data-role="calib-error"]');

  const rotationSlider = root.querySelector('[data-role="rotation-slider"]');
  const rotationValue = root.querySelector('[data-role="rotation-value"]');

  const weightsPanel = root.querySelector('[data-role="weights-panel"]');
  const weightInputs = [
    root.querySelector('[data-role="weight-1"]'),
    root.querySelector('[data-role="weight-2"]'),
  ];
  const toleranceInput = root.querySelector('[data-role="tolerance"]');
  const weightsStatus = root.querySelector('[data-role="weights-status"]');
  const sequencePanel = root.querySelector('[data-role="sequence-panel"]');
  const sequenceSelects = [
    root.querySelector('[data-role="sequence-first"]'),
    root.querySelector('[data-role="sequence-second"]'),
  ];
  const sequenceTimeoutInput = root.querySelector('[data-role="sequence-timeout"]');
  const sequenceStatus = root.querySelector('[data-role="sequence-status"]');
  const imagePanel = root.querySelector('[data-role="image-panel"]');
  const imageSliders = root.querySelector('[data-role="image-sliders"]');
  const imageSaveBtn = root.querySelector('[data-role="image-save-btn"]');
  const imageRevertBtn = root.querySelector('[data-role="image-revert-btn"]');
  const imageStatus = root.querySelector('[data-role="image-status"]');

  // Stations whose camera gets image sliders -- mirrors
  // IMAGE_CONTROL_STATIONS in webapp/calibration_routes.py.
  const IMAGE_CONTROL_STATIONS = ["station2"];

  const ctx = canvas.getContext("2d");

  const state = {
    // Station 1 (Weighing) is disabled and has no camera tab on the page
    // (webapp/constants.py's DISABLED_STATIONS), so start on Camera 2.
    station: cameraButtons[0]?.dataset.station || "station2",
    sessionOpen: false,
    fitScale: 1,
    nativeWidth: 0,
    nativeHeight: 0,
    rafHandle: null,
    mode: "live", // "live" | "drawing" | "done"
    frozenImage: null, // HTMLImageElement, set once captured
    regions: {}, // field -> [x, y, w, h] in native-frame coords
    stepIndex: 0,
    dragStart: null,
    dragCurrent: null,
  };

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.hidden = true;
  }

  async function apiFetch(path, options) {
    const resp = await window.PLVAuth.fetch(path, options);
    let data = {};
    try {
      data = await resp.json();
    } catch (_) {
      // non-JSON (e.g. a JPEG capture response) -- caller handles resp directly
    }
    if (!resp.ok) throw new Error(data.error || `request to ${path} failed (${resp.status})`);
    return data;
  }

  // ============================== Camera picker / device assignment ==============================

  function currentSteps() {
    return REGION_STEPS[state.station];
  }

  async function selectStation(station) {
    if (state.station === station && state.sessionOpen) return;
    await teardownSession();
    state.station = station;
    cameraButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.station === station));
    resetRegionState();
    showStationPanels();
    await refreshDeviceAssignment();
  }

  cameraButtons.forEach((btn) => {
    btn.addEventListener("click", () => selectStation(btn.dataset.station));
  });

  reassignBtn.addEventListener("click", async () => {
    await teardownSession();
    deviceAssignPanel.hidden = false;
    placeholder.hidden = false;
    placeholder.querySelector("span").textContent = "Reassigning camera...";
    await loadCameraThumbnails();
  });

  async function refreshDeviceAssignment() {
    clearError();
    try {
      const map = await apiFetch("/api/calibration/device-map");
      const assignedIndex = map[state.station];
      if (assignedIndex === null || assignedIndex === undefined) {
        deviceAssignMessage.textContent = `No camera assigned yet for ${state.station === "station1" ? "Camera 1 (Weighing)" : "Camera 2 (Pouring)"}.`;
        deviceAssignPanel.hidden = false;
        reassignBtn.hidden = true;
        await loadCameraThumbnails();
      } else {
        deviceAssignPanel.hidden = true;
        reassignBtn.hidden = false;
        await openSession();
      }
    } catch (err) {
      showError(err.message || String(err));
    }
  }

  async function loadCameraThumbnails() {
    deviceGrid.innerHTML = "<p>Detecting cameras...</p>";
    try {
      const data = await apiFetch("/api/calibration/cameras");
      deviceGrid.innerHTML = "";
      data.cameras
        .filter((c) => c.available)
        .forEach((cam) => {
          const card = document.createElement("div");
          card.className = "device-card";
          card.innerHTML = `
            <img src="data:image/jpeg;base64,${cam.thumbnail_b64 || ""}" alt="camera ${cam.index}">
            <div>Index ${cam.index} &middot; ${cam.width}x${cam.height}</div>
            <button type="button" class="btn btn-primary">Assign to ${state.station === "station1" ? "Camera 1" : "Camera 2"}</button>
          `;
          card.querySelector("button").addEventListener("click", () => assignCamera(cam.index));
          deviceGrid.appendChild(card);
        });
      if (!deviceGrid.children.length) {
        deviceGrid.innerHTML = "<p>No cameras detected.</p>";
      }
    } catch (err) {
      deviceGrid.innerHTML = "";
      showError(err.message || String(err));
    }
  }

  detectCamerasBtn.addEventListener("click", loadCameraThumbnails);

  async function assignCamera(cameraIndex) {
    clearError();
    try {
      await apiFetch("/api/calibration/device-map", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ station: state.station, camera_index: cameraIndex }),
      });
      deviceAssignPanel.hidden = true;
      reassignBtn.hidden = false;
      await openSession();
    } catch (err) {
      showError(err.message || String(err));
    }
  }

  // ============================== Live session / preview ==============================

  async function openSession() {
    clearError();
    try {
      // Kept on state so teardownSession() can wait for an open that's
      // still in flight -- otherwise switching stations mid-open skipped
      // the close and leaked the session, holding the camera busy.
      state.pendingOpen = apiFetch(`/api/calibration/${state.station}/session/open`, { method: "POST" });
      const info = await state.pendingOpen;
      state.sessionOpen = true;
      state.nativeWidth = info.width;
      state.nativeHeight = info.height;
      sizeCanvas();
      startLivePreview();
      captureBtn.disabled = false;
      placeholder.hidden = true;
      loadImageControls();
    } catch (err) {
      showError(err.message || String(err));
    }
  }

  function sizeCanvas() {
    const maxW = 640;
    state.fitScale = Math.min(maxW / state.nativeWidth, 1.0);
    canvas.width = Math.round(state.nativeWidth * state.fitScale);
    canvas.height = Math.round(state.nativeHeight * state.fitScale);
    canvas.hidden = false;
  }

  function startLivePreview() {
    state.mode = "live";
    mjpegImg.src = `/api/calibration/${state.station}/preview?t=${Date.now()}`;
    // mjpegImg is intentionally never shown -- it only exists so the
    // browser decodes the MJPEG stream (the one built-in way to do that
    // automatically); draw() below copies each decoded frame onto the
    // visible canvas, scaled and rotated. A browser keeps decoding an
    // <img>'s stream even while it's display:none, so leaving it hidden
    // doesn't affect that. Making it visible here used to be a bug:
    // .calib-preview-wrap has no CSS rule sizing an <img> down to the
    // container (unlike .video-frame img elsewhere), so the canvas and
    // this raw, full-resolution image ended up as two side-by-side flex
    // items -- whatever didn't fit got clipped by overflow:hidden,
    // showing a sliver of the raw frame's own left edge next to the
    // correctly scaled canvas (the "tiled" artifact).

    function draw() {
      if (state.mode !== "live") return;
      if (mjpegImg.complete && mjpegImg.naturalWidth > 0) {
        drawFrame(mjpegImg);
      }
      state.rafHandle = requestAnimationFrame(draw);
    }
    state.rafHandle = requestAnimationFrame(draw);
  }

  function stopLivePreview() {
    if (state.rafHandle) cancelAnimationFrame(state.rafHandle);
    state.rafHandle = null;
    mjpegImg.removeAttribute("src");
    mjpegImg.hidden = true;
  }

  async function teardownSession() {
    if (state.pendingOpen) {
      try {
        await state.pendingOpen;
        state.sessionOpen = true;
      } catch (_) {
        // open failed -- nothing to close
      }
      state.pendingOpen = null;
    }
    // After the wait above, so a late-finishing open can't restart it.
    stopLivePreview();
    if (state.sessionOpen) {
      try {
        await apiFetch(`/api/calibration/${state.station}/session/close`, { method: "POST" });
      } catch (_) {
        // best-effort
      }
    }
    state.sessionOpen = false;
    captureBtn.disabled = true;
    canvas.hidden = true;
    placeholder.hidden = false;
    clearImageControls();
  }

  // ============================== Rotation ==============================
  //
  // Applied here in the browser, to BOTH the live preview and the captured
  // frame, so the slider works at any time and the effect is visible
  // immediately. The capture endpoint returns the raw (unrotated) frame.
  // Matches src/calibration/station_calibration.rotate_frame: rotation
  // about the frame centre, same canvas size, positive = counter-clockwise,
  // black corners. Region coordinates are therefore in ROTATED-frame space,
  // which is what the pipeline sees.

  function rotationDegrees() {
    return Number(rotationSlider.value);
  }

  function drawFrame(img) {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.translate(canvas.width / 2, canvas.height / 2);
    ctx.rotate((-rotationDegrees() * Math.PI) / 180);
    ctx.drawImage(img, -canvas.width / 2, -canvas.height / 2, canvas.width, canvas.height);
    ctx.restore();
  }

  rotationSlider.addEventListener("input", () => {
    rotationValue.textContent = Number(rotationSlider.value).toFixed(1);
    if (state.mode === "drawing" && state.frozenImage) {
      // Regions were marked on the previous rotation, so they no longer
      // line up with the image -- start marking again.
      if (Object.keys(state.regions).length) {
        state.regions = {};
        state.stepIndex = 0;
        saveRegionsBtn.disabled = true;
        updateStepStatus();
      }
      redrawCanvas();
    }
  });

  // ============================== Capture + region drawing ==============================

  function resetRegionState() {
    state.regions = {};
    state.stepIndex = 0;
    state.mode = "live";
    state.frozenImage = null;
    redoBtn.hidden = true;
    saveRegionsBtn.hidden = true;
    saveRegionsBtn.disabled = true;
    stepStatus.textContent = "";
  }

  captureBtn.addEventListener("click", async () => {
    clearError();
    try {
      const resp = await window.PLVAuth.fetch(`/api/calibration/${state.station}/capture`, { method: "POST" });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.error || "capture failed");
      }
      const blob = await resp.blob();
      const img = new Image();
      img.onload = () => {
        stopLivePreview();
        state.frozenImage = img;
        state.mode = "drawing";
        state.regions = {};
        state.stepIndex = 0;
        redoBtn.hidden = false;
        saveRegionsBtn.hidden = false;
        saveRegionsBtn.disabled = true;
        redrawCanvas();
        updateStepStatus();
      };
      img.src = URL.createObjectURL(blob);
    } catch (err) {
      showError(err.message || String(err));
    }
  });

  function updateStepStatus() {
    const steps = currentSteps();
    if (state.stepIndex >= steps.length) {
      stepStatus.textContent = "All regions marked -- review and Save Calibration, or Redo.";
      saveRegionsBtn.disabled = false;
    } else {
      stepStatus.textContent = `Step ${state.stepIndex + 1} of ${steps.length}: drag to mark the ${steps[state.stepIndex].label}.`;
    }
  }

  function redrawCanvas() {
    if (!state.frozenImage) return;
    drawFrame(state.frozenImage);
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    currentSteps().forEach(({ field }) => {
      const region = state.regions[field];
      if (region) {
        const [x, y, w, h] = region;
        ctx.strokeRect(x * state.fitScale, y * state.fitScale, w * state.fitScale, h * state.fitScale);
      }
    });
    if (state.dragStart && state.dragCurrent) {
      const [sx, sy] = state.dragStart;
      const [cx, cy] = state.dragCurrent;
      ctx.strokeStyle = "#f59e0b";
      ctx.strokeRect(Math.min(sx, cx), Math.min(sy, cy), Math.abs(cx - sx), Math.abs(cy - sy));
    }
  }

  function canvasCoords(evt) {
    const rect = canvas.getBoundingClientRect();
    return [
      ((evt.clientX - rect.left) * canvas.width) / rect.width,
      ((evt.clientY - rect.top) * canvas.height) / rect.height,
    ];
  }

  canvas.addEventListener("mousedown", (evt) => {
    if (state.mode !== "drawing" || state.stepIndex >= currentSteps().length) return;
    state.dragStart = canvasCoords(evt);
    state.dragCurrent = state.dragStart;
  });

  canvas.addEventListener("mousemove", (evt) => {
    if (!state.dragStart) return;
    state.dragCurrent = canvasCoords(evt);
    redrawCanvas();
  });

  window.addEventListener("mouseup", (evt) => {
    if (!state.dragStart || state.mode !== "drawing") return;
    const [sx, sy] = state.dragStart;
    const [cx, cy] = canvasCoords(evt);
    state.dragStart = null;
    state.dragCurrent = null;

    const x = Math.min(sx, cx) / state.fitScale;
    const y = Math.min(sy, cy) / state.fitScale;
    const w = Math.abs(cx - sx) / state.fitScale;
    const h = Math.abs(cy - sy) / state.fitScale;
    if (w < 4 || h < 4) {
      redrawCanvas();
      return; // a click without a real drag -- ignore rather than save a near-zero rect
    }

    const field = currentSteps()[state.stepIndex].field;
    state.regions[field] = [Math.round(x), Math.round(y), Math.round(w), Math.round(h)];
    state.stepIndex += 1;
    redrawCanvas();
    updateStepStatus();
  });

  redoBtn.addEventListener("click", () => {
    if (state.stepIndex > 0) state.stepIndex -= 1;
    const field = currentSteps()[state.stepIndex].field;
    delete state.regions[field];
    saveRegionsBtn.disabled = true;
    redrawCanvas();
    updateStepStatus();
  });

  saveRegionsBtn.addEventListener("click", async () => {
    clearError();
    const body = { ...state.regions, rotation_degrees: rotationDegrees() };
    try {
      await apiFetch(`/api/calibration/${state.station}/save-regions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      stepStatus.textContent = "Calibration saved.";
    } catch (err) {
      showError(err.message || String(err));
    }
  });

  // ============================== Sidebar: saved rotation + recipe settings ==============================
  //
  // Rotation is part of the region calibration (calibration.json /
  // pour_zone.json), so it's only persisted by Save Calibration above;
  // here we just preload the slider with whatever was saved last. The
  // weights/tolerance and pour order live in config/station*_config.yaml
  // and save independently of any region marking.

  function setPanelStatus(el, message, kind) {
    if (!el) return; // e.g. the weights panel, removed with Station 1
    el.textContent = message;
    el.classList.toggle("is-error", kind === "error");
    el.classList.toggle("is-ok", kind === "ok");
  }

  function setRotation(degrees) {
    rotationSlider.value = degrees;
    rotationValue.textContent = Number(rotationSlider.value).toFixed(1);
  }

  function showStationPanels() {
    if (weightsPanel) weightsPanel.hidden = state.station !== "station1";
    sequencePanel.hidden = state.station !== "station2";
    imagePanel.hidden = !IMAGE_CONTROL_STATIONS.includes(state.station);
    setPanelStatus(weightsStatus, "");
    setPanelStatus(sequenceStatus, "");
    loadSavedRotation();
    loadSettings();
  }

  async function loadSavedRotation() {
    const station = state.station;
    try {
      const saved = await apiFetch(`/api/calibration/${station}/regions`);
      if (station === state.station) setRotation(saved.exists ? saved.rotation_degrees || 0 : 0);
    } catch (_) {
      if (station === state.station) setRotation(0);
    }
  }

  function prettyPlateName(cls) {
    const name = cls.replace(/_/g, " ");
    return name.charAt(0).toUpperCase() + name.slice(1);
  }

  async function loadSettings() {
    const station = state.station;
    const status = station === "station1" ? weightsStatus : sequenceStatus;
    try {
      const settings = await apiFetch(`/api/calibration/${station}/settings`);
      if (station !== state.station) return; // switched cameras mid-request
      if (station === "station1") {
        weightInputs.forEach((input, i) => {
          input.value = settings.weights[i] ?? "";
        });
        toleranceInput.value = settings.tolerance;
      } else {
        sequenceSelects.forEach((select, i) => {
          select.innerHTML = "";
          settings.plate_classes.forEach((cls) => select.add(new Option(prettyPlateName(cls), cls)));
          select.value = settings.pour_sequence[i];
        });
        sequenceTimeoutInput.value = settings.second_pour_timeout_seconds ?? "";
      }
    } catch (err) {
      if (station === state.station) setPanelStatus(status, err.message || String(err), "error");
    }
  }

  async function saveSettings(body, status, savedMessage = "Saved to config.") {
    setPanelStatus(status, "Saving...");
    try {
      await apiFetch(`/api/calibration/${state.station}/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      setPanelStatus(status, savedMessage, "ok");
    } catch (err) {
      setPanelStatus(status, err.message || String(err), "error");
    }
  }

  weightsPanel?.addEventListener("submit", (evt) => {
    evt.preventDefault();
    const values = [...weightInputs, toleranceInput].map((input) => input.value.trim());
    if (values.some((v) => v === "" || !Number.isFinite(Number(v)))) {
      setPanelStatus(weightsStatus, "Enter a number for both weights and the tolerance.", "error");
      return;
    }
    saveSettings({ weights: values.slice(0, 2).map(Number), tolerance: Number(values[2]) }, weightsStatus);
  });

  sequencePanel.addEventListener("submit", (evt) => {
    evt.preventDefault();
    const [first, second] = sequenceSelects.map((select) => select.value);
    if (first === second) {
      setPanelStatus(sequenceStatus, "First and second plate must be different.", "error");
      return;
    }
    const timeout = Number(sequenceTimeoutInput.value.trim());
    if (sequenceTimeoutInput.value.trim() === "" || !Number.isFinite(timeout) || timeout <= 0) {
      setPanelStatus(sequenceStatus, "Enter a max gap greater than 0 seconds.", "error");
      return;
    }
    saveSettings(
      { pour_sequence: [first, second], second_pour_timeout_seconds: timeout },
      sequenceStatus,
      "Saved to config. Takes effect the next time Station 2 is started."
    );
  });

  // ============================== Sidebar: camera image controls ==============================
  //
  // Sliders change the camera live (the preview shows the effect) but
  // only "Save camera settings" persists them to camera_settings.json,
  // which every later open of this camera re-applies -- the calibration
  // preview and Station runs alike. Needs an open session, so the
  // sliders are (re)built each time one opens and cleared when it closes.

  const pendingControls = {}; // name -> latest value not yet sent
  let controlRequestInFlight = false;

  function clearImageControls() {
    imageSliders.innerHTML = "";
    imageSaveBtn.disabled = true;
    imageRevertBtn.disabled = true;
    setPanelStatus(imageStatus, "");
  }

  function renderImageControls(controls) {
    imageSliders.innerHTML = "";
    controls.forEach(({ name, label, min, max, value }) => {
      const row = document.createElement("label");
      row.className = "cap-slider-row";
      row.innerHTML = `<span></span><input type="range" step="1"><span class="cap-value"></span>`;
      row.querySelector("span").textContent = label;
      const slider = row.querySelector("input");
      const valueText = row.querySelector(".cap-value");
      slider.min = min;
      slider.max = max;
      slider.value = value;
      slider.dataset.control = name;
      valueText.textContent = Math.round(value);
      slider.addEventListener("input", () => {
        valueText.textContent = slider.value;
        pushControl(name, Number(slider.value));
      });
      imageSliders.appendChild(row);
    });
  }

  function showControlValues(controls) {
    controls.forEach(({ name, value }) => {
      const slider = imageSliders.querySelector(`input[data-control="${name}"]`);
      if (!slider) return;
      slider.value = value;
      slider.nextElementSibling.textContent = Math.round(value);
    });
  }

  async function loadImageControls() {
    const station = state.station;
    if (!IMAGE_CONTROL_STATIONS.includes(station)) return;
    try {
      const data = await apiFetch(`/api/calibration/${station}/camera-controls`);
      if (station !== state.station || !state.sessionOpen) return;
      renderImageControls(data.controls);
      imageSaveBtn.disabled = false;
      imageRevertBtn.disabled = !data.saved;
      setPanelStatus(imageStatus, data.saved ? "Showing the saved settings." : "Not saved yet -- showing the camera's current values.");
    } catch (err) {
      if (station === state.station) setPanelStatus(imageStatus, err.message || String(err), "error");
    }
  }

  // Dragging a slider fires "input" many times a second; send at most one
  // request at a time, always with the newest value, so the camera isn't
  // flooded and the last position always wins.
  async function pushControl(name, value) {
    pendingControls[name] = value;
    if (controlRequestInFlight) return;
    controlRequestInFlight = true;
    const station = state.station;
    try {
      while (Object.keys(pendingControls).length) {
        const [next, nextValue] = Object.entries(pendingControls)[0];
        delete pendingControls[next];
        await apiFetch(`/api/calibration/${station}/camera-controls`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: next, value: nextValue }),
        });
      }
      if (station === state.station) setPanelStatus(imageStatus, "Unsaved changes.");
    } catch (err) {
      Object.keys(pendingControls).forEach((key) => delete pendingControls[key]);
      if (station === state.station) setPanelStatus(imageStatus, err.message || String(err), "error");
    } finally {
      controlRequestInFlight = false;
    }
  }

  imageSaveBtn.addEventListener("click", async () => {
    setPanelStatus(imageStatus, "Saving...");
    try {
      const data = await apiFetch(`/api/calibration/${state.station}/camera-controls/save`, { method: "POST" });
      showControlValues(data.controls);
      imageRevertBtn.disabled = false;
      setPanelStatus(imageStatus, "Saved. Applied the next time Station 2 starts.", "ok");
    } catch (err) {
      setPanelStatus(imageStatus, err.message || String(err), "error");
    }
  });

  imageRevertBtn.addEventListener("click", async () => {
    try {
      const data = await apiFetch(`/api/calibration/${state.station}/camera-controls/revert`, { method: "POST" });
      showControlValues(data.controls);
      setPanelStatus(imageStatus, "Back to the saved settings.", "ok");
    } catch (err) {
      setPanelStatus(imageStatus, err.message || String(err), "error");
    }
  });

  // ============================== Tab lifecycle ==============================

  async function onShow() {
    clearError();
    showStationPanels();
    await refreshDeviceAssignment();
  }

  async function onHide() {
    await teardownSession();
  }

  window.PLVCalibration = { onShow, onHide };
})();
