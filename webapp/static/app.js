(() => {
  "use strict";

  const LIVE_STATUS_POLL_MS = 1000;
  const authFetch = window.PLVAuth.fetch;

  // ============================== Sidebar navigation ==============================

  const navButtons = document.querySelectorAll(".nav-item[data-page]");
  const pages = document.querySelectorAll(".page[data-page]");

  let currentPage = document.querySelector(".nav-item.active")?.dataset.page || null;

  function showPage(name) {
    if (currentPage === "calibration" && name !== "calibration" && window.PLVCalibration) {
      window.PLVCalibration.onHide();
    }

    navButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.page === name));
    pages.forEach((page) => {
      page.hidden = page.dataset.page !== name;
    });

    if (name === "overview") loadOverview();
    if (name === "analytics") loadAnalytics();
    if (name === "calibration" && window.PLVCalibration) window.PLVCalibration.onShow();

    currentPage = name;
  }

  navButtons.forEach((btn) => btn.addEventListener("click", () => showPage(btn.dataset.page)));

  // ============================== Live Monitoring (Station cards) ==============================
  //
  // One station is shown at a time (sub-tabs, like the Calibration page) so
  // the video is large enough to read the annotations. Both stations keep
  // polling regardless of which tab is showing, and a station that's live
  // gets a red dot on its tab.
  //
  // Start/Stop launch and stop the station's pipeline on its assigned camera
  // (webapp/station_runner.py). A station started from a terminal with
  // --webapp-url still shows up here too -- it's "live" without being a
  // process this page started, so it can only be stopped from that terminal.

  const liveStationButtons = document.querySelectorAll('[data-role="live-station-select"] .segmented-btn');
  const stationCards = document.querySelectorAll(".station-card[data-station]");

  function selectLiveStation(station) {
    liveStationButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.station === station));
    stationCards.forEach((card) => (card.hidden = card.dataset.station !== station));
  }

  liveStationButtons.forEach((btn) => btn.addEventListener("click", () => selectLiveStation(btn.dataset.station)));

  function setupStation(card) {
    const station = card.dataset.station;
    const stream = card.querySelector('[data-role="stream"]');
    const placeholder = card.querySelector('[data-role="placeholder"]');
    const liveBadge = card.querySelector('[data-role="live-badge"]');
    const statusBadge = card.querySelector('[data-role="status-badge"]');
    const startBtn = card.querySelector('[data-role="start-btn"]');
    const stopBtn = card.querySelector('[data-role="stop-btn"]');
    const continuousCheckbox = card.querySelector('[data-role="continuous-checkbox"]');
    const processText = card.querySelector('[data-role="process-text"]');
    const processError = card.querySelector('[data-role="process-error"]');
    const processLog = card.querySelector('[data-role="process-log"]');
    const ncPrompt = setupNcPrompt(card, station);
    const tabDot = document.querySelector(
      `[data-role="live-station-select"] .segmented-btn[data-station="${station}"] [data-role="tab-live-dot"]`
    );

    let wasLive = false;
    let live = false;
    let proc = { state: "idle" };
    let busy = false; // a Start/Stop request is in flight
    let note = "";

    function setStatus(label, cls) {
      statusBadge.textContent = label;
      statusBadge.className = "status-badge" + (cls ? " " + cls : "");
    }

    function showError(message, logLines) {
      processError.textContent = message || "";
      processError.hidden = !message;
      processLog.textContent = (logLines || []).join("\n");
      processLog.hidden = !(logLines && logLines.length);
    }

    function showLive() {
      // (Re)point the <img> at /watch only on the idle -> live edge --
      // not every poll tick -- so an already-connected MJPEG stream
      // isn't torn down and reopened while it's still running.
      stream.src = `/api/${station}/watch?t=${Date.now()}`;
      stream.hidden = false;
      placeholder.hidden = true;
      liveBadge.hidden = false;
    }

    function showIdle() {
      stream.hidden = true;
      stream.removeAttribute("src");
      placeholder.hidden = false;
      liveBadge.hidden = true;
      // A run may have just finished -- refresh whichever dashboard
      // the operator has open next.
      if (wasLive) refreshVisibleDashboard();
    }

    function render() {
      const running = proc.state === "running";
      if (tabDot) tabDot.hidden = !live;

      if (live) {
        setStatus("Live", "processing");
      } else if (running) {
        setStatus("Starting…", "processing");
      } else if (proc.state === "error") {
        setStatus("Error", "error");
      } else {
        setStatus("Idle");
      }

      startBtn.disabled = busy || running || live;
      stopBtn.disabled = busy || !running;
      // Only meaningful before Start -- a running process already has
      // this baked into its own command line, flipping the checkbox
      // after the fact wouldn't do anything.
      if (continuousCheckbox) continuousCheckbox.disabled = busy || running || live;

      if (busy) return; // keep the "Starting…/Stopping…" text set by the click handler
      if (running && !live) {
        processText.textContent = "Loading the model and opening the camera…";
      } else if (running && live) {
        processText.textContent =
          note ||
          (proc.video
            ? `Playing test clip ${proc.video} since ${proc.started_at.slice(11)}.`
            : `Running on its assigned camera since ${proc.started_at.slice(11)}.`);
      } else if (live) {
        processText.textContent = "Running from a terminal -- stop it there.";
      } else {
        if (proc.state === "stopped") processText.textContent = "Stopped.";
        else if (proc.state === "exited" && proc.video) processText.textContent = `Finished playing ${proc.video}.`;
        else processText.textContent = "";
      }
    }

    async function poll() {
      try {
        const [liveResp, procResp] = await Promise.all([
          authFetch(`/api/${station}/live-status`),
          authFetch(`/api/${station}/process/status`),
        ]);
        const liveData = await liveResp.json();
        const procData = await procResp.json();
        if (!liveResp.ok) throw new Error(liveData.error || "Failed to check live status");
        if (!procResp.ok) throw new Error(procData.error || "Failed to check process status");

        live = liveData.live;
        if (ncPrompt) ncPrompt.update(live, liveData);
        if (live && !wasLive) showLive();
        else if (!live && wasLive) showIdle();
        wasLive = live;

        const exitedWithError = procData.state === "error" && proc.state !== "error";
        proc = procData;
        if (exitedWithError) {
          showError(
            `${station === "station1" ? "Station 1" : "Pour Sequence Verification"} stopped unexpectedly (exit code ${proc.exit_code}). ` +
              `Last lines of ${proc.log_path}:`,
            proc.log_tail
          );
        }
        render();
      } catch (err) {
        console.error(`${station} status poll failed`, err);
      }
    }

    async function request(action, pendingText) {
      busy = true;
      note = "";
      showError("");
      processText.textContent = pendingText;
      render();
      try {
        const options = { method: "POST" };
        // No checkbox on the card = always continuous: with Station 1
        // (Weighing) disabled there's no other station to hand off to.
        if (action === "start" && (!continuousCheckbox || continuousCheckbox.checked)) {
          options.headers = { "Content-Type": "application/json" };
          options.body = JSON.stringify({ continuous: true });
        }
        const resp = await authFetch(`/api/${station}/process/${action}`, options);
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || `Failed to ${action} the station`);
        proc = data;
        note = (data.notes || []).join(" ");
      } catch (err) {
        showError(err.message);
      } finally {
        busy = false;
        render();
        poll();
      }
    }

    startBtn.addEventListener("click", () => request("start", "Starting…"));
    stopBtn.addEventListener("click", () => request("stop", "Stopping…"));

    poll();
    setInterval(poll, LIVE_STATUS_POLL_MS);
  }

  // ============================== Station 2: NC reset prompt ==============================
  //
  // A red-first pour latches Station 2's NC (src/pipeline/pour_sequence_station.py):
  // further pours count toward the same mould and nothing clears it but an
  // operator reset. The station reports {cycle, awaiting_reset, reason, pours}
  // with every frame; while awaiting_reset, this pops up asking to reset.
  // "Keep NC" closes the popup for that cycle and leaves a Reset button on
  // the card. A reset names the cycle it was shown for, so a late click can't
  // clear a newer NC.

  const ncModal = document.querySelector('[data-role="nc-modal"]');

  function shortPour(name) {
    return String(name).replace(/_plate$/, "");
  }

  function readableReason(reason) {
    // "no red_plate detected for more than 10 s after blue_plate" -> "... red plate ..."
    return String(reason).replace(/_plate\b/g, " plate");
  }

  function setupNcPrompt(card, station) {
    const resetBtn = card.querySelector('[data-role="reset-cycle-btn"]');
    if (!resetBtn || !ncModal) return null;
    const reasonEl = ncModal.querySelector('[data-role="nc-reason"]');
    const poursEl = ncModal.querySelector('[data-role="nc-pours"]');
    const errorEl = ncModal.querySelector('[data-role="nc-error"]');
    const keepBtn = ncModal.querySelector('[data-role="nc-keep-btn"]');
    const confirmBtn = ncModal.querySelector('[data-role="nc-reset-btn"]');
    const stoppedNote = ncModal.querySelector('[data-role="nc-stopped-note"]');
    const processError = card.querySelector('[data-role="process-error"]');
    let staleServerShown = false;

    let pending = null; // status of the NC currently awaiting a reset
    // Keyed by run + cycle: cycle numbers restart at 1 every run.
    let dismissedKey = null; // "Keep NC" pressed for this NC
    let resetSentKey = null; // reset already requested for this NC
    const ncKey = (status) => `${status.run}/${status.cycle}`;
    let sending = false;

    function showError(message) {
      errorEl.textContent = message || "";
      errorEl.hidden = !message;
    }

    function openModal() {
      reasonEl.textContent = pending.reason ? readableReason(pending.reason) : "Wrong pour order.";
      poursEl.textContent = (pending.pours || []).map(shortPour).join(" \u2192 ") || "--";
      setStopped(false);
      if (ncModal.hidden) {
        showError("");
        ncModal.hidden = false;
        confirmBtn.focus();
      }
    }

    function closeModal() {
      ncModal.hidden = true;
      showError("");
      setStopped(false);
    }

    // The station stopped (e.g. a test clip ended) while its NC was still
    // up: keep the popup so the NC isn't silently lost, but there's no
    // longer anything to reset.
    function setStopped(stopped) {
      stoppedNote.hidden = !stopped;
      confirmBtn.hidden = stopped;
      keepBtn.textContent = stopped ? "Close" : "Keep NC";
    }

    function update(live, liveData) {
      // A webapp server started before the NC popup existed never passes
      // the station's status through -- say so, rather than silently never
      // showing the popup (this is what happened on 2026-10-07).
      const staleServer = live && !("status" in liveData);
      if (staleServer !== staleServerShown) {
        staleServerShown = staleServer;
        processError.textContent = staleServer
          ? "The webapp server is running outdated code, so NC popups can't appear. Restart it (python -m webapp.app), then Start this station again."
          : "";
        processError.hidden = !staleServer;
      }

      const status = liveData.status || {};
      const awaiting = live && status.awaiting_reset === true && ncKey(status) !== resetSentKey;
      if (!live && pending && !ncModal.hidden) {
        setStopped(true);
        pending = null;
        resetBtn.hidden = true;
        return;
      }
      if (!live && !ncModal.hidden && !stoppedNote.hidden) return; // keep the stopped NC up until closed
      pending = awaiting ? status : null;
      resetBtn.hidden = !awaiting;
      if (awaiting && ncKey(status) !== dismissedKey) openModal();
      else if (!awaiting && !sending) closeModal();
    }

    async function sendReset() {
      if (!pending || sending) return;
      const cycle = pending.cycle;
      const key = ncKey(pending);
      sending = true;
      confirmBtn.disabled = resetBtn.disabled = true;
      try {
        const resp = await authFetch(`/api/${station}/cycle/reset`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cycle }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Failed to reset the cycle");
        resetSentKey = key;
        pending = null;
        resetBtn.hidden = true;
        closeModal();
      } catch (err) {
        ncModal.hidden = false;
        showError(err.message);
      } finally {
        sending = false;
        confirmBtn.disabled = resetBtn.disabled = false;
      }
    }

    confirmBtn.addEventListener("click", sendReset);
    keepBtn.addEventListener("click", () => {
      if (pending) dismissedKey = ncKey(pending);
      closeModal();
    });
    resetBtn.addEventListener("click", () => {
      if (!pending) return;
      dismissedKey = null;
      openModal();
    });
    ncModal.addEventListener("keydown", (e) => {
      if (e.key === "Escape") keepBtn.click();
    });

    return { update };
  }

  stationCards.forEach(setupStation);

  function refreshVisibleDashboard() {
    const activePage = document.querySelector(".nav-item.active")?.dataset.page;
    if (activePage === "overview") loadOverview();
    else if (activePage === "analytics") loadAnalytics();
  }

  // ============================== Overview ==============================

  async function loadOverview() {
    try {
      const resp = await authFetch("/api/overview");
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to load overview");

      document.querySelector('[data-role="stat-batches"]').textContent = data.batches;
      document.querySelector('[data-role="stat-mixing"]').textContent = data.successful_mixing;

      const hourLabels = Array.from({ length: 24 }, (_, h) => `${String(h).padStart(2, "0")}:00`);
      PLVCharts.renderBarChart(document.querySelector('[data-role="chart-mixing-overview"]'), {
        labels: hourLabels,
        success: data.mixing_hourly.map((b) => b.success),
        fail: data.mixing_hourly.map((b) => b.fail),
      });
    } catch (err) {
      // Non-fatal for a dashboard page -- leave last-known values on
      // screen rather than blanking the page over a transient error.
      console.error("overview load failed", err);
    }
    loadSystemHealth();
  }

  // ============================== System Health (Overview) ==============================
  //
  // Station 2's fps and the Pi's memory/CPU -- see webapp/system_metrics.py.

  const HEALTH_POLL_MS = 5000;
  const DEFAULT_MIN_FPS = 8.0; // config/station2_config.yaml's min_processing_fps
  const MEM_WARN_PERCENT = 85;
  const TEMP_WARN_C = 80; // the Pi 5 starts throttling at 85 °C

  function fmt(value, digits = 1) {
    return value === null || value === undefined ? "—" : Number(value).toFixed(digits);
  }

  function setHealth(role, text, warn) {
    const el = document.querySelector(`[data-role="${role}"]`);
    el.textContent = text;
    if (warn !== undefined) el.classList.toggle("is-warn", warn);
  }

  async function loadSystemHealth() {
    try {
      const resp = await authFetch("/api/system/metrics");
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to load system metrics");

      const cur = data.current;
      const avg = data.averages;
      if (!cur) return; // sampler hasn't taken its first sample yet
      const minFps = data.min_fps ?? DEFAULT_MIN_FPS;

      const averagesLine = `avg 1 min ${fmt(avg["1m"]?.fps_avg)} · 1 h ${fmt(avg["1h"].fps_avg)} · 24 h ${fmt(avg["24h"].fps_avg)}`;
      if (cur.fps === null) {
        setHealth("health-fps", "—", false);
        setHealth("health-fps-sub", `Pour Sequence Verification not running · ${averagesLine}`);
      } else {
        setHealth("health-fps", fmt(cur.fps), cur.fps < minFps);
        setHealth("health-fps-sub", `${averagesLine} · min needed ${fmt(minFps)}`);
      }

      setHealth("health-mem", `${fmt(cur.mem_percent, 0)}%`, cur.mem_percent >= MEM_WARN_PERCENT);
      const stationMem = cur.station_rss_mb === null ? "" : ` · Pour Sequence ${fmt(cur.station_rss_mb, 0)} MB`;
      setHealth(
        "health-mem-sub",
        `${fmt(cur.mem_used_mb / 1024, 2)} of ${fmt(cur.mem_total_mb / 1024, 1)} GB${stationMem} · swap ${fmt(cur.swap_percent, 0)}% · 24 h avg ${fmt(avg["24h"].mem_percent, 0)}%`
      );

      setHealth("health-cpu", `${fmt(cur.cpu_percent, 0)}%`);
      setHealth(
        "health-cpu-sub",
        `Temperature ${fmt(cur.cpu_temp_c)} °C · 24 h max ${fmt(avg["24h"].cpu_temp_c_max)} °C`
      );
      document
        .querySelector('[data-role="health-cpu-sub"]')
        .classList.toggle("is-warn", cur.cpu_temp_c !== null && cur.cpu_temp_c >= TEMP_WARN_C);
    } catch (err) {
      console.error("system health load failed", err);
    }
  }

  setInterval(() => {
    if (currentPage === "overview") loadSystemHealth();
  }, HEALTH_POLL_MS);

  // ============================== Analytics ==============================

  function todayISO() {
    const now = new Date();
    const tzOffsetMs = now.getTimezoneOffset() * 60000;
    return new Date(now - tzOffsetMs).toISOString().slice(0, 10);
  }

  function monthISO() {
    return todayISO().slice(0, 7);
  }

  const analyticsState = {
    range: "day",
    mode: "daily",
  };

  const rangeButtons = document.querySelectorAll('[data-role="range-select"] .segmented-btn');
  const modeButtons = document.querySelectorAll('[data-role="mode-select"] .segmented-btn');
  const modeSelect = document.querySelector('[data-role="mode-select"]');
  const fieldDate = document.querySelector('[data-role="field-date"]');
  const fieldMonth = document.querySelector('[data-role="field-month"]');
  const fieldFrom = document.querySelector('[data-role="field-from"]');
  const fieldTo = document.querySelector('[data-role="field-to"]');
  const inputDate = document.querySelector('[data-role="input-date"]');
  const inputMonth = document.querySelector('[data-role="input-month"]');
  const inputFrom = document.querySelector('[data-role="input-from"]');
  const inputTo = document.querySelector('[data-role="input-to"]');
  const analyticsError = document.querySelector('[data-role="analytics-error"]');

  inputDate.value = todayISO();
  inputMonth.value = monthISO();
  inputFrom.value = todayISO();
  inputTo.value = todayISO();

  function updateAnalyticsFieldVisibility() {
    const range = analyticsState.range;
    fieldDate.hidden = !(range === "day" || range === "week");
    fieldMonth.hidden = range !== "month";
    fieldFrom.hidden = range !== "custom";
    fieldTo.hidden = range !== "custom";
    modeSelect.hidden = !(range === "week" || range === "month");
  }

  rangeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      rangeButtons.forEach((b) => b.classList.toggle("active", b === btn));
      analyticsState.range = btn.dataset.range;
      updateAnalyticsFieldVisibility();
      loadAnalytics();
    });
  });

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeButtons.forEach((b) => b.classList.toggle("active", b === btn));
      analyticsState.mode = btn.dataset.mode;
      loadAnalytics();
    });
  });

  [inputDate, inputMonth, inputFrom, inputTo].forEach((input) => {
    input.addEventListener("change", loadAnalyticsDebounced);
  });

  // A native multi-segment date input (mm/dd/yyyy) can fire several
  // "change" events in quick succession while a value is being typed
  // segment-by-segment -- debounce so that doesn't launch several
  // overlapping fetches for what the user experiences as one edit.
  let debounceHandle = null;
  function loadAnalyticsDebounced() {
    clearTimeout(debounceHandle);
    debounceHandle = setTimeout(loadAnalytics, 150);
  }

  function buildAnalyticsQuery() {
    const params = new URLSearchParams();
    params.set("range", analyticsState.range);
    if (analyticsState.range === "day") {
      params.set("date", inputDate.value || todayISO());
    } else if (analyticsState.range === "week") {
      params.set("date", inputDate.value || todayISO());
      params.set("mode", analyticsState.mode);
    } else if (analyticsState.range === "month") {
      const month = inputMonth.value || monthISO();
      params.set("date", `${month}-01`);
      params.set("mode", analyticsState.mode);
    } else if (analyticsState.range === "custom") {
      params.set("from", inputFrom.value || todayISO());
      params.set("to", inputTo.value || todayISO());
    }
    return params;
  }

  let analyticsRequestSeq = 0;

  async function loadAnalytics() {
    updateAnalyticsFieldVisibility();
    analyticsError.hidden = true;
    const requestId = ++analyticsRequestSeq;
    try {
      const resp = await authFetch(`/api/analytics?${buildAnalyticsQuery().toString()}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to load analytics");
      // A newer request already started (another filter change fired
      // while this one was in flight) -- let that one own the screen.
      if (requestId !== analyticsRequestSeq) return;

      document.querySelector('[data-role="analytics-stat-batches"]').textContent = data.totals.batches;
      document.querySelector('[data-role="analytics-stat-mixing"]').textContent = data.totals.successful_mixing;

      PLVCharts.renderBarChart(document.querySelector('[data-role="chart-mixing-analytics"]'), {
        labels: data.labels,
        success: data.mixing.success,
        fail: data.mixing.fail,
      });
    } catch (err) {
      analyticsError.textContent = err.message || String(err);
      analyticsError.hidden = false;
    }
  }

  updateAnalyticsFieldVisibility();
  loadOverview();
})();
