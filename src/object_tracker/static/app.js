const state = {
  mode: "video", // "video" | "webcam"
  classes: [],
  selectedClasses: new Set(),
  selectedFile: null,
  pollTimer: null,
  webcam: {
    stream: null,
    ws: null,
    running: false,
    inFlight: false,
    captureCanvas: document.createElement("canvas"),
    trails: new Map(), // track_id -> Array<[x, y]>
  },
};

const TRACK_PALETTE = [
  "#38cc70",
  "#ffa630",
  "#5e72ff",
  "#e86ed6",
  "#34d3eb",
  "#6ee7b7",
  "#f472b6",
  "#fbbf24",
];

const el = {
  tabVideo: document.getElementById("tab-video"),
  tabWebcam: document.getElementById("tab-webcam"),
  videoSourceSection: document.getElementById("video-source-section"),
  webcamSourceSection: document.getElementById("webcam-source-section"),
  videoModeResults: document.getElementById("video-mode-results"),
  webcamModeResults: document.getElementById("webcam-mode-results"),
  resultsHeading: document.getElementById("results-heading"),

  form: document.getElementById("track-form"),
  dropZone: document.getElementById("drop-zone"),
  videoInput: document.getElementById("video-input"),
  fileInfo: document.getElementById("file-info"),
  inputPreview: document.getElementById("input-preview"),
  dropdown: document.getElementById("class-dropdown"),
  dropdownToggle: document.getElementById("dropdown-toggle"),
  dropdownSummary: document.getElementById("dropdown-summary"),
  dropdownMenu: document.getElementById("dropdown-menu"),
  classSearch: document.getElementById("class-search"),
  classOptions: document.getElementById("class-options"),
  selectedChips: document.getElementById("selected-chips"),
  presetCommon: document.getElementById("preset-common"),
  clearClasses: document.getElementById("clear-classes"),
  trackerSelect: document.getElementById("tracker-select"),
  confidenceRange: document.getElementById("confidence-range"),
  confidenceValue: document.getElementById("confidence-value"),
  errorBanner: document.getElementById("error-banner"),
  submitBtn: document.getElementById("submit-btn"),

  progressPanel: document.getElementById("progress-panel"),
  jobStatusBadge: document.getElementById("job-status-badge"),
  progressPercent: document.getElementById("progress-percent"),
  progressFill: document.getElementById("progress-fill"),
  progressNote: document.getElementById("progress-note"),
  emptyResult: document.getElementById("empty-result"),
  resultPanel: document.getElementById("result-panel"),
  outputVideo: document.getElementById("output-video"),
  downloadLink: document.getElementById("download-link"),
  metricUnique: document.getElementById("metric-unique"),
  metricFrames: document.getElementById("metric-frames"),
  metricFps: document.getElementById("metric-fps"),
  metricTracker: document.getElementById("metric-tracker"),
  countsList: document.getElementById("counts-list"),
  jobsHistory: document.getElementById("jobs-history"),

  startWebcamBtn: document.getElementById("start-webcam-btn"),
  stopWebcamBtn: document.getElementById("stop-webcam-btn"),
  resetWebcamBtn: document.getElementById("reset-webcam-btn"),
  mirrorWebcam: document.getElementById("mirror-webcam"),
  webcamEmpty: document.getElementById("webcam-empty"),
  webcamLivePanel: document.getElementById("webcam-live-panel"),
  webcamVideo: document.getElementById("webcam-video"),
  webcamOverlay: document.getElementById("webcam-overlay"),
  wcMetricUnique: document.getElementById("wc-metric-unique"),
  wcMetricCurrent: document.getElementById("wc-metric-current"),
  wcMetricLatency: document.getElementById("wc-metric-latency"),
  wcMetricTracker: document.getElementById("wc-metric-tracker"),
  wcCountsList: document.getElementById("wc-counts-list"),
};

function showError(message) {
  if (!message) {
    el.errorBanner.classList.add("hidden");
    el.errorBanner.textContent = "";
    return;
  }
  el.errorBanner.textContent = message;
  el.errorBanner.classList.remove("hidden");
}

function setMode(mode) {
  state.mode = mode;
  showError("");
  const isVideo = mode === "video";

  el.tabVideo.classList.toggle("active", isVideo);
  el.tabWebcam.classList.toggle("active", !isVideo);
  el.tabVideo.setAttribute("aria-selected", String(isVideo));
  el.tabWebcam.setAttribute("aria-selected", String(!isVideo));

  el.videoSourceSection.classList.toggle("hidden", !isVideo);
  el.webcamSourceSection.classList.toggle("hidden", isVideo);
  el.submitBtn.classList.toggle("hidden", !isVideo);

  el.videoModeResults.classList.toggle("hidden", !isVideo);
  el.webcamModeResults.classList.toggle("hidden", isVideo);
  el.resultsHeading.textContent = isVideo
    ? "2. Tracked Output & Metrics"
    : "2. Live Webcam Tracking";

  if (isVideo && state.webcam.running) {
    stopWebcam();
  }
}

function handleFileSelection(file) {
  if (!file) return;
  state.selectedFile = file;
  const mb = (file.size / (1024 * 1024)).toFixed(2);
  el.fileInfo.textContent = `${file.name} (${mb} MB)`;
  el.fileInfo.classList.remove("hidden");
  el.inputPreview.src = URL.createObjectURL(file);
  el.inputPreview.classList.remove("hidden");
  showError("");
}

function renderClassOptions(filter = "") {
  const query = filter.trim().toLowerCase();
  el.classOptions.innerHTML = "";
  const filtered = state.classes.filter((item) => item.name.toLowerCase().includes(query));

  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent = "No matching classes.";
    el.classOptions.appendChild(empty);
    return;
  }

  for (const item of filtered) {
    const label = document.createElement("label");
    label.className = "class-option";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = item.name;
    checkbox.checked = state.selectedClasses.has(item.name);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        state.selectedClasses.add(item.name);
      } else {
        state.selectedClasses.delete(item.name);
      }
      renderSelectedChips();
    });

    const span = document.createElement("span");
    span.textContent = item.name;

    label.appendChild(checkbox);
    label.appendChild(span);
    el.classOptions.appendChild(label);
  }
}

function renderSelectedChips() {
  const selected = Array.from(state.selectedClasses);
  el.selectedChips.innerHTML = "";

  if (selected.length === 0) {
    el.dropdownSummary.textContent = "All 80 COCO classes (default)";
    return;
  }

  el.dropdownSummary.textContent =
    selected.length <= 3
      ? selected.join(", ")
      : `${selected.slice(0, 2).join(", ")} + ${selected.length - 2} more`;

  for (const name of selected) {
    const chip = document.createElement("span");
    chip.className = "selected-chip";
    chip.textContent = name;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.textContent = "×";
    removeBtn.setAttribute("aria-label", `Remove ${name}`);
    removeBtn.addEventListener("click", () => {
      state.selectedClasses.delete(name);
      renderSelectedChips();
      renderClassOptions(el.classSearch.value);
    });

    chip.appendChild(removeBtn);
    el.selectedChips.appendChild(chip);
  }
}

async function loadMetadata() {
  try {
    const resp = await fetch("/api/classes");
    if (!resp.ok) throw new Error("Failed to load classes");
    const data = await resp.json();
    state.classes = data.classes || [];
    renderClassOptions();
    renderSelectedChips();
  } catch (err) {
    showError(`Unable to load object classes: ${err.message}`);
  }
}

function renderCountsList(listEl, countsObj, emptyText) {
  listEl.innerHTML = "";
  const entries = countsObj ? Object.entries(countsObj) : [];
  if (entries.length === 0) {
    const li = document.createElement("li");
    li.textContent = emptyText;
    listEl.appendChild(li);
    return;
  }
  for (const [clsName, count] of entries) {
    const li = document.createElement("li");
    const nameSpan = document.createElement("span");
    nameSpan.textContent = clsName;
    const countStrong = document.createElement("strong");
    countStrong.textContent = String(count);
    li.appendChild(nameSpan);
    li.appendChild(countStrong);
    listEl.appendChild(li);
  }
}

function renderJobResult(job) {
  el.emptyResult.classList.add("hidden");
  el.resultPanel.classList.remove("hidden");

  const cacheBustUrl = `${job.video_url}?t=${Date.now()}`;
  el.outputVideo.src = cacheBustUrl;
  el.downloadLink.href = job.video_url;
  el.downloadLink.download = `tracked_${job.filename}`;

  const summary = job.summary;
  el.metricUnique.textContent = summary ? String(summary.unique_track_count) : "0";
  el.metricFrames.textContent = summary ? String(summary.processed_frames) : "0";
  el.metricFps.textContent = summary ? String(summary.fps) : "0";
  el.metricTracker.textContent = job.tracker_type.toUpperCase();

  renderCountsList(
    el.countsList,
    summary ? summary.counts_by_class : null,
    "No objects matched the selected classes."
  );
}

async function refreshHistory() {
  try {
    const resp = await fetch("/api/jobs");
    if (!resp.ok) return;
    const jobs = await resp.json();
    el.jobsHistory.innerHTML = "";
    if (!jobs.length) {
      el.jobsHistory.innerHTML = '<li class="hint">No jobs run in this session yet.</li>';
      return;
    }
    for (const job of jobs.slice(0, 6)) {
      const li = document.createElement("li");
      const info = document.createElement("span");
      info.textContent = `${job.filename} (${job.tracker_type}) — ${job.status}`;
      li.appendChild(info);
      if (job.status === "completed") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-btn";
        btn.textContent = "View";
        btn.addEventListener("click", () => renderJobResult(job));
        li.appendChild(btn);
      }
      el.jobsHistory.appendChild(li);
    }
  } catch {
    // Ignore background history refresh failures
  }
}

function stopPolling() {
  if (state.pollTimer !== null) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function pollJob(jobId) {
  try {
    const resp = await fetch(`/api/jobs/${jobId}`);
    if (!resp.ok) throw new Error("Failed to fetch job status");
    const job = await resp.json();

    el.jobStatusBadge.textContent = job.status;
    el.progressPercent.textContent = `${job.progress}%`;
    el.progressFill.style.width = `${job.progress}%`;
    el.progressNote.textContent =
      job.status === "processing"
        ? `Tracking ${job.selected_classes.join(", ")} with ${job.tracker_type}...`
        : `Status: ${job.status}`;

    if (job.status === "completed") {
      stopPolling();
      el.submitBtn.disabled = false;
      el.submitBtn.textContent = "Start Tracking";
      el.progressNote.textContent = "Completed!";
      renderJobResult(job);
      refreshHistory();
    } else if (job.status === "failed") {
      stopPolling();
      el.submitBtn.disabled = false;
      el.submitBtn.textContent = "Start Tracking";
      showError(job.error || "Tracking job failed.");
      refreshHistory();
    }
  } catch (err) {
    stopPolling();
    el.submitBtn.disabled = false;
    el.submitBtn.textContent = "Start Tracking";
    showError(err.message);
  }
}

// --- Live Webcam Tracking ---
function applyMirrorTransform() {
  const mirrored = el.mirrorWebcam.checked;
  el.webcamVideo.style.transform = mirrored ? "scaleX(-1)" : "none";
}

function drawWebcamDetections(payload) {
  const canvas = el.webcamOverlay;
  const video = el.webcamVideo;
  if (!video.videoWidth || !video.videoHeight) return;

  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const scaleX = canvas.width / (payload.frame_width || canvas.width);
  const scaleY = canvas.height / (payload.frame_height || canvas.height);
  const mirrored = el.mirrorWebcam.checked;

  ctx.font = "600 14px system-ui, sans-serif";
  ctx.lineWidth = 2.5;

  for (const det of payload.detections || []) {
    const color = TRACK_PALETTE[Math.abs(det.track_id) % TRACK_PALETTE.length];
    let [x1, y1, x2, y2] = det.bbox;
    x1 *= scaleX;
    x2 *= scaleX;
    y1 *= scaleY;
    y2 *= scaleY;

    if (mirrored) {
      const mx1 = canvas.width - x2;
      const mx2 = canvas.width - x1;
      x1 = mx1;
      x2 = mx2;
    }

    const w = Math.max(1, x2 - x1);
    const h = Math.max(1, y2 - y1);

    // Motion trail
    const cx = x1 + w / 2;
    const cy = y1 + h / 2;
    const trail = state.webcam.trails.get(det.track_id) || [];
    trail.push([cx, cy]);
    if (trail.length > 25) trail.shift();
    state.webcam.trails.set(det.track_id, trail);

    if (trail.length > 1) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.moveTo(trail[0][0], trail[0][1]);
      for (let i = 1; i < trail.length; i++) {
        ctx.lineTo(trail[i][0], trail[i][1]);
      }
      ctx.stroke();
    }

    // Bounding box
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, w, h);

    // Label pill
    const label = `#${det.track_id} ${det.class_name} ${det.confidence.toFixed(2)}`;
    const textWidth = ctx.measureText(label).width;
    const pillH = 22;
    const pillY = Math.max(0, y1 - pillH);

    ctx.fillStyle = color;
    ctx.fillRect(x1, pillY, textWidth + 10, pillH);
    ctx.fillStyle = "#0b1120";
    ctx.fillText(label, x1 + 5, pillY + 16);
  }

  el.wcMetricUnique.textContent = String(payload.unique_track_count ?? 0);
  el.wcMetricCurrent.textContent = String((payload.detections || []).length);
  el.wcMetricLatency.textContent = `${payload.inference_ms ?? 0} ms`;
  el.wcMetricTracker.textContent = (payload.tracker || el.trackerSelect.value).toUpperCase();
  renderCountsList(
    el.wcCountsList,
    payload.counts_by_class,
    "Waiting for matching objects in camera view..."
  );
}

function sendNextWebcamFrame() {
  const wc = state.webcam;
  if (!wc.running || wc.inFlight || !wc.ws || wc.ws.readyState !== WebSocket.OPEN) {
    return;
  }
  const video = el.webcamVideo;
  if (video.readyState < 2 || !video.videoWidth) {
    setTimeout(sendNextWebcamFrame, 60);
    return;
  }

  const targetWidth = Math.min(640, video.videoWidth);
  const targetHeight = Math.round((video.videoHeight / video.videoWidth) * targetWidth);
  wc.captureCanvas.width = targetWidth;
  wc.captureCanvas.height = targetHeight;

  const capCtx = wc.captureCanvas.getContext("2d");
  capCtx.drawImage(video, 0, 0, targetWidth, targetHeight);
  const dataUrl = wc.captureCanvas.toDataURL("image/jpeg", 0.72);

  wc.inFlight = true;
  wc.ws.send(
    JSON.stringify({
      image: dataUrl,
      classes: Array.from(state.selectedClasses),
      tracker: el.trackerSelect.value,
      confidence: Number(el.confidenceRange.value),
    })
  );
}

async function startWebcam() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Webcam API is unavailable in this browser context (requires localhost or HTTPS).");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.webcam.stream = stream;
    el.webcamVideo.srcObject = stream;
    await el.webcamVideo.play();
    applyMirrorTransform();

    const wsProto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${wsProto}://${window.location.host}/ws/track-webcam`);
    state.webcam.ws = ws;
    state.webcam.running = true;
    state.webcam.inFlight = false;
    state.webcam.trails.clear();

    el.webcamEmpty.classList.add("hidden");
    el.webcamLivePanel.classList.remove("hidden");
    el.startWebcamBtn.classList.add("hidden");
    el.stopWebcamBtn.classList.remove("hidden");
    el.resetWebcamBtn.classList.remove("hidden");

    ws.onopen = () => sendNextWebcamFrame();
    ws.onmessage = (event) => {
      state.webcam.inFlight = false;
      const payload = JSON.parse(event.data);
      if (payload.error) {
        showError(payload.error);
      } else if (payload.status !== "reset") {
        drawWebcamDetections(payload);
      }
      if (state.webcam.running) {
        setTimeout(sendNextWebcamFrame, 25);
      }
    };
    ws.onerror = () => {
      showError("WebSocket connection error during webcam tracking.");
      stopWebcam();
    };
    ws.onclose = () => {
      if (state.webcam.running) {
        stopWebcam();
      }
    };
  } catch (err) {
    showError(`Unable to access webcam: ${err.message}`);
    stopWebcam();
  }
}

function stopWebcam() {
  state.webcam.running = false;
  state.webcam.inFlight = false;

  if (state.webcam.ws) {
    state.webcam.ws.close();
    state.webcam.ws = null;
  }
  if (state.webcam.stream) {
    for (const track of state.webcam.stream.getTracks()) {
      track.stop();
    }
    state.webcam.stream = null;
  }
  el.webcamVideo.srcObject = null;

  const ctx = el.webcamOverlay.getContext("2d");
  ctx.clearRect(0, 0, el.webcamOverlay.width, el.webcamOverlay.height);

  el.startWebcamBtn.classList.remove("hidden");
  el.stopWebcamBtn.classList.add("hidden");
  el.resetWebcamBtn.classList.add("hidden");
  el.webcamLivePanel.classList.add("hidden");
  el.webcamEmpty.classList.remove("hidden");
}

// Event bindings
el.tabVideo.addEventListener("click", () => setMode("video"));
el.tabWebcam.addEventListener("click", () => setMode("webcam"));
el.startWebcamBtn.addEventListener("click", startWebcam);
el.stopWebcamBtn.addEventListener("click", stopWebcam);
el.resetWebcamBtn.addEventListener("click", () => {
  state.webcam.trails.clear();
  if (state.webcam.ws && state.webcam.ws.readyState === WebSocket.OPEN) {
    state.webcam.ws.send(JSON.stringify({ action: "reset" }));
  }
});
el.mirrorWebcam.addEventListener("change", () => {
  state.webcam.trails.clear();
  applyMirrorTransform();
});

el.dropZone.addEventListener("click", () => el.videoInput.click());
el.dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.videoInput.click();
  }
});
el.videoInput.addEventListener("change", (e) => handleFileSelection(e.target.files[0]));
el.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropZone.classList.add("dragover");
});
el.dropZone.addEventListener("dragleave", () => el.dropZone.classList.remove("dragover"));
el.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropZone.classList.remove("dragover");
  handleFileSelection(e.dataTransfer.files[0]);
});

el.dropdownToggle.addEventListener("click", () => {
  const isHidden = el.dropdownMenu.classList.toggle("hidden");
  el.dropdownToggle.setAttribute("aria-expanded", String(!isHidden));
  if (!isHidden) el.classSearch.focus();
});

document.addEventListener("click", (e) => {
  if (!el.dropdown.contains(e.target)) {
    el.dropdownMenu.classList.add("hidden");
    el.dropdownToggle.setAttribute("aria-expanded", "false");
  }
});

el.classSearch.addEventListener("input", (e) => renderClassOptions(e.target.value));

el.presetCommon.addEventListener("click", () => {
  state.selectedClasses = new Set(["person", "bicycle", "car", "motorcycle", "bus", "truck"]);
  renderSelectedChips();
  renderClassOptions(el.classSearch.value);
});

el.clearClasses.addEventListener("click", () => {
  state.selectedClasses.clear();
  renderSelectedChips();
  renderClassOptions(el.classSearch.value);
});

el.confidenceRange.addEventListener("input", (e) => {
  el.confidenceValue.textContent = Number(e.target.value).toFixed(2);
});

el.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  showError("");

  if (!state.selectedFile) {
    showError("Please choose a video file first.");
    return;
  }

  stopPolling();
  el.submitBtn.disabled = true;
  el.submitBtn.textContent = "Uploading & Tracking...";
  el.progressPanel.classList.remove("hidden");
  el.jobStatusBadge.textContent = "uploading";
  el.progressPercent.textContent = "0%";
  el.progressFill.style.width = "0%";
  el.progressNote.textContent = "Uploading video to FastAPI backend...";

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  if (state.selectedClasses.size > 0) {
    formData.append("classes", Array.from(state.selectedClasses).join(","));
  }
  formData.append("tracker", el.trackerSelect.value);
  formData.append("confidence", el.confidenceRange.value);

  try {
    const resp = await fetch("/api/jobs", { method: "POST", body: formData });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Upload failed");
    }
    state.pollTimer = setInterval(() => pollJob(data.job_id), 500);
    pollJob(data.job_id);
  } catch (err) {
    el.submitBtn.disabled = false;
    el.submitBtn.textContent = "Start Tracking";
    showError(err.message);
  }
});

loadMetadata();
refreshHistory();
