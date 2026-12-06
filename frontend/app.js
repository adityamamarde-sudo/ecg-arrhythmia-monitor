"use strict";

const state = {
  activeView: "overview",
  catalog: null,
  lastDatasetReport: null,
  liveBuffer: [],
  liveRPeaks: [],
  ws: null,
  selectedRecording: null,
  pacemakerEnabled: false,
  pacemakerPulses: [],
  webSerialPort: null,
  webSerialReader: null,
  webSerialActive: false,
  webBleDevice: null,
  webBleChar: null,
};

const VIEW_META = {
  overview: {
    title: "Overview Dashboard",
    subtitle: "Single-lead ECG monitoring, WFDB analysis & screening telemetry",
  },
  dataset: {
    title: "Dataset Mode",
    subtitle: "Load PhysioNet WFDB records, AD8232 captures, or CSV/JSON uploads",
  },
  realtime: {
    title: "Real-Time Patient Monitoring",
    subtitle: "ESP32 + AD8232 BLE telemetry, signal quality gating & screening alerts",
  },
  records: {
    title: "Patient Records",
    subtitle: "Minimal research profiles and saved ECG session history",
  },
  performance: {
    title: "Model Performance & Dataset Audit",
    subtitle: "Verified WFDB labels, patient-wise splits, Stage 2 registry & AD8232 validation",
  },
  pacemaker: {
    title: "Pacemaker Connection (Simulation Only)",
    subtitle: "Synthetic visual-only pacing marker demo — zero hardware stimulation",
  },
  settings: {
    title: "Settings & Device Connection",
    subtitle: "50/60 Hz notch filtering, lead polarity & ESP32 BLE GATT specification",
  },
};

function announce(msg) {
  const el = document.getElementById("live-announcer");
  if (el) el.textContent = msg;
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

function setBadge(el, text, variant) {
  if (!el) return;
  el.textContent = text;
  el.className = `badge badge-${variant}`;
}

function formatTimeShort(iso) {
  if (!iso) return "--";
  try {
    return new Date(iso).toLocaleTimeString();
  } catch {
    return iso;
  }
}

function switchView(viewId) {
  state.activeView = viewId;
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    const active = btn.dataset.view === viewId;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".view-panel").forEach((panel) => {
    const active = panel.id === `view-${viewId}`;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });

  const meta = VIEW_META[viewId] || VIEW_META.overview;
  const titleEl = document.getElementById("page-title");
  document.getElementById("page-title").textContent = meta.title;
  document.getElementById("page-subtitle").textContent = meta.subtitle;
  document.title = `${meta.title} | CardioScreen Lab`;
  titleEl.focus();

  if (viewId === "overview") refreshOverview();
  if (viewId === "dataset") loadDatasetCatalog();
  if (viewId === "realtime") {
    refreshPatientsDropdown();
    loadDatasetCatalog();
    refreshSerialPorts();
    refreshRealtimeSnapshot();
  }
  if (viewId === "records") refreshRecordsView();
  if (viewId === "performance") refreshPerformanceView();
  if (viewId === "pacemaker") refreshPacemakerSim();
  if (viewId === "settings") refreshSettings();
}

function drawEcgCanvas(canvasId, samples, options = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, w, h);

  // Subtle medical grid
  const minorX = 20;
  const minorY = 20;
  ctx.strokeStyle = "rgba(56, 189, 248, 0.07)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= w; x += minorX) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = 0; y <= h; y += minorY) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
  ctx.beginPath();
  for (let x = 0; x <= w; x += minorX * 5) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = 0; y <= h; y += minorY * 5) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  if (!samples || samples.length < 2) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px system-ui, sans-serif";
    ctx.fillText("Awaiting ECG waveform data...", 20, h / 2);
    return;
  }

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < samples.length; i += 1) {
    const v = samples[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  if (maxV - minV < 1e-6) {
    minV -= 0.5;
    maxV += 0.5;
  }
  const pad = (maxV - minV) * 0.12;
  minV -= pad;
  maxV += pad;

  const toX = (idx) => (idx / (samples.length - 1)) * (w - 16) + 8;
  const toY = (val) => h - 14 - ((val - minV) / (maxV - minV)) * (h - 28);

  // Waveform stroke
  ctx.strokeStyle = options.color || "#14b8a6";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  const stride = Math.max(1, Math.floor(samples.length / (w * 2)));
  for (let i = 0; i < samples.length; i += stride) {
    const x = toX(i);
    const y = toY(samples[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Optional detected R-peaks
  if (options.rPeaks && options.rPeaks.length) {
    ctx.fillStyle = "#f59e0b";
    options.rPeaks.forEach((p) => {
      if (p >= 0 && p < samples.length) {
        const x = toX(p);
        const y = toY(samples[p]);
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  // Optional expert annotation ticks (times in sec)
  if (options.expertBeats && options.durationSec > 0) {
    ctx.font = "11px monospace";
    ctx.fillStyle = "#38bdf8";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    options.expertBeats.slice(0, 80).forEach((b) => {
      const x = (b.time_sec / options.durationSec) * (w - 16) + 8;
      ctx.beginPath();
      ctx.moveTo(x, 4);
      ctx.lineTo(x, 18);
      ctx.stroke();
      ctx.fillText(b.symbol, x - 3, 28);
    });
  }
}

function drawPacemakerTimeline() {
  const canvas = document.getElementById("pm-timeline-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.beginPath();
  ctx.moveTo(16, h * 0.65);
  ctx.lineTo(w - 16, h * 0.65);
  ctx.stroke();

  ctx.fillStyle = "#94a3b8";
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillText("SIMULATED TIMELINE (NO HARDWARE OUTPUT)", 16, 22);

  if (!state.pacemakerEnabled) {
    ctx.fillText("Simulation disabled", 16, h * 0.5);
    return;
  }

  const pulses = state.pacemakerPulses.slice(0, 12);
  pulses.forEach((ev, idx) => {
    const x = w - 40 - idx * 72;
    if (x < 30) return;
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x, h * 0.65);
    ctx.lineTo(x, h * 0.25);
    ctx.stroke();
    ctx.fillStyle = "#fef3c7";
    ctx.beginPath();
    ctx.arc(x, h * 0.25, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10px monospace";
    ctx.fillText(formatTimeShort(ev.timestamp), x - 24, h * 0.84);
  });
}

async function refreshHealthAndHeader() {
  try {
    const h = await apiJson("/api/health");
    const badge = document.getElementById("global-model-badge");
    if (h.model_loaded) {
      setBadge(badge, `Model: ${h.model_version} (Ready)`, "ok");
    } else {
      setBadge(badge, "Model: Untrained", "warn");
    }
  } catch (err) {
    setBadge(document.getElementById("global-model-badge"), "API Offline", "danger");
  }
}

async function refreshOverview() {
  try {
    const ov = await apiJson("/api/overview");
    const rt = ov.realtime;
    const ble = rt.ble;
    const pred = rt.latest_prediction;

    const bleBadge = document.getElementById("global-ble-badge");
    const bleStateText =
      ble.connection_state === "connected"
        ? "Connected (BLE)"
        : ble.connection_state === "replay"
        ? "Replay Stream"
        : ble.connection_state;
    setBadge(
      bleBadge,
      `Stream: ${bleStateText}`,
      ble.connection_state === "connected" ? "ok" : ble.connection_state === "replay" ? "warn" : "neutral"
    );

    document.getElementById("ov-ble-state").textContent = bleStateText;
    document.getElementById("ov-ble-device").textContent = ble.device_name || "No active device";
    document.getElementById("ov-rec-state").textContent = rt.recording_state;
    document.getElementById("ov-rec-patient").textContent = rt.patient_id || "No active patient";
    document.getElementById("ov-hr-bpm").textContent = rt.hr_bpm ? `${rt.hr_bpm} bpm` : "-- bpm";

    if (pred) {
      document.getElementById("ov-sqi-score").textContent = `${Math.round(pred.sqi.score * 100)}%`;
      document.getElementById("ov-sqi-note").textContent = pred.sqi.is_acceptable
        ? "Acceptable signal quality"
        : pred.sqi.reasons.join("; ") || "Low signal quality";
      document.getElementById("ov-model-pred").textContent = pred.display_name || pred.predicted_class;
      document.getElementById("ov-model-conf").textContent = `Confidence: ${(pred.confidence * 100).toFixed(1)}% · ${pred.reason}`;
    }

    const st = ble.stream;
    document.getElementById("ov-dev-id").textContent = ble.device_id || "--";
    document.getElementById("ov-dev-mode").textContent = ble.source_mode;
    document.getElementById("ov-dev-fs").textContent = `${st.orig_fs_hz} Hz -> 250 Hz`;
    document.getElementById("ov-dev-pkts").textContent = `${st.packets_received} / ${st.packets_lost} (${st.packet_loss_percent}%)`;
    document.getElementById("ov-dev-lead").textContent = st.lead_off_active ? "WARNING: Lead-off detected" : "Normal / Connected";

    const warnList = document.getElementById("ov-stream-warnings");
    warnList.innerHTML = "";
    if (!st.warnings || !st.warnings.length) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "No packet-loss or sequence warnings.";
      warnList.appendChild(li);
    } else {
      st.warnings.slice(-5).forEach((w) => {
        const li = document.createElement("li");
        li.textContent = `[${w.code}] ${w.message}`;
        warnList.appendChild(li);
      });
    }

    if (rt.recent_waveform_filtered && rt.recent_waveform_filtered.length > 2) {
      drawEcgCanvas("ov-ecg-canvas", rt.recent_waveform_filtered);
    } else {
      drawEcgCanvas("ov-ecg-canvas", state.liveBuffer);
    }

    const alertsBody = document.getElementById("ov-alerts-body");
    alertsBody.innerHTML = "";
    if (!ov.recent_alerts.length) {
      alertsBody.innerHTML = `<tr><td colspan="4" class="muted">No screening events recorded yet.</td></tr>`;
    } else {
      ov.recent_alerts.forEach((a) => {
        const tr = document.createElement("tr");
        [formatTimeShort(a.timestamp), a.severity, a.title, a.sqi_score.toFixed(2)].forEach((val) => {
          const td = document.createElement("td");
          td.textContent = val;
          tr.appendChild(td);
        });
        alertsBody.appendChild(tr);
      });
    }

    const recsBody = document.getElementById("ov-recs-body");
    recsBody.innerHTML = "";
    if (!ov.recent_recordings.length) {
      recsBody.innerHTML = `<tr><td colspan="4" class="muted">No saved recordings yet.</td></tr>`;
    } else {
      ov.recent_recordings.forEach((r) => {
        const tr = document.createElement("tr");
        [r.patient_id, `${r.duration_sec} s`, r.dominant_class, r.device_id].forEach((val) => {
          const td = document.createElement("td");
          td.textContent = val;
          tr.appendChild(td);
        });
        recsBody.appendChild(tr);
      });
    }
  } catch (err) {
    announce(`Overview refresh error: ${err.message}`);
  }
}

async function loadDatasetCatalog() {
  try {
    const cat = await apiJson("/api/datasets/catalog");
    state.catalog = cat;

    const dsSelect = document.getElementById("ds-select");
    const prevDs = dsSelect.value;
    dsSelect.innerHTML = "";
    cat.physionet_datasets.forEach((ds) => {
      const opt = document.createElement("option");
      opt.value = ds.dataset_id;
      opt.textContent = `${ds.dataset_id.toUpperCase()} — ${ds.name} (${ds.record_count} local)`;
      dsSelect.appendChild(opt);
    });
    if (prevDs && [...dsSelect.options].some((o) => o.value === prevDs)) {
      dsSelect.value = prevDs;
    }
    populateRecordDropdown();

    const adSel = document.getElementById("ds-ad8232-select");
    adSel.innerHTML = "";
    if (!cat.ad8232_recordings.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No AD8232 captures in data/ad8232_recordings/";
      adSel.appendChild(opt);
    } else {
      cat.ad8232_recordings.forEach((f) => {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        adSel.appendChild(opt);
      });
    }

    // Also populate replay selector in Real-Time view
    const repSel = document.getElementById("rt-replay-select");
    if (repSel) {
      repSel.innerHTML = "";
      cat.physionet_datasets.forEach((ds) => {
        ds.records.slice(0, 6).forEach((rec) => {
          const opt = document.createElement("option");
          opt.value = `physionet|${ds.dataset_id}|${rec}`;
          opt.textContent = `WFDB: ${ds.dataset_id}/${rec}`;
          repSel.appendChild(opt);
        });
      });
      cat.ad8232_recordings.forEach((f) => {
        const opt = document.createElement("option");
        opt.value = `ad8232|${f}`;
        opt.textContent = `AD8232: ${f}`;
        repSel.appendChild(opt);
      });
      if (!repSel.options.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No local records available for replay";
        repSel.appendChild(opt);
      }
    }
  } catch (err) {
    announce(`Catalog load failed: ${err.message}`);
  }
}

function populateRecordDropdown() {
  if (!state.catalog) return;
  const dsId = document.getElementById("ds-select").value;
  const recSel = document.getElementById("ds-record-select");
  recSel.innerHTML = "";
  const ds = state.catalog.physionet_datasets.find((d) => d.dataset_id === dsId);
  if (!ds || !ds.records.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No downloaded records in this dataset";
    recSel.appendChild(opt);
    return;
  }
  ds.records.forEach((rec) => {
    const opt = document.createElement("option");
    opt.value = rec;
    opt.textContent = rec;
    recSel.appendChild(opt);
  });
}

function renderDatasetAnalysis(report) {
  state.lastDatasetReport = report;
  document.getElementById("ds-export-btn").disabled = false;

  const m = report.metadata;
  document.getElementById("ds-meta-source").textContent = m.source_name;
  document.getElementById("ds-meta-channel").textContent = `${m.selected_channel} (from ${m.all_channels.join(", ")})`;
  document.getElementById("ds-meta-fs").textContent = `${m.orig_fs_hz} Hz -> ${m.target_fs_hz} Hz`;
  document.getElementById("ds-meta-dur").textContent = `${m.analyzed_duration_sec} s (total ${m.total_duration_sec} s)`;
  document.getElementById("ds-meta-hr").textContent = `${report.beats.beat_count} beats · ${report.beats.hr_bpm} bpm`;
  document.getElementById("ds-meta-label").textContent = m.record_label || "Beat/rhythm annotations below";

  const s = report.summary;
  const box = document.getElementById("ds-results-summary");
  box.innerHTML = "";
  const h = document.createElement("p");
  h.innerHTML = "";
  const strong = document.createElement("strong");
  strong.textContent = `Dominant Classification: ${s.dominant_display_name}`;
  h.appendChild(strong);
  box.appendChild(h);

  const stats = document.createElement("p");
  stats.textContent = `Windows Analyzed: ${s.windows_analyzed} · Mean Confidence: ${(s.mean_confidence * 100).toFixed(1)}% · Mean SQI: ${(s.mean_sqi * 100).toFixed(0)}% · Model: ${s.model_version}`;
  box.appendChild(stats);

  const countsP = document.createElement("p");
  countsP.className = "muted";
  countsP.textContent = `Window counts: ${Object.entries(s.class_counts).map(([k, v]) => `${k}: ${v}`).join(", ") || "none"}`;
  box.appendChild(countsP);

  const lim = document.createElement("p");
  lim.className = "muted";
  lim.textContent = s.limitations.join(" ");
  box.appendChild(lim);

  drawEcgCanvas("ds-raw-canvas", report.waveform.raw_values, { color: "#94a3b8" });
  drawEcgCanvas("ds-filt-canvas", report.waveform.filtered_values, {
    color: "#14b8a6",
    rPeaks: report.beats.r_peaks,
    expertBeats: report.expert_annotations.beats,
    durationSec: m.analyzed_duration_sec,
  });

  const tbody = document.getElementById("ds-win-body");
  tbody.innerHTML = "";
  if (!report.windows.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted">Recording shorter than 5-second analysis window.</td></tr>`;
    return;
  }
  report.windows.forEach((w) => {
    const tr = document.createElement("tr");
    const cols = [
      `${w.start_sec}–${w.end_sec}`,
      w.display_name,
      `${(w.confidence * 100).toFixed(1)}%`,
      `${(w.sqi.score * 100).toFixed(0)}%`,
      w.hr_bpm ? `${w.hr_bpm}` : "--",
      w.reason,
    ];
    cols.forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

async function runDatasetAnalysis() {
  const dataset_id = document.getElementById("ds-select").value;
  const record_name = document.getElementById("ds-record-select").value;
  if (!record_name) {
    announce("No downloaded record selected.");
    return;
  }
  try {
    const report = await apiJson("/api/datasets/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id,
        record_name,
        start_sec: Number(document.getElementById("ds-start-sec").value || 0),
        duration_sec: Number(document.getElementById("ds-duration-sec").value || 20),
        invert_polarity: document.getElementById("ds-invert").checked,
      }),
    });
    renderDatasetAnalysis(report);
    announce(`Analyzed ${dataset_id} record ${record_name}`);
  } catch (err) {
    alert(`Analysis error: ${err.message}`);
  }
}

async function refreshPatientsDropdown() {
  const data = await apiJson("/api/patients");
  const sel = document.getElementById("rt-patient-select");
  const prev = sel.value;
  sel.innerHTML = "";
  if (!data.patients.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "-- Register a patient first --";
    sel.appendChild(opt);
    return;
  }
  data.patients.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.patient_id;
    opt.textContent = `${p.patient_id} (${p.display_alias})`;
    sel.appendChild(opt);
  });
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

async function refreshSerialPorts() {
  const sel = document.getElementById("rt-serial-ports");
  if (!sel) return;
  try {
    const res = await apiJson("/api/serial/ports");
    sel.innerHTML = "";
    if (!res.ports.length) {
      sel.innerHTML = `<option value="">No USB COM ports detected</option>`;
      return;
    }
    res.ports.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.device;
      opt.textContent = `${p.likely_esp32 ? "[ESP32] " : ""}${p.device} — ${p.description}`;
      sel.appendChild(opt);
    });
  } catch (err) {
    sel.innerHTML = `<option value="">COM scan error: ${err.message}</option>`;
  }
}

async function refreshRealtimeSnapshot() {
  try {
    const rt = await apiJson("/api/realtime/state");
    const activeConn =
      rt.serial && rt.serial.connection_state !== "disconnected"
        ? rt.serial.connection_state
        : rt.ble.connection_state;
    updateRealtimeUI({
      connection_state: activeConn,
      source_mode: rt.serial && rt.serial.connection_state !== "disconnected" ? "usb_serial" : rt.ble.source_mode,
      recording_state: rt.recording_state,
      elapsed_sec: rt.elapsed_sec,
      hr_bpm: rt.hr_bpm,
      stream: rt.ble.stream,
      prediction: rt.latest_prediction,
      alerts: rt.alerts,
    });
    if (rt.recent_waveform_filtered && rt.recent_waveform_filtered.length > 2) {
      state.liveBuffer = rt.recent_waveform_filtered.slice(-1250);
      drawEcgCanvas("rt-ecg-canvas", state.liveBuffer);
    }
  } catch {}
}

function updateRealtimeUI(msg) {
  document.getElementById("rt-rec-status").textContent = msg.recording_state || "idle";
  document.getElementById("rt-elapsed").textContent = `${Number(msg.elapsed_sec || 0).toFixed(1)} s`;
  document.getElementById("rt-hr").textContent = msg.hr_bpm ? `${msg.hr_bpm} bpm` : "-- bpm";
  if (msg.stream) {
    document.getElementById("rt-lead-status").textContent = msg.stream.lead_off_active ? "LEAD OFF" : "OK";
  }

  if (msg.prediction) {
    const p = msg.prediction;
    document.getElementById("rt-sqi").textContent = `${Math.round(p.sqi.score * 100)}%`;
    const box = document.getElementById("rt-pred-bar");
    box.innerHTML = "";
    const title = document.createElement("strong");
    title.textContent = `Current Pattern: ${p.display_name || p.predicted_class}`;
    const meta = document.createElement("p");
    meta.className = "muted";
    const s2 = p.stage2_findings && p.stage2_findings.length
      ? ` · Stage 2: ${p.stage2_findings.map((f) => `${f.display_name} (${(f.probability * 100).toFixed(0)}%)`).join(", ")}`
      : "";
    meta.textContent = `Confidence: ${(p.confidence * 100).toFixed(1)}% · SQI: ${(p.sqi.score * 100).toFixed(0)}%${s2} · ${p.reason}`;
    box.appendChild(title);
    box.appendChild(meta);
    if (p.r_peaks_in_window && state.liveBuffer.length >= 1250) {
      state.liveRPeaks = p.r_peaks_in_window.map((idx) => state.liveBuffer.length - 1250 + idx);
    }
  }

  if (msg.connection_state) {
    const badge = document.getElementById("global-ble-badge");
    const label =
      msg.connection_state === "connected_serial"
        ? "USB Serial"
        : msg.connection_state === "connected_browser"
        ? "Browser USB/BLE"
        : msg.connection_state === "connected"
        ? "BLE"
        : msg.connection_state === "replay"
        ? "Replay"
        : "Disconnected";
    setBadge(
      badge,
      `Stream: ${label}`,
      label === "USB Serial" || label === "BLE" || label === "Browser USB/BLE" ? "ok" : label === "Replay" ? "warn" : "neutral"
    );
  }

  if (msg.samples_filtered && msg.samples_filtered.length) {
    const shift = msg.samples_filtered.length;
    state.liveBuffer.push(...msg.samples_filtered);
    if (state.liveRPeaks) {
      state.liveRPeaks = state.liveRPeaks.map((p) => p - shift).filter((p) => p >= 0);
    }
    if (state.liveBuffer.length > 1500) {
      const trim = state.liveBuffer.length - 1500;
      state.liveBuffer = state.liveBuffer.slice(-1500);
      if (state.liveRPeaks) {
        state.liveRPeaks = state.liveRPeaks.map((p) => p - trim).filter((p) => p >= 0);
      }
    }
    if (state.activeView === "realtime") {
      drawEcgCanvas("rt-ecg-canvas", state.liveBuffer, { rPeaks: state.liveRPeaks || [] });
    } else if (state.activeView === "overview") {
      drawEcgCanvas("ov-ecg-canvas", state.liveBuffer, { rPeaks: state.liveRPeaks || [] });
    }
  }

  if (msg.alerts) {
    renderRealtimeAlerts(msg.alerts);
  } else if (msg.alert) {
    refreshRealtimeAlertsOnly();
  }
}

async function refreshRealtimeAlertsOnly() {
  const data = await apiJson("/api/alerts");
  renderRealtimeAlerts(data.alerts);
}

function renderRealtimeAlerts(alerts) {
  const tbody = document.getElementById("rt-alerts-body");
  if (!tbody) return;
  tbody.innerHTML = "";
  if (!alerts.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">No alerts generated.</td></tr>`;
    return;
  }
  alerts.forEach((a) => {
    const tr = document.createElement("tr");
    [
      formatTimeShort(a.timestamp),
      `${a.elapsed_sec} s`,
      a.title,
      a.message,
      `${(a.confidence * 100).toFixed(0)}% / ${(a.sqi_score * 100).toFixed(0)}%`,
    ].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/realtime`);
  ws.onmessage = (ev) => {
    const payload = JSON.parse(ev.data);
    if (payload.type === "snapshot") {
      updateRealtimeUI({
        ...payload.data,
        stream: payload.data.ble.stream,
        prediction: payload.data.latest_prediction,
      });
    } else if (payload.type === "telemetry") {
      updateRealtimeUI(payload);
    }
  };
  ws.onclose = () => {
    setTimeout(connectWebSocket, 3000);
  };
  state.ws = ws;
}

async function refreshRecordsView() {
  const q = document.getElementById("pr-search").value || "";
  const [pData, rData] = await Promise.all([
    apiJson(`/api/patients?q=${encodeURIComponent(q)}`),
    apiJson("/api/recordings"),
  ]);

  const pBody = document.getElementById("pr-patients-body");
  pBody.innerHTML = "";
  if (!pData.patients.length) {
    pBody.innerHTML = `<tr><td colspan="5" class="muted">No registered patients match filter.</td></tr>`;
  } else {
    pData.patients.forEach((p) => {
      const tr = document.createElement("tr");
      [p.patient_id, p.display_alias, p.age_group, p.consent_status, p.notes || "--"].forEach((v) => {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      pBody.appendChild(tr);
    });
  }

  const rBody = document.getElementById("pr-sessions-body");
  rBody.innerHTML = "";
  if (!rData.recordings.length) {
    rBody.innerHTML = `<tr><td colspan="6" class="muted">No saved monitoring sessions yet.</td></tr>`;
  } else {
    rData.recordings.forEach((rec) => {
      const tr = document.createElement("tr");
      [
        rec.session_id,
        rec.patient_id,
        `${rec.duration_sec} s`,
        `${rec.device_id} (${rec.source_mode})`,
        rec.dominant_class,
      ].forEach((v) => {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      const actTd = document.createElement("td");
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "btn btn-secondary";
      openBtn.textContent = "Open";
      openBtn.addEventListener("click", () => openRecordingDialog(rec.session_id));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger";
      delBtn.style.marginLeft = "0.4rem";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await apiJson(`/api/recordings/${encodeURIComponent(rec.session_id)}`, { method: "DELETE" });
        refreshRecordsView();
      });

      actTd.appendChild(openBtn);
      actTd.appendChild(delBtn);
      tr.appendChild(actTd);
      rBody.appendChild(tr);
    });
  }
}

async function openRecordingDialog(sessionId) {
  const rec = await apiJson(`/api/recordings/${encodeURIComponent(sessionId)}`);
  state.selectedRecording = rec;
  const meta = document.getElementById("rec-dialog-meta");
  meta.textContent = `Patient: ${rec.patient_id} · Duration: ${rec.duration_sec} s · Fs: ${rec.sampling_frequency} Hz · Dominant: ${rec.dominant_class} · Model: ${rec.model_version}`;
  const dlg = document.getElementById("recording-dialog");
  dlg.showModal();
  drawEcgCanvas("rec-dialog-canvas", rec.samples_mv.slice(0, 3000));
}

async function refreshPerformanceView() {
  const data = await apiJson("/api/model/performance");
  const metaEl = document.getElementById("mp-summary-meta");
  const container = document.getElementById("mp-metrics-container");
  container.innerHTML = "";

  if (!data.metrics) {
    metaEl.textContent = "No trained Stage 1 metrics found yet. Run offline training after auditing local datasets.";
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Metrics are never fabricated. Run `python -m ml.train_stage1` to generate patient-wise held-out test results.";
    container.appendChild(p);
  } else {
    const m = data.metrics;
    const te = m.test_evaluation;
    metaEl.textContent = `Model: ${m.model_version} (${m.estimator_name}, calibrated=${m.calibration_applied}) · Split: Patient-wise held-out test (${te.total_samples} windows) · Test Accuracy: ${(te.accuracy * 100).toFixed(1)}% · Macro-F1 (present): ${(te.macro_f1_present_classes * 100).toFixed(1)}%`;

    // Per-class metrics table
    const wrap = document.createElement("div");
    wrap.className = "table-wrapper";
    wrap.setAttribute("tabindex", "0");
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", "Held-out test set per-class metrics");
    const tbl = document.createElement("table");
    tbl.innerHTML = `<caption>Held-out patient-wise test evaluation per class</caption><thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1-Score</th><th scope="col">Test Support</th></tr></thead><tbody></tbody>`;
    const tb = tbl.querySelector("tbody");
    Object.entries(te.per_class).forEach(([cls, vals]) => {
      const tr = document.createElement("tr");
      [cls, vals.precision.toFixed(3), vals.recall.toFixed(3), vals.f1_score.toFixed(3), String(vals.support)].forEach((v) => {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    wrap.appendChild(tbl);
    container.appendChild(wrap);

    // Confusion matrix table
    const cmWrap = document.createElement("div");
    cmWrap.className = "table-wrapper mt-md";
    const cmTbl = document.createElement("table");
    const labels = te.confusion_matrix.labels;
    let headHtml = `<caption>Confusion Matrix (Rows = True, Columns = Predicted)</caption><thead><tr><th scope="col">True \\ Pred</th>`;
    labels.forEach((l) => { headHtml += `<th scope="col">${l}</th>`; });
    headHtml += `</tr></thead><tbody></tbody>`;
    cmTbl.innerHTML = headHtml;
    const cmBody = cmTbl.querySelector("tbody");
    te.confusion_matrix.matrix.forEach((row, idx) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = labels[idx];
      tr.appendChild(th);
      row.forEach((cell) => {
        const td = document.createElement("td");
        td.textContent = String(cell);
        tr.appendChild(td);
      });
      cmBody.appendChild(tr);
    });
    cmWrap.appendChild(cmTbl);
    container.appendChild(cmWrap);
  }

  // Dataset audit table
  const auditBody = document.getElementById("mp-audit-body");
  auditBody.innerHTML = "";
  Object.values(data.dataset_audit.datasets).forEach((d) => {
    const tr = document.createElement("tr");
    [
      d.dataset_id,
      d.status,
      String(d.record_count),
      (d.verified_sampling_rates_hz || []).join(", ") || "--",
      Object.keys(d.verified_channels || {}).join(" | ") || "--",
      (d.verified_stage1_classes || []).join(", ") || "--",
      d.missing_or_unsupported_notes || "--",
    ].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    auditBody.appendChild(tr);
  });

  // Stage 2 registry table
  const s2Body = document.getElementById("mp-stage2-body");
  s2Body.innerHTML = "";
  data.stage2_registry.forEach((item) => {
    const tr = document.createElement("tr");
    [
      item.display_name,
      item.is_trained ? "Trained" : "Ready (Modular Head)",
      item.positive_sources.join(", "),
      item.description,
    ].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    s2Body.appendChild(tr);
  });

  renderHardwareValidation(data.ad8232_validation);
}

function renderHardwareValidation(hw) {
  const box = document.getElementById("mp-hw-val-box");
  box.innerHTML = "";
  if (!hw) {
    box.textContent = "Hardware validation has not been executed yet. Place AD8232 captures in data/ad8232_recordings/ and click Run Hardware Validation.";
    return;
  }
  const p = document.createElement("p");
  p.textContent = `Status: ${hw.status} · Recordings validated: ${hw.recording_count || 0}`;
  box.appendChild(p);
  if (hw.message) {
    const m = document.createElement("p");
    m.className = "muted";
    m.textContent = hw.message;
    box.appendChild(m);
  }
  if (hw.per_recording && hw.per_recording.length) {
    const ul = document.createElement("ul");
    ul.className = "compact-list";
    hw.per_recording.forEach((r) => {
      const li = document.createElement("li");
      li.textContent = `${r.file} (${r.orig_fs_hz} Hz, ${r.units}): ${r.total_windows} windows, Mean SQI ${(r.mean_sqi * 100).toFixed(0)}%, Mean HR ${r.mean_hr_bpm} bpm, Predictions: ${JSON.stringify(r.prediction_counts)}`;
      ul.appendChild(li);
    });
    box.appendChild(ul);
  }
}

async function refreshPacemakerSim() {
  const pm = await apiJson("/api/pacemaker-sim");
  state.pacemakerEnabled = pm.enabled;
  state.pacemakerPulses = pm.events || [];
  const toggleBtn = document.getElementById("pm-toggle-btn");
  toggleBtn.setAttribute("aria-pressed", pm.enabled ? "true" : "false");
  toggleBtn.textContent = pm.enabled ? "Disable Pacing Simulation" : "Enable Pacing Simulation";
  document.getElementById("pm-trigger-btn").disabled = !pm.enabled;

  const badge = document.getElementById("pm-status-badge");
  const variant = !pm.enabled ? "neutral" : pm.status === "Simulated pacing event" ? "warn" : "ok";
  setBadge(badge, pm.status, variant);

  const log = document.getElementById("pm-event-log");
  log.innerHTML = "";
  if (!pm.events.length) {
    log.innerHTML = `<li class="muted">No simulated event shown.</li>`;
  } else {
    pm.events.forEach((ev) => {
      const li = document.createElement("li");
      li.textContent = `[${formatTimeShort(ev.timestamp)}] ${ev.message}`;
      log.appendChild(li);
    });
  }
  drawPacemakerTimeline();
}

async function refreshSettings() {
  const cfg = await apiJson("/api/settings");
  const notchSel = document.getElementById("set-notch");
  if (!cfg.preprocessing.apply_notch) notchSel.value = "0";
  else notchSel.value = String(Math.round(cfg.preprocessing.notch_freq_hz));
  document.getElementById("set-invert").checked = Boolean(cfg.invert_polarity);
}

function wireEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });

  document.getElementById("ds-select").addEventListener("change", populateRecordDropdown);
  document.getElementById("ds-run-btn").addEventListener("click", runDatasetAnalysis);
  document.getElementById("ds-export-btn").addEventListener("click", () => {
    if (!state.lastDatasetReport) return;
    const blob = new Blob([JSON.stringify(state.lastDatasetReport, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `ecg-analysis-${Date.now()}.json`;
    a.click();
  });

  document.getElementById("ds-upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("ds-file-input");
    if (!fileInput.files.length) return alert("Choose a .csv or .json ECG file first.");
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("duration_sec", document.getElementById("ds-duration-sec").value || "20");
    fd.append("invert_polarity", String(document.getElementById("ds-invert").checked));
    const resp = await fetch("/api/datasets/analyze-upload", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) return alert(data.detail || "Upload analysis failed");
    renderDatasetAnalysis(data);
  });

  document.getElementById("ds-ad8232-btn").addEventListener("click", async () => {
    const fn = document.getElementById("ds-ad8232-select").value;
    if (!fn) return alert("No local AD8232 capture available.");
    const report = await apiJson("/api/datasets/analyze-ad8232", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: fn,
        duration_sec: Number(document.getElementById("ds-duration-sec").value || 20),
        invert_polarity: document.getElementById("ds-invert").checked,
      }),
    });
    renderDatasetAnalysis(report);
  });

function parseSerialEcgLineJs(line) {
  const s = line.trim();
  if (!s || s.startsWith("#") || s.startsWith("!")) return null;
  const parts = s.split(",").map((p) => p.trim());
  if (parts[0].toUpperCase() === "ECG" && parts.length >= 3) {
    const adc = Number(parts[2]);
    if (!Number.isFinite(adc)) return null;
    const lo = (parts.length > 3 && Number(parts[3]) !== 0) || (parts.length > 4 && Number(parts[4]) !== 0);
    return { adc, lo };
  }
  if (parts.length === 1) {
    const adc = Number(parts[0]);
    return Number.isFinite(adc) ? { adc, lo: false } : null;
  }
  return null;
}

async function stopBrowserStreams() {
  state.webSerialActive = false;
  if (state.webSerialReader) {
    try { await state.webSerialReader.cancel(); } catch {}
    state.webSerialReader = null;
  }
  if (state.webSerialPort) {
    try { await state.webSerialPort.close(); } catch {}
    state.webSerialPort = null;
  }
  if (state.webBleChar) {
    try { await state.webBleChar.stopNotifications(); } catch {}
    state.webBleChar = null;
  }
  if (state.webBleDevice && state.webBleDevice.gatt && state.webBleDevice.gatt.connected) {
    try { state.webBleDevice.gatt.disconnect(); } catch {}
  }
  state.webBleDevice = null;
}

async function startBrowserWebSerial() {
  if (!("serial" in navigator)) {
    alert("Browser Web Serial requires Chrome or Edge on desktop over HTTPS or localhost.");
    return;
  }
  await stopBrowserStreams();
  const baudRate = Number(document.getElementById("rt-serial-baud").value || 115200);
  try {
    const port = await navigator.serial.requestPort();
    await port.open({ baudRate });
    state.webSerialPort = port;
    state.webSerialActive = true;
    state.liveBuffer = [];
    state.liveRPeaks = [];

    await apiJson("/api/stream/browser-session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "start", mode: "browser_web_serial", sampling_rate_hz: 250 }),
    });
    refreshOverview();
    announce("Connected via Browser Web Serial.");

    const decoder = new TextDecoderStream();
    const pipeDone = port.readable.pipeTo(decoder.writable).catch(() => {});
    const reader = decoder.readable.getReader();
    state.webSerialReader = reader;

    let buf = "";
    let batch = [];
    let batchLo = false;
    while (state.webSerialActive) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value;
      const lines = buf.split(/\r?\n/);
      buf = lines.pop() || "";
      for (const ln of lines) {
        const parsed = parseSerialEcgLineJs(ln);
        if (!parsed) continue;
        batch.push(parsed.adc);
        batchLo = batchLo || parsed.lo;
        if (batch.length >= 25) {
          if (state.ws && state.ws.readyState === WebSocket.OPEN) {
            state.ws.send(JSON.stringify({ type: "browser_adc_batch", samples_adc: batch, lead_off: batchLo }));
          }
          batch = [];
          batchLo = false;
        }
      }
    }
    await pipeDone;
  } catch (err) {
    if (err && err.name !== "NotFoundError") {
      alert(`Browser Web Serial error: ${err.message}`);
    }
  }
}

async function startBrowserWebBluetooth() {
  if (!("bluetooth" in navigator)) {
    alert("Browser Web Bluetooth requires Chrome or Edge with Bluetooth enabled over HTTPS or localhost.");
    return;
  }
  await stopBrowserStreams();
  const ECG_SVC = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
  const ECG_CHAR = "beb5483e-36e1-4688-b7f5-ea07361b26a8";
  try {
    const dev = await navigator.bluetooth.requestDevice({
      filters: [{ services: [ECG_SVC] }],
      optionalServices: [ECG_SVC],
    });
    state.webBleDevice = dev;
    state.liveBuffer = [];
    state.liveRPeaks = [];

    const server = await dev.gatt.connect();
    const svc = await server.getPrimaryService(ECG_SVC);
    const ch = await svc.getCharacteristic(ECG_CHAR);
    state.webBleChar = ch;

    await apiJson("/api/stream/browser-session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "start", mode: "browser_web_ble", sampling_rate_hz: 250 }),
    });
    refreshOverview();

    ch.addEventListener("characteristicvaluechanged", (ev) => {
      const dv = ev.target.value;
      const arr = Array.from(new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength));
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: "browser_ble_packet", bytes: arr }));
      }
    });
    await ch.startNotifications();
    announce("Connected via Browser Web Bluetooth.");
  } catch (err) {
    if (err && err.name !== "NotFoundError") {
      alert(`Browser BLE error: ${err.message}`);
    }
  }
}

  // Real-time USB Serial, BLE & Recording controls
  document.getElementById("rt-webserial-btn").addEventListener("click", startBrowserWebSerial);
  document.getElementById("rt-webble-btn").addEventListener("click", startBrowserWebBluetooth);
  document.getElementById("rt-serial-refresh-btn").addEventListener("click", refreshSerialPorts);
  document.getElementById("rt-serial-connect-btn").addEventListener("click", async () => {
    const port = document.getElementById("rt-serial-ports").value;
    if (!port) return alert("Select a USB Serial COM port first (or click Refresh COM Ports).");
    const baudrate = Number(document.getElementById("rt-serial-baud").value || 115200);
    state.liveBuffer = [];
    state.liveRPeaks = [];
    try {
      await apiJson("/api/serial/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ port, baudrate, sampling_rate_hz: 250 }),
      });
      refreshOverview();
      refreshRealtimeSnapshot();
      announce(`Connected to ESP32 on ${port}`);
    } catch (err) {
      alert(`USB Serial connect failed: ${err.message}`);
    }
  });
  document.getElementById("rt-serial-disconnect-btn").addEventListener("click", async () => {
    await stopBrowserStreams();
    await apiJson("/api/stream/browser-session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "stop", mode: "browser_web_serial" }),
    });
    await apiJson("/api/serial/disconnect", { method: "POST" });
    await apiJson("/api/ble/disconnect", { method: "POST" });
    refreshRealtimeSnapshot();
    refreshOverview();
  });

  document.getElementById("rt-save-ad8232-btn").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/realtime/save-ad8232-capture", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      announce(`Saved ${res.saved_file} (${res.sample_count} samples) for AD8232 hardware validation.`);
      alert(`Saved ${res.saved_file} (${res.sample_count} samples) to data/ad8232_recordings/.`);
    } catch (err) {
      alert(`Could not save AD8232 capture: ${err.message}`);
    }
  });

  document.getElementById("rt-ble-scan-btn").addEventListener("click", async () => {
    const sel = document.getElementById("rt-ble-devices");
    sel.innerHTML = `<option value="">Scanning BLE (4s)...</option>`;
    try {
      const res = await apiJson("/api/ble/scan", { method: "POST" });
      sel.innerHTML = "";
      if (!res.devices.length) {
        sel.innerHTML = `<option value="">No BLE peripherals found</option>`;
        return;
      }
      res.devices.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.address;
        opt.dataset.name = d.name;
        opt.textContent = `${d.matches_ecg_service ? "[ECG] " : ""}${d.name} (${d.address}, RSSI ${d.rssi})`;
        sel.appendChild(opt);
      });
    } catch (err) {
      sel.innerHTML = `<option value="">Scan error: ${err.message}</option>`;
    }
  });

  document.getElementById("rt-ble-connect-btn").addEventListener("click", async () => {
    const sel = document.getElementById("rt-ble-devices");
    if (!sel.value) return alert("Scan and select an ESP32 BLE device first.");
    const name = sel.selectedOptions[0]?.dataset.name || sel.value;
    try {
      await apiJson("/api/ble/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ address: sel.value, device_name: name, sampling_rate_hz: 250 }),
      });
      refreshOverview();
    } catch (err) {
      alert(`BLE connect failed: ${err.message}`);
    }
  });

  document.getElementById("rt-replay-btn").addEventListener("click", async () => {
    const val = document.getElementById("rt-replay-select").value;
    if (!val) return alert("No local record available for replay.");
    const parts = val.split("|");
    state.liveBuffer = [];
    const payload =
      parts[0] === "physionet"
        ? { source_type: "physionet", dataset_id: parts[1], record_name: parts[2] }
        : { source_type: "ad8232", ad8232_file: parts[1] };
    await apiJson("/api/ble/replay", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    refreshOverview();
    announce("Recorded signal replay stream started.");
  });

  document.getElementById("rt-start-rec-btn").addEventListener("click", async () => {
    const pid = document.getElementById("rt-patient-select").value;
    if (!pid) return alert("Select or register a patient first.");
    await apiJson("/api/realtime/recording/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: pid,
        invert_polarity: document.getElementById("rt-invert").checked,
      }),
    });
    refreshRealtimeSnapshot();
  });

  document.getElementById("rt-pause-rec-btn").addEventListener("click", async () => {
    await apiJson("/api/realtime/recording/pause", { method: "POST" });
    refreshRealtimeSnapshot();
  });

  document.getElementById("rt-stop-rec-btn").addEventListener("click", async () => {
    const res = await apiJson("/api/realtime/recording/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ save: true }),
    });
    refreshRealtimeSnapshot();
    if (res.saved_session) {
      announce(`Saved session ${res.saved_session.session_id}`);
    }
  });

  document.getElementById("rt-clear-alerts-btn").addEventListener("click", async () => {
    await apiJson("/api/alerts/clear", { method: "POST" });
    renderRealtimeAlerts([]);
  });

  // Patient dialog
  const ptDlg = document.getElementById("patient-dialog");
  document.getElementById("rt-new-patient-btn").addEventListener("click", () => ptDlg.showModal());
  document.getElementById("pr-new-patient-btn").addEventListener("click", () => ptDlg.showModal());
  document.getElementById("patient-dialog-close").addEventListener("click", () => ptDlg.close());
  document.getElementById("patient-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await apiJson("/api/patients", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: document.getElementById("dlg-pid").value,
        display_alias: document.getElementById("dlg-alias").value,
        age_group: document.getElementById("dlg-age").value,
        notes: document.getElementById("dlg-notes").value,
      }),
    });
    ptDlg.close();
    refreshPatientsDropdown();
    if (state.activeView === "records") refreshRecordsView();
  });

  // Recording viewer dialog
  const recDlg = document.getElementById("recording-dialog");
  document.getElementById("rec-dialog-close").addEventListener("click", () => recDlg.close());
  document.getElementById("rec-dialog-export").addEventListener("click", () => {
    if (!state.selectedRecording) return;
    const blob = new Blob([JSON.stringify(state.selectedRecording, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${state.selectedRecording.session_id}.json`;
    a.click();
  });

  document.getElementById("pr-refresh-btn").addEventListener("click", refreshRecordsView);
  document.getElementById("pr-search").addEventListener("input", refreshRecordsView);

  document.getElementById("mp-refresh-btn").addEventListener("click", refreshPerformanceView);
  document.getElementById("mp-run-hw-val-btn").addEventListener("click", async () => {
    const hw = await apiJson("/api/model/validate-ad8232", { method: "POST" });
    renderHardwareValidation(hw);
  });

  // Pacemaker simulation
  document.getElementById("pm-toggle-btn").addEventListener("click", async () => {
    await apiJson("/api/pacemaker-sim/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: !state.pacemakerEnabled }),
    });
    refreshPacemakerSim();
  });
  document.getElementById("pm-trigger-btn").addEventListener("click", async () => {
    await apiJson("/api/pacemaker-sim/trigger", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: "Synthetic visual pacing marker" }),
    });
    refreshPacemakerSim();
  });

  document.getElementById("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const notchVal = Number(document.getElementById("set-notch").value);
    await apiJson("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        apply_notch: notchVal > 0,
        notch_freq_hz: notchVal > 0 ? notchVal : 50,
        invert_polarity: document.getElementById("set-invert").checked,
      }),
    });
    announce("Settings saved.");
  });
}

window.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  refreshHealthAndHeader();
  refreshOverview();
  connectWebSocket();
});
