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
  selectedPatientId: null,
  currentPatientReport: null,
  currentSessionReport: null,
  emergencyConfig: null,
  emergencyAudioCtx: null,
  emergencySirenTimer: null,
  emergencySirenMuted: false,
  emergencyCountdownTimer: null,
  activeEmergencyContext: null,
  activeEmergencyAlertId: null,
  patientsCache: [],
  localPreviewRaw: [],
  browserSamplesCount: 0,
  lastServerWaveformAt: 0,
  batchQueue: [],
  batchSending: false,
};

function escHtml(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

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
  validation: {
    title: "Independent Model Validation & Proof",
    subtitle: "Untouched held-out test metrics, ROC-AUC, and real waveform proof inspection",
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
    drawEcgCanvas("rt-ecg-canvas", state.liveBuffer, {
      rPeaks: state.liveRPeaks || [],
      abnormalBeats: state.liveAbnormalBeats || [],
    });
    refreshRealtimeSnapshot();
  }
  if (viewId === "records") refreshRecordsView();
  if (viewId === "performance") refreshPerformanceView();
  if (viewId === "validation") refreshValidationView();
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

  // Highlight abnormal / premature beats
  if (options.abnormalBeats && options.abnormalBeats.length) {
    ctx.fillStyle = "rgba(239, 68, 68, 0.16)";
    options.abnormalBeats.forEach((bIdx) => {
      if (bIdx >= 0 && bIdx < samples.length) {
        const cx = toX(bIdx);
        ctx.fillRect(Math.max(0, cx - 18), 0, 36, h);
      }
    });
  }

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

  // Optional PQRST markers
  if (options.waveMarkers) {
    const markerSpecs = [
      { key: "p_peaks", color: "#38bdf8", label: "P" },
      { key: "q_points", color: "#a78bfa", label: "Q" },
      { key: "s_points", color: "#a78bfa", label: "S" },
      { key: "t_peaks", color: "#2dd4bf", label: "T" },
    ];
    ctx.font = "10px monospace";
    markerSpecs.forEach((ms) => {
      const pts = options.waveMarkers[ms.key] || [];
      ctx.fillStyle = ms.color;
      pts.slice(0, 40).forEach((p) => {
        if (p >= 0 && p < samples.length) {
          const x = toX(p);
          const y = toY(samples[p]);
          ctx.beginPath();
          ctx.arc(x, y, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      });
    });
  }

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

function renderMeasuredFeaturesTable(tbodyId, measurements) {
  const tbody = document.getElementById(tbodyId);
  if (!tbody) return;
  tbody.innerHTML = "";
  if (!measurements || !measurements.items || !measurements.items.length) {
    tbody.innerHTML = `<tr><td colspan="3" class="muted">No measurements extracted yet.</td></tr>`;
    return;
  }
  measurements.items.forEach((it) => {
    const tr = document.createElement("tr");
    const tdLabel = document.createElement("td");
    tdLabel.textContent = `${it.label}`;
    const tdVal = document.createElement("td");
    tdVal.textContent = it.display_value;
    const tdStat = document.createElement("td");
    const badge = document.createElement("span");
    const variant = it.status === "reliable" ? "ok" : it.status === "uncertain" ? "warn" : "neutral";
    badge.className = `badge badge-${variant}`;
    badge.textContent = it.status;
    tdStat.appendChild(badge);
    tr.appendChild(tdLabel);
    tr.appendChild(tdVal);
    tr.appendChild(tdStat);
    tbody.appendChild(tr);
  });
}

function renderExplainableCards(prefix, pred, measurements) {
  const measBox = document.getElementById(`${prefix}-why-measured`);
  const attrBox = document.getElementById(`${prefix}-why-attribution`);
  const guideBox = document.getElementById(`${prefix}-guidance-box`);
  if (!measBox || !attrBox || !guideBox) return;

  // 1. Measured ECG Evidence (strictly separated from model attribution)
  measBox.innerHTML = "";
  measBox.classList.remove("muted");
  const m = measurements || (pred ? pred.measurements : null);
  if (m && m.by_key) {
    const k = m.by_key;
    const ul = document.createElement("ul");
    ul.className = "compact-list";
    [
      `Heart Rate: ${k.hr_avg?.display_value || "--"} (min ${k.hr_min?.display_value || "--"}, max ${k.hr_max?.display_value || "--"})`,
      `RR Mean / SDNN / RMSSD: ${k.rr_mean?.display_value || "--"} / ${k.rr_std?.display_value || "--"} / ${k.rr_rmssd?.display_value || "--"}`,
      `QRS Duration: ${k.qrs_duration?.display_value || "--"} (${k.qrs_duration?.status || "unavailable"})`,
      `P-Wave / PR Interval: ${k.p_amp?.display_value || "--"} / ${k.pr_interval?.display_value || "--"}`,
      `Premature Beats: ${k.premature_beat_count?.display_value || "--"} · SQI: ${k.sqi_score?.display_value || "--"}`,
    ].forEach((txt) => {
      const li = document.createElement("li");
      li.textContent = txt;
      ul.appendChild(li);
    });
    measBox.appendChild(ul);
    if (m.unreliable_flags && m.unreliable_flags.length) {
      const p = document.createElement("p");
      p.className = "muted mt-sm";
      p.textContent = `Quality notes: ${m.unreliable_flags.join("; ")}`;
      measBox.appendChild(p);
    }
  } else {
    measBox.textContent = "Awaiting ECG measurements.";
  }

  // 2. Model Attribution (44 actual model inputs)
  attrBox.innerHTML = "";
  attrBox.classList.remove("muted");
  const expl = pred ? pred.explanation : null;
  if (expl && expl.top_supporting_features && expl.top_supporting_features.length) {
    const meth = document.createElement("p");
    meth.className = "muted";
    meth.textContent = `${expl.method} -> ${expl.target_display_name}`;
    attrBox.appendChild(meth);

    const ul = document.createElement("ul");
    ul.className = "compact-list";
    expl.top_supporting_features.forEach((f) => {
      const li = document.createElement("li");
      li.textContent = `${f.label} = ${f.model_input_value} (+${f.contribution.toFixed(3)} toward ${expl.target_class})`;
      ul.appendChild(li);
    });
    attrBox.appendChild(ul);

    if (expl.why_not_runner_up && expl.why_not_runner_up.length && expl.runner_up_display_name) {
      const rp = document.createElement("p");
      rp.className = "muted mt-sm";
      rp.textContent = `Why not ${expl.runner_up_display_name}: driven by ${expl.why_not_runner_up.map((r) => `${r.label} (+${r.advantage_over_runner_up.toFixed(3)})`).join(", ")}.`;
      attrBox.appendChild(rp);
    }
    const note = document.createElement("p");
    note.className = "muted mt-sm";
    note.textContent = expl.input_scope_note;
    attrBox.appendChild(note);
  } else {
    attrBox.textContent = pred && !pred.sqi?.is_acceptable
      ? "Model attribution withheld because signal quality failed SQI checks."
      : "Model attribution unavailable for this window.";
  }

  // 3. Recommended Next Steps (Condition-specific educational guidance + urgency rules)
  guideBox.innerHTML = "";
  guideBox.classList.remove("muted");
  const g = pred ? pred.guidance : null;
  if (g) {
    const urg = document.createElement("div");
    urg.className = `urgency-box urgency-${g.urgency.level}`;
    const uStrong = document.createElement("strong");
    uStrong.textContent = `${g.urgency.label}: `;
    urg.appendChild(uStrong);
    urg.appendChild(document.createTextNode(g.urgency.summary));
    guideBox.appendChild(urg);

    const rows = [
      ["What it is", g.what_it_is],
      ["Electrical mechanism", g.electrical_mechanism],
      ["ECG characteristics", g.common_ecg_characteristics],
      ["Possible symptoms", g.possible_symptoms],
      ["Possible causes", g.possible_causes],
      ["Clinical evaluation", g.clinical_evaluation],
      ["Clinician approaches", g.treatment_approaches],
    ];
    const ul = document.createElement("ul");
    ul.className = "compact-list";
    rows.forEach(([k, v]) => {
      const li = document.createElement("li");
      const b = document.createElement("strong");
      b.textContent = `${k}: `;
      li.appendChild(b);
      li.appendChild(document.createTextNode(v));
      ul.appendChild(li);
    });
    guideBox.appendChild(ul);

    const red = document.createElement("p");
    red.className = "safety-note";
    red.textContent = g.emergency_red_flags;
    guideBox.appendChild(red);

    if (g.sources && g.sources.length) {
      const srcP = document.createElement("p");
      srcP.className = "muted mt-sm";
      srcP.textContent = "Sources: ";
      g.sources.forEach((s, idx) => {
        if (idx > 0) srcP.appendChild(document.createTextNode(" · "));
        const a = document.createElement("a");
        a.href = s.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.style.color = "#38bdf8";
        a.textContent = s.title;
        srcP.appendChild(a);
      });
      guideBox.appendChild(srcP);
    }
  } else {
    guideBox.textContent = "Awaiting classification.";
  }
}

function renderDatasetAnalysis(report) {
  state.lastDatasetReport = report;
  document.getElementById("ds-export-btn").disabled = false;

  const m = report.metadata;
  document.getElementById("ds-meta-source").textContent = m.source_name;
  document.getElementById("ds-meta-channel").textContent = `${m.selected_channel} (from ${m.all_channels.join(", ")})`;
  document.getElementById("ds-meta-fs").textContent = `${m.orig_fs_hz} Hz -> ${m.target_fs_hz} Hz (${m.filter_settings || ""})`;
  document.getElementById("ds-meta-dur").textContent = `${m.analyzed_duration_sec} s (total ${m.total_duration_sec} s) · ${m.units}`;
  document.getElementById("ds-meta-hr").textContent = `${report.beats.beat_count} beats · ${report.beats.hr_bpm} bpm`;
  document.getElementById("ds-meta-label").textContent = m.record_label || (report.expert_annotations.rhythms.length ? report.expert_annotations.rhythms.map((r) => r.aux_note).join(", ") : "Beat/rhythm annotations overlaid");

  const s = report.summary;
  const repWin = s.representative_window;
  const box = document.getElementById("ds-results-summary");
  box.innerHTML = "";
  const strong = document.createElement("strong");
  strong.textContent = s.dominant_display_name;
  box.appendChild(strong);

  const stats = document.createElement("p");
  stats.textContent = `Windows: ${s.windows_analyzed} · Confidence: ${(s.mean_confidence * 100).toFixed(1)}% · Mean SQI: ${(s.mean_sqi * 100).toFixed(0)}% · Model: ${s.model_version} · Time: ${formatTimeShort(report.analyzed_at_utc)}`;
  box.appendChild(stats);

  if (repWin && repWin.stage2_findings && repWin.stage2_findings.length) {
    const s2p = document.createElement("p");
    s2p.textContent = `Stage 2 findings: ${repWin.stage2_findings.map((f) => `${f.display_name} (${(f.probability * 100).toFixed(0)}%)`).join(", ")}`;
    box.appendChild(s2p);
  }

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
    waveMarkers: report.measurements?.wave_markers,
    abnormalBeats: report.measurements?.abnormal_beat_indices,
    expertBeats: report.expert_annotations.beats,
    durationSec: m.analyzed_duration_sec,
  });

  renderMeasuredFeaturesTable("ds-meas-body", report.measurements);
  renderExplainableCards("ds", repWin, report.measurements);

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
    if (p.r_peaks_in_window && state.liveBuffer.length > 0) {
      const offset = Math.max(0, state.liveBuffer.length - 1250);
      state.liveRPeaks = p.r_peaks_in_window.map((idx) => offset + idx).filter((idx) => idx < state.liveBuffer.length);
    }
    if (p.measurements) {
      renderMeasuredFeaturesTable("rt-meas-body", p.measurements);
      if (p.measurements.abnormal_beat_indices && state.liveBuffer.length > 0) {
        const offset = Math.max(0, state.liveBuffer.length - 1250);
        state.liveAbnormalBeats = p.measurements.abnormal_beat_indices
          .map((idx) => offset + idx)
          .filter((idx) => idx < state.liveBuffer.length);
      } else {
        state.liveAbnormalBeats = [];
      }
    }
    renderExplainableCards("rt", p, p.measurements);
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

  if (msg.waveform_window && msg.waveform_window.length > 1) {
    state.lastServerWaveformAt = Date.now();
    state.liveBuffer = msg.waveform_window.slice(-1250);
    if (state.activeView === "realtime") {
      drawEcgCanvas("rt-ecg-canvas", state.liveBuffer, {
        rPeaks: state.liveRPeaks || [],
        abnormalBeats: state.liveAbnormalBeats || [],
      });
    } else if (state.activeView === "overview") {
      drawEcgCanvas("ov-ecg-canvas", state.liveBuffer, {
        rPeaks: state.liveRPeaks || [],
        abnormalBeats: state.liveAbnormalBeats || [],
      });
    }
  } else if (msg.samples_filtered && msg.samples_filtered.length) {
    state.lastServerWaveformAt = Date.now();
    const shift = msg.samples_filtered.length;
    state.liveBuffer.push(...msg.samples_filtered);
    if (state.liveRPeaks) {
      state.liveRPeaks = state.liveRPeaks.map((p) => p - shift).filter((p) => p >= 0);
    }
    if (state.liveAbnormalBeats) {
      state.liveAbnormalBeats = state.liveAbnormalBeats.map((p) => p - shift).filter((p) => p >= 0);
    }
    if (state.liveBuffer.length > 1500) {
      const trim = state.liveBuffer.length - 1500;
      state.liveBuffer = state.liveBuffer.slice(-1500);
      if (state.liveRPeaks) {
        state.liveRPeaks = state.liveRPeaks.map((p) => p - trim).filter((p) => p >= 0);
      }
      if (state.liveAbnormalBeats) {
        state.liveAbnormalBeats = state.liveAbnormalBeats.map((p) => p - trim).filter((p) => p >= 0);
      }
    }
    if (state.activeView === "realtime") {
      drawEcgCanvas("rt-ecg-canvas", state.liveBuffer, {
        rPeaks: state.liveRPeaks || [],
        abnormalBeats: state.liveAbnormalBeats || [],
      });
    } else if (state.activeView === "overview") {
      drawEcgCanvas("ov-ecg-canvas", state.liveBuffer, {
        rPeaks: state.liveRPeaks || [],
        abnormalBeats: state.liveAbnormalBeats || [],
      });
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
      if (payload.emergency_trigger && payload.emergency_trigger.should_alert) {
        handleIncomingEmergencyTrigger(payload.emergency_trigger);
      }
    } else if (payload.type === "emergency_alert" && payload.event) {
      showDispatchedEmergencyEvent(payload.event);
    }
  };
  ws.onclose = () => {
    setTimeout(connectWebSocket, 3000);
  };
  state.ws = ws;
}

function drawHrTrendChart(canvasId, points, isIntraSession) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, w, h);

  if (!points || !points.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillText("No heart monitoring sessions available yet to plot HR trends.", 24, h / 2);
    return;
  }

  const padL = 48;
  const padR = 46;
  const padT = 20;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const hrVals = points.map((p) => (isIntraSession ? p.hr_bpm : p.hr_avg)).filter((v) => Number.isFinite(v) && v > 0);
  const minAll = [35, ...hrVals, ...points.map((p) => p.hr_min).filter((v) => Number.isFinite(v) && v > 0)];
  const maxAll = [130, ...hrVals, ...points.map((p) => p.hr_max).filter((v) => Number.isFinite(v) && v > 0)];
  const yMin = Math.max(20, Math.floor(Math.min(...minAll) / 10) * 10 - 5);
  const yMax = Math.min(220, Math.ceil(Math.max(...maxAll) / 10) * 10 + 5);

  const toX = (idx) => (points.length === 1 ? padL + plotW / 2 : padL + (idx / (points.length - 1)) * plotW);
  const toY = (val) => padT + plotH - ((val - yMin) / Math.max(1, yMax - yMin)) * plotH;

  // Normal resting HR reference band (60-100 BPM)
  const y100 = toY(Math.min(yMax, 100));
  const y60 = toY(Math.max(yMin, 60));
  if (y60 > y100) {
    ctx.fillStyle = "rgba(20, 184, 166, 0.12)";
    ctx.fillRect(padL, y100, plotW, y60 - y100);
  }

  // Horizontal grid + BPM labels
  ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";
  for (let tick = Math.ceil(yMin / 20) * 20; tick <= yMax; tick += 20) {
    const y = toY(tick);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${tick}`, 8, y + 4);
  }

  // Min-Max HR shaded band (multi-session)
  if (!isIntraSession && points.length >= 2) {
    const validRangePts = points
      .map((p, idx) => ({ idx, lo: p.hr_min, hi: p.hr_max }))
      .filter((r) => Number.isFinite(r.lo) && Number.isFinite(r.hi));
    if (validRangePts.length >= 2) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.15)";
      ctx.beginPath();
      validRangePts.forEach((r, i) => {
        const x = toX(r.idx);
        const y = toY(r.hi);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = validRangePts.length - 1; i >= 0; i -= 1) {
        const r = validRangePts[i];
        ctx.lineTo(toX(r.idx), toY(r.lo));
      }
      ctx.closePath();
      ctx.fill();
    }
  }

  // Avg HR line
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  let started = false;
  points.forEach((p, idx) => {
    const v = isIntraSession ? p.hr_bpm : p.hr_avg;
    if (!Number.isFinite(v) || v <= 0) return;
    const x = toX(idx);
    const y = toY(v);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();

  points.forEach((p, idx) => {
    const v = isIntraSession ? p.hr_bpm : p.hr_avg;
    if (!Number.isFinite(v) || v <= 0) return;
    const x = toX(idx);
    const y = toY(v);
    ctx.fillStyle = p.urgency_level === "emergency_warning" ? "#ef4444" : "#38bdf8";
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
    if (points.length <= 12 || idx === 0 || idx === points.length - 1) {
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "10px monospace";
      ctx.fillText(`${Math.round(v)}`, x - 10, y - 8);
    }
  });

  // SDNN secondary line (when multi-session)
  if (!isIntraSession) {
    const sdnnPts = points.map((p, idx) => ({ idx, val: p.rr_std })).filter((r) => Number.isFinite(r.val));
    if (sdnnPts.length >= 1) {
      const sdMax = Math.max(120, ...sdnnPts.map((s) => s.val));
      const toYsd = (v) => padT + plotH - (v / sdMax) * plotH;
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      sdnnPts.forEach((s, i) => {
        const x = toX(s.idx);
        const y = toYsd(s.val);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      sdnnPts.forEach((s) => {
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(toX(s.idx), toYsd(s.val), 3, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.fillStyle = "#f59e0b";
      ctx.font = "10px monospace";
      ctx.fillText("SDNN", w - 38, padT + 10);
    }
  }

  // X-axis labels
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px monospace";
  const stepLbl = Math.max(1, Math.ceil(points.length / 6));
  points.forEach((p, idx) => {
    if (idx % stepLbl !== 0 && idx !== points.length - 1) return;
    const x = toX(idx);
    const lbl = isIntraSession
      ? `${p.start_sec}s`
      : formatTimeShort(p.start_timestamp);
    ctx.fillText(lbl, Math.max(padL, Math.min(w - 75, x - 20)), h - 10);
  });
}

function drawIntervalsTrendChart(canvasId, points, isIntraSession) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, w, h);

  if (!points || !points.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillText("No interval or SQI trend data available yet.", 24, h / 2);
    return;
  }

  const padL = 48;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const toX = (idx) => (points.length === 1 ? padL + plotW / 2 : padL + (idx / (points.length - 1)) * plotW);

  if (isIntraSession) {
    // Plot SQI % bars and Confidence % line across windows
    const toY = (pct) => padT + plotH - (Math.min(100, Math.max(0, pct)) / 100) * plotH;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
    ctx.font = "11px monospace";
    ctx.fillStyle = "#94a3b8";
    [0, 25, 50, 75, 100].forEach((t) => {
      const y = toY(t);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${t}%`, 8, y + 4);
    });

    const barW = Math.max(4, Math.min(22, plotW / Math.max(points.length * 1.6, 2)));
    points.forEach((p, idx) => {
      const x = toX(idx) - barW / 2;
      const y = toY(p.sqi_score || 0);
      ctx.fillStyle = (p.sqi_score || 0) >= 45 ? "rgba(20, 184, 166, 0.32)" : "rgba(239, 68, 68, 0.35)";
      ctx.fillRect(x, y, barW, padT + plotH - y);
    });

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const x = toX(idx);
      const y = toY(p.confidence || 0);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px monospace";
    ctx.fillText("Window Confidence % (line) & SQI % (bars)", padL + 6, padT + 12);
    return;
  }

  // Multi-session Intervals (QTc, QRS, PR in ms) + SQI bars
  const yMax = 550;
  const toYms = (ms) => padT + plotH - (Math.min(yMax, Math.max(0, ms)) / yMax) * plotH;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";
  [100, 200, 300, 450].forEach((ms) => {
    const y = toYms(ms);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${ms}`, 8, y + 4);
  });

  // 450ms QTc upper reference line
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
  ctx.beginPath();
  ctx.moveTo(padL, toYms(450));
  ctx.lineTo(w - padR, toYms(450));
  ctx.stroke();
  ctx.restore();

  // SQI % bars scaled at bottom 25%
  const barW = Math.max(8, Math.min(28, plotW / Math.max(points.length * 2, 2)));
  points.forEach((p, idx) => {
    const sqiH = ((p.mean_sqi || 0) * 100) * 0.6;
    const x = toX(idx) - barW / 2;
    ctx.fillStyle = "rgba(20, 184, 166, 0.25)";
    ctx.fillRect(x, padT + plotH - sqiH, barW, sqiH);
  });

  const seriesSpecs = [
    { key: "qtc_interval", color: "#38bdf8" },
    { key: "pr_interval", color: "#a78bfa" },
    { key: "qrs_duration", color: "#14b8a6" },
  ];
  seriesSpecs.forEach((sp) => {
    const pts = points.map((p, idx) => ({ idx, val: p[sp.key] })).filter((r) => Number.isFinite(r.val));
    if (!pts.length) return;
    ctx.strokeStyle = sp.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((pt, i) => {
      const x = toX(pt.idx);
      const y = toYms(pt.val);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    pts.forEach((pt) => {
      ctx.fillStyle = sp.color;
      ctx.beginPath();
      ctx.arc(toX(pt.idx), toYms(pt.val), 3.5, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px monospace";
  const stepLbl = Math.max(1, Math.ceil(points.length / 6));
  points.forEach((p, idx) => {
    if (idx % stepLbl !== 0 && idx !== points.length - 1) return;
    const x = toX(idx);
    ctx.fillText(formatTimeShort(p.start_timestamp), Math.max(padL, Math.min(w - 75, x - 20)), h - 10);
  });
}

function drawMedicalPaperEcgStrip(canvasId, strip) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !strip || !strip.samples_filtered || strip.samples_filtered.length < 2) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const samples = strip.samples_filtered;

  // Authentic clinical ECG paper background
  ctx.fillStyle = "#fff8f8";
  ctx.fillRect(0, 0, w, h);

  // 1mm minor & 5mm major pink/red ECG paper grid
  const minor = 10;
  ctx.strokeStyle = "rgba(220, 38, 38, 0.12)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= w; x += minor) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = 0; y <= h; y += minor) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  ctx.strokeStyle = "rgba(220, 38, 38, 0.28)";
  ctx.beginPath();
  for (let x = 0; x <= w; x += minor * 5) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = 0; y <= h; y += minor * 5) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < samples.length; i += 1) {
    if (samples[i] < minV) minV = samples[i];
    if (samples[i] > maxV) maxV = samples[i];
  }
  if (maxV - minV < 0.4) {
    const mid = (maxV + minV) / 2;
    minV = mid - 0.5;
    maxV = mid + 0.5;
  }
  const pad = (maxV - minV) * 0.16;
  minV -= pad;
  maxV += pad;

  const calZoneW = 46;
  const plotLeft = calZoneW + 6;
  const plotW = w - plotLeft - 12;
  const toX = (idx) => plotLeft + (idx / (samples.length - 1)) * plotW;
  const toY = (val) => h - 22 - ((val - minV) / (maxV - minV)) * (h - 38);

  // Standard 1.0 mV calibration pulse on left
  const baseY = toY(0);
  const pulseTopY = Math.max(18, toY(1.0));
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(8, baseY);
  ctx.lineTo(16, baseY);
  ctx.lineTo(16, pulseTopY);
  ctx.lineTo(32, pulseTopY);
  ctx.lineTo(32, baseY);
  ctx.lineTo(40, baseY);
  ctx.stroke();

  // Premature / outlier beat red highlight
  if (strip.abnormal_beat_indices && strip.abnormal_beat_indices.length) {
    ctx.fillStyle = "rgba(220, 38, 38, 0.14)";
    strip.abnormal_beat_indices.forEach((bIdx) => {
      if (bIdx >= 0 && bIdx < samples.length) {
        const cx = toX(bIdx);
        ctx.fillRect(Math.max(plotLeft, cx - 14), 0, 28, h - 18);
      }
    });
  }

  // ECG trace
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 1.55;
  ctx.beginPath();
  const stride = Math.max(1, Math.floor(samples.length / (plotW * 2)));
  for (let i = 0; i < samples.length; i += stride) {
    const x = toX(i);
    const y = toY(samples[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // R-peaks & P/T markers
  const wm = strip.wave_markers || {};
  (wm.p_peaks || []).forEach((p) => {
    if (p >= 0 && p < samples.length) {
      ctx.fillStyle = "#0284c7";
      ctx.beginPath();
      ctx.arc(toX(p), toY(samples[p]), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });
  (wm.t_peaks || []).forEach((p) => {
    if (p >= 0 && p < samples.length) {
      ctx.fillStyle = "#0d9488";
      ctx.beginPath();
      ctx.arc(toX(p), toY(samples[p]), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });
  (wm.r_peaks || []).forEach((p) => {
    if (p >= 0 && p < samples.length) {
      ctx.fillStyle = "#d97706";
      ctx.beginPath();
      ctx.arc(toX(p), toY(samples[p]), 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Footer calibration stamp
  ctx.fillStyle = "#334155";
  ctx.font = "11px monospace";
  ctx.fillText(
    `25 mm/s · 10 mm/mV · ${strip.fs_hz || 250} Hz · Strip Offset: ${strip.start_sec || 0}s–${((strip.start_sec || 0) + (strip.duration_sec || 10)).toFixed(1)}s · Amber=R · Blue=P · Teal=T`,
    10,
    h - 6
  );
}

function flagCssClass(flag) {
  if (!flag) return "med-flag-na";
  const f = flag.toLowerCase();
  if (f.includes("within") || f === "acceptable" || f.includes("none")) return "med-flag-ok";
  if (f.includes("above") || f.includes("below") || f === "present" || f === "degraded") return "med-flag-warn";
  if (f.includes("not reliably")) return "med-flag-na";
  return "med-flag-ok";
}

function buildMedicalReportHtmlBody(patientReport, sessionReport) {
  const wf = sessionReport || (patientReport ? patientReport.selected_waveform_report : null);
  const pt = (wf && wf.patient) || (patientReport && patientReport.patient) || {};
  if (!wf) {
    return `
      <div class="med-header">
        <div>
          <div class="med-brand">CardioScreen Lab &middot; Clinical Screening Summary</div>
          <h3 class="med-title">Patient Cardiac Monitoring Report</h3>
        </div>
        <div class="med-meta-right">
          <div>Generated: ${escHtml(new Date().toLocaleString())}</div>
          <div>Patient ID: <strong>${escHtml(pt.patient_id || "--")}</strong></div>
        </div>
      </div>
      <p>No saved ECG recording sessions exist for this patient yet. Record a session in Real-Time Monitoring to generate a full Waveform Classification Report.</p>
    `;
  }

  const sess = wf.session || {};
  const cs = wf.classification_summary || {};
  const urg = cs.urgency || { level: "routine_followup", label: "Routine Follow-Up", summary: "" };
  const meas = wf.measurements || { items: [] };
  const guide = wf.clinical_guidance || {};
  const expl = wf.explainability;
  const trends = patientReport ? patientReport.trends : null;

  const probRows = Object.entries(cs.mean_class_probabilities || {})
    .sort((a, b) => b[1] - a[1])
    .map(([cls, p]) => {
      const pct = (p * 100).toFixed(1);
      return `
        <div class="med-prob-row">
          <span>${escHtml(cls)}</span>
          <div class="med-prob-track"><div class="med-prob-fill" style="width:${pct}%"></div></div>
          <span><strong>${pct}%</strong></span>
        </div>
      `;
    })
    .join("");

  const s2Rows = (cs.stage2_detections || []).length
    ? cs.stage2_detections
        .map(
          (s) =>
            `<li><strong>${escHtml(s.display_name)}</strong>: flagged in ${s.window_count} window(s), peak probability ${(s.max_probability * 100).toFixed(1)}%</li>`
        )
        .join("")
    : `<li>No high-acuity Stage 2 rhythm overrides triggered.</li>`;

  const measRows = (meas.items || [])
    .map(
      (it) => `
      <tr>
        <td>${escHtml(it.label)}</td>
        <td><strong>${escHtml(it.display_value)}</strong></td>
        <td>${escHtml(it.reference_range || "--")}</td>
        <td><span class="med-flag ${flagCssClass(it.clinical_flag)}">${escHtml(it.clinical_flag || it.status)}</span></td>
        <td>${escHtml(it.status)}</td>
      </tr>
    `
    )
    .join("");

  const winRows = (wf.windows || [])
    .slice(0, 60)
    .map(
      (w) => `
      <tr>
        <td>${escHtml(w.start_sec)}–${escHtml(w.end_sec)} s</td>
        <td>${escHtml(w.display_name)}</td>
        <td>${(w.confidence * 100).toFixed(1)}%</td>
        <td>${(w.sqi_score * 100).toFixed(0)}%</td>
        <td>${w.hr_bpm ? `${w.hr_bpm} BPM` : "--"}</td>
        <td>${escHtml((w.stage2_findings || []).map((f) => f.display_name).join(", ") || w.reason || "--")}</td>
      </tr>
    `
    )
    .join("");

  const trendRows =
    trends && trends.session_series && trends.session_series.length
      ? trends.session_series
          .map(
            (s) => `
          <tr>
            <td>${escHtml(s.session_id)}</td>
            <td>${escHtml(new Date(s.start_timestamp).toLocaleString())}</td>
            <td>${escHtml(s.duration_sec)} s</td>
            <td>${s.hr_avg !== null ? `${s.hr_avg} BPM` : "--"}</td>
            <td>${s.rr_std !== null ? `${s.rr_std} ms` : "--"}</td>
            <td>${s.qtc_interval !== null ? `${s.qtc_interval} ms` : "--"}</td>
            <td>${(s.mean_sqi * 100).toFixed(0)}%</td>
            <td>${escHtml(s.dominant_class)}</td>
          </tr>
        `
          )
          .join("")
      : "";

  const emgList = [...(wf.emergency_events || []), ...(patientReport ? patientReport.emergency_events || [] : [])];
  const uniqueEmg = Array.from(new Map(emgList.map((e) => [e.alert_id, e])).values());
  const emgHtml = uniqueEmg.length
    ? uniqueEmg
        .map(
          (e) =>
            `<li>[${escHtml(new Date(e.timestamp_utc).toLocaleString())}] <strong>${escHtml(e.trigger_type)}</strong> — ${escHtml(e.reason)} (Channels: ${escHtml((e.channels_attempted || []).join(", "))})</li>`
        )
        .join("")
    : `<li>No critical emergency escalations recorded.</li>`;

  const explHtml =
    expl && expl.top_supporting_features
      ? expl.top_supporting_features
          .map((f) => `<li>${escHtml(f.label)} = ${escHtml(f.model_input_value)} (+${f.contribution.toFixed(3)})</li>`)
          .join("")
      : `<li>Feature attribution unavailable or withheld due to signal quality gating.</li>`;

  return `
    <div class="med-header">
      <div>
        <div class="med-brand">CardioScreen Lab &middot; Automated Single-Lead ECG Screening Report</div>
        <h3 class="med-title">Patient Monitoring &amp; Waveform Classification Report</h3>
      </div>
      <div class="med-meta-right">
        <div>Report ID: <strong>${escHtml(wf.report_id)}</strong></div>
        <div>Generated: ${escHtml(new Date(wf.generated_at_utc).toLocaleString())}</div>
        <div class="med-urgency-pill med-urg-${escHtml(urg.level)}">${escHtml(urg.label)}</div>
      </div>
    </div>

    <div class="med-section">
      <h4 class="med-section-title">1. Patient Demographics &amp; Recording Acquisition</h4>
      <div class="med-grid-2">
        <table class="med-kv-table">
          <tbody>
            <tr><th>Patient ID / Code</th><td><strong>${escHtml(pt.patient_id)}</strong> (${escHtml(pt.display_alias || "--")})</td></tr>
            <tr><th>Age Group / Sex</th><td>${escHtml(pt.age_group || "unspecified")} / ${escHtml(pt.sex || "unspecified")}</td></tr>
            <tr><th>Emergency Contact</th><td>${escHtml(pt.emergency_contact_name || "--")} ${pt.emergency_contact_phone ? `(${escHtml(pt.emergency_contact_phone)})` : ""}</td></tr>
            <tr><th>Attending Clinician</th><td>${escHtml(pt.clinician_name || "Unassigned")}</td></tr>
            <tr><th>Clinical Notes</th><td>${escHtml(pt.notes || "None recorded")}</td></tr>
          </tbody>
        </table>
        <table class="med-kv-table">
          <tbody>
            <tr><th>Session ID</th><td><code>${escHtml(sess.session_id)}</code></td></tr>
            <tr><th>Acquisition Window</th><td>${escHtml(new Date(sess.start_timestamp).toLocaleString())} &rarr; ${escHtml(new Date(sess.end_timestamp).toLocaleTimeString())} (${escHtml(sess.duration_sec)} s)</td></tr>
            <tr><th>Device / Lead</th><td>${escHtml(sess.device_id)} &middot; ${escHtml(sess.lead_configuration)}</td></tr>
            <tr><th>Sampling &amp; Filters</th><td>${escHtml(sess.sampling_frequency)} Hz &rarr; ${escHtml(sess.target_fs_hz)} Hz &middot; ${escHtml(sess.filter_settings)}</td></tr>
            <tr><th>Packet Integrity &amp; Model</th><td>Lost: ${escHtml(sess.missing_data_indicators?.packets_lost ?? 0)} (${escHtml(sess.missing_data_indicators?.packet_loss_percent ?? 0)}%) &middot; Model: ${escHtml(sess.model_version)}</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="med-section">
      <h4 class="med-section-title">2. Waveform Classification Verdict &amp; Screening Impression</h4>
      <div class="med-grid-2">
        <div>
          <p style="margin:0 0 0.4rem;"><strong>Dominant Classification:</strong> ${escHtml(cs.dominant_display_name)}</p>
          <p style="margin:0 0 0.5rem;">Windows Analyzed: <strong>${escHtml(cs.windows_analyzed)}</strong> &middot; Mean Confidence: <strong>${((cs.mean_confidence || 0) * 100).toFixed(1)}%</strong> &middot; Mean SQI: <strong>${((cs.mean_sqi || 0) * 100).toFixed(0)}%</strong></p>
          <ul class="compact-list">${(cs.clinical_impression || []).map((line) => `<li>${escHtml(line)}</li>`).join("")}</ul>
          <p style="margin:0.5rem 0 0.25rem;"><strong>Stage 2 High-Acuity Rhythm Screening:</strong></p>
          <ul class="compact-list">${s2Rows}</ul>
        </div>
        <div>
          <p style="margin:0 0 0.4rem;"><strong>Mean Stage 1 Class Probabilities Across Session:</strong></p>
          ${probRows || '<p style="color:#64748b;">Probability breakdown unavailable.</p>'}
        </div>
      </div>
    </div>

    <div class="med-section">
      <h4 class="med-section-title">3. Calibrated Single-Lead ECG Strip (25 mm/s &middot; 10 mm/mV)</h4>
      <div class="med-ecg-strip-wrap">
        <canvas id="pr-report-ecg-canvas" class="med-ecg-canvas" width="960" height="220" aria-label="Medical ECG diagnostic print strip"></canvas>
      </div>
    </div>

    <div class="med-section">
      <h4 class="med-section-title">4. Quantitative ECG Measurements &amp; Reference Ranges</h4>
      <table class="med-data-table">
        <thead>
          <tr>
            <th>Parameter</th>
            <th>Measured Value</th>
            <th>Reference Range</th>
            <th>Clinical Flag</th>
            <th>Reliability</th>
          </tr>
        </thead>
        <tbody>${measRows}</tbody>
      </table>
    </div>

    ${
      trendRows
        ? `
    <div class="med-section">
      <h4 class="med-section-title">5. Longitudinal Heart Monitoring Trends (${escHtml(trends.session_count)} Session(s), ${escHtml(Math.round(trends.total_monitored_sec))} s Total)</h4>
      <ul class="compact-list" style="margin-bottom:0.5rem;">${(trends.clinical_trend_notes || []).map((n) => `<li>${escHtml(n)}</li>`).join("")}</ul>
      <table class="med-data-table">
        <thead>
          <tr><th>Session ID</th><th>Recorded At</th><th>Duration</th><th>Avg HR</th><th>SDNN</th><th>QTc</th><th>Mean SQI</th><th>Dominant Pattern</th></tr>
        </thead>
        <tbody>${trendRows}</tbody>
      </table>
    </div>`
        : ""
    }

    <div class="med-section">
      <h4 class="med-section-title">6. Window-by-Window Waveform Classification Log</h4>
      <table class="med-data-table">
        <thead>
          <tr><th>Window</th><th>Classification</th><th>Confidence</th><th>SQI</th><th>HR</th><th>Notes / Stage 2</th></tr>
        </thead>
        <tbody>${winRows || '<tr><td colspan="6">Recording shorter than 5-second analysis window.</td></tr>'}</tbody>
      </table>
    </div>

    <div class="med-section">
      <h4 class="med-section-title">7. Explainable AI Attribution, Clinical Guidance &amp; Escalation Log</h4>
      <div class="med-grid-2">
        <div>
          <p style="margin:0 0 0.3rem;"><strong>Top Model Input Attribution (44 Features):</strong></p>
          <ul class="compact-list">${explHtml}</ul>
          <p style="margin:0.6rem 0 0.3rem;"><strong>Emergency Escalation History:</strong></p>
          <ul class="compact-list">${emgHtml}</ul>
        </div>
        <div>
          <p style="margin:0 0 0.3rem;"><strong>Recommended Next Steps (${escHtml(urg.label)}):</strong></p>
          <ul class="compact-list">
            <li><strong>Clinical Evaluation:</strong> ${escHtml(guide.clinical_evaluation || "--")}</li>
            <li><strong>Mechanism:</strong> ${escHtml(guide.electrical_mechanism || "--")}</li>
            <li><strong>Urgency Summary:</strong> ${escHtml(urg.summary || "--")}</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="med-section">
      <div class="med-signoff-grid">
        <div class="med-signoff-box">Reviewed By (Clinician Name / ID)</div>
        <div class="med-signoff-box">Signature</div>
        <div class="med-signoff-box">Date / Time / Facility</div>
      </div>
      <div class="med-disclaimer">${escHtml(wf.disclaimer)}</div>
    </div>
  `;
}

function renderRecordsTrendsAndReport(patientReport, sessionReportOverride = null) {
  state.currentPatientReport = patientReport;
  const activeWf = sessionReportOverride || (patientReport ? patientReport.selected_waveform_report : null);
  state.currentSessionReport = activeWf;

  const trends = patientReport ? patientReport.trends : null;
  const kpiBox = document.getElementById("pr-trend-kpis");
  const subEl = document.getElementById("pr-trends-subtitle");
  const insightsUl = document.getElementById("pr-trend-insights");
  const burdenBox = document.getElementById("pr-rhythm-burden-box");

  if (trends && kpiBox) {
    const k = trends.summary_kpis || {};
    subEl.textContent = `Patient: ${patientReport.patient.patient_id} (${patientReport.patient.display_alias}) · ${trends.session_count} saved session(s) · ${(trends.total_monitored_sec / 60).toFixed(1)} min total monitoring`;
    const kpiItems = [
      ["Sessions / Duration", `${trends.session_count}`, `${Math.round(trends.total_monitored_sec)} s total`],
      ["Mean Heart Rate", k.mean_hr_bpm !== null ? `${k.mean_hr_bpm} BPM` : "--", k.min_session_hr_bpm !== null ? `Range: ${k.min_session_hr_bpm}–${k.max_session_hr_bpm}` : "No HR data"],
      ["HRV (SDNN / RMSSD)", k.mean_sdnn_ms !== null ? `${k.mean_sdnn_ms} ms` : "--", k.mean_rmssd_ms !== null ? `RMSSD: ${k.mean_rmssd_ms} ms` : "Awaiting multi-beat RR"],
      ["Mean QTc / SQI", k.mean_qtc_ms !== null ? `${k.mean_qtc_ms} ms` : "--", `SQI: ${k.mean_sqi_percent ?? "--"}%`],
      ["Ectopic / Emergency", `${k.total_premature_beats} premature`, `${k.total_emergency_events} emergency alert(s)`],
    ];
    kpiBox.innerHTML = "";
    kpiItems.forEach(([lbl, val, meta]) => {
      const card = document.createElement("div");
      card.className = "results-box";
      card.innerHTML = `<div class="kpi-label">${escHtml(lbl)}</div><div class="kpi-value" style="font-size:1.12rem;">${escHtml(val)}</div><div class="kpi-meta">${escHtml(meta)}</div>`;
      kpiBox.appendChild(card);
    });

    const useIntra = (trends.session_series || []).length <= 1 && (trends.intra_session_series || []).length > 0;
    const seriesToPlot = useIntra ? trends.intra_session_series : trends.session_series;
    document.getElementById("pr-hr-trend-cap").textContent = useIntra
      ? "Intra-session 5s window trend (1 session saved so far) · Cyan: Window HR (BPM) · Green band: 60–100 BPM"
      : "Longitudinal multi-session trend · Cyan: Avg HR (BPM) · Shaded: Min–Max HR · Amber: SDNN (ms)";
    drawHrTrendChart("pr-hr-trend-canvas", seriesToPlot, useIntra);
    drawIntervalsTrendChart("pr-intervals-trend-canvas", seriesToPlot, useIntra);

    burdenBox.innerHTML = "";
    burdenBox.classList.remove("muted");
    if (!trends.rhythm_burden || !trends.rhythm_burden.length) {
      burdenBox.textContent = "No classified windows across saved sessions yet.";
    } else {
      trends.rhythm_burden.forEach((b) => {
        const row = document.createElement("div");
        row.className = "burden-row";
        row.innerHTML = `
          <div class="burden-row-head"><span>${escHtml(b.display_name)}</span><span><strong>${b.percent}%</strong> (${b.window_count} win)</span></div>
          <div class="burden-track"><div class="burden-fill" style="width:${b.percent}%"></div></div>
        `;
        burdenBox.appendChild(row);
      });
    }

    insightsUl.innerHTML = "";
    (trends.clinical_trend_notes || []).forEach((note) => {
      const li = document.createElement("li");
      li.textContent = note;
      insightsUl.appendChild(li);
    });
  }

  const sheet = document.getElementById("medical-report-sheet");
  const statusEl = document.getElementById("pr-report-status");
  const printBtn = document.getElementById("pr-print-report-btn");
  const htmlBtn = document.getElementById("pr-download-html-btn");
  const jsonBtn = document.getElementById("pr-download-json-btn");

  sheet.innerHTML = buildMedicalReportHtmlBody(patientReport, activeWf);
  sheet.hidden = false;
  printBtn.disabled = false;
  htmlBtn.disabled = false;
  jsonBtn.disabled = false;

  if (activeWf) {
    statusEl.textContent = `Showing Medical-Grade Report ${activeWf.report_id} (${activeWf.classification_summary.dominant_display_name})`;
    drawMedicalPaperEcgStrip("pr-report-ecg-canvas", activeWf.waveform_strip);
  } else {
    statusEl.textContent = `Showing patient summary for ${patientReport?.patient?.patient_id || "--"} (no recorded sessions yet).`;
  }
}

async function loadPatientReport(patientId, sessionId = null) {
  if (!patientId) return;
  state.selectedPatientId = patientId;
  const sel = document.getElementById("pr-patient-select");
  if (sel && sel.value !== patientId) sel.value = patientId;
  const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const report = await apiJson(`/api/patients/${encodeURIComponent(patientId)}/report${qs}`);
  renderRecordsTrendsAndReport(report);
  announce(`Loaded medical report and monitoring trends for ${patientId}`);
}

async function loadSessionWaveformReport(sessionId) {
  const wf = await apiJson(`/api/recordings/${encodeURIComponent(sessionId)}/report`);
  const pid = wf.patient?.patient_id;
  if (pid && (!state.currentPatientReport || state.currentPatientReport.patient.patient_id !== pid)) {
    try {
      const ptRpt = await apiJson(`/api/patients/${encodeURIComponent(pid)}/report?session_id=${encodeURIComponent(sessionId)}`);
      state.selectedPatientId = pid;
      renderRecordsTrendsAndReport(ptRpt, wf);
    } catch {
      renderRecordsTrendsAndReport(null, wf);
    }
  } else {
    renderRecordsTrendsAndReport(state.currentPatientReport, wf);
  }
  document.getElementById("pr-report-container").scrollIntoView({ behavior: "smooth", block: "start" });
}

function downloadMedicalHtmlReport() {
  const sheet = document.getElementById("medical-report-sheet");
  if (!sheet || sheet.hidden) return;
  const clone = sheet.cloneNode(true);
  const origCanvas = document.getElementById("pr-report-ecg-canvas");
  const clonedCanvas = clone.querySelector("#pr-report-ecg-canvas");
  if (origCanvas && clonedCanvas) {
    const img = document.createElement("img");
    img.src = origCanvas.toDataURL("image/png");
    img.alt = "Calibrated Single-Lead ECG Strip";
    img.style.width = "100%";
    img.style.display = "block";
    clonedCanvas.replaceWith(img);
  }
  const docHtml = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CardioScreen Clinical ECG Report</title>
<style>
  body { font-family: "Segoe UI", system-ui, sans-serif; color: #0f172a; margin: 24px; background: #fff; font-size: 13px; line-height: 1.45; }
  .med-header { display: flex; justify-content: space-between; border-bottom: 2px solid #0f172a; padding-bottom: 10px; margin-bottom: 14px; }
  .med-brand { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #0f766e; font-weight: 700; }
  .med-title { margin: 4px 0 0; font-size: 18px; }
  .med-meta-right { text-align: right; font-size: 12px; }
  .med-urgency-pill { display: inline-block; margin-top: 4px; padding: 3px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
  .med-urg-routine_followup { background: #ccfbf1; color: #115e59; border: 1px solid #14b8a6; }
  .med-urg-prompt_assessment { background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }
  .med-urg-emergency_warning { background: #fee2e2; color: #991b1b; border: 1px solid #dc2626; }
  .med-section { margin-bottom: 16px; page-break-inside: avoid; }
  .med-section-title { margin: 0 0 8px; padding: 4px 8px; background: #f1f5f9; border-left: 4px solid #0f766e; font-size: 12px; text-transform: uppercase; }
  .med-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left; }
  th { background: #f1f5f9; }
  .med-flag { padding: 2px 5px; border-radius: 3px; font-size: 11px; font-weight: 600; }
  .med-flag-ok { background: #dcfce7; color: #166534; }
  .med-flag-warn { background: #fef3c7; color: #92400e; }
  .med-flag-na { background: #f1f5f9; color: #475569; }
  .med-prob-row { display: grid; grid-template-columns: 180px 1fr 50px; align-items: center; gap: 6px; margin-bottom: 4px; }
  .med-prob-track { height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .med-prob-fill { height: 100%; background: #0d9488; }
  .med-signoff-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 22px; }
  .med-signoff-box { border-top: 1px solid #475569; padding-top: 4px; font-size: 11px; color: #334155; }
  .med-disclaimer { margin-top: 12px; padding: 8px 10px; border: 1px solid #f59e0b; background: #fffbeb; color: #78350f; font-size: 11px; }
</style></head><body>${clone.innerHTML}</body></html>`;
  const blob = new Blob([docHtml], { type: "text/html" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  const idPart = state.currentSessionReport?.report_id || state.currentPatientReport?.report_id || "cardioscreen-report";
  a.download = `${idPart}.html`;
  a.click();
}

async function refreshRecordsView() {
  const q = document.getElementById("pr-search").value || "";
  const [pData, rData, emgData] = await Promise.all([
    apiJson(`/api/patients?q=${encodeURIComponent(q)}`),
    apiJson("/api/recordings"),
    apiJson("/api/emergency/logs?limit=25"),
  ]);
  state.patientsCache = pData.patients || [];

  const pBody = document.getElementById("pr-patients-body");
  pBody.innerHTML = "";
  if (!pData.patients.length) {
    pBody.innerHTML = `<tr><td colspan="7" class="muted">No registered patients match filter.</td></tr>`;
  } else {
    pData.patients.forEach((p) => {
      const tr = document.createElement("tr");
      const emgContact = p.emergency_contact_phone
        ? `${p.emergency_contact_name || "Contact"} (${p.emergency_contact_phone})`
        : "--";
      [
        p.patient_id,
        p.display_alias,
        `${p.age_group || "unspecified"} / ${p.sex || "unspecified"}`,
        emgContact,
        p.consent_status,
        p.notes || "--",
      ].forEach((v) => {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      const actTd = document.createElement("td");
      const rptBtn = document.createElement("button");
      rptBtn.type = "button";
      rptBtn.className = "btn btn-primary";
      rptBtn.textContent = "Trends & Report";
      rptBtn.addEventListener("click", () => loadPatientReport(p.patient_id));

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-secondary";
      editBtn.style.marginLeft = "0.35rem";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", () => openPatientEditDialog(p));

      actTd.appendChild(rptBtn);
      actTd.appendChild(editBtn);
      tr.appendChild(actTd);
      pBody.appendChild(tr);
    });
  }

  // Populate Patient selector for Trends & Report
  const ptSel = document.getElementById("pr-patient-select");
  if (ptSel) {
    ptSel.innerHTML = "";
    if (!pData.patients.length) {
      ptSel.innerHTML = `<option value="">-- No patients registered --</option>`;
    } else {
      pData.patients.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.patient_id;
        opt.textContent = `${p.patient_id} (${p.display_alias})`;
        ptSel.appendChild(opt);
      });
      const recPatientIds = new Set((rData.recordings || []).map((r) => r.patient_id));
      const fallbackPid =
        pData.patients.find((p) => recPatientIds.has(p.patient_id))?.patient_id || pData.patients[0].patient_id;
      const targetPid =
        state.selectedPatientId && pData.patients.some((p) => p.patient_id === state.selectedPatientId)
          ? state.selectedPatientId
          : fallbackPid;
      ptSel.value = targetPid;
      state.selectedPatientId = targetPid;
    }
  }

  const filterOnlySelected = document.getElementById("pr-filter-by-patient")?.checked;
  const visibleSessions =
    filterOnlySelected && state.selectedPatientId
      ? (rData.recordings || []).filter((r) => r.patient_id === state.selectedPatientId)
      : (rData.recordings || []);

  const rBody = document.getElementById("pr-sessions-body");
  rBody.innerHTML = "";
  if (!visibleSessions.length) {
    rBody.innerHTML = `<tr><td colspan="7" class="muted">No saved monitoring sessions match filter.</td></tr>`;
  } else {
    visibleSessions.forEach((rec) => {
      const tr = document.createElement("tr");
      [
        rec.session_id,
        rec.patient_id,
        formatTimeShort(rec.start_timestamp),
        `${rec.duration_sec} s`,
        `${rec.device_id} (${rec.source_mode})`,
        rec.dominant_class,
      ].forEach((v) => {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      const actTd = document.createElement("td");
      const wfBtn = document.createElement("button");
      wfBtn.type = "button";
      wfBtn.className = "btn btn-primary";
      wfBtn.textContent = "Waveform Report";
      wfBtn.addEventListener("click", () => loadSessionWaveformReport(rec.session_id));

      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "btn btn-secondary";
      openBtn.style.marginLeft = "0.35rem";
      openBtn.textContent = "Quick View";
      openBtn.addEventListener("click", () => openRecordingDialog(rec.session_id));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger";
      delBtn.style.marginLeft = "0.35rem";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await apiJson(`/api/recordings/${encodeURIComponent(rec.session_id)}`, { method: "DELETE" });
        refreshRecordsView();
      });

      actTd.appendChild(wfBtn);
      actTd.appendChild(openBtn);
      actTd.appendChild(delBtn);
      tr.appendChild(actTd);
      rBody.appendChild(tr);
    });
  }

  renderEmergencyLogsTable(emgData.logs || []);

  if (state.selectedPatientId) {
    await loadPatientReport(state.selectedPatientId);
  }
}

function renderEmergencyLogsTable(logs) {
  const tbody = document.getElementById("pr-emergency-log-body");
  if (!tbody) return;
  tbody.innerHTML = "";
  if (!logs.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">No emergency cardiac alerts logged.</td></tr>`;
    return;
  }
  logs.forEach((ev) => {
    const tr = document.createElement("tr");
    const channels = Object.entries(ev.delivery_results || {})
      .map(([ch, res]) => `${ch}: ${res.status}`)
      .join(" · ");
    [
      formatTimeShort(ev.timestamp_utc),
      ev.patient_id,
      ev.is_test ? `${ev.trigger_type} (TEST)` : ev.trigger_type,
      ev.reason,
      ev.hr_bpm ? `${ev.hr_bpm} BPM` : "--",
      channels,
    ].forEach((v) => {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    });
    const actTd = document.createElement("td");
    if (ev.acknowledged) {
      const sp = document.createElement("span");
      sp.className = "badge badge-ok";
      sp.textContent = "Acknowledged";
      actTd.appendChild(sp);
    } else {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary";
      btn.textContent = "Acknowledge";
      btn.addEventListener("click", async () => {
        await apiJson(`/api/emergency/${encodeURIComponent(ev.alert_id)}/acknowledge`, { method: "POST" });
        const fresh = await apiJson("/api/emergency/logs?limit=25");
        renderEmergencyLogsTable(fresh.logs || []);
      });
      actTd.appendChild(btn);
    }
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  });
}

async function openRecordingDialog(sessionId) {
  const rec = await apiJson(`/api/recordings/${encodeURIComponent(sessionId)}`);
  state.selectedRecording = rec;
  const meta = document.getElementById("rec-dialog-meta");
  meta.textContent = `Patient: ${rec.patient_id} · Saved: ${formatTimeShort(rec.saved_at_utc || rec.end_timestamp)} · Duration: ${rec.duration_sec} s · Fs: ${rec.sampling_frequency} Hz · Prediction: ${rec.dominant_class} (${((rec.mean_confidence || 0) * 100).toFixed(1)}%) · Model: ${rec.model_version}`;
  const det = document.getElementById("rec-dialog-details");
  det.innerHTML = "";
  if (rec.latest_measurements?.items) {
    const c1 = document.createElement("div");
    c1.className = "results-box";
    const h1 = document.createElement("h3");
    h1.textContent = "Saved ECG Measurements";
    c1.appendChild(h1);
    const ul = document.createElement("ul");
    ul.className = "compact-list";
    rec.latest_measurements.items.forEach((it) => {
      const li = document.createElement("li");
      li.textContent = `${it.label}: ${it.display_value} (${it.status})`;
      ul.appendChild(li);
    });
    c1.appendChild(ul);
    det.appendChild(c1);
  }
  if (rec.latest_explanation?.top_supporting_features) {
    const c2 = document.createElement("div");
    c2.className = "results-box";
    const h2 = document.createElement("h3");
    h2.textContent = "Saved Model Attribution";
    c2.appendChild(h2);
    const ul = document.createElement("ul");
    ul.className = "compact-list";
    rec.latest_explanation.top_supporting_features.forEach((f) => {
      const li = document.createElement("li");
      li.textContent = `${f.label} = ${f.model_input_value} (+${f.contribution.toFixed(3)})`;
      ul.appendChild(li);
    });
    c2.appendChild(ul);
    det.appendChild(c2);
  }
  const dlg = document.getElementById("recording-dialog");
  dlg.showModal();
  drawEcgCanvas("rec-dialog-canvas", rec.samples_mv.slice(0, 3000));
}

async function refreshValidationView() {
  const data = await apiJson("/api/model/validation");
  state.validationData = data;
  const sg = data.split_safeguards || {};
  const te = data.test_evaluation;
  document.getElementById("mv-safeguards").textContent =
    `Model: ${data.model_version} (${data.estimator_name}) · Strategy: ${sg.split_strategy} · Test Subjects: ${sg.test_subject_count} (${sg.test_record_count} records, ${te.total_samples} windows) · Accuracy: ${(te.accuracy * 100).toFixed(1)}% · Macro-F1: ${(te.macro_f1_present_classes * 100).toFixed(1)}% · Macro ROC-AUC: ${data.macro_roc_auc ?? "--"}`;

  const cont = document.getElementById("mv-metrics-container");
  cont.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "table-wrapper";
  const tbl = document.createElement("table");
  tbl.innerHTML = `<caption>Untouched held-out test per-class metrics &amp; one-vs-rest ROC-AUC</caption><thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1-Score</th><th scope="col">ROC-AUC (OvR)</th><th scope="col">Test Support</th></tr></thead><tbody></tbody>`;
  const tb = tbl.querySelector("tbody");
  Object.entries(te.per_class).forEach(([cls, v]) => {
    const auc = data.roc_auc_ovr ? data.roc_auc_ovr[cls] : null;
    const tr = document.createElement("tr");
    [cls, v.precision.toFixed(3), v.recall.toFixed(3), v.f1_score.toFixed(3), auc !== null && auc !== undefined ? auc.toFixed(3) : "N/A", String(v.support)].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    tb.appendChild(tr);
  });
  wrap.appendChild(tbl);
  cont.appendChild(wrap);

  // Confusion matrix
  const cmWrap = document.createElement("div");
  cmWrap.className = "table-wrapper mt-md";
  const cmTbl = document.createElement("table");
  const labels = te.confusion_matrix.labels;
  let headHtml = `<caption>Held-out Test Confusion Matrix (Rows = Ground Truth, Columns = Predicted)</caption><thead><tr><th scope="col">True \\ Pred</th>`;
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
  cont.appendChild(cmWrap);

  renderValidationExamples();
}

function renderValidationExamples() {
  const data = state.validationData;
  const tbody = document.getElementById("mv-examples-body");
  if (!tbody || !data) return;
  const filterVal = document.getElementById("mv-filter").value;
  tbody.innerHTML = "";
  const list = (data.examples || []).filter((ex) => filterVal === "all" || ex.category === filterVal);
  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">No examples in this category.</td></tr>`;
    return;
  }
  list.forEach((ex) => {
    const tr = document.createElement("tr");
    [
      ex.category.replace("_", " "),
      `${ex.dataset_id}/${ex.record_name} (${ex.start_sec}–${ex.end_sec}s)`,
      ex.ground_truth_display,
      ex.predicted_display,
      `${(ex.confidence * 100).toFixed(1)}% / ${(ex.sqi.score * 100).toFixed(0)}%`,
      ex.is_uncertain ? "Uncertain" : ex.is_correct ? "Correct" : "Incorrect",
    ].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    const actTd = document.createElement("td");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-secondary";
    btn.textContent = "Inspect Proof";
    btn.addEventListener("click", () => openProofDialog(ex));
    actTd.appendChild(btn);
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  });
}

function openProofDialog(ex) {
  document.getElementById("proof-dialog-meta").textContent =
    `${ex.dataset_id.toUpperCase()} Record ${ex.record_name} (${ex.channel_name}, ${ex.orig_fs_hz} Hz, ${ex.start_sec}–${ex.end_sec} s) · True: ${ex.ground_truth_display} · Predicted: ${ex.predicted_display} (${(ex.confidence * 100).toFixed(1)}%, SQI ${(ex.sqi.score * 100).toFixed(0)}%)`;

  renderMeasuredFeaturesTable("proof-meas-body", ex.measurements);

  const box = document.getElementById("proof-expl-box");
  box.innerHTML = "";
  const expl = ex.explanation;
  if (expl && expl.top_supporting_features) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = expl.method;
    box.appendChild(p);
    const ul = document.createElement("ul");
    ul.className = "compact-list";
    expl.top_supporting_features.forEach((f) => {
      const li = document.createElement("li");
      li.textContent = `${f.label} = ${f.model_input_value} (+${f.contribution.toFixed(3)})`;
      ul.appendChild(li);
    });
    box.appendChild(ul);
    const note = document.createElement("p");
    note.className = "muted mt-sm";
    note.textContent = expl.input_scope_note;
    box.appendChild(note);
  }
  if (ex.guidance) {
    const g = ex.guidance;
    const urg = document.createElement("div");
    urg.className = `urgency-box urgency-${g.urgency.level} mt-sm`;
    urg.textContent = `${g.urgency.label}: ${g.urgency.summary}`;
    box.appendChild(urg);
  }

  const dlg = document.getElementById("proof-dialog");
  dlg.showModal();
  drawEcgCanvas("proof-dialog-canvas", ex.waveform_filtered_250hz, {
    color: "#14b8a6",
    rPeaks: ex.measurements?.wave_markers?.r_peaks,
    waveMarkers: ex.measurements?.wave_markers,
    abnormalBeats: ex.measurements?.abnormal_beat_indices,
  });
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
  const [cfg, emg] = await Promise.all([
    apiJson("/api/settings"),
    apiJson("/api/emergency/config"),
  ]);
  const notchSel = document.getElementById("set-notch");
  if (!cfg.preprocessing.apply_notch) notchSel.value = "0";
  else notchSel.value = String(Math.round(cfg.preprocessing.notch_freq_hz));
  document.getElementById("set-invert").checked = Boolean(cfg.invert_polarity);
  populateEmergencyConfigForm(emg);
}

function populateEmergencyConfigForm(emg) {
  if (!emg) return;
  state.emergencyConfig = emg;
  const badge = document.getElementById("global-emg-badge");
  if (badge) {
    setBadge(
      badge,
      emg.enabled ? (emg.primary_contact_phone ? `Emergency: ${emg.primary_contact_phone}` : "Emergency: Armed") : "Emergency: Off",
      emg.enabled ? "ok" : "neutral"
    );
  }
  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el && v !== undefined && v !== null) el.value = v;
  };
  const setChk = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.checked = Boolean(v);
  };
  setVal("emg-cfg-ems", emg.emergency_services_number || "112");
  setVal("emg-cfg-cname", emg.primary_contact_name || "");
  setVal("emg-cfg-cphone", emg.primary_contact_phone || "");
  setVal("emg-cfg-sphone", emg.secondary_contact_phone || "");
  setVal("emg-cfg-countdown", emg.countdown_seconds ?? 10);
  setVal("emg-cfg-cooldown", emg.cooldown_seconds ?? 60);
  setVal("emg-cfg-webhook", emg.webhook_url || "");
  setVal("emg-cfg-tw-sid", emg.twilio_account_sid || "");
  setVal("emg-cfg-tw-tok", "");
  const tokEl = document.getElementById("emg-cfg-tw-tok");
  if (tokEl) tokEl.placeholder = emg.twilio_auth_token_configured ? "Configured (leave blank to keep)" : "Enter Twilio Auth Token";
  setVal("emg-cfg-tw-from", emg.twilio_from_number || "");
  setChk("emg-cfg-tw-call", emg.twilio_enable_voice_call);
  setChk("emg-cfg-tw-sms", emg.twilio_enable_sms);
  setChk("emg-cfg-enabled", emg.enabled);
  setChk("emg-cfg-auto", emg.auto_trigger_on_critical);
  setChk("emg-cfg-siren", emg.enable_audio_siren);
  setChk("emg-cfg-notif", emg.enable_browser_notification);
}

function startEmergencySiren() {
  if (state.emergencyConfig && state.emergencyConfig.enable_audio_siren === false) return;
  if (state.emergencySirenMuted || state.emergencySirenTimer) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!state.emergencyAudioCtx) state.emergencyAudioCtx = new AudioCtx();
    const ctx = state.emergencyAudioCtx;
    if (ctx.state === "suspended") ctx.resume().catch(() => {});

    const beep = () => {
      if (state.emergencySirenMuted) return;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      osc.frequency.setValueAtTime(660, ctx.currentTime + 0.18);
      gain.gain.setValueAtTime(0.16, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.36);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.38);
    };
    beep();
    state.emergencySirenTimer = setInterval(beep, 850);
  } catch {}
}

function stopEmergencySiren() {
  if (state.emergencySirenTimer) {
    clearInterval(state.emergencySirenTimer);
    state.emergencySirenTimer = null;
  }
}

function updateEmergencyLinksUI(patientId, reason, hrBpm, linksOverride = null) {
  const cfg = state.emergencyConfig || {};
  const pt = (state.patientsCache || []).find((p) => p.patient_id === patientId);
  const emsNum = (linksOverride?.emergency_services_number) || cfg.emergency_services_number || "112";
  const contactPhone = (linksOverride?.contact_phone) || pt?.emergency_contact_phone || cfg.primary_contact_phone || "";
  const contactName = (linksOverride?.contact_name) || pt?.emergency_contact_name || cfg.primary_contact_name || "Emergency Contact";

  const emsLink = document.getElementById("emg-call-ems-link");
  emsLink.href = `tel:${emsNum}`;
  emsLink.textContent = `Call Emergency Services (${emsNum})`;

  const cLink = document.getElementById("emg-call-contact-link");
  const smsLink = document.getElementById("emg-sms-contact-link");
  if (contactPhone) {
    cLink.hidden = false;
    cLink.href = `tel:${contactPhone}`;
    cLink.textContent = `Call ${contactName} (${contactPhone})`;
    smsLink.hidden = false;
    const msg = encodeURIComponent(
      `CARDIAC EMERGENCY ALERT: Patient ${patientId || "Active"}. ${hrBpm ? `HR ${hrBpm} BPM. ` : ""}${reason}. Please respond immediately.`
    );
    smsLink.href = `sms:${contactPhone}?body=${msg}`;
  } else {
    cLink.hidden = true;
    smsLink.hidden = true;
  }
}

function renderEmergencyDispatchStatus(event) {
  state.activeEmergencyAlertId = event.alert_id;
  updateEmergencyLinksUI(event.patient_id, event.reason, event.hr_bpm, event.call_links);
  const box = document.getElementById("emg-dispatch-status");
  const items = Object.entries(event.delivery_results || {})
    .map(([ch, res]) => `<li><strong>${escHtml(ch)}</strong>: ${escHtml(res.status)}${res.status_code ? ` (HTTP ${res.status_code})` : ""}${res.error ? ` — ${escHtml(res.error)}` : ""}</li>`)
    .join("");
  box.innerHTML = `<p style="margin:0 0 0.35rem;"><strong>Alert Dispatched</strong> (ID: <code>${escHtml(event.alert_id)}</code> at ${escHtml(formatTimeShort(event.timestamp_utc))})</p><ul class="compact-list">${items}</ul>`;
}

async function dispatchEmergencyNow(isTest = false) {
  if (state.emergencyCountdownTimer) {
    clearInterval(state.emergencyCountdownTimer);
    state.emergencyCountdownTimer = null;
  }
  const cdBox = document.getElementById("emg-countdown-box");
  if (cdBox) cdBox.hidden = true;
  const cancelBtn = document.getElementById("emg-cancel-countdown-btn");
  if (cancelBtn) cancelBtn.hidden = true;

  const ctx = state.activeEmergencyContext || {};
  const symptoms = [...document.querySelectorAll(".emg-sym-cb:checked")].map((cb) => cb.value);
  const pid = ctx.patient_id || document.getElementById("rt-patient-select")?.value || state.selectedPatientId || "UNASSIGNED";

  const res = await apiJson("/api/emergency/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      patient_id: pid,
      trigger_type: isTest ? "test_alert" : (ctx.trigger_type || "manual_heart_attack_sos"),
      reason: ctx.reason || "Heart Attack / Chest Pain Emergency SOS activated",
      hr_bpm: ctx.hr_bpm || null,
      predicted_class: ctx.predicted_class || null,
      urgency_level: "emergency_warning",
      symptoms,
      is_test: isTest,
    }),
  });
  renderEmergencyDispatchStatus(res.event);
  if (state.activeView === "records") {
    const fresh = await apiJson("/api/emergency/logs?limit=25");
    renderEmergencyLogsTable(fresh.logs || []);
  }
}

function openEmergencyDialog(ctx, autoCountdownSec = 0) {
  state.activeEmergencyContext = ctx;
  state.emergencySirenMuted = false;
  document.getElementById("emg-mute-btn").textContent = "Mute Siren";
  document.getElementById("emg-type-badge").textContent = ctx.is_test
    ? "TEST EMERGENCY DRILL"
    : ctx.trigger_type === "auto_critical_rhythm"
    ? "AUTO CRITICAL RHYTHM DETECTED"
    : "HEART ATTACK / CARDIAC SOS";

  const sumBox = document.getElementById("emg-alert-summary");
  sumBox.innerHTML = `
    <p style="margin:0 0 0.25rem;"><strong>Patient:</strong> ${escHtml(ctx.patient_id || "Active")} &middot; <strong>HR:</strong> ${ctx.hr_bpm ? `${ctx.hr_bpm} BPM` : "--"}</p>
    <p style="margin:0;"><strong>Trigger Reason:</strong> ${escHtml(ctx.reason)}</p>
  `;
  updateEmergencyLinksUI(ctx.patient_id, ctx.reason, ctx.hr_bpm);
  document.getElementById("emg-dispatch-status").innerHTML = `<p class="muted">Ready to send alert / call configured emergency contact.</p>`;

  const dlg = document.getElementById("emergency-dialog");
  if (!dlg.open) dlg.showModal();
  startEmergencySiren();

  if ("Notification" in window && state.emergencyConfig?.enable_browser_notification !== false) {
    if (Notification.permission === "granted") {
      new Notification("CARDIOSCREEN EMERGENCY ALERT", { body: `${ctx.patient_id}: ${ctx.reason}` });
    } else if (Notification.permission === "default") {
      Notification.requestPermission().catch(() => {});
    }
  }

  if (state.emergencyCountdownTimer) {
    clearInterval(state.emergencyCountdownTimer);
    state.emergencyCountdownTimer = null;
  }
  const cdBox = document.getElementById("emg-countdown-box");
  const cancelBtn = document.getElementById("emg-cancel-countdown-btn");
  if (autoCountdownSec > 0) {
    let rem = autoCountdownSec;
    cdBox.hidden = false;
    cancelBtn.hidden = false;
    cdBox.textContent = `Auto-dispatching emergency alert & call in ${rem} s...`;
    state.emergencyCountdownTimer = setInterval(() => {
      rem -= 1;
      if (rem <= 0) {
        clearInterval(state.emergencyCountdownTimer);
        state.emergencyCountdownTimer = null;
        dispatchEmergencyNow(Boolean(ctx.is_test));
      } else {
        cdBox.textContent = `Auto-dispatching emergency alert & call in ${rem} s...`;
      }
    }, 1000);
  } else {
    cdBox.hidden = true;
    cancelBtn.hidden = true;
  }
}

function handleIncomingEmergencyTrigger(trigger) {
  openEmergencyDialog(trigger, Number(trigger.countdown_seconds || 0));
  if (trigger.dispatched_event) {
    renderEmergencyDispatchStatus(trigger.dispatched_event);
  }
}

function showDispatchedEmergencyEvent(event) {
  const dlg = document.getElementById("emergency-dialog");
  if (!dlg.open) {
    openEmergencyDialog(event, 0);
  }
  renderEmergencyDispatchStatus(event);
}

function openPatientEditDialog(p = null) {
  document.getElementById("dlg-pid").value = p ? p.patient_id : "";
  document.getElementById("dlg-alias").value = p ? p.display_alias || "" : "";
  document.getElementById("dlg-age").value = p ? p.age_group || "unspecified" : "unspecified";
  document.getElementById("dlg-sex").value = p ? p.sex || "unspecified" : "unspecified";
  document.getElementById("dlg-emg-name").value = p ? p.emergency_contact_name || "" : "";
  document.getElementById("dlg-emg-phone").value = p ? p.emergency_contact_phone || "" : "";
  document.getElementById("dlg-clinician").value = p ? p.clinician_name || "" : "";
  document.getElementById("dlg-notes").value = p ? p.notes || "" : "";
  document.getElementById("patient-dialog").showModal();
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
  if (parts.length === 2) {
    const v0 = Number(parts[0]);
    const v1 = Number(parts[1]);
    if (!Number.isFinite(v0) || !Number.isFinite(v1)) return null;
    if (v0 > 4095.0 || (v1 > 1.0 && v0 >= 0.0)) return { adc: v1, lo: false };
    return { adc: v0, lo: v1 !== 0 };
  }
  if (parts.length >= 3) {
    const v0 = Number(parts[0]);
    const v1 = Number(parts[1]);
    const v2 = Number(parts[2]);
    if (!Number.isFinite(v0) || !Number.isFinite(v1)) return null;
    if (v0 > 4095.0) {
      const lo3 = (Number.isFinite(v2) && v2 !== 0) || (parts.length > 3 && Number(parts[3]) !== 0);
      return { adc: v1, lo: lo3 };
    }
    return { adc: v0, lo: (Number.isFinite(v1) && v1 !== 0) || (Number.isFinite(v2) && v2 !== 0) };
  }
  return null;
}

function adcToPreviewMv(adc) {
  return (((adc / 4095.0) * 3.3) - 1.65) / 1.1;
}

function pushLocalPreviewSamples(mvSamples, leadOff) {
  if (!mvSamples || !mvSamples.length) return;
  state.browserSamplesCount += mvSamples.length;
  state.localPreviewRaw.push(...mvSamples);
  if (state.localPreviewRaw.length > 1250) {
    state.localPreviewRaw = state.localPreviewRaw.slice(-1250);
  }
  const leadEl = document.getElementById("rt-lead-status");
  if (leadEl) leadEl.textContent = leadOff ? "LEAD OFF" : "OK";
  setBadge(document.getElementById("global-ble-badge"), "Stream: Browser USB/BLE", "ok");

  // Always draw smoothed local preview only before the server filtered stream takes over
  if (Date.now() - state.lastServerWaveformAt > 1500 && state.localPreviewRaw.length >= 2) {
    const arr = state.localPreviewRaw;
    let sum = 0;
    for (let i = 0; i < arr.length; i += 1) sum += arr[i];
    const mean = sum / arr.length;
    const centered = arr.map((v) => v - mean);
    // Light 5-tap smoothing so initial pre-server preview does not flash raw 50 Hz buzz
    state.liveBuffer = centered.map((v, idx) => {
      let acc = 0;
      let cnt = 0;
      for (let k = Math.max(0, idx - 2); k <= Math.min(centered.length - 1, idx + 2); k += 1) {
        acc += centered[k];
        cnt += 1;
      }
      return acc / cnt;
    });
    if (state.activeView === "realtime") {
      drawEcgCanvas("rt-ecg-canvas", state.liveBuffer, {
        rPeaks: state.liveRPeaks || [],
        abnormalBeats: state.liveAbnormalBeats || [],
      });
    } else if (state.activeView === "overview") {
      drawEcgCanvas("ov-ecg-canvas", state.liveBuffer, {
        rPeaks: state.liveRPeaks || [],
        abnormalBeats: state.liveAbnormalBeats || [],
      });
    }
    const predBox = document.getElementById("rt-pred-bar");
    if (predBox && !state.lastServerWaveformAt) {
      predBox.innerHTML = `<p class="muted">Receiving live ESP32 stream (${state.browserSamplesCount} samples)... filtering &amp; collecting 5.0 s window for PQRST &amp; classification.</p>`;
    }
  }
}

function queueBrowserStreamBatch(payload) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(payload));
    return;
  }
  // Keep only latest 4 pending batches so HTTP fallback never falls behind on slow networks
  if (state.batchQueue.length >= 4) state.batchQueue.shift();
  state.batchQueue.push(payload);
  flushBrowserBatchQueue();
}

async function flushBrowserBatchQueue() {
  if (state.batchSending || !state.batchQueue.length) return;
  state.batchSending = true;
  try {
    while (state.batchQueue.length) {
      const payload = state.batchQueue.shift();
      const rt = await apiJson("/api/stream/browser-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (rt) {
        if (rt.recent_waveform_filtered && rt.recent_waveform_filtered.length > 1) {
          state.lastServerWaveformAt = Date.now();
          state.liveBuffer = rt.recent_waveform_filtered.slice(-1250);
        }
        updateRealtimeUI({
          connection_state: rt.ble?.connection_state || "connected_browser",
          source_mode: rt.ble?.source_mode || "browser_web_serial",
          recording_state: rt.recording_state,
          elapsed_sec: rt.elapsed_sec,
          hr_bpm: rt.hr_bpm,
          stream: rt.ble?.stream,
          prediction: rt.latest_prediction,
          alerts: rt.alerts,
          waveform_window: rt.recent_waveform_filtered,
        });
      }
    }
  } catch {
    // keep local preview active even if server batch request fails
  } finally {
    state.batchSending = false;
  }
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
    try { await port.setSignals({ dataTerminalReady: false, requestToSend: false }); } catch {}
    state.webSerialPort = port;
    state.webSerialActive = true;
    state.liveBuffer = [];
    state.localPreviewRaw = [];
    state.browserSamplesCount = 0;
    state.lastServerWaveformAt = 0;
    state.batchQueue = [];
    state.liveRPeaks = [];

    try {
      await apiJson("/api/stream/browser-session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "start", mode: "browser_web_serial", sampling_rate_hz: 250 }),
      });
    } catch {}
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
      const lines = buf.split(/\r\n|\n|\r/);
      buf = lines.pop() || "";
      for (const ln of lines) {
        const parsed = parseSerialEcgLineJs(ln);
        if (!parsed) continue;
        batch.push(parsed.adc);
        batchLo = batchLo || parsed.lo;
        if (batch.length >= 25) {
          pushLocalPreviewSamples(batch.map(adcToPreviewMv), batchLo);
          queueBrowserStreamBatch({ type: "browser_adc_batch", samples_adc: batch, lead_off: batchLo });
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
    state.localPreviewRaw = [];
    state.browserSamplesCount = 0;
    state.lastServerWaveformAt = 0;
    state.batchQueue = [];
    state.liveRPeaks = [];

    const server = await dev.gatt.connect();
    const svc = await server.getPrimaryService(ECG_SVC);
    const ch = await svc.getCharacteristic(ECG_CHAR);
    state.webBleChar = ch;

    try {
      await apiJson("/api/stream/browser-session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "start", mode: "browser_web_ble", sampling_rate_hz: 250 }),
      });
    } catch {}
    refreshOverview();

    ch.addEventListener("characteristicvaluechanged", (ev) => {
      const dv = ev.target.value;
      const arr = Array.from(new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength));
      if (dv.byteLength >= 12) {
        const countV2 = dv.getUint8(9);
        const countV1 = dv.getUint8(8);
        const fsV1 = dv.getUint16(6, true);
        let count = countV2;
        let isAdc = (dv.getUint8(8) & 0x04) !== 0;
        let lo = (dv.getUint8(8) & 0x03) !== 0;
        if (dv.byteLength !== 10 + countV2 * 2 && dv.byteLength === 10 + countV1 * 2 && fsV1 >= 50 && fsV1 <= 1000) {
          count = countV1;
          isAdc = true;
          lo = (dv.getUint8(9) & 0x03) !== 0;
        }
        const previewMv = [];
        for (let i = 0; i < count && (10 + i * 2 + 1) < dv.byteLength; i += 1) {
          const val = dv.getInt16(10 + i * 2, true);
          previewMv.push(isAdc ? adcToPreviewMv(val) : (val / 1000.0));
        }
        pushLocalPreviewSamples(previewMv, lo);
      }
      queueBrowserStreamBatch({ type: "browser_ble_packet", bytes: arr });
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
    const pid = document.getElementById("rt-patient-select").value || null;
    const res = await apiJson("/api/realtime/recording/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ save: true, patient_id: pid }),
    });
    refreshRealtimeSnapshot();
    refreshOverview();
    if (res.saved_session) {
      announce(`Saved session ${res.saved_session.session_id}`);
      alert(`Saved session ${res.saved_session.session_id} (${res.saved_session.duration_sec} s) for patient '${res.saved_session.patient_id}'. View it in Patient Records.`);
    } else {
      alert("No ECG samples available to save yet. Connect your ESP32 or start replay first.");
    }
  });

  document.getElementById("rt-clear-alerts-btn").addEventListener("click", async () => {
    await apiJson("/api/alerts/clear", { method: "POST" });
    renderRealtimeAlerts([]);
  });

  // Patient dialog
  const ptDlg = document.getElementById("patient-dialog");
  document.getElementById("rt-new-patient-btn").addEventListener("click", () => openPatientEditDialog(null));
  document.getElementById("pr-new-patient-btn").addEventListener("click", () => openPatientEditDialog(null));
  document.getElementById("patient-dialog-close").addEventListener("click", () => ptDlg.close());
  document.getElementById("patient-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const pid = document.getElementById("dlg-pid").value;
    await apiJson("/api/patients", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: pid,
        display_alias: document.getElementById("dlg-alias").value,
        age_group: document.getElementById("dlg-age").value,
        sex: document.getElementById("dlg-sex").value,
        emergency_contact_name: document.getElementById("dlg-emg-name").value,
        emergency_contact_phone: document.getElementById("dlg-emg-phone").value,
        clinician_name: document.getElementById("dlg-clinician").value,
        notes: document.getElementById("dlg-notes").value,
      }),
    });
    state.selectedPatientId = pid.trim();
    ptDlg.close();
    refreshPatientsDropdown();
    if (state.activeView === "records") refreshRecordsView();
  });

  // Patient Records trends, report & print controls
  document.getElementById("pr-patient-select").addEventListener("change", (e) => {
    loadPatientReport(e.target.value);
  });
  document.getElementById("pr-generate-report-btn").addEventListener("click", () => {
    const pid = document.getElementById("pr-patient-select").value;
    if (!pid) return alert("Register or select a patient first.");
    loadPatientReport(pid);
  });
  document.getElementById("pr-filter-by-patient").addEventListener("change", refreshRecordsView);
  document.getElementById("pr-print-report-btn").addEventListener("click", () => window.print());
  document.getElementById("pr-download-html-btn").addEventListener("click", downloadMedicalHtmlReport);
  document.getElementById("pr-download-json-btn").addEventListener("click", () => {
    const payload = state.currentSessionReport || state.currentPatientReport;
    if (!payload) return;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${payload.report_id || "patient-report"}.json`;
    a.click();
  });
  document.getElementById("pr-refresh-emg-btn").addEventListener("click", async () => {
    const fresh = await apiJson("/api/emergency/logs?limit=25");
    renderEmergencyLogsTable(fresh.logs || []);
  });
  document.getElementById("pr-emg-setup-btn").addEventListener("click", () => {
    switchView("settings");
    document.getElementById("emergency-settings-card")?.scrollIntoView({ behavior: "smooth" });
  });

  // Emergency SOS, Test Alert, Countdown & Settings controls
  const triggerSosManual = () => {
    const pid = document.getElementById("rt-patient-select")?.value || state.selectedPatientId || "UNASSIGNED";
    const hrTxt = document.getElementById("rt-hr")?.textContent || "";
    const hrNum = parseFloat(hrTxt) || null;
    openEmergencyDialog(
      {
        patient_id: pid,
        trigger_type: "manual_heart_attack_sos",
        reason: "Manual Heart Attack / Chest Pain Emergency SOS triggered by user",
        hr_bpm: hrNum,
        predicted_class: "manual_sos",
      },
      0
    );
  };
  document.getElementById("global-sos-btn").addEventListener("click", triggerSosManual);
  document.getElementById("rt-sos-btn").addEventListener("click", triggerSosManual);
  document.getElementById("rt-test-emg-btn").addEventListener("click", () => {
    const pid = document.getElementById("rt-patient-select")?.value || state.selectedPatientId || "TEST-PATIENT";
    openEmergencyDialog(
      {
        patient_id: pid,
        trigger_type: "test_alert",
        reason: "Simulated Emergency Alert Drill (Ventricular Tachycardia / Critical HR Test)",
        hr_bpm: 162,
        predicted_class: "ventricular_tachycardia",
        is_test: true,
      },
      0
    );
  });
  document.getElementById("emg-test-dispatch-btn").addEventListener("click", async () => {
    const res = await apiJson("/api/emergency/test", { method: "POST" });
    showDispatchedEmergencyEvent(res.event);
  });
  document.getElementById("emg-dispatch-now-btn").addEventListener("click", () => {
    const isTest = Boolean(state.activeEmergencyContext?.is_test);
    dispatchEmergencyNow(isTest);
  });
  document.getElementById("emg-mute-btn").addEventListener("click", () => {
    state.emergencySirenMuted = !state.emergencySirenMuted;
    if (state.emergencySirenMuted) {
      stopEmergencySiren();
      document.getElementById("emg-mute-btn").textContent = "Unmute Siren";
    } else {
      startEmergencySiren();
      document.getElementById("emg-mute-btn").textContent = "Mute Siren";
    }
  });
  document.getElementById("emg-cancel-countdown-btn").addEventListener("click", () => {
    if (state.emergencyCountdownTimer) {
      clearInterval(state.emergencyCountdownTimer);
      state.emergencyCountdownTimer = null;
    }
    stopEmergencySiren();
    document.getElementById("emergency-dialog").close();
    announce("Auto-dispatch cancelled.");
  });
  document.getElementById("emg-ack-close-btn").addEventListener("click", async () => {
    if (state.emergencyCountdownTimer) {
      clearInterval(state.emergencyCountdownTimer);
      state.emergencyCountdownTimer = null;
    }
    stopEmergencySiren();
    if (state.activeEmergencyAlertId) {
      try {
        await apiJson(`/api/emergency/${encodeURIComponent(state.activeEmergencyAlertId)}/acknowledge`, { method: "POST" });
      } catch {}
      state.activeEmergencyAlertId = null;
    }
    document.getElementById("emergency-dialog").close();
  });

  document.getElementById("emergency-config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      emergency_services_number: document.getElementById("emg-cfg-ems").value,
      primary_contact_name: document.getElementById("emg-cfg-cname").value,
      primary_contact_phone: document.getElementById("emg-cfg-cphone").value,
      secondary_contact_phone: document.getElementById("emg-cfg-sphone").value,
      countdown_seconds: Number(document.getElementById("emg-cfg-countdown").value || 10),
      cooldown_seconds: Number(document.getElementById("emg-cfg-cooldown").value || 60),
      webhook_url: document.getElementById("emg-cfg-webhook").value,
      twilio_account_sid: document.getElementById("emg-cfg-tw-sid").value,
      twilio_from_number: document.getElementById("emg-cfg-tw-from").value,
      twilio_enable_voice_call: document.getElementById("emg-cfg-tw-call").checked,
      twilio_enable_sms: document.getElementById("emg-cfg-tw-sms").checked,
      enabled: document.getElementById("emg-cfg-enabled").checked,
      auto_trigger_on_critical: document.getElementById("emg-cfg-auto").checked,
      enable_audio_siren: document.getElementById("emg-cfg-siren").checked,
      enable_browser_notification: document.getElementById("emg-cfg-notif").checked,
    };
    const tok = document.getElementById("emg-cfg-tw-tok").value;
    if (tok) payload.twilio_auth_token = tok;
    const saved = await apiJson("/api/emergency/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    populateEmergencyConfigForm(saved);
    announce("Emergency alert configuration saved.");
    alert("Emergency alert & call configuration saved.");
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
  document.getElementById("mv-filter").addEventListener("change", renderValidationExamples);
  document.getElementById("mv-refresh-btn").addEventListener("click", async () => {
    state.validationData = await apiJson("/api/model/validation/refresh", { method: "POST" });
    refreshValidationView();
  });
  document.getElementById("proof-dialog-close").addEventListener("click", () => {
    document.getElementById("proof-dialog").close();
  });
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
  apiJson("/api/emergency/config").then(populateEmergencyConfigForm).catch(() => {});
  connectWebSocket();
  setInterval(() => {
    if (state.activeView === "realtime" && (!state.ws || state.ws.readyState !== WebSocket.OPEN)) {
      refreshRealtimeSnapshot();
    }
  }, 1000);
});
