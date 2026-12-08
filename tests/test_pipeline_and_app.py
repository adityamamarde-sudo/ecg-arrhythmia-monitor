"""Automated tests for WFDB integrity, preprocessing parity, BLE framing, splits, safety, and FastAPI."""

import asyncio
from pathlib import Path
import httpx
import numpy as np
import pytest

from backend.app import app
from backend.ble_manager import BLEManager
from backend.clinical_guidance import build_educational_guidance
from backend.ecg_stream import ECGStreamBuffer, decode_ble_packet, encode_ble_packet
from backend.model_inference import ModelInferenceEngine
from backend.pacemaker_simulator import PacemakerSimulator
from backend.serial_manager import parse_serial_ecg_line
from ml.config import DATA_DIR, DEFAULT_PREPROCESSING, UNCERTAIN_LABEL
from ml.datasets import resolve_subject_id
from ml.explainability import explain_stage1_prediction
from ml.features import FEATURE_NAMES, extract_window_features
from ml.measurements import extract_ecg_measurements
from ml.preprocessing import SQIResult, ad8232_adc_to_mv, compute_sqi, preprocess_window, resample_signal
from ml.splits import assert_no_patient_leakage, create_patient_wise_splits
from ml.wfdb_loader import LoadedWFDBRecord, label_window_from_record


def _synthetic_clean_ecg(fs: float = 250.0, seconds: float = 5.0, hr_bpm: float = 70.0) -> np.ndarray:
    n = int(round(fs * seconds))
    t = np.arange(n) / fs
    sig = 0.02 * np.sin(2.0 * np.pi * 0.25 * t)
    period = 60.0 / hr_bpm
    beat_t = 0.4
    while beat_t < seconds - 0.2:
        sig += 1.2 * np.exp(-0.5 * ((t - beat_t) / 0.014) ** 2)
        sig -= 0.25 * np.exp(-0.5 * ((t - (beat_t + 0.03)) / 0.012) ** 2)
        sig += 0.22 * np.exp(-0.5 * ((t - (beat_t + 0.20)) / 0.045) ** 2)
        beat_t += period
    return sig


def test_ad8232_adc_conversion_and_resampling():
    mid = ad8232_adc_to_mv([2047.5])
    assert abs(mid[0]) < 1e-3
    for orig_fs in (128, 250, 300, 360):
        sig = _synthetic_clean_ecg(fs=orig_fs, seconds=5.0)
        res = resample_signal(sig, orig_fs=orig_fs, target_fs=250.0)
        assert res.size == 1250


def test_sqi_gates_lead_off_flatline_and_clean():
    clean = _synthetic_clean_ecg(fs=250.0, seconds=5.0)
    _, _, sqi_clean = preprocess_window(clean, orig_fs=250.0)
    assert sqi_clean.is_acceptable
    assert sqi_clean.score >= DEFAULT_PREPROCESSING.min_sqi_score

    _, _, sqi_lo = preprocess_window(clean, orig_fs=250.0, lead_off=True)
    assert not sqi_lo.is_acceptable
    assert sqi_lo.score == 0.0

    flat = np.zeros(1250, dtype=np.float64)
    _, _, sqi_flat = preprocess_window(flat, orig_fs=250.0)
    assert not sqi_flat.is_acceptable


def test_ble_packet_roundtrip_and_packet_loss_guard():
    adc = np.linspace(1800, 2300, 25, dtype=np.int16)
    pkt = encode_ble_packet(seq_num=10, timestamp_ms=400, samples=adc, lead_off_plus=False, is_adc_12bit=True)
    dec = decode_ble_packet(pkt)
    assert dec.seq_num == 10
    assert dec.timestamp_ms == 400
    assert not dec.lead_off
    assert dec.samples_raw.size == 25

    buf = ECGStreamBuffer(orig_fs=250.0)
    buf.ingest_packet(pkt)
    # Skip seq 11..15 (5 missing packets = 125 samples)
    pkt_gap = encode_ble_packet(seq_num=16, timestamp_ms=640, samples=adc, is_adc_12bit=True)
    buf.ingest_packet(pkt_gap)
    st = buf.get_status()
    assert st["packets_lost"] == 5

    # Corrupted stream window must NOT be classified reliably
    engine = ModelInferenceEngine()
    sqi_ok = SQIResult(score=0.95, is_acceptable=True, reasons=[], metrics={})
    pred = engine.predict_window(np.zeros(1250), sqi=sqi_ok, is_corrupted_window=True, missing_ratio=0.12)
    assert pred["predicted_class"] == UNCERTAIN_LABEL
    assert pred["is_uncertain"] is True


def test_patient_wise_splits_prevent_leakage():
    assert resolve_subject_id("mitdb", "201") == resolve_subject_id("mitdb", "202")
    subjects = [f"s{i}" for i in range(12) for _ in range(4)]
    labels = (["normal_rhythm"] * 24) + (["atrial_fibrillation"] * 12) + (["pvc"] * 12)
    datasets = ["mitdb"] * 48
    records = [f"rec{i}" for i in range(12) for _ in range(4)]
    manifest = create_patient_wise_splits(subjects, labels, datasets, records, output_path=None)
    assert_no_patient_leakage(manifest["subject_to_split"])
    assert manifest["total_subjects"] == 12


def test_wfdb_loader_does_not_invent_missing_afdb_beat_labels():
    rec = LoadedWFDBRecord(
        dataset_id="afdb",
        record_name="04015",
        subject_id="afdb:04015",
        fs=250.0,
        channel_index=0,
        channel_name="ECG1",
        all_channels=["ECG1", "ECG2"],
        units="mV",
        signal=np.zeros(2500),
        beat_samples=np.array([], dtype=np.int64),
        beat_symbols=[],
        rhythm_transitions=[],
        noise_samples=[],
        annotation_extension="atr",
    )
    s1, s2, prov = label_window_from_record(rec, 0, 1250)
    assert s1 is None
    assert s2 is None
    assert "no_verified" in prov


def test_pacemaker_simulator_strictly_simulation_only():
    pm = PacemakerSimulator()
    assert pm.BANNER == "SIMULATION ONLY — NOT CONNECTED TO A MEDICAL PACEMAKER"
    with pytest.raises(ValueError):
        pm.trigger_demo_event()
    st = pm.set_enabled(True)
    assert st["status"] == "No simulated event"
    assert st["hardware_control_capable"] is False
    st2 = pm.trigger_demo_event("Test marker")
    assert st2["status"] == "Simulated pacing event"
    assert st2["events"][0]["synthetic_only"] is True


def test_fastapi_endpoints():
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_root = await client.get("/")
            assert r_root.status_code == 200
            assert "CardioScreen Lab" in r_root.text

            r_ov = await client.get("/api/overview")
            assert r_ov.status_code == 200

            r_cat = await client.get("/api/datasets/catalog")
            assert r_cat.status_code == 200
            assert len(r_cat.json()["physionet_datasets"]) == 6

            r_pm = await client.post("/api/pacemaker-sim/toggle", json={"enabled": True})
            assert r_pm.status_code == 200
            assert r_pm.json()["hardware_control_capable"] is False

            r_serial = await client.get("/api/serial/ports")
            assert r_serial.status_code == 200
            assert "ports" in r_serial.json()

            r_bs = await client.post("/api/stream/browser-session", json={"action": "start", "mode": "browser_web_serial"})
            assert r_bs.status_code == 200
            assert r_bs.json()["connection_state"] == "connected_browser"
            r_bs_stop = await client.post("/api/stream/browser-session", json={"action": "stop"})
            assert r_bs_stop.status_code == 200
            assert r_bs_stop.json()["connection_state"] == "disconnected"

            r_val = await client.get("/api/model/validation")
            assert r_val.status_code == 200
            val_json = r_val.json()
            assert val_json["test_evaluation"]["total_samples"] > 0
            assert len(val_json["examples"]) > 0

            r_ds = await client.post(
                "/api/datasets/analyze",
                json={"dataset_id": "mitdb", "record_name": "100", "duration_sec": 15.0},
            )
            assert r_ds.status_code == 200
            ds_json = r_ds.json()
            assert "measurements" in ds_json
            rep = ds_json["summary"]["representative_window"]
            assert rep is not None
            assert "guidance" in rep
            assert "explanation" in rep

    asyncio.run(_run())


def test_serial_ecg_line_parser_and_stream():
    assert parse_serial_ecg_line("ECG,1200,2150,0,0") == (2150.0, False)
    assert parse_serial_ecg_line("ECG,1204,2048,1,0") == (2048.0, True)
    assert parse_serial_ecg_line("2088") == (2088.0, False)
    assert parse_serial_ecg_line("2048,0,1") == (2048.0, True)
    assert parse_serial_ecg_line("# comment") is None

    buf = ECGStreamBuffer(orig_fs=250.0)
    ecg_mv = _synthetic_clean_ecg(fs=250.0, seconds=5.0)
    adc_vals = np.clip((ecg_mv * 1100.0 / 1000.0 + 1.65) / 3.3 * 4095.0, 0, 4095)
    buf.ingest_samples(ad8232_adc_to_mv(adc_vals), lead_off=False, raw_adc=adc_vals)
    win = buf.pop_ready_window()
    assert win is not None
    assert not win["lead_off"]
    assert not win["is_corrupted_window"]


def test_pqrst_measurements_never_invent_on_poor_sqi():
    clean = _synthetic_clean_ecg(fs=250.0, seconds=5.0, hr_bpm=72.0)
    filt, _, sqi_ok = preprocess_window(clean, orig_fs=250.0)
    meas_ok = extract_ecg_measurements(filt, fs=250.0, sqi=sqi_ok, units="mV")
    assert meas_ok["by_key"]["hr_avg"]["status"] in ("reliable", "uncertain")
    assert meas_ok["by_key"]["qrs_duration"]["value"] is not None

    # Lead-off / flatline must NEVER invent P/Q/R/S/T or HR
    flat = np.zeros(1250, dtype=np.float64)
    _, _, sqi_bad = preprocess_window(flat, orig_fs=250.0, lead_off=True)
    meas_bad = extract_ecg_measurements(flat, fs=250.0, sqi=sqi_bad, units="mV", lead_off=True)
    assert meas_bad["by_key"]["hr_avg"]["status"] == "unavailable"
    assert meas_bad["by_key"]["hr_avg"]["display_value"] == "Not reliably measurable"
    assert meas_bad["by_key"]["p_amp"]["status"] == "unavailable"
    assert meas_bad["by_key"]["qt_interval"]["status"] == "unavailable"


def test_explainability_and_clinical_guidance():
    clean = _synthetic_clean_ecg(fs=250.0, seconds=5.0, hr_bpm=72.0)
    filt, norm, sqi_ok = preprocess_window(clean, orig_fs=250.0)
    engine = ModelInferenceEngine()
    pred = engine.predict_window(norm, sqi=sqi_ok, filtered_window=filt, units="mV")
    assert "measurements" in pred
    assert "guidance" in pred
    if engine.is_loaded:
        assert pred["explanation"] is not None
        assert len(pred["explanation"]["top_supporting_features"]) >= 1
        used = {f["feature"] for f in pred["explanation"]["top_supporting_features"]}
        assert used.issubset(set(FEATURE_NAMES))

    vf_guide = build_educational_guidance("other_abnormal", stage2_findings=[{"target": "ventricular_fibrillation", "probability": 0.8}])
    assert vf_guide["urgency"]["level"] == "emergency_warning"
    assert "defibrillation" in vf_guide["treatment_approaches"].lower()


def test_analyze_upload_patient_record_json():
    import json
    from fastapi.testclient import TestClient
    from backend.app import app

    sig = _synthetic_clean_ecg(fs=250.0, seconds=6.0, hr_bpm=72.0)
    exported_session = {
        "session_id": "rec_test_export",
        "patient_id": "PT_TEST",
        "device_id": "browser_web_serial",
        "source_mode": "browser_serial",
        "sampling_frequency": 250.0,
        "lead_configuration": "AD8232 Single-Lead (RA/LA/LL)",
        "sample_count": int(sig.size),
        "samples_mv": [round(float(x), 5) for x in sig],
        "dominant_class": "normal_rhythm",
    }

    with TestClient(app) as client:
        resp = client.post(
            "/api/datasets/analyze-upload?duration_sec=10&invert_polarity=false",
            files={"file": ("rec_test_export.json", json.dumps(exported_session).encode("utf-8"), "application/json")},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["metadata"]["units"] == "mv"
    assert data["metadata"]["orig_fs_hz"] == 250.0
    assert data["summary"]["dominant_class"]
    assert data["summary"]["windows_analyzed"] >= 1
    assert "measurements" in data and "by_key" in data["measurements"]
    rep = data["summary"]["representative_window"]
    assert rep is not None
    assert "guidance" in rep
    assert "explanation" in rep


def test_patient_report_waveform_classification_and_trends(tmp_path):
    from backend.beat_detection import BeatDetector
    from backend.emergency_manager import EmergencyManager
    from backend.patient_manager import PatientManager
    from backend.recording_manager import RecordingManager
    from backend.report_manager import ReportManager
    from backend.signal_processing import SignalProcessor

    pm = PatientManager(file_path=tmp_path / "patients.json")
    rm = RecordingManager(recordings_dir=tmp_path / "recordings")
    em = EmergencyManager(config_path=tmp_path / "emg_cfg.json", log_path=tmp_path / "emg_log.json")
    engine = ModelInferenceEngine()
    sp = SignalProcessor(engine.preprocessing_config)
    bd = BeatDetector()
    rep_mgr = ReportManager(
        signal_processor=sp,
        beat_detector=bd,
        inference_engine=engine,
        patient_manager=pm,
        recording_manager=rm,
        emergency_manager=em,
        cache_dir=tmp_path / "report_cache",
    )

    pm.create_or_update_patient(
        patient_id="PT-RPT-1",
        display_alias="Report Subject",
        age_group="40-59",
        sex="F",
        emergency_contact_name="Dr. Rao",
        emergency_contact_phone="+919876543210",
        clinician_name="Dr. Mehta",
        notes="Baseline + follow-up",
    )

    sig1 = _synthetic_clean_ecg(fs=250.0, seconds=12.0, hr_bpm=68.0)
    sig2 = _synthetic_clean_ecg(fs=250.0, seconds=12.0, hr_bpm=86.0)

    s1 = rm.save_session(
        patient_id="PT-RPT-1",
        device_id="ESP32_TEST",
        start_timestamp="2026-12-07T08:00:00+00:00",
        end_timestamp="2026-12-07T08:00:12+00:00",
        sampling_frequency=250.0,
        lead_configuration="AD8232 Single-Lead (RA/LA/LL)",
        samples_mv=sig1.tolist(),
        sqi_indicators=[],
        model_version=engine.model_version,
        events=[],
        warnings=[],
        missing_data_indicators={"packets_received": 120, "packets_lost": 0, "packet_loss_percent": 0.0},
        dominant_class="normal_rhythm",
        mean_confidence=0.90,
    )
    s2 = rm.save_session(
        patient_id="PT-RPT-1",
        device_id="ESP32_TEST",
        start_timestamp="2026-12-08T08:00:00+00:00",
        end_timestamp="2026-12-08T08:00:12+00:00",
        sampling_frequency=250.0,
        lead_configuration="AD8232 Single-Lead (RA/LA/LL)",
        samples_mv=sig2.tolist(),
        sqi_indicators=[],
        model_version=engine.model_version,
        events=[],
        warnings=[],
        missing_data_indicators={"packets_received": 120, "packets_lost": 0, "packet_loss_percent": 0.0},
        dominant_class="normal_rhythm",
        mean_confidence=0.88,
    )

    wf_rpt = rep_mgr.generate_session_report(s1["session_id"])
    assert wf_rpt["report_id"] == f"RPT-{s1['session_id']}"
    assert wf_rpt["classification_summary"]["windows_analyzed"] >= 2
    assert len(wf_rpt["waveform_strip"]["samples_filtered"]) > 100
    assert wf_rpt["measurements"]["by_key"]["hr_avg"]["reference_range"] == "60–100 BPM"
    assert wf_rpt["measurements"]["by_key"]["hr_avg"]["clinical_flag"] in (
        "Within Reference", "Above Reference", "Below Reference"
    )

    pt_rpt = rep_mgr.generate_patient_report("PT-RPT-1")
    assert pt_rpt["trends"]["session_count"] == 2
    assert len(pt_rpt["trends"]["session_series"]) == 2
    assert pt_rpt["trends"]["summary_kpis"]["hr_delta_bpm"] is not None
    assert pt_rpt["trends"]["summary_kpis"]["hr_delta_bpm"] > 5.0
    assert len(pt_rpt["trends"]["rhythm_burden"]) >= 1
    assert pt_rpt["selected_waveform_report"]["session"]["session_id"] == s2["session_id"]


def test_emergency_manager_detection_links_and_dispatch(tmp_path):
    from backend.emergency_manager import EmergencyManager

    em = EmergencyManager(config_path=tmp_path / "emg_cfg.json", log_path=tmp_path / "emg_log.json")
    cfg = em.update_config({
        "primary_contact_name": "Caregiver",
        "primary_contact_phone": "+919900112233",
        "emergency_services_number": "112",
        "twilio_auth_token": "supersecret123",
        "countdown_seconds": 5,
        "cooldown_seconds": 60,
    })
    assert cfg["twilio_auth_token_configured"] is True
    assert cfg["twilio_auth_token"] == "********"

    # Normal rhythm should NOT trigger emergency
    normal_pred = {
        "predicted_class": "normal_rhythm",
        "display_name": "Normal sinus rhythm",
        "hr_bpm": 72.0,
        "sqi": {"is_acceptable": True, "score": 0.9},
        "stage2_findings": [],
        "guidance": {"urgency": {"level": "routine_followup"}},
    }
    assert em.evaluate_prediction_for_emergency(normal_pred, patient_id="PT-1") is None

    # Critical VF finding MUST trigger emergency
    vf_pred = {
        "predicted_class": "other_abnormal",
        "display_name": "Abnormal rhythm",
        "hr_bpm": 185.0,
        "sqi": {"is_acceptable": True, "score": 0.85},
        "stage2_findings": [{"target": "ventricular_fibrillation", "probability": 0.91}],
        "guidance": {"urgency": {"level": "emergency_warning"}},
    }
    trig = em.evaluate_prediction_for_emergency(vf_pred, patient_id="PT-1")
    assert trig is not None
    assert trig["should_alert"] is True
    assert "Ventricular Fibrillation" in trig["reason"]

    # Immediate repeat within cooldown is suppressed
    assert em.evaluate_prediction_for_emergency(vf_pred, patient_id="PT-1") is None

    links = em.build_call_links(patient_profile={"patient_id": "PT-1", "emergency_contact_phone": "+919888777666"}, reason="VT", hr_bpm=170)
    assert links["tel_contact_uri"] == "tel:+919888777666"
    assert links["tel_ems_uri"] == "tel:112"
    assert links["sms_contact_uri"].startswith("sms:+919888777666?body=")

    event = asyncio.run(
        em.trigger_emergency(
            patient_id="PT-1",
            trigger_type="test_alert",
            reason="Test critical alert",
            hr_bpm=170.0,
            is_test=True,
        )
    )
    assert event["alert_id"].startswith("emg_")
    assert event["acknowledged"] is False
    acked = em.acknowledge_alert(event["alert_id"])
    assert acked is not None and acked["acknowledged"] is True


def test_fastapi_report_and_emergency_endpoints():
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_cfg = await client.get("/api/emergency/config")
            assert r_cfg.status_code == 200
            assert "emergency_services_number" in r_cfg.json()

            r_logs = await client.get("/api/emergency/logs")
            assert r_logs.status_code == 200
            assert "logs" in r_logs.json()

            r_pts = await client.get("/api/patients")
            assert r_pts.status_code == 200
            patients = r_pts.json()["patients"]
            if patients:
                pid = patients[0]["patient_id"]
                r_pr = await client.get(f"/api/patients/{pid}/report")
                assert r_pr.status_code == 200
                pr = r_pr.json()
                assert "trends" in pr
                assert "summary_kpis" in pr["trends"]

            r_recs = await client.get("/api/recordings")
            assert r_recs.status_code == 200
            recs = r_recs.json()["recordings"]
            if recs:
                sid = recs[0]["session_id"]
                r_wf = await client.get(f"/api/recordings/{sid}/report")
                assert r_wf.status_code == 200
                wf = r_wf.json()
                assert wf["report_id"] == f"RPT-{sid}"
                assert "classification_summary" in wf
                assert "waveform_strip" in wf

    asyncio.run(_run())
