"""BLE GATT client manager for ESP32 + AD8232 and recorded-signal replay mode.

Documented GATT specification (matches firmware/esp32_ad8232_ble):
- Service UUID:        4fafc201-1fb5-459e-8fcc-c5c9c331914b
- ECG Stream Char:     beb5483e-36e1-4688-b7f5-ea07361b26a8 (Notify, binary 10B hdr + N*int16)
- Status/Config Char:  6e400003-b5a3-f393-e0a9-e50e24dcca9e (Read/Notify)
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from bleak import BleakClient, BleakScanner
import numpy as np

from backend.ecg_stream import ECGStreamBuffer, encode_ble_packet
from ml.config import AD8232_DATA_DIR, DATA_DIR
from ml.hardware_validation import load_ad8232_recording
from ml.wfdb_loader import load_wfdb_record

ECG_SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
ECG_STREAM_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
ECG_STATUS_CHAR_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class BLEManager:
    """Manages ESP32 BLE GATT connection, reconnection, and safe recorded-signal replay."""

    def __init__(
        self,
        stream_buffer: ECGStreamBuffer,
        on_packet_callback: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        self.stream_buffer = stream_buffer
        self.on_packet_callback = on_packet_callback

        self.client: Optional[BleakClient] = None
        self.device_id: Optional[str] = None
        self.device_name: Optional[str] = None
        self.connection_state: str = "disconnected"  # disconnected | connecting | connected | reconnecting | replay
        self.source_mode: str = "none"  # none | live_ble | recorded_replay
        self.lead_config: str = "AD8232 Single-Lead (RA/LA/LL)"
        self.last_error: Optional[str] = None
        self.connected_at: Optional[str] = None
        self._replay_task: Optional[asyncio.Task[None]] = None
        self._reconnect_enabled: bool = False

    async def scan_devices(self, timeout: float = 4.0) -> List[Dict[str, Any]]:
        """Scan nearby BLE peripherals and highlight ESP32 ECG devices."""
        devices = await BleakScanner.discover(timeout=timeout, return_adv=True)
        results: List[Dict[str, Any]] = []
        for dev, adv in devices.values():
            uuids = [str(u).lower() for u in (adv.service_uuids or [])]
            name = dev.name or adv.local_name or "Unknown BLE Device"
            is_ecg = (ECG_SERVICE_UUID in uuids) or ("ecg" in name.lower()) or ("ad8232" in name.lower())
            results.append({
                "address": dev.address,
                "name": name,
                "rssi": adv.rssi,
                "service_uuids": uuids,
                "matches_ecg_service": is_ecg,
            })
        results.sort(key=lambda d: (not d["matches_ecg_service"], -(d["rssi"] or -100)))
        return results

    def _notification_handler(self, _sender: Any, data: bytearray) -> None:
        try:
            self.stream_buffer.ingest_packet(bytes(data))
            if self.on_packet_callback is not None:
                loop = asyncio.get_running_loop()
                loop.create_task(self.on_packet_callback())
        except Exception as exc:
            self.last_error = f"Packet decode error: {exc}"

    def _on_disconnect(self, _client: BleakClient) -> None:
        if self.source_mode == "live_ble":
            self.connection_state = "reconnecting" if self._reconnect_enabled else "disconnected"
            self.last_error = "BLE connection lost."

    async def connect_device(
        self,
        address: str,
        device_name: Optional[str] = None,
        sampling_rate_hz: float = 250.0,
    ) -> Dict[str, Any]:
        """Connect to an ESP32 BLE peripheral and subscribe to ECG notifications."""
        await self.disconnect()
        self.connection_state = "connecting"
        self.last_error = None
        self.stream_buffer.reset(orig_fs=sampling_rate_hz)

        try:
            client = BleakClient(address, disconnected_callback=self._on_disconnect)
            await client.connect(timeout=10.0)
            await client.start_notify(ECG_STREAM_CHAR_UUID, self._notification_handler)
            self.client = client
            self.device_id = address
            self.device_name = device_name or address
            self.connection_state = "connected"
            self.source_mode = "live_ble"
            self._reconnect_enabled = True
            self.connected_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            self.connection_state = "disconnected"
            self.source_mode = "none"
            self.last_error = str(exc)
            raise

        return self.get_status()

    async def start_recorded_replay(
        self,
        source_type: str,
        dataset_id: Optional[str] = None,
        record_name: Optional[str] = None,
        ad8232_file: Optional[str] = None,
        batch_size: int = 25,
    ) -> Dict[str, Any]:
        """Stream a verified recorded PhysioNet or AD8232 file through the exact BLE packet pipeline.

        Used for end-to-end pipeline verification before supervised human ECG capture.
        Explicitly labeled as recorded replay, not a live hardware sensor.
        """
        await self.disconnect()

        if source_type == "physionet" and dataset_id and record_name:
            rec = load_wfdb_record(dataset_id, record_name, data_root=DATA_DIR, max_samples=int(250 * 120))
            orig_fs = float(rec.fs)
            sig_mv = rec.signal
            label_desc = f"Replay: {dataset_id}/{record_name} ({rec.channel_name})"
            lead_cfg = f"PhysioNet {dataset_id} ({rec.channel_name})"
        elif source_type == "ad8232" and ad8232_file:
            fpath = Path(AD8232_DATA_DIR) / Path(ad8232_file).name
            loaded = load_ad8232_recording(fpath)
            orig_fs = float(loaded["fs"])
            sig_mv = loaded["signal_mv"]
            label_desc = f"Replay: AD8232/{fpath.name}"
            lead_cfg = str(loaded["lead_config"])
        else:
            raise ValueError("Provide either dataset_id+record_name or ad8232_file for replay.")

        self.stream_buffer.reset(orig_fs=orig_fs)
        self.device_id = label_desc
        self.device_name = label_desc
        self.lead_config = lead_cfg
        self.connection_state = "replay"
        self.source_mode = "recorded_replay"
        self.last_error = None
        self.connected_at = datetime.now(timezone.utc).isoformat()

        async def _stream_loop() -> None:
            seq = 0
            idx = 0
            total = sig_mv.size
            dt_sec = batch_size / orig_fs
            try:
                while self.source_mode == "recorded_replay" and total > 0:
                    end = idx + batch_size
                    if end <= total:
                        chunk_mv = sig_mv[idx:end]
                        idx = end
                    else:
                        part1 = sig_mv[idx:total]
                        rem = batch_size - part1.size
                        chunk_mv = np.concatenate([part1, sig_mv[:rem]])
                        idx = rem
                    # Encode through actual BLE packet framer (microvolts) to exercise decoder & seq checks
                    chunk_uv = np.clip(chunk_mv * 1000.0, -32000, 32000).astype(np.int16)
                    pkt = encode_ble_packet(
                        seq_num=seq,
                        timestamp_ms=int((seq * dt_sec) * 1000),
                        samples=chunk_uv,
                        is_adc_12bit=False,
                        is_recorded_replay=True,
                    )
                    self.stream_buffer.ingest_packet(pkt)
                    seq += 1
                    if self.on_packet_callback is not None:
                        await self.on_packet_callback()
                    await asyncio.sleep(dt_sec)
            except asyncio.CancelledError:
                pass

        self._replay_task = asyncio.create_task(_stream_loop())
        return self.get_status()

    async def disconnect(self) -> Dict[str, Any]:
        self._reconnect_enabled = False
        if self._replay_task is not None:
            self._replay_task.cancel()
            try:
                await self._replay_task
            except asyncio.CancelledError:
                pass
            self._replay_task = None

        if self.client is not None:
            try:
                if self.client.is_connected:
                    await self.client.stop_notify(ECG_STREAM_CHAR_UUID)
                    await self.client.disconnect()
            except Exception:
                pass
            self.client = None

        self.connection_state = "disconnected"
        self.source_mode = "none"
        self.device_id = None
        self.device_name = None
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        return {
            "connection_state": self.connection_state,
            "source_mode": self.source_mode,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "lead_config": self.lead_config,
            "connected_at": self.connected_at,
            "last_error": self.last_error,
            "gatt_spec": {
                "service_uuid": ECG_SERVICE_UUID,
                "ecg_stream_char_uuid": ECG_STREAM_CHAR_UUID,
                "status_char_uuid": ECG_STATUS_CHAR_UUID,
            },
            "stream": self.stream_buffer.get_status(),
        }
