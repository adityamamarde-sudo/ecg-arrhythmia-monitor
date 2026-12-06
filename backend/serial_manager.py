"""USB Serial COM-port reader for ESP32 + AD8232 live ECG streaming.

Supports multiple common ESP32 serial output formats:
1. Structured firmware format: ``ECG,<timestamp_ms>,<adc>,<lo_plus>,<lo_minus>``
2. CSV with lead-off flags:    ``<adc>,<lo_plus>,<lo_minus>``
3. Timestamped CSV:            ``<timestamp_ms>,<adc>``
4. Simple raw ADC line:        ``<adc>`` (e.g. ``Serial.println(analogRead(34));``)
"""

import asyncio
from datetime import datetime, timezone
import threading
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np
import serial
import serial.tools.list_ports

from backend.ecg_stream import ECGStreamBuffer
from ml.preprocessing import ad8232_adc_to_mv


def parse_serial_ecg_line(line: str) -> Optional[Tuple[float, bool]]:
    """Parse one ASCII line from an ESP32 USB serial stream into ``(adc_val, lead_off)``."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or stripped.startswith("!"):
        return None

    parts = [p.strip() for p in stripped.split(",")]
    try:
        if parts[0].upper() == "ECG":
            # ECG,<timestamp_ms>,<adc>,<lo_plus>,<lo_minus>
            if len(parts) < 3:
                return None
            adc_val = float(parts[2])
            lo_p = bool(int(float(parts[3]))) if len(parts) > 3 else False
            lo_m = bool(int(float(parts[4]))) if len(parts) > 4 else False
            return adc_val, (lo_p or lo_m)

        if len(parts) == 1:
            return float(parts[0]), False

        if len(parts) == 2:
            # Heuristic: if first value > 5000 it's likely timestamp_ms, else adc,lead_off
            v0, v1 = float(parts[0]), float(parts[1])
            if v0 > 4095.0 or (v1 > 1.0 and v0 >= 0.0):
                return v1, False
            return v0, bool(int(v1))

        if len(parts) >= 3:
            # <adc>,<lo_plus>,<lo_minus> (or timestamp,adc,lead_off if parts[0] > 4095)
            v0, v1, v2 = float(parts[0]), float(parts[1]), float(parts[2])
            if v0 > 4095.0:
                return v1, bool(int(v2))
            return v0, (bool(int(v1)) or bool(int(v2)))
    except ValueError:
        return None
    return None


class SerialManager:
    """Manages ESP32 USB Serial COM-port discovery and batched 250 Hz ECG ingestion."""

    def __init__(
        self,
        stream_buffer: ECGStreamBuffer,
        on_packet_callback: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        self.stream_buffer = stream_buffer
        self.on_packet_callback = on_packet_callback

        self._serial: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        self.port: Optional[str] = None
        self.baudrate: int = 115200
        self.connection_state: str = "disconnected"
        self.last_error: Optional[str] = None
        self.connected_at: Optional[str] = None
        self.lines_parsed: int = 0
        self.lines_ignored: int = 0

    @staticmethod
    def list_ports() -> List[Dict[str, Any]]:
        """Enumerate serial COM ports and highlight likely ESP32 USB-UART bridges."""
        ports = []
        for p in serial.tools.list_ports.comports():
            desc = f"{p.description or ''} {p.manufacturer or ''}".strip()
            low = desc.lower()
            is_esp = any(k in low for k in ("cp210", "ch340", "ch910", "ftdi", "esp32", "usb serial", "uart", "silicon labs"))
            ports.append({
                "device": p.device,
                "description": desc or p.device,
                "hwid": p.hwid or "",
                "likely_esp32": is_esp,
            })
        ports.sort(key=lambda item: (not item["likely_esp32"], item["device"]))
        return ports

    def connect(
        self,
        port: str,
        baudrate: int = 115200,
        sampling_rate_hz: float = 250.0,
        batch_size: int = 25,
    ) -> Dict[str, Any]:
        """Open the ESP32 COM port and start background sample ingestion."""
        self.disconnect()
        self._loop = asyncio.get_running_loop()
        self.stream_buffer.reset(orig_fs=sampling_rate_hz)
        self.last_error = None
        self.lines_parsed = 0
        self.lines_ignored = 0

        try:
            ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.2)
            ser.reset_input_buffer()
        except Exception as exc:
            self.connection_state = "disconnected"
            self.last_error = str(exc)
            raise

        self._serial = ser
        self.port = port
        self.baudrate = baudrate
        self.connection_state = "connected_serial"
        self.connected_at = datetime.now(timezone.utc).isoformat()
        self._stop_event.clear()

        def _reader_worker() -> None:
            adc_batch: List[float] = []
            lo_batch: bool = False
            try:
                while not self._stop_event.is_set() and self._serial and self._serial.is_open:
                    raw_bytes = self._serial.readline()
                    if not raw_bytes:
                        continue
                    line = raw_bytes.decode("utf-8", errors="ignore")
                    parsed = parse_serial_ecg_line(line)
                    if parsed is None:
                        self.lines_ignored += 1
                        continue

                    adc_val, lo = parsed
                    self.lines_parsed += 1
                    adc_batch.append(adc_val)
                    lo_batch = lo_batch or lo

                    if len(adc_batch) >= batch_size:
                        adc_arr = np.asarray(adc_batch, dtype=np.float64)
                        mv_arr = ad8232_adc_to_mv(adc_arr)
                        self.stream_buffer.ingest_samples(
                            samples_mv=mv_arr,
                            lead_off=lo_batch,
                            raw_adc=adc_arr,
                        )
                        adc_batch.clear()
                        lo_batch = False
                        if self.on_packet_callback is not None and self._loop is not None:
                            asyncio.run_coroutine_threadsafe(self.on_packet_callback(), self._loop)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.last_error = f"Serial read error: {exc}"
                    self.connection_state = "disconnected"
            finally:
                time.sleep(0.01)

        self._thread = threading.Thread(target=_reader_worker, daemon=True, name="esp32-serial-reader")
        self._thread.start()
        return self.get_status()

    def disconnect(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._serial is not None:
            try:
                if self._serial.is_open:
                    self._serial.close()
            except Exception:
                pass
            self._serial = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.connection_state = "disconnected"
        self.port = None
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        return {
            "connection_state": self.connection_state,
            "port": self.port,
            "baudrate": self.baudrate,
            "connected_at": self.connected_at,
            "lines_parsed": self.lines_parsed,
            "lines_ignored": self.lines_ignored,
            "last_error": self.last_error,
        }
