"""BLE ECG packet decoding, sequence/packet-loss tracking, and window buffering.

Documented binary packet frame (little-endian):
  Bytes 0..3 : uint32 seq_num       (monotonically incrementing packet counter)
  Bytes 4..7 : uint32 timestamp_ms  (ESP32 millisecond uptime counter)
  Byte  8    : uint8  flags         (bit0=LO+, bit1=LO-, bit2=raw_12bit_adc, bit3=replay_flag)
  Byte  9    : uint8  sample_count  (N samples in this packet, typically 25)
  Bytes 10.. : int16[N] samples     (raw 12-bit ADC 0..4095 when bit2=1, else microvolts)
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import struct
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ml.config import DEFAULT_PREPROCESSING, PreprocessingConfig
from ml.preprocessing import ad8232_adc_to_mv

PACKET_HEADER_FMT = "<IIBB"
PACKET_HEADER_SIZE = struct.calcsize(PACKET_HEADER_FMT)  # 10 bytes

FLAG_LEAD_OFF_PLUS = 0x01
FLAG_LEAD_OFF_MINUS = 0x02
FLAG_ADC_12BIT = 0x04
FLAG_RECORDED_REPLAY = 0x08


@dataclass
class DecodedECGPacket:
    """Decoded ECG BLE notification packet."""

    seq_num: int
    timestamp_ms: int
    flags: int
    lead_off_plus: bool
    lead_off_minus: bool
    is_adc_12bit: bool
    is_recorded_replay: bool
    samples_raw: np.ndarray
    samples_mv: np.ndarray

    @property
    def lead_off(self) -> bool:
        return self.lead_off_plus or self.lead_off_minus


def decode_ble_packet(payload: bytes) -> DecodedECGPacket:
    """Decode and validate a binary BLE ECG sample packet.

    Supports both the standard ``<IIBB`` header (seq_u32, ts_u32, flags, count)
    and the compact ``<HIHBB`` header (seq_u16, ts_u32, fs_u16, count, flags).
    """
    if len(payload) < PACKET_HEADER_SIZE:
        raise ValueError(f"Packet too short ({len(payload)} bytes < {PACKET_HEADER_SIZE})")

    seq_num, timestamp_ms, flags, sample_count = struct.unpack_from(PACKET_HEADER_FMT, payload, 0)
    expected_len = PACKET_HEADER_SIZE + sample_count * 2
    is_legacy_v1 = False
    if sample_count == 0 or len(payload) != expected_len:
        seq16, ts32, fs16, batch_size, lead_flags = struct.unpack_from("<HIHBB", payload, 0)
        if batch_size > 0 and len(payload) == PACKET_HEADER_SIZE + batch_size * 2 and 50 <= fs16 <= 1000:
            seq_num = seq16
            timestamp_ms = ts32
            flags = lead_flags | FLAG_ADC_12BIT
            sample_count = batch_size
            is_legacy_v1 = True
        else:
            raise ValueError(
                f"Corrupted packet payload length: got {len(payload)} bytes, expected {expected_len} "
                f"for sample_count={sample_count}"
            )

    raw_vals = np.asarray(
        struct.unpack_from(f"<{sample_count}h", payload, PACKET_HEADER_SIZE),
        dtype=np.float64,
    )
    is_adc = True if is_legacy_v1 else bool(flags & FLAG_ADC_12BIT)
    samples_mv = ad8232_adc_to_mv(raw_vals) if is_adc else (raw_vals / 1000.0)

    return DecodedECGPacket(
        seq_num=int(seq_num),
        timestamp_ms=int(timestamp_ms),
        flags=int(flags),
        lead_off_plus=bool(flags & FLAG_LEAD_OFF_PLUS),
        lead_off_minus=bool(flags & FLAG_LEAD_OFF_MINUS),
        is_adc_12bit=is_adc,
        is_recorded_replay=False if is_legacy_v1 else bool(flags & FLAG_RECORDED_REPLAY),
        samples_raw=raw_vals,
        samples_mv=samples_mv,
    )


def encode_ble_packet(
    seq_num: int,
    timestamp_ms: int,
    samples: np.ndarray,
    lead_off_plus: bool = False,
    lead_off_minus: bool = False,
    is_adc_12bit: bool = True,
    is_recorded_replay: bool = False,
) -> bytes:
    """Encode ECG samples into the documented ESP32 BLE binary packet format."""
    arr = np.asarray(samples, dtype=np.int16)
    flags = 0
    if lead_off_plus:
        flags |= FLAG_LEAD_OFF_PLUS
    if lead_off_minus:
        flags |= FLAG_LEAD_OFF_MINUS
    if is_adc_12bit:
        flags |= FLAG_ADC_12BIT
    if is_recorded_replay:
        flags |= FLAG_RECORDED_REPLAY
    header = struct.pack(PACKET_HEADER_FMT, seq_num & 0xFFFFFFFF, timestamp_ms & 0xFFFFFFFF, flags, arr.size)
    return header + struct.pack(f"<{arr.size}h", *arr.tolist())


class ECGStreamBuffer:
    """Maintains sample timing, packet-loss detection, and sliding inference windows."""

    def __init__(
        self,
        orig_fs: float = 250.0,
        config: PreprocessingConfig = DEFAULT_PREPROCESSING,
        max_buffer_seconds: float = 30.0,
    ) -> None:
        self.orig_fs = float(orig_fs)
        self.config = config
        max_len = int(round(self.orig_fs * max_buffer_seconds))

        self.samples_mv: Deque[float] = deque(maxlen=max_len)
        self.raw_adc: Deque[float] = deque(maxlen=max_len)
        self.lead_off_flags: Deque[bool] = deque(maxlen=max_len)
        self.missing_mask: Deque[bool] = deque(maxlen=max_len)

        self.last_seq: Optional[int] = None
        self.last_timestamp_ms: Optional[int] = None
        self.packets_received: int = 0
        self.packets_lost: int = 0
        self.corrupted_packets: int = 0
        self.total_samples: int = 0
        self.samples_since_last_window: int = 0
        self.lead_off_active: bool = False
        self.warnings: Deque[Dict[str, str]] = deque(maxlen=50)

    def reset(self, orig_fs: Optional[float] = None) -> None:
        if orig_fs is not None:
            self.orig_fs = float(orig_fs)
        max_len = int(round(self.orig_fs * 30.0))
        self.samples_mv = deque(maxlen=max_len)
        self.raw_adc = deque(maxlen=max_len)
        self.lead_off_flags = deque(maxlen=max_len)
        self.missing_mask = deque(maxlen=max_len)
        self.last_seq = None
        self.last_timestamp_ms = None
        self.packets_received = 0
        self.packets_lost = 0
        self.corrupted_packets = 0
        self.total_samples = 0
        self.samples_since_last_window = 0
        self.lead_off_active = False
        self.warnings.clear()

    def _add_warning(self, code: str, message: str) -> None:
        self.warnings.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "code": code,
            "message": message,
        })

    def ingest_packet(self, payload: bytes) -> DecodedECGPacket:
        """Decode and buffer a binary BLE packet, interpolating gaps as flagged missing samples."""
        try:
            pkt = decode_ble_packet(payload)
        except Exception as exc:
            self.corrupted_packets += 1
            self._add_warning("CORRUPTED_PACKET", str(exc))
            raise

        self.packets_received += 1
        self.lead_off_active = pkt.lead_off

        if self.last_seq is not None:
            expected_seq = (self.last_seq + 1) & 0xFFFFFFFF
            if pkt.seq_num != expected_seq:
                gap_packets = (pkt.seq_num - expected_seq) & 0xFFFFFFFF
                # Ignore absurd wrap-around jumps > 200 packets (treat as stream reset)
                if 0 < gap_packets <= 200:
                    self.packets_lost += int(gap_packets)
                    missing_samples = int(gap_packets) * pkt.samples_mv.size
                    pad_val = self.samples_mv[-1] if self.samples_mv else 0.0
                    for _ in range(missing_samples):
                        self.samples_mv.append(pad_val)
                        self.raw_adc.append(2048.0)
                        self.lead_off_flags.append(pkt.lead_off)
                        self.missing_mask.append(True)
                    self.total_samples += missing_samples
                    self.samples_since_last_window += missing_samples
                    self._add_warning(
                        "PACKET_LOSS",
                        f"Detected {gap_packets} missing BLE packet(s) before seq {pkt.seq_num}.",
                    )
                else:
                    self._add_warning(
                        "SEQ_JUMP",
                        f"Sequence jump from {self.last_seq} to {pkt.seq_num}; stream resynchronized.",
                    )

        self.last_seq = pkt.seq_num
        self.last_timestamp_ms = pkt.timestamp_ms

        for mv, adc in zip(pkt.samples_mv, pkt.samples_raw):
            self.samples_mv.append(float(mv))
            self.raw_adc.append(float(adc) if pkt.is_adc_12bit else 2048.0)
            self.lead_off_flags.append(pkt.lead_off)
            self.missing_mask.append(False)

        n = pkt.samples_mv.size
        self.total_samples += n
        self.samples_since_last_window += n
        return pkt

    def ingest_samples(
        self,
        samples_mv: np.ndarray,
        lead_off: bool = False,
        raw_adc: Optional[np.ndarray] = None,
    ) -> None:
        """Ingest already-decoded samples directly (used for recorded-file replay)."""
        arr = np.asarray(samples_mv, dtype=np.float64)
        adc_arr = np.asarray(raw_adc, dtype=np.float64) if raw_adc is not None else np.full(arr.size, 2048.0)
        self.packets_received += 1
        self.lead_off_active = bool(lead_off)
        for mv, adc in zip(arr, adc_arr):
            self.samples_mv.append(float(mv))
            self.raw_adc.append(float(adc))
            self.lead_off_flags.append(bool(lead_off))
            self.missing_mask.append(False)
        self.total_samples += arr.size
        self.samples_since_last_window += arr.size

    def pop_ready_window(self) -> Optional[Dict[str, object]]:
        """Return latest 5s window if step interval (2.5s) has elapsed since last window."""
        win_samples = int(round(self.orig_fs * self.config.window_seconds))
        step_samples = int(round(self.orig_fs * self.config.step_seconds))
        if len(self.samples_mv) < win_samples or self.samples_since_last_window < step_samples:
            return None

        self.samples_since_last_window = 0
        mv_win = np.asarray(list(self.samples_mv)[-win_samples:], dtype=np.float64)
        adc_win = np.asarray(list(self.raw_adc)[-win_samples:], dtype=np.float64)
        lo_win = np.asarray(list(self.lead_off_flags)[-win_samples:], dtype=bool)
        miss_win = np.asarray(list(self.missing_mask)[-win_samples:], dtype=bool)
        missing_ratio = float(np.mean(miss_win))

        return {
            "samples_mv": mv_win,
            "raw_adc": adc_win,
            "lead_off": bool(np.any(lo_win)),
            "missing_ratio": missing_ratio,
            "is_corrupted_window": missing_ratio > 0.05,
        }

    def get_status(self) -> Dict[str, object]:
        total_expected = self.packets_received + self.packets_lost
        loss_pct = (100.0 * self.packets_lost / total_expected) if total_expected > 0 else 0.0
        return {
            "orig_fs_hz": self.orig_fs,
            "packets_received": self.packets_received,
            "packets_lost": self.packets_lost,
            "corrupted_packets": self.corrupted_packets,
            "packet_loss_percent": round(loss_pct, 2),
            "last_seq": self.last_seq,
            "last_timestamp_ms": self.last_timestamp_ms,
            "total_samples": self.total_samples,
            "lead_off_active": self.lead_off_active,
            "warnings": list(self.warnings)[-10:],
        }
