"""
LeapFrog My Pal Scout (3.5mm / My Pals 2) 17-byte ADPCM audio codec.

Each 17-byte frame encodes 32 mono PCM samples at 10,000 Hz:
  - Byte 0: header = (gain_index << 3) | filter_index
      * gain_index (bits 7..3, 0..31): index into 32-entry quantizer step table
      * filter_index (bits 2..0, 0..7): 2nd-order predictor filter selector
  - Bytes 1..16: 32 signed 4-bit two's-complement nibbles (-8..+7), low nibble first.

Decoding equation per sample:
    y[n] = clip(c1 * y[n-1] + c2 * y[n-2] + gain[gain_index] * nibble[n], -32768, 32767)
"""

import numpy as np

SAMPLE_RATE = 10000
SAMPLES_PER_FRAME = 32
BYTES_PER_FRAME = 17

# Verified predictor filters from cap1_base (Niall 1) vs NOM_2250.mp3 (R^2 = 0.9975, open-loop r = 0.981)
FILTERS = {
    2: (1.0, 0.0),        # 1st-order DPCM: y[n] = y[n-1] + g*e
    3: (1.0, -0.5),       # 2nd-order:      y[n] = y[n-1] - 0.5*y[n-2] + g*e
    4: (1.96875, -0.96875),  # 2nd-order leaky double-integrator (126/64, -62/64)
    5: (0.5, 0.0),        # Leaky 1st-order: y[n] = 0.5*y[n-1] + g*e
}

# Empirically measured gain table from NOM_2250.mp3 alignment (only verified indices used by encoder)
GAIN_TABLE = {
    0: 34.6,
    1: 57.4,
    2: 70.5,
    3: 88.8,
    5: 109.7,
    6: 121.4,
    7: 140.4,
    8: 150.9,
    10: 199.0,
    11: 241.9,
    12: 254.2,
    13: 295.9,
    14: 331.3,
    15: 380.4,
    18: 668.4,
    19: 894.7,
    20: 1183.5,
    21: 1439.2,
    22: 1660.4,
    23: 1883.1,
    24: 2148.7,
    25: 2331.9,
}

# Full 32-entry fallback table for decoding arbitrary captures
FULL_GAIN_TABLE = [
    34.6, 57.4, 70.5, 88.8, 99.0, 109.7, 121.4, 140.4,
    150.9, 175.0, 199.0, 241.9, 254.2, 295.9, 331.3, 380.4,
    460.0, 560.0, 668.4, 894.7, 1183.5, 1439.2, 1660.4, 1883.1,
    2148.7, 2331.9, 2600.0, 2900.0, 3200.0, 3600.0, 4000.0, 4500.0,
]

FULL_FILTERS = {
    0: (0.0, 0.0),
    1: (0.9375, 0.0),
    2: (1.0, 0.0),
    3: (1.0, -0.5),
    4: (1.96875, -0.96875),
    5: (0.5, 0.0),
    6: (0.0, 0.0),
    7: (0.0, 0.5),
}

# Safe filter set for encoding (well-behaved, verified against hardware captures)
ENCODER_FILTERS = (2, 3, 5)
ENCODER_GAINS = sorted(GAIN_TABLE.items())


def unpack_nibbles(frame_bytes: bytes) -> np.ndarray:
    """Unpack 16 bytes into 32 signed 4-bit nibbles (low nibble first)."""
    out = np.empty(SAMPLES_PER_FRAME, dtype=np.int8)
    for i, b in enumerate(frame_bytes[1:17]):
        lo = b & 0x0F
        hi = (b >> 4) & 0x0F
        out[2 * i] = lo - 16 if lo >= 8 else lo
        out[2 * i + 1] = hi - 16 if hi >= 8 else hi
    return out


def pack_nibbles(nibs: np.ndarray) -> bytes:
    """Pack 32 signed 4-bit nibbles (-8..+7) into 16 bytes (low nibble first)."""
    out = bytearray(16)
    for i in range(16):
        lo = int(nibs[2 * i]) & 0x0F
        hi = int(nibs[2 * i + 1]) & 0x0F
        out[i] = lo | (hi << 4)
    return bytes(out)


def decode_audio(data: bytes) -> np.ndarray:
    """Decode Scout 17-byte ADPCM stream (with optional 2-byte trailing 0x0000) to int16 PCM @ 10 kHz."""
    nframes = len(data) // BYTES_PER_FRAME
    out = np.empty(nframes * SAMPLES_PER_FRAME, dtype=np.int16)
    y1, y2 = 0.0, 0.0
    idx = 0
    for k in range(nframes):
        frame = data[k * BYTES_PER_FRAME : (k + 1) * BYTES_PER_FRAME]
        hdr = frame[0]
        h5, l3 = (hdr >> 3) & 0x1F, hdr & 0x07
        c1, c2 = FULL_FILTERS[l3]
        g = FULL_GAIN_TABLE[h5]
        nibs = unpack_nibbles(frame)
        for n in nibs:
            y = c1 * y1 + c2 * y2 + g * float(n)
            if y > 32767.0:
                y = 32767.0
            elif y < -32768.0:
                y = -32768.0
            out[idx] = int(round(y))
            idx += 1
            y2, y1 = y1, y
    return out


def encode_audio(pcm_10k: np.ndarray) -> bytes:
    """
    Encode mono float/int16 PCM @ 10,000 Hz into Scout 17-byte ADPCM frames + 2-byte terminator.
    Uses closed-loop analysis-by-synthesis per 32-sample frame to minimize reconstruction error.
    """
    samples = np.asarray(pcm_10k, dtype=np.float64)
    # Pad to multiple of 32 samples (plus 1 quiet fade-out frame)
    rem = len(samples) % SAMPLES_PER_FRAME
    if rem:
        samples = np.pad(samples, (0, SAMPLES_PER_FRAME - rem))
    # Add 1 silent tail frame
    samples = np.concatenate([samples, np.zeros(SAMPLES_PER_FRAME, dtype=np.float64)])

    nframes = len(samples) // SAMPLES_PER_FRAME
    out = bytearray()
    y1, y2 = 0.0, 0.0

    for k in range(nframes):
        target = samples[k * SAMPLES_PER_FRAME : (k + 1) * SAMPLES_PER_FRAME]
        best_err = float("inf")
        best_hdr = 0
        best_nibs = None
        best_state = (y1, y2)

        for l3 in ENCODER_FILTERS:
            c1, c2 = FILTERS[l3]
            # Estimate residual range quickly to narrow gain search
            # (still test all 22 verified gains since 22 * 3 * 32 is super fast)
            for h5, g in ENCODER_GAINS:
                inv_g = 1.0 / g
                cy1, cy2 = y1, y2
                err = 0.0
                nibs = np.empty(SAMPLES_PER_FRAME, dtype=np.int8)
                for i in range(SAMPLES_PER_FRAME):
                    pred = c1 * cy1 + c2 * cy2
                    diff = target[i] - pred
                    q = int(round(diff * inv_g))
                    if q > 7:
                        q = 7
                    elif q < -8:
                        q = -8
                    y = pred + g * q
                    if y > 32767.0:
                        y = 32767.0
                    elif y < -32768.0:
                        y = -32768.0
                    d = target[i] - y
                    err += d * d
                    if err >= best_err:
                        break
                    nibs[i] = q
                    cy2, cy1 = cy1, y
                if err < best_err:
                    best_err = err
                    best_hdr = (h5 << 3) | l3
                    best_nibs = nibs
                    best_state = (cy1, cy2)

        out.append(best_hdr)
        out.extend(pack_nibbles(best_nibs))
        y1, y2 = best_state

    # End-of-stream 2-byte zero terminator (matches official captures)
    out.extend(b"\x00\x00")
    return bytes(out)


def resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Resample 1D audio array from src_sr to dst_sr using linear interpolation with simple box pre-filter."""
    arr = np.asarray(samples, dtype=np.float64)
    if src_sr == dst_sr:
        return arr
    # Simple anti-aliasing moving average when downsampling
    ratio = src_sr / dst_sr
    if ratio > 1.5:
        win = max(2, int(round(ratio)))
        kernel = np.ones(win, dtype=np.float64) / win
        arr = np.convolve(arr, kernel, mode="same")
    n_out = int(round(len(arr) * dst_sr / src_sr))
    t = np.arange(n_out, dtype=np.float64) * (src_sr / dst_sr)
    t = np.clip(t, 0, len(arr) - 1.0001)
    i0 = t.astype(np.int64)
    frac = t - i0
    return arr[i0] * (1.0 - frac) + arr[i0 + 1] * frac
