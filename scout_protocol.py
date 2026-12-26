"""
LeapFrog My Pal Scout (3.5mm / My Pals 2) audio-jack transfer protocol.

Packet layout (before 256-byte block checksum framing):
  Payload (length = plen):
    [0..1]   uint16 LE : plen (total payload length)
    [2..5]   uint32 LE : inner_checksum32 = sum(payload[6:]) & 0xFFFFFFFF
    [6..7]   uint16 LE : 0xFF80 (constant)
    [8..9]   uint16 LE : color_id (1-indexed: 1=Red .. 5=Blue .. 10=Pink)
    [10..11] uint16 LE : animal_id (1-indexed: 1=Alligator .. 30=Zebra)
    [12..13] uint16 LE : food_id (1-indexed: 1=Apples .. 27=Sweet potatoes)
    [14..29] 16 bytes  : ASCII name spelling, null-padded (e.g. b"Alex\\x00...")
    [30..33] uint32 LE : 1 (has custom name audio)
    [34..]   bytes     : Scout 17-byte ADPCM audio stream + 2-byte 0x0000 terminator

Framed wire stream:
  - Preamble: 128 bits of 1, followed by 64 bits of 0
  - Sync word: 0xAA 0x55 0x55 0xAA
  - Command:   0x00 0x06 0xFF 0xF9  (cmd=0x0006, ~cmd=0xFFF9)
  - Length:    uint16 LE plen, uint16 LE (~plen & 0xFFFF)
  - Blocks:    payload split into 256-byte chunks (last chunk may be shorter);
               EACH chunk is preceded by uint16 LE (sum(chunk) & 0xFFFF)
  - Trailer:   16 bytes of 0x00

Audio modulation (44,100 Hz, 16-bit stereo differential R = -L):
  - 1.05 s leading silence
  - MSB-first bitstream:
      * Bit 1: 1 full cycle @ 2000.00 Hz (11.025 samples +, 11.025 samples -)
      * Bit 0: 1 asymmetric cycle @ 2666.67 Hz (9.9225 samples +, 6.615 samples -)
  - 1.05 s trailing silence
"""

import struct
import wave
import numpy as np

MOD_SAMPLE_RATE = 44100

COLORS = {
    "Red": 1, "Orange": 2, "Yellow": 3, "Green": 4, "Blue": 5,
    "Purple": 6, "White": 7, "Black": 8, "Brown": 9, "Pink": 10,
}

ANIMALS = {
    "Alligator": 1, "Bear": 2, "Bird": 3, "Bumblebee": 4, "Butterfly": 5,
    "Cat": 6, "Chicken": 7, "Cow": 8, "Deer": 9, "Dog": 10,
    "Dolphin": 11, "Duck": 12, "Elephant": 13, "Fish": 14, "Frog": 15,
    "Giraffe": 16, "Hippopotamus": 17, "Horse": 18, "Ladybug": 19, "Lion": 20,
    "Monkey": 21, "Owl": 22, "Panda": 23, "Penguin": 24, "Pig": 25,
    "Pony": 26, "Rabbit": 27, "Tiger": 28, "Turtle": 29, "Zebra": 30,
}

FOODS = {
    "Apples": 1, "Applesauce": 2, "Baby food": 3, "Bananas": 4, "Blueberries": 5,
    "Cake": 6, "Candy": 7, "Carrots": 8, "Cereal": 9, "Cheese": 10,
    "Chicken": 11, "Cookies": 12, "French fries": 13, "Fruit": 14, "Green beans": 15,
    "Hot dogs": 16, "Ice cream": 17, "Macaroni and cheese": 18, "Mashed potatoes": 19,
    "Milk": 20, "Pears": 21, "Pizza": 22, "Spaghetti": 23, "Strawberries": 24,
    "Yogurt": 25, "Chicken nuggets": 26, "Sweet potatoes": 27,
}


def build_payload(
    spelling: str,
    audio_adpcm: bytes,
    color_id: int = 1,
    animal_id: int = 1,
    food_id: int = 1,
) -> bytes:
    """Build the unframed My Pals 2 payload."""
    name_bytes = spelling.encode("ascii")[:15]
    name_field = name_bytes.ljust(16, b"\x00")

    body = bytearray()
    body.extend(struct.pack("<HHHH", 0xFF80, color_id, animal_id, food_id))
    body.extend(name_field)
    body.extend(struct.pack("<I", 1))
    body.extend(audio_adpcm)

    plen = 6 + len(body)
    inner_csum32 = sum(body) & 0xFFFFFFFF

    payload = bytearray()
    payload.extend(struct.pack("<HI", plen, inner_csum32))
    payload.extend(body)
    assert len(payload) == plen
    return bytes(payload)


def frame_payload(payload: bytes) -> bytes:
    """Wrap payload with sync word, command, length, and per-256-byte-block checksums."""
    plen = len(payload)
    out = bytearray()
    out.extend(b"\xaa\x55\x55\xaa")
    out.extend(b"\x00\x06\xff\xf9")
    out.extend(struct.pack("<HH", plen, (~plen) & 0xFFFF))

    pos = 0
    while pos < plen:
        chunk = payload[pos : pos + 256]
        csum = sum(chunk) & 0xFFFF
        out.extend(struct.pack("<H", csum))
        out.extend(chunk)
        pos += len(chunk)

    out.extend(b"\x00" * 16)
    return bytes(out)


def bytes_to_bits_msb(data: bytes) -> list[int]:
    bits = []
    for b in data:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)
    return bits


def modulate_to_stereo_pcm(framed_bytes: bytes, amplitude: float = 0.98) -> np.ndarray:
    """
    Modulate framed bytes into 44,100 Hz 16-bit differential stereo PCM (shape: [N, 2]).
    Uses exact sub-sample phase-continuous half-sine pulses matching the official transfers:
      - Bit 1: 11.025 samples (+) + 11.025 samples (-)  [2000.00 Hz]
      - Bit 0:  9.9225 samples (+) +  6.615 samples (-) [2666.67 Hz]
    """
    # Add 1 extra trailing 0-bit so the final bit's falling edge is cleanly closed
    bits = [1] * 128 + [0] * 64 + bytes_to_bits_msb(framed_bytes) + [0]

    # Exact half-period durations in 44.1 kHz samples (from 40 kHz ticks: 10+10 vs 9+6)
    H1_POS = 44100.0 / 4000.0          # 11.025
    H1_NEG = 44100.0 / 4000.0          # 11.025
    H0_POS = 9.0 * 44100.0 / 40000.0   # 9.9225
    H0_NEG = 6.0 * 44100.0 / 40000.0   # 6.6150

    # Pre-calculate exact total sample count
    total_dur = 0.0
    for b in bits:
        total_dur += (H1_POS + H1_NEG) if b else (H0_POS + H0_NEG)
    n_active = int(np.ceil(total_dur)) + 2

    # Generate continuous-phase waveform using exact floating-point half-period boundaries
    edges = np.empty(len(bits) * 2 + 1, dtype=np.float64)
    edges[0] = 0.0
    t = 0.0
    idx = 1
    for b in bits:
        if b:
            t += H1_POS
            edges[idx] = t
            t += H1_NEG
            edges[idx + 1] = t
        else:
            t += H0_POS
            edges[idx] = t
            t += H0_NEG
            edges[idx + 1] = t
        idx += 2

    sample_idx = np.arange(n_active, dtype=np.float64)
    # Find which half-period each sample belongs to
    seg = np.searchsorted(edges, sample_idx, side="right") - 1
    valid = (seg >= 0) & (seg < len(edges) - 1)
    seg_v = seg[valid]
    t0 = edges[seg_v]
    t1 = edges[seg_v + 1]
    frac = (sample_idx[valid] - t0) / (t1 - t0)
    # Even segments are positive half-sines, odd segments are negative half-sines
    sign = np.where((seg_v & 1) == 0, 1.0, -1.0)
    # Slightly saturated sine (like official captures) for crisp zero crossings & max voltage
    wave_f = np.zeros(n_active, dtype=np.float64)
    wave_f[valid] = sign * np.tanh(1.6 * np.sin(np.pi * frac)) / np.tanh(1.6)

    lead_sil = np.zeros(int(1.05 * MOD_SAMPLE_RATE), dtype=np.float64)
    trail_sil = np.zeros(int(1.05 * MOD_SAMPLE_RATE), dtype=np.float64)
    mono = np.concatenate([lead_sil, wave_f, trail_sil])

    left = np.clip(np.round(mono * 32767.0 * amplitude), -32768, 32767).astype(np.int16)
    right = np.clip(-left.astype(np.int32), -32768, 32767).astype(np.int16)
    return np.column_stack([left, right])


def save_stereo_wav(path: str, stereo_pcm: np.ndarray, sr: int = MOD_SAMPLE_RATE) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(stereo_pcm.astype("<i2").tobytes())


def demodulate_signal(mono_signal: np.ndarray) -> tuple[bytes, dict]:
    """Demodulate a 44.1 kHz mono channel back into framed bytes and parsed payload info."""
    sig = np.asarray(mono_signal, dtype=np.float64)
    nz = np.where(np.abs(sig) > 1000)[0]
    s = sig[nz[0] : nz[-1]]
    cross = np.where(((s[:-1] <= 0) & (s[1:] > 0)) | ((s[:-1] >= 0) & (s[1:] < 0)))[0]
    frac = -s[cross] / (s[cross + 1] - s[cross])
    pos = cross + frac
    w = np.diff(pos)
    pol = s[cross + 1] > 0

    bits = []
    i = 0 if pol[0] else 1
    while i + 1 < len(w):
        bits.append(0 if w[i + 1] < 8.2 else 1)
        i += 2

    idx = 0
    while idx < len(bits) and bits[idx] == 1:
        idx += 1
    while idx < len(bits) and bits[idx] == 0:
        idx += 1
    rem = bits[idx:]
    framed = bytes(
        int("".join(str(b) for b in rem[j : j + 8]), 2)
        for j in range(0, len(rem) - 7, 8)
    )

    assert framed[0:4] == b"\xaa\x55\x55\xaa", f"Bad sync word: {framed[0:4].hex()}"
    plen, nplen = struct.unpack("<HH", framed[8:12])
    assert (plen ^ nplen) == 0xFFFF, "Length complement mismatch"

    p = 12
    payload = bytearray()
    block_idx = 0
    while len(payload) < plen:
        expected_csum = struct.unpack("<H", framed[p : p + 2])[0]
        p += 2
        take = min(256, plen - len(payload))
        chunk = framed[p : p + take]
        p += take
        actual_csum = sum(chunk) & 0xFFFF
        assert actual_csum == expected_csum, f"Block {block_idx} checksum mismatch"
        payload.extend(chunk)
        block_idx += 1

    plen2, inner_csum32, magic2, color_id, animal_id, food_id = struct.unpack(
        "<HIHHHH", payload[0:14]
    )
    assert plen2 == plen
    assert (sum(payload[6:]) & 0xFFFFFFFF) == inner_csum32, "Inner 32-bit checksum mismatch"
    spelling = payload[14:30].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    audio_adpcm = bytes(payload[34:])

    info = {
        "plen": plen,
        "inner_csum32": inner_csum32,
        "color_id": color_id,
        "animal_id": animal_id,
        "food_id": food_id,
        "spelling": spelling,
        "audio_adpcm": audio_adpcm,
        "n_audio_frames": len(audio_adpcm) // 17,
    }
    return framed, info
