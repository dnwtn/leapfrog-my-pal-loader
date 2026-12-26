"""
My Pal Scout (3.5mm / My Pals 2) Custom Audio Loader

Generates or loads a custom name audio clip (e.g. "Alex"), encodes it into
LeapFrog My Pal Scout's 17-byte ADPCM format (10 kHz), wraps it with the
child's name spelling and favorites, modulates it into the 44.1 kHz
differential stereo audio-jack transfer signal, and plays it to Scout.
"""

import argparse
import asyncio
import os
import sys
import wave
import miniaudio
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None

import scout_codec as sc
import scout_protocol as sp


def load_audio_mono(path: str) -> tuple[np.ndarray, int]:
    """Load any .wav or .mp3 file as mono float64 samples normalized to int16 scale."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        with wave.open(path, "rb") as w:
            sr = w.getframerate()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) * 256.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr, sr
    else:
        dec = miniaudio.decode_file(path, output_format=miniaudio.SampleFormat.SIGNED16)
        arr = np.array(dec.samples, dtype=np.int16).astype(np.float64)
        if dec.nchannels > 1:
            arr = arr.reshape(-1, dec.nchannels).mean(axis=1)
        return arr, dec.sample_rate


def save_mono_wav(path: str, samples: np.ndarray, sr: int = sc.SAMPLE_RATE) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(np.round(samples), -32768, 32767).astype("<i2").tobytes())


def prepare_name_audio(
    samples: np.ndarray,
    src_sr: int,
    pitch_semitones: float = 0.0,
    target_peak: float = 28000.0,
    max_duration_sec: float = 1.2,
) -> np.ndarray:
    """
    Trim silence, optionally pitch-shift (via resample rate tweak), resample to 10 kHz,
    and normalize to match Scout's built-in voice level.
    """
    # Trim leading/trailing silence
    peak = np.max(np.abs(samples))
    if peak < 1e-6:
        raise ValueError("Input audio is silent!")
    thresh = peak * 0.02
    nz = np.where(np.abs(samples) > thresh)[0]
    pad = int(0.03 * src_sr)
    start = max(0, nz[0] - pad)
    end = min(len(samples), nz[-1] + pad)
    trimmed = samples[start:end]

    # Simple pitch shift by scaling source sample rate before resampling to 10 kHz
    # (slight speed-up with upward pitch sounds natural for short single-word names!)
    eff_sr = src_sr * (2.0 ** (pitch_semitones / 12.0))
    pcm_10k = sc.resample_linear(trimmed, int(round(eff_sr)), sc.SAMPLE_RATE)

    # Cap max duration so it fits comfortably in Scout's flash slot
    max_samples = int(max_duration_sec * sc.SAMPLE_RATE)
    if len(pcm_10k) > max_samples:
        pcm_10k = pcm_10k[:max_samples]

    # Normalize amplitude to match official Scout name clips (~28000 peak)
    p = np.max(np.abs(pcm_10k))
    if p > 0:
        pcm_10k = pcm_10k * (target_peak / p)

    # Add short clean fade-in/out (5 ms) to avoid clicks
    fade = min(50, len(pcm_10k) // 4)
    if fade > 1:
        pcm_10k[:fade] *= np.linspace(0.0, 1.0, fade)
        pcm_10k[-fade:] *= np.linspace(1.0, 0.0, fade)

    return pcm_10k


async def _gen_edge_tts(text: str, voice: str, out_mp3: str, rate: str = "+0%", pitch: str = "+0Hz") -> None:
    import edge_tts
    comm = edge_tts.Communicate(text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(out_mp3)


def generate_tts_wav(
    spoken_text: str,
    out_wav: str,
    voice: str = "en-US-AnaNeural",
    rate: str = "-5%",
    pitch: str = "+15Hz",
) -> str:
    """Generate a natural TTS clip using Microsoft Edge Neural voices."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    tmp_mp3 = out_wav + ".tmp.mp3"
    asyncio.run(_gen_edge_tts(spoken_text, voice=voice, out_mp3=tmp_mp3, rate=rate, pitch=pitch))
    samples, sr = load_audio_mono(tmp_mp3)
    os.remove(tmp_mp3)
    save_mono_wav(out_wav, samples, sr)
    return out_wav


def lookup_id(table: dict[str, int], value: str, label: str) -> int:
    if value.isdigit():
        return int(value)
    for k, v in table.items():
        if k.lower() == value.lower():
            return v
    raise ValueError(f"Unknown {label} {value!r}. Options: {', '.join(table.keys())}")


def build_transfer_wav(
    audio_path: str,
    spelling: str,
    out_wav: str,
    color: str = "Red",
    animal: str = "Alligator",
    food: str = "Apples",
    pitch_semitones: float = 0.0,
    preview_out: str | None = None,
) -> dict:
    samples, sr = load_audio_mono(audio_path)
    pcm_10k = prepare_name_audio(samples, sr, pitch_semitones=pitch_semitones)
    adpcm = sc.encode_audio(pcm_10k)

    if preview_out:
        dec = sc.decode_audio(adpcm)
        save_mono_wav(preview_out, dec, sc.SAMPLE_RATE)

    color_id = lookup_id(sp.COLORS, color, "color")
    animal_id = lookup_id(sp.ANIMALS, animal, "animal")
    food_id = lookup_id(sp.FOODS, food, "food")

    payload = sp.build_payload(
        spelling=spelling,
        audio_adpcm=adpcm,
        color_id=color_id,
        animal_id=animal_id,
        food_id=food_id,
    )
    framed = sp.frame_payload(payload)
    stereo = sp.modulate_to_stereo_pcm(framed)
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    sp.save_stereo_wav(out_wav, stereo)

    # Self-verify round-trip demodulation!
    rt_framed, rt_info = sp.demodulate_signal(stereo[:, 0])
    assert rt_framed == framed, "Self-check failed: demodulated bytes did not match!"

    return {
        "out_wav": out_wav,
        "duration_sec": len(stereo) / sp.MOD_SAMPLE_RATE,
        "audio_duration_sec": (len(adpcm) // 17) * 32 / sc.SAMPLE_RATE,
        "n_frames": len(adpcm) // 17,
        "payload_bytes": len(payload),
        "framed_bytes": len(framed),
        "info": rt_info,
    }


def play_wav(path: str) -> None:
    if winsound is None:
        print(f"Direct playback via winsound is Windows-only. Play {path} with your system audio player at 100% volume.")
        return
    print(f"Playing {path} ... (make sure PC volume is at 100% and Windows Audio Enhancements are OFF)")
    winsound.PlaySound(path, winsound.SND_FILENAME)
    print("Playback complete!")


def cmd_generate(args):
    generate_tts_wav(
        spoken_text=args.spoken,
        out_wav=args.out,
        voice=args.voice,
        rate=args.rate,
        pitch=args.pitch,
    )
    print(f"Generated TTS audio: {args.out}")
    if args.play:
        play_wav(args.out)


def cmd_build(args):
    res = build_transfer_wav(
        audio_path=args.audio,
        spelling=args.spelling,
        out_wav=args.out,
        color=args.color,
        animal=args.animal,
        food=args.food,
        pitch_semitones=args.pitch_shift,
        preview_out=args.preview,
    )
    print(f"Built verified Scout transfer WAV: {res['out_wav']}")
    print(f"  Spelling:       {res['info']['spelling']!r}")
    print(f"  Favorites:      color={res['info']['color_id']}, animal={res['info']['animal_id']}, food={res['info']['food_id']}")
    print(f"  Name clip:      {res['audio_duration_sec']:.3f}s ({res['n_frames']} ADPCM frames)")
    print(f"  Transfer time:  {res['duration_sec']:.2f}s ({res['framed_bytes']} bytes)")
    if args.preview:
        print(f"  Codec preview:  {args.preview}")
    if args.play:
        play_wav(args.out)


def cmd_play(args):
    play_wav(args.file)


def cmd_decode(args):
    samples, sr = load_audio_mono(args.file)
    # Use left channel directly if stereo
    dec = miniaudio.decode_file(args.file, output_format=miniaudio.SampleFormat.SIGNED16)
    arr = np.array(dec.samples, dtype=np.int16).reshape(-1, dec.nchannels)
    _, info = sp.demodulate_signal(arr[:, 0])
    print(f"Decoded {args.file}:")
    print(f"  Spelling:       {info['spelling']!r}")
    print(f"  Color ID:       {info['color_id']}")
    print(f"  Animal ID:      {info['animal_id']}")
    print(f"  Food ID:        {info['food_id']}")
    print(f"  Inner csum32:   0x{info['inner_csum32']:08x}")
    print(f"  Audio frames:   {info['n_audio_frames']} ({info['n_audio_frames']*32/sc.SAMPLE_RATE:.3f}s @ 10 kHz)")
    if args.extract_wav:
        pcm = sc.decode_audio(info["audio_adpcm"])
        save_mono_wav(args.extract_wav, pcm, sc.SAMPLE_RATE)
        print(f"  Extracted name audio to: {args.extract_wav}")


def main():
    p = argparse.ArgumentParser(description="LeapFrog My Pal Scout (3.5mm) Custom Audio Loader")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate custom spoken name audio with Edge Neural TTS")
    g.add_argument("--spoken", default="Alex", help="Phonetic text for TTS pronunciation (default: Alex)")
    g.add_argument("--voice", default="en-US-GuyNeural", help="Edge TTS voice (default: en-US-GuyNeural)")
    g.add_argument("--rate", default="-10%", help="Speech rate (default: -10%%)")
    g.add_argument("--pitch", default="+45Hz", help="Pitch offset (default: +45Hz)")
    g.add_argument("--out", default="output/name_tts.wav", help="Output WAV path")
    g.add_argument("--play", action="store_true", help="Play the generated clip")
    g.set_defaults(func=cmd_generate)

    b = sub.add_parser("build", help="Encode custom name audio & favorites into a Scout transfer WAV")
    b.add_argument("--audio", required=True, help="Input name audio (.wav or .mp3)")
    b.add_argument("--spelling", default="Alex", help="Name spelling for Scout's spelling song (default: Alex)")
    b.add_argument("--color", default="Blue", help="Favorite color name or ID (default: Blue)")
    b.add_argument("--animal", default="Dog", help="Favorite animal name or ID (default: Dog)")
    b.add_argument("--food", default="Pizza", help="Favorite food name or ID (default: Pizza)")
    b.add_argument("--pitch-shift", type=float, default=0.0, help="Optional pitch shift in semitones")
    b.add_argument("--out", default="output/scout_transfer.wav", help="Output transfer WAV path")
    b.add_argument("--preview", default="output/codec_preview.wav", help="Save decoded 10kHz codec preview WAV")
    b.add_argument("--play", action="store_true", help="Immediately play transfer WAV out of speakers/headphone jack")
    b.set_defaults(func=cmd_build)

    pl = sub.add_parser("play", help="Play a WAV file out of the default audio output")
    pl.add_argument("file", help="Path to WAV file")
    pl.set_defaults(func=cmd_play)

    d = sub.add_parser("decode", help="Decode and inspect a My Pal Scout transfer MP3/WAV")
    d.add_argument("file", help="Path to MP3 or WAV transfer file")
    d.add_argument("--extract-wav", help="Optional path to save decoded name audio WAV")
    d.set_defaults(func=cmd_decode)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
