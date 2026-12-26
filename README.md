# My Pal Scout / Violet (3.5mm) Custom Audio Loader

Load **any custom name audio** (TTS or your own voice recording) onto a LeapFrog **My Pal Scout** or **My Pal Violet** (the 3.5mm audio-jack "My Pals 2" edition) — even if your child's name isn't in LeapFrog's official database.

This tool encodes your custom audio clip into Scout's native 17-byte ADPCM format, packs it with your child's **name spelling** (for the spelling song) and **favorite color, animal, and food**, modulates it into the 44.1 kHz differential stereo audio-jack signal, and plays it straight into Scout's 3.5mm cable.

---

## Hardware Compatibility

- **Supported:** LeapFrog **My Pal Scout** and **My Pal Violet** with the built-in **3.5mm headphone cable** tucked inside the battery pouch ("My Pals 2", ~2014–present).
- **Not supported:** Older Mini-USB models (2009–2013) or *Smarty Paws* (which uses a different `TAD4` 48 kHz protocol).

---

## Installation

Requires **Python 3.10+**.

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Generate a custom spoken name (or use your own `.wav` / `.mp3`)
Use `--spoken` for phonetic pronunciation (useful if your child's name has a unique spelling). You can experiment with different Microsoft Edge Neural voices and pitch offsets:

```bash
python my_pal_loader.py generate \
  --spoken "Alex" \
  --voice "en-US-GuyNeural" \
  --pitch "+45Hz" \
  --rate "-10%" \
  --out "output/alex_tts.wav"
```

*(Tip: `en-US-GuyNeural` with `--pitch "+45Hz"` or `en-US-AnaNeural` with `--pitch "+15Hz"` blend nicely with Scout's voice. You can also skip this step and pass any recorded `.wav` or `.mp3` file directly to `build`!)*

### 2. Build the Scout transfer WAV
Every transfer updates the **name audio, name spelling, favorite color, favorite animal, and favorite food** together:

```bash
python my_pal_loader.py build \
  --audio "output/alex_tts.wav" \
  --spelling "Alex" \
  --color "Blue" \
  --animal "Tiger" \
  --food "Blueberries" \
  --out "output/scout_transfer_alex.wav" \
  --preview "output/alex_codec_preview.wav"
```

Listen to `output/alex_codec_preview.wav` to hear how the name will sound after Scout's 10 kHz ADPCM compression.

> Ready-to-test example files are included in [`examples/`](examples/) (`examples/alex_tts.wav`, `examples/alex_codec_preview.wav`, and `examples/scout_transfer_alex.wav`).

### 3. Transfer to Scout
1. Open Scout's Velcro pouch and plug the **3.5mm audio cable** firmly into your PC's headphone jack.
2. Make sure Windows (or your OS) is routing audio to the **headphone jack** — you should **not** hear the modem tones coming out of your PC speakers.
3. Turn your headphone volume to **100%** and disable any **Audio Enhancements / Spatial Sound / Equalizers** (on Windows: *Sound Settings → Headphones → Audio enhancements → Off*).
4. Turn Scout **ON** and put him into setup/connect mode (when Scout says *"I'm ready for the next step"*, he is waiting for the transfer).
   - *Note:* If Scout asks to calibrate first, run the calibration step on LeapFrog's setup page (or play a captured calibration file) until he says *"I'm ready for the next step."*
5. Play the transfer WAV:
   ```bash
   python my_pal_loader.py play output/scout_transfer_alex.wav
   ```
   *(On macOS/Linux, play `output/scout_transfer_alex.wav` at 100% volume with any uncompressed WAV player such as `afplay` or `aplay`.)*
6. Watch Scout's collar light flash. When he says **"Press a paw to continue"**, press his **green Power paw**.
7. Scout will confirm **"I'm ready to play now, [Name]!"** — unplug the 3.5mm cable and you're done!

---

## Supported Favorites

- **Colors:** `Red`, `Orange`, `Yellow`, `Green`, `Blue`, `Purple`, `White`, `Black`, `Brown`, `Pink`
- **Animals:** `Alligator`, `Bear`, `Bird`, `Bumblebee`, `Butterfly`, `Cat`, `Chicken`, `Cow`, `Deer`, `Dog`, `Dolphin`, `Duck`, `Elephant`, `Fish`, `Frog`, `Giraffe`, `Hippopotamus`, `Horse`, `Ladybug`, `Lion`, `Monkey`, `Owl`, `Panda`, `Penguin`, `Pig`, `Pony`, `Rabbit`, `Tiger`, `Turtle`, `Zebra`
- **Foods:** `Apples`, `Applesauce`, `Baby food`, `Bananas`, `Blueberries`, `Cake`, `Candy`, `Carrots`, `Cereal`, `Cheese`, `Chicken`, `Cookies`, `French fries`, `Fruit`, `Green beans`, `Hot dogs`, `Ice cream`, `Macaroni and cheese`, `Mashed potatoes`, `Milk`, `Pears`, `Pizza`, `Spaghetti`, `Strawberries`, `Yogurt`, `Chicken nuggets`, `Sweet potatoes`

---

## CLI Reference

| Command | Description |
|---|---|
| `python my_pal_loader.py generate --spoken "Alex" --out output/alex.wav` | Generate a spoken name clip using Edge Neural TTS |
| `python my_pal_loader.py build --audio input.wav --spelling "Alex" --color Blue --animal Tiger --food Blueberries` | Encode audio & favorites into a self-verified Scout transfer WAV |
| `python my_pal_loader.py play output/scout_transfer.wav` | Play a transfer WAV to the default Windows audio output |
| `python my_pal_loader.py decode transfer.wav --extract-wav extracted.wav` | Demodulate & inspect any My Pals 2 `.wav`/`.mp3` transfer and extract its name audio |

---

## Technical Protocol Overview

### 1. Audio-Jack Physical Layer (`scout_protocol.py`)
- **Format:** 44,100 Hz, 16-bit signed PCM, **differential stereo** (`Right = -Left`) to double peak-to-peak voltage swing across the 3.5mm jack.
- **Bit encoding (MSB-first):**
  - **Bit `1`:** 1 full cycle at **2000.00 Hz** (11.025 samples positive, 11.025 samples negative).
  - **Bit `0`:** 1 asymmetric cycle at **2666.67 Hz** (9.9225 samples positive, 6.615 samples negative).
- **Framing:**
  - Preamble: `128` bits of `1`, followed by `64` bits of `0`.
  - Sync word: `AA 55 55 AA`
  - Command: `00 06 FF F9` (`0x0006` and its bitwise complement `~0x0006`)
  - Length: `uint16 LE plen`, `uint16 LE (~plen & 0xFFFF)`
  - Blocks: `payload` split into **256-byte chunks** (final chunk may be shorter); **each chunk is preceded by** `uint16 LE (sum(chunk) & 0xFFFF)`.
  - Trailer: 16 bytes of `0x00`.

### 2. Payload Structure (`scout_protocol.py`)
| Offset | Size | Type | Description |
|---|---|---|---|
| `0x00` | 2 | `uint16 LE` | Total payload length (`plen`) |
| `0x02` | 4 | `uint32 LE` | Inner checksum: `sum(payload[6:]) & 0xFFFFFFFF` |
| `0x06` | 2 | `uint16 LE` | Constant `0xFF80` |
| `0x08` | 2 | `uint16 LE` | Favorite Color ID (1-indexed) |
| `0x0A` | 2 | `uint16 LE` | Favorite Animal ID (1-indexed) |
| `0x0C` | 2 | `uint16 LE` | Favorite Food ID (1-indexed) |
| `0x0E` | 16 | ASCII | Name spelling, null-padded (e.g. `Alex\0...`) |
| `0x1E` | 4 | `uint32 LE` | `1` (custom name audio present) |
| `0x22` | var | bytes | 17-byte ADPCM name audio stream + `00 00` terminator |

### 3. Name Audio Codec (`scout_codec.py`)
- **Sample rate:** 10,000 Hz mono.
- **Frame layout:** **17 bytes per 32 samples**:
  - Byte 0: `(gain_index << 3) | filter_index`
    - `gain_index` (5 bits, `0..31`): step size table index
    - `filter_index` (3 bits, `0..7`): 2nd-order predictor filter (`2`: `y[n-1]`, `3`: `y[n-1] - 0.5*y[n-2]`, `4`: `1.96875*y[n-1] - 0.96875*y[n-2]`, `5`: `0.5*y[n-1]`)
  - Bytes 1–16: 32 signed 4-bit two's-complement nibbles (`-8..+7`), **low nibble first**.
- **Encoder:** Closed-loop analysis-by-synthesis per 32-sample frame searching over verified filters and gains to minimize reconstruction error.

---

## Disclaimer

This project is an independent, community-built interoperability tool and is not affiliated with, endorsed by, or supported by LeapFrog Enterprises, Inc. or VTech Holdings Limited.
