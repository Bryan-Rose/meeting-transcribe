# meeting-transcribe

Turns a two-track OBS meeting recording into a timestamped, speaker-labelled transcript to give to an LLM:

```
[00:00:01] Me: Hey everyone, can you hear me?

[00:00:04] Remote: Yep, loud and clear.
```

- **Track 1** = your microphone → labelled with your name
- **Track 2** = desktop audio → the other people on the call

**No OBS?** `--record` records your mic and system audio directly and transcribes while the meeting is going (see [Recording without OBS](#recording-without-obs)).

A recording with only **one** audio track also works: it's detected automatically and everyone, you included, is labelled `Speaker` (or `Speaker 1/2/…` with `--diarize`). Two tracks give better results, because your own voice gets your name.

Everything runs locally. Output goes next to the recording: `<recording>.transcript.md` (for the LLM) and `<recording>.transcript.json`.

## What's in the repo

| Path | What it is |
|---|---|
| `meeting_transcribe.py` | The script. Single file; its dependencies are declared inside it for `uv`. |
| `.github/workflows/build-whisper-cpp.yml` | Builds whisper.cpp's `whisper-cli` with Vulkan GPU support for Linux and Windows, and publishes both on this repo's Releases page. |

The script picks its transcription engine automatically and prints which one it used:

| | Engine | Runs on |
|---|---|---|
| 1st choice | whisper.cpp (Vulkan), if a `whisper-bin` folder sits next to the script | AMD or Intel GPU |
| 2nd choice | OpenVINO (installed automatically on Windows) | Intel iGPU |
| Fallback | faster-whisper | CPU |

---

## Building the whisper.cpp binaries

1. On GitHub, open **Actions → Build whisper.cpp (Vulkan) → Run workflow**.
2. Leave the version empty to build whisper.cpp's latest release, or enter a tag such as `v1.9.5`.
3. After roughly 10–15 minutes, a release named **whisper.cpp vX.Y.Z (Vulkan)** appears with:
   - `whisper-cli-vulkan-linux-x64.tar.gz`
   - `whisper-cli-vulkan-windows-x64.zip`

Each archive holds a `whisper-bin/` folder with one self-contained program. Run the workflow again whenever you want a newer whisper.cpp.

---

## Setup: Linux desktop (Fedora, AMD RX 6800)

Needs [uv](https://docs.astral.sh/uv/). The Vulkan driver comes with Fedora's standard Mesa graphics stack.

```bash
git clone https://github.com/<you>/meeting-transcribe ~/meeting-transcribe
cd ~/meeting-transcribe
gh release download --pattern '*linux-x64.tar.gz' && tar -xzf whisper-cli-vulkan-linux-x64.tar.gz && rm whisper-cli-vulkan-linux-x64.tar.gz

uv run meeting_transcribe.py "$HOME/Videos/2026-12-04 09-00-00.mkv"
```
(Without `gh`, download the `.tar.gz` from the Releases page and extract it in the repo folder.)

On the first run it downloads the Whisper model (`ggml-large-v3-turbo.bin`, ~1.6 GB) once. Look for **"whisper.cpp is using the GPU (Vulkan0)"**. If it says CPU, check that `vulkaninfo --summary` (from `vulkan-tools`) lists the RX 6800.

## Setup: Windows laptop (Intel iGPU, no admin)

Nothing is installed system-wide. Everything lives in your user folder.

1. Download `uv-x86_64-pc-windows-msvc.zip` from https://github.com/astral-sh/uv/releases and extract it, e.g. to `$HOME\tools\uv\`.
2. Download this repo (**Code → Download ZIP**, or `git clone`) to e.g. `$HOME\tools\meeting-transcribe\`.
3. Optional, for the Vulkan engine: download `whisper-cli-vulkan-windows-x64.zip` from Releases and extract it into that folder, so you have `...\meeting-transcribe\whisper-bin\whisper-cli.exe`. Without it, the script uses OpenVINO on the iGPU instead.
4. Run (PowerShell):
   ```powershell
   $HOME\tools\uv\uv.exe run $HOME\tools\meeting-transcribe\meeting_transcribe.py "$HOME\Videos\2026-12-04 09-00-00.mkv"
   ```

The first run downloads Python packages (including OpenVINO and a bundled ffmpeg) and the model into your user profile. To compare engines on the iGPU, add `--engine openvino` or `--engine whisper.cpp`.

**Without uv**, using the Python that's already installed (must be 3.10–3.14; 3.15 isn't supported yet because onnxruntime has no wheels for it):
```powershell
python -m venv $HOME\transcribe-venv
$HOME\transcribe-venv\Scripts\pip install faster-whisper imageio-ffmpeg openvino-genai
$HOME\transcribe-venv\Scripts\python meeting_transcribe.py "C:\...\recording.mkv"
```

**Company network blocks Hugging Face?** Download the model on another machine and pass its path with `--model` (a `.bin` file for whisper.cpp, or a model folder for OpenVINO).

---

## Recording without OBS

```bash
uv run meeting_transcribe.py --record
```

- Records your default mic (→ `--me`) and everything your default speakers/headset play (→ desktop audio, the other people), straight from the sound devices. Works on Linux (PipeWire/PulseAudio) and Windows, with no admin rights or drivers.
- Transcribes as it goes: every ~30 seconds or so (at a pause), new speech is transcribed and `<date time>.transcript.md` in the current folder (or `--out-dir`) is rewritten. Press **Ctrl+C** when the meeting ends; the transcript is done a few seconds later.
- Saves the audio as a two-track `<date time>.mka` next to it, so you can re-run it later (e.g. with a different model or `--diarize`). While recording, the audio is in two `.wav` files that stay readable if anything crashes.
- With `--diarize`, speakers are split once at the end (that needs the whole recording).
- "System audio" means **all** of it: mute music or games during the meeting, or they end up in the transcript.
- `--list-devices` shows the device names; pick others with `--mic NAME` / `--speaker NAME` (part of the name is enough). If you switch headsets mid-call, the recording stays on the devices it started with.

## OBS settings

Single-track recordings work without any of this (see above); these settings are for the two-track setup.

- **Edit → Advanced Audio Properties:** mic on **Track 1 only**, Desktop Audio on **Track 2 only**. By default OBS puts every source on Track 1, which would put everyone in your mic transcript.
- **Settings → Output:** Output Mode **Advanced**. Under Recording, tick Audio Tracks **1 and 2**, and record to **MKV** (FLV can only hold one audio track).

## Options

| Option | What it does |
|---|---|
| `--prompt "Kubernetes, PostgreSQL, OpenSpec"` | Helps Whisper spell names and jargon |
| `--watch DIR` | Keep running and transcribe each new recording once OBS finishes it |
| `--record` | Record mic + system audio directly (no OBS) and transcribe live; Ctrl+C to stop |
| `--list-devices` / `--mic NAME` / `--speaker NAME` | Show or pick the devices `--record` uses |
| `--engine whisper.cpp / openvino / faster-whisper` | Force an engine instead of auto |
| `--device cpu` / `--device npu` | Force CPU, or use the NPU on Core Ultra laptops (OpenVINO only) |
| `--model NAME_OR_PATH` | Defaults: `large-v3-turbo` (whisper.cpp, faster-whisper), `distil-large-v3` (OpenVINO, English only). `large-v3` = most accurate, multilingual |
| `--diarize` | Split remote voices into Speaker 1/2/… (run with `uv run --with pyannote.audio` and set `HF_TOKEN`) |
| `--me NAME` / `--others NAME` | Speaker labels (defaults: Me / Remote) |
| `--whisper-cpp PATH` | Use a `whisper-cli` somewhere else (or set `WHISPER_CPP`) |

### `--diarize` on a GPU

On the CPU, diarizing takes a long time (over an hour for a 2-hour meeting on a laptop). It can run on the GPU instead with a GPU build of PyTorch. The script prints `Diarizing ... on cuda` / `on xpu` when it uses the GPU, or `on cpu` if it doesn't.

**AMD GPU on Linux (ROCm, e.g. RX 6800).** No ROCm install needed; the PyTorch build bundles it. The first run downloads ~6 GB.
```bash
HF_TOKEN=hf_... uv run --with "pyannote.audio>=4" --with torch==2.11.0 --with torchaudio==2.11.0 \
  --index https://download.pytorch.org/whl/rocm7.2 --index-strategy unsafe-best-match \
  meeting_transcribe.py --diarize rec.mkv
```

**Intel Arc / Core Ultra iGPU on Windows (`xpu`).** Older Iris Xe iGPUs aren't officially supported. No admin rights needed; the first run downloads a few GB.
```powershell
$env:HF_TOKEN = "hf_..."
uv run --with "pyannote.audio>=4" --with torch==2.11.0 --with torchaudio==2.11.0 --index https://download.pytorch.org/whl/xpu --index-strategy unsafe-best-match meeting_transcribe.py --diarize "C:\...\recording.mkv"
```

Why the extra flags:
- `torch==2.11.0` / `torchaudio==2.11.0`: torchaudio's last release is 2.11, and it only loads with the matching torch.
- `--index-strategy unsafe-best-match`: PyTorch's index also hosts old copies of unrelated packages like `tqdm`.
- A "torchcodec is not installed correctly" warning is harmless: the script hands pyannote the audio in memory.

whisper.cpp is MIT-licensed; its license ships inside each release archive.
