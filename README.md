# RPG AI Transcriber

Transcribe tabletop RPG session recordings into structured [Obsidian](https://obsidian.md/) vaults using local AI models. The tool chains **Whisper** (speech-to-text), **pyannote** (speaker diarization), and a local **Ollama** LLM to produce richly linked session notes, NPC profiles, and location pages — all offline, no cloud APIs required.

Built for **Daggerheart** sessions but adaptable to any TTRPG system by editing the LLM prompts.

## Features

- **Audio transcription** via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (GPU-accelerated)
- **Speaker diarization** via [pyannote.audio](https://github.com/pyannote/pyannote-audio) — identifies who is speaking
- **Speaker identification** — LLM reads the transcript to map `SPEAKER_00` to real names (e.g. "GM", "Mako")
- **Structured extraction** — LLM parses the transcript into summary, NPCs, locations, combat, loot, decisions, plot threads, and quotes
- **Obsidian vault generation** — produces interlinked Markdown notes with YAML frontmatter and `[[wikilinks]]`
- **Incremental** — running on new sessions appends to existing NPC/location notes instead of overwriting them
- **Fully local** — all processing runs on your machine via Ollama

## Generated Vault Structure

```
vault/
  Sessions/
    Session 001 - Title.md      # Full session note with summary, NPCs, loot, etc.
  NPCs/
    Character Name.md            # NPC profile with description and session appearances
  Locations/
    Place Name.md                # Location description and session appearances
  Transcripts/
    Session 001 - 2024-12-15.md  # Raw timestamped transcript
```

## Prerequisites

- **Python 3.10+**
- **FFmpeg** — for audio decoding
- **Ollama** — running locally with a model pulled (default: `gemma3:12b`)
- **NVIDIA GPU** (recommended) — for Whisper and diarization; CPU mode is supported but significantly slower
- **HuggingFace token** (optional) — required only for speaker diarization

### Install FFmpeg

```bash
# Arch Linux
sudo pacman -S ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows (with winget)
winget install Gyan.FFmpeg
# Or download from https://ffmpeg.org/download.html and add to PATH
```

### Install Ollama

Follow instructions at [ollama.com](https://ollama.com/) (installers available for Linux, macOS, and Windows), then pull a model:

```bash
ollama pull gemma3:12b
```

Any Ollama-compatible model works. Larger models produce better extraction but are slower.

## Installation

### Linux / macOS

```bash
git clone https://github.com/Nayrae/RPG-AI-Transcriber.git
cd RPG-AI-Transcriber

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Windows

```powershell
git clone https://github.com/Nayrae/RPG-AI-Transcriber.git
cd RPG-AI-Transcriber

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

> **Windows GPU note:** If you have an NVIDIA GPU and want CUDA acceleration, install the CUDA-enabled version of PyTorch first:
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> pip install -r requirements.txt
> ```

### Speaker Diarization Setup (Optional)

Speaker diarization identifies *who* is speaking. It requires:

1. A [HuggingFace account](https://huggingface.co/join) and [access token](https://huggingface.co/settings/tokens)
2. Accepting the model terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

Then either:

```bash
# Option A: environment file
cp .env.example .env
# Edit .env and set your token

# Option B: pass it directly
python transcribe.py audio.mp3 -s 1 --hf-token hf_your_token
```

## Usage

### Basic (transcription + Obsidian notes)

```bash
python transcribe.py recording.mp3 -s 1
```

### With speaker diarization

```bash
python transcribe.py recording.mp3 -s 1 --hf-token hf_your_token
```

### Transcription only (no LLM processing)

```bash
python transcribe.py recording.mp3 -s 1 --transcript-only
```

### All options

```
usage: transcribe.py [-h] -s SESSION [-o OUTPUT] [-w WHISPER_MODEL]
                     [-l LLM_MODEL] [-d {cuda,cpu}] [--language LANGUAGE]
                     [--hf-token HF_TOKEN] [--num-speakers NUM_SPEAKERS]
                     [--transcript-only]
                     audio

positional arguments:
  audio                       Path to the audio file

options:
  -s, --session SESSION       Session number (required)
  -o, --output OUTPUT         Obsidian vault directory (default: ./vault)
  -w, --whisper-model MODEL   Whisper model size (default: medium)
                              Options: tiny, base, small, medium, large-v2, large-v3
  -l, --llm-model MODEL       Ollama model for extraction (default: gemma3:12b)
  -d, --device {cuda,cpu}     Compute device for Whisper (default: cuda)
  --language LANGUAGE          Audio language code (default: it)
  --hf-token TOKEN            HuggingFace token for speaker diarization
  --num-speakers N            Hint for diarization: expected number of speakers
  --transcript-only           Only transcribe, skip LLM extraction and note generation
```

### Whisper Model Sizes

| Model     | Parameters | VRAM   | Speed    | Accuracy |
|-----------|-----------|--------|----------|----------|
| `tiny`    | 39M       | ~1 GB  | Fastest  | Low      |
| `base`    | 74M       | ~1 GB  | Fast     | Fair     |
| `small`   | 244M      | ~2 GB  | Moderate | Good     |
| `medium`  | 769M      | ~5 GB  | Slow     | Great    |
| `large-v3`| 1550M     | ~10 GB | Slowest  | Best     |

## Examples

### Process a session with 4 known speakers

```bash
python transcribe.py "session_01.webm" -s 1 --num-speakers 4 --hf-token hf_abc123
```

### Use a different LLM and output directory

```bash
python transcribe.py recording.ogg -s 5 -l llama3:8b -o ~/my-campaign-vault
```

### CPU-only mode

```bash
python transcribe.py recording.mp3 -s 1 -d cpu -w small
```

## Adapting to Other RPG Systems

The extraction prompts are defined as constants at the top of `transcribe.py`:

- `SPEAKER_ID_PROMPT` — controls how speaker names are identified
- `OBSIDIAN_PROMPT` — controls what information is extracted from the transcript

Edit these prompts to change the language, the extracted fields, or adapt to a different RPG system (D&D, Pathfinder, etc.). The prompts are currently in Italian; replace the text to use any language.

## How It Works

1. **Audio decoding** — FFmpeg converts the audio to 16kHz mono PCM
2. **Transcription** — faster-whisper produces timestamped text segments
3. **Diarization** (optional) — pyannote segments the audio by speaker
4. **Speaker assignment** — each transcribed segment is matched to the speaker with the most overlap
5. **Speaker identification** — the LLM reads the first ~80 segments to map speaker IDs to real names
6. **Structured extraction** — the full transcript is sent to the LLM, which returns a JSON with session summary, NPCs, locations, combat, loot, decisions, plot threads, and quotes
7. **Obsidian generation** — the JSON is rendered into interlinked Markdown notes with YAML frontmatter

## Troubleshooting

### CUDA out of memory
Use a smaller Whisper model (`-w small` or `-w base`) or switch to CPU (`-d cpu`).

### Diarization not working
Make sure you accepted the pyannote model terms on HuggingFace and that your token has read access.

### LLM returns invalid JSON
Try a larger or more capable Ollama model (e.g. `llama3:70b` or `qwen2.5:14b`). Lower-parameter models sometimes produce malformed output.

### FFmpeg not found
Install FFmpeg and make sure it's on your PATH.

## License

[MIT](LICENSE)
