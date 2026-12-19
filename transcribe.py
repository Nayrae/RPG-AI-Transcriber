#!/usr/bin/env python3
"""Transcribe RPG session audio and generate Obsidian notes via a local LLM."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Make CUDA 12 libs visible to CTranslate2
import ctypes
if sys.platform == "win32":
    _site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if _site.exists():
        for _dll_dir in sorted(_site.glob("*/lib")):
            os.add_dll_directory(str(_dll_dir))
else:
    _site = Path(sys.prefix) / "lib"
    for _lib_dir in sorted(_site.glob("python*/site-packages/nvidia/*/lib")):
        for _so in sorted(_lib_dir.glob("*.so.*")):
            try:
                ctypes.CDLL(str(_so), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass

import numpy as np
from faster_whisper import WhisperModel
import ollama

SCRIPT_DIR = Path(__file__).parent
ENV_FILE = SCRIPT_DIR / ".env"


def load_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


SPEAKER_ID_PROMPT = """Analizza questa trascrizione di una sessione di gioco di ruolo.
I parlanti sono etichettati come SPEAKER_00, SPEAKER_01, ecc.
Cerca momenti in cui i parlanti si presentano (es. "Io sono Mako", "Mi chiamo Adrian", "Io sono il GM") o vengono chiamati per nome da altri.

Restituisci SOLO un JSON con la mappatura da speaker ID a nome reale.
Se un parlante sembra essere il Game Master / narratore (descrive scene, gestisce PNG), chiamalo "GM".
Se non riesci a identificare un parlante, lascialo con il suo ID originale.

Esempio: {"SPEAKER_00": "GM", "SPEAKER_01": "Mako", "SPEAKER_02": "Adrian"}

Restituisci SOLO il JSON, senza blocchi markdown."""

OBSIDIAN_PROMPT = """Sei un assistente che elabora trascrizioni di sessioni di gioco di ruolo da tavolo (sistema Daggerheart).
Data una trascrizione con nomi dei parlanti, estrai le seguenti informazioni e restituisci SOLO JSON valido con queste chiavi:

{
  "title": "Breve titolo della sessione",
  "summary": "Riassunto narrativo di 2-3 paragrafi di quanto accaduto",
  "players": {"NomeGiocatore": "Nome personaggio o ruolo"},
  "npcs": [{"name": "...", "description": "...", "disposition": "friendly/neutral/hostile"}],
  "locations": [{"name": "...", "description": "..."}],
  "combat": ["Breve descrizione di ogni incontro di combattimento"],
  "loot": ["Oggetti, oro o ricompense ottenute"],
  "decisions": ["Scelte chiave dei giocatori e le loro conseguenze"],
  "plot_threads": [{"thread": "...", "status": "open/resolved"}],
  "quotes": ["Citazioni memorabili o divertenti dalla sessione, con il parlante"]
}

Se una categoria non ha voci, usa una lista vuota. Restituisci SOLO il JSON, senza blocchi markdown."""


def load_audio(file_path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-i", file_path,
        "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        print(f"ffmpeg error: {result.stderr.decode()}", file=sys.stderr)
        sys.exit(1)
    return np.frombuffer(result.stdout, dtype=np.float32)


def diarize(audio_path: str, hf_token: str, device: str, num_speakers: int | None = None):
    import tempfile
    import torch
    from pyannote.audio import Pipeline

    # Convert to wav — pyannote can't read duration from webm
    wav_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = wav_file.name
    wav_file.close()
    print("Converting audio to wav for diarization...")
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", wav_path],
        capture_output=True,
    )
    if result.returncode != 0:
        print(f"ffmpeg error: {result.stderr.decode()}", file=sys.stderr)
        sys.exit(1)

    print("Loading diarization model...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token,
    )
    if device == "cuda" and torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
        print("  Diarization running on GPU")

    print("Running speaker diarization...")
    kwargs = {}
    if num_speakers:
        kwargs["num_speakers"] = num_speakers
    result = pipeline(wav_path, **kwargs)
    os.unlink(wav_path)

    annotation = getattr(result, "speaker_diarization", result)

    segments = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker,
        })
    return segments


def assign_speakers(whisper_segments, diarize_segments):
    """Match each whisper segment to the speaker who talks most during it."""
    result = []
    for ws in whisper_segments:
        speaker_time = {}
        for ds in diarize_segments:
            overlap_start = max(ws["start"], ds["start"])
            overlap_end = min(ws["end"], ds["end"])
            if overlap_start < overlap_end:
                speaker = ds["speaker"]
                speaker_time[speaker] = speaker_time.get(speaker, 0) + (overlap_end - overlap_start)

        speaker = max(speaker_time, key=speaker_time.get) if speaker_time else "UNKNOWN"
        result.append({**ws, "speaker": speaker})
    return result


def identify_speakers(segments: list[dict], llm_model: str) -> dict[str, str]:
    """Use LLM to identify speaker names from introductions in the transcript."""
    preview = "\n".join(
        f"{s['speaker']}: {s['text']}"
        for s in segments[:80]
    )

    print("\nIdentifying speakers via LLM...")
    response = ollama.chat(
        model=llm_model,
        messages=[
            {"role": "system", "content": SPEAKER_ID_PROMPT},
            {"role": "user", "content": preview},
        ],
        options={"temperature": 0.1},
    )

    text = response["message"]["content"].strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        mapping = json.loads(text)
        print(f"  Speaker mapping: {mapping}")
        return mapping
    except json.JSONDecodeError:
        print(f"  Warning: could not parse speaker mapping, using IDs as-is")
        return {}


def apply_speaker_names(segments: list[dict], mapping: dict[str, str]) -> list[dict]:
    """Replace SPEAKER_XX with real names."""
    result = []
    for s in segments:
        name = mapping.get(s["speaker"], s["speaker"])
        result.append({**s, "speaker": name})
    return result


def transcribe_audio(audio_path: str, model_size: str, device: str, language: str,
                     llm_model: str, hf_token: str | None = None,
                     num_speakers: int | None = None) -> str:
    print(f"Loading Whisper model '{model_size}' on {device}...")
    model = WhisperModel(model_size, device=device, compute_type="float16" if device == "cuda" else "int8")

    print(f"Transcribing '{audio_path}'...")
    audio = load_audio(audio_path)
    segments, info = model.transcribe(audio, beam_size=5, language=language)
    print(f"Detected language: {info.language} (probability {info.language_probability:.2f})")

    whisper_segments = []
    for segment in segments:
        whisper_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
        })
        print(f"  [{segment.start:.1f}s - {segment.end:.1f}s] {segment.text.strip()}")

    if hf_token:
        diarize_segments = diarize(audio_path, hf_token, device, num_speakers)
        whisper_segments = assign_speakers(whisper_segments, diarize_segments)
        whisper_segments = apply_speaker_names(
            whisper_segments, identify_speakers(whisper_segments, llm_model)
        )

        print("\n--- Transcript with speakers ---")
        lines = []
        for s in whisper_segments:
            line = f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['speaker']}: {s['text']}"
            lines.append(line)
            print(f"  {line}")
    else:
        lines = []
        for s in whisper_segments:
            line = f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}"
            lines.append(line)

    return "\n".join(lines)


def process_with_llm(transcript: str, model: str) -> dict:
    print(f"\nSending transcript to {model} for processing...")
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": OBSIDIAN_PROMPT},
            {"role": "user", "content": f"Ecco la trascrizione della sessione:\n\n{transcript}"},
        ],
        options={"temperature": 0.3},
    )

    text = response["message"]["content"]
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    return json.loads(text)


def build_obsidian_notes(data: dict, session_num: int, date: str, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = output_dir / "Sessions"
    npcs_dir = output_dir / "NPCs"
    locations_dir = output_dir / "Locations"
    sessions_dir.mkdir(exist_ok=True)
    npcs_dir.mkdir(exist_ok=True)
    locations_dir.mkdir(exist_ok=True)

    npc_links = ", ".join(f'[[{npc["name"]}]]' for npc in data.get("npcs", []))
    location_links = ", ".join(f'[[{loc["name"]}]]' for loc in data.get("locations", []))
    combat_list = "\n".join(f"- {c}" for c in data.get("combat", [])) or "- Nessuno"
    loot_list = "\n".join(f"- {item}" for item in data.get("loot", [])) or "- Nessuno"
    decisions_list = "\n".join(f"- {d}" for d in data.get("decisions", [])) or "- Nessuna"
    quotes_list = "\n".join(f'- > "{q}"' for q in data.get("quotes", [])) or "- Nessuna"

    players = data.get("players", {})
    players_list = "\n".join(f"- **{k}**: {v}" for k, v in players.items()) or "- Non identificati"

    threads = ""
    for t in data.get("plot_threads", []):
        status = "🟢" if t["status"] == "resolved" else "🔴"
        threads += f"- {status} {t['thread']}\n"
    threads = threads.strip() or "- Nessuno"

    session_title = f"Session {session_num:03d} - {data.get('title', 'Senza titolo')}"
    session_content = f"""---
type: session
session: {session_num}
date: {date}
tags: [daggerheart, session]
---

# {session_title}

## Riassunto
{data.get("summary", "Nessun riassunto disponibile.")}

## Giocatori
{players_list}

## PNG
{npc_links or "Nessuno incontrato."}

## Luoghi
{location_links or "Nessuno visitato."}

## Combattimenti
{combat_list}

## Bottino e Ricompense
{loot_list}

## Decisioni Chiave
{decisions_list}

## Fili della Trama
{threads}

## Citazioni Memorabili
{quotes_list}
"""
    session_file = sessions_dir / f"{session_title}.md"
    session_file.write_text(session_content)
    print(f"  Written: {session_file}")

    for npc in data.get("npcs", []):
        npc_content = f"""---
type: npc
disposition: {npc.get("disposition", "unknown")}
first_seen: "[[{session_title}]]"
tags: [daggerheart, npc]
---

# {npc["name"]}

{npc.get("description", "Nessuna descrizione.")}

## Apparizioni
- [[{session_title}]]
"""
        npc_file = npcs_dir / f"{npc['name']}.md"
        if npc_file.exists():
            existing = npc_file.read_text()
            if session_title not in existing:
                existing += f"- [[{session_title}]]\n"
                npc_file.write_text(existing)
                print(f"  Updated: {npc_file}")
        else:
            npc_file.write_text(npc_content)
            print(f"  Written: {npc_file}")

    for loc in data.get("locations", []):
        loc_content = f"""---
type: location
first_seen: "[[{session_title}]]"
tags: [daggerheart, location]
---

# {loc["name"]}

{loc.get("description", "Nessuna descrizione.")}

## Sessioni
- [[{session_title}]]
"""
        loc_file = locations_dir / f"{loc['name']}.md"
        if loc_file.exists():
            existing = loc_file.read_text()
            if session_title not in existing:
                existing += f"- [[{session_title}]]\n"
                loc_file.write_text(existing)
                print(f"  Updated: {loc_file}")
        else:
            loc_file.write_text(loc_content)
            print(f"  Written: {loc_file}")

    print(f"\nDone! Notes written to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Transcribe RPG audio to Obsidian notes")
    parser.add_argument("audio", help="Path to the audio file")
    parser.add_argument("-s", "--session", type=int, required=True, help="Session number")
    parser.add_argument("-o", "--output", default="./vault", help="Obsidian vault directory (default: ./vault)")
    parser.add_argument("-w", "--whisper-model", default="medium", help="Whisper model size (default: medium)")
    parser.add_argument("-l", "--llm-model", default="gemma3:12b", help="Ollama model (default: gemma3:12b)")
    parser.add_argument("-d", "--device", default="cuda", choices=["cuda", "cpu"], help="Device for Whisper (default: cuda)")
    parser.add_argument("--language", default="it", help="Audio language (default: it)")
    parser.add_argument("--hf-token", default=None, help="HuggingFace token for speaker diarization (or set HF_TOKEN in .env)")
    parser.add_argument("--num-speakers", type=int, default=None, help="Number of speakers (helps diarization accuracy)")
    parser.add_argument("--transcript-only", action="store_true", help="Only transcribe, skip LLM processing")
    args = parser.parse_args()

    load_env()
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: '{audio_path}' not found")
        sys.exit(1)

    transcript = transcribe_audio(
        str(audio_path), args.whisper_model, args.device, args.language,
        args.llm_model, hf_token=hf_token, num_speakers=args.num_speakers,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir = output_dir / "Transcripts"
    transcripts_dir.mkdir(exist_ok=True)
    date = datetime.now().strftime("%Y-%m-%d")
    transcript_file = transcripts_dir / f"Session {args.session:03d} - {date}.md"
    transcript_file.write_text(f"---\ntype: transcript\nsession: {args.session}\ndate: {date}\ntags: [daggerheart, transcript]\n---\n\n# Session {args.session:03d} Transcript\n\n{transcript}\n")
    print(f"\nRaw transcript saved: {transcript_file}")

    if args.transcript_only:
        return

    data = process_with_llm(transcript, args.llm_model)
    build_obsidian_notes(data, args.session, date, output_dir)


if __name__ == "__main__":
    main()
