#!/usr/bin/env python3
"""Transcribe RPG session audio and generate Obsidian notes via a local LLM."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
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

# Everything runs on this machine: Ollama is only ever contacted on localhost
OLLAMA_HOST = "http://localhost:11434"
client = ollama.Client(host=OLLAMA_HOST)

# Rough chars-per-token of a timestamped Italian transcript (measured: ~2.15),
# used to keep prompts inside num_ctx
CHARS_PER_TOKEN = 2


def load_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


SPEAKER_ID_PROMPT = """Analizza questa trascrizione di una sessione di gioco di ruolo.
I parlanti sono etichettati come SPEAKER_00, SPEAKER_01, ecc.
Cerca i momenti in cui i parlanti si presentano (es. "Io sono Mako", "Mi chiamo Adrian", "Io sono il GM", "il mio personaggio si chiama ...") o vengono chiamati per nome da altri (es. il GM chiede "com'è il tuo personaggio, Giovanni?" e il parlante che risponde descrive il suo personaggio).

Restituisci SOLO un JSON con la mappatura da speaker ID a nome.
Se un parlante sembra essere il Game Master / narratore (descrive scene, gestisce i PNG), chiamalo "GM".
Per un giocatore usa il nome del suo personaggio se riesci a capirlo, altrimenti il nome con cui gli altri lo chiamano.
Non inventare nomi che non compaiono nella trascrizione: se non riesci a identificare un parlante, lascialo con il suo ID originale.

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
  "quotes": ["Citazioni memorabili o divertenti dalla sessione, con il parlante (senza virgolette)"]
}

Se una categoria non ha voci, usa una lista vuota.
Per "npcs" e "locations" usa i nomi propri pronunciati nella trascrizione quando ci sono; per chi o cosa non ha un nome usa una descrizione breve e specifica, non parole generiche come "Città".
Restituisci SOLO il JSON, senza blocchi markdown."""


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
    try:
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
    finally:
        os.unlink(wav_path)

    # Free diarization model from GPU
    del pipeline
    _free_gpu()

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

        if speaker_time:
            speaker = max(speaker_time, key=speaker_time.get)
        elif result:
            # No overlap at all: most likely the same speaker as the previous segment
            speaker = result[-1]["speaker"]
        else:
            speaker = "UNKNOWN"
        result.append({**ws, "speaker": speaker})
    return result


# Lines where speakers are most likely named or introduce themselves, strongest
# cues first: a later group only gets whatever prompt budget is left
SPEAKER_CUES = (
    re.compile(r"mi chiamo|mi presento|si chiama|com[' ]?[eè]\s+il tuo|il tuo pg|la tua pg", re.I),
    re.compile(r"personaggio", re.I),
    re.compile(r"\bsono\s+[A-ZÀ-Ü]"),
)


def _speaker_evidence(segments: list[dict], head: int = 80, context: int = 2, max_chars: int = 13000) -> str:
    """Opening of the session plus a few lines around every naming cue, in order."""
    lines = [f"{s['speaker']}: {s['text']}" for s in segments]
    groups = [set(range(min(head, len(lines))))]
    for cues in SPEAKER_CUES:
        hits = set()
        for i, line in enumerate(lines):
            if cues.search(line):
                hits.update(range(max(0, i - context), min(len(lines), i + context + 1)))
        groups.append(hits)

    taken, size = set(), 0
    for group in groups:
        for i in sorted(group):
            if i not in taken and size + len(lines[i]) + 24 <= max_chars:
                taken.add(i)
                size += len(lines[i]) + 24

    evidence, previous = [], None
    for i in sorted(taken):
        if previous is not None and i > previous + 1:
            evidence.append("...")
        evidence.append(f"[{segments[i]['start']:.0f}s] {lines[i]}")
        previous = i
    return "\n".join(evidence)


def identify_speakers(segments: list[dict], llm_model: str, num_ctx: int) -> dict[str, str]:
    """Use LLM to identify speaker names from introductions in the transcript."""
    speakers = {s["speaker"] for s in segments}
    evidence = _speaker_evidence(segments, max_chars=_char_budget(num_ctx, 1500))

    print("\nIdentifying speakers via LLM...")
    mapping = _chat_json(SPEAKER_ID_PROMPT, evidence, llm_model, num_ctx, temperature=0.1) or {}
    if len(mapping) == 1 and isinstance(next(iter(mapping.values())), dict):
        mapping = next(iter(mapping.values()))
    labels = {_entity_key(speaker): speaker for speaker in speakers}
    identified = {}
    for key, value in mapping.items():
        # A colon in a name would break the "[time] Name: text" line format
        name = " ".join(_label(value).replace(":", " ").split())
        key = labels.get(_entity_key(key))
        if key and name and name != key:
            identified[key] = name
    print(f"  Speaker mapping: {identified}")
    return identified


def apply_speaker_names(segments: list[dict], mapping: dict[str, str]) -> list[dict]:
    """Replace SPEAKER_XX with real names."""
    result = []
    for s in segments:
        name = mapping.get(s["speaker"], s["speaker"])
        result.append({**s, "speaker": name})
    return result


TRANSCRIPT_LINE = re.compile(r"^\[(\d+(?:\.\d+)?)s - (\d+(?:\.\d+)?)s\] ([^:\n]+?): (.*)$", re.M)
GENERIC_SPEAKER = re.compile(r"SPEAKER[_ ]*\d*|UNKNOWN|UNK", re.I)


def _parse_transcript(transcript: str) -> list[dict]:
    segments = []
    for match in TRANSCRIPT_LINE.finditer(transcript):
        segments.append({
            "start": float(match[1]),
            "end": float(match[2]),
            "speaker": match[3].strip(),
            "text": match[4],
        })
    return segments


def relabel_speakers(transcript: str, llm_model: str, num_ctx: int) -> str:
    """Name the speakers of a transcript that still shows SPEAKER_XX labels."""
    segments = _parse_transcript(transcript)
    if not any(GENERIC_SPEAKER.fullmatch(s["speaker"]) for s in segments):
        return transcript
    mapping = identify_speakers(segments, llm_model, num_ctx)
    if not mapping:
        return transcript

    def repl(match):
        speaker = mapping.get(match[3].strip(), match[3].strip())
        return f"[{match[1]}s - {match[2]}s] {speaker}: {match[4]}"

    return TRANSCRIPT_LINE.sub(repl, transcript)


def filter_hallucinations(segments: list[dict]) -> list[dict]:
    """Remove hallucinated segments: repetitive single-word/letter spam, empty text."""
    filtered = []
    repeat_count = 0
    last_text = None

    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue

        # Detect single-letter or single-word segments repeated consecutively
        normalized = re.sub(r"[^\w]", "", text.lower())
        if normalized == last_text and len(normalized) <= 3:
            repeat_count += 1
            if repeat_count >= 3:
                continue
        else:
            repeat_count = 0

        last_text = normalized

        # Skip segments that are just punctuation or a single repeated character
        if re.fullmatch(r"[.,!?\-\s]*", text):
            continue
        words = text.split()
        if len(words) == 1 and len(words[0]) <= 2:
            # Single short word — allow only if it looks meaningful
            if not re.fullmatch(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ]{1,2}", words[0]):
                continue

        filtered.append(seg)

    # Second pass: detect runs where the same word dominates
    if not filtered:
        return filtered

    result = []
    window = []
    for seg in filtered:
        window.append(seg)
        if len(window) > 10:
            window.pop(0)
        # If 8+ of the last 10 segments have the same text, we're in a hallucination loop
        if len(window) >= 10:
            texts = [re.sub(r"[^\w]", "", s["text"].lower()) for s in window]
            most_common, count = Counter(texts).most_common(1)[0]
            if count >= 8 and len(most_common) <= 3:
                continue
        result.append(seg)

    return result


def _free_gpu():
    """Release GPU memory so the next model can load."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _unload_ollama(llm_model: str):
    """Tell Ollama to release the model from VRAM so other models can load."""
    try:
        client.generate(model=llm_model, prompt="", keep_alive=0)
    except Exception:
        pass


def _check_llm(llm_model: str):
    """Fail fast if the local LLM is unreachable or missing, before the slow steps."""
    try:
        available = client.list()["models"]
    except Exception as e:
        sys.exit(f"Error: Ollama is not reachable at {OLLAMA_HOST} ({e}). Start it with `ollama serve`.")
    names = {name for m in available for name in (m.get("model"), m.get("name"))}
    if llm_model not in names:
        listed = ", ".join(sorted(n for n in names if n)) or "none"
        sys.exit(f"Error: model '{llm_model}' is not installed in Ollama. Available: {listed}")


def transcribe_audio(audio_path: str, model_size: str, device: str, language: str,
                     llm_model: str, num_ctx: int = 8192, hf_token: str | None = None,
                     num_speakers: int | None = None) -> str:
    # Free Ollama VRAM before loading Whisper
    _unload_ollama(llm_model)

    # --- Step 1: Whisper transcription ---
    print(f"Loading Whisper model '{model_size}' on {device}...")
    model = WhisperModel(model_size, device=device, compute_type="int8_float16" if device == "cuda" else "int8")

    print(f"Transcribing '{audio_path}'...")
    audio = load_audio(audio_path)
    segments, info = model.transcribe(
        audio,
        beam_size=5,
        language=language,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=500,
            speech_pad_ms=300,
        ),
        hallucination_silence_threshold=2.0,
        condition_on_previous_text=False,
        no_speech_threshold=0.5,
    )
    print(f"Detected language: {info.language} (probability {info.language_probability:.2f})")

    whisper_segments = []
    for segment in segments:
        whisper_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
        })
        print(f"  [{segment.start:.1f}s - {segment.end:.1f}s] {segment.text.strip()}")

    # Free Whisper from GPU before loading other models
    del model, audio
    _free_gpu()
    print("  Whisper model unloaded from GPU")

    before_count = len(whisper_segments)
    whisper_segments = filter_hallucinations(whisper_segments)
    after_count = len(whisper_segments)
    if before_count != after_count:
        print(f"  Filtered {before_count - after_count} hallucinated segments ({before_count} -> {after_count})")

    # --- Step 2: Diarization + speaker ID ---
    if hf_token:
        diarize_segments = diarize(audio_path, hf_token, device, num_speakers)
        whisper_segments = assign_speakers(whisper_segments, diarize_segments)
        whisper_segments = apply_speaker_names(
            whisper_segments, identify_speakers(whisper_segments, llm_model, num_ctx)
        )

    if hf_token:
        print("\n--- Transcript with speakers ---")
        lines = []
        for s in whisper_segments:
            lines.append(f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['speaker']}: {s['text']}")
            print(f"  {lines[-1]}")
    else:
        lines = [f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in whisper_segments]

    return "\n".join(lines)


CHUNK_PROMPT = """Sei un assistente che elabora trascrizioni di sessioni di gioco di ruolo da tavolo (sistema Daggerheart).
Questa è la PARTE {part_num} di {total_parts} della trascrizione.
Estrai le informazioni presenti IN QUESTA PARTE e restituisci SOLO JSON valido con queste chiavi:

{{
  "summary": "Riassunto narrativo di quanto accaduto in questa parte",
  "players": {{"NomeGiocatore": "Nome personaggio o ruolo"}},
  "npcs": [{{"name": "...", "description": "...", "disposition": "friendly/neutral/hostile"}}],
  "locations": [{{"name": "...", "description": "..."}}],
  "combat": ["Breve descrizione di ogni incontro di combattimento"],
  "loot": ["Oggetti, oro o ricompense ottenute"],
  "decisions": ["Scelte chiave dei giocatori e le loro conseguenze"],
  "plot_threads": [{{"thread": "...", "status": "open/resolved"}}],
  "quotes": ["Citazioni memorabili o divertenti della sessione, con il parlante (senza virgolette)"]
}}

Per "npcs" e "locations" usa i nomi propri pronunciati nella trascrizione quando ci sono; per chi o cosa non ha un nome usa una descrizione breve e specifica, non parole generiche come "Città".
Se una categoria non ha voci in questa parte, usa una lista vuota. Restituisci SOLO il JSON, senza blocchi markdown."""

TITLE_PROMPT = """Sei un assistente che elabora sessioni di gioco di ruolo da tavolo (sistema Daggerheart).
Ti fornisco i riassunti parziali di una sessione. Rispondi con SOLO un JSON con due chiavi:

{{"title": "Breve titolo della sessione (max 8 parole)", "summary": "Riassunto narrativo coerente di 2-3 paragrafi che unisce tutti i riassunti parziali"}}

Usa solo nomi e fatti presenti nei riassunti parziali, senza inventarne. Scrivi i valori su una sola riga, andando a capo con \\n.
Restituisci SOLO il JSON, senza blocchi markdown."""

CONDENSE_PROMPT = """Sei un assistente che elabora sessioni di gioco di ruolo da tavolo (sistema Daggerheart).
Ti fornisco i riassunti di alcune parti consecutive di una sessione. Uniscili in un unico riassunto narrativo coerente e cronologico, senza inventare nulla e senza omettere eventi, personaggi o luoghi importanti.
Rispondi con SOLO un JSON con una chiave:

{{"summary": "..."}}

Restituisci SOLO il JSON, senza blocchi markdown."""


def _char_budget(num_ctx: int, reserve_tokens: int) -> int:
    """How many characters of input fit in a prompt, keeping room for the rest."""
    return max(2000, (num_ctx - reserve_tokens) * CHARS_PER_TOKEN)


def _close_quotes(text: str) -> str:
    # The model often ends a string that holds a quotation with ” and forgets the closing "
    return re.sub(r"([”»])(?=\s*[,}\]\n])", r'\1"', text)


JSON_FIXES = (
    lambda text: re.sub(r",\s*([}\]])", r"\1", text),  # trailing commas
    _close_quotes,
)


def _parse_llm_json(text: str) -> dict:
    """First JSON object in an LLM reply, tolerating code fences and common slips."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    variants = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        variants.append(text[start:end + 1])
    for fix in JSON_FIXES:  # each repair is also tried on top of the previous ones
        variants += [fix(variant) for variant in list(variants)]

    error = "no JSON object found"
    for variant in variants:
        # strict=False: the model puts raw line breaks inside long strings
        for strict in (True, False):
            try:
                parsed = json.loads(variant, strict=strict)
            except json.JSONDecodeError as e:
                error = str(e)
                continue
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(error)


def _chat_json(system: str, user: str, model: str, num_ctx: int, temperature: float = 0.3) -> dict | None:
    """Ask the LLM for a JSON object; one retry if the reply is not valid JSON."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    for attempt in (1, 2):
        response = client.chat(
            model=model,
            messages=messages,
            options={"temperature": temperature, "num_ctx": num_ctx},
        )
        text = response["message"]["content"]
        try:
            return _parse_llm_json(text)
        except ValueError as e:
            if attempt == 2:
                return None
            print(f"    Reply was not valid JSON ({e}), asking again...")
            retry = f"Il JSON non è valido: {e}. Restituisci SOLO l'oggetto JSON corretto, senza blocchi markdown."
            if len(text) <= _char_budget(num_ctx, 0) // 2:  # the broken reply still fits on top of the prompt
                messages += [{"role": "assistant", "content": text}]
            messages.append({"role": "user", "content": retry})


def _as_str(value) -> str:
    """Collapse whatever the LLM put in a string field into one clean line."""
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):
        return " — ".join(v for v in (_as_str(x) for x in value.values()) if v)
    if isinstance(value, (list, tuple)):
        return " — ".join(v for v in (_as_str(x) for x in value) if v)
    return str(value).strip()


def _label(value) -> str:
    """Single display name for a value that may be a plain string or {"name": ..., ...}."""
    if isinstance(value, dict):
        value = value.get("name") or next((v for v in value.values() if isinstance(v, str)), "")
    return _as_str(value)


def _paragraphs(value) -> str:
    """Long text such as a summary: whitespace tidied per paragraph, paragraph breaks kept."""
    if isinstance(value, (list, tuple)):
        value = "\n\n".join(v for v in (_paragraphs(x) for x in value) if v)
    if not isinstance(value, str):
        return _as_str(value)
    return "\n\n".join(" ".join(p.split()) for p in value.splitlines() if p.strip())


def _as_list(value) -> list:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict):
        return list(value.values())
    return [value]


LABEL_SEP = re.compile(r"\s*:\s*|\s+[-–—]\s+")


def _split_label(text: str) -> tuple[str, str]:
    """'Name: role' / 'Name - role' -> ('Name', 'role'); no separator -> (text, '')."""
    parts = LABEL_SEP.split(text, maxsplit=1)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (text.strip(), "")


def _entity_key(name: str) -> str:
    """Name as a lookup key: case, accents and spacing don't matter."""
    name = unicodedata.normalize("NFKD", name)
    name = "".join(ch for ch in name if not unicodedata.combining(ch))
    return " ".join(name.casefold().split())


# Keys the model uses to describe a single entry (as opposed to the names of several entries)
FIELD_NAMES = {"name", "nome", "description", "desc", "descrizione", "text", "testo", "choice", "scelta",
               "consequence", "conseguenza", "reason", "motivo", "result", "risultato", "note", "detail", "dettagli"}


def _strings(value) -> list[str]:
    """Items of a list-like field. A dict is either one entry described by its fields or a {name: value} map."""
    if isinstance(value, dict):
        if value and all(_entity_key(key) in FIELD_NAMES for key in value):
            return [_as_str(value)]
        return _strings([f"{key} — {_as_str(v)}" if _as_str(v) else str(key) for key, v in value.items()])
    return [text for text in (_as_str(item) for item in _as_list(value)) if text]


def _quotes(value) -> list[str]:
    """Quotes may come as plain strings or as {"quote": ..., "speaker": ...} objects."""
    if isinstance(value, dict):
        return _strings(value) if "quote" not in value else _quotes([value])
    quotes = []
    for item in _as_list(value):
        if isinstance(item, dict) and item.get("quote") is not None:
            speaker = _as_str(next((item[k] for k in ("speaker", "by", "from") if item.get(k)), ""))
            quotes.append(_as_str(item["quote"]) + (f" — {speaker}" if speaker else ""))
        else:
            quotes.append(_as_str(item))
    return [quote for quote in quotes if quote]


def _entities(value, is_npc: bool) -> list[dict]:
    if isinstance(value, dict):
        # Either one entity object, or {name: description-or-object}
        value = [value] if "name" in value else [
            {"name": k, **v} if isinstance(v, dict) else {"name": k, "description": v} for k, v in value.items()
        ]
    entities = []
    for item in _as_list(value):
        disposition = "unknown"
        if isinstance(item, dict):
            name = _label(next((item[k] for k in ("name", "nome", "npc", "location") if item.get(k)), None))
            description = _as_str(next((item[k] for k in ("description", "desc", "descrizione") if item.get(k)), ""))
            if is_npc:
                # Ends up inside a quoted YAML value, so no quotes in it
                disposition = " ".join(_as_str(item.get("disposition")).replace('"', "").lower().split()) or "unknown"
            skip = {"name", "nome", "npc", "location", "description", "desc", "descrizione", "disposition"}
            extra = [f"{k}: {_as_str(v)}" for k, v in item.items() if k not in skip and _as_str(v)]
            values = [v for v in [description] + extra if v]
            if not name and values:
                name, values = values[0], values[1:]
            description = "\n\n".join(dict.fromkeys(values))
        else:
            name, description = _split_label(_as_str(item))
        if name:
            entities.append({"name": name, "description": description, **({"disposition": disposition} if is_npc else {})})
    return entities


def _threads(value) -> list[dict]:
    if isinstance(value, dict):
        # Either one thread object, or {thread: status-or-object}
        value = [value] if "thread" in value else [
            {"thread": k, **v} if isinstance(v, dict) else {"thread": k, "status": v} for k, v in value.items()
        ]
    threads = []
    for item in _as_list(value):
        if isinstance(item, dict):
            thread = _label(next((item[k] for k in ("thread", "text", "name", "description") if item.get(k)), None))
            status = _as_str(item.get("status"))
        else:
            thread, status = _as_str(item), ""
            match = re.search(r"[\(\[\-,—–]\s*(resolved|open|chius[oa]|risolt[oa])\s*[\)\]]?$", thread, re.I)
            if match:
                status, thread = match[1], thread[:match.start()].strip(" -,—–(")
        if thread:
            resolved = re.search(r"resolved|chius|risolt|closed|done", status, re.I)
            threads.append({"thread": thread, "status": "resolved" if resolved else "open"})
    return threads


def _normalize_partial(raw: dict | None) -> dict:
    """Coerce an LLM reply into the exact shape the merge and the notes expect."""
    raw = raw if isinstance(raw, dict) else {}

    if isinstance(raw.get("players"), dict):
        entries = list(raw["players"].items())
    else:
        entries = []
        for item in _as_list(raw.get("players")):
            if isinstance(item, dict):
                if item.get("name") is not None and item.get("character") is not None:
                    entries.append((item["name"], item["character"]))
                elif item:
                    entries.append(next(iter(item.items())))
            else:
                entries.append(_split_label(_as_str(item)))
    players = {}
    for name, role in entries:
        name, role = _as_str(name), _as_str(role)
        if name and len(role) > len(players.get(_entity_key(name), ("", ""))[1]):
            players[_entity_key(name)] = (name, role)

    return {
        "title": _as_str(raw.get("title")),
        "summary": _paragraphs(raw.get("summary")),
        "players": dict(players.values()),
        "npcs": _entities(raw.get("npcs"), is_npc=True),
        "locations": _entities(raw.get("locations"), is_npc=False),
        "combat": _strings(raw.get("combat")),
        "loot": _strings(raw.get("loot")),
        "decisions": _strings(raw.get("decisions")),
        "plot_threads": _threads(raw.get("plot_threads")),
        "quotes": _quotes(raw.get("quotes")),
    }


def _chunk_transcript(transcript: str, max_lines: int = 100, max_chars: int = _char_budget(8192, 2500)) -> list[str]:
    """Split transcript into chunks of at most max_lines lines and max_chars characters."""
    chunks, current, size = [], [], 0
    for line in transcript.splitlines():
        if current and (len(current) >= max_lines or size + len(line) > max_chars):
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def _title_words(name: str) -> int:
    return sum(1 for word in name.split() if word[:1].isupper())


def _merge_entities(entities: list[dict], index: dict, entity: dict):
    """Add an npc/location, or fold it into the same one found in an earlier chunk."""
    key = _entity_key(entity["name"])
    existing = index.get(key)
    if existing is None:
        entities.append(entity)
        index[key] = entity
        return
    new, old = entity["description"], existing["description"]
    if new and new.casefold() not in old.casefold():
        existing["description"] = (old + "\n\n" + new).strip()
    if _title_words(entity["name"]) > _title_words(existing["name"]):
        existing["name"] = entity["name"]
    if entity.get("disposition", "unknown") != "unknown":
        existing["disposition"] = entity["disposition"]


def merge_partials(partials: list[dict]) -> dict:
    """Union of the per-chunk extractions, in order, without dropping any entry."""
    data = {
        "title": "", "summary": "",
        "players": {}, "npcs": [], "locations": [],
        "combat": [], "loot": [], "decisions": [], "plot_threads": [], "quotes": [],
    }
    player_index, npc_index, location_index, thread_index = {}, {}, {}, {}
    for partial in partials:
        for name, role in partial["players"].items():
            key = _entity_key(name)
            if len(role) > len(player_index.get(key, ("", ""))[1]):
                player_index[key] = (name, role)
        for entity in partial["npcs"]:
            _merge_entities(data["npcs"], npc_index, entity)
        for entity in partial["locations"]:
            _merge_entities(data["locations"], location_index, entity)
        for key in ("combat", "loot", "decisions", "quotes"):
            data[key] += [item for item in partial[key] if item not in data[key]]
        for thread in partial["plot_threads"]:
            k = _entity_key(thread["thread"])
            if k in thread_index:
                # Later chunks win: a thread can get resolved after it was opened
                thread_index[k]["status"] = thread["status"]
            else:
                thread_index[k] = thread
                data["plot_threads"].append(thread)
    data["players"] = dict(player_index.values())
    data["summary"] = "\n\n".join(p["summary"] for p in partials if p["summary"])
    return data


def _condense(summaries: list[str], model: str, num_ctx: int) -> list[str]:
    """Fold partial summaries into fewer ones until they fit in a single prompt."""
    max_chars = _char_budget(num_ctx, 1000)
    for _ in range(5):
        if len(summaries) < 2 or sum(map(len, summaries)) <= max_chars:
            break
        groups, current, size = [], [], 0
        for text in summaries:
            if current and size + len(text) > max_chars:
                groups.append(current)
                current, size = [], 0
            current.append(text)
            size += len(text)
        if current:
            groups.append(current)
        if len(groups) > 1 and len(groups[-1]) == 1:
            groups[-2].extend(groups.pop())
        print(f"  Condensing {len(summaries)} partial summaries into {len(groups)}...")
        condensed = []
        for group in groups:
            if len(group) == 1:
                condensed.append(group[0])
                continue
            summary = _paragraphs((_chat_json(CONDENSE_PROMPT, _numbered(group), model, num_ctx) or {}).get("summary"))
            condensed.append(summary or "\n\n".join(group))
        summaries = condensed
    return summaries


def _numbered(texts: list[str]) -> str:
    return "\n\n".join(f"Parte {i}:\n{text}" for i, text in enumerate(texts, start=1))


def _cache_file(output_dir: Path, session_num: int, model: str, num_ctx: int, max_lines: int, transcript: str) -> Path:
    """Per-chunk results live here, so an interrupted run resumes where it stopped."""
    key = hashlib.sha1(f"{model}|{num_ctx}|{max_lines}|{transcript}".encode("utf-8")).hexdigest()[:12]
    return output_dir / ".cache" / f"session_{session_num:03d}_{key}.json"


def _load_cache(cache_file: Path, expected: int) -> list:
    try:
        partials = json.loads(cache_file.read_text(encoding="utf-8"))["partials"]
        if len(partials) == expected:
            return partials
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return [None] * expected


def process_with_llm(transcript: str, model: str, num_ctx: int = 8192, max_lines: int = 100,
                     cache_file: Path | None = None) -> dict:
    chunks = _chunk_transcript(transcript, max_lines, max_chars=_char_budget(num_ctx, 2500))
    total = len(chunks)

    if total == 1:
        print(f"\nSending transcript to {model} for processing...")
        raw = _chat_json(OBSIDIAN_PROMPT, f"Ecco la trascrizione della sessione:\n\n{chunks[0]}", model, num_ctx)
        if raw is None:
            sys.exit("Error: the LLM never returned valid JSON; nothing to build notes from")
        return _normalize_partial(raw)

    print(f"\nTranscript is long ({len(transcript.splitlines())} lines), processing in {total} chunks...")
    partials = _load_cache(cache_file, total) if cache_file else [None] * total
    done = sum(p is not None for p in partials)
    if done:
        print(f"  Resuming: {done}/{total} chunks were already processed in an earlier run")

    for i, chunk in enumerate(chunks):
        if partials[i] is not None:
            continue
        print(f"  Processing chunk {i + 1}/{total}...")
        started = time.time()
        prompt = CHUNK_PROMPT.format(part_num=i + 1, total_parts=total)
        raw = _chat_json(prompt, f"Ecco la parte {i + 1} della trascrizione:\n\n{chunk}", model, num_ctx)
        partials[i] = _normalize_partial(raw) if raw is not None else None
        if partials[i] is None:
            print(f"    Warning: could not parse chunk {i + 1}, skipping")
        else:
            print(f"    done in {time.time() - started:.0f}s")
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"partials": partials}, ensure_ascii=False), encoding="utf-8")

    done = [p for p in partials if p is not None]
    if not done:
        sys.exit("Error: the LLM never returned valid JSON; nothing to build notes from")
    if len(done) < total:
        print(f"  Warning: {total - len(done)} chunk(s) could not be parsed and are missing from the notes")

    # The lists are merged here (nothing gets lost or re-written); only the title
    # and the overall summary need the LLM again
    data = merge_partials(done)
    data["parts"] = [(i + 1, p["summary"]) for i, p in enumerate(partials) if p and p["summary"]]
    if not data["parts"]:
        return data

    print("  Writing title and overall summary...")
    title = _chat_json(TITLE_PROMPT, _numbered(_condense([s for _, s in data["parts"]], model, num_ctx)), model, num_ctx)
    data["title"] = _as_str((title or {}).get("title"))
    # If this call fails the notes keep the partial summaries one after the other
    data["summary"] = _paragraphs((title or {}).get("summary")) or data["summary"]

    return data


FORBIDDEN_CHARS = re.compile(r'[#|^\[\]:"*?<>\\/]')


def _safe_name(name) -> str:
    """Make a title usable both as a file name and as an [[wikilink]] target."""
    name = FORBIDDEN_CHARS.sub("", _as_str(name))
    return " ".join(name.split()).strip(" .")


def _existing_note(folder: Path, name: str) -> Path | None:
    """Note with this title, if one exists that only differs in case or accents."""
    key = _entity_key(name)
    for path in folder.glob("*.md"):
        if _entity_key(path.stem) == key:
            return path
    return None


def _new_notes(path: Path, description: str) -> list[str]:
    """Paragraphs of `description` that the note does not contain yet."""
    text = " ".join(path.read_text(encoding="utf-8").casefold().split())
    return [p for p in description.split("\n\n") if p.strip() and " ".join(p.casefold().split()) not in text]


def _add_reference(path: Path, heading: str, session_title: str, notes: list[str]) -> bool:
    """Add the session under `heading` of an existing note, creating the section if missing."""
    text = path.read_text(encoding="utf-8")
    if f"[[{session_title}]]" in text:
        return False
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    except StopIteration:
        block = ["", heading, f"- [[{session_title}]]"] + [f"  - {note}" for note in notes]
        path.write_text(text.rstrip("\n") + "\n" + "\n".join(block) + "\n", encoding="utf-8")
        return True
    end = start + 1
    while end < len(lines) and not lines[end].startswith("#"):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    lines[end:end] = [f"- [[{session_title}]]"] + [f"  - {note}" for note in notes]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _bullets(items: list[str], empty: str) -> str:
    return "\n".join(f"- {item}" for item in items) or f"- {empty}"


def _parts_callout(parts: list[tuple[int, str]]) -> str:
    """Per-part summaries in a callout that Obsidian shows collapsed."""
    body = []
    for number, summary in parts:
        paragraphs = summary.split("\n\n")
        body.append(f"> **Parte {number}** — {paragraphs[0]}")
        for paragraph in paragraphs[1:]:
            body += [">", f"> {paragraph}"]
        body.append(">")
    return "\n".join(["> [!abstract]- Riassunto dettagliato per parti", ">"] + body).rstrip("> \n")


def _link_targets(folder: Path, entities: list[dict]) -> list[tuple[dict, Path]]:
    """Pair each entity with its note file, reusing notes whose title only differs in case."""
    targets = []
    for entity in entities:
        name = _safe_name(entity["name"])[:120]
        if name:
            targets.append((dict(entity, name=name), _existing_note(folder, name) or folder / f"{name}.md"))
    return targets


def build_obsidian_notes(data: dict, session_num: int, date: str, output_dir: Path, transcript_stem: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = output_dir / "Sessions"
    npcs_dir = output_dir / "NPCs"
    locations_dir = output_dir / "Locations"
    for folder in (sessions_dir, npcs_dir, locations_dir):
        folder.mkdir(exist_ok=True)

    title = _safe_name(data.get("title"))[:100] or "Senza titolo"
    session_title = f"Session {session_num:03d} - {title}"
    existing = sorted(sessions_dir.glob(f"Session {session_num:03d} - *.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    if len(existing) > 1:
        print(f"  Warning: several notes exist for this session, for example {existing[1].name}")
    if existing and existing[0].stem != session_title:
        # Re-running a session keeps the title its note already has, so the links from the other notes stay valid
        print(f"  A note for session {session_num:03d} already exists, keeping its title: {existing[0].stem}"
              f"{'' if title == 'Senza titolo' else ' (delete it first to get a new title)'}")
        session_title = existing[0].stem

    npcs = _link_targets(npcs_dir, data.get("npcs", []))
    locations = _link_targets(locations_dir, data.get("locations", []))
    threads = "\n".join(
        f"- {'🟢' if t['status'] == 'resolved' else '🔴'} {t['thread']}" for t in data.get("plot_threads", [])
    ) or "- Nessuno"
    callout = _parts_callout(data.get("parts", [])) if len(data.get("parts", [])) > 1 else ""

    blocks = [
        f"**Trascrizione completa**: [[{transcript_stem}]]",
        "## Riassunto\n" + (data.get("summary") or "Nessun riassunto disponibile."),
        callout,
        "## Giocatori\n" + _bullets([f"**{name}**: {role}" for name, role in data.get("players", {}).items()], "Non identificati"),
        "## PNG\n" + (", ".join(f"[[{path.stem}]]" for _, path in npcs) or "Nessuno incontrato."),
        "## Luoghi\n" + (", ".join(f"[[{path.stem}]]" for _, path in locations) or "Nessuno visitato."),
        "## Combattimenti\n" + _bullets(data.get("combat", []), "Nessuno"),
        "## Bottino e Ricompense\n" + _bullets(data.get("loot", []), "Nessuno"),
        "## Decisioni Chiave\n" + _bullets(data.get("decisions", []), "Nessuna"),
        "## Fili della Trama\n" + threads,
        "## Citazioni Memorabili\n" + _bullets([f"> {q}" for q in data.get("quotes", [])], "Nessuna"),
    ]
    session_content = f"""---
type: session
session: {session_num}
date: {date}
tags: [daggerheart, session]
---

# {session_title}

""" + "\n\n".join(block for block in blocks if block) + "\n"
    session_file = sessions_dir / f"{session_title}.md"
    session_file.write_text(session_content, encoding="utf-8")
    print(f"  Written: {session_file}")

    for npc, npc_file in npcs:
        if npc_file.exists():
            if _add_reference(npc_file, "## Apparizioni", session_title, _new_notes(npc_file, npc["description"])):
                print(f"  Updated: {npc_file}")
            continue
        npc_content = f"""---
type: npc
disposition: "{npc.get('disposition', 'unknown')}"
first_seen: "[[{session_title}]]"
tags: [daggerheart, npc]
---

# {npc["name"]}

{npc["description"] or "Nessuna descrizione."}

## Apparizioni
- [[{session_title}]]
"""
        npc_file.write_text(npc_content, encoding="utf-8")
        print(f"  Written: {npc_file}")

    for loc, loc_file in locations:
        if loc_file.exists():
            if _add_reference(loc_file, "## Sessioni", session_title, _new_notes(loc_file, loc["description"])):
                print(f"  Updated: {loc_file}")
            continue
        loc_content = f"""---
type: location
first_seen: "[[{session_title}]]"
tags: [daggerheart, location]
---

# {loc["name"]}

{loc["description"] or "Nessuna descrizione."}

## Sessioni
- [[{session_title}]]
"""
        loc_file.write_text(loc_content, encoding="utf-8")
        print(f"  Written: {loc_file}")

    print(f"\nDone! Notes written to {output_dir}")


def _read_transcript_file(path: Path) -> tuple[str, str | None]:
    """Body and date of a transcript note written by this script."""
    text = path.read_text(encoding="utf-8")
    date = None
    if text.startswith("---"):
        front, _, text = text[3:].partition("\n---")
        match = re.search(r"^date:\s*(\S+)", front, flags=re.M)
        if match:
            date = match.group(1)
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    return body.strip("\n"), date


def main():
    # Show progress live even when the output goes to a file or a pipe
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Transcribe RPG audio to Obsidian notes")
    parser.add_argument("audio", nargs="?", help="Path to the audio file")
    parser.add_argument("-s", "--session", type=int, required=True, help="Session number")
    parser.add_argument("-o", "--output", default="./vault", help="Obsidian vault directory (default: ./vault)")
    parser.add_argument("-w", "--whisper-model", default="large-v3", help="Whisper model size (default: large-v3)")
    parser.add_argument("-l", "--llm-model", default="gemma3:12b", help="Ollama model (default: gemma3:12b)")
    parser.add_argument("-d", "--device", default="cuda", choices=["cuda", "cpu"], help="Device for Whisper (default: cuda)")
    parser.add_argument("--language", default="it", help="Audio language (default: it)")
    parser.add_argument("--hf-token", default=None, help="HuggingFace token for speaker diarization (or set HF_TOKEN in .env)")
    parser.add_argument("--num-speakers", type=int, default=None, help="Number of speakers (helps diarization accuracy)")
    parser.add_argument("--transcript-only", action="store_true", help="Only transcribe, skip LLM processing")
    parser.add_argument("--transcript", default=None, help="Reuse a saved transcript file instead of transcribing audio")
    parser.add_argument("--date", default=None, help="Session date, YYYY-MM-DD (default: today)")
    parser.add_argument("--chunk-lines", type=int, default=100, help="Transcript lines per LLM chunk (default: 100)")
    parser.add_argument("--num-ctx", type=int, default=8192, help="Context size for the Ollama model (default: 8192)")
    args = parser.parse_args()

    load_env()
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    if args.date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date):
        parser.error("--date must be YYYY-MM-DD")

    if not args.transcript_only:
        _check_llm(args.llm_model)

    transcript_path = Path(args.transcript) if args.transcript else None
    if transcript_path:
        if not transcript_path.exists():
            sys.exit(f"Error: '{transcript_path}' not found")
        transcript, saved_date = _read_transcript_file(transcript_path)
        if saved_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", saved_date):
            saved_date = None
        date = args.date or saved_date or datetime.now().strftime("%Y-%m-%d")
    else:
        if not args.audio:
            parser.error("the audio file is required unless --transcript is given")
        audio_path = Path(args.audio)
        if not audio_path.exists():
            sys.exit(f"Error: '{audio_path}' not found")
        date = args.date or datetime.now().strftime("%Y-%m-%d")

    output_dir = Path(args.output)
    transcripts_dir = output_dir / "Transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    transcript_stem = f"Session {args.session:03d} - {date}"
    transcript_file = transcripts_dir / f"{transcript_stem}.md"
    transcript_header = (
        f"---\ntype: transcript\nsession: {args.session}\ndate: {date}\n"
        f"tags: [daggerheart, transcript]\n---\n\n# Session {args.session:03d} Transcript\n\n"
    )

    if transcript_path:
        # A transcript saved by an earlier run: only copy it into the vault if it lives elsewhere,
        # so that manual fixes to the vault's own copy are never overwritten
        if transcript_path.resolve() != transcript_file.resolve():
            transcript_file.write_text(transcript_header + transcript + "\n", encoding="utf-8")
            print(f"Transcript copied: {transcript_file}")
        else:
            print(f"Reusing transcript: {transcript_file}")
    else:
        transcript = transcribe_audio(
            str(audio_path), args.whisper_model, args.device, args.language,
            args.llm_model, num_ctx=args.num_ctx, hf_token=hf_token, num_speakers=args.num_speakers,
        )
        transcript_file.write_text(transcript_header + transcript + "\n", encoding="utf-8")
        print(f"\nRaw transcript saved: {transcript_file}")

    if args.transcript_only:
        return

    if transcript_path:
        # A saved transcript may still show SPEAKER_XX labels; a fresh run has already named them
        transcript = relabel_speakers(transcript, args.llm_model, args.num_ctx)

    data = process_with_llm(
        transcript, args.llm_model, num_ctx=args.num_ctx, max_lines=args.chunk_lines,
        cache_file=_cache_file(output_dir, args.session, args.llm_model, args.num_ctx, args.chunk_lines, transcript),
    )
    build_obsidian_notes(data, args.session, date, output_dir, transcript_stem)
    _unload_ollama(args.llm_model)


if __name__ == "__main__":
    main()
