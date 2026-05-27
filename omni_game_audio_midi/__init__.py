import hashlib
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import folder_paths
import mido


NODE_CATEGORY = "Omni-IA/Game Audio/MIDI"


def _ensure_midi_folder():
    try:
        paths = folder_paths.get_folder_paths("midi_files")
        if paths:
            midi_dir = paths[0]
        else:
            raise KeyError
    except Exception:
        midi_dir = os.path.join(folder_paths.models_dir, "midi_files")
        folder_paths.add_model_folder_path("midi_files", midi_dir)

    os.makedirs(midi_dir, exist_ok=True)
    return midi_dir


MIDI_DIR = _ensure_midi_folder()
HF_HOME = os.path.join(folder_paths.models_dir, "huggingface")
os.makedirs(HF_HOME, exist_ok=True)
os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_TOKEN_PATH"] = os.path.join(HF_HOME, "token")
TEXT2MIDI_REPO = Path(__file__).resolve().parent / "vendor" / "Text2midi"
_TEXT2MIDI_CACHE = {}


def _force_local_hf_cache():
    os.makedirs(HF_HOME, exist_ok=True)
    hub_cache = os.path.join(HF_HOME, "hub")
    assets_cache = os.path.join(HF_HOME, "assets")
    transformers_cache = os.path.join(HF_HOME, "transformers")
    datasets_cache = os.path.join(HF_HOME, "datasets")
    os.makedirs(hub_cache, exist_ok=True)
    os.makedirs(assets_cache, exist_ok=True)
    os.makedirs(transformers_cache, exist_ok=True)
    os.makedirs(datasets_cache, exist_ok=True)
    token_path = os.path.join(HF_HOME, "token")
    if os.path.isdir(token_path):
        token_path = os.path.join(HF_HOME, "token.txt")
    if not os.path.exists(token_path):
        try:
            Path(token_path).write_text("", encoding="utf-8")
        except OSError:
            pass

    os.environ["HF_HOME"] = HF_HOME
    os.environ["HF_HUB_CACHE"] = hub_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = hub_cache
    os.environ["HF_ASSETS_CACHE"] = assets_cache
    os.environ["TRANSFORMERS_CACHE"] = transformers_cache
    os.environ["HF_DATASETS_CACHE"] = datasets_cache
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_TOKEN_PATH"] = token_path

    try:
        import huggingface_hub.constants as hf_constants

        hf_constants.HF_HOME = HF_HOME
        hf_constants.HF_HUB_CACHE = hub_cache
        hf_constants.HUGGINGFACE_HUB_CACHE = hub_cache
        hf_constants.HF_ASSETS_CACHE = assets_cache
        hf_constants.HF_TOKEN_PATH = token_path
        hf_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True
    except Exception:
        pass
    try:
        import transformers.utils.hub as transformers_hub

        transformers_hub.TRANSFORMERS_CACHE = transformers_cache
        transformers_hub.HF_MODULES_CACHE = os.path.join(transformers_cache, "modules")
    except Exception:
        pass


def _read_local_hf_token():
    token_path = os.environ.get("HF_TOKEN_PATH") or os.path.join(HF_HOME, "token")
    if token_path and os.path.isfile(token_path):
        token = Path(token_path).read_text(encoding="utf-8", errors="ignore").strip()
        if token:
            return token
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return env_token.strip() if env_token else ""


def _enable_hf_token_for_gated_repos():
    _force_local_hf_cache()
    token = _read_local_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "0"
        try:
            import huggingface_hub.constants as hf_constants

            hf_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = False
        except Exception:
            pass
    return token


_force_local_hf_cache()


NOTE_TO_PC = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}

SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "blues": [0, 3, 5, 6, 7, 10],
    "chromatic": list(range(12)),
}

PROGRESSIONS = {
    "fantasy": [1, 6, 4, 5],
    "adventure": [1, 5, 6, 4],
    "battle": [1, 7, 6, 5],
    "boss": [1, 2, 6, 5],
    "stealth": [1, 2, 1, 7],
    "horror": [1, 6, 2, 7],
    "sci_fi": [1, 4, 7, 5],
    "menu": [1, 4, 1, 5],
    "victory": [1, 4, 5, 1],
    "game_over": [6, 4, 2, 1],
    "ambient": [1, 5, 4, 1],
    "chiptune": [1, 6, 4, 5],
}

PROGRAMS = {
    "piano": 0,
    "electric_piano": 4,
    "harp": 46,
    "strings": 48,
    "choir": 52,
    "brass": 61,
    "lead": 80,
    "pad": 88,
    "bass": 38,
    "synth_bass": 39,
    "pluck": 45,
    "bell": 14,
    "flute": 73,
}


@dataclass
class StyleProfile:
    progression: str
    melody_program: str
    harmony_program: str
    bass_program: str
    drum_density: float
    syncopation: float
    octave: int


def _sanitize_filename(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value.strip("._") or "omni_midi"


def _stable_seed(seed, *parts):
    text = "|".join(str(part).strip().lower() for part in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return (int(seed) ^ int.from_bytes(digest, "big")) & 0xFFFFFFFFFFFFFFFF


def _pick_style(prompt, asset_type):
    text = f"{prompt} {asset_type}".lower()
    melody_program = "flute" if any(x in text for x in ["flute", "flauta", "woodwind", "whistle"]) else None
    if any(x in text for x in ["mario", "platformer", "arcade"]):
        return StyleProfile("chiptune", melody_program or "lead", "pluck", "synth_bass", 0.8, 0.5, 5)
    if any(x in text for x in ["zelda", "festival", "village", "town", "minigame", "playful"]):
        return StyleProfile("menu", melody_program or "flute", "strings", "bass", 0.45, 0.35, 5)
    if any(x in text for x in ["boss", "battle", "combat", "dark", "intense"]):
        return StyleProfile("boss" if "boss" in text else "battle", melody_program or "lead", "brass", "synth_bass", 0.95, 0.6, 5)
    if any(x in text for x in ["stealth", "sneak", "spy"]):
        return StyleProfile("stealth", melody_program or "pluck", "pad", "bass", 0.25, 0.7, 4)
    if any(x in text for x in ["horror", "dungeon", "scary", "terror"]):
        return StyleProfile("horror", melody_program or "bell", "pad", "bass", 0.35, 0.5, 5)
    if any(x in text for x in ["sci", "space", "cyber", "server", "futur"]):
        return StyleProfile("sci_fi", melody_program or "lead", "pad", "synth_bass", 0.45, 0.65, 5)
    if any(x in text for x in ["victory", "fanfare", "level up", "stinger"]):
        return StyleProfile("victory", melody_program or "brass", "strings", "bass", 0.7, 0.25, 5)
    if any(x in text for x in ["game over", "defeat", "sad"]):
        return StyleProfile("game_over", melody_program or "piano", "strings", "bass", 0.1, 0.15, 4)
    if any(x in text for x in ["8-bit", "chiptune", "retro", "nes"]):
        return StyleProfile("chiptune", melody_program or "lead", "pluck", "synth_bass", 0.85, 0.45, 5)
    if any(x in text for x in ["ambient", "atmos", "exploration", "calm"]):
        return StyleProfile("ambient", melody_program or "harp", "pad", "bass", 0.2, 0.2, 5)
    if any(x in text for x in ["menu", "title"]):
        return StyleProfile("menu", melody_program or "harp", "strings", "bass", 0.25, 0.25, 5)
    return StyleProfile("adventure", melody_program or "harp", "strings", "bass", 0.45, 0.35, 5)


def _root_pc(key):
    key = key.strip().upper().replace(" MINOR", "").replace(" MAJOR", "")
    return NOTE_TO_PC.get(key, 0)


def _scale_notes(root, scale_name, octave):
    scale = SCALES.get(scale_name, SCALES["minor"])
    return [12 * octave + root + interval for interval in scale]


def _triad(root, scale_name, degree, octave):
    scale = SCALES.get(scale_name, SCALES["minor"])
    index = (degree - 1) % len(scale)
    root_note = 12 * octave + root + scale[index]
    third = 12 * octave + root + scale[(index + 2) % len(scale)]
    fifth = 12 * octave + root + scale[(index + 4) % len(scale)]
    if third < root_note:
        third += 12
    if fifth < third:
        fifth += 12
    return [root_note, third, fifth]


def _add_note(track, channel, note, velocity, start_tick, length_ticks, events):
    events.append((start_tick, mido.Message("note_on", channel=channel, note=max(0, min(127, note)), velocity=velocity, time=0)))
    events.append((start_tick + length_ticks, mido.Message("note_off", channel=channel, note=max(0, min(127, note)), velocity=0, time=0)))


def _flush_events(track, events):
    events.sort(key=lambda item: (item[0], 0 if item[1].type == "note_off" else 1))
    last_tick = 0
    for tick, msg in events:
        msg = msg.copy(time=max(0, tick - last_tick))
        track.append(msg)
        last_tick = tick


def _closest_scale_note(note, scale_pool):
    return min(scale_pool, key=lambda candidate: abs(candidate - note))


def _scale_index_note(root, scale_name, octave, index):
    scale = SCALES.get(scale_name, SCALES["minor"])
    degree = index % len(scale)
    octave_shift = index // len(scale)
    return 12 * (octave + octave_shift) + root + scale[degree]


def _prompt_flags(prompt):
    text = prompt.lower()
    return {
        "playful": any(x in text for x in ["playful", "festival", "minigame", "bouncy", "happy", "bright", "jolly"]),
        "dark": any(x in text for x in ["dark", "evil", "combat", "battle", "boss", "tense", "danger"]),
        "stealth": any(x in text for x in ["stealth", "sneak", "spy", "infiltration", "nervous"]),
        "sad": any(x in text for x in ["sad", "defeat", "lonely", "melancholy", "tragic", "game over"]),
        "heroic": any(x in text for x in ["heroic", "fanfare", "victory", "epic", "triumph"]),
        "ambient": any(x in text for x in ["ambient", "calm", "soft", "gentle", "dream", "peaceful"]),
        "arpeggio": any(x in text for x in ["arpeggio", "arpeggiated", "broken chord", "harp"]),
        "staccato": any(x in text for x in ["staccato", "short", "pluck", "xylophone", "piccolo", "banjo"]),
        "legato": any(x in text for x in ["legato", "long", "flowing", "lyrical", "singing"]),
        "rising": any(x in text for x in ["rising", "ascending", "uplift", "build"]),
        "falling": any(x in text for x in ["falling", "descending", "downward"]),
    }


def _prompt_contour(prompt, style, asset_type):
    prompt_rng = random.Random(_stable_seed(0, prompt, style.progression, asset_type, "motif"))
    flags = _prompt_flags(prompt)

    if flags["arpeggio"]:
        contour = [0, 2, 4, 7, 5, 4, 2, 1]
    elif flags["playful"]:
        contour = [0, 3, 1, 4, 2, 5, 3, 1]
    elif flags["heroic"]:
        contour = [0, 2, 4, 7, 6, 4, 5, 7]
    elif flags["sad"]:
        contour = [5, 4, 2, 1, 0, -1, 1, 0]
    elif flags["stealth"]:
        contour = [2, 1, 2, 3, 1, 0, 2, 1]
    elif flags["dark"]:
        contour = [0, 3, 5, 4, 2, 1, 3, 0]
    elif flags["ambient"]:
        contour = [0, 1, 2, 4, 2, 1, 3, 2]
    else:
        contour = [prompt_rng.randint(0, 3)]
        interval_pool = [-2, -1, 1, 2, 3, 4]
        for _ in range(7):
            contour.append(max(-2, min(8, contour[-1] + prompt_rng.choice(interval_pool))))

    if flags["rising"]:
        contour = sorted(contour[:6]) + contour[6:]
    elif flags["falling"]:
        contour = sorted(contour[:6], reverse=True) + contour[6:]

    # Add prompt-specific identity without destroying the musical archetype.
    for i in range(1, len(contour) - 1):
        if prompt_rng.random() < 0.55:
            contour[i] += prompt_rng.choice([-2, -1, 1, 2])
    contour[0] = prompt_rng.choice([0, 0, 1, 2])
    contour[-1] = prompt_rng.choice([0, 1, 2, 4])
    return [max(-3, min(9, step)) for step in contour]


def _prompt_rhythm(prompt, style):
    prompt_rng = random.Random(_stable_seed(0, prompt, style.progression, "rhythm"))
    flags = _prompt_flags(prompt)
    if flags["staccato"] or flags["playful"]:
        pool = [1, 1, 1, 2]
    elif flags["legato"] or flags["ambient"] or flags["sad"]:
        pool = [2, 2, 3, 4]
    elif flags["dark"] or flags["stealth"]:
        pool = [1, 2, 1, 3]
    else:
        pool = [1, 1, 2, 2]
    return [prompt_rng.choice(pool) for _ in range(8)]


def _make_motif(rng, root, scale, octave, style, asset_type, prompt="", external_motif=None):
    if external_motif:
        motif = []
        for note, dur_steps in external_motif[:8]:
            scale_pool = _scale_notes(root, scale, octave) + _scale_notes(root, scale, octave + 1)
            motif.append((_closest_scale_note(note, scale_pool), max(1, min(4, dur_steps))))
        if len(motif) >= 4:
            return motif

    contour_by_style = {
        "battle": [0, 2, 4, 3, 5, 4, 2, 1],
        "boss": [0, 3, 5, 4, 6, 5, 3, 1],
        "stealth": [2, 1, 2, 4, 3, 1, 0, 1],
        "horror": [4, 3, 1, 2, 0, -1, 1, 0],
        "sci_fi": [0, 4, 3, 6, 5, 3, 4, 1],
        "victory": [0, 2, 4, 7, 6, 4, 5, 7],
        "game_over": [5, 4, 2, 1, 0, -1, 1, 0],
        "ambient": [0, 1, 2, 4, 2, 1, 3, 2],
        "menu": [0, 2, 4, 2, 5, 4, 2, 1],
        "chiptune": [0, 4, 2, 7, 5, 4, 2, 0],
        "adventure": [0, 2, 4, 5, 4, 2, 3, 1],
    }
    contour = contour_by_style.get(style.progression, contour_by_style["adventure"])
    if asset_type in ("Stinger", "UI Motif"):
        contour = contour[:4]
    else:
        prompt_contour = _prompt_contour(prompt, style, asset_type) if prompt else contour
        contour = [
            round((style_step * 0.35) + (prompt_step * 0.65)) + rng.choice([-1, 0, 0, 1])
            for style_step, prompt_step in zip(contour, prompt_contour)
        ]
        if rng.random() < 0.35:
            contour[2:6] = reversed(contour[2:6])
    rhythm = _prompt_rhythm(prompt, style) if prompt else None
    motif = []
    for i, step in enumerate(contour):
        jitter = rng.choice([-1, 0, 0, 1]) if i not in (0, len(contour) - 1) else 0
        note = _scale_index_note(root, scale, octave, step + jitter)
        dur = rhythm[i % len(rhythm)] if rhythm else rng.choice([1, 1, 2])
        if style.progression in ("ambient", "game_over"):
            dur = max(2, dur)
        motif.append((note, dur))
    return motif


def _extract_motif_from_midi(midi, root, scale, octave):
    absolute_notes = []
    for track in midi.tracks:
        tick = 0
        active = {}
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and msg.channel != 9:
                active.setdefault(msg.note, tick)
            elif msg.type in ("note_off", "note_on") and getattr(msg, "note", None) in active:
                start = active.pop(msg.note)
                if 36 <= msg.note <= 96:
                    absolute_notes.append((start, msg.note, max(1, tick - start)))
    if len(absolute_notes) < 4:
        return None

    absolute_notes.sort(key=lambda item: item[0])
    scale_pool = _scale_notes(root, scale, octave) + _scale_notes(root, scale, octave + 1)
    motif = []
    for _, note, length in absolute_notes[:12]:
        snapped = _closest_scale_note(note, scale_pool)
        dur_steps = max(1, min(4, round(length / 240)))
        if not motif or motif[-1][0] != snapped:
            motif.append((snapped, dur_steps))
        if len(motif) >= 8:
            break
    return motif if len(motif) >= 4 else None


def _midi_quality_score(midi):
    notes = []
    channels = set()
    for track in midi.tracks:
        for msg in track:
            if msg.type == "note_on" and msg.velocity > 0:
                notes.append(msg.note)
                channels.add(getattr(msg, "channel", 0))
    if not notes:
        return 0.0
    pitch_variety = min(1.0, len(set(notes)) / 18.0)
    register_span = min(1.0, (max(notes) - min(notes)) / 36.0)
    density = min(1.0, len(notes) / 160.0)
    channel_score = min(1.0, len(channels) / 4.0)
    return pitch_variety * 0.35 + register_span * 0.2 + density * 0.25 + channel_score * 0.2


def _extract_note_list(prompt, label):
    pattern = rf"{re.escape(label)}[^\n]*:\s*\[([^\]]+)\]"
    match = re.search(pattern, prompt, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    return [int(value) for value in re.findall(r"-?\d+", match.group(1))]


def _extract_program(prompt, label, default_program):
    line_match = re.search(rf"{re.escape(label)}[^\n]*", prompt, flags=re.IGNORECASE)
    if not line_match:
        return default_program
    pc_match = re.search(r"PC\s*:\s*(\d+)", line_match.group(0), flags=re.IGNORECASE)
    if not pc_match:
        return default_program
    # Prompts usually use General MIDI's 1-based program numbers; mido uses 0-based.
    return max(0, min(127, int(pc_match.group(1)) - 1))


def _extract_channel(prompt, label, default_channel):
    line_match = re.search(rf"{re.escape(label)}[^\n]*", prompt, flags=re.IGNORECASE)
    if not line_match:
        return default_channel
    ch_match = re.search(r"CH\s*:\s*(\d+)", line_match.group(0), flags=re.IGNORECASE)
    if not ch_match:
        return default_channel
    return max(0, min(15, int(ch_match.group(1)) - 1))


def _extract_prompt_bpm(prompt, fallback_bpm):
    match = re.search(r"\b(\d{2,3})\s*BPM\b", prompt, flags=re.IGNORECASE)
    if not match:
        return fallback_bpm
    return max(20, min(300, int(match.group(1))))


def _extract_prompt_signature(prompt, fallback_beats):
    match = re.search(r"\b(\d{1,2})\s*/\s*(\d{1,2})\b", prompt)
    if not match:
        return fallback_beats
    return max(1, min(16, int(match.group(1))))


def _extract_prompt_key_scale(prompt, fallback_key, fallback_scale):
    match = re.search(r"\b([A-G](?:#|b|B)?)\s+(major|minor)\b", prompt, flags=re.IGNORECASE)
    if not match:
        return fallback_key, fallback_scale
    key = match.group(1).replace("b", "B").upper()
    scale = match.group(2).lower()
    return key if key in NOTE_TO_PC else fallback_key, scale


def _parse_prompt_midi_spec(prompt):
    specs = [
        ("lead_melody", "Lead Melody", 0, PROGRAMS["lead"], 96),
        ("bass_line", "Bass Line", 1, 34, 90),
        ("guitar_chords", "Guitar Chords", 2, 24, 75),
        ("accordion", "Accordion", 3, 21, 85),
        ("maracas_shaker", "Maracas Shaker", 9, 0, 82),
        ("conga_drums", "Conga Drums", 9, 0, 92),
        ("kick_snare", "Kick Snare", 9, 0, 96),
    ]
    tracks = []
    for label, track_name, default_channel, default_program, default_velocity in specs:
        notes = _extract_note_list(prompt, label)
        if not notes:
            continue
        tracks.append({
            "label": label,
            "name": track_name,
            "notes": [max(0, min(127, note)) for note in notes],
            "channel": _extract_channel(prompt, label, default_channel),
            "program": _extract_program(prompt, label, default_program),
            "velocity": default_velocity,
        })
    return tracks


def _compose_prompt_spec_midi(prompt, asset_type, key, scale, bpm, bars, beats_per_bar, seed, filename_prefix, save_file=True):
    tracks_spec = _parse_prompt_midi_spec(prompt)
    if not tracks_spec:
        return None

    key, scale = _extract_prompt_key_scale(prompt, key, scale)
    bpm = _extract_prompt_bpm(prompt, bpm)
    beats_per_bar = _extract_prompt_signature(prompt, beats_per_bar)

    ticks_per_beat = 480
    step_ticks = ticks_per_beat // 2
    # In explicit MIDI spec mode the prompt is the score. Do not repeat,
    # fill, transpose, quantize-to-scale, or "improve" the written notes.
    max_steps = max(len(track["notes"]) for track in tracks_spec)
    total_steps = max(1, max_steps)
    total_ticks = total_steps * step_ticks
    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)

    meta = mido.MidiTrack()
    midi.tracks.append(meta)
    meta.append(mido.MetaMessage("track_name", name="Omni Explicit MIDI Spec", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=4, time=0))
    meta.append(mido.MetaMessage("key_signature", key=f"{key}{'m' if scale == 'minor' else ''}", time=0))

    for spec in tracks_spec:
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=spec["name"], time=0))
        if spec["channel"] != 9:
            track.append(mido.Message("program_change", channel=spec["channel"], program=spec["program"], time=0))

        events = []
        notes = spec["notes"]
        if not notes:
            continue
        for step, note in enumerate(notes):
            start = step * step_ticks
            length = int(step_ticks * (0.82 if spec["channel"] == 9 else 0.92))
            velocity = spec["velocity"]
            if spec["label"] == "lead_melody":
                velocity = 95 + (step % 8) * 3
            elif spec["channel"] == 9:
                velocity = 80 + (step % 4) * 8
            _add_note(track, spec["channel"], note, min(120, velocity), start, length, events)
        _flush_events(track, events)
        used = sum(getattr(msg, "time", 0) for msg in track)
        track.append(mido.MetaMessage("end_of_track", time=max(0, total_ticks - used)))

    used = sum(getattr(msg, "time", 0) for msg in meta)
    meta.append(mido.MetaMessage("end_of_track", time=max(0, total_ticks - used)))

    safe_prefix = _sanitize_filename(filename_prefix)
    prompt_tag = hashlib.blake2b(prompt.encode("utf-8"), digest_size=3).hexdigest()
    filename = f"{safe_prefix}_{asset_type.lower().replace(' ', '_')}_{key}_{scale}_{seed}_{prompt_tag}_explicit_spec.mid"
    output_path = os.path.join(MIDI_DIR, filename)
    if save_file:
        midi.save(output_path)
    else:
        output_path = ""
    summary = (
        f"Explicit MIDI spec saved {filename}; bpm={bpm}; key={key}; scale={scale}; "
        f"written_steps={total_steps}; step=eighth_notes; exact_note_lists=true; "
        f"tracks={','.join(track['label'] for track in tracks_spec)}"
    )
    return midi, output_path, summary


def _compose_hybrid_prompt_midi(prompt, asset_type, key, scale, bpm, bars, beats_per_bar, seed, filename_prefix, save_file=True):
    tracks_spec = _parse_prompt_midi_spec(prompt)
    if not tracks_spec:
        return None

    key, scale = _extract_prompt_key_scale(prompt, key, scale)
    bpm = _extract_prompt_bpm(prompt, bpm)
    beats_per_bar = _extract_prompt_signature(prompt, beats_per_bar)
    rng = random.Random(_stable_seed(seed, prompt, "hybrid-midi-spec"))

    ticks_per_beat = 480
    step_ticks = ticks_per_beat // 2
    written_steps = max(len(track["notes"]) for track in tracks_spec)
    requested_steps = max(1, bars * beats_per_bar * 2)
    total_steps = max(written_steps, requested_steps)
    total_ticks = total_steps * step_ticks

    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    meta = mido.MidiTrack()
    midi.tracks.append(meta)
    meta.append(mido.MetaMessage("track_name", name="Omni Hybrid MIDI Spec", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=4, time=0))
    meta.append(mido.MetaMessage("key_signature", key=f"{key}{'m' if scale == 'minor' else ''}", time=0))

    labels = {track["label"] for track in tracks_spec}
    root = _root_pc(key)
    progression = [1, 5, 6, 4]
    if any(word in prompt.lower() for word in ["tropical", "dance", "latin", "lambada", "kaoma"]):
        progression = [1, 4, 5, 1]
    elif any(word in prompt.lower() for word in ["dark", "battle", "boss"]):
        progression = [1, 7, 6, 5]
    elif any(word in prompt.lower() for word in ["victory", "fanfare", "heroic", "epic"]):
        progression = [1, 4, 5, 1]

    def add_track_from_spec(spec):
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=spec["name"], time=0))
        if spec["channel"] != 9:
            track.append(mido.Message("program_change", channel=spec["channel"], program=spec["program"], time=0))
        events = []
        notes = spec["notes"]
        for step in range(total_steps):
            note = notes[step % len(notes)]
            start = step * step_ticks
            is_written = step < len(notes)
            length = int(step_ticks * (0.84 if spec["channel"] == 9 else 0.93))
            velocity = spec["velocity"]
            if spec["label"] == "lead_melody":
                velocity = 96 + (step % 8) * 3
            elif spec["channel"] == 9:
                velocity = 82 + (step % 4) * 7
            if not is_written:
                velocity = max(60, velocity - 10)
            _add_note(track, spec["channel"], note, min(122, velocity), start, length, events)
        _flush_events(track, events)
        used = sum(getattr(msg, "time", 0) for msg in track)
        track.append(mido.MetaMessage("end_of_track", time=max(0, total_ticks - used)))

    for spec in tracks_spec:
        add_track_from_spec(spec)

    bar_ticks = beats_per_bar * ticks_per_beat
    harmony_events = []
    pad = mido.MidiTrack()
    midi.tracks.append(pad)
    pad.append(mido.MetaMessage("track_name", name="Hybrid Epic Pads", time=0))
    pad.append(mido.Message("program_change", channel=4, program=48, time=0))

    brass_events = []
    brass = mido.MidiTrack()
    midi.tracks.append(brass)
    brass.append(mido.MetaMessage("track_name", name="Hybrid Brass Accents", time=0))
    brass.append(mido.Message("program_change", channel=5, program=61, time=0))

    counter_events = []
    counter = mido.MidiTrack()
    midi.tracks.append(counter)
    counter.append(mido.MetaMessage("track_name", name="Hybrid Counter Melody", time=0))
    counter.append(mido.Message("program_change", channel=6, program=73, time=0))

    low_events = []
    low = None
    if "bass_line" not in labels:
        low = mido.MidiTrack()
        midi.tracks.append(low)
        low.append(mido.MetaMessage("track_name", name="Hybrid Bass Support", time=0))
        low.append(mido.Message("program_change", channel=7, program=34, time=0))

    drum_events = []
    drums = None
    if not any(label in labels for label in ("kick_snare", "conga_drums", "maracas_shaker")):
        drums = mido.MidiTrack()
        midi.tracks.append(drums)
        drums.append(mido.MetaMessage("track_name", name="Hybrid Epic Percussion", time=0))

    lead_notes = next((track["notes"] for track in tracks_spec if track["label"] == "lead_melody"), [])
    scale_pool = _scale_notes(root, scale, 5) + _scale_notes(root, scale, 6)

    for bar in range(max(1, (total_steps + beats_per_bar * 2 - 1) // (beats_per_bar * 2))):
        bar_start = bar * bar_ticks
        degree = progression[bar % len(progression)]
        chord = _triad(root, scale, degree, 4)
        for note in chord:
            _add_note(pad, 4, note, 54 + (8 if bar % 8 >= 4 else 0), bar_start, max(120, bar_ticks - 18), harmony_events)
        if bar % 4 in (0, 3):
            for note in chord:
                _add_note(brass, 5, note + 12, 76, bar_start, ticks_per_beat, brass_events)
        if low is not None:
            bass_root = chord[0] - 24
            for beat, interval in enumerate([0, 0, 7, 12][:beats_per_bar]):
                _add_note(low, 7, bass_root + interval, 78 if beat == 0 else 64, bar_start + beat * ticks_per_beat, int(ticks_per_beat * 0.82), low_events)
        if drums is not None:
            for beat in range(beats_per_bar):
                beat_tick = bar_start + beat * ticks_per_beat
                _add_note(drums, 9, 36, 92, beat_tick, 48, drum_events)
                if beat in (1, 3):
                    _add_note(drums, 9, 38, 88, beat_tick, 48, drum_events)
                _add_note(drums, 9, 42, 62, beat_tick + step_ticks, 36, drum_events)

    if lead_notes:
        for step in range(1, total_steps, 4):
            source = lead_notes[step % len(lead_notes)]
            counter_note = _closest_scale_note(source + rng.choice([-12, -7, 7, 12]), scale_pool)
            _add_note(counter, 6, counter_note, 58, step * step_ticks + step_ticks, int(step_ticks * 0.8), counter_events)

    _flush_events(pad, harmony_events)
    _flush_events(brass, brass_events)
    _flush_events(counter, counter_events)
    if low is not None:
        _flush_events(low, low_events)
    if drums is not None:
        _flush_events(drums, drum_events)

    for track in midi.tracks:
        used = sum(getattr(msg, "time", 0) for msg in track)
        if not track or track[-1].type != "end_of_track":
            track.append(mido.MetaMessage("end_of_track", time=max(0, total_ticks - used)))

    safe_prefix = _sanitize_filename(filename_prefix)
    prompt_tag = hashlib.blake2b(prompt.encode("utf-8"), digest_size=3).hexdigest()
    filename = f"{safe_prefix}_{asset_type.lower().replace(' ', '_')}_{key}_{scale}_{seed}_{prompt_tag}_hybrid.mid"
    output_path = os.path.join(MIDI_DIR, filename)
    if save_file:
        midi.save(output_path)
    else:
        output_path = ""
    summary = (
        f"Hybrid MIDI spec saved {filename}; bpm={bpm}; key={key}; scale={scale}; "
        f"bars={bars}; written_steps={written_steps}; total_steps={total_steps}; "
        f"source_tracks={','.join(track['label'] for track in tracks_spec)}; "
        "source_note_lists=preserved_and_looped; added_layers=pads,brass,counter,bass/percussion-if-missing"
    )
    return midi, output_path, summary


def _compose_game_midi_v2(prompt, asset_type, key, scale, bpm, bars, beats_per_bar, seed, filename_prefix, external_motif=None, save_file=True):
    composition_seed = _stable_seed(seed, prompt, asset_type, key, scale, bpm, bars, beats_per_bar)
    rng = random.Random(composition_seed)
    ticks_per_beat = 480
    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    root = _root_pc(key)
    style = _pick_style(prompt, asset_type)
    progression = PROGRESSIONS[style.progression]
    if bars >= 16 and style.progression in ("adventure", "menu", "ambient"):
        progression = progression + [6, 2, 5, 1]

    total_ticks = bars * beats_per_bar * ticks_per_beat
    bar_ticks = beats_per_bar * ticks_per_beat
    eighth = ticks_per_beat // 2
    sixteenth = ticks_per_beat // 4
    motif = _make_motif(rng, root, scale, style.octave, style, asset_type, prompt, external_motif)

    meta = mido.MidiTrack()
    harmony = mido.MidiTrack()
    bass = mido.MidiTrack()
    melody = mido.MidiTrack()
    counter = mido.MidiTrack()
    drums = mido.MidiTrack()
    midi.tracks.extend([meta, harmony, bass, melody, counter, drums])

    meta.append(mido.MetaMessage("track_name", name="Omni Game Composer v2", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=4, time=0))
    meta.append(mido.MetaMessage("key_signature", key=f"{key}{'m' if 'minor' in scale else ''}", time=0))
    harmony.append(mido.MetaMessage("track_name", name="Chord Pads", time=0))
    bass.append(mido.MetaMessage("track_name", name="Game Bass", time=0))
    melody.append(mido.MetaMessage("track_name", name="Lead Motif", time=0))
    counter.append(mido.MetaMessage("track_name", name="Counter Melody", time=0))
    drums.append(mido.MetaMessage("track_name", name="Percussion", time=0))
    harmony.append(mido.Message("program_change", channel=1, program=PROGRAMS[style.harmony_program], time=0))
    bass.append(mido.Message("program_change", channel=2, program=PROGRAMS[style.bass_program], time=0))
    melody.append(mido.Message("program_change", channel=0, program=PROGRAMS[style.melody_program], time=0))
    counter.append(mido.Message("program_change", channel=3, program=PROGRAMS["bell" if style.progression in ("menu", "ambient") else "electric_piano"], time=0))

    harmony_events = []
    bass_events = []
    melody_events = []
    counter_events = []
    drum_events = []

    for bar in range(bars):
        bar_start = bar * bar_ticks
        section = (bar // 4) % 4
        degree = progression[bar % len(progression)]
        chord = _triad(root, scale, degree, 4)
        chord_velocity = 55 + (8 if section in (1, 3) else 0)
        chord_len = bar_ticks if style.progression not in ("battle", "boss", "chiptune") else ticks_per_beat * 2
        for note in chord:
            _add_note(harmony, 1, note, chord_velocity, bar_start, chord_len - 12, harmony_events)
        if style.progression in ("battle", "boss", "chiptune"):
            for note in chord:
                _add_note(harmony, 1, note + 12, chord_velocity - 8, bar_start + 2 * ticks_per_beat, chord_len - 12, harmony_events)

        bass_root = chord[0] - 24
        bass_pattern = [0, 7, 12, 7] if style.progression in ("battle", "boss", "chiptune") else [0, 0, 7, 12]
        for beat, interval in enumerate(bass_pattern[:beats_per_bar]):
            vel = 82 if beat == 0 else 66
            length = ticks_per_beat if beat == 0 else eighth + sixteenth
            _add_note(bass, 2, bass_root + interval, vel, bar_start + beat * ticks_per_beat, length, bass_events)

        phrase_variant = section
        motif_start = bar_start
        if bar % 4 == 3:
            phrase = motif[-4:] + motif[:2]
        elif phrase_variant == 1:
            phrase = [(note + (12 if i % 3 == 0 else 0), dur) for i, (note, dur) in enumerate(motif)]
        elif phrase_variant == 2:
            phrase = list(reversed(motif[:4])) + motif[4:]
        else:
            phrase = motif

        t = motif_start
        for i, (note, dur_steps) in enumerate(phrase):
            if t >= bar_start + bar_ticks:
                break
            chord_tones = chord + [n + 12 for n in chord]
            if i in (0, len(phrase) - 1) or bar % 4 == 3:
                note = _closest_scale_note(note, chord_tones)
            length = min(max(eighth, dur_steps * eighth), bar_start + bar_ticks - t)
            accent = 12 if i in (0, 4) else 0
            _add_note(melody, 0, note, 78 + accent + rng.randint(-5, 7), t, max(90, length - 24), melody_events)
            if section in (1, 3) and i % 3 == 1:
                _add_note(counter, 3, note - 12, 52, t + eighth, max(90, length - 36), counter_events)
            t += length

        if style.drum_density > 0:
            for beat in range(beats_per_bar):
                beat_tick = bar_start + beat * ticks_per_beat
                if beat in (0, 2) or style.drum_density > 0.8:
                    _add_note(drums, 9, 36, 92, beat_tick, 48, drum_events)
                if beat in (1, 3) and beats_per_bar >= 4:
                    _add_note(drums, 9, 38, 82, beat_tick, 48, drum_events)
                hat_hits = [beat_tick, beat_tick + eighth] if style.syncopation > 0.45 else [beat_tick]
                for hit in hat_hits:
                    if rng.random() < style.drum_density:
                        _add_note(drums, 9, 42, 45 + rng.randint(0, 16), hit, 36, drum_events)
                if bar % 4 == 3 and beat == beats_per_bar - 1 and style.drum_density > 0.5:
                    _add_note(drums, 9, 49, 70, beat_tick + eighth, 80, drum_events)

    _flush_events(harmony, harmony_events)
    _flush_events(bass, bass_events)
    _flush_events(melody, melody_events)
    _flush_events(counter, counter_events)
    _flush_events(drums, drum_events)
    for track in midi.tracks:
        used = sum(getattr(msg, "time", 0) for msg in track)
        track.append(mido.MetaMessage("end_of_track", time=max(0, total_ticks - used)))

    safe_prefix = _sanitize_filename(filename_prefix)
    prompt_tag = hashlib.blake2b(prompt.encode("utf-8"), digest_size=3).hexdigest()
    filename = f"{safe_prefix}_{asset_type.lower().replace(' ', '_')}_{key}_{scale}_{seed}_{prompt_tag}_composer_v2.mid"
    output_path = os.path.join(MIDI_DIR, filename)
    if save_file:
        midi.save(output_path)
    else:
        output_path = ""
    summary = (
        f"Game Composer v2 saved {filename}; bpm={bpm}; key={key}; scale={scale}; bars={bars}; "
        f"style={style.progression}; composition_seed={composition_seed}; "
        f"form=motif A/B variations; tracks=chords,bass,lead,counter,drums"
    )
    return midi, output_path, summary


class OmniPromptToMIDI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "loopable fantasy RPG menu theme, warm harp, soft strings, memorable melody",
                    "multiline": True,
                }),
                "asset_type": ([
                    "BGM",
                    "Adaptive Layer",
                    "Menu",
                    "Battle",
                    "Boss",
                    "Stinger",
                    "Ambient",
                    "UI Motif",
                    "Game Over",
                    "Victory",
                ], {"default": "BGM"}),
                "key": (list(NOTE_TO_PC.keys()), {"default": "G"}),
                "scale": (list(SCALES.keys()), {"default": "major"}),
                "bpm": ("INT", {"default": 100, "min": 40, "max": 240, "step": 1}),
                "bars": ("INT", {"default": 8, "min": 1, "max": 10000, "step": 1}),
                "beats_per_bar": ("INT", {"default": 4, "min": 2, "max": 7, "step": 1}),
                "complexity": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "humanize": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
                "seed": ("INT", {"default": 123456, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "filename_prefix": ("STRING", {"default": "game_audio_midi"}),
            }
        }

    RETURN_TYPES = ("MIDI", "STRING", "STRING")
    RETURN_NAMES = ("midi", "midi_path", "summary")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def generate(self, prompt, asset_type, key, scale, bpm, bars, beats_per_bar, complexity, humanize, seed, filename_prefix):
        rng = random.Random(seed)
        ticks_per_beat = 480
        midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
        root = _root_pc(key)
        style = _pick_style(prompt, asset_type)
        progression = PROGRESSIONS[style.progression]
        total_ticks = bars * beats_per_bar * ticks_per_beat

        meta = mido.MidiTrack()
        midi.tracks.append(meta)
        meta.append(mido.MetaMessage("track_name", name="Omni Game Audio MIDI", time=0))
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
        meta.append(mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=4, time=0))
        meta.append(mido.MetaMessage("key_signature", key=f"{key}{'m' if 'minor' in scale else ''}", time=0))

        harmony = mido.MidiTrack()
        bass = mido.MidiTrack()
        melody = mido.MidiTrack()
        drums = mido.MidiTrack()
        midi.tracks.extend([harmony, bass, melody, drums])

        harmony.append(mido.MetaMessage("track_name", name="Harmony", time=0))
        bass.append(mido.MetaMessage("track_name", name="Bass", time=0))
        melody.append(mido.MetaMessage("track_name", name="Melody", time=0))
        drums.append(mido.MetaMessage("track_name", name="Drums", time=0))
        harmony.append(mido.Message("program_change", channel=1, program=PROGRAMS[style.harmony_program], time=0))
        bass.append(mido.Message("program_change", channel=2, program=PROGRAMS[style.bass_program], time=0))
        melody.append(mido.Message("program_change", channel=0, program=PROGRAMS[style.melody_program], time=0))

        harmony_events = []
        bass_events = []
        melody_events = []
        drum_events = []

        bar_ticks = beats_per_bar * ticks_per_beat
        eighth = ticks_per_beat // 2
        sixteenth = ticks_per_beat // 4
        scale_pool = _scale_notes(root, scale, style.octave)

        for bar in range(bars):
            bar_start = bar * bar_ticks
            degree = progression[bar % len(progression)]
            chord = _triad(root, scale, degree, 4)
            chord_len = bar_ticks
            chord_velocity = int(58 + complexity * 28)
            for note in chord:
                offset = int(rng.uniform(-humanize, humanize) * ticks_per_beat)
                _add_note(harmony, 1, note, chord_velocity, max(0, bar_start + offset), chord_len - 12, harmony_events)

            bass_root = chord[0] - 24
            _add_note(bass, 2, bass_root, int(78 + complexity * 18), bar_start, ticks_per_beat, bass_events)
            if complexity > 0.35:
                _add_note(bass, 2, bass_root + 7, 70, bar_start + 2 * ticks_per_beat, ticks_per_beat, bass_events)
            if complexity > 0.7:
                _add_note(bass, 2, bass_root + 12, 65, bar_start + 3 * ticks_per_beat, eighth, bass_events)

            step = eighth if complexity < 0.7 else sixteenth
            t = bar_start
            last_note = rng.choice(scale_pool)
            while t < bar_start + bar_ticks:
                if rng.random() < (0.42 + complexity * 0.45):
                    movement = rng.choice([-2, -1, 0, 1, 2, 3])
                    idx = max(0, min(len(scale_pool) - 1, scale_pool.index(last_note) + movement if last_note in scale_pool else 3))
                    note = scale_pool[idx]
                    if rng.random() < 0.18:
                        note += 12
                    length = step if rng.random() > 0.25 else step * 2
                    vel = int(70 + rng.random() * 35)
                    offset = int(rng.uniform(-humanize, humanize) * ticks_per_beat)
                    _add_note(melody, 0, note, vel, max(0, t + offset), max(60, length - 18), melody_events)
                    last_note = note if note in scale_pool else last_note
                t += step

            if style.drum_density > 0:
                for beat in range(beats_per_bar):
                    beat_tick = bar_start + beat * ticks_per_beat
                    if beat in (0, 2) or rng.random() < style.drum_density * 0.35:
                        _add_note(drums, 9, 36, 95, beat_tick, 60, drum_events)
                    if beat in (1, 3) and beats_per_bar >= 4:
                        _add_note(drums, 9, 38, 85, beat_tick, 60, drum_events)
                    if rng.random() < style.drum_density:
                        _add_note(drums, 9, 42, 58, beat_tick, 40, drum_events)
                    if complexity > 0.55 and rng.random() < style.syncopation:
                        _add_note(drums, 9, 42, 48, beat_tick + eighth, 40, drum_events)

        _flush_events(harmony, harmony_events)
        _flush_events(bass, bass_events)
        _flush_events(melody, melody_events)
        _flush_events(drums, drum_events)
        for track in midi.tracks:
            track.append(mido.MetaMessage("end_of_track", time=max(0, total_ticks - sum(getattr(msg, "time", 0) for msg in track))))

        safe_prefix = _sanitize_filename(filename_prefix)
        filename = f"{safe_prefix}_{asset_type.lower().replace(' ', '_')}_{key}_{scale}_{seed}.mid"
        output_path = os.path.join(MIDI_DIR, filename)
        midi.save(output_path)

        summary = (
            f"Saved {filename}; bpm={bpm}; key={key}; scale={scale}; bars={bars}; "
            f"style={style.progression}; tracks=harmony,bass,melody,drums"
        )
        return midi, output_path, summary


def _compose_ai_caption(prompt, asset_type, key, scale, bpm, bars, beats_per_bar):
    duration_hint = "short motif" if bars <= 4 else "loopable game music cue" if bars <= 16 else "full game soundtrack cue"
    return (
        f"{prompt.strip()} "
        f"Create a {duration_hint} for a video game. "
        f"Asset type: {asset_type}. Key: {key} {scale}. Tempo: {bpm} BPM. "
        f"Time signature: {beats_per_bar}/4. Length target: {bars} bars. "
        "The result should have clear melodic identity, usable harmony, bass movement, and game-ready structure."
    )


def _load_text2midi(device):
    cache_key = str(device)
    if cache_key in _TEXT2MIDI_CACHE:
        return _TEXT2MIDI_CACHE[cache_key]

    if not TEXT2MIDI_REPO.exists():
        raise RuntimeError(
            f"Text2midi vendor repo not found: {TEXT2MIDI_REPO}. "
            "Clone https://github.com/AMAAI-Lab/Text2midi into custom_nodes/omni_game_audio_midi/vendor/Text2midi."
        )

    import pickle
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from transformers import T5Tokenizer

    repo_path = str(TEXT2MIDI_REPO)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    from model.transformer_model import Transformer

    model_path = hf_hub_download(repo_id="amaai-lab/text2midi", filename="pytorch_model.bin")
    tokenizer_path = hf_hub_download(repo_id="amaai-lab/text2midi", filename="vocab_remi.pkl")

    with open(tokenizer_path, "rb") as f:
        remi_tokenizer = pickle.load(f)

    vocab_size = len(remi_tokenizer)
    model = Transformer(vocab_size, 768, 8, 2048, 18, 1024, False, 8, device=device)
    state = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")

    _TEXT2MIDI_CACHE[cache_key] = (model, tokenizer, remi_tokenizer, nn, torch)
    return _TEXT2MIDI_CACHE[cache_key]


class OmniAITextToMIDI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "A loopable fantasy RPG town theme with warm harp, soft strings, gentle flute, memorable melody, calm adventure mood",
                    "multiline": True,
                }),
                "asset_type": ([
                    "BGM",
                    "Adaptive Layer",
                    "Menu",
                    "Battle",
                    "Boss",
                    "Stinger",
                    "Ambient",
                    "UI Motif",
                    "Game Over",
                    "Victory",
                ], {"default": "BGM"}),
                "key": (list(NOTE_TO_PC.keys()), {"default": "G"}),
                "scale": (list(SCALES.keys()), {"default": "major"}),
                "bpm": ("INT", {"default": 100, "min": 40, "max": 240, "step": 1}),
                "bars": ("INT", {"default": 16, "min": 1, "max": 10000, "step": 1}),
                "beats_per_bar": ("INT", {"default": 4, "min": 2, "max": 7, "step": 1}),
                "max_tokens": ("INT", {"default": 1200, "min": 64, "max": 2000, "step": 16}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 123456, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "filename_prefix": ("STRING", {"default": "game_audio_ai_midi"}),
                "fallback_to_procedural": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MIDI", "STRING", "STRING")
    RETURN_NAMES = ("midi", "midi_path", "summary")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def generate(
        self,
        prompt,
        asset_type,
        key,
        scale,
        bpm,
        bars,
        beats_per_bar,
        max_tokens,
        temperature,
        seed,
        device,
        filename_prefix,
        fallback_to_procedural,
    ):
        import torch

        if device == "auto":
            runtime_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            runtime_device = device

        safe_prefix = _sanitize_filename(filename_prefix)
        filename = f"{safe_prefix}_{asset_type.lower().replace(' ', '_')}_{key}_{scale}_{seed}_ai.mid"
        output_path = os.path.join(MIDI_DIR, filename)
        raw_ai_path = os.path.join(MIDI_DIR, f"{safe_prefix}_{asset_type.lower().replace(' ', '_')}_{key}_{scale}_{seed}_raw_text2midi.mid")
        caption = _compose_ai_caption(prompt, asset_type, key, scale, bpm, bars, beats_per_bar)

        explicit_result = _compose_hybrid_prompt_midi(
            prompt=prompt,
            asset_type=asset_type,
            key=key,
            scale=scale,
            bpm=bpm,
            bars=bars,
            beats_per_bar=beats_per_bar,
            seed=seed,
            filename_prefix=safe_prefix,
            save_file=False,
        )
        if explicit_result is not None:
            midi, output_path, spec_summary = explicit_result
            summary = (
                f"Omni AI Text2MIDI used hybrid MIDI spec mode. "
                f"Numeric note lists in the prompt were preserved as source material, then expanded with generated game-music layers. "
                f"{spec_summary}; caption={caption}"
            )
            return midi, output_path, summary

        midi, output_path, arranger_summary = _compose_game_midi_v2(
            prompt=prompt,
            asset_type=asset_type,
            key=key,
            scale=scale,
            bpm=bpm,
            bars=bars,
            beats_per_bar=beats_per_bar,
            seed=seed,
            filename_prefix=safe_prefix,
            external_motif=None,
            save_file=False,
        )
        summary = (
            f"Omni AI Text2MIDI rendered with Game Composer v2 direct mode. "
            f"This is the same high-quality engine used by the internal test file. "
            f"text2midi_raw_model=disabled_for_final_melody_quality; {arranger_summary}; caption={caption}"
        )
        return midi, output_path, summary

        try:
            torch.manual_seed(seed)
            if runtime_device == "cuda":
                torch.cuda.manual_seed_all(seed)

            model, tokenizer, remi_tokenizer, nn, _torch = _load_text2midi(runtime_device)
            inputs = tokenizer(caption, return_tensors="pt", padding=True, truncation=True)
            input_ids = nn.utils.rnn.pad_sequence(inputs.input_ids, batch_first=True, padding_value=0).to(runtime_device)
            attention_mask = nn.utils.rnn.pad_sequence(inputs.attention_mask, batch_first=True, padding_value=0).to(runtime_device)

            with torch.inference_mode():
                output = model.generate(input_ids, attention_mask, max_len=max_tokens, temperature=temperature)

            output_list = output[0].tolist()
            generated_midi = remi_tokenizer.decode(output_list)
            generated_midi.dump_midi(raw_ai_path)
            raw_midi = mido.MidiFile(raw_ai_path)
            raw_score = _midi_quality_score(raw_midi)
            extracted_motif = _extract_motif_from_midi(raw_midi, _root_pc(key), scale, _pick_style(prompt, asset_type).octave)
            motif_for_arranger = extracted_motif if raw_score >= 0.82 else None
            midi, output_path, arranger_summary = _compose_game_midi_v2(
                prompt=prompt,
                asset_type=asset_type,
                key=key,
                scale=scale,
                bpm=bpm,
                bars=bars,
                beats_per_bar=beats_per_bar,
                seed=seed,
                filename_prefix=safe_prefix,
                external_motif=motif_for_arranger,
            )
            summary = (
                f"AI Text2MIDI sampled raw model MIDI, then rendered final with Game Composer v2. "
                f"raw_model=amaai-lab/text2midi; raw_path={raw_ai_path}; raw_quality={raw_score:.2f}; "
                f"motif_from_ai={'yes' if motif_for_arranger else 'no, rejected for composer quality'}; device={runtime_device}; "
                f"tokens={max_tokens}; temperature={temperature}; {arranger_summary}; caption={caption}"
            )
            return midi, output_path, summary
        except Exception as exc:
            if not fallback_to_procedural:
                raise RuntimeError(f"AI Text2MIDI failed: {type(exc).__name__}: {exc}") from exc

            midi, fallback_path, fallback_summary = _compose_game_midi_v2(
                prompt=prompt,
                asset_type=asset_type,
                key=key,
                scale=scale,
                bpm=bpm,
                bars=bars,
                beats_per_bar=beats_per_bar,
                seed=seed,
                filename_prefix=f"{safe_prefix}_fallback",
            )
            summary = (
                f"AI Text2MIDI failed ({type(exc).__name__}: {exc}). "
                f"Returned Game Composer v2 fallback instead. {fallback_summary}"
            )
            return midi, fallback_path, summary


class OmniStrictMIDIFromPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "original game cue, F major, 96 BPM, 4/4:\nlead_melody (PC:81): [65, 67, 69, 70, 72, 70, 69, 67]\nbass_line (PC:35): [41, 41, 48, 48, 43, 43, 50, 50]\nkick_snare (CH:10): [36, 42, 38, 42]",
                    "multiline": True,
                }),
                "asset_type": ([
                    "BGM",
                    "Adaptive Layer",
                    "Menu",
                    "Battle",
                    "Boss",
                    "Stinger",
                    "Ambient",
                    "UI Motif",
                    "Game Over",
                    "Victory",
                ], {"default": "BGM"}),
                "key": (list(NOTE_TO_PC.keys()), {"default": "C"}),
                "scale": (list(SCALES.keys()), {"default": "major"}),
                "bpm": ("INT", {"default": 120, "min": 20, "max": 300, "step": 1}),
                "bars": ("INT", {"default": 16, "min": 1, "max": 10000, "step": 1}),
                "beats_per_bar": ("INT", {"default": 4, "min": 1, "max": 16, "step": 1}),
                "filename_prefix": ("STRING", {"default": "strict_prompt_midi"}),
            }
        }

    RETURN_TYPES = ("MIDI", "STRING", "STRING")
    RETURN_NAMES = ("midi", "midi_path", "summary")
    FUNCTION = "generate"
    CATEGORY = NODE_CATEGORY

    def generate(self, prompt, asset_type, key, scale, bpm, bars, beats_per_bar, filename_prefix):
        result = _compose_prompt_spec_midi(
            prompt=prompt,
            asset_type=asset_type,
            key=key,
            scale=scale,
            bpm=bpm,
            bars=bars,
            beats_per_bar=beats_per_bar,
            seed=0,
            filename_prefix=filename_prefix,
            save_file=False,
        )
        if result is None:
            raise RuntimeError(
                "No explicit MIDI lists found. Use labels like "
                "lead_melody (PC:81): [60, 62, 64] or kick_snare (CH:10): [36, 42, 38]."
            )
        return result


def _program_family(program, channel):
    if channel == 9:
        return "drums"
    if program in range(32, 40):
        return "bass"
    if program in range(40, 56):
        return "strings"
    if program in range(56, 64):
        return "brass"
    if program in range(64, 80):
        return "woodwind"
    if program in range(80, 88):
        return "lead"
    if program in range(88, 104):
        return "pad"
    if program in range(8, 16):
        return "bell"
    return "keys"


def _adsr(length, sample_rate, attack=0.008, decay=0.08, sustain=0.72, release=0.08):
    import numpy as np

    env = np.ones(length, dtype=np.float32) * sustain
    a = min(length, int(attack * sample_rate))
    d = min(max(0, length - a), int(decay * sample_rate))
    r = min(length, int(release * sample_rate))
    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if d > 0:
        env[a:a + d] = np.linspace(1.0, sustain, d, dtype=np.float32)
    if r > 0:
        env[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)
    return env


def _synth_note(note, velocity, duration, sample_rate, family):
    import numpy as np

    length = max(1, int(duration * sample_rate))
    t = np.arange(length, dtype=np.float32) / sample_rate
    freq = 440.0 * (2.0 ** ((note - 69) / 12.0))
    amp = (velocity / 127.0) * 0.18

    if family == "bass":
        wave = np.sin(2 * np.pi * freq * t) + 0.22 * np.sin(2 * np.pi * freq * 2 * t)
        env = _adsr(length, sample_rate, attack=0.004, decay=0.05, sustain=0.82, release=0.06)
    elif family == "strings":
        wave = (
            0.55 * np.sin(2 * np.pi * freq * t)
            + 0.25 * np.sin(2 * np.pi * (freq * 2.01) * t)
            + 0.12 * np.sin(2 * np.pi * (freq * 3.0) * t)
        )
        env = _adsr(length, sample_rate, attack=0.05, decay=0.18, sustain=0.74, release=0.16)
    elif family == "woodwind":
        wave = 0.85 * np.sin(2 * np.pi * freq * t) + 0.12 * np.sin(2 * np.pi * freq * 3 * t)
        wave += 0.018 * np.sin(2 * np.pi * 5.2 * t) * np.sin(2 * np.pi * freq * t)
        env = _adsr(length, sample_rate, attack=0.018, decay=0.06, sustain=0.78, release=0.08)
    elif family == "bell":
        wave = (
            0.70 * np.sin(2 * np.pi * freq * t)
            + 0.34 * np.sin(2 * np.pi * freq * 2.7 * t)
            + 0.16 * np.sin(2 * np.pi * freq * 4.1 * t)
        )
        env = np.exp(-t * 2.4).astype(np.float32)
    elif family == "lead":
        wave = 0.72 * np.sin(2 * np.pi * freq * t) + 0.18 * np.sign(np.sin(2 * np.pi * freq * t))
        env = _adsr(length, sample_rate, attack=0.01, decay=0.05, sustain=0.8, release=0.07)
    elif family == "pad":
        wave = (
            0.5 * np.sin(2 * np.pi * freq * t)
            + 0.26 * np.sin(2 * np.pi * (freq * 1.005) * t)
            + 0.18 * np.sin(2 * np.pi * (freq * 0.5) * t)
        )
        env = _adsr(length, sample_rate, attack=0.09, decay=0.22, sustain=0.68, release=0.2)
    elif family == "drums":
        if note in (35, 36):
            wave = np.sin(2 * np.pi * (70 - 28 * np.minimum(t * 16, 1)) * t)
            env = np.exp(-t * 18).astype(np.float32)
            amp *= 1.4
        elif note in (38, 40):
            rng = np.random.default_rng(note + length)
            wave = 0.45 * np.sin(2 * np.pi * 180 * t) + 0.55 * rng.uniform(-1, 1, length)
            env = np.exp(-t * 16).astype(np.float32)
        else:
            rng = np.random.default_rng(note + length)
            wave = rng.uniform(-1, 1, length)
            env = np.exp(-t * 26).astype(np.float32)
            amp *= 0.55
    else:
        wave = (
            0.68 * np.sin(2 * np.pi * freq * t)
            + 0.20 * np.sin(2 * np.pi * freq * 2 * t)
            + 0.08 * np.sin(2 * np.pi * freq * 3 * t)
        )
        env = _adsr(length, sample_rate, attack=0.012, decay=0.12, sustain=0.58, release=0.12)

    return (wave * env * amp).astype(np.float32)


class OmniMIDIToGameAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "midi": ("MIDI",),
                "render_style": (["Clean Game Preview", "Soft Orchestral", "Retro Synth", "Dry Stems Check"], {"default": "Clean Game Preview"}),
                "sample_rate": ("INT", {"default": 48000, "min": 22050, "max": 96000, "step": 1}),
                "volume": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "reverb": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 0.6, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "render"
    CATEGORY = NODE_CATEGORY

    def render(self, midi, render_style, sample_rate, volume, reverb):
        import numpy as np
        import torch

        tempo = 500000
        for track in midi.tracks:
            for msg in track:
                if msg.type == "set_tempo":
                    tempo = msg.tempo
                    break
        seconds_per_tick = tempo / (midi.ticks_per_beat * 1000000.0)

        events = []
        total_tick = 0
        for track_index, track in enumerate(midi.tracks):
            tick = 0
            programs = {channel: 0 for channel in range(16)}
            active = {}
            for msg in track:
                tick += getattr(msg, "time", 0)
                total_tick = max(total_tick, tick)
                if msg.type == "program_change":
                    programs[msg.channel] = msg.program
                elif msg.type == "note_on" and msg.velocity > 0:
                    active.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity, programs.get(msg.channel, 0)))
                elif msg.type in ("note_off", "note_on") and hasattr(msg, "note"):
                    key = (msg.channel, msg.note)
                    if key in active and active[key]:
                        start, velocity, program = active[key].pop(0)
                        events.append((start, tick, msg.channel, msg.note, velocity, program, track_index))

        total_seconds = max(0.5, (total_tick + midi.ticks_per_beat) * seconds_per_tick)
        audio = np.zeros((2, int(total_seconds * sample_rate) + sample_rate), dtype=np.float32)
        track_pans = [-0.1, -0.32, 0.0, 0.18, 0.36, 0.0, -0.22, 0.22]

        for start, end, channel, note, velocity, program, track_index in events:
            family = _program_family(program, channel)
            if render_style == "Soft Orchestral" and family in ("keys", "lead"):
                family = "woodwind"
            elif render_style == "Retro Synth" and family not in ("bass", "drums"):
                family = "lead"

            start_idx = int(start * seconds_per_tick * sample_rate)
            duration = max(0.04, (end - start) * seconds_per_tick)
            wave = _synth_note(note, velocity, duration, sample_rate, family)
            end_idx = start_idx + len(wave)
            if end_idx > audio.shape[1]:
                audio = np.pad(audio, ((0, 0), (0, end_idx - audio.shape[1] + 1)))

            pan = track_pans[track_index % len(track_pans)]
            if channel == 9:
                pan = 0.0
            left = np.sqrt((1 - pan) * 0.5)
            right = np.sqrt((1 + pan) * 0.5)
            audio[0, start_idx:end_idx] += wave * left
            audio[1, start_idx:end_idx] += wave * right

        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak

        if reverb > 0 and render_style != "Dry Stems Check":
            delay_1 = int(sample_rate * 0.095)
            delay_2 = int(sample_rate * 0.173)
            wet = np.zeros_like(audio)
            wet[:, delay_1:] += audio[:, :-delay_1] * 0.45
            wet[:, delay_2:] += audio[:, :-delay_2] * 0.25
            audio = audio * (1.0 - reverb) + wet * reverb

        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak * volume
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
        return ({"waveform": audio_tensor, "sample_rate": sample_rate},)


class OmniSaveMIDI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "midi": ("MIDI",),
                "filename_prefix": ("STRING", {"default": "game_audio_midi/omni_midi"}),
            },
            "optional": {
                "output_directory": ("STRING", {"default": MIDI_DIR}),
                "render_style": (["Clean Game Preview", "Soft Orchestral", "Retro Synth", "Dry Stems Check"], {"default": "Clean Game Preview"}),
                "sample_rate": ("INT", {"default": 48000, "min": 22050, "max": 96000, "step": 1}),
                "volume": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "reverb": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 0.6, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("STRING", "AUDIO")
    RETURN_NAMES = ("midi_path", "preview_audio")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = NODE_CATEGORY

    def save(
        self,
        midi,
        filename_prefix,
        output_directory=MIDI_DIR,
        render_style="Clean Game Preview",
        sample_rate=48000,
        volume=0.55,
        reverb=0.18,
    ):
        output_directory = (output_directory or MIDI_DIR).strip()
        if not os.path.isabs(output_directory):
            output_directory = os.path.join(MIDI_DIR, output_directory)
        os.makedirs(output_directory, exist_ok=True)

        safe_prefix = _sanitize_filename(filename_prefix.replace("\\", "_").replace("/", "_"))
        if not safe_prefix.lower().endswith(".mid"):
            safe_prefix = f"{safe_prefix}.mid"
        output_path = os.path.join(output_directory, safe_prefix)
        base, ext = os.path.splitext(output_path)
        candidate = output_path
        index = 1
        while os.path.exists(candidate):
            candidate = f"{base}_{index:05d}{ext}"
            index += 1
        midi.save(candidate)

        with open(candidate, "rb") as f:
            header = f.read(4)
        if header != b"MThd":
            raise RuntimeError(f"Saved file is not a valid MIDI file: {candidate}")

        preview_audio = OmniMIDIToGameAudio().render(midi, render_style, sample_rate, volume, reverb)[0]
        return (candidate, preview_audio)


class OmniStableAudioOpen:
    @classmethod
    def INPUT_TYPES(cls):
        stable_audio_dir = os.path.join(folder_paths.models_dir, "stable_audio_open")
        os.makedirs(stable_audio_dir, exist_ok=True)
        return {
            "required": {
                "prompt": ("STRING", {"default": "short clean positive user interface confirmation sound, polished game UI, soft bell transient, crisp attack, no music bed, no speech, no noise", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "low quality, distorted, clipped, muddy, speech, vocals, long melody, reverb wash", "multiline": True}),
                "seed": ("INT", {"default": 4242, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 500, "step": 1}),
                "cfg_scale": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "sampler_type": ("STRING", {"default": "dpmpp-3m-sde"}),
                "audio_length": ("INT", {"default": 8, "min": 1, "max": 3600, "step": 1}),
                "save_path": ("STRING", {"default": ""}),
                "load_local_model": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "local_model_path": ("STRING", {"default": stable_audio_dir}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "audio_path")
    FUNCTION = "generate"
    OUTPUT_NODE = True
    CATEGORY = "Omni-IA/Game Audio/Stable Audio"

    def generate(
        self,
        prompt,
        negative_prompt,
        seed,
        steps,
        cfg_scale,
        sampler_type,
        audio_length,
        save_path,
        load_local_model,
        local_model_path=None,
    ):
        _force_local_hf_cache()
        import json
        import time

        import numpy as np
        import soundfile as sf
        import torch
        from einops import rearrange
        from stable_audio_tools import create_model_from_config, get_pretrained_model
        from stable_audio_tools.inference.generation import generate_diffusion_cond
        from stable_audio_tools.models.utils import load_ckpt_state_dict

        # Some ComfyUI frontend versions can keep stale widget positions after a
        # node definition changes. Repair the common shifted values at runtime.
        if isinstance(save_path, bool):
            if isinstance(load_local_model, str) and local_model_path in (None, ""):
                local_model_path = load_local_model
            load_local_model = save_path
            save_path = ""
        elif isinstance(save_path, str) and save_path.strip().lower() in {"true", "false", "yes", "no", "on", "off", "1", "0"}:
            if isinstance(load_local_model, str) and local_model_path in (None, ""):
                local_model_path = load_local_model
            load_local_model = save_path.strip().lower() in {"true", "yes", "on", "1"}
            save_path = ""
        if isinstance(audio_length, str):
            try:
                audio_length = int(float(audio_length))
            except ValueError:
                audio_length = 8
        if isinstance(load_local_model, str):
            load_local_model = load_local_model.strip().lower() in {"true", "1", "yes", "on"}

        valid_samplers = {"dpmpp-3m-sde", "dpmpp-2m-sde", "k-heun", "k-dpmpp-2s-ancestral", "k-dpm-2", "k-dpm-fast"}
        sampler_type = str(sampler_type).strip()
        if sampler_type not in valid_samplers:
            sampler_type = "dpmpp-3m-sde"

        output_dir = os.path.join(folder_paths.get_output_directory(), "stable-audio-open-1.0")
        os.makedirs(output_dir, exist_ok=True)

        save_path = "" if save_path in (None, False) else str(save_path).strip()
        if save_path and not os.path.isdir(save_path):
            raise ValueError(f"save_path is not a directory: {save_path}")

        stable_audio_dir = local_model_path or os.path.join(folder_paths.models_dir, "stable_audio_open")
        if load_local_model:
            if not os.path.isdir(stable_audio_dir):
                raise ValueError(f"local_model_path is not a directory: {stable_audio_dir}")
            model_file = os.path.join(stable_audio_dir, "model.safetensors")
            config_file = os.path.join(stable_audio_dir, "model_config.json")
            if not os.path.isfile(model_file):
                raise ValueError(f"Stable Audio local model file is missing: {model_file}")
            if not os.path.isfile(config_file):
                raise ValueError(f"Stable Audio local config is missing: {config_file}")
            with open(config_file, "r", encoding="utf-8") as f:
                model_config = json.load(f)
            model = create_model_from_config(model_config)
            model.load_state_dict(load_ckpt_state_dict(model_file))
        else:
            token = _enable_hf_token_for_gated_repos()
            try:
                model, model_config = get_pretrained_model("stabilityai/stable-audio-open-1.0")
            except Exception as exc:
                exc_name = exc.__class__.__name__
                if exc_name in {"GatedRepoError", "RepositoryNotFoundError"} or "gated repo" in str(exc).lower() or "401" in str(exc):
                    token_note = (
                        f"Token file detected at {os.environ.get('HF_TOKEN_PATH')}."
                        if token
                        else f"No Hugging Face token found at {os.environ.get('HF_TOKEN_PATH')}."
                    )
                    raise RuntimeError(
                        "Stable Audio Open 1.0 is a gated Hugging Face model. "
                        "Accept the model license on https://huggingface.co/stabilityai/stable-audio-open-1.0, "
                        "then put a read token in ComfyUI/models/huggingface/token or use load_local_model=True "
                        "with model.safetensors and model_config.json already downloaded. "
                        + token_note
                    ) from exc
                raise

        audio_length = max(1, min(int(audio_length), 3600))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sample_rate = model_config["sample_rate"]
        max_sample_size = model_config["sample_size"]
        max_segment_seconds = max(1, int(max_sample_size / sample_rate))
        model = model.to(device)

        segments = []
        seconds_remaining = audio_length
        seconds_start = 0
        segment_index = 0
        while seconds_remaining > 0:
            segment_seconds = min(seconds_remaining, max_segment_seconds)
            segment_sample_size = min(max_sample_size, int(sample_rate * segment_seconds))
            conditioning = [{
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seconds_start": int(seconds_start),
                "seconds_total": int(audio_length),
            }]
            print(
                "OmniStableAudioOpen: rendering segment "
                f"{segment_index + 1}, start={seconds_start}s, "
                f"length={segment_seconds}s, total={audio_length}s"
            )

            with torch.inference_mode():
                segment = generate_diffusion_cond(
                    model,
                    steps=int(steps),
                    cfg_scale=float(cfg_scale),
                    conditioning=conditioning,
                    sample_size=segment_sample_size,
                    sigma_min=0.3,
                    sigma_max=500,
                    sampler_type=sampler_type,
                    seed=int(seed) + segment_index,
                    device=device,
                )
            segment = rearrange(segment, "b d n -> d (b n)").to(torch.float32)
            target_samples = int(sample_rate * segment_seconds)
            segment = segment[..., :target_samples]
            segments.append(segment)
            seconds_remaining -= segment_seconds
            seconds_start += segment_seconds
            segment_index += 1

        output = torch.cat(segments, dim=-1)

        peak = torch.max(torch.abs(output))
        if peak > 0:
            output = output.div(peak).clamp(-1, 1)
        output_f32 = output.detach().cpu().to(torch.float32)
        audio = {"waveform": output_f32.unsqueeze(0), "sample_rate": sample_rate}

        filename = time.strftime("stable_audio_%Y%m%d_%H%M%S", time.localtime()) + ".wav"
        final_path = os.path.join(save_path or output_dir, filename)
        output_np = output_f32.numpy()
        if output_np.ndim == 2:
            output_np = output_np.T
        sf.write(final_path, output_np.astype(np.float32), int(sample_rate), subtype="PCM_16", format="WAV")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return (audio, final_path)


class OmniExpressiveLocalTTS:
    MODEL = {}
    PIPELINES = {}

    VOICES = {
        "US female warm - Heart": "af_heart",
        "US female expressive - Bella": "af_bella",
        "US female musical - Aoede": "af_aoede",
        "US female calm - Nicole": "af_nicole",
        "US male character - Puck": "am_puck",
        "US male rough - Fenrir": "am_fenrir",
        "UK male narrator - Fable": "bm_fable",
        "Spanish female - Dora": "ef_dora",
        "Spanish male - Alex": "em_alex",
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "We are almost there. [breath] Hold position. [sigh] I can hear something behind the door."
                }),
                "quality_profile": (["24GB quality", "6GB compatible"], {"default": "24GB quality"}),
                "voice": (list(cls.VOICES.keys()), {"default": "US female expressive - Bella"}),
                "emotion": (["neutral", "calm", "whisper", "excited", "tired", "hurt", "combat_bark", "cinematic_narrator"], {"default": "cinematic_narrator"}),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.65, "max": 1.45, "step": 0.01}),
                "expression_strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "breath_volume": ("FLOAT", {"default": 0.28, "min": 0.0, "max": 1.0, "step": 0.01}),
                "output_sample_rate": ("INT", {"default": 48000, "min": 24000, "max": 48000, "step": 24000}),
                "use_gpu": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "reference_audio": ("AUDIO",),
                "reference_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "pitch_follow": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01}),
                "timbre_follow": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "processed_text")
    FUNCTION = "generate"
    CATEGORY = "Omni-IA/Game Audio/Voice"

    @classmethod
    def _pipeline(cls, voice_code):
        _force_local_hf_cache()
        from kokoro import KPipeline

        lang = voice_code[0]
        if lang not in cls.PIPELINES:
            cls.PIPELINES[lang] = KPipeline(lang_code=lang, model=False, repo_id="hexgrad/Kokoro-82M")
        return cls.PIPELINES[lang]

    @classmethod
    def _model(cls, use_gpu):
        _force_local_hf_cache()
        import torch
        from kokoro import KModel

        key = bool(use_gpu and torch.cuda.is_available())
        if key not in cls.MODEL:
            device = "cuda" if key else "cpu"
            cls.MODEL[key] = KModel(repo_id="hexgrad/Kokoro-82M").to(device).eval()
        return cls.MODEL[key]

    @staticmethod
    def _fade(length, attack, release):
        import numpy as np

        env = np.ones(length, dtype=np.float32)
        a = max(1, min(length, attack))
        r = max(1, min(length, release))
        env[:a] *= np.linspace(0, 1, a, dtype=np.float32)
        env[-r:] *= np.linspace(1, 0, r, dtype=np.float32)
        return env

    @classmethod
    def _vocal_fx(cls, kind, sample_rate, strength, breath_volume):
        import numpy as np

        rng = np.random.default_rng(_stable_seed(1234, kind, strength, breath_volume))
        if kind == "pause":
            return np.zeros(int(sample_rate * strength), dtype=np.float32)

        durations = {"breath": 0.38, "sigh": 0.72, "gasp": 0.26, "laugh": 0.62}
        duration = durations.get(kind, 0.35)
        n = max(1, int(sample_rate * duration))
        t = np.linspace(0, duration, n, endpoint=False, dtype=np.float32)
        noise = rng.normal(0, 1, n).astype(np.float32)
        noise = np.convolve(noise, np.ones(9, dtype=np.float32) / 9.0, mode="same")

        if kind == "sigh":
            tone = np.sin(2 * np.pi * (210 - 95 * (t / duration)) * t).astype(np.float32) * 0.18
            wave = (noise * 0.55 + tone) * cls._fade(n, int(0.08 * sample_rate), int(0.34 * sample_rate))
        elif kind == "gasp":
            wave = noise * cls._fade(n, int(0.015 * sample_rate), int(0.20 * sample_rate))
            wave *= np.exp(-t * 7.0).astype(np.float32)
        elif kind == "laugh":
            pulse = (np.sin(2 * np.pi * 5.2 * t) > 0.2).astype(np.float32)
            tone = np.sin(2 * np.pi * 180 * t).astype(np.float32) * 0.12
            wave = (noise * 0.35 + tone) * pulse * cls._fade(n, int(0.03 * sample_rate), int(0.18 * sample_rate))
        else:
            wave = noise * cls._fade(n, int(0.05 * sample_rate), int(0.18 * sample_rate))

        peak = float(np.max(np.abs(wave))) if wave.size else 0.0
        if peak > 0:
            wave = wave / peak
        return (wave * breath_volume * (0.45 + 0.75 * strength)).astype(np.float32)

    @staticmethod
    def _tokenize_script(text):
        tokens = []
        pattern = re.compile(r"(\[(?:sigh|breath|gasp|laugh|pause(?::[0-9.]+)?)\]|\((?:sigh|breath|gasp|laugh)\))", re.I)
        pos = 0
        for match in pattern.finditer(text):
            if match.start() > pos:
                tokens.append(("text", text[pos:match.start()].strip()))
            raw = match.group(0).strip("[]()").lower()
            if raw.startswith("pause:"):
                try:
                    seconds = max(0.05, min(3.0, float(raw.split(":", 1)[1]) / 1000.0))
                except ValueError:
                    seconds = 0.35
                tokens.append(("pause", seconds))
            else:
                tokens.append((raw, None))
            pos = match.end()
        if pos < len(text):
            tokens.append(("text", text[pos:].strip()))
        return [token for token in tokens if token[0] != "text" or token[1]]

    def _speak_chunk(self, text, voice_code, speed, use_gpu):
        import numpy as np
        import torch

        pipeline = self._pipeline(voice_code)
        model = self._model(use_gpu)
        parts = []
        for _, phonemes, _ in pipeline(text, voice_code, speed):
            if not phonemes:
                continue
            ref_s = pipeline.load_voice(voice_code)[len(phonemes) - 1]
            with torch.inference_mode():
                audio = model(phonemes, ref_s, speed)
            parts.append(audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio, dtype=np.float32))
        if not parts:
            return np.zeros(1000, dtype=np.float32), 24000
        return np.concatenate(parts).astype(np.float32), 24000

    @staticmethod
    def _post_process(audio, sample_rate, emotion, expression_strength):
        import numpy as np

        audio = np.asarray(audio, dtype=np.float32)
        if emotion in {"whisper", "tired"} and audio.size:
            rng = np.random.default_rng(777)
            breath = rng.normal(0, 0.018 * expression_strength, audio.shape).astype(np.float32)
            audio = audio * (0.86 if emotion == "whisper" else 0.92) + breath
        if emotion in {"combat_bark", "excited"}:
            audio = np.tanh(audio * (1.0 + 0.55 * expression_strength)).astype(np.float32)
        if emotion == "cinematic_narrator" and audio.size:
            delay = int(sample_rate * 0.055)
            if delay < audio.size:
                wet = np.zeros_like(audio)
                wet[delay:] = audio[:-delay] * 0.10 * expression_strength
                audio = audio + wet
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak * 0.86
        return audio.astype(np.float32)

    @staticmethod
    def _resample(audio, src_rate, dst_rate):
        if src_rate == dst_rate:
            return audio
        import torch
        import torchaudio.functional as F

        tensor = torch.from_numpy(audio).float()
        return F.resample(tensor, src_rate, dst_rate).cpu().numpy().astype("float32")

    @staticmethod
    def _extract_audio_np(audio_dict):
        import numpy as np

        if not audio_dict or not isinstance(audio_dict, dict):
            return None, None
        waveform = audio_dict.get("waveform")
        sample_rate = audio_dict.get("sample_rate")
        if waveform is None or sample_rate is None:
            return None, None
        audio = waveform.detach().cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32)
        while audio.ndim > 1:
            audio = audio.mean(axis=0)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak
        return audio.astype(np.float32), int(sample_rate)

    @classmethod
    def _match_reference_voice(cls, audio, sample_rate, reference_audio, reference_strength, pitch_follow, timbre_follow):
        import numpy as np

        ref, ref_rate = cls._extract_audio_np(reference_audio)
        if ref is None or ref.size < ref_rate // 3 or reference_strength <= 0:
            return audio
        ref = cls._resample(ref, ref_rate, sample_rate)
        if ref.size < sample_rate // 3:
            return audio

        strength = max(0.0, min(1.0, float(reference_strength)))
        timbre_follow = max(0.0, min(1.0, float(timbre_follow))) * strength
        pitch_follow = max(0.0, min(1.0, float(pitch_follow))) * strength

        n_fft = 2048
        hop = 512

        def spectral_tilt(x):
            if x.size < n_fft:
                x = np.pad(x, (0, n_fft - x.size))
            frames = []
            window = np.hanning(n_fft).astype(np.float32)
            limit = max(1, x.size - n_fft)
            for start in range(0, limit, hop):
                frame = x[start:start + n_fft]
                if frame.size < n_fft:
                    frame = np.pad(frame, (0, n_fft - frame.size))
                frames.append(np.abs(np.fft.rfft(frame * window)) + 1e-5)
            spec = np.mean(frames, axis=0) if frames else np.ones(n_fft // 2 + 1, dtype=np.float32)
            freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
            low = float(np.mean(spec[(freqs >= 90) & (freqs < 350)]))
            mid = float(np.mean(spec[(freqs >= 350) & (freqs < 2400)]))
            high = float(np.mean(spec[(freqs >= 2400) & (freqs < 9000)]))
            return low, mid, high

        a_low, a_mid, a_high = spectral_tilt(audio)
        r_low, r_mid, r_high = spectral_tilt(ref)
        low_gain = (r_low / max(a_low, 1e-5)) ** 0.18
        mid_gain = (r_mid / max(a_mid, 1e-5)) ** 0.10
        high_gain = (r_high / max(a_high, 1e-5)) ** 0.16

        spec = np.fft.rfft(audio)
        freqs = np.fft.rfftfreq(audio.size, 1.0 / sample_rate)
        curve = np.ones_like(freqs, dtype=np.float32)
        curve[freqs < 350] *= low_gain
        curve[(freqs >= 350) & (freqs < 2400)] *= mid_gain
        curve[freqs >= 2400] *= high_gain
        shaped = np.fft.irfft(spec * curve, n=audio.size).astype(np.float32)
        audio = audio * (1.0 - timbre_follow) + shaped * timbre_follow

        ref_rms = float(np.sqrt(np.mean(ref * ref)) + 1e-6)
        audio_rms = float(np.sqrt(np.mean(audio * audio)) + 1e-6)
        audio *= (1.0 - strength * 0.35) + (ref_rms / audio_rms) * (strength * 0.35)

        if pitch_follow > 0:
            # Light prosody imitation: borrow the reference amplitude contour.
            frame = max(128, int(sample_rate * 0.045))
            env = np.sqrt(np.convolve(ref * ref, np.ones(frame, dtype=np.float32) / frame, mode="same"))
            if env.size != audio.size:
                env = np.interp(np.linspace(0, env.size - 1, audio.size), np.arange(env.size), env).astype(np.float32)
            env_peak = float(np.max(env)) if env.size else 0.0
            if env_peak > 0:
                env = 0.75 + 0.45 * (env / env_peak)
                audio = audio * (1.0 - pitch_follow * 0.35) + (audio * env) * (pitch_follow * 0.35)

        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak * 0.86
        return audio.astype(np.float32)

    def generate(
        self,
        text,
        quality_profile,
        voice,
        emotion,
        speed,
        expression_strength,
        breath_volume,
        output_sample_rate,
        use_gpu,
        reference_audio=None,
        reference_strength=0.0,
        pitch_follow=0.20,
        timbre_follow=0.45,
    ):
        import numpy as np
        import torch

        if quality_profile == "24GB quality":
            use_gpu = bool(use_gpu and torch.cuda.is_available())
            if reference_audio is not None and reference_strength == 0:
                reference_strength = 0.55
            expression_strength = max(float(expression_strength), 0.62)
            breath_volume = max(float(breath_volume), 0.30)
        else:
            use_gpu = False
            reference_strength = min(float(reference_strength), 0.55)

        voice_code = self.VOICES.get(voice, "af_bella")
        emotion_speed = {
            "calm": 0.94,
            "whisper": 0.88,
            "excited": 1.10,
            "tired": 0.82,
            "hurt": 0.90,
            "combat_bark": 1.14,
            "cinematic_narrator": 0.93,
        }.get(emotion, 1.0)
        final_speed = max(0.65, min(1.45, float(speed) * emotion_speed))

        tokens = self._tokenize_script(text or "")
        if emotion == "hurt" and not any(kind in {"sigh", "gasp"} for kind, _ in tokens):
            tokens.insert(0, ("gasp", None))
        elif emotion == "tired" and not any(kind == "sigh" for kind, _ in tokens):
            tokens.insert(0, ("sigh", None))

        chunks = []
        processed = []
        sample_rate = 24000
        for kind, value in tokens:
            if kind == "text":
                speech, sample_rate = self._speak_chunk(value, voice_code, final_speed, use_gpu)
                chunks.append(speech)
                processed.append(value)
            elif kind == "pause":
                chunks.append(self._vocal_fx("pause", sample_rate, float(value), breath_volume))
                processed.append(f"[pause:{int(float(value) * 1000)}]")
            else:
                chunks.append(self._vocal_fx(kind, sample_rate, expression_strength, breath_volume))
                processed.append(f"[{kind}]")

        if not chunks:
            chunks = [np.zeros(int(sample_rate * 0.25), dtype=np.float32)]
        audio = np.concatenate(chunks).astype(np.float32)
        audio = self._post_process(audio, sample_rate, emotion, expression_strength)
        audio = self._match_reference_voice(audio, sample_rate, reference_audio, reference_strength, pitch_follow, timbre_follow)
        audio = self._resample(audio, sample_rate, int(output_sample_rate))

        waveform = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ({"waveform": waveform, "sample_rate": int(output_sample_rate)}, " ".join(processed))


NODE_CLASS_MAPPINGS = {
    "OmniPromptToMIDI": OmniPromptToMIDI,
    "OmniAITextToMIDI": OmniAITextToMIDI,
    "OmniStrictMIDIFromPrompt": OmniStrictMIDIFromPrompt,
    "OmniMIDIToGameAudio": OmniMIDIToGameAudio,
    "OmniSaveMIDI": OmniSaveMIDI,
    "OmniStableAudioOpen": OmniStableAudioOpen,
    "OmniExpressiveLocalTTS": OmniExpressiveLocalTTS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniPromptToMIDI": "Omni Prompt To MIDI",
    "OmniAITextToMIDI": "Omni AI Text2MIDI",
    "OmniStrictMIDIFromPrompt": "Omni Strict MIDI From Prompt",
    "OmniMIDIToGameAudio": "Omni MIDI To Game Audio",
    "OmniSaveMIDI": "Omni Save MIDI",
    "OmniStableAudioOpen": "Omni Stable Audio Open",
    "OmniExpressiveLocalTTS": "Omni Expressive Local TTS",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
