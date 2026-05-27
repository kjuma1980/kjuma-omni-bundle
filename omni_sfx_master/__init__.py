import json
import math
import os
import random
import re
import time
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import folder_paths


DEFAULT_SAMPLE_LIBRARY = r"G:\Archivos para seleccionar\Sonidos"
ROOT_DIR = os.path.join(folder_paths.models_dir, "omni_sfx_master")
DATASET_DIR = os.path.join(ROOT_DIR, "datasets")
MANIFEST_DIR = os.path.join(ROOT_DIR, "manifests")
TRAINING_RUNS_DIR = os.path.join(ROOT_DIR, "training_runs")
CONFIG_DIR = os.path.join(ROOT_DIR, "configs")

for _path in (DATASET_DIR, MANIFEST_DIR, TRAINING_RUNS_DIR, CONFIG_DIR):
    os.makedirs(_path, exist_ok=True)


def _force_local_hf_cache():
    hf_home = os.path.join(folder_paths.models_dir, "huggingface")
    hub_cache = os.path.join(hf_home, "hub")
    datasets_cache = os.path.join(hf_home, "datasets")
    os.makedirs(hf_home, exist_ok=True)
    os.makedirs(hub_cache, exist_ok=True)
    os.makedirs(datasets_cache, exist_ok=True)
    token_path = os.path.join(hf_home, "token")
    if os.path.isdir(token_path):
        token_path = os.path.join(hf_home, "token.txt")
    if not os.path.exists(token_path):
        Path(token_path).write_text("", encoding="utf-8")

    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_CACHE"] = hub_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = hub_cache
    os.environ["HF_DATASETS_CACHE"] = datasets_cache
    os.environ["TRANSFORMERS_CACHE"] = os.path.join(hf_home, "transformers")
    os.environ["HF_TOKEN_PATH"] = token_path
    try:
        import huggingface_hub.constants as hf_constants

        hf_constants.HF_HOME = hf_home
        hf_constants.HF_HUB_CACHE = hub_cache
        hf_constants.HUGGINGFACE_HUB_CACHE = hub_cache
        hf_constants.HF_TOKEN_PATH = token_path
    except Exception:
        pass


SFX_CATEGORIES = [
    "ui_confirm",
    "ui_error",
    "impact",
    "explosion",
    "magic",
    "footstep",
    "door",
    "weapon",
    "creature",
    "ambient_loop",
    "transition",
    "whoosh",
    "pickup",
    "generic",
]

STRICT_SFX_POSITIVE = (
    "professional game sound effect only, foley and designed audio asset, no human performer, "
    "no vocals, no speech, no lyrics, no singing, no announcer, no narrator, no spoken words, "
    "non-musical one-shot sound design, clean transient, dry usable asset"
)

STRICT_SFX_NEGATIVE = (
    "voice, voices, human voice, speech, talking, speaking, words, lyrics, vocal, vocals, "
    "singing, singer, choir, chant, chanting, hum, humming, whisper, whispering, narrator, "
    "announcer, dialogue, conversation, crowd, applause, song, music track, melody, beat, drums, "
    "rap, radio, podcast, interview, language, syllables, phonemes"
)


CATEGORY_PRESETS = {
    "ui_confirm": {
        "duration": 0.8,
        "prompt": "short polished positive game UI confirmation sound, crisp transient, clean bell-like tone, satisfying feedback, no melody bed",
        "negative": "voice, speech, vocals, long music, noisy, harsh, distorted, clipped, muddy, low quality",
        "prefix": "sfx/ui/confirm",
    },
    "ui_error": {
        "duration": 0.9,
        "prompt": "short polished negative game UI error sound, soft warning chirp, clean transient, readable feedback, no speech",
        "negative": "voice, speech, vocals, long music, comedy horn, harsh distortion, clipping, noise floor",
        "prefix": "sfx/ui/error",
    },
    "impact": {
        "duration": 1.6,
        "prompt": "cinematic game impact sound, strong transient, layered thud, short debris tail, punchy low end, clean mix",
        "negative": "voice, speech, vocals, music, long ambience, weak transient, clipping, distorted low quality",
        "prefix": "sfx/impact/hit",
    },
    "explosion": {
        "duration": 3.5,
        "prompt": "game explosion sound effect, explosive transient, deep boom, debris crackle, controlled cinematic tail, high quality",
        "negative": "voice, speech, vocals, music, siren, excessive reverb, clipping, low quality, muddy",
        "prefix": "sfx/explosion/blast",
    },
    "magic": {
        "duration": 3.0,
        "prompt": "fantasy magic spell sound effect, sparkling particles, rising shimmer, clean magical impact, polished game audio",
        "negative": "voice, speech, lyrics, long song, harsh noise, clipping, distorted, muddy, low quality",
        "prefix": "sfx/magic/spell",
    },
    "footstep": {
        "duration": 0.7,
        "prompt": "single clean game footstep sound effect, clear contact transient, natural material texture, dry close perspective",
        "negative": "voice, speech, music, multiple footsteps, long ambience, clipping, low quality",
        "prefix": "sfx/footstep/step",
    },
    "door": {
        "duration": 2.2,
        "prompt": "game door creak sound effect, wooden hinge movement, close perspective, clean mechanical detail, short natural tail",
        "negative": "voice, speech, music, long ambience, distorted, clipped, noisy, low quality",
        "prefix": "sfx/door/creak",
    },
    "weapon": {
        "duration": 1.2,
        "prompt": "game weapon sound effect, sharp attack, metallic detail, punchy body, clean transient, polished mix",
        "negative": "voice, speech, vocals, long music, weak attack, clipping, distorted, low quality",
        "prefix": "sfx/weapon/action",
    },
    "creature": {
        "duration": 2.5,
        "prompt": "creature sound effect for game, organic texture, expressive growl, clean close recording style, no human words",
        "negative": "speech, human words, lyrics, music, noisy, clipping, low quality, excessive reverb",
        "prefix": "sfx/creature/vocal",
    },
    "ambient_loop": {
        "duration": 12.0,
        "prompt": "seamless game ambience loop, stable background texture, natural motion, no obvious beginning or ending, clean loopable bed",
        "negative": "voice, speech, vocals, melody, sudden impact, one-shot transient, clipping, low quality, silence",
        "prefix": "sfx/ambient/loop",
    },
    "transition": {
        "duration": 2.0,
        "prompt": "game transition sound effect, smooth riser into soft impact, polished motion, clean stereo image",
        "negative": "voice, speech, vocals, long music, harsh noise, clipping, low quality",
        "prefix": "sfx/transition/sweep",
    },
    "whoosh": {
        "duration": 1.4,
        "prompt": "clean game whoosh sound effect, fast air movement, crisp pass-by, controlled tail, polished transient",
        "negative": "voice, speech, vocals, music, noisy, clipping, low quality",
        "prefix": "sfx/whoosh/passby",
    },
    "pickup": {
        "duration": 0.8,
        "prompt": "short item pickup game sound effect, bright positive sparkle, clean attack, satisfying reward cue, no melody bed",
        "negative": "voice, speech, vocals, long music, harsh, clipping, low quality",
        "prefix": "sfx/pickup/item",
    },
    "generic": {
        "duration": 2.0,
        "prompt": "high quality polished game sound effect, clean transient, usable asset, no speech, no music bed",
        "negative": "voice, speech, vocals, lyrics, long song, low quality, distorted, clipped, muddy, silence",
        "prefix": "sfx/generic/sound",
    },
}


def _safe_name(text):
    text = re.sub(r"[^A-Za-z0-9_.\-\\/]+", "_", str(text or "").strip())
    text = text.replace("\\", "/").strip("/")
    return text or "omni_sfx"


def _find_end_of_clip(clip, threshold=1e-4):
    if clip.ndim == 1:
        mono = clip.abs()
    else:
        mono = clip.abs().sum(dim=0)
    active = torch.nonzero(mono > threshold, as_tuple=False)
    if active.numel() == 0:
        return clip.shape[-1]
    return int(active[-1].item()) + 1


def _to_audio_tensor(data):
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    arr = arr.T
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def _load_audio(path, target_sample_rate=None, max_seconds=None):
    info = sf.info(path)
    frames = info.frames
    if max_seconds:
        frames = min(frames, int(float(max_seconds) * info.samplerate))
    data, sr = sf.read(path, frames=frames, always_2d=True, dtype="float32")
    tensor = _to_audio_tensor(data)
    if target_sample_rate and int(sr) != int(target_sample_rate):
        try:
            import torchaudio.functional as TAF

            tensor = TAF.resample(tensor, int(sr), int(target_sample_rate))
            sr = int(target_sample_rate)
        except Exception:
            pass
    return {"waveform": tensor.unsqueeze(0), "sample_rate": int(sr)}


def _audio_stats(path, max_analysis_seconds=20.0):
    info = sf.info(path)
    frames = min(info.frames, int(float(max_analysis_seconds) * info.samplerate))
    if frames <= 0:
        return None
    data, _sr = sf.read(path, frames=frames, always_2d=True, dtype="float32")
    if data.size == 0:
        return None
    mono = np.mean(data, axis=1)
    abs_mono = np.abs(mono)
    peak = float(np.max(abs_mono)) if abs_mono.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    if mono.size > 1:
        zcr = float(np.mean(np.abs(np.diff(np.signbit(mono)).astype(np.float32))))
        onset = float(np.max(np.abs(np.diff(mono)))) if mono.size > 1 else 0.0
    else:
        zcr = 0.0
        onset = 0.0
    duration = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0
    return {
        "path": str(path),
        "filename": os.path.basename(path),
        "duration": duration,
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "peak": peak,
        "rms": rms,
        "zcr": zcr,
        "onset": onset,
        "bytes": int(os.path.getsize(path)),
    }


def _infer_category(item):
    name = (item.get("filename", "") + " " + item.get("path", "")).lower()
    for key in SFX_CATEGORIES:
        if key != "generic" and key.replace("_", " ") in name:
            return key
    duration = float(item.get("duration", 0.0))
    rms = float(item.get("rms", 0.0))
    onset = float(item.get("onset", 0.0))
    if duration < 1.1 and onset > 0.15:
        return "ui_confirm" if rms < 0.18 else "impact"
    if duration < 1.3:
        return "footstep" if rms < 0.15 else "pickup"
    if duration > 8.0 and rms < 0.22:
        return "ambient_loop"
    if duration > 2.5 and rms > 0.16:
        return "explosion"
    if 1.0 <= duration <= 3.0 and onset > 0.1:
        return "weapon"
    return "generic"


def _caption_for_item(item):
    category = item.get("category", "generic")
    duration = float(item.get("duration", 0.0))
    energy = "quiet" if item.get("rms", 0.0) < 0.06 else "medium energy" if item.get("rms", 0.0) < 0.18 else "loud"
    transient = "sharp transient" if item.get("onset", 0.0) > 0.15 else "soft onset"
    loop = "loopable ambience" if category == "ambient_loop" or duration > 8.0 else "one shot"
    return f"{category.replace('_', ' ')} sound effect, {energy}, {transient}, {loop}, {duration:.2f} seconds"


class OmniSFXPromptDirector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "description": ("STRING", {"multiline": True, "default": "short magical fire impact for a fantasy game"}),
                "category": (SFX_CATEGORIES, {"default": "magic"}),
                "style": ("STRING", {"default": "high quality polished video game sound design"}),
                "duration_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.1}),
                "intensity": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "loopable": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 0xFFFFFFFF}),
                "strict_no_voice": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "INT", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "negative_prompt", "duration_seconds", "duration_int", "filename_prefix", "sfx_report")
    FUNCTION = "direct"
    CATEGORY = "Omni-IA/SFX Master"

    def direct(self, description, category, style, duration_override, intensity, loopable, seed, strict_no_voice=True):
        preset = CATEGORY_PRESETS.get(category, CATEGORY_PRESETS["generic"])
        duration = float(duration_override) if float(duration_override) > 0 else float(preset["duration"])
        duration = max(0.2, min(60.0, duration))
        if strict_no_voice and not loopable and category not in ("ambient_loop",):
            duration = min(duration, 4.0)
        intent = "seamless loop, no obvious start or end" if loopable else "single clean one-shot asset"
        strict_positive = f", {STRICT_SFX_POSITIVE}" if strict_no_voice else ""
        prompt = (
            f"{description.strip()}, {preset['prompt']}, {style.strip()}, "
            f"{intent}, intensity {float(intensity):.2f}, game-ready SFX, clean mix{strict_positive}"
        )
        negative = preset["negative"]
        if strict_no_voice:
            negative = f"{negative}, {STRICT_SFX_NEGATIVE}"
        if loopable:
            negative += ", hard ending, sudden transient, one shot impact"
        filename_prefix = _safe_name(preset["prefix"])
        report = (
            f"category: {category}\n"
            f"duration_seconds: {duration:.2f}\n"
            f"loopable: {loopable}\n"
            f"seed: {seed}\n"
            f"prompt: {prompt}\n"
            f"negative_prompt: {negative}"
        )
        return (prompt, negative, float(duration), int(math.ceil(duration)), filename_prefix, report)


class OmniOGGSampleIndex:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sample_library_path": ("STRING", {"default": DEFAULT_SAMPLE_LIBRARY}),
                "max_samples": ("INT", {"default": 2500, "min": 1, "max": 200000}),
                "max_analysis_seconds": ("FLOAT", {"default": 20.0, "min": 0.5, "max": 120.0, "step": 0.5}),
                "rebuild_cache": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("OMNI_SFX_INDEX", "STRING", "STRING")
    RETURN_NAMES = ("sample_index", "manifest_path", "report")
    FUNCTION = "index"
    CATEGORY = "Omni-IA/SFX Master"

    def index(self, sample_library_path, max_samples, max_analysis_seconds, rebuild_cache):
        root = os.path.abspath(sample_library_path)
        if not os.path.isdir(root):
            return ({"items": [], "root": root}, "", f"Sample library not found: {root}")

        cache_name = "ogg_index_" + hashlib.md5(root.encode("utf-8")).hexdigest()[:12] + ".jsonl"
        manifest_path = os.path.join(MANIFEST_DIR, cache_name)
        items = []
        if os.path.isfile(manifest_path) and not rebuild_cache:
            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            return (
                {"items": items, "root": root, "manifest_path": manifest_path},
                manifest_path,
                f"Loaded cached OGG index: {len(items)} samples\n{manifest_path}",
            )

        paths = []
        for base, _dirs, files in os.walk(root):
            for filename in files:
                if filename.lower().endswith(".ogg"):
                    paths.append(os.path.join(base, filename))
                    if len(paths) >= int(max_samples):
                        break
            if len(paths) >= int(max_samples):
                break

        for path in paths:
            try:
                item = _audio_stats(path, max_analysis_seconds=max_analysis_seconds)
                if item:
                    item["category"] = _infer_category(item)
                    item["caption"] = _caption_for_item(item)
                    item["tags"] = [item["category"], "ogg_reference", "game_sfx"]
                    items.append(item)
                else:
                    items.append({
                        "path": path,
                        "filename": os.path.basename(path),
                        "error": "empty or unreadable audio",
                        "category": "generic",
                    })
            except Exception as exc:
                items.append({"path": path, "filename": os.path.basename(path), "error": str(exc), "category": "generic"})

        with open(manifest_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        counts = {}
        for item in items:
            counts[item.get("category", "generic")] = counts.get(item.get("category", "generic"), 0) + 1
        report = f"Indexed {len(items)} OGG samples from {root}\nmanifest: {manifest_path}\n" + json.dumps(counts, indent=2)
        return ({"items": items, "root": root, "manifest_path": manifest_path}, manifest_path, report)


class OmniSFXReferencePicker:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sample_index": ("OMNI_SFX_INDEX",),
                "category": (SFX_CATEGORIES, {"default": "magic"}),
                "target_duration": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 120.0, "step": 0.1}),
                "reference_count": ("INT", {"default": 2, "min": 0, "max": 8}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 0xFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("OMNI_SFX_REFERENCES", "STRING")
    RETURN_NAMES = ("references", "report")
    FUNCTION = "pick"
    CATEGORY = "Omni-IA/SFX Master"

    def pick(self, sample_index, category, target_duration, reference_count, seed):
        items = list((sample_index or {}).get("items", []))
        items = [item for item in items if item.get("path") and not item.get("error")]
        rng = random.Random(int(seed))
        if not items or int(reference_count) <= 0:
            return ({"items": []}, "No references selected.")

        def score(item):
            cat_bonus = 0.0 if item.get("category") == category else 2.5
            duration_score = abs(float(item.get("duration", 0.0)) - float(target_duration)) / max(1.0, float(target_duration))
            energy_score = abs(float(item.get("rms", 0.0)) - 0.12)
            return cat_bonus + duration_score + energy_score + rng.random() * 0.05

        selected = sorted(items, key=score)[: int(reference_count)]
        report = "Selected references:\n" + "\n".join(
            f"- {item.get('category')} | {item.get('duration', 0):.2f}s | {item.get('filename')}" for item in selected
        )
        return ({"items": selected}, report)


class OmniSFXProceduralDesigner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "category": (SFX_CATEGORIES, {"default": "magic"}),
                "duration_seconds": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 120.0, "step": 0.1}),
                "intensity": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 0xFFFFFFFF}),
                "sample_rate": ("INT", {"default": 48000, "min": 8000, "max": 192000}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "design"
    CATEGORY = "Omni-IA/SFX Master"

    def design(self, category, duration_seconds, intensity, seed, sample_rate):
        sr = int(sample_rate)
        duration = max(0.1, float(duration_seconds))
        frames = max(1, int(duration * sr))
        rng = np.random.default_rng(int(seed))
        t = torch.linspace(0.0, duration, frames, dtype=torch.float32)
        x = torch.zeros(frames, dtype=torch.float32)
        power = 0.25 + float(intensity) * 0.85

        def exp_env(decay=5.0, attack_ms=4.0):
            env = torch.exp(-t * decay)
            attack = max(1, int(sr * attack_ms / 1000.0))
            env[:attack] *= torch.linspace(0.0, 1.0, attack)
            return env

        def noise():
            return torch.from_numpy(rng.standard_normal(frames).astype(np.float32))

        def tone(freq, phase=0.0):
            return torch.sin(2.0 * math.pi * float(freq) * t + float(phase))

        cat = str(category)
        if cat in ("ui_confirm", "pickup"):
            env = exp_env(9.0, 2.0)
            x += tone(880) * env
            x += tone(1320) * torch.roll(env, int(sr * 0.055)) * 0.55
            x += noise() * env * 0.04
        elif cat == "ui_error":
            env = exp_env(7.0, 2.0)
            x += tone(220) * env * 0.8
            x += tone(185) * env * 0.5
            x += noise() * env * 0.05
        elif cat in ("impact", "footstep"):
            env = exp_env(8.0, 1.0)
            drop = torch.sin(2.0 * math.pi * (95.0 - 60.0 * torch.clamp(t / max(duration, 0.1), 0, 1)) * t)
            x += drop * env * 1.1
            x += noise() * exp_env(18.0, 0.4) * 0.35
        elif cat == "explosion":
            env = exp_env(2.3, 0.8)
            low = torch.sin(2.0 * math.pi * (58.0 - 35.0 * torch.clamp(t / max(duration, 0.1), 0, 1)) * t)
            rumble = torch.cumsum(noise(), dim=0)
            rumble = rumble / max(float(rumble.abs().max().item()), 1e-6)
            x += low * env * 1.2
            x += rumble * env * 0.55
            x += noise() * exp_env(5.0, 0.5) * 0.25
        elif cat == "magic":
            rise = torch.clamp(t / max(duration * 0.45, 0.01), 0, 1)
            tail = torch.exp(-torch.clamp(t - duration * 0.35, min=0.0) * 2.2)
            env = torch.minimum(rise, tail)
            for _ in range(9):
                freq = rng.uniform(650.0, 4200.0)
                phase = rng.uniform(0.0, math.tau)
                wobble = 1.0 + 0.008 * torch.sin(2.0 * math.pi * rng.uniform(2.0, 8.0) * t)
                x += torch.sin(2.0 * math.pi * freq * wobble * t + phase) * env * rng.uniform(0.05, 0.13)
            x += noise() * env * 0.06
            x += tone(130) * exp_env(7.5, 1.0) * 0.35
        elif cat in ("whoosh", "transition"):
            center = duration * 0.45
            env = torch.exp(-torch.square((t - center) / max(duration * 0.22, 0.01)))
            sweep = torch.sin(2.0 * math.pi * (180.0 + 1800.0 * torch.clamp(t / duration, 0, 1)) * t)
            x += noise() * env * 0.45
            x += sweep * env * 0.22
        elif cat in ("weapon", "door"):
            env = exp_env(10.0, 0.7)
            x += noise() * env * 0.22
            for freq in (380, 740, 1170, 1880):
                x += tone(freq, rng.uniform(0, math.tau)) * env * 0.13
        elif cat == "ambient_loop":
            base = torch.cumsum(noise(), dim=0)
            base = base / max(float(base.abs().max().item()), 1e-6)
            slow = 0.65 + 0.35 * torch.sin(2.0 * math.pi * 0.11 * t)
            x += base * slow * 0.35
            x += tone(92) * 0.08
        else:
            env = exp_env(5.0, 2.0)
            x += noise() * env * 0.25
            x += tone(240) * env * 0.3

        x *= power
        fade = min(int(sr * 0.015), frames)
        if fade > 1:
            x[:fade] *= torch.linspace(0.0, 1.0, fade)
            x[-fade:] *= torch.linspace(1.0, 0.0, fade)
        peak = float(x.abs().max().item()) if x.numel() else 0.0
        if peak > 0:
            x = x / peak * 0.86
        stereo = torch.stack([x, x], dim=0).unsqueeze(0)
        report = f"Procedural no-voice SFX: {cat}, {duration:.2f}s, {sr} Hz"
        return ({"waveform": stereo.clamp(-1, 1), "sample_rate": sr}, report)


class OmniStableSFXGenerator:
    MODEL_CACHE = {}

    @classmethod
    def INPUT_TYPES(cls):
        stable_audio_dir = os.path.join(folder_paths.models_dir, "stable_audio_open")
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": CATEGORY_PRESETS["magic"]["prompt"]}),
                "negative_prompt": ("STRING", {"multiline": True, "default": CATEGORY_PRESETS["magic"]["negative"]}),
                "duration_seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 3600.0, "step": 0.1}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 500}),
                "cfg_scale": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "sampler_type": (["dpmpp-3m-sde", "dpmpp-2m-sde", "k-heun", "k-dpmpp-2s-ancestral", "k-dpm-2", "k-dpm-fast"], {"default": "dpmpp-3m-sde"}),
                "load_local_model": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "local_model_path": ("STRING", {"default": stable_audio_dir}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "generate"
    CATEGORY = "Omni-IA/SFX Master"

    def _load_model(self, load_local_model, local_model_path):
        _force_local_hf_cache()
        import json as _json
        from stable_audio_tools import create_model_from_config, get_pretrained_model
        from stable_audio_tools.models.utils import load_ckpt_state_dict

        key = ("local" if load_local_model else "hf", os.path.abspath(local_model_path or ""))
        if key in self.MODEL_CACHE:
            return self.MODEL_CACHE[key]

        def find_local_files(preferred_dir):
            candidates = []
            if preferred_dir:
                candidates.append(os.path.abspath(preferred_dir))
            hf_root = os.path.join(
                folder_paths.models_dir,
                "huggingface",
                "hub",
                "models--stabilityai--stable-audio-open-1.0",
                "snapshots",
            )
            if os.path.isdir(hf_root):
                for name in os.listdir(hf_root):
                    candidates.append(os.path.join(hf_root, name))

            checkpoints_model = os.path.join(folder_paths.models_dir, "checkpoints", "stable-audio-open-1.0.safetensors")
            snapshot_config = None
            for candidate in candidates:
                config = os.path.join(candidate, "model_config.json")
                if os.path.isfile(config):
                    snapshot_config = config
                    break

            for candidate in candidates:
                model_file = os.path.join(candidate, "model.safetensors")
                config_file = os.path.join(candidate, "model_config.json")
                if os.path.isfile(model_file) and os.path.isfile(config_file):
                    return model_file, config_file

            if os.path.isfile(checkpoints_model) and snapshot_config:
                return checkpoints_model, snapshot_config

            return None, None

        if load_local_model:
            model_file, config_file = find_local_files(local_model_path)
            if not model_file or not config_file or not os.path.isfile(model_file) or not os.path.isfile(config_file):
                print(
                    "OmniStableSFXGenerator: local Stable Audio files were not found in "
                    f"{local_model_path}; falling back to Hugging Face cache/pretrained loader."
                )
                model, model_config = get_pretrained_model("stabilityai/stable-audio-open-1.0")
                self.MODEL_CACHE[key] = (model, model_config)
                return model, model_config
            print(f"OmniStableSFXGenerator: loading local Stable Audio model: {model_file}")
            with open(config_file, "r", encoding="utf-8") as f:
                model_config = _json.load(f)
            model = create_model_from_config(model_config)
            model.load_state_dict(load_ckpt_state_dict(model_file))
        else:
            model, model_config = get_pretrained_model("stabilityai/stable-audio-open-1.0")
        self.MODEL_CACHE[key] = (model, model_config)
        return model, model_config

    def generate(self, prompt, negative_prompt, duration_seconds, seed, steps, cfg_scale, sampler_type, load_local_model, local_model_path=None):
        from einops import rearrange
        from stable_audio_tools.inference.generation import generate_diffusion_cond

        model, model_config = self._load_model(bool(load_local_model), local_model_path or os.path.join(folder_paths.models_dir, "stable_audio_open"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        sample_rate = int(model_config["sample_rate"])
        max_sample_size = int(model_config["sample_size"])
        total_seconds = max(0.2, min(float(duration_seconds), 3600.0))
        max_segment_seconds = max(1.0, float(max_sample_size) / float(sample_rate))
        segments = []
        remaining = total_seconds
        start = 0.0
        index = 0
        while remaining > 0.001:
            seg_seconds = min(remaining, max_segment_seconds)
            sample_size = max(1, min(max_sample_size, int(sample_rate * seg_seconds)))
            conditioning = [{
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seconds_start": int(start),
                "seconds_total": int(math.ceil(total_seconds)),
            }]
            with torch.inference_mode():
                segment = generate_diffusion_cond(
                    model,
                    steps=int(steps),
                    cfg_scale=float(cfg_scale),
                    conditioning=conditioning,
                    sample_size=sample_size,
                    sigma_min=0.3,
                    sigma_max=500,
                    sampler_type=str(sampler_type),
                    seed=int(seed) + index,
                    device=device,
                )
            segment = rearrange(segment, "b d n -> d (b n)").to(torch.float32).detach().cpu()
            segments.append(segment[..., :sample_size])
            remaining -= seg_seconds
            start += seg_seconds
            index += 1
        output = torch.cat(segments, dim=-1)
        peak = float(output.abs().max().item()) if output.numel() else 0.0
        if peak > 1.0:
            output = output / peak
        audio = {"waveform": output.unsqueeze(0), "sample_rate": sample_rate}
        report = f"Generated Stable Audio SFX: {total_seconds:.2f}s, {sample_rate} Hz, segments={len(segments)}, device={device}"
        return (audio, report)


class OmniSFXLayerMixer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "generated_audio": ("AUDIO",),
                "references": ("OMNI_SFX_REFERENCES",),
                "reference_mix": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "reference_gain": ("FLOAT", {"default": -6.0, "min": -48.0, "max": 12.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "mix"
    CATEGORY = "Omni-IA/SFX Master"

    def mix(self, generated_audio, references, reference_mix, reference_gain):
        base = generated_audio["waveform"].detach().cpu().float()
        sr = int(generated_audio["sample_rate"])
        if base.dim() == 2:
            base = base.unsqueeze(0)
        out = base.clone()
        items = (references or {}).get("items", [])
        gain = float(10.0 ** (float(reference_gain) / 20.0)) * float(reference_mix)
        used = []
        for item in items:
            try:
                ref = _load_audio(item["path"], target_sample_rate=sr, max_seconds=out.shape[-1] / sr)["waveform"].float()
                if ref.shape[1] == 1 and out.shape[1] > 1:
                    ref = ref.repeat(1, out.shape[1], 1)
                if ref.shape[1] > out.shape[1]:
                    ref = ref[:, : out.shape[1], :]
                if ref.shape[-1] < out.shape[-1]:
                    ref = torch.nn.functional.pad(ref, (0, out.shape[-1] - ref.shape[-1]))
                ref = ref[..., : out.shape[-1]]
                ref_peak = float(ref.abs().max().item()) if ref.numel() else 0.0
                if ref_peak > 0:
                    ref = ref / ref_peak
                out = out + ref * gain
                used.append(item.get("filename", os.path.basename(item["path"])))
            except Exception:
                continue
        peak = float(out.abs().max().item()) if out.numel() else 0.0
        if peak > 1.0:
            out = out / peak
        return ({"waveform": out.clamp(-1, 1), "sample_rate": sr}, "Mixed references:\n" + "\n".join(used))


class OmniSFXReferenceForge:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "references": ("OMNI_SFX_REFERENCES",),
                "target_duration": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 120.0, "step": 0.1}),
                "sample_rate": ("INT", {"default": 48000, "min": 8000, "max": 192000}),
                "layer_count": ("INT", {"default": 2, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 0xFFFFFFFF}),
                "normalize_peak": ("BOOLEAN", {"default": True}),
                "peak_db": ("FLOAT", {"default": -1.0, "min": -24.0, "max": 0.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "forge"
    CATEGORY = "Omni-IA/SFX Master"

    def forge(self, references, target_duration, sample_rate, layer_count, seed, normalize_peak, peak_db):
        sr = int(sample_rate)
        total_frames = max(1, int(float(target_duration) * sr))
        out = torch.zeros(1, 2, total_frames, dtype=torch.float32)
        items = [item for item in (references or {}).get("items", []) if item.get("path")]
        rng = random.Random(int(seed))
        if not items:
            return ({"waveform": out, "sample_rate": sr}, "No references found. Output is silence.")

        selected = list(items)
        rng.shuffle(selected)
        selected = selected[: max(1, min(int(layer_count), len(selected)))]
        used = []
        for index, item in enumerate(selected):
            try:
                ref_audio = _load_audio(item["path"], target_sample_rate=sr, max_seconds=max(float(target_duration), 0.5))
                ref = ref_audio["waveform"].detach().cpu().float()
                if ref.dim() == 2:
                    ref = ref.unsqueeze(0)
                if ref.shape[1] == 1:
                    ref = ref.repeat(1, 2, 1)
                elif ref.shape[1] > 2:
                    ref = ref[:, :2, :]
                ref = ref[..., :total_frames]
                if ref.shape[-1] < total_frames:
                    repeat_count = int(math.ceil(total_frames / max(1, ref.shape[-1])))
                    ref = ref.repeat(1, 1, repeat_count)[..., :total_frames]
                ref_peak = float(ref.abs().max().item()) if ref.numel() else 0.0
                if ref_peak > 0:
                    ref = ref / ref_peak
                if len(selected) > 1 and index > 0:
                    offset = rng.randint(0, max(0, int(total_frames * 0.18)))
                    ref = torch.nn.functional.pad(ref[..., : max(1, total_frames - offset)], (offset, 0))[..., :total_frames]
                weight = 1.0 if index == 0 else 0.35 / float(index)
                out = out + ref * weight
                used.append(item.get("filename", os.path.basename(item["path"])))
            except Exception as exc:
                used.append(f"skipped {item.get('filename', item.get('path'))}: {exc}")

        fade_in = min(int(sr * 0.005), total_frames)
        fade_out = min(int(sr * 0.035), total_frames)
        if fade_in > 1:
            out[..., :fade_in] *= torch.linspace(0.0, 1.0, fade_in)
        if fade_out > 1:
            out[..., -fade_out:] *= torch.linspace(1.0, 0.0, fade_out)
        peak = float(out.abs().max().item()) if out.numel() else 0.0
        if normalize_peak and peak > 0:
            target = float(10.0 ** (float(peak_db) / 20.0))
            out = out * (target / peak)
        report = (
            f"Reference-forged SFX: {float(target_duration):.2f}s, {sr} Hz\n"
            "Used references:\n" + "\n".join(f"- {name}" for name in used)
        )
        return ({"waveform": out.clamp(-1, 1), "sample_rate": sr}, report)


class OmniSFXFinisher:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "normalize_peak": ("BOOLEAN", {"default": True}),
                "peak_db": ("FLOAT", {"default": -1.0, "min": -24.0, "max": 0.0, "step": 0.1}),
                "trim_silence_tail": ("BOOLEAN", {"default": True}),
                "fade_in_ms": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5000.0, "step": 1.0}),
                "fade_out_ms": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 10000.0, "step": 1.0}),
                "channel_mode": (["keep", "mono", "stereo"], {"default": "keep"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "finish"
    CATEGORY = "Omni-IA/SFX Master"

    def finish(self, audio, normalize_peak, peak_db, trim_silence_tail, fade_in_ms, fade_out_ms, channel_mode):
        waveform = audio["waveform"].detach().cpu().float()
        sr = int(audio["sample_rate"])
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        if channel_mode == "mono":
            waveform = waveform.mean(dim=1, keepdim=True)
        elif channel_mode == "stereo" and waveform.shape[1] == 1:
            waveform = waveform.repeat(1, 2, 1)
        if trim_silence_tail:
            end = _find_end_of_clip(waveform[0])
            waveform = waveform[..., :end]
        fade_in = int(float(fade_in_ms) * sr / 1000.0)
        fade_out = int(float(fade_out_ms) * sr / 1000.0)
        if fade_in > 1:
            fade = torch.linspace(0.0, 1.0, min(fade_in, waveform.shape[-1]))
            waveform[..., : fade.numel()] *= fade
        if fade_out > 1:
            fade = torch.linspace(1.0, 0.0, min(fade_out, waveform.shape[-1]))
            waveform[..., -fade.numel() :] *= fade
        if normalize_peak:
            peak = float(waveform.abs().max().item()) if waveform.numel() else 0.0
            target = float(10.0 ** (float(peak_db) / 20.0))
            if peak > 0:
                waveform = waveform * (target / peak)
        return ({"waveform": waveform.clamp(-1, 1), "sample_rate": sr}, f"Finished SFX: {waveform.shape[-1] / sr:.2f}s, {sr} Hz")


class OmniSFXSaveWAV:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.output_type = "output"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "sfx/omni_sfx"}),
                "bit_depth": (["PCM_24", "FLOAT", "PCM_16", "PCM_32"], {"default": "PCM_24"}),
            },
            "optional": {
                "output_directory": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "saved_path")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Omni-IA/SFX Master"

    def save(self, audio, filename_prefix, bit_depth="PCM_24", output_directory=""):
        output_root = output_directory if output_directory and os.path.isabs(output_directory) else os.path.join(self.output_dir, output_directory or "")
        output_root = os.path.abspath(output_root)
        os.makedirs(output_root, exist_ok=True)
        full_outdir, base_fname, count, subdir, _prefix = folder_paths.get_save_image_path(_safe_name(filename_prefix), output_root)
        waveform = audio["waveform"].detach().cpu().float()
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        sample_rate = int(audio["sample_rate"])
        results = []
        paths = []
        for clip in waveform:
            data = clip.transpose(0, 1).contiguous().numpy()
            if str(bit_depth).startswith("PCM"):
                data = np.clip(data, -1.0, 1.0)
            filename = f"{base_fname}_{count:05}_.wav"
            full_path = os.path.join(full_outdir, filename)
            sf.write(full_path, data, sample_rate, subtype=bit_depth, format="WAV")
            results.append({"filename": filename, "format": "audio/wav", "subfolder": subdir, "type": self.output_type})
            paths.append(full_path)
            count += 1
        return {"ui": {"audio": results}, "result": (audio, "\n".join(paths))}


class OmniSFXDatasetBuilder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sample_index": ("OMNI_SFX_INDEX",),
                "dataset_name": ("STRING", {"default": "omni_sfx_samples"}),
                "write_training_config": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("manifest_path", "training_config_path", "report")
    FUNCTION = "build"
    CATEGORY = "Omni-IA/SFX Master/Training"

    def build(self, sample_index, dataset_name, write_training_config):
        safe_dataset_name = _safe_name(dataset_name).replace("/", "_")
        manifest_path = os.path.join(DATASET_DIR, f"{safe_dataset_name}.jsonl")
        items = [item for item in (sample_index or {}).get("items", []) if item.get("path") and not item.get("error")]
        with open(manifest_path, "w", encoding="utf-8") as f:
            for item in items:
                row = dict(item)
                row["caption_editable"] = row.get("caption") or _caption_for_item(row)
                row["training_ready"] = True
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        config_path = ""
        if write_training_config:
            config_path = os.path.join(CONFIG_DIR, f"{safe_dataset_name}_training_ready.json")
            config = {
                "status": "ready_for_caption_review",
                "dataset_manifest": manifest_path,
                "sample_library_root": (sample_index or {}).get("root", ""),
                "recommended_next_step": "Review caption_editable fields before any LoRA/fine-tuning run.",
                "backend_priority": ["stable_audio_lora_if_available", "retrieval_reference_mixing"],
                "notes": [
                    "This config does not launch training automatically.",
                    "Opaque filenames require caption review for high quality fine-tuning.",
                    "Original OGG files are referenced read-only.",
                ],
            }
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        report = f"Dataset manifest ready: {len(items)} rows\n{manifest_path}\nTraining config: {config_path or 'not written'}"
        return (manifest_path, config_path, report)


NODE_CLASS_MAPPINGS = {
    "OmniSFXPromptDirector": OmniSFXPromptDirector,
    "OmniOGGSampleIndex": OmniOGGSampleIndex,
    "OmniSFXReferencePicker": OmniSFXReferencePicker,
    "OmniSFXProceduralDesigner": OmniSFXProceduralDesigner,
    "OmniStableSFXGenerator": OmniStableSFXGenerator,
    "OmniSFXLayerMixer": OmniSFXLayerMixer,
    "OmniSFXReferenceForge": OmniSFXReferenceForge,
    "OmniSFXFinisher": OmniSFXFinisher,
    "OmniSFXSaveWAV": OmniSFXSaveWAV,
    "OmniSFXDatasetBuilder": OmniSFXDatasetBuilder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniSFXPromptDirector": "Omni SFX Prompt Director",
    "OmniOGGSampleIndex": "Omni OGG Sample Index",
    "OmniSFXReferencePicker": "Omni SFX Reference Picker",
    "OmniSFXProceduralDesigner": "Omni SFX Procedural Designer",
    "OmniStableSFXGenerator": "Omni Stable SFX Generator",
    "OmniSFXLayerMixer": "Omni SFX Layer Mixer",
    "OmniSFXReferenceForge": "Omni SFX Reference Forge",
    "OmniSFXFinisher": "Omni SFX Finisher",
    "OmniSFXSaveWAV": "Omni SFX Save WAV",
    "OmniSFXDatasetBuilder": "Omni SFX Dataset Builder",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
