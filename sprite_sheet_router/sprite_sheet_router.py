"""
Sprite Sheet Backend Router — one node, one dropdown.

Cloud providers (HTTP API):
  - gemini              (gemini-2.5-flash-image-preview "Nano Banana")
  - gemini_3_pro        (gemini-3-pro-image-preview)
  - openai_gpt_image    (gpt-image-1)
  - bfl_kontext_pro     (BFL flux-kontext-pro)
  - ideogram_v3         (Ideogram V3 Turbo)
  - stability_sd35      (Stability SD 3.5 Large)

Local tiers (require optional model/clip/vae inputs):
  - flux_kontext_fp8        (24 GB)
  - flux_kontext_gguf_q4    (8 GB GGUF)
  - qwen_image_edit         (16 GB)
  - juggernaut_sdxl_lightning (6 GB, 4 steps SDXL)

Ollama integration:
  - When ollama_enabled=True, the prompt is first refined by a local LLM
    via Ollama before being sent to the image model.

If `mode == "cloud"`: the local model/clip/vae inputs are ignored.
If `mode == "local"`: the api_key is ignored. model+clip+vae MUST be connected.
"""
import base64
import io
import json
import os
import time
import traceback

import numpy as np
import requests
import torch
from PIL import Image

import folder_paths
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.sd

CLOUD_PROVIDERS = [
    "gemini",
    "gemini_3_pro",
    "openai_gpt_image",
    "bfl_kontext_pro",
    "ideogram_v3",
    "stability_sd35",
]

LOCAL_TIERS = [
    "flux_kontext_fp8",
    "flux_kontext_gguf_q4",
    "qwen_image_edit",
    "juggernaut_sdxl_lightning",
]

ASPECT_RATIOS = ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"]
RESOLUTIONS = ["1K", "2K", "4K"]
RESPONSE_MODALITIES = ["IMAGE+TEXT", "IMAGE", "TEXT"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    """ComfyUI IMAGE tensor (B,H,W,3) float [0..1] -> PIL Image."""
    if image_tensor.ndim == 4:
        image_tensor = image_tensor[0]
    arr = (image_tensor.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL Image -> ComfyUI IMAGE tensor (1,H,W,3) float [0..1]."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_b64_png(image_tensor: torch.Tensor) -> str:
    img = tensor_to_pil(image_tensor)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def b64_to_tensor(b64: str) -> torch.Tensor:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return pil_to_tensor(img)


def bytes_to_tensor(raw: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return pil_to_tensor(img)


def resolve_api_key(provider: str, explicit: str) -> str:
    if explicit:
        return explicit
    env_map = {
        "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "gemini_3_pro": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "openai_gpt_image": ["OPENAI_API_KEY"],
        "bfl_kontext_pro": ["BFL_API_KEY"],
        "ideogram_v3": ["IDEOGRAM_API_KEY"],
        "stability_sd35": ["STABILITY_API_KEY", "STABILITY_KEY"],
    }
    for k in env_map.get(provider, []):
        if os.environ.get(k):
            return os.environ[k]
    return ""


def resolution_to_pixels(resolution: str) -> int:
    """Convert resolution label to pixel dimension."""
    return {"1K": 1024, "2K": 2048, "4K": 4096}.get(resolution, 2048)


# ---------------------------------------------------------------------------
# Ollama integration — local LLM prompt refinement
# ---------------------------------------------------------------------------
def call_ollama(prompt: str, system_prompt: str, ollama_url: str, ollama_model: str) -> str:
    """Send prompt + system_prompt to a local Ollama instance and return the refined prompt."""
    url = f"{ollama_url}/api/generate"
    body = {
        "model": ollama_model,
        "system": system_prompt,
        "prompt": prompt,
        "stream": False,
    }
    try:
        resp = requests.post(url, json=body, timeout=120)
        if resp.status_code >= 400:
            print(f"[SpriteSheetRouter] Ollama HTTP {resp.status_code}: {resp.text[:300]}")
            print("[SpriteSheetRouter] Falling back to original prompt.")
            return prompt
        result = resp.json()
        refined = result.get("response", "").strip()
        if refined:
            print(f"[SpriteSheetRouter] Ollama refined prompt: '{refined[:100]}...'")
            return refined
        print("[SpriteSheetRouter] Ollama returned empty response, using original prompt.")
        return prompt
    except requests.exceptions.ConnectionError:
        print(f"[SpriteSheetRouter] Ollama not reachable at {ollama_url}. Using original prompt.")
        return prompt
    except Exception as e:
        print(f"[SpriteSheetRouter] Ollama error: {e}. Using original prompt.")
        return prompt


# ---------------------------------------------------------------------------
# Cloud provider implementations
# ---------------------------------------------------------------------------
def call_gemini(image_tensor: torch.Tensor, prompt: str, api_key: str, model: str,
                aspect_ratio: str = "1:1", resolution: str = "2K",
                response_modalities: str = "IMAGE+TEXT", system_prompt: str = "") -> torch.Tensor:
    if not api_key:
        raise RuntimeError(
            "Gemini API key required. Provide via the 'api_key' widget "
            "or set the GEMINI_API_KEY environment variable."
        )

    image_b64 = tensor_to_b64_png(image_tensor)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    # Parse response modalities
    modalities = []
    if "IMAGE" in response_modalities:
        modalities.append("IMAGE")
    if "TEXT" in response_modalities:
        modalities.append("TEXT")
    if not modalities:
        modalities = ["IMAGE"]

    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {"responseModalities": modalities},
    }

    # Add system instruction if provided
    if system_prompt.strip():
        body["systemInstruction"] = {
            "parts": [{"text": system_prompt}]
        }

    resp = requests.post(url, headers=headers, json=body, timeout=180)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {json.dumps(data)[:500]}")
    parts = candidates[0].get("content", {}).get("parts", [])
    for p in parts:
        inline = p.get("inlineData") or p.get("inline_data")
        if inline and inline.get("data"):
            return b64_to_tensor(inline["data"])
    raise RuntimeError(f"Gemini returned no image: {json.dumps(data)[:500]}")


def call_openai_gpt_image(image_tensor: torch.Tensor, prompt: str, api_key: str,
                          resolution: str = "2K") -> torch.Tensor:
    if not api_key:
        raise RuntimeError("OpenAI API key required (api_key widget or OPENAI_API_KEY env).")

    img_pil = tensor_to_pil(image_tensor)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)

    # Map resolution to OpenAI sizes
    size_map = {"1K": "1024x1024", "2K": "1024x1024", "4K": "1024x1024"}
    size = size_map.get(resolution, "1024x1024")

    url = "https://api.openai.com/v1/images/edits"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"image[]": ("ref.png", buf, "image/png")}
    data = {
        "model": "gpt-image-1",
        "prompt": prompt,
        "n": "1",
        "size": size,
    }
    resp = requests.post(url, headers=headers, files=files, data=data, timeout=180)
    if resp.status_code >= 400:
        raise RuntimeError(f"OpenAI HTTP {resp.status_code}: {resp.text[:500]}")
    out = resp.json()
    entry = (out.get("data") or [{}])[0]
    if entry.get("b64_json"):
        return b64_to_tensor(entry["b64_json"])
    if entry.get("url"):
        return bytes_to_tensor(requests.get(entry["url"], timeout=60).content)
    raise RuntimeError(f"OpenAI returned no image: {json.dumps(out)[:500]}")


def call_bfl_kontext_pro(image_tensor: torch.Tensor, prompt: str, api_key: str,
                         aspect_ratio: str = "1:1") -> torch.Tensor:
    if not api_key:
        raise RuntimeError("BFL API key required (api_key widget or BFL_API_KEY env).")

    image_b64 = tensor_to_b64_png(image_tensor)
    create_url = "https://api.bfl.ai/v1/flux-kontext-pro"
    headers = {"x-key": api_key, "Content-Type": "application/json"}
    body = {
        "prompt": prompt,
        "input_image": image_b64,
        "aspect_ratio": aspect_ratio,
        "output_format": "png",
    }
    create = requests.post(create_url, headers=headers, json=body, timeout=120)
    if create.status_code >= 400:
        raise RuntimeError(f"BFL create HTTP {create.status_code}: {create.text[:500]}")
    job = create.json()
    job_id = job.get("id")
    poll_url = job.get("polling_url") or f"https://api.bfl.ai/v1/get_result?id={job_id}"

    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(2)
        r = requests.get(poll_url, headers=headers, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"BFL poll HTTP {r.status_code}: {r.text[:300]}")
        result = r.json()
        status = result.get("status")
        if status == "Ready":
            img_url = (result.get("result") or {}).get("sample")
            if not img_url:
                raise RuntimeError(f"BFL Ready but no sample URL: {result}")
            return bytes_to_tensor(requests.get(img_url, timeout=60).content)
        if status in ("Error", "Failed", "Content Moderated"):
            raise RuntimeError(f"BFL failed: {result}")
    raise RuntimeError("BFL timed out after 180s")


def call_ideogram_v3(image_tensor: torch.Tensor, prompt: str, api_key: str,
                     aspect_ratio: str = "1:1") -> torch.Tensor:
    if not api_key:
        raise RuntimeError("Ideogram API key required (api_key widget or IDEOGRAM_API_KEY env).")

    # Ideogram uses "1x1" format instead of "1:1"
    ideo_ratio = aspect_ratio.replace(":", "x")

    img_pil = tensor_to_pil(image_tensor)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)
    url = "https://api.ideogram.ai/v1/ideogram-v3/remix"
    headers = {"Api-Key": api_key}
    files = {"image": ("ref.png", buf, "image/png")}
    data = {
        "prompt": prompt,
        "aspect_ratio": ideo_ratio,
        "rendering_speed": "DEFAULT",
        "image_weight": "70",
    }
    resp = requests.post(url, headers=headers, files=files, data=data, timeout=180)
    if resp.status_code >= 400:
        raise RuntimeError(f"Ideogram HTTP {resp.status_code}: {resp.text[:500]}")
    out = resp.json()
    entry = (out.get("data") or [{}])[0]
    if entry.get("url"):
        return bytes_to_tensor(requests.get(entry["url"], timeout=60).content)
    raise RuntimeError(f"Ideogram returned no image: {json.dumps(out)[:500]}")


def call_stability_sd35(image_tensor: torch.Tensor, prompt: str, api_key: str,
                        aspect_ratio: str = "1:1") -> torch.Tensor:
    if not api_key:
        raise RuntimeError("Stability API key required (api_key widget or STABILITY_API_KEY env).")

    img_pil = tensor_to_pil(image_tensor)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)
    url = "https://api.stability.ai/v2beta/stable-image/control/style"
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "image/*"}
    files = {"image": ("ref.png", buf, "image/png")}
    data = {
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "fidelity": "0.5",
        "output_format": "png",
    }
    resp = requests.post(url, headers=headers, files=files, data=data, timeout=180)
    if resp.status_code >= 400:
        raise RuntimeError(f"Stability HTTP {resp.status_code}: {resp.text[:500]}")
    return bytes_to_tensor(resp.content)


# ---------------------------------------------------------------------------
# Local: Flux Kontext sampling chain
# ---------------------------------------------------------------------------
def run_flux_kontext_local(reference_image, prompt, seed, model, clip, vae,
                          steps=20, cfg=1.0, sampler="euler", scheduler="simple"):
    """Mirror the official Flux Kontext sampling chain (encode ref -> reference_latent -> ksampler -> decode)."""
    from nodes import CLIPTextEncode, VAEEncode, VAEDecode, KSampler, ConditioningZeroOut
    import node_helpers

    pos_cond = CLIPTextEncode().encode(clip, prompt)[0]
    neg_cond = ConditioningZeroOut().zero_out(pos_cond)[0]

    enc_latent = VAEEncode().encode(vae, reference_image)[0]

    # Inline ReferenceLatent logic (V3 node in comfy_extras.nodes_edit_model)
    pos_with_ref = node_helpers.conditioning_set_values(
        pos_cond, {"reference_latents": [enc_latent["samples"]]}, append=True
    )

    out = KSampler().sample(
        model, seed, steps, cfg, sampler, scheduler,
        pos_with_ref, neg_cond, enc_latent, denoise=1.0
    )[0]

    image = VAEDecode().decode(vae, out)[0]
    return image


def run_sdxl_local(reference_image, prompt, seed, model, clip, vae,
                  steps=6, cfg=2.0, sampler="dpmpp_sde", scheduler="sgm_uniform", denoise=0.7):
    """img2img on SDXL Lightning (or Flux dev fp8) — encode ref -> ksampler with denoise<1 -> decode."""
    from nodes import CLIPTextEncode, VAEEncode, VAEDecode, KSampler

    pos_cond = CLIPTextEncode().encode(clip, prompt)[0]
    neg_cond = CLIPTextEncode().encode(clip, "blurry, deformed, low quality, watermark")[0]

    enc_latent = VAEEncode().encode(vae, reference_image)[0]

    out = KSampler().sample(
        model, seed, steps, cfg, sampler, scheduler,
        pos_cond, neg_cond, enc_latent, denoise=denoise
    )[0]

    image = VAEDecode().decode(vae, out)[0]
    return image


LOCAL_DISPATCH = {
    "flux_kontext_fp8": run_flux_kontext_local,
    "flux_kontext_gguf_q4": run_flux_kontext_local,
    "qwen_image_edit": run_flux_kontext_local,           # qwen-edit follows the same reference_latent pattern
    "juggernaut_sdxl_lightning": lambda *a, **kw: run_sdxl_local(*a, **kw, steps=4, cfg=1.5),
}


ANIMATION_ACTIONS = {
    "attack": (
        "attack animation",
        "top-left wind-up or anticipation, top-right attack in motion, "
        "bottom-left impact or full extension, bottom-right recovery pose"
    ),
    "jump": (
        "jump animation",
        "top-left crouch anticipation, top-right rising into the air, "
        "bottom-left apex at highest point, bottom-right landing or recovery"
    ),
    "idle": (
        "idle or breathing animation",
        "top-left neutral standing pose, top-right subtle inhale or body lift, "
        "bottom-left full breath or slight posture change, bottom-right return to neutral"
    ),
    "walk": (
        "walk cycle animation moving to the right",
        "top-left right leg forward, top-right passing pose, "
        "bottom-left left leg forward, bottom-right passing pose returning to loop"
    ),
}


def build_animation_sheet_prompt(action_key: str, user_prompt: str, style_policy: str,
                                 background_color: str, allow_pixel_art_only: bool = False) -> str:
    action_name, frame_plan = ANIMATION_ACTIONS[action_key]
    style_clause = {
        "preserve_input": (
            "Preserve the exact visual style of the reference image: medium, rendering style, "
            "line quality, shading, material feel, proportions, colors, outfit, silhouette, and camera perspective."
        ),
        "game_asset": (
            "Create a polished game-ready asset while preserving the character identity, outfit, silhouette, "
            "colors, proportions, and camera perspective from the reference image."
        ),
        "pixel_art": (
            "Convert the character into clean game-ready pixel art while preserving identity, outfit, colors, "
            "silhouette, and proportions from the reference image."
        ),
    }.get(style_policy, "")
    pixel_guard = "" if allow_pixel_art_only else (
        "Do not force pixel art unless the reference image is already pixel art or the user prompt explicitly asks for it. "
    )
    extra = user_prompt.strip()
    if extra:
        extra = f"\nAdditional user direction: {extra}"
    return (
        f"Create a 4-frame {action_name} sprite sheet of the same single subject from the reference image.\n\n"
        f"{style_clause}\n"
        f"{pixel_guard}"
        "Arrange the 4 frames in a perfect 2x2 grid. The subject must be centered in each quadrant, "
        "with consistent scale and no cropped body parts. Use a solid, perfectly uniform chromakey "
        f"background color {background_color}. No shadows, gradients, texture, or lighting variation in the background. "
        "No black borders, no grid lines, no separators between frames. Keep only one subject, no duplicate characters, "
        "no text, no watermark, no labels.\n\n"
        f"Frame plan: {frame_plan}.\n"
        "The output must be a complete animation sheet, not a single pose."
        f"{extra}"
    )


def dispatch_provider(reference_image, prompt, seed, mode, cloud_provider, local_tier,
                      aspect_ratio, resolution, response_modalities, system_prompt,
                      api_key="", model=None, clip=None, vae=None):
    if mode == "cloud":
        key = resolve_api_key(cloud_provider, api_key)
        if cloud_provider in ("gemini", "gemini_3_pro"):
            gemini_model = {
                "gemini": "gemini-2.5-flash-image-preview",
                "gemini_3_pro": "gemini-3-pro-image-preview",
            }[cloud_provider]
            return call_gemini(reference_image, prompt, key, gemini_model,
                               aspect_ratio=aspect_ratio, resolution=resolution,
                               response_modalities=response_modalities,
                               system_prompt=system_prompt)
        if cloud_provider == "openai_gpt_image":
            return call_openai_gpt_image(reference_image, prompt, key, resolution=resolution)
        if cloud_provider == "bfl_kontext_pro":
            return call_bfl_kontext_pro(reference_image, prompt, key, aspect_ratio=aspect_ratio)
        if cloud_provider == "ideogram_v3":
            return call_ideogram_v3(reference_image, prompt, key, aspect_ratio=aspect_ratio)
        if cloud_provider == "stability_sd35":
            return call_stability_sd35(reference_image, prompt, key, aspect_ratio=aspect_ratio)
        raise RuntimeError(f"Unknown cloud provider: {cloud_provider}")

    if model is None or clip is None or vae is None:
        raise RuntimeError(
            "Local mode requires MODEL + CLIP + VAE inputs. Connect local loaders before running."
        )
    fn = LOCAL_DISPATCH.get(local_tier)
    if fn is None:
        raise RuntimeError(f"Unknown local tier: {local_tier}")
    return fn(reference_image, prompt, seed, model, clip, vae)


# ---------------------------------------------------------------------------
# The router node
# ---------------------------------------------------------------------------
class SpriteSheetBackendRouter:
    """One node, one dropdown. Dispatch to cloud APIs or local samplers.
    Includes Gemini-compatible fields (aspect_ratio, resolution, response_modalities,
    system_prompt) and optional Ollama local LLM prompt refinement."""

    CATEGORY = "SpriteSheet"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "walk cycle 4-frame sprite sheet 2x2 grid, chromakey green #00FF00 background, same character identity",
                }),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2 ** 31 - 1}),
                "control_after_generate": (["fixed", "increment", "decrement", "randomize"], {"default": "fixed"}),
                "mode": (["cloud", "local"], {"default": "cloud"}),
                "cloud_provider": (CLOUD_PROVIDERS, {"default": "gemini"}),
                "local_tier": (LOCAL_TIERS, {"default": "flux_kontext_fp8"}),
                # --- Gemini-compatible generation settings ---
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
                "resolution": (RESOLUTIONS, {"default": "2K"}),
                "response_modalities": (RESPONSE_MODALITIES, {"default": "IMAGE+TEXT"}),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": (
                        "You are an expert image-generation engine. You must ALWAYS produce an image.\n"
                        "Interpret all user input—regardless of format, intent, or abstraction—as literal "
                        "visual directives for image composition.\n"
                        "If a prompt is conversational or lacks specific visual details, you must creatively "
                        "invent a concrete visual scenario that depicts the concept.\n"
                        "Prioritize generating the visual representation above any text, formatting, or "
                        "conversational requests."
                    ),
                }),
                # --- Ollama local LLM ---
                "ollama_enabled": ("BOOLEAN", {"default": False}),
                "ollama_url": ("STRING", {"default": "http://localhost:11434", "multiline": False}),
                "ollama_model": ("STRING", {"default": "llama3.2", "multiline": False}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
        }

    def execute(self, reference_image, prompt, seed, control_after_generate,
                mode, cloud_provider, local_tier,
                aspect_ratio, resolution, response_modalities, system_prompt,
                ollama_enabled, ollama_url, ollama_model,
                api_key="", model=None, clip=None, vae=None):
        try:
            # --- Ollama prompt refinement (if enabled) ---
            active_prompt = prompt
            if ollama_enabled:
                print(f"[SpriteSheetRouter] Sending prompt to Ollama ({ollama_model})...")
                active_prompt = call_ollama(prompt, system_prompt, ollama_url, ollama_model)

            if mode == "cloud":
                print(f"[SpriteSheetRouter] cloud={cloud_provider}  aspect={aspect_ratio}  "
                      f"res={resolution}  modalities={response_modalities}  seed={seed}")
                out = dispatch_provider(
                    reference_image, active_prompt, seed, mode, cloud_provider, local_tier,
                    aspect_ratio, resolution, response_modalities,
                    system_prompt if not ollama_enabled else "",
                    api_key=api_key, model=model, clip=clip, vae=vae
                )
            else:
                # Local mode
                print(f"[SpriteSheetRouter] local={local_tier}  prompt='{active_prompt[:60]}...'  seed={seed}")
                out = dispatch_provider(
                    reference_image, active_prompt, seed, mode, cloud_provider, local_tier,
                    aspect_ratio, resolution, response_modalities, system_prompt,
                    api_key=api_key, model=model, clip=clip, vae=vae
                )
            return (out,)
        except Exception as e:
            traceback.print_exc()
            raise


class OmniAnimationSheetGenerator:
    CATEGORY = "SpriteSheet"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("attack_sheet", "jump_sheet", "idle_sheet", "walk_sheet", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "user_direction": ("STRING", {
                    "multiline": True,
                    "default": "Preserve the original style and character design. Create clean game animation sheets.",
                }),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2 ** 31 - 1}),
                "mode": (["local", "cloud"], {"default": "local"}),
                "cloud_provider": (CLOUD_PROVIDERS, {"default": "gemini"}),
                "local_tier": (LOCAL_TIERS, {"default": "qwen_image_edit"}),
                "style_policy": (["preserve_input", "game_asset", "pixel_art"], {"default": "preserve_input"}),
                "background_color": ("STRING", {"default": "#00FF00"}),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
                "resolution": (RESOLUTIONS, {"default": "2K"}),
                "response_modalities": (RESPONSE_MODALITIES, {"default": "IMAGE+TEXT"}),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": (
                        "You are an expert animation spritesheet generator. Always output an image. "
                        "Follow the requested 2x2 layout exactly."
                    ),
                }),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
        }

    def generate(self, reference_image, user_direction, seed, mode, cloud_provider, local_tier,
                 style_policy, background_color, aspect_ratio, resolution, response_modalities,
                 system_prompt, api_key="", model=None, clip=None, vae=None):
        outputs = []
        reports = []
        for offset, action in enumerate(("attack", "jump", "idle", "walk")):
            prompt = build_animation_sheet_prompt(
                action, user_direction, style_policy, background_color,
                allow_pixel_art_only=(style_policy == "pixel_art")
            )
            action_seed = int(seed) + offset * 1009
            print(f"[OmniAnimationSheetGenerator] {action} via {mode}/{local_tier if mode == 'local' else cloud_provider}")
            image = dispatch_provider(
                reference_image, prompt, action_seed, mode, cloud_provider, local_tier,
                aspect_ratio, resolution, response_modalities, system_prompt,
                api_key=api_key, model=model, clip=clip, vae=vae
            )
            outputs.append(image)
            reports.append(f"{action}: seed={action_seed}\n{prompt}")
        return (*outputs, "\n\n---\n\n".join(reports))


NODE_CLASS_MAPPINGS = {
    "SpriteSheetBackendRouter": SpriteSheetBackendRouter,
    "OmniAnimationSheetGenerator": OmniAnimationSheetGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SpriteSheetBackendRouter": "Sprite Sheet Backend Router 🎯",
    "OmniAnimationSheetGenerator": "Omni Animation Sheet Generator",
}
