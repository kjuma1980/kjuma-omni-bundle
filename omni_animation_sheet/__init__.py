import math
import traceback
import base64
import io
import json

import numpy as np
import torch
from PIL import Image
import folder_paths


ANIMATIONS = {
    "attack": [
        "wind-up anticipation pose, preparing to attack",
        "attack in motion, weapon slash, punch, kick, magic cast, or energy strike that fits the character",
        "impact or full extension pose, strongest attack moment",
        "recovery pose after the attack, returning to stance",
    ],
    "jump": [
        "crouch anticipation pose, knees bent, preparing to jump",
        "rising upward into the air, ascending pose",
        "apex pose at the highest point of the jump",
        "landing or recovery pose after the jump",
    ],
    "idle": [
        "neutral idle standing pose",
        "subtle inhale or small body lift, idle breathing motion",
        "full breath or subtle posture change, still idle",
        "return to neutral idle standing pose",
    ],
    "walk": [
        "walk cycle pose, right leg forward and left leg back",
        "walk cycle passing pose, legs close together",
        "walk cycle pose, left leg forward and right leg back",
        "walk cycle passing pose returning to loop",
    ],
}

GEMINI_MASTER_PROMPTS = {
    "walk": """Create a 4-frame pixel art walk cycle sprite sheet of this character.

Arrange the 4 frames in a 2x2 grid on a uniform chromakey green color background. The character is walking to the right. Every element of the generated frame should fit inside the quadrant, with the central point of the character aligned with the central point of each quadrant.

CRITICAL CHROMAKEY REQUIREMENTS:
1. BACKGROUND: Solid, flat, uniform chromakey green color. Use EXACTLY hex color #00FF00 (RGB 0, 255, 0).
   The entire background must be this single pure green color with NO variation, NO gradients, NO shadows, NO lighting effects.
2. NO GREEN ON SUBJECT: The subject itself should NOT contain any green colors to avoid confusion with the chromakey.
   If the subject needs green, use a distinctly different shade like dark forest green or teal.
3. DO NOT GENERATE WITH BLACK BORDERS

Top row (frames 1-2):
Frame 1 (top-left): Right leg forward, left leg back - stride position
Frame 2 (top-right): Legs close together, passing/crossing - transition

Bottom row (frames 3-4):
Frame 3 (bottom-left): Left leg forward, right leg back - opposite stride
Frame 4 (bottom-right): Legs close together, passing/crossing - transition back

Each frame shows a different phase of the walking motion. This creates a smooth looping walk cycle.

Use detailed 32-bit pixel art style with proper shading and highlights. Same character design in all frames. Character facing right.""",
    "idle": """Create a 4-frame pixel art idle/breathing animation sprite sheet of this character.

Arrange the 4 frames in a 2x2 grid on a uniform chromakey green color background. The character is standing still but with subtle idle animation. Every element of the generated frame should fit inside the quadrant, with the central point of the character aligned with the central point of each quadrant.

CRITICAL CHROMAKEY REQUIREMENTS:
1. BACKGROUND: Solid, flat, uniform chromakey green color. Use EXACTLY hex color #00FF00 (RGB 0, 255, 0).
   The entire background must be this single pure green color with NO variation, NO gradients, NO shadows, NO lighting effects.
2. NO GREEN ON SUBJECT: The subject itself should NOT contain any green colors to avoid confusion with the chromakey.
   If the subject needs green, use a distinctly different shade like dark forest green or teal.
3. DO NOT GENERATE WITH BLACK BORDERS BETWEEN FRAMES

Top row (frames 1-2):
Frame 1 (top-left): Neutral standing pose - relaxed stance
Frame 2 (top-right): Slight inhale - chest/body rises subtly, maybe slight arm movement

Bottom row (frames 3-4):
Frame 3 (bottom-left): Full breath - slight upward posture
Frame 4 (bottom-right): Exhale - returning to neutral, slight settle

Keep movements SUBTLE - this is a gentle breathing/idle loop, not dramatic motion. Character should look alive but relaxed.

Use detailed 32-bit pixel art style with proper shading and highlights. Same character design in all frames. Character facing right.""",
    "jump": """Create a 4-frame pixel art jump animation sprite sheet of this character.

Arrange the 4 frames in a 2x2 grid on a uniform chromakey green color background. The character is jumping. Every element of the generated frame should fit inside the quadrant, with the central point of the character aligned with the central point of each quadrant.

CRITICAL CHROMAKEY REQUIREMENTS:
1. BACKGROUND: Solid, flat, uniform chromakey green color. Use EXACTLY hex color #00FF00 (RGB 0, 255, 0).
   The entire background must be this single pure green color with NO variation, NO gradients, NO shadows, NO lighting effects.
2. NO GREEN ON SUBJECT: The subject itself should NOT contain any green colors to avoid confusion with the chromakey.
   If the subject needs green, use a distinctly different shade like dark forest green or teal.
3. DO NOT GENERATE WITH BLACK BORDERS BETWEEN FRAMES

Top row (frames 1-2):
Frame 1 (top-left): Crouch/anticipation - character slightly crouched, knees bent, preparing to jump
Frame 2 (top-right): Rising - character in air, legs tucked up, arms up, ascending

Bottom row (frames 3-4):
Frame 3 (bottom-left): Apex/peak - character at highest point of jump, body stretched or tucked
Frame 4 (bottom-right): Landing - character landing, slight crouch to absorb impact

Use detailed 32-bit pixel art style with proper shading and highlights. Same character design in all frames. Character facing right.""",
    "attack": """Create a 4-frame pixel art attack animation sprite sheet of this character.

Arrange the 4 frames in a 2x2 grid on a uniform chromakey green color background. The character is performing an attack that fits their design - could be a sword slash, magic spell, punch, kick, or energy blast depending on what suits the character best. 
Every element of the generated frame should fit inside the quadrant, with the central point of the character aligned with the central point of each quadrant.

CRITICAL CHROMAKEY REQUIREMENTS:
1. BACKGROUND: Solid, flat, uniform chromakey green color. Use EXACTLY hex color #00FF00 (RGB 0, 255, 0).
   The entire background must be this single pure green color with NO variation, NO gradients, NO shadows, NO lighting effects.
2. NO GREEN ON SUBJECT: The subject itself should NOT contain any green colors to avoid confusion with the chromakey.
   If the subject needs green, use a distinctly different shade like dark forest green or teal.
3. DO NOT GENERATE WITH BLACK BORDERS BETWEEN FRAMES

Top row (frames 1-2):
Frame 1 (top-left): Wind-up/anticipation - character preparing to attack, pulling back weapon or gathering energy
Frame 2 (top-right): Attack in motion

Bottom row (frames 3-4):
Frame 3 (bottom-left): Impact/peak - maximum extension of attack, full power
Frame 4 (bottom-right): Recovery - returning to ready stance

Use detailed 32-bit pixel art style with proper shading and highlights. Same character design in all frames. Character facing right. Make the attack visually dynamic and exciting.""",
}

MASTER_NEGATIVE = (
    "different character, inconsistent character, random character, character redesign, changed outfit, changed colors, "
    "changed face, changed proportions, multiple characters, duplicate character, cropped body, missing limbs, extra limbs, "
    "different camera angle between frames, inconsistent scale, misaligned frames, not a 2x2 grid, wrong grid, black borders, "
    "frame dividers, text, labels, watermark, logo, noisy background, gradient background, shadows on chromakey background, "
    "non-uniform green, transparent background, clutter, low quality, blurry, deformed, bad anatomy"
)


def tensor_to_pil(image_tensor):
    if image_tensor.ndim == 4:
        image_tensor = image_tensor[0]
    arr = (image_tensor.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def pil_to_tensor(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def resize_image_tensor(image, width, height):
    pil = tensor_to_pil(image)
    pil = pil.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return pil_to_tensor(pil)


def build_frame_prompt(animation, frame_index, pose_text, user_direction, style_policy, chroma_color):
    style = {
        "preserve_input": (
            "Preserve the exact visual style of the reference image: same medium, rendering style, line quality, "
            "shading, proportions, materials, outfit, colors, silhouette, camera angle, and character identity."
        ),
        "game_asset": (
            "Create a polished game-ready animation frame while preserving the character identity, outfit, colors, "
            "silhouette, proportions, and camera angle from the reference image."
        ),
        "pixel_art": (
            "Create clean pixel art while preserving the character identity, outfit, colors, silhouette, proportions, "
            "and camera angle from the reference image."
        ),
    }.get(style_policy, "Preserve the reference image style and subject identity.")
    no_pixel = "" if style_policy == "pixel_art" else "Do not force pixel art unless the reference image is pixel art. "
    return (
        f"Create frame {frame_index + 1} of a 4-frame {animation} animation for the same single subject in the reference image. "
        f"Pose/action: {pose_text}. {style} {no_pixel}"
        f"Use a perfectly solid uniform chromakey background {chroma_color}. "
        "Full body or full object visible, centered, same scale as the other frames, no crop, no duplicate subjects, "
        "no text, no labels, no watermark, no border, no grid lines. "
        f"Additional direction: {user_direction.strip()}"
    )


class OmniAnimationMasterPrompts:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("attack_positive", "jump_positive", "idle_positive", "walk_positive", "negative_prompt")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "style_mode": (["gemini_exact_pixel_art", "preserve_input_style"], {"default": "preserve_input_style"}),
                "extra_identity_lock": ("STRING", {
                    "multiline": True,
                    "default": (
                        "Preserve the same reference character exactly: same identity, silhouette, outfit, colors, "
                        "materials, proportions, camera perspective, and rendering style across all four frames."
                    ),
                }),
                "negative_prompt": ("STRING", {"multiline": True, "default": MASTER_NEGATIVE}),
            }
        }

    def build(self, style_mode, extra_identity_lock, negative_prompt):
        prompts = []
        for key in ("attack", "jump", "idle", "walk"):
            prompt = GEMINI_MASTER_PROMPTS[key]
            if style_mode == "preserve_input_style":
                prompt = prompt.replace("pixel art ", "")
                prompt = prompt.replace("Use detailed 32-bit pixel art style with proper shading and highlights. ", "")
                prompt += (
                    "\n\nSTYLE REQUIREMENT: Do not force pixel art. Preserve the original image style unless the reference is pixel art."
                )
            prompt += f"\n\nIDENTITY LOCK: {extra_identity_lock.strip()}"
            prompts.append(prompt)
        return (*prompts, negative_prompt)


def make_sheet(frame_images, frame_size, chroma_color):
    w = int(frame_size)
    h = int(frame_size)
    sheet = Image.new("RGB", (w * 2, h * 2), chroma_color)
    positions = [(0, 0), (w, 0), (0, h), (w, h)]
    for image_tensor, pos in zip(frame_images, positions):
        frame = tensor_to_pil(image_tensor).resize((w, h), Image.Resampling.LANCZOS)
        sheet.paste(frame, pos)
    return pil_to_tensor(sheet)


def generate_local_img2img(reference_image, prompt, seed, model, clip, vae, width, height,
                           steps, cfg, sampler, scheduler, denoise, backend, negative_prompt=MASTER_NEGATIVE):
    from nodes import CLIPTextEncode, ConditioningZeroOut, KSampler, VAEEncode, VAEDecode

    ref = resize_image_tensor(reference_image, width, height)
    positive = CLIPTextEncode().encode(clip, prompt)[0]
    if backend == "reference_latent":
        import node_helpers

        negative = ConditioningZeroOut().zero_out(positive)[0]
        latent = VAEEncode().encode(vae, ref)[0]
        positive = node_helpers.conditioning_set_values(
            positive, {"reference_latents": [latent["samples"]]}, append=True
        )
        denoise_value = 1.0
    else:
        negative = CLIPTextEncode().encode(clip, negative_prompt)[0]
        latent = VAEEncode().encode(vae, ref)[0]
        denoise_value = float(denoise)

    sampled = KSampler().sample(
        model,
        int(seed),
        int(steps),
        float(cfg),
        sampler,
        scheduler,
        positive,
        negative,
        latent,
        denoise=denoise_value,
    )[0]
    return VAEDecode().decode(vae, sampled)[0]


def qwen_lora_names():
    names = ["none"]
    try:
        names.extend(folder_paths.get_filename_list("loras"))
    except Exception:
        pass
    return names


def qwen_default_lora():
    preferred = "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"
    names = qwen_lora_names()
    return preferred if preferred in names else names[0]


def image_tensor_to_png_base64(image_tensor):
    image = tensor_to_pil(image_tensor)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def image_from_base64(data):
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return pil_to_tensor(Image.open(io.BytesIO(raw)).convert("RGB"))


def image_from_url(url):
    import requests

    r = requests.get(url, timeout=180)
    r.raise_for_status()
    return pil_to_tensor(Image.open(io.BytesIO(r.content)).convert("RGB"))


def provider_canvas(aspect_ratio, resolution, custom_width, custom_height):
    if aspect_ratio == "custom" or resolution == "custom":
        return int(custom_width), int(custom_height)
    base = {
        "1K": 1024,
        "2K": 1536,
        "4K": 2048,
        "512px_fast": 512,
        "768px_fast": 768,
        "1024px_balanced": 1024,
    }.get(resolution, 1024)
    ratios = {
        "1:1": (1, 1),
        "16:9": (16, 9),
        "9:16": (9, 16),
        "4:3": (4, 3),
        "3:4": (3, 4),
    }
    rw, rh = ratios.get(aspect_ratio, (1, 1))
    if rw == rh:
        width = height = base
    elif rw > rh:
        width = base
        height = round(base * rh / rw)
    else:
        height = base
        width = round(base * rw / rh)
    return width - (width % 16), height - (height % 16)


class OmniHybridImageProvider:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "action_prompt": ("STRING", {"multiline": True, "default": GEMINI_MASTER_PROMPTS["walk"]}),
                "provider_model": ([
                    "gemini_cloud",
                    "openai_cloud",
                    "openart_cloud_endpoint",
                    "youart_cloud_endpoint",
                    "ollama_refine_then_local",
                    "anthropic_refine_then_local",
                    "fast_sdxl_local",
                    "qwen_quality_local_slow",
                ], {"default": "gemini_cloud"}),
                "seed": ("INT", {
                    "default": 1,
                    "min": 0,
                    "max": 18446744073709551615,
                }),
                "control_after_generate": (["fixed", "increment", "decrement", "randomize"], {"default": "fixed"}),
                "aspect_ratio": (["1:1", "16:9", "9:16", "4:3", "3:4", "custom"], {"default": "1:1"}),
                "resolution": (["1K", "2K", "4K", "512px_fast", "768px_fast", "1024px_balanced", "custom"], {"default": "2K"}),
                "output_mode": (["IMAGE+TEXT", "IMAGE"], {"default": "IMAGE+TEXT"}),
                "master_prompt": ("STRING", {
                    "multiline": True,
                    "default": (
                        "You are an expert image-generation engine. You must ALWAYS produce an image.\n"
                        "Interpret all user input-regardless of format, intent, or abstraction-as literal visual directives for image composition.\n"
                        "If a prompt is conversational or lacks specific visual details, creatively invent a concrete visual scenario that depicts the concept.\n"
                        "Prioritize generating the visual representation above any text, formatting, or conversational requests."
                    ),
                }),
                "gemini_api_key": ("STRING", {"default": ""}),
                "gemini_model": ("STRING", {"default": "gemini-3-pro-image-preview"}),
                "openai_api_key": ("STRING", {"default": ""}),
                "openai_model": ("STRING", {"default": "gpt-image-1"}),
                "openart_api_key": ("STRING", {"default": ""}),
                "openart_endpoint": ("STRING", {"default": "https://api.openart.ai/v1/images/generations"}),
                "youart_api_key": ("STRING", {"default": ""}),
                "youart_endpoint": ("STRING", {"default": ""}),
                "anthropic_api_key": ("STRING", {"default": ""}),
                "anthropic_model": ("STRING", {"default": "claude-3-5-sonnet-latest"}),
                "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
                "ollama_model": ("STRING", {"default": "llava"}),
                "local_steps": ("INT", {"default": 4, "min": 1, "max": 40}),
                "local_cfg": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 20.0, "step": 0.1}),
                "local_sampler": (["dpmpp_sde", "euler", "dpmpp_2m", "dpmpp_2m_sde"], {"default": "dpmpp_sde"}),
                "local_scheduler": (["karras", "simple", "sgm_uniform", "normal"], {"default": "karras"}),
                "local_denoise": ("FLOAT", {"default": 0.72, "min": 0.1, "max": 1.0, "step": 0.01}),
                "custom_width": ("INT", {"default": 1024, "min": 512, "max": 4096, "step": 16}),
                "custom_height": ("INT", {"default": 1024, "min": 512, "max": 4096, "step": 16}),
            },
            "optional": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
        }

    def _full_prompt(self, action_prompt, master_prompt):
        return f"{master_prompt.strip()}\n\n{action_prompt.strip()}"

    def _gemini(self, reference_image, prompt, api_key, model_name, aspect_ratio, resolution):
        if not api_key.strip():
            raise ValueError("gemini_api_key is empty.")
        import requests

        image_b64 = image_tensor_to_png_base64(reference_image)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key.strip()}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ]
            }],
            "generationConfig": {
                "responseModalities": ["IMAGE", "TEXT"],
            },
        }
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    return image_from_base64(inline["data"])
        raise RuntimeError(f"Gemini response did not include an image: {json.dumps(data)[:1000]}")

    def _openai(self, reference_image, prompt, api_key, model_name, width, height):
        if not api_key.strip():
            raise ValueError("openai_api_key is empty.")
        import requests

        image = tensor_to_pil(reference_image)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        size = "1024x1024" if width == height else "1536x1024"
        files = {"image": ("reference.png", buf, "image/png")}
        data = {"model": model_name, "prompt": prompt, "size": size}
        r = requests.post(
            "https://api.openai.com/v1/images/edits",
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            data=data,
            files=files,
            timeout=300,
        )
        r.raise_for_status()
        payload = r.json()
        item = payload["data"][0]
        if item.get("b64_json"):
            return image_from_base64(item["b64_json"])
        if item.get("url"):
            return image_from_url(item["url"])
        raise RuntimeError(f"OpenAI response did not include an image: {json.dumps(payload)[:1000]}")

    def _generic_cloud_endpoint(self, reference_image, prompt, api_key, endpoint, width, height, provider_name):
        if not api_key.strip():
            raise ValueError(f"{provider_name} api key is empty.")
        if not endpoint.strip():
            raise ValueError(f"{provider_name} endpoint is empty.")
        import requests

        payload = {
            "prompt": prompt,
            "image": image_tensor_to_png_base64(reference_image),
            "width": width,
            "height": height,
            "response_format": "b64_json",
        }
        r = requests.post(
            endpoint.strip(),
            headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
            json=payload,
            timeout=300,
        )
        r.raise_for_status()
        data = r.json()
        for key in ("b64_json", "image", "image_base64"):
            if data.get(key):
                return image_from_base64(data[key])
        if data.get("data") and isinstance(data["data"], list):
            item = data["data"][0]
            if item.get("b64_json"):
                return image_from_base64(item["b64_json"])
            if item.get("url"):
                return image_from_url(item["url"])
        if data.get("url"):
            return image_from_url(data["url"])
        raise RuntimeError(f"{provider_name} response did not include a supported image field.")

    def _ollama_refine(self, reference_image, prompt, ollama_url, ollama_model):
        import requests

        image_b64 = image_tensor_to_png_base64(reference_image)
        payload = {
            "model": ollama_model,
            "prompt": (
                "Rewrite this as a concise, production-ready image generation prompt that preserves identity "
                "from the reference and creates a 2x2 animation sheet. Return only the prompt.\n\n" + prompt
            ),
            "images": [image_b64],
            "stream": False,
        }
        r = requests.post(ollama_url.rstrip("/") + "/api/generate", json=payload, timeout=180)
        r.raise_for_status()
        return r.json().get("response", "").strip() or prompt

    def _anthropic_refine(self, reference_image, prompt, api_key, model_name):
        if not api_key.strip():
            raise ValueError("anthropic_api_key is empty.")
        import requests

        image_b64 = image_tensor_to_png_base64(reference_image)
        payload = {
            "model": model_name,
            "max_tokens": 1200,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                    {"type": "text", "text": "Rewrite as a concise image-generation prompt for a 2x2 animation sheet. Return only the prompt.\n\n" + prompt},
                ],
            }],
        }
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key.strip(),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=180,
        )
        r.raise_for_status()
        data = r.json()
        texts = [p.get("text", "") for p in data.get("content", []) if p.get("type") == "text"]
        return "\n".join(texts).strip() or prompt

    def _local(self, reference_image, prompt, provider_model, seed, width, height,
               local_steps, local_cfg, local_sampler, local_scheduler, local_denoise, model=None, clip=None, vae=None):
        if model is None or clip is None or vae is None:
            raise ValueError("Local providers require model, clip, and vae inputs from a loader node.")
        if provider_model == "qwen_quality_local_slow":
            return generate_qwen_edit_sheet(
                reference_image, prompt, seed, model, clip, vae, width, height,
                local_steps, local_cfg, local_sampler, local_scheduler, 1.0, 3.0
            )
        return generate_local_img2img(
            reference_image, prompt, seed, model, clip, vae, width, height,
            local_steps, local_cfg, local_sampler, local_scheduler, local_denoise,
            "img2img", negative_prompt=MASTER_NEGATIVE
        )

    def generate(self, reference_image, action_prompt, provider_model, seed, control_after_generate,
                 aspect_ratio, resolution, output_mode, master_prompt, gemini_api_key, gemini_model,
                 openai_api_key, openai_model, openart_api_key, openart_endpoint, youart_api_key,
                 youart_endpoint, anthropic_api_key, anthropic_model, ollama_url, ollama_model,
                 local_steps, local_cfg, local_sampler, local_scheduler, local_denoise,
                 custom_width, custom_height, model=None, clip=None, vae=None):
        width, height = provider_canvas(aspect_ratio, resolution, custom_width, custom_height)
        prompt = self._full_prompt(action_prompt, master_prompt)
        report_provider = provider_model

        if provider_model == "gemini_cloud":
            image = self._gemini(reference_image, prompt, gemini_api_key, gemini_model, aspect_ratio, resolution)
        elif provider_model == "openai_cloud":
            image = self._openai(reference_image, prompt, openai_api_key, openai_model, width, height)
        elif provider_model == "openart_cloud_endpoint":
            image = self._generic_cloud_endpoint(reference_image, prompt, openart_api_key, openart_endpoint, width, height, "openart")
        elif provider_model == "youart_cloud_endpoint":
            image = self._generic_cloud_endpoint(reference_image, prompt, youart_api_key, youart_endpoint, width, height, "youart")
        elif provider_model == "ollama_refine_then_local":
            refined = self._ollama_refine(reference_image, prompt, ollama_url, ollama_model)
            image = self._local(reference_image, refined, "fast_sdxl_local", seed, width, height,
                                local_steps, local_cfg, local_sampler, local_scheduler, local_denoise, model, clip, vae)
            report_provider += " -> fast_sdxl_local"
        elif provider_model == "anthropic_refine_then_local":
            refined = self._anthropic_refine(reference_image, prompt, anthropic_api_key, anthropic_model)
            image = self._local(reference_image, refined, "fast_sdxl_local", seed, width, height,
                                local_steps, local_cfg, local_sampler, local_scheduler, local_denoise, model, clip, vae)
            report_provider += " -> fast_sdxl_local"
        else:
            image = self._local(reference_image, prompt, provider_model, seed, width, height,
                                local_steps, local_cfg, local_sampler, local_scheduler, local_denoise, model, clip, vae)

        report = (
            f"provider: {report_provider}\nseed: {seed}\ncontrol_after_generate: {control_after_generate}\n"
            f"aspect_ratio: {aspect_ratio}\nresolution: {resolution}\noutput_mode: {output_mode}\n"
            f"target_size: {width}x{height}\nlocal_steps: {local_steps}\nlocal_cfg: {local_cfg}"
        )
        return (image, report)


def build_qwen_sheet_prompt(positive_prompt, identity_strength, chroma_color):
    lock = (
        "Use the input image as the strict visual reference. Preserve the same character identity, outfit, colors, "
        "materials, silhouette, proportions, camera angle, line quality, rendering style, and main design details. "
        "Create one complete 2x2 animation sprite sheet, not a single pose and not four separate files. "
        f"Every quadrant must have the same centered subject scale on a perfectly flat {chroma_color} background. "
        "No black borders, no dividers, no text, no watermark, no extra characters."
    )
    if float(identity_strength) >= 0.75:
        lock += " Identity preservation is more important than creative variation."
    return f"{lock}\n\n{positive_prompt.strip()}"


def generate_qwen_edit_sheet(reference_image, prompt, seed, model, clip, vae, width, height,
                             steps, cfg, sampler, scheduler, denoise, aura_shift):
    from nodes import ConditioningZeroOut, KSampler, VAEDecode
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from custom_nodes.comfyui_starnodes.qwen.star_qwen_edit_plus_conditioner import StarQwenEditPlusConditioner

    width = int(width) - (int(width) % 8)
    height = int(height) - (int(height) % 8)
    latent = {"samples": torch.zeros([1, 4, height // 8, width // 8])}
    positive = StarQwenEditPlusConditioner().encode(clip, prompt, vae=vae, image1=reference_image)[0]
    negative = ConditioningZeroOut().zero_out(positive)[0]
    qwen_model = ModelSamplingAuraFlow().patch_aura(model, float(aura_shift))[0]
    sampled = KSampler().sample(
        qwen_model,
        int(seed),
        int(steps),
        float(cfg),
        sampler,
        scheduler,
        positive,
        negative,
        latent,
        denoise=float(denoise),
    )[0]
    return VAEDecode().decode(vae, sampled)[0]


class OmniQwenAnimationProvider:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("sheet", "report")

    _lora_cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "action_prompt": ("STRING", {"multiline": True, "default": GEMINI_MASTER_PROMPTS["walk"]}),
                "provider_model": ([
                    "qwen_image_edit_local",
                ], {"default": "qwen_image_edit_local"}),
                "seed": ("INT", {
                    "default": 1234,
                    "min": 0,
                    "max": 18446744073709551615,
                    "control_after_generate": True,
                }),
                "aspect_ratio": (["1:1", "16:9", "9:16", "4:3", "3:4", "custom"], {"default": "1:1"}),
                "resolution": ([
                    "1024px",
                    "1328px_qwen_native",
                    "2048px",
                    "3072px",
                    "4096px",
                    "custom",
                ], {"default": "1328px_qwen_native"}),
                "output_mode": (["IMAGE+TEXT", "IMAGE"], {"default": "IMAGE+TEXT"}),
                "master_prompt": ("STRING", {
                    "multiline": True,
                    "default": (
                        "You are an expert image-generation engine. You must ALWAYS produce an image. "
                        "Use the reference image as the identity lock and generate a usable animation sprite sheet."
                    ),
                }),
                "steps": ("INT", {"default": 8, "min": 1, "max": 80}),
                "cfg": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler": (["euler", "dpmpp_2m", "dpmpp_sde", "dpmpp_2m_sde"], {"default": "euler"}),
                "scheduler": (["simple", "sgm_uniform", "normal", "karras"], {"default": "simple"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 1.0, "step": 0.01}),
                "custom_width": ("INT", {"default": 1328, "min": 512, "max": 4096, "step": 16}),
                "custom_height": ("INT", {"default": 1328, "min": 512, "max": 4096, "step": 16}),
                "lora_name": (qwen_lora_names(), {"default": qwen_default_lora()}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "identity_strength": ("FLOAT", {"default": 0.92, "min": 0.0, "max": 1.0, "step": 0.01}),
                "aura_shift": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 10.0, "step": 0.05}),
                "chroma_color": ("STRING", {"default": "#00FF00"}),
            }
        }

    def _apply_lora(self, model, clip, lora_name, lora_strength):
        if not lora_name or lora_name == "none" or float(lora_strength) == 0:
            return model, clip
        import comfy.sd
        import comfy.utils

        if lora_name not in self._lora_cache:
            lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
            self._lora_cache[lora_name] = comfy.utils.load_torch_file(lora_path, safe_load=True)
        return comfy.sd.load_lora_for_models(
            model,
            clip,
            self._lora_cache[lora_name],
            float(lora_strength),
            float(lora_strength),
        )

    def _resolve_canvas(self, aspect_ratio, resolution, custom_width, custom_height):
        if aspect_ratio == "custom" or resolution == "custom":
            return int(custom_width), int(custom_height)
        base = {
            "1024px": 1024,
            "1328px_qwen_native": 1328,
            "2048px": 2048,
            "3072px": 3072,
            "4096px": 4096,
        }.get(resolution, 1328)
        ratios = {
            "1:1": (1, 1),
            "16:9": (16, 9),
            "9:16": (9, 16),
            "4:3": (4, 3),
            "3:4": (3, 4),
        }
        rw, rh = ratios.get(aspect_ratio, (1, 1))
        if rw == rh:
            width = height = base
        elif rw > rh:
            width = base
            height = round(base * rh / rw)
        else:
            height = base
            width = round(base * rw / rh)
        return width - (width % 16), height - (height % 16)

    def generate(self, reference_image, model, clip, vae, action_prompt, provider_model, seed,
                 aspect_ratio, resolution, output_mode, master_prompt,
                 steps, cfg, sampler, scheduler, denoise, custom_width, custom_height,
                 lora_name, lora_strength, identity_strength, aura_shift, chroma_color):
        width, height = self._resolve_canvas(aspect_ratio, resolution, custom_width, custom_height)
        qwen_model, qwen_clip = self._apply_lora(model, clip, lora_name, lora_strength)
        prompt = build_qwen_sheet_prompt(
            f"{master_prompt.strip()}\n\nACTION PROMPT:\n{action_prompt.strip()}",
            identity_strength,
            chroma_color,
        )
        print(f"[OmniQwenAnimationProvider] {provider_model} seed={seed} size={width}x{height} steps={steps}")
        image = generate_qwen_edit_sheet(
            reference_image,
            prompt,
            seed,
            qwen_model,
            qwen_clip,
            vae,
            width,
            height,
            steps,
            cfg,
            sampler,
            scheduler,
            denoise,
            aura_shift,
        )
        report = (
            f"provider: {provider_model}\n"
            f"output_mode: {output_mode}\nseed: {seed}\nsize: {width}x{height}\n"
            f"aspect_ratio: {aspect_ratio}\nresolution: {resolution}\nsteps: {steps}\n"
            f"cfg: {cfg}\nsampler: {sampler}\nscheduler: {scheduler}\ndenoise: {denoise}\n"
            f"lora: {lora_name} @ {lora_strength}\nidentity_strength: {identity_strength}\naura_shift: {aura_shift}"
        )
        return (image, report)


class OmniSheetValidator:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "validate"
    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT")
    RETURN_NAMES = ("image", "report", "score")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "expected_grid": (["2x2"], {"default": "2x2"}),
                "chroma_color": ("STRING", {"default": "#00FF00"}),
                "min_quadrant_variance": ("FLOAT", {"default": 0.002, "min": 0.0, "max": 0.1, "step": 0.001}),
            }
        }

    def validate(self, image, expected_grid, chroma_color, min_quadrant_variance):
        arr = image.detach().cpu().numpy()
        if arr.ndim == 4:
            arr = arr[0]
        h, w = arr.shape[:2]
        half_h, half_w = h // 2, w // 2
        quadrants = [
            arr[:half_h, :half_w],
            arr[:half_h, half_w:],
            arr[half_h:, :half_w],
            arr[half_h:, half_w:],
        ]
        variances = [float(np.var(q)) for q in quadrants]
        empty = [i + 1 for i, v in enumerate(variances) if v < float(min_quadrant_variance)]
        square_score = 1.0 if abs(w - h) <= max(8, int(max(w, h) * 0.03)) else 0.7
        content_score = 1.0 - (len(empty) * 0.2)
        score = max(0.0, min(1.0, square_score * content_score))
        report = (
            f"grid: {expected_grid}\nsize: {w}x{h}\nscore: {score:.2f}\n"
            f"quadrant_variance: {[round(v, 5) for v in variances]}\n"
            f"empty_or_flat_quadrants: {empty if empty else 'none'}\n"
            f"expected_chroma: {chroma_color}"
        )
        return (image, report, float(score))


class OmniQwenGeminiStyleProvider(OmniQwenAnimationProvider):
    pass


class OmniFastGeminiStyleProvider:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("sheet", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "action_prompt": ("STRING", {"multiline": True, "default": GEMINI_MASTER_PROMPTS["walk"]}),
                "provider_model": ([
                    "fast_sdxl_lightning_img2img",
                    "quality_qwen_edit_slow",
                ], {"default": "fast_sdxl_lightning_img2img"}),
                "seed": ("INT", {
                    "default": 1234,
                    "min": 0,
                    "max": 18446744073709551615,
                }),
                "control_after_generate": (["fixed", "increment", "decrement", "randomize"], {"default": "fixed"}),
                "aspect_ratio": (["1:1", "16:9", "9:16", "4:3", "3:4", "custom"], {"default": "1:1"}),
                "resolution": (["512px_fast", "768px_fast", "1024px_balanced", "1328px_quality", "custom"], {"default": "768px_fast"}),
                "output_mode": (["IMAGE+TEXT", "IMAGE"], {"default": "IMAGE+TEXT"}),
                "master_prompt": ("STRING", {
                    "multiline": True,
                    "default": (
                        "You are an expert image-generation engine. You must ALWAYS produce an image. "
                        "Use the reference image as the identity and style reference. Generate a complete 2x2 animation sheet."
                    ),
                }),
                "steps": ("INT", {"default": 4, "min": 1, "max": 30}),
                "cfg": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler": (["dpmpp_sde", "euler", "dpmpp_2m", "dpmpp_2m_sde"], {"default": "dpmpp_sde"}),
                "scheduler": (["karras", "simple", "sgm_uniform", "normal"], {"default": "karras"}),
                "denoise": ("FLOAT", {"default": 0.72, "min": 0.1, "max": 1.0, "step": 0.01}),
                "custom_width": ("INT", {"default": 768, "min": 512, "max": 2048, "step": 16}),
                "custom_height": ("INT", {"default": 768, "min": 512, "max": 2048, "step": 16}),
                "identity_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "chroma_color": ("STRING", {"default": "#00FF00"}),
            }
        }

    def _resolve_canvas(self, aspect_ratio, resolution, custom_width, custom_height):
        if aspect_ratio == "custom" or resolution == "custom":
            return int(custom_width), int(custom_height)
        base = {
            "512px_fast": 512,
            "768px_fast": 768,
            "1024px_balanced": 1024,
            "1328px_quality": 1328,
        }.get(resolution, 768)
        ratios = {
            "1:1": (1, 1),
            "16:9": (16, 9),
            "9:16": (9, 16),
            "4:3": (4, 3),
            "3:4": (3, 4),
        }
        rw, rh = ratios.get(aspect_ratio, (1, 1))
        if rw == rh:
            width = height = base
        elif rw > rh:
            width = base
            height = round(base * rh / rw)
        else:
            height = base
            width = round(base * rw / rh)
        return width - (width % 16), height - (height % 16)

    def generate(self, reference_image, model, clip, vae, action_prompt, provider_model, seed,
                 control_after_generate, aspect_ratio, resolution, output_mode, master_prompt,
                 steps, cfg, sampler, scheduler, denoise, custom_width, custom_height,
                 identity_strength, chroma_color):
        width, height = self._resolve_canvas(aspect_ratio, resolution, custom_width, custom_height)
        prompt = (
            f"{master_prompt.strip()}\n\n"
            f"Use the input image as the visual reference. Preserve identity and style with strength {identity_strength:.2f}. "
            f"Use a flat {chroma_color} chromakey background.\n\n"
            f"ACTION PROMPT:\n{action_prompt.strip()}"
        )
        if provider_model == "quality_qwen_edit_slow":
            image = generate_qwen_edit_sheet(
                reference_image, prompt, seed, model, clip, vae, width, height,
                steps, cfg, sampler, scheduler, 1.0, 3.0
            )
        else:
            image = generate_local_img2img(
                reference_image, prompt, seed, model, clip, vae, width, height,
                steps, cfg, sampler, scheduler, denoise, "img2img", negative_prompt=MASTER_NEGATIVE
            )
        report = (
            f"provider: {provider_model}\nseed: {seed}\ncontrol_after_generate: {control_after_generate}\n"
            f"size: {width}x{height}\naspect_ratio: {aspect_ratio}\nresolution: {resolution}\n"
            f"output_mode: {output_mode}\nsteps: {steps}\ncfg: {cfg}\nsampler: {sampler}\n"
            f"scheduler: {scheduler}\ndenoise: {denoise}\nidentity_strength: {identity_strength}"
        )
        return (image, report)


class OmniAnimationProviderSheet:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("sheet", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "provider": (["local_sdxl_img2img", "local_reference_latent"], {"default": "local_sdxl_img2img"}),
                "positive_prompt": ("STRING", {"multiline": True, "default": GEMINI_MASTER_PROMPTS["walk"]}),
                "negative_prompt": ("STRING", {"multiline": True, "default": MASTER_NEGATIVE}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 2 ** 31 - 1}),
                "sheet_size": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler": (["dpmpp_sde", "dpmpp_2m_sde", "dpmpp_2m", "euler", "euler_ancestral"], {"default": "dpmpp_2m_sde"}),
                "scheduler": (["karras", "sgm_uniform", "simple", "normal"], {"default": "karras"}),
                "denoise": ("FLOAT", {"default": 0.92, "min": 0.1, "max": 1.0, "step": 0.01}),
            }
        }

    def generate(self, reference_image, model, clip, vae, provider, positive_prompt, negative_prompt,
                 seed, sheet_size, steps, cfg, sampler, scheduler, denoise):
        backend = "reference_latent" if provider == "local_reference_latent" else "img2img"
        image = generate_local_img2img(
            reference_image,
            positive_prompt,
            seed,
            model,
            clip,
            vae,
            int(sheet_size),
            int(sheet_size),
            steps,
            cfg,
            sampler,
            scheduler,
            denoise,
            backend,
            negative_prompt=negative_prompt,
        )
        report = (
            f"provider: {provider}\nseed: {seed}\nsheet_size: {sheet_size}\n"
            f"steps: {steps}\ncfg: {cfg}\nsampler: {sampler}\nscheduler: {scheduler}\ndenoise: {denoise}"
        )
        return (image, report)


class OmniAnimationSheetLocalGenerator:
    CATEGORY = "Omni-IA/Animation Sheet"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("attack_sheet", "jump_sheet", "idle_sheet", "walk_sheet", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_image": ("IMAGE",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "user_direction": ("STRING", {
                    "multiline": True,
                    "default": "Preserve the original design. Generate clean animation frames for game use.",
                }),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 2 ** 31 - 1}),
                "backend": (["img2img", "reference_latent"], {"default": "img2img"}),
                "style_policy": (["preserve_input", "game_asset", "pixel_art"], {"default": "preserve_input"}),
                "frame_size": ("INT", {"default": 512, "min": 256, "max": 1536, "step": 64}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 80}),
                "cfg": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler": (["dpmpp_sde", "euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde"], {"default": "dpmpp_sde"}),
                "scheduler": (["sgm_uniform", "simple", "normal", "karras"], {"default": "sgm_uniform"}),
                "denoise": ("FLOAT", {"default": 0.82, "min": 0.1, "max": 1.0, "step": 0.01}),
                "chroma_color": ("STRING", {"default": "#00FF00"}),
            }
        }

    def generate(self, reference_image, model, clip, vae, user_direction, seed, backend, style_policy,
                 frame_size, steps, cfg, sampler, scheduler, denoise, chroma_color):
        reports = []
        sheets = []
        width = int(frame_size)
        height = int(frame_size)
        for animation_index, (animation, poses) in enumerate(ANIMATIONS.items()):
            frames = []
            reports.append(f"[{animation}]")
            for frame_index, pose_text in enumerate(poses):
                frame_seed = int(seed) + animation_index * 10000 + frame_index * 997
                prompt = build_frame_prompt(
                    animation, frame_index, pose_text, user_direction, style_policy, chroma_color
                )
                print(f"[OmniAnimationSheetLocalGenerator] {animation} frame {frame_index + 1}/4 seed={frame_seed}")
                try:
                    frame = generate_local_img2img(
                        reference_image, prompt, frame_seed, model, clip, vae, width, height,
                        steps, cfg, sampler, scheduler, denoise, backend
                    )
                except Exception:
                    traceback.print_exc()
                    raise
                frames.append(frame)
                reports.append(f"frame {frame_index + 1}: seed={frame_seed} | {pose_text}")
            sheets.append(make_sheet(frames, frame_size, chroma_color))
        return (*sheets, "\n".join(reports))


NODE_CLASS_MAPPINGS = {
    "OmniAnimationMasterPrompts": OmniAnimationMasterPrompts,
    "OmniQwenAnimationProvider": OmniQwenAnimationProvider,
    "OmniQwenGeminiStyleProvider": OmniQwenGeminiStyleProvider,
    "OmniFastGeminiStyleProvider": OmniFastGeminiStyleProvider,
    "OmniHybridImageProvider": OmniHybridImageProvider,
    "OmniSheetValidator": OmniSheetValidator,
    "OmniAnimationProviderSheet": OmniAnimationProviderSheet,
    "OmniAnimationSheetLocalGenerator": OmniAnimationSheetLocalGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniAnimationMasterPrompts": "Omni Animation Master Prompts",
    "OmniQwenAnimationProvider": "Omni Qwen Animation Provider",
    "OmniQwenGeminiStyleProvider": "Omni Qwen Gemini Style Provider",
    "OmniFastGeminiStyleProvider": "Omni Fast Gemini Style Provider",
    "OmniHybridImageProvider": "Omni Hybrid Image Provider",
    "OmniSheetValidator": "Omni Sheet Validator",
    "OmniAnimationProviderSheet": "Omni Animation Provider Sheet",
    "OmniAnimationSheetLocalGenerator": "Omni Local Animation Sheet Generator",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
