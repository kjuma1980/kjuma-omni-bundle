import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

import comfy.sd
import folder_paths


CATEGORY = "IA Generativa/Multi Provider"
CATALOG_PATH = Path(__file__).with_name("models.json")
ASSET_TYPES = [
    "game asset",
    "single sprite",
    "sprite sheet",
    "idle animation frames",
    "walk cycle frames",
    "attack animation frames",
    "run cycle frames",
    "item icon",
    "inventory icon",
    "tileset",
    "background",
    "character concept",
    "environment prop",
]
ART_STYLES = [
    "pixel art",
    "2D hand painted",
    "clean vector-like",
    "anime game art",
    "low poly render",
    "stylized 3D render",
    "isometric",
    "cartoon",
    "dark fantasy",
    "sci-fi",
]
VIEW_MODES = [
    "front view",
    "side view",
    "three quarter view",
    "top down",
    "isometric view",
    "orthographic",
]

DEFAULT_MODEL_CATALOG = {
    "comfyui_local_checkpoint": {
        "env": "",
        "base_url": "",
        "models": ["use_checkpoint_loader_node"],
    },
    "openai": {
        "env": "OPENAI_API_KEY",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini"],
    },
    "gemini": {
        "env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "models": [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
        ],
    },
    "anthropic": {
        "env": "ANTHROPIC_API_KEY",
        "base_url": "https://api.anthropic.com/v1",
        "models": [
            "claude-4-opus",
            "claude-4-sonnet",
            "claude-3.7-sonnet",
            "claude-3.5-sonnet",
        ],
    },
    "deepseek": {
        "env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "openrouter": {
        "env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "openai/gpt-4.1-mini",
            "google/gemini-2.5-flash",
            "anthropic/claude-3.7-sonnet",
            "deepseek/deepseek-chat",
        ],
    },
    "groq": {
        "env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
        ],
    },
    "mistral": {
        "env": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "models": ["mistral-large-latest", "mistral-small-latest", "codestral-latest"],
    },
    "local_openai_compatible": {
        "env": "",
        "base_url": "http://127.0.0.1:1234/v1",
        "models": ["local-model", "qwen2.5", "llama3.1", "mistral"],
    },
    "ollama": {
        "env": "",
        "base_url": "http://127.0.0.1:11434",
        "models": ["llama3.1", "llama3.2", "qwen2.5", "mistral", "gemma2"],
    },
}


def _load_catalog():
    if not CATALOG_PATH.exists():
        return DEFAULT_MODEL_CATALOG
    try:
        with CATALOG_PATH.open("r", encoding="utf-8") as file:
            loaded = json.load(file)
    except Exception as error:
        logging.warning(
            "[Multi Provider Prompt] No se pudo leer models.json: %s", error
        )
        return DEFAULT_MODEL_CATALOG

    catalog = DEFAULT_MODEL_CATALOG.copy()
    for provider, config in loaded.items():
        current = catalog.get(provider, {}).copy()
        current.update(config)
        catalog[provider] = current
    return catalog


MODEL_CATALOG = _load_catalog()
PROVIDERS = list(MODEL_CATALOG.keys())
MODEL_CHOICES = ["auto"] + sorted(
    {m for provider in MODEL_CATALOG.values() for m in provider["models"]}
)


def _json_request(url, payload=None, headers=None, timeout=120, method=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers or {},
        method=method or ("POST" if payload is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} desde {url}: {body}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"No se pudo conectar con {url}: {error.reason}") from error


def _clean_text(*parts):
    return "\n\n".join(str(part).strip() for part in parts if str(part).strip())


def _asset_prompt(
    prompt,
    context="",
    negative_prompt="",
    asset_type="",
    art_style="",
    view_mode="",
    animation_notes="",
):
    positive_parts = [
        context,
        f"{asset_type}, {art_style}, {view_mode}".strip(", "),
        prompt,
        animation_notes,
        "game-ready asset, readable silhouette, clean edges, consistent design, production usable",
    ]
    negative_parts = [
        negative_prompt,
        "blurry, low quality, watermark, logo, text, cropped, extra limbs, inconsistent frames",
    ]
    return _clean_text(*positive_parts), _clean_text(*negative_parts)


def _resolve_model(provider, model, custom_model):
    if custom_model.strip():
        return custom_model.strip()
    if model != "auto":
        return model
    return MODEL_CATALOG[provider]["models"][0]


def _resolve_api_key(provider, api_key, api_key_env):
    explicit = api_key.strip()
    if explicit:
        return explicit
    env_name = api_key_env.strip() or MODEL_CATALOG[provider]["env"]
    return os.getenv(env_name, "").strip()


def _resolve_base_url(provider, base_url):
    return (base_url.strip() or MODEL_CATALOG[provider]["base_url"]).rstrip("/")


def _openai_compatible(
    provider,
    model,
    prompt,
    system_prompt,
    api_key,
    base_url,
    temperature,
    max_tokens,
    timeout,
):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt or "You are a helpful creative assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    response = _json_request(f"{base_url}/chat/completions", payload, headers, timeout)
    try:
        return response["choices"][0]["message"]["content"], response
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(
            f"Respuesta inesperada de {provider}: {json.dumps(response, ensure_ascii=False)}"
        ) from error


def _gemini(
    model, prompt, system_prompt, api_key, base_url, temperature, max_tokens, timeout
):
    if not api_key:
        raise RuntimeError(
            "Gemini requiere API key. Usa el campo api_key o la variable GEMINI_API_KEY."
        )
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]}
        if system_prompt.strip()
        else None,
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    url = f"{base_url}/models/{model}:generateContent?key={api_key}"
    response = _json_request(
        url, payload, {"Content-Type": "application/json"}, timeout
    )
    try:
        parts = response["candidates"][0]["content"]["parts"]
        return _clean_text(*(part.get("text", "") for part in parts)), response
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(
            f"Respuesta inesperada de Gemini: {json.dumps(response, ensure_ascii=False)}"
        ) from error


def _anthropic(
    model, prompt, system_prompt, api_key, base_url, temperature, max_tokens, timeout
):
    if not api_key:
        raise RuntimeError(
            "Anthropic requiere API key. Usa el campo api_key o la variable ANTHROPIC_API_KEY."
        )
    payload = {
        "model": model,
        "system": system_prompt,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    response = _json_request(f"{base_url}/messages", payload, headers, timeout)
    try:
        return _clean_text(
            *(
                block.get("text", "")
                for block in response["content"]
                if block.get("type") == "text"
            )
        ), response
    except (KeyError, TypeError) as error:
        raise RuntimeError(
            f"Respuesta inesperada de Anthropic: {json.dumps(response, ensure_ascii=False)}"
        ) from error


def _ollama(model, prompt, system_prompt, base_url, temperature, max_tokens, timeout):
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": system_prompt or "You are a helpful creative assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    response = _json_request(
        f"{base_url}/api/chat", payload, {"Content-Type": "application/json"}, timeout
    )
    try:
        return response["message"]["content"], response
    except (KeyError, TypeError) as error:
        raise RuntimeError(
            f"Respuesta inesperada de Ollama: {json.dumps(response, ensure_ascii=False)}"
        ) from error


class MultiProviderPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "provider": (PROVIDERS, {"default": "gemini"}),
                "model": (MODEL_CHOICES, {"default": "auto"}),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Describe una imagen cinematografica con mucho detalle.",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Eres un experto en prompts para generacion de imagenes, video y workflows de ComfyUI.",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "max_tokens": (
                    "INT",
                    {"default": 1024, "min": 1, "max": 32768, "step": 64},
                ),
            },
            "optional": {
                "context": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "api_key": ("STRING", {"multiline": False, "default": ""}),
                "api_key_env": ("STRING", {"multiline": False, "default": ""}),
                "base_url": ("STRING", {"multiline": False, "default": ""}),
                "custom_model": ("STRING", {"multiline": False, "default": ""}),
                "timeout_seconds": (
                    "INT",
                    {"default": 120, "min": 10, "max": 600, "step": 10},
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "provider", "model", "raw_json")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        provider,
        model,
        prompt,
        system_prompt,
        temperature,
        max_tokens,
        context="",
        negative_prompt="",
        api_key="",
        api_key_env="",
        base_url="",
        custom_model="",
        timeout_seconds=120,
    ):
        selected_model = _resolve_model(provider, model, custom_model)
        selected_base_url = _resolve_base_url(provider, base_url)
        selected_api_key = _resolve_api_key(provider, api_key, api_key_env)
        final_prompt = _clean_text(
            context,
            prompt,
            f"Negative prompt / evita: {negative_prompt}"
            if negative_prompt.strip()
            else "",
        )

        if provider == "comfyui_local_checkpoint":
            raw = {
                "provider": provider,
                "mode": "local_comfyui_no_api",
                "message": "Conecta text a CLIP Text Encode o usa el nodo Local ComfyUI Asset Checkpoint.",
                "negative_prompt": negative_prompt,
            }
            text = final_prompt
        elif provider == "gemini":
            text, raw = _gemini(
                selected_model,
                final_prompt,
                system_prompt,
                selected_api_key,
                selected_base_url,
                temperature,
                max_tokens,
                timeout_seconds,
            )
        elif provider == "anthropic":
            text, raw = _anthropic(
                selected_model,
                final_prompt,
                system_prompt,
                selected_api_key,
                selected_base_url,
                temperature,
                max_tokens,
                timeout_seconds,
            )
        elif provider == "ollama":
            text, raw = _ollama(
                selected_model,
                final_prompt,
                system_prompt,
                selected_base_url,
                temperature,
                max_tokens,
                timeout_seconds,
            )
        else:
            text, raw = _openai_compatible(
                provider,
                selected_model,
                final_prompt,
                system_prompt,
                selected_api_key,
                selected_base_url,
                temperature,
                max_tokens,
                timeout_seconds,
            )

        return (
            text,
            provider,
            selected_model,
            json.dumps(raw, ensure_ascii=False, indent=2),
        )


class LocalComfyUIAssetCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        checkpoints = folder_paths.get_filename_list("checkpoints")
        if not checkpoints:
            checkpoints = ["put_checkpoints_here"]
        return {
            "required": {
                "ckpt_name": (
                    checkpoints,
                    {
                        "tooltip": "Checkpoint local de ComfyUI: .safetensors, .ckpt, etc."
                    },
                ),
                "asset_type": (ASSET_TYPES, {"default": "single sprite"}),
                "art_style": (ART_STYLES, {"default": "pixel art"}),
                "view_mode": (VIEW_MODES, {"default": "side view"}),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "hero character, readable shape, suitable for a 2D platformer",
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "photorealistic, noisy background, text, watermark, messy anatomy",
                    },
                ),
            },
            "optional": {
                "context": ("STRING", {"multiline": True, "default": ""}),
                "animation_notes": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "consistent proportions across frames, aligned feet, transparent background",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "model",
        "clip",
        "vae",
        "positive_prompt",
        "negative_prompt",
        "metadata_json",
    )
    FUNCTION = "load_checkpoint_and_prompt"
    CATEGORY = CATEGORY

    def load_checkpoint_and_prompt(
        self,
        ckpt_name,
        asset_type,
        art_style,
        view_mode,
        prompt,
        negative_prompt,
        context="",
        animation_notes="",
    ):
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model, clip, vae = comfy.sd.load_checkpoint_guess_config(
            ckpt_path,
            output_vae=True,
            output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )[:3]
        positive, negative = _asset_prompt(
            prompt,
            context=context,
            negative_prompt=negative_prompt,
            asset_type=asset_type,
            art_style=art_style,
            view_mode=view_mode,
            animation_notes=animation_notes,
        )
        metadata = {
            "provider": "comfyui_local_checkpoint",
            "ckpt_name": ckpt_name,
            "asset_type": asset_type,
            "art_style": art_style,
            "view_mode": view_mode,
            "uses_api_key": False,
        }
        return (
            model,
            clip,
            vae,
            positive,
            negative,
            json.dumps(metadata, ensure_ascii=False, indent=2),
        )


class MultiProviderModelInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "provider": (PROVIDERS, {"default": "gemini"}),
            },
            "optional": {
                "base_url": ("STRING", {"multiline": False, "default": ""}),
                "api_key": ("STRING", {"multiline": False, "default": ""}),
                "api_key_env": ("STRING", {"multiline": False, "default": ""}),
                "fetch_live_models": (["false", "true"], {"default": "false"}),
                "timeout_seconds": (
                    "INT",
                    {"default": 30, "min": 5, "max": 120, "step": 5},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("models_json",)
    FUNCTION = "list_models"
    CATEGORY = CATEGORY

    def list_models(
        self,
        provider,
        base_url="",
        api_key="",
        api_key_env="",
        fetch_live_models="false",
        timeout_seconds=30,
    ):
        catalog = MODEL_CATALOG[provider]
        result = {
            "provider": provider,
            "default_env": catalog["env"],
            "default_base_url": catalog["base_url"],
            "catalog_models": catalog["models"],
        }
        if provider == "comfyui_local_checkpoint":
            result["checkpoint_models"] = folder_paths.get_filename_list("checkpoints")
        if fetch_live_models == "true":
            result["live_models"] = self._fetch_live(
                provider, base_url, api_key, api_key_env, timeout_seconds
            )
        return (json.dumps(result, ensure_ascii=False, indent=2),)

    def _fetch_live(self, provider, base_url, api_key, api_key_env, timeout_seconds):
        selected_base_url = _resolve_base_url(provider, base_url)
        selected_api_key = _resolve_api_key(provider, api_key, api_key_env)
        headers = {"Content-Type": "application/json"}
        if selected_api_key:
            headers["Authorization"] = f"Bearer {selected_api_key}"

        if provider == "comfyui_local_checkpoint":
            return folder_paths.get_filename_list("checkpoints")
        if provider == "ollama":
            response = _json_request(
                f"{selected_base_url}/api/tags", None, headers, timeout_seconds
            )
            return [
                model.get("name")
                for model in response.get("models", [])
                if model.get("name")
            ]
        if provider == "gemini":
            if not selected_api_key:
                raise RuntimeError("Gemini requiere API key para listar modelos.")
            response = _json_request(
                f"{selected_base_url}/models?key={selected_api_key}",
                None,
                headers,
                timeout_seconds,
            )
            return [
                model.get("name", "").replace("models/", "")
                for model in response.get("models", [])
                if model.get("name")
            ]
        if provider == "anthropic":
            return MODEL_CATALOG[provider]["models"]

        response = _json_request(
            f"{selected_base_url}/models", None, headers, timeout_seconds
        )
        return [
            model.get("id") for model in response.get("data", []) if model.get("id")
        ]


NODE_CLASS_MAPPINGS = {
    "MultiProviderPrompt": MultiProviderPrompt,
    "LocalComfyUIAssetCheckpoint": LocalComfyUIAssetCheckpoint,
    "MultiProviderModelInfo": MultiProviderModelInfo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MultiProviderPrompt": "Multi Provider Prompt",
    "LocalComfyUIAssetCheckpoint": "Local ComfyUI Asset Checkpoint",
    "MultiProviderModelInfo": "Multi Provider Model Info",
}
