"""kjuma-omni-bundle — single-URL ComfyDeploy custom-node pack.

Aggregates 7 originally-separate custom_nodes into one package so ComfyDeploy
can clone with a single Git URL. Each sub-package keeps its own
NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS; this file merges them.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

_SUBPACKAGES = [
    'sprite_sheet_router',
    'omni_animation_sheet',
    'omni_game_audio_midi',
    'omni_pose_template_refs',
    'omni_sfx_master',
    'comfyui_pixal3d_preprocess',
    'comfyui_multi_provider_prompt',
    'vibevoice_comfyui',
]

for _name in _SUBPACKAGES:
    try:
        _mod = __import__(f"{__name__}.{_name}", fromlist=["*"])
    except Exception as e:
        log.error("kjuma-omni-bundle: failed to import sub-package %s: %s", _name, e)
        continue
    NODE_CLASS_MAPPINGS.update(getattr(_mod, "NODE_CLASS_MAPPINGS", {}) or {})
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_mod, "NODE_DISPLAY_NAME_MAPPINGS", {}) or {})

WEB_DIRECTORY = "./web"  # in case any sub-package ships a web/ folder

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
