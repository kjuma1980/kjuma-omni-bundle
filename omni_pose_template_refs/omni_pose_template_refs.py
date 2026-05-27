"""Custom node scaffolded by comfyui-mcp.

Drop-in: ComfyUI will discover this on next launch (or via restart_comfyui).
"""
from __future__ import annotations


class OmniPoseTemplateReferences:
    """ComfyUI custom node — Omni Pose Template References."""

    DISPLAY_NAME = "Omni Pose Template References"
    CATEGORY = "Omni-IA/Animation Sheet"
    RETURN_TYPES = ('CONDITIONING', 'CONDITIONING')
    RETURN_NAMES = ('positive_with_refs', 'negative_with_refs')
    FUNCTION = "process"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                'positive': ['CONDITIONING', {}],
                'negative': ['CONDITIONING', {}],
                'identity_latent': ['LATENT', {}],
                'motion_template_latent': ['LATENT', {}],
            },
        }

    def process(self, **kwargs):
        import node_helpers

        positive = kwargs["positive"]
        negative = kwargs["negative"]
        identity_latent = kwargs["identity_latent"]
        motion_template_latent = kwargs["motion_template_latent"]

        def bind_refs(conditioning):
            # Kontext treats the first reference as the edit canvas: poses/layout first.
            conditioned = node_helpers.conditioning_set_values(
                conditioning,
                {"reference_latents": [motion_template_latent["samples"]]},
                append=True,
            )
            conditioned = node_helpers.conditioning_set_values(
                conditioned,
                {"reference_latents": [identity_latent["samples"]]},
                append=True,
            )
            return conditioned

        return (bind_refs(positive), bind_refs(negative))


NODE_CLASS_MAPPINGS = {"OmniPoseTemplateReferences": OmniPoseTemplateReferences}
NODE_DISPLAY_NAME_MAPPINGS = {"OmniPoseTemplateReferences": "Omni Pose Template References"}
