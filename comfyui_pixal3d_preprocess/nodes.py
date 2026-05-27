# ============================================================================
#  ComfyUI-Pixal3D-Preprocess
#  Replica el preprocesado de imagen de Pixal3D / TRELLIS.2:
#    quitar fondo (BiRefNet) -> recortar al objeto -> centrar -> componer fondo
#  Anade opcion de fondo: negro, verde/azul chroma, blanco, transparente o color
#  personalizado. Funciona sobre imagenes y sobre lotes (video = lote de frames).
#  Modelo de quita-fondos: ZhengPeng7/BiRefNet  (el mismo que usa Pixal3D).
# ============================================================================
import numpy as np
import torch
from PIL import Image

# ── Carga perezosa y cacheada del modelo BiRefNet ───────────────────────────
_birefnet = None
_birefnet_tf = None


def _load_birefnet():
    """Carga BiRefNet una sola vez (igual que pixal3d/pipelines/rembg/BiRefNet.py)."""
    global _birefnet, _birefnet_tf
    if _birefnet is not None:
        return _birefnet, _birefnet_tf
    from transformers import AutoModelForImageSegmentation
    from torchvision import transforms
    model = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet", trust_remote_code=True
    )
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    _birefnet, _birefnet_tf = model, tf
    return model, tf


def _remove_bg(pil_rgb, device):
    """Devuelve el alpha (PIL 'L') del objeto, via BiRefNet. Igual que Pixal3D."""
    model, tf = _load_birefnet()
    from torchvision import transforms as _t
    model.to(device)
    x = tf(pil_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x)[-1].sigmoid().cpu()[0].squeeze()
    mask = _t.ToPILImage()(pred).resize(pil_rgb.size)
    return mask


# ── Presets de fondo ────────────────────────────────────────────────────────
_BG_PRESETS = {
    "negro_pixal3d": (0, 0, 0),
    "verde_chroma":  (0, 177, 64),
    "azul_chroma":   (0, 71, 187),
    "blanco":        (255, 255, 255),
}


class Pixal3DPreprocess:
    """Preprocesado estilo Pixal3D: quita fondo, recorta, centra y compone fondo."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "fondo": (
                    ["negro_pixal3d", "verde_chroma", "azul_chroma",
                     "blanco", "transparente", "personalizado"],
                    {"default": "verde_chroma"},
                ),
                "recortar_y_centrar": ("BOOLEAN", {"default": True}),
                "tamano_salida": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 64}),
                "margen": ("FLOAT", {"default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "color_r": ("INT", {"default": 0, "min": 0, "max": 255}),
                "color_g": ("INT", {"default": 255, "min": 0, "max": 255}),
                "color_b": ("INT", {"default": 0, "min": 0, "max": 255}),
                "descargar_modelo_a_cpu": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("imagen", "mascara")
    FUNCTION = "process"
    CATEGORY = "Pixal3D"

    def process(self, image, fondo, recortar_y_centrar, tamano_salida, margen,
                color_r=0, color_g=255, color_b=0, descargar_modelo_a_cpu=False):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if fondo == "personalizado":
            bg_color = (int(color_r), int(color_g), int(color_b))
        else:
            bg_color = _BG_PRESETS.get(fondo, (0, 0, 0))
        transparente = (fondo == "transparente")

        out_imgs, out_masks = [], []
        for frame in image:  # frame: [H,W,C] float 0-1
            np_in = (frame.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(np_in)

            # 1) Obtener alpha: usar el que ya trae, o quitar fondo con BiRefNet
            if np_in.shape[2] == 4 and not np.all(np_in[:, :, 3] == 255):
                rgba = pil.convert("RGBA")
            else:
                pil_rgb = pil.convert("RGB")
                # limitar lado mayor a 1024 (igual que Pixal3D)
                max_size = max(pil_rgb.size)
                if max_size > 1024:
                    s = 1024 / max_size
                    pil_rgb = pil_rgb.resize(
                        (int(pil_rgb.width * s), int(pil_rgb.height * s)),
                        Image.Resampling.LANCZOS)
                mask = _remove_bg(pil_rgb, device)
                rgba = pil_rgb.convert("RGBA")
                rgba.putalpha(mask)

            rgba_np = np.array(rgba)
            alpha = rgba_np[:, :, 3]

            # 2) Recortar al bounding box del objeto + centrar (estilo Pixal3D)
            if recortar_y_centrar:
                ys_xs = np.argwhere(alpha > 0.8 * 255)
                if ys_xs.size > 0:
                    x0, y0 = ys_xs[:, 1].min(), ys_xs[:, 0].min()
                    x1, y1 = ys_xs[:, 1].max(), ys_xs[:, 0].max()
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    size = int(max(x1 - x0, y1 - y0) * float(margen))
                    box = (int(cx - size // 2), int(cy - size // 2),
                           int(cx + size // 2), int(cy + size // 2))
                    rgba = rgba.crop(box)  # PIL rellena con transparente fuera de borde
                rgba = rgba.resize((int(tamano_salida), int(tamano_salida)),
                                   Image.Resampling.LANCZOS)
                rgba_np = np.array(rgba)
                alpha = rgba_np[:, :, 3]

            # 3) Componer sobre el fondo elegido
            out = rgba_np.astype(np.float32) / 255.0
            rgb = out[:, :, :3]
            a = out[:, :, 3:4]
            if transparente:
                comp = np.concatenate([rgb, a], axis=2)  # RGBA
            else:
                bg = np.array(bg_color, dtype=np.float32) / 255.0
                comp = rgb * a + bg * (1.0 - a)           # RGB

            out_imgs.append(torch.from_numpy(comp.astype(np.float32)))
            out_masks.append(torch.from_numpy(a[:, :, 0].astype(np.float32)))

        if descargar_modelo_a_cpu and _birefnet is not None:
            _birefnet.to("cpu")
            torch.cuda.empty_cache()

        image_out = torch.stack(out_imgs, dim=0)
        mask_out = torch.stack(out_masks, dim=0)
        return (image_out, mask_out)


NODE_CLASS_MAPPINGS = {"Pixal3DPreprocess": Pixal3DPreprocess}
NODE_DISPLAY_NAME_MAPPINGS = {"Pixal3DPreprocess": "Pixal3D Preprocess (quita fondo + recorta + centra)"}
