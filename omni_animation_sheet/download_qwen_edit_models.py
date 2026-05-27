import os
from pathlib import Path


COMFY_ROOT = Path(__file__).resolve().parents[2]
LOCAL_HF_HOME = COMFY_ROOT / "hf_cache"
os.environ["HF_HOME"] = str(LOCAL_HF_HOME)
os.environ["HF_HUB_CACHE"] = str(LOCAL_HF_HOME / "hub")
os.environ["HF_XET_CACHE"] = str(LOCAL_HF_HOME / "xet")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import hf_hub_download
MODELS = [
    (
        "Comfy-Org/Qwen-Image-Edit_ComfyUI",
        "split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors",
        COMFY_ROOT / "models" / "diffusion_models",
    ),
    (
        "Comfy-Org/Qwen-Image_ComfyUI",
        "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        COMFY_ROOT / "models" / "text_encoders",
    ),
    (
        "Comfy-Org/Qwen-Image_ComfyUI",
        "split_files/vae/qwen_image_vae.safetensors",
        COMFY_ROOT / "models" / "vae",
    ),
]


def download(repo_id, repo_file, target_dir):
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(repo_file).name
    if target.exists():
        print(f"exists: {target}")
        return
    path = hf_hub_download(
        repo_id=repo_id,
        filename=repo_file,
        local_dir=str(target_dir),
        token=False,
    )
    downloaded = Path(path)
    if downloaded != target:
        downloaded.replace(target)
    print(f"downloaded: {target}")


def main():
    for model in MODELS:
        download(*model)


if __name__ == "__main__":
    main()
