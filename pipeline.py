import os
import sys
import glob
import cv2
import numpy as np
from core.layout_specialist import LayoutSpecialist
from core.text_engine import UniversalTextEngine
from core.segmenter import VisualAssetSpecialist
from core.lama_onnx import BackgroundRestorer
from core.pptx_compiler import PPTXCompiler


def read_image_unicode(path: str):
    """Unicode-safe image reader for Windows paths; always returns 3-channel BGR."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def write_image_unicode(path: str, img_bgr: np.ndarray):
    """Unicode-safe image writer for Windows paths."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if ok:
        buf.tofile(path)


def process_poster(image_path: str, layout_ai, text_ai, matting_ai, restorer_ai):
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n{'='*54}\nProcessing: {os.path.basename(image_path)}\n{'='*54}")

    img_bgr = read_image_unicode(image_path)
    if img_bgr is None:
        print(f"[!] Error: Could not load image at {image_path}")
        return

    h, w = img_bgr.shape[:2]
    os.makedirs("output", exist_ok=True)
    asset_dir = os.path.join("output", "assets", base_name)
    os.makedirs(asset_dir, exist_ok=True)

    # 1. Layout AI first (identifies hero art & logo boxes)
    print("[1/5] Running Layout Specialist...")
    layout_info = layout_ai.detect_layout(img_bgr)

    # 2. Text AI (protects logo boxes from micro-print slicing)
    print("[2/5] Running Text Specialist...")
    text_elements, text_mask = text_ai.process(img_bgr, logo_boxes=layout_info["logo_boxes"])

    # 3. Matting AI (exports transparent PNG assets + exact object mask)
    print("[3/5] Running Matting Specialist...")
    visual_assets, obj_mask = matting_ai.process_assets(img_bgr, layout_info, text_mask, asset_dir)

    # 4. Background Restorer (wipes text + hero + logos seamlessly)
    print("[4/5] Restoring Clean Background...")
    full_erase_mask = np.maximum(text_mask, obj_mask)
    clean_bg = restorer_ai.restore_background(img_bgr, full_erase_mask)

    clean_bg_path = os.path.join("output", f"{base_name}_clean_bg.png")
    write_image_unicode(clean_bg_path, clean_bg)

    # 5. Compile Editable Multi-Layer PPTX
    print("[5/5] Compiling Editable PPTX...")
    pptx_path = os.path.join("output", f"{base_name}_editable.pptx")
    PPTXCompiler.compile((w, h), clean_bg_path, text_elements, visual_assets, pptx_path)
    print(f"[+] Done! Saved to: {pptx_path}")


def main():
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    if len(sys.argv) > 1:
        images = [p for p in sys.argv[1:] if os.path.isfile(p)]
    else:
        images = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
            images.extend(glob.glob(os.path.join("input", ext)))

    if not images:
        print("[!] No images found. Pass file path(s) as arguments or place images in 'input/'.")
        return

    layout_ai = LayoutSpecialist()
    text_ai = UniversalTextEngine()
    matting_ai = VisualAssetSpecialist()
    restorer_ai = BackgroundRestorer()

    for img_path in images:
        process_poster(img_path, layout_ai, text_ai, matting_ai, restorer_ai)


if __name__ == "__main__":
    main()