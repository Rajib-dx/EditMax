import os
import glob
import cv2
import numpy as np
from core.layout_specialist import LayoutSpecialist
from core.segmenter import VisualAssetSpecialist
from core.text_engine import UniversalTextEngine
from core.lama_onnx import BackgroundRestorer
from core.pptx_compiler import PPTXCompiler

def process_poster(image_path: str, layout_ai, text_ai, matting_ai, restorer_ai):
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n{'='*50}\nDeconstructing: {os.path.basename(image_path)}\n{'='*50}")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"[!] Could not read image: {image_path}")
        return

    h, w = img_bgr.shape[:2]
    asset_dir = os.path.join("output", "assets", base_name)
    os.makedirs(asset_dir, exist_ok=True)

    # 1. Text Specialist (Typography & coordinates)
    print("[1/4] Running Text Specialist...")
    text_elements, text_mask = text_ai.process(img_bgr)

    # 2. Layout Specialist (Identifies Hero Objects & Logos generally)
    print("[2/4] Running Layout Specialist...")
    layout_info = layout_ai.detect_layout(img_bgr)

    # 3. Matting Specialist (Generates clean RGBA cutouts)
    print("[3/4] Running Matting Specialist...")
    visual_assets, obj_mask = matting_ai.process_assets(img_bgr, layout_info, asset_dir)

    # 4. Inpainting Specialist (Seamless background synthesis)
    print("[4/4] Synthesizing Clean Background Canvas...")
    full_erase_mask = np.maximum(text_mask, obj_mask)
    clean_bg = restorer_ai.restore_background(img_bgr, full_erase_mask)
    
    clean_bg_path = os.path.join("output", f"{base_name}_clean_bg.png")
    cv2.imwrite(clean_bg_path, clean_bg)

    # 5. Presentation Compiler
    pptx_path = os.path.join("output", f"{base_name}_editable.pptx")
    PPTXCompiler.compile((w, h), clean_bg_path, text_elements, visual_assets, pptx_path)
    print(f"[+] Successfully converted to editable PPTX: {pptx_path}")

def main():
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        images.extend(glob.glob(os.path.join("input", ext)))

    if not images:
        print("[!] No images found in input/. Place your images there and run again.")
        return

    # Preload all neural models once
    layout_ai = LayoutSpecialist()
    text_ai = UniversalTextEngine()
    matting_ai = VisualAssetSpecialist()
    restorer_ai = BackgroundRestorer()

    for img_path in images:
        process_poster(img_path, layout_ai, text_ai, matting_ai, restorer_ai)

if __name__ == "__main__":
    main()