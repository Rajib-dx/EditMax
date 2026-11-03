import os
import cv2
import numpy as np
from PIL import Image
from rembg import remove, new_session

class VisualAssetSpecialist:
    """
    Dedicated matting specialist. Generates true alpha-channel PNGs
    for elements identified by the Layout Specialist.
    """
    def __init__(self):
        print("[*] Initializing Alpha Matting Specialist (rembg)...")
        self.session = new_session("u2netp")

    def process_assets(self, img_bgr: np.ndarray, layout_info: dict, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        h, w = img_bgr.shape[:2]

        visual_assets = []
        combined_obj_mask = np.zeros((h, w), dtype=np.uint8)
        asset_counter = 0

        # 1. Process Hero Subjects
        for hb in layout_info["hero_boxes"]:
            x, y, bw, bh = hb["x"], hb["y"], hb["w"], hb["h"]
            pad = 12
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            crop_bgr = img_bgr[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            cutout = remove(Image.fromarray(crop_rgb), session=self.session)

            path = os.path.join(output_dir, f"asset_{asset_counter}_hero.png")
            cutout.save(path, "PNG")

            visual_assets.append({
                "path": path,
                "x": x1,
                "y": y1,
                "width": x2 - x1,
                "height": y2 - y1
            })

            # Mark in erase mask
            cv2.rectangle(combined_obj_mask, (x1, y1), (x2, y2), 255, -1)
            asset_counter += 1

        # 2. Process Logos & Badges (Precise local rim keying)
        for lb in layout_info["logo_boxes"]:
            x, y, bw, bh = lb["x"], lb["y"], lb["w"], lb["h"]
            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Estimate local background by sampling the outer 2-pixel border of the box
            rim = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
            local_bg = np.median(rim, axis=0)

            # Color difference against local background
            diff = np.linalg.norm(crop.astype(np.float32) - local_bg.astype(np.float32), axis=2)
            alpha = np.clip((diff - 8) / 22.0 * 255.0, 0, 255).astype(np.uint8)
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

            rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = alpha

            path = os.path.join(output_dir, f"asset_{asset_counter}_logo.png")
            cv2.imwrite(path, rgba)

            visual_assets.append({
                "path": path,
                "x": x1,
                "y": y1,
                "width": x2 - x1,
                "height": y2 - y1
            })

            cv2.rectangle(combined_obj_mask, (x1, y1), (x2, y2), 255, -1)
            asset_counter += 1

        return visual_assets, combined_obj_mask