import os
import cv2
import numpy as np
from PIL import Image
from rembg import remove, new_session


class VisualAssetSpecialist:
    """
    Alpha-matting specialist. Extracts hero subjects via rembg (U2-Net)
    and compact logos/badges via local rim transparency keying.
    """
    def __init__(self):
        print("[*] Initializing Matting Specialist (rembg u2netp)...")
        self.session = new_session("u2netp")

    @staticmethod
    def _save_rgba(rgba_img: np.ndarray, path: str):
        # Unicode-safe PNG write on Windows
        ok, buf = cv2.imencode(".png", rgba_img)
        if ok:
            buf.tofile(path)

    def process_assets(self, img_bgr: np.ndarray, layout_info: dict, text_mask: np.ndarray, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        h, w = img_bgr.shape[:2]
        total_area = h * w

        visual_assets = []
        obj_mask = np.zeros((h, w), dtype=np.uint8)
        asset_id = 0

        hero_boxes = layout_info.get("hero_boxes", [])
        logo_boxes = layout_info.get("logo_boxes", [])

        # 1. Hero Subjects (guided by Layout AI)
        if hero_boxes:
            for hb in hero_boxes:
                pad = 10
                x1 = max(0, hb["x"] - pad)
                y1 = max(0, hb["y"] - pad)
                x2 = min(w, hb["x"] + hb["w"] + pad)
                y2 = min(h, hb["y"] + hb["h"] + pad)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop_rgb = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                cutout = remove(Image.fromarray(crop_rgb), session=self.session)
                cutout_np = np.array(cutout)

                # Skip empty cutouts
                if np.count_nonzero(cutout_np[:, :, 3] > 25) < 200:
                    continue

                path = os.path.join(output_dir, f"asset_{asset_id}_hero.png")
                cutout.save(path, "PNG")

                visual_assets.append({
                    "path": path,
                    "x": int(x1),
                    "y": int(y1),
                    "width": int(x2 - x1),
                    "height": int(y2 - y1)
                })

                # Use actual alpha mask (dilated) so we don't over-erase background borders
                alpha_bin = (cutout_np[:, :, 3] > 25).astype(np.uint8) * 255
                alpha_bin = cv2.dilate(alpha_bin, np.ones((9, 9), np.uint8), iterations=1)
                obj_mask[y1:y2, x1:x2] = np.maximum(obj_mask[y1:y2, x1:x2], alpha_bin)
                asset_id += 1
        else:
            # Global saliency fallback if Layout AI found no hero box
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            salient_np = np.array(remove(Image.fromarray(img_rgb), session=self.session))
            alpha = salient_np[:, :, 3]
            if text_mask is not None:
                alpha = cv2.bitwise_and(alpha, cv2.bitwise_not(text_mask))

            _, alpha_bin = cv2.threshold(alpha, 35, 255, cv2.THRESH_BINARY)
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(alpha_bin, connectivity=8)

            for i in range(1, num_labels):
                x, y, bw, bh, area = stats[i]
                if area > (total_area * 0.04) and not (bw > w * 0.94 and bh > h * 0.94):
                    crop = salient_np[y:y+bh, x:x+bw]
                    path = os.path.join(output_dir, f"asset_{asset_id}_hero.png")
                    Image.fromarray(crop).save(path, "PNG")

                    visual_assets.append({
                        "path": path, "x": int(x), "y": int(y), "width": int(bw), "height": int(bh)
                    })
                    dilated = cv2.dilate(alpha_bin[y:y+bh, x:x+bw], np.ones((9, 9), np.uint8), iterations=1)
                    obj_mask[y:y+bh, x:x+bw] = np.maximum(obj_mask[y:y+bh, x:x+bw], dilated)
                    asset_id += 1

        # 2. Logos & Badges (Adaptive local rim keying)
        for lb in logo_boxes:
            pad = 4
            x1 = max(0, lb["x"] - pad)
            y1 = max(0, lb["y"] - pad)
            x2 = min(w, lb["x"] + lb["w"] + pad)
            y2 = min(h, lb["y"] + lb["h"] + pad)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Sample 1px outer rim for local background color
            rim = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
            local_bg = np.median(rim, axis=0)

            diff = np.linalg.norm(crop.astype(np.float32) - local_bg.astype(np.float32), axis=2)
            alpha = np.clip((diff - 10.0) / 24.0 * 255.0, 0, 255).astype(np.uint8)
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

            rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = alpha

            path = os.path.join(output_dir, f"asset_{asset_id}_logo.png")
            self._save_rgba(rgba, path)

            visual_assets.append({
                "path": path,
                "x": int(x1),
                "y": int(y1),
                "width": int(x2 - x1),
                "height": int(y2 - y1)
            })

            cv2.rectangle(obj_mask, (x1, y1), (x2, y2), 255, -1)
            asset_id += 1

        print(f"      [Matting AI] Exported {len(visual_assets)} transparent PNG asset(s).")
        return visual_assets, obj_mask