import os
import cv2
import numpy as np
from PIL import Image

class LogoBadgeSpecialist:
    """
    Dedicated specialist for detecting and cutting compact graphic symbols:
    institutional seals, corporate marks, sponsor logos, and corner badges.
    """
    def __init__(self):
        print("[*] Initializing Logo & Badge Specialist...")

    def detect_and_extract(self, img_bgr: np.ndarray, text_mask: np.ndarray, hero_mask: np.ndarray, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        h, w = img_bgr.shape[:2]
        total_pixels = h * w

        # 1. High-frequency edge density map (identifies detailed graphic symbols)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        # 2. Exclude regions already claimed by Hero or Text
        forbidden_mask = np.zeros((h, w), dtype=np.uint8)
        if text_mask is not None:
            forbidden_mask = cv2.bitwise_or(forbidden_mask, text_mask)
        if hero_mask is not None:
            forbidden_mask = cv2.bitwise_or(forbidden_mask, hero_mask)

        clean_edges = cv2.bitwise_and(edges, cv2.bitwise_not(forbidden_mask))

        # 3. Morphological grouping to merge logo strokes into unified bounding shapes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        grouped = cv2.dilate(clean_edges, kernel, iterations=2)
        grouped = cv2.morphologyEx(grouped, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        logo_assets = []
        logo_mask = np.zeros((h, w), dtype=np.uint8)
        logo_idx = 0

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            aspect_ratio = float(bw) / float(bh)

            # Logo Geometric Constraints (universal across posters):
            # - Area: between 500px and 7% of total canvas
            # - Aspect ratio: between 0.4 and 2.5 (compact/circular/rectangular, not long bars)
            # - Minimum width/height: 20px
            if (500 < area < total_pixels * 0.07) and (0.4 <= aspect_ratio <= 2.5) and (bw >= 20 and bh >= 20):
                # Check that this region has actual edge complexity (not just an empty smooth area)
                roi_edges = clean_edges[y:y+bh, x:x+bw]
                if cv2.countNonZero(roi_edges) < 40:
                    continue

                pad = 4
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + bw + pad)
                y2 = min(h, y + bh + pad)

                crop_bgr = img_bgr[y1:y2, x1:x2]

                # Adaptive border transparency keying
                # Sample the 1-pixel outer rim of the crop to estimate the local background color
                rim_pixels = np.concatenate([
                    crop_bgr[0, :], crop_bgr[-1, :], crop_bgr[:, 0], crop_bgr[:, -1]
                ], axis=0)
                local_bg = np.median(rim_pixels, axis=0)

                diff = np.linalg.norm(crop_bgr.astype(np.float32) - local_bg.astype(np.float32), axis=2)
                alpha = np.clip((diff - 10) / 25.0 * 255.0, 0, 255).astype(np.uint8)
                alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

                rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
                rgba[:, :, 3] = alpha

                asset_path = os.path.join(output_dir, f"logo_{logo_idx}.png")
                cv2.imwrite(asset_path, rgba)

                logo_assets.append({
                    "path": asset_path,
                    "x": int(x1),
                    "y": int(y1),
                    "width": int(x2 - x1),
                    "height": int(y2 - y1)
                })

                # Mark region for inpainting
                cv2.rectangle(logo_mask, (x1, y1), (x2, y2), 255, -1)
                logo_idx += 1

        print(f"      [Logo Specialist] Found {len(logo_assets)} logos/badges.")
        return logo_assets, logo_mask