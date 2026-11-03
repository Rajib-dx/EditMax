import cv2
import numpy as np
import easyocr

class UniversalTextEngine:
    def __init__(self, *args, **kwargs):
        print("[*] Initializing General OCR Engine (Indic + Latin)...")
        self.reader = easyocr.Reader(['bn', 'en'], gpu=False)

    def process(self, img_bgr: np.ndarray):
        h, w = img_bgr.shape[:2]

        # Multi-scale detection
        results = self.reader.readtext(
            img_bgr,
            text_threshold=0.25,
            link_threshold=0.25,
            low_text=0.20,
            slope_ths=0.2
        )

        text_elements = []
        text_mask = np.zeros((h, w), dtype=np.uint8)

        for bbox, text, conf in results:
            clean = "".join(ch for ch in text if ch.isalnum()).strip()
            if conf < 0.15 or len(clean) == 0:
                continue

            pts = np.array(bbox, dtype=np.int32)
            x_min = max(0, int(np.min(pts[:, 0])))
            x_max = min(w, int(np.max(pts[:, 0])))
            y_min = max(0, int(np.min(pts[:, 1])))
            y_max = min(h, int(np.max(pts[:, 1])))

            box_w = x_max - x_min
            box_h = y_max - y_min

            if box_w < 6 or box_h < 6:
                continue

            # Standard padding for inpainting
            pad_y = int(box_h * 0.12) + 5
            pad_x = int(box_w * 0.04) + 5
            cv2.rectangle(text_mask, (max(0, x_min - pad_x), max(0, y_min - pad_y)),
                                     (min(w, x_max + pad_x), min(h, y_max + pad_y)), 255, -1)

            # Auto color extraction
            crop = img_bgr[y_min:y_max, x_min:x_max]
            if crop.size > 0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                is_dark = np.mean(gray) < 128
                fg = crop[gray >= np.percentile(gray, 85)] if is_dark else crop[gray <= np.percentile(gray, 15)]
                r, g, b = np.median(fg, axis=0)[::-1] if len(fg) > 0 else (240, 220, 180)
            else:
                r, g, b = 240, 220, 180

            text_elements.append({
                "text": text.strip(),
                "x": x_min,
                "y": y_min,
                "width": box_w,
                "height": box_h,
                "color": (int(r), int(g), int(b)),
                "conf": float(conf)
            })

        return text_elements, text_mask