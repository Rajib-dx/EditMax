import cv2
import numpy as np
import easyocr


class UniversalTextEngine:
    """
    Multilingual OCR specialist. Extracts editable text, coordinates,
    and foreground colors while protecting detected logo boxes from being sliced.
    """
    def __init__(self, languages=None, *args, **kwargs):
        self.languages = languages or ['bn', 'en']
        print(f"[*] Initializing Text Specialist (EasyOCR: {self.languages})...")
        self.reader = easyocr.Reader(self.languages, gpu=False, verbose=False)

    @staticmethod
    def _is_inside_logo(x1, y1, x2, y2, logo_boxes) -> bool:
        t_area = max(1, (x2 - x1) * (y2 - y1))
        for lb in logo_boxes:
            lx1, ly1 = lb["x"], lb["y"]
            lx2, ly2 = lx1 + lb["w"], ly1 + lb["h"]
            ix1, iy1 = max(x1, lx1), max(y1, ly1)
            ix2, iy2 = min(x2, lx2), min(y2, ly2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if (inter / float(t_area)) > 0.50:
                return True
        return False

    def process(self, img_bgr: np.ndarray, logo_boxes: list = None):
        h, w = img_bgr.shape[:2]
        logo_boxes = logo_boxes or []

        results = self.reader.readtext(
            img_bgr,
            text_threshold=0.30,
            link_threshold=0.25,
            low_text=0.25,
            slope_ths=0.2
        )

        text_elements = []
        text_mask = np.zeros((h, w), dtype=np.uint8)

        for bbox, text, conf in results:
            clean = "".join(ch for ch in text if ch.isalnum()).strip()
            if conf < 0.18 or len(clean) == 0:
                continue

            pts = np.array(bbox, dtype=np.int32)
            x_min = max(0, int(np.min(pts[:, 0])))
            x_max = min(w, int(np.max(pts[:, 0])))
            y_min = max(0, int(np.min(pts[:, 1])))
            y_max = min(h, int(np.max(pts[:, 1])))

            box_w = x_max - x_min
            box_h = y_max - y_min

            # Filter microscopic noise or giant false positives
            if box_w < 8 or box_h < 10 or box_h > (h * 0.40):
                continue

            # Protect logos from having their internal micro-print carved out
            if self._is_inside_logo(x_min, y_min, x_max, y_max, logo_boxes):
                continue

            # Generous padded mask for clean neural inpainting
            pad_y = int(box_h * 0.14) + 5
            pad_x = int(box_w * 0.05) + 5
            cv2.rectangle(
                text_mask,
                (max(0, x_min - pad_x), max(0, y_min - pad_y)),
                (min(w, x_max + pad_x), min(h, y_max + pad_y)),
                255,
                -1
            )

            # Adaptive foreground text color sampling
            crop = img_bgr[y_min:y_max, x_min:x_max]
            r, g, b = 240, 220, 180
            if crop.size > 0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                is_dark_bg = np.mean(gray) < 128
                thresh = np.percentile(gray, 85) if is_dark_bg else np.percentile(gray, 15)
                fg_pixels = crop[gray >= thresh] if is_dark_bg else crop[gray <= thresh]
                if len(fg_pixels) > 0:
                    med = np.median(fg_pixels, axis=0)
                    b, g, r = int(np.clip(med[0], 0, 255)), int(np.clip(med[1], 0, 255)), int(np.clip(med[2], 0, 255))

            text_elements.append({
                "text": text.strip(),
                "x": x_min,
                "y": y_min,
                "width": box_w,
                "height": box_h,
                "color": (r, g, b),
                "conf": float(conf)
            })

        print(f"      [Text AI] Extracted {len(text_elements)} editable text block(s).")
        return text_elements, text_mask