import os
import cv2
import numpy as np

try:
    from huggingface_hub import hf_hub_download
    from doclayout_yolo import YOLOv10
    USE_DOCLAYOUT = True
except ImportError:
    USE_DOCLAYOUT = False

class LayoutSpecialist:
    """
    Dedicated deep learning specialist for visual element detection.
    Detects: 'picture' (hero art), 'logo' (badges/seals/crests), 'title', 'text'.
    Works universally across modern, traditional, dark, and light posters.
    """
    def __init__(self):
        print("[*] Initializing Deep Layout Specialist (DocLayout-YOLO)...")
        self.model = None

        if USE_DOCLAYOUT:
            try:
                # Explicitly download the exact model weight to avoid the missing yolov10n.pt bug
                model_path = hf_hub_download(
                    repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                    filename="doclayout_yolo_docstructbench_imgsz1024.pt"
                )
                self.model = YOLOv10(model_path)
                print("[*] DocLayout-YOLO loaded successfully.")
            except Exception as e:
                print(f"[!] Warning: Failed loading DocLayout weights ({e}). Using vision fallback.")
                self.model = None
        else:
            print("[!] Warning: doclayout-yolo not found. Using vision fallback.")

    def detect_layout(self, img_bgr: np.ndarray):
        h, w = img_bgr.shape[:2]
        layout_elements = {
            "hero_boxes": [],
            "logo_boxes": [],
            "text_boxes": []
        }

        if self.model is not None:
            results = self.model.predict(img_bgr, imgsz=1024, conf=0.18, device="cpu", verbose=False)
            boxes = results[0].boxes
            
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = results[0].names[cls_id].lower()
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                
                x1, y1, x2, y2 = xyxy
                bw, bh = x2 - x1, y2 - y1
                
                if bw < 15 or bh < 15:
                    continue

                bbox = {"x": int(x1), "y": int(y1), "w": int(bw), "h": int(bh), "conf": conf}

                if any(k in cls_name for k in ["picture", "figure", "image"]):
                    if (bw * bh) > (h * w * 0.05):
                        layout_elements["hero_boxes"].append(bbox)
                    else:
                        layout_elements["logo_boxes"].append(bbox)
                elif any(k in cls_name for k in ["logo", "seal", "stamp", "badge", "icon"]):
                    layout_elements["logo_boxes"].append(bbox)
                elif any(k in cls_name for k in ["text", "title", "caption", "header"]):
                    layout_elements["text_boxes"].append(bbox)

        # Fallback if no logos were detected via layout classes
        if len(layout_elements["logo_boxes"]) == 0:
            layout_elements["logo_boxes"] = self._heuristic_logo_fallback(img_bgr, layout_elements["hero_boxes"])

        print(f"      [Layout AI] Identified: {len(layout_elements['hero_boxes'])} Hero Object(s), "
              f"{len(layout_elements['logo_boxes'])} Logo/Badge(s).")
        return layout_elements

    def _heuristic_logo_fallback(self, img_bgr, hero_boxes):
        """Fallback only if zero logos detected by deep model"""
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 180)

        for hb in hero_boxes:
            cv2.rectangle(edges, (hb["x"], hb["y"]), (hb["x"] + hb["w"], hb["y"] + hb["h"]), 0, -1)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        fallback_logos = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            aspect = float(bw) / float(bh)
            if (600 < area < (h * w * 0.06)) and (0.45 <= aspect <= 2.2) and bw >= 22 and bh >= 22:
                fallback_logos.append({"x": x, "y": y, "w": bw, "h": bh, "conf": 0.5})
        return fallback_logos