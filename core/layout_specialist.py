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
    Deep learning layout detector (DocLayout-YOLO).
    Classifies hero illustrations, compact logos/badges, and text regions
    without hardcoded coordinates or color assumptions.
    """
    def __init__(self):
        print("[*] Initializing Layout Specialist (DocLayout-YOLO)...")
        self.model = None

        if USE_DOCLAYOUT:
            try:
                model_path = hf_hub_download(
                    repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                    filename="doclayout_yolo_docstructbench_imgsz1024.pt"
                )
                self.model = YOLOv10(model_path)
                print("    -> DocLayout-YOLO loaded.")
            except Exception as e:
                print(f"[!] DocLayout-YOLO load warning ({e}). Using vision fallback.")
                self.model = None
        else:
            print("[!] doclayout-yolo not installed. Using vision fallback.")

    @staticmethod
    def _iou(box_a, box_b) -> float:
        ax1, ay1 = box_a["x"], box_a["y"]
        ax2, ay2 = ax1 + box_a["w"], ay1 + box_a["h"]
        bx1, by1 = box_b["x"], box_b["y"]
        bx2, by2 = bx1 + box_b["w"], by1 + box_b["h"]

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = box_a["w"] * box_a["h"]
        area_b = box_b["w"] * box_b["h"]
        return inter / float(area_a + area_b - inter + 1e-6)

    def _deduplicate(self, boxes: list, iou_thresh: float = 0.45) -> list:
        boxes = sorted(boxes, key=lambda b: b["conf"], reverse=True)
        kept = []
        for b in boxes:
            if all(self._iou(b, k) < iou_thresh for k in kept):
                kept.append(b)
        return kept

    def detect_layout(self, img_bgr: np.ndarray) -> dict:
        h, w = img_bgr.shape[:2]
        total_area = h * w
        layout = {"hero_boxes": [], "logo_boxes": [], "text_boxes": []}

        if self.model is not None:
            results = self.model.predict(
                img_bgr, imgsz=1024, conf=0.18, device="cpu", verbose=False
            )
            boxes = results[0].boxes

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = results[0].names[cls_id].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                bw, bh = x2 - x1, y2 - y1

                if bw < 15 or bh < 15:
                    continue
                # Skip full-canvas frames
                if bw > w * 0.94 and bh > h * 0.94:
                    continue

                bbox = {"x": int(x1), "y": int(y1), "w": int(bw), "h": int(bh), "conf": conf}

                if any(k in cls_name for k in ["picture", "figure", "image"]):
                    if (bw * bh) > (total_area * 0.045):
                        layout["hero_boxes"].append(bbox)
                    else:
                        layout["logo_boxes"].append(bbox)
                elif any(k in cls_name for k in ["logo", "seal", "stamp", "badge", "icon"]):
                    layout["logo_boxes"].append(bbox)
                elif any(k in cls_name for k in ["text", "title", "caption", "header"]):
                    layout["text_boxes"].append(bbox)

        layout["hero_boxes"] = self._deduplicate(layout["hero_boxes"])
        layout["logo_boxes"] = self._deduplicate(layout["logo_boxes"])

        # General fallback if deep model missed compact emblems/badges
        if len(layout["logo_boxes"]) == 0:
            layout["logo_boxes"] = self._fallback_logo_detector(img_bgr, layout["hero_boxes"])

        print(
            f"      [Layout AI] {len(layout['hero_boxes'])} Hero(s), "
            f"{len(layout['logo_boxes'])} Logo/Badge(s)."
        )
        return layout

    def _fallback_logo_detector(self, img_bgr: np.ndarray, hero_boxes: list) -> list:
        h, w = img_bgr.shape[:2]
        total_area = h * w
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 180)

        for hb in hero_boxes:
            cv2.rectangle(
                edges,
                (hb["x"], hb["y"]),
                (hb["x"] + hb["w"], hb["y"] + hb["h"]),
                0,
                -1
            )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        grouped = cv2.dilate(edges, kernel, iterations=2)
        grouped = cv2.morphologyEx(grouped, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        logos = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            aspect = float(bw) / float(bh + 1e-6)
            if (500 < area < total_area * 0.06) and (0.4 <= aspect <= 2.4) and bw >= 20 and bh >= 20:
                if cv2.countNonZero(edges[y:y+bh, x:x+bw]) >= 35:
                    logos.append({"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "conf": 0.5})
        return logos