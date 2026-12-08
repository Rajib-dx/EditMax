import os
import urllib.request
import numpy as np
import cv2
import onnxruntime as ort

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lama_fp32.onnx")


class BackgroundRestorer:
    """
    Universal background restorer combining Telea boundary diffusion
    with LaMa (ONNX) neural texture synthesis.
    """
    def __init__(self, model_path=MODEL_PATH):
        os.makedirs(MODEL_DIR, exist_ok=True)
        if not os.path.exists(model_path):
            print("[*] Downloading LaMa ONNX checkpoint (~190 MB, one-time)...")
            hf_url = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
            urllib.request.urlretrieve(hf_url, model_path)
            print("    -> Download complete.")

        print("[*] Initializing Inpainting Specialist (LaMa ONNX)...")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"]
        )

    def _inpaint_lama(self, img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        orig_h, orig_w = img_bgr.shape[:2]

        img_512 = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_AREA)
        mask_512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        img_rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask_f = (mask_512 > 0).astype(np.float32)

        img_tensor = np.transpose(img_rgb, (2, 0, 1))[np.newaxis, ...]
        mask_tensor = mask_f[np.newaxis, np.newaxis, ...]

        outputs = self.session.run(None, {"image": img_tensor, "mask": mask_tensor})
        res = np.transpose(outputs[0][0], (1, 2, 0))

        # Auto-detect output scale ([0, 1] vs [0, 255]) to prevent white-box saturation
        if res.max() <= 1.5:
            res = res * 255.0

        res = np.clip(res, 0, 255).astype(np.uint8)
        res_bgr_512 = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
        return cv2.resize(res_bgr_512, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    def restore_background(self, img_bgr: np.ndarray, erase_mask: np.ndarray) -> np.ndarray:
        if erase_mask is None or cv2.countNonZero(erase_mask) == 0:
            return img_bgr.copy()

        # 1. Dilate slightly to eliminate anti-aliased edge halos
        dilated = cv2.dilate(erase_mask, np.ones((7, 7), np.uint8), iterations=1)

        # 2. Boundary diffusion pre-fill stabilizes large cutouts
        prefilled = cv2.inpaint(img_bgr, dilated, 5, cv2.INPAINT_TELEA)

        # 3. Neural texture synthesis via LaMa
        inpainted = self._inpaint_lama(prefilled, dilated)

        # 4. Soft feathered composite back onto unmasked pixels
        m_float = (dilated > 0).astype(np.float32)
        m_soft = cv2.GaussianBlur(m_float, (5, 5), 0)[:, :, np.newaxis]

        blended = (1.0 - m_soft) * img_bgr.astype(np.float32) + m_soft * inpainted.astype(np.float32)
        return np.clip(blended, 0, 255).astype(np.uint8)