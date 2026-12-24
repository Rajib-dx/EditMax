# EditMax — Reverse Layout Engine

**EditMax** is an automated computer-vision pipeline that reverse-engineers static poster, flyer, and thumbnail images into **multi-layer, fully editable PowerPoint (`.pptx`) presentations**.

Instead of relying on brittle, image-specific heuristics, EditMax uses a modular **Multi-Specialist AI Architecture** that separates typography, hero artwork, logos/badges, and background textures into independent, movable layers.

---

## Key Features

* **Deep Layout Understanding (`DocLayout-YOLO`)**: Automatically classifies hero illustrations, compact logos, institutional seals, and badges across varying poster styles.
* **Multilingual Typography Extraction (`EasyOCR`)**: Detects and transcribes text (including English and Bengali/Indic scripts), samples foreground font colors, and protects detected logos from being sliced by micro-print OCR.
* **Transparent Asset Matting (`rembg` + Rim Keying)**: Extracts hero subjects with clean alpha channels via U²-Net (`u2netp`) and isolates compact logos/emblems using adaptive local background keying.
* **Neural Background Restoration (`LaMa` ONNX + Telea)**: Erases text, hero cutouts, and logos from the canvas, synthesizing a clean, artifact-free background across solid colors, gradients, and textures.
* **Native PowerPoint Compilation (`python-pptx`)**: Rebuilds the design at exact aspect ratios and coordinates with strict Z-ordering (`Background` $\rightarrow$ `Visual Assets` $\rightarrow$ `Editable Text`).
* **One-Click Windows GUI & CLI Support**: Includes a double-click `.bat` launcher with a native Windows multi-file picker, plus full CLI and batch folder processing.

---

## Architecture

```text
Input Image (PNG / JPG / WEBP / BMP)
   │
   ├──► [1. Layout Specialist]      DocLayout-YOLO (Hero & Logo bounding boxes)
   ├──► [2. Text Specialist]        EasyOCR (Editable text, colors & text mask)
   ├──► [3. Matting Specialist]     rembg U²-Net + Rim Keying (Transparent PNGs)
   ├──► [4. Inpainting Specialist]  Telea Pre-fill + LaMa ONNX (Clean canvas)
   └──► [5. PPTX Compiler]          python-pptx (Layered editable presentation)
```

---

## Project Structure

```text
EditMax/
├── core/
│   ├── __init__.py
│   ├── layout_specialist.py   # DocLayout-YOLO detector + IoU deduplication
│   ├── text_engine.py         # Multilingual OCR + logo-overlap protection
│   ├── segmenter.py           # Hero alpha matting + adaptive logo rim keying
│   ├── lama_onnx.py           # Hybrid Telea + LaMa ONNX background restorer
│   └── pptx_compiler.py       # Multi-layer PowerPoint slide assembler
├── input/                     # Drop images here for batch processing
├── output/                    # Generated .pptx files, clean backgrounds & assets
├── models/                    # Auto-downloaded ONNX weights (gitignored)
├── pipeline.py                # Core CLI & batch orchestrator
├── app_gui.py                 # Native Windows multi-file picker GUI
├── Run_EditMax.bat            # Double-click Windows launcher
├── requirements.txt           # Python dependencies
├── .gitignore
└── LICENSE
```

---

## Installation

### Prerequisites
* Python **3.10+** (Windows recommended for the `.bat` GUI launcher)
* Internet connection on first run (to auto-download neural model checkpoints)

### Setup

1. **Clone the repository**
   ```powershell
   git clone https://github.com/CodeXRoy/EditMax.git
   cd EditMax
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```powershell
   python -c "import cv2, easyocr, rembg, onnxruntime, doclayout_yolo, pptx; print('EditMax Ready!')"
   ```

> **Note:** On the first run, EditMax will automatically download the required pretrained weights (`DocLayout-YOLO`, `LaMa ONNX` ~190 MB, `u2netp`, and `EasyOCR` language models) into local cache/model directories. Subsequent runs execute offline on CPU.

---

## Usage

### Option 1: Double-Click GUI (Recommended on Windows)
1. Double-click **`Run_EditMax.bat`**.
2. Select one or multiple poster images in the File Explorer dialog and click **Open**.
3. Wait for processing to finish—your editable slides and assets will appear in `output/`.

### Option 2: Command Line (Single or Multiple Files)
```powershell
python pipeline.py path/to/poster1.png path/to/poster2.jpg
```

### Option 3: Batch Folder Mode
1. Place any number of images into the `input/` folder.
2. Run:
   ```powershell
   python pipeline.py
   ```

---

## Output Artifacts

For each processed image (e.g., `poster.png`), EditMax generates:
* `output/poster_editable.pptx` — The multi-layer PowerPoint file ready for PowerPoint or Canva.
* `output/poster_clean_bg.png` — The restored, text-free and object-free background canvas.
* `output/assets/poster/` — Individual transparent `.png` cutouts for every detected hero illustration and logo/badge.

---

## License & Copyright

**Copyright (c) 2026 Rajib Singha Roy. All Rights Reserved.**

This software and its associated documentation are proprietary and confidential. No permission is granted to any person or entity to use, copy, modify, merge, publish, distribute, sublicense, or sell copies of this software without the express written consent of the copyright owner. See the [LICENSE](LICENSE) file for full details.
