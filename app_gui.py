import os
import sys
import tkinter as tk
from tkinter import filedialog
from pipeline import process_poster
from core.layout_specialist import LayoutSpecialist
from core.text_engine import UniversalTextEngine
from core.segmenter import VisualAssetSpecialist
from core.lama_onnx import BackgroundRestorer

def select_images_and_run():
    # Hide the blank root Tkinter window
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    print("\n[+] Opening File Explorer... Please select image(s).")
    
    # Open standard multi-selection file dialog
    selected_files = filedialog.askopenfilenames(
        title="Select Poster / Thumbnail Images",
        filetypes=[
            ("Image files", "*.png;*.jpg;*.jpeg;*.webp"),
            ("All files", "*.*")
        ]
    )

    if not selected_files:
        print("[!] No files selected. Exiting.")
        return

    print(f"\n[+] Selected {len(selected_files)} file(s). Preloading models...")

    # Load all models once into memory
    layout_ai = LayoutSpecialist()
    text_ai = UniversalTextEngine()
    matting_ai = VisualAssetSpecialist()
    restorer_ai = BackgroundRestorer()

    for idx, img_path in enumerate(selected_files, 1):
        print(f"\n>>> [{idx}/{len(selected_files)}] Starting: {img_path}")
        process_poster(img_path, layout_ai, text_ai, matting_ai, restorer_ai)

    print("\n" + "=" * 50)
    print("ALL FILES PROCESSED SUCCESSFULLY!")
    print(f"Check outputs in: {os.path.abspath('output')}")
    print("=" * 50)

if __name__ == "__main__":
    select_images_and_run()