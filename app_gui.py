import os
import tkinter as tk
from tkinter import filedialog
from pipeline import process_poster
from core.layout_specialist import LayoutSpecialist
from core.text_engine import UniversalTextEngine
from core.segmenter import VisualAssetSpecialist
from core.lama_onnx import BackgroundRestorer


def select_images_and_run():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    print("\n[+] Opening File Explorer... Select one or more poster images.")
    selected_files = filedialog.askopenfilenames(
        title="EditMax — Select Poster / Thumbnail Image(s)",
        filetypes=[
            ("Image files", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"),
            ("All files", "*.*")
        ]
    )

    if not selected_files:
        print("[!] No files selected. Exiting.")
        return

    print(f"\n[+] Selected {len(selected_files)} file(s). Preloading specialists...")
    layout_ai = LayoutSpecialist()
    text_ai = UniversalTextEngine()
    matting_ai = VisualAssetSpecialist()
    restorer_ai = BackgroundRestorer()

    for idx, img_path in enumerate(selected_files, 1):
        print(f"\n>>> [{idx}/{len(selected_files)}] {os.path.basename(img_path)}")
        try:
            process_poster(img_path, layout_ai, text_ai, matting_ai, restorer_ai)
        except Exception as e:
            print(f"[!] Failed on {img_path}: {e}")

    print("\n" + "=" * 54)
    print("ALL FILES PROCESSED!")
    print(f"Outputs saved in: {os.path.abspath('output')}")
    print("=" * 54)


if __name__ == "__main__":
    select_images_and_run()