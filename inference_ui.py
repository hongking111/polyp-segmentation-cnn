from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageTk

from config import AREA_GRADE_THRESHOLDS, DEVICE, IMAGE_SIZE, MODEL_PATH, SOURCE_DATA, THRESHOLD
from train_cnn import SmallUNet

BG, CARD, CARD2 = "#0f172a", "#172033", "#1e293b"
TEXT, MUTED, BLUE, GREEN = "#e5e7eb", "#94a3b8", "#38bdf8", "#34d399"


class SegmentationUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Polyp Segmentation Tool")
        self.root.geometry("1500x860")
        self.root.minsize(1100, 700)
        self.root.configure(bg=BG)
        self.device = torch.device(DEVICE or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SmallUNet().to(self.device)
        self.current_image = None
        self.current_gt = None
        self.current_mask = None
        self.current_overlay = None
        self.status_var = tk.StringVar(value="Select an image to start analysis")
        self.device_var = tk.StringVar(value=f"Device: {self.device}")
        self.analysis_var = tk.StringVar(value="Auxiliary assessment: waiting for segmentation")
        self.current_model_path = Path(MODEL_PATH)
        self.model_ready = self._load_model(self.current_model_path)
        self._build_ui()
        if not self.model_ready:
            self.status_var.set(f"Model weights not found: {MODEL_PATH}")

    def _load_model(self, path: Path):
        if not path.exists():
            return False
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state["model"] if "model" in state else state)
            self.model.eval()
            return True
        except Exception as exc:
            messagebox.showerror("Model Load Error", str(exc))
            return False

    def _build_ui(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(16, 9), background=BLUE, foreground="#082f49", borderwidth=0)
        style.map("Primary.TButton", background=[("active", "#7dd3fc")])
        style.configure("Secondary.TButton", font=("Segoe UI", 10), padding=(14, 9), background=CARD2, foreground=TEXT, borderwidth=0)
        style.map("Secondary.TButton", background=[("active", "#334155")])

        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill=tk.BOTH, expand=True, padx=28, pady=22)
        header = tk.Frame(outer, bg=BG)
        header.pack(fill=tk.X, pady=(0, 18))
        tk.Label(header, text="Polyp Segmentation", font=("Segoe UI", 25, "bold"), fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(header, text="Generate a polyp mask and compare it with the ground truth", font=("Segoe UI", 11), fg=MUTED, bg=BG).pack(anchor="w", pady=(5, 0))

        control = tk.Frame(outer, bg=CARD, padx=16, pady=14)
        control.pack(fill=tk.X, pady=(0, 18))
        ttk.Button(control, text="Select Image", style="Primary.TButton", command=self.choose_image).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(control, text="Select Model", style="Secondary.TButton", command=self.choose_model).pack(side=tk.LEFT, padx=5)
        self.choose_mask_button = ttk.Button(control, text="Select Ground Truth", style="Secondary.TButton", command=self.choose_mask, state=tk.DISABLED)
        self.choose_mask_button.pack(side=tk.LEFT, padx=5)
        self.segment_button = ttk.Button(control, text="Run Segmentation", style="Secondary.TButton", command=self.segment, state=tk.DISABLED)
        self.segment_button.pack(side=tk.LEFT, padx=5)
        self.save_button = ttk.Button(control, text="Save Results", style="Secondary.TButton", command=self.save_result, state=tk.DISABLED)
        self.save_button.pack(side=tk.LEFT, padx=5)
        tk.Label(control, textvariable=self.device_var, font=("Segoe UI", 10), fg=GREEN, bg=CARD).pack(side=tk.RIGHT)

        self.panel_area = tk.Frame(outer, bg=BG)
        self.panel_area.pack(fill=tk.BOTH, expand=True)
        self.image_label = self._make_panel("Original Image", "No image selected", 0)
        self.gt_label = self._make_panel("Ground Truth Mask", "Loaded automatically for dataset images", 1)
        self.mask_label = self._make_panel("Predicted Mask", "Waiting for segmentation", 2)
        self.overlay_label = self._make_panel("Prediction Overlay", "Waiting for segmentation", 3)

        analysis = tk.Frame(outer, bg="#13243a", padx=14, pady=10)
        analysis.pack(fill=tk.X, pady=(16, 0))
        tk.Label(analysis, text="AUXILIARY ASSESSMENT", font=("Segoe UI", 9, "bold"), fg=BLUE, bg="#13243a").pack(anchor="w")
        tk.Label(analysis, textvariable=self.analysis_var, font=("Segoe UI", 11, "bold"), fg=TEXT, bg="#13243a", anchor="w").pack(anchor="w", pady=(3, 0))
        tk.Label(analysis, text="For clinical review and early screening reference only; not a clinical diagnosis.", font=("Segoe UI", 9), fg=MUTED, bg="#13243a", anchor="w").pack(anchor="w", pady=(3, 0))

        footer = tk.Frame(outer, bg=BG)
        footer.pack(fill=tk.X, pady=(16, 0))
        tk.Label(footer, textvariable=self.status_var, font=("Segoe UI", 10), fg=MUTED, bg=BG, anchor="w").pack(side=tk.LEFT)
        tk.Label(footer, text="Local model · CUDA accelerated", font=("Segoe UI", 9), fg="#64748b", bg=BG).pack(side=tk.RIGHT)

    def _make_panel(self, title, placeholder, column):
        card = tk.Frame(self.panel_area, bg=CARD, padx=12, pady=12)
        card.grid(row=0, column=column, sticky="nsew", padx=6)
        self.panel_area.columnconfigure(column, weight=1, uniform="preview")
        self.panel_area.rowconfigure(0, weight=1)
        tk.Label(card, text=title, font=("Segoe UI", 12, "bold"), fg=TEXT, bg=CARD).pack(anchor="w", pady=(0, 10))
        box = tk.Frame(card, bg=CARD2)
        box.pack(fill=tk.BOTH, expand=True)
        label = tk.Label(box, text=placeholder, font=("Segoe UI", 10), fg=MUTED, bg=CARD2, anchor="center")
        label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        return label

    @staticmethod
    def _fit_preview(image, max_size=(340, 570)):
        preview = image.copy()
        preview.thumbnail(max_size, Image.Resampling.LANCZOS)
        return preview

    def _show(self, label, image):
        photo = ImageTk.PhotoImage(self._fit_preview(image))
        label.configure(image=photo, text="")
        label.image = photo

    def _find_ground_truth(self, image_path: Path):
        candidates = []
        for parent in image_path.parents:
            if parent.name == "images":
                candidates.append(parent.parent / "masks" / image_path.parent.name / image_path.name)
                break
        if image_path.stem.startswith("frame_"):
            candidates.append(SOURCE_DATA / "PNG" / "Ground Truth" / f"{int(image_path.stem[6:])}.png")
        else:
            candidates.append(SOURCE_DATA / "PNG" / "Ground Truth" / image_path.name)
        for candidate in candidates:
            if candidate.is_file():
                return Image.open(candidate).convert("L")
        return None

    def choose_image(self):
        path = filedialog.askopenfilename(title="Select Polyp Image", filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            image_path = Path(path)
            self.current_image = Image.open(image_path).convert("RGB")
            self.current_gt = self._find_ground_truth(image_path)
        except Exception as exc:
            messagebox.showerror("Image Read Error", str(exc))
            return
        self.current_mask = None
        self.current_overlay = None
        self._show(self.image_label, self.current_image)
        if self.current_gt is None:
            self.gt_label.configure(image="", text="Ground truth not found")
        else:
            self._show(self.gt_label, self.current_gt)
        self.mask_label.configure(image="", text="Waiting for segmentation")
        self.overlay_label.configure(image="", text="Waiting for segmentation")
        self.analysis_var.set("Auxiliary assessment: waiting for segmentation")
        self.choose_mask_button.configure(state=tk.NORMAL)
        self.segment_button.configure(state=tk.NORMAL if self.model_ready else tk.DISABLED)
        self.save_button.configure(state=tk.DISABLED)
        status = "Ground truth loaded" if self.current_gt is not None else "Ground truth not found"
        self.status_var.set(f"Selected: {image_path.name}  ·  {status}")

    def choose_mask(self):
        path = filedialog.askopenfilename(title="Select Ground Truth Mask", filetypes=[("Mask images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.current_gt = Image.open(path).convert("L")
            self._show(self.gt_label, self.current_gt)
            self.status_var.set(f"Ground truth loaded manually: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Mask Read Error", str(exc))

    def choose_model(self):
        path = filedialog.askopenfilename(title="Select Model Weights", filetypes=[("PyTorch weights", "*.pt *.pth"), ("All files", "*.*")])
        if not path:
            return
        if self._load_model(Path(path)):
            self.current_model_path = Path(path)
            if self.current_image is not None:
                self.segment_button.configure(state=tk.NORMAL)
            self.status_var.set(f"Model loaded: {Path(path).name}  ·  Device: {self.device}")

    def segment(self):
        if self.current_image is None or not self.model_ready:
            return
        try:
            original = self.current_image
            resized = original.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                probability = torch.sigmoid(self.model(tensor))[0, 0].cpu().numpy()
            small_mask = (probability > THRESHOLD).astype(np.uint8) * 255
            mask = Image.fromarray(small_mask, mode="L").resize(original.size, Image.Resampling.NEAREST)
            overlay = Image.composite(Image.new("RGB", original.size, (239, 68, 68)), original, mask.point(lambda p: int(p * 0.42)))
            self.current_mask, self.current_overlay = mask, overlay
            self._show(self.mask_label, mask)
            self._show(self.overlay_label, overlay)
            pixels = int(np.asarray(mask).astype(bool).sum())
            ratio = pixels / float(mask.width * mask.height)
            grade = next(label for limit, label in AREA_GRADE_THRESHOLDS if ratio <= limit)
            self.analysis_var.set(f"Lesion area ratio: {ratio:.2%}   |   Reference level: {grade}")
            self.status_var.set(f"Segmentation complete  ·  Polyp pixels: {pixels:,}  ·  Threshold: {THRESHOLD}")
            self.save_button.configure(state=tk.NORMAL)
        except Exception as exc:
            messagebox.showerror("Segmentation Error", str(exc))

    def save_result(self):
        if self.current_mask is None or self.current_overlay is None:
            return
        path = filedialog.asksaveasfilename(title="Save Segmentation Results", defaultextension=".png", filetypes=[("PNG image", "*.png")], initialfile="polyp_segmentation.png")
        if not path:
            return
        try:
            output = Path(path)
            self.current_overlay.save(output)
            mask_path = output.with_name(output.stem + "_mask.png")
            self.current_mask.save(mask_path)
            messagebox.showinfo("Saved Successfully", f"Prediction overlay:\n{output}\n\nPredicted mask:\n{mask_path}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))


if __name__ == "__main__":
    app = tk.Tk()
    SegmentationUI(app)
    app.mainloop()
