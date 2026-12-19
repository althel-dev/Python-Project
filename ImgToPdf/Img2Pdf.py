"""
Requirement:
    opencv-python-headless>=4.8
    numpy>=1.24
    Pillow>=10.0
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageEnhance, ImageOps


PAGE_SIZES_MM = {
    "A3": (297, 420),
    "A4": (210, 297),
    "A5": (148, 210),
}
DEFAULT_PAGE_SIZE = "A4"
EXPORT_DPI = 300  

PREVIEW_MAX_W = 620
PREVIEW_MAX_H = 720
THUMB_SIZE = (72, 96)
HANDLE_RADIUS = 7


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    """Warp the quadrilateral `pts` in `image` into a top-down rectangle."""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b), 1)

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b), 1)

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )
    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, m, (max_width, max_height))
    return warped


def detect_document_corners(bgr_image):
    """
    Try to auto-detect the 4 corners of a document in the image.
    Returns a (4,2) float32 array in ORIGINAL image coordinates,
    or None if no confident quadrilateral was found (caller should
    fall back to the full image bounds).
    """
    h, w = bgr_image.shape[:2]
    ratio = 1000.0 / w if w > 1000 else 1.0
    small = cv2.resize(bgr_image, (int(w * ratio), int(h * ratio)))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur, 50, 150)
    edged = cv2.dilate(edged, None, iterations=2)
    edged = cv2.erode(edged, None, iterations=1)

    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    small_area = small.shape[0] * small.shape[1]
    best = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx)
            if area > 0.2 * small_area:
                best = approx
                break

    if best is None:
        return None

    pts = best.reshape(4, 2).astype("float32") / ratio
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts


def enhance_image(pil_img: Image.Image) -> Image.Image:

    img = ImageOps.autocontrast(pil_img, cutoff=1)
    img = ImageEnhance.Sharpness(img).enhance(1.5)
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Brightness(img).enhance(1.04)
    return img


def fit_on_page(img: Image.Image, page_size_mm, dpi=EXPORT_DPI) -> Image.Image:
    """Place `img` centered on a white page of `page_size_mm`, scaled to fit."""
    mm_w, mm_h = page_size_mm
    page_w_px = int(round(mm_w / 25.4 * dpi))
    page_h_px = int(round(mm_h / 25.4 * dpi))

    page = Image.new("RGB", (page_w_px, page_h_px), "white")

    img_w, img_h = img.size
    scale = min(page_w_px / img_w, page_h_px / img_h)
    new_w = max(1, int(img_w * scale))
    new_h = max(1, int(img_h * scale))
    resized = img.resize((new_w, new_h), Image.LANCZOS)

    x = (page_w_px - new_w) // 2
    y = (page_h_px - new_h) // 2
    page.paste(resized, (x, y))
    return page


class PageImage:
    def __init__(self, path):
        self.path = path
        self.filename = os.path.basename(path)
        self.original = Image.open(path).convert("RGB")
        self.corners = None      
        self.cropped = None      
        self.enhanced = None    
        self.enhance_enabled = True
        self._auto_detect_and_crop()

    def _auto_detect_and_crop(self):
        bgr = cv2.cvtColor(np.array(self.original), cv2.COLOR_RGB2BGR)
        corners = detect_document_corners(bgr)
        if corners is None:
            h, w = bgr.shape[:2]
            corners = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32"
            )
        self.corners = corners
        self.recrop()

    def recrop(self):
        bgr = cv2.cvtColor(np.array(self.original), cv2.COLOR_RGB2BGR)
        warped = four_point_transform(bgr, self.corners)
        self.cropped = Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
        self.re_enhance()

    def re_enhance(self):
        self.enhanced = enhance_image(self.cropped) if self.enhance_enabled else self.cropped

    def result_image(self) -> Image.Image:
        return self.enhanced

    def reset_corners(self):
        h, w = np.array(self.original).shape[:2]
        self.corners = np.array(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32"
        )
        self.recrop()

    def thumbnail(self):
        img = self.result_image().copy()
        img.thumbnail(THUMB_SIZE)
        return img


# GUI

class ScrollableList(ttk.Frame):
    """A vertically scrollable frame used for the page list."""

    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, width=250, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)

        self.inner.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image to PDF Converter")
        self.geometry("1180x760")
        self.minsize(1000, 640)

        self.pages = []        
        self.selected_index = None
        self.mode = tk.StringVar(value="result") 
        self.page_size_var = tk.StringVar(value=DEFAULT_PAGE_SIZE)

        self._scale = 1.0
        self._offset = (0, 0)
        self._display_corners = None 
        self._drag_idx = None

        self._thumb_refs = {}  
        self._preview_imgtk = None

        self._build_ui()

    # UI construction
   
    def _build_ui(self):
        root = ttk.Frame(self, padding=8)
        root.pack(fill="both", expand=True)

        left = ttk.Frame(root, width=270)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        ttk.Button(left, text="＋ Add Images...", command=self.add_images).pack(
            fill="x", pady=(0, 6)
        )
        ttk.Label(left, text="Pages (click to preview):").pack(anchor="w")

        self.list_frame = ScrollableList(left)
        self.list_frame.pack(fill="both", expand=True, pady=(4, 0))

        center = ttk.Frame(root)
        center.pack(side="left", fill="both", expand=True, padx=(0, 8))

        mode_bar = ttk.Frame(center)
        mode_bar.pack(fill="x", pady=(0, 6))
        ttk.Radiobutton(
            mode_bar, text="Result preview", variable=self.mode, value="result",
            command=self.refresh_preview,
        ).pack(side="left")
        ttk.Radiobutton(
            mode_bar, text="Adjust crop corners", variable=self.mode, value="adjust",
            command=self.refresh_preview,
        ).pack(side="left", padx=(10, 0))
        ttk.Button(mode_bar, text="Reset crop", command=self.reset_current_crop).pack(
            side="left", padx=(10, 0)
        )

        self.canvas = tk.Canvas(center, bg="#3a3a3a", highlightthickness=1,
                                 highlightbackground="#888")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Configure>", lambda e: self.refresh_preview())

        self.hint_label = ttk.Label(
            center,
            text="Tip: switch to 'Adjust crop corners' and drag the 4 dots if "
                 "the auto-crop missed the document edges.",
            wraplength=700,
        )
        self.hint_label.pack(fill="x", pady=(4, 0))

        right = ttk.Frame(root, width=230)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        self.enhance_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right, text="Enhance this image", variable=self.enhance_var,
            command=self._toggle_enhance,
        ).pack(anchor="w", pady=(0, 12))

        ttk.Label(right, text="Page size:").pack(anchor="w")
        size_combo = ttk.Combobox(
            right, textvariable=self.page_size_var, values=list(PAGE_SIZES_MM.keys()),
            state="readonly",
        )
        size_combo.pack(fill="x", pady=(2, 12))

        ttk.Separator(right).pack(fill="x", pady=8)

        move_frame = ttk.Frame(right)
        move_frame.pack(fill="x", pady=(0, 6))
        ttk.Button(move_frame, text="↑ Move up", command=self.move_up).pack(
            fill="x", pady=2
        )
        ttk.Button(move_frame, text="↓ Move down", command=self.move_down).pack(
            fill="x", pady=2
        )
        ttk.Button(move_frame, text="✕ Remove page", command=self.remove_current).pack(
            fill="x", pady=2
        )

        ttk.Separator(right).pack(fill="x", pady=8)

        ttk.Button(right, text="Export to PDF...", command=self.export_pdf).pack(
            fill="x", pady=(0, 4)
        )
        self.status_label = ttk.Label(right, text="No pages yet.", wraplength=210,
                                       foreground="#555")
        self.status_label.pack(anchor="w", pady=(8, 0))

    def add_images(self):
        paths = filedialog.askopenfilenames(
            title="Select document images",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        self.status_label.config(text="Processing images...")
        self.update_idletasks()
        for p in paths:
            try:
                page = PageImage(p)
                self.pages.append(page)
            except Exception as e:
                messagebox.showerror("Error", f"Could not open {p}:\n{e}")
        if self.selected_index is None and self.pages:
            self.selected_index = 0
        self.refresh_list()
        self.refresh_preview()
        self.status_label.config(text=f"{len(self.pages)} page(s) loaded.")

    def refresh_list(self):
        for child in self.list_frame.inner.winfo_children():
            child.destroy()

        for i, page in enumerate(self.pages):
            row = ttk.Frame(self.list_frame.inner, relief="flat")
            row.pack(fill="x", pady=2, padx=2)
            if i == self.selected_index:
                row.configure(relief="solid")

            thumb = page.thumbnail()
            imgtk = ImageTk.PhotoImage(thumb)
            self._thumb_refs[id(page)] = imgtk 

            thumb_label = tk.Label(row, image=imgtk, cursor="hand2")
            thumb_label.pack(side="left", padx=4, pady=4)

            info = ttk.Frame(row)
            info.pack(side="left", fill="x", expand=True)
            name_label = ttk.Label(info, text=f"{i + 1}. {page.filename}", wraplength=140)
            name_label.pack(anchor="w")

            for widget in (row, thumb_label, info, name_label):
                widget.bind("<Button-1>", lambda e, idx=i: self.select_page(idx))

    def select_page(self, idx):
        self.selected_index = idx
        page = self.pages[idx]
        self.enhance_var.set(page.enhance_enabled)
        self.refresh_list()
        self.refresh_preview()

    def move_up(self):
        i = self.selected_index
        if i is None or i == 0:
            return
        self.pages[i - 1], self.pages[i] = self.pages[i], self.pages[i - 1]
        self.selected_index = i - 1
        self.refresh_list()

    def move_down(self):
        i = self.selected_index
        if i is None or i >= len(self.pages) - 1:
            return
        self.pages[i + 1], self.pages[i] = self.pages[i], self.pages[i + 1]
        self.selected_index = i + 1
        self.refresh_list()

    def remove_current(self):
        i = self.selected_index
        if i is None:
            return
        del self.pages[i]
        if not self.pages:
            self.selected_index = None
        else:
            self.selected_index = min(i, len(self.pages) - 1)
        self.refresh_list()
        self.refresh_preview()

    def reset_current_crop(self):
        page = self._current_page()
        if page is None:
            return
        page.reset_corners()
        self.refresh_list()
        self.refresh_preview()

    def _toggle_enhance(self):
        page = self._current_page()
        if page is None:
            return
        page.enhance_enabled = self.enhance_var.get()
        page.re_enhance()
        self.refresh_list()
        self.refresh_preview()

    def _current_page(self):
        if self.selected_index is None or not self.pages:
            return None
        return self.pages[self.selected_index]

    def refresh_preview(self):
        self.canvas.delete("all")
        page = self._current_page()
        if page is None:
            self.canvas.create_text(
                20, 20, anchor="nw", fill="white",
                text="Add images to get started.",
            )
            return

        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)

        if self.mode.get() == "adjust":
            src_img = page.original
        else:
            src_img = page.result_image()

        img_w, img_h = src_img.size
        scale = min((cw - 20) / img_w, (ch - 20) / img_h)
        scale = min(scale, 1.0) if scale > 1.0 else scale
        disp_w, disp_h = max(1, int(img_w * scale)), max(1, int(img_h * scale))
        disp_img = src_img.resize((disp_w, disp_h), Image.LANCZOS)

        off_x = (cw - disp_w) // 2
        off_y = (ch - disp_h) // 2
        self._scale = scale
        self._offset = (off_x, off_y)

        self._preview_imgtk = ImageTk.PhotoImage(disp_img)
        self.canvas.create_image(off_x, off_y, anchor="nw", image=self._preview_imgtk)

        if self.mode.get() == "adjust":
            self._display_corners = [
                (off_x + x * scale, off_y + y * scale) for (x, y) in page.corners
            ]
            self._draw_crop_overlay()

    def _draw_crop_overlay(self):
        pts = self._display_corners
        if not pts:
            return
        self.canvas.delete("overlay")
        flat = [c for p in pts for c in p]
        self.canvas.create_polygon(
            flat, outline="#00e0ff", fill="", width=2, tags="overlay"
        )
        for i, (x, y) in enumerate(pts):
            self.canvas.create_oval(
                x - HANDLE_RADIUS, y - HANDLE_RADIUS, x + HANDLE_RADIUS, y + HANDLE_RADIUS,
                fill="#00e0ff", outline="white", width=1, tags=("overlay", f"handle{i}"),
            )

    def _on_canvas_press(self, event):
        if self.mode.get() != "adjust" or not self._display_corners:
            return
        for i, (x, y) in enumerate(self._display_corners):
            if (event.x - x) ** 2 + (event.y - y) ** 2 <= (HANDLE_RADIUS * 2) ** 2:
                self._drag_idx = i
                return
        self._drag_idx = None

    def _on_canvas_drag(self, event):
        if self._drag_idx is None or not self._display_corners:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        x = min(max(event.x, 0), cw)
        y = min(max(event.y, 0), ch)
        self._display_corners[self._drag_idx] = (x, y)
        self._draw_crop_overlay()

    def _on_canvas_release(self, event):
        if self._drag_idx is None:
            return
        page = self._current_page()
        if page is not None and self._display_corners:
            off_x, off_y = self._offset
            new_corners = np.array(
                [
                    [(x - off_x) / self._scale, (y - off_y) / self._scale]
                    for (x, y) in self._display_corners
                ],
                dtype="float32",
            )
            page.corners = new_corners
            page.recrop()
            self.refresh_list()
        self._drag_idx = None

    def export_pdf(self):
        if not self.pages:
            messagebox.showwarning("No pages", "Add at least one image first.")
            return

        out_path = filedialog.asksaveasfilename(
            title="Save PDF as",
            defaultextension=".pdf",
            filetypes=[("PDF file", "*.pdf")],
            initialfile="document.pdf",
        )
        if not out_path:
            return

        size_mm = PAGE_SIZES_MM[self.page_size_var.get()]
        try:
            page_images = [fit_on_page(p.result_image(), size_mm) for p in self.pages]
            first, rest = page_images[0], page_images[1:]
            first.save(out_path, save_all=True, append_images=rest)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return

        self.status_label.config(text=f"Saved: {os.path.basename(out_path)}")
        messagebox.showinfo("Done", f"PDF saved to:\n{out_path}")


if __name__ == "__main__":
    app = App()
    app.mainloop()