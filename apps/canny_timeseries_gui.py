"""Simple GUI for multi-FITS time-series comparison of solar filaments & sunspots.

Loads multiple FITS (or PNG/JPG/TIFF) solar full-disk images, runs
canny_feature_detector on each frame, and displays:
  1. Time-series plots (feature counts, total areas, relative intensities)
  2. Interactive frame browser & side-by-side / mask-change comparison
  3. Summary table + CSV / plot export

Usage
-----
    python canny_timeseries_gui.py [FILE1 FILE2 ...]
"""

import csv
import datetime as dt
import os
import re
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
import numpy as np

# Ensure feature module is importable regardless of working directory.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_FEATURES_DIR = os.path.join(_PROJECT_ROOT, "src", "features")
for _p in (_SCRIPT_DIR, _FEATURES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import canny_feature_detector as cfd


_SUPPORTED_EXTS = (
    ".fits", ".fit", ".fts", ".fits.fz", ".fits.gz", ".fz",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp",
)
_PREVIEW_SIZE = 900  # max width/height for fast in-UI display


@dataclass
class FrameResult:
    path: str
    filename: str
    timestamp: dt.datetime
    time_source: str
    disk_area_px: float
    sigma: float
    canny_low: float
    canny_high: float
    filament_count: int
    filament_area_px: int
    filament_mean_i: float
    sunspot_count: int
    sunspot_area_px: int
    sunspot_min_i: float
    features: List[cfd.Feature]
    overlay_with_edges_rgb: np.ndarray
    overlay_no_edges_rgb: np.ndarray
    filament_mask_small: np.ndarray
    sunspot_mask_small: np.ndarray


# --------------------------------------------------------------------------
# Timestamp extraction
# --------------------------------------------------------------------------
def _parse_iso_datetime(text: str) -> Optional[dt.datetime]:
    text = text.strip().rstrip("Z")
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def extract_timestamp(path: str) -> Tuple[dt.datetime, str]:
    """Return (datetime, source_label) from FITS header, filename, or mtime."""
    lower = path.lower()
    if lower.endswith(cfd._FITS_EXTENSIONS):
        try:
            from astropy.io import fits
            with fits.open(path) as hdus:
                date_obs = None
                time_obs = None
                for hdu in hdus:
                    hdr = hdu.header
                    if not date_obs and hdr.get("DATE-OBS"):
                        date_obs = str(hdr.get("DATE-OBS")).strip()
                    if not time_obs and hdr.get("TIME-OBS"):
                        time_obs = str(hdr.get("TIME-OBS")).strip()
                if date_obs:
                    if "T" not in date_obs and " " not in date_obs and time_obs:
                        date_obs = f"{date_obs}T{time_obs}"
                    parsed = _parse_iso_datetime(date_obs)
                    if parsed is not None:
                        return parsed, "FITS DATE-OBS"
        except Exception:
            pass

    name = os.path.basename(path)
    match = re.search(r"(\d{4})(\d{2})(\d{2})[_T-]?(\d{2})(\d{2})(\d{2})", name)
    if match:
        try:
            vals = [int(v) for v in match.groups()]
            return dt.datetime(*vals), "filename"
        except ValueError:
            pass

    match = re.search(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})", name)
    if match:
        try:
            vals = [int(v) for v in match.groups()]
            return dt.datetime(*vals), "filename"
        except ValueError:
            pass

    return dt.datetime.fromtimestamp(os.path.getmtime(path)), "file mtime"


def _make_overlay_rgb(display_u8: np.ndarray, edges: Optional[np.ndarray],
                      filament_mask: np.ndarray, sunspot_mask: np.ndarray,
                      features: List[cfd.Feature], geometry) -> np.ndarray:
    edge_arg = edges if edges is not None else np.zeros_like(display_u8)
    bgr = cfd.make_overlay(
        display_u8, edge_arg, filament_mask, sunspot_mask, features, geometry
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max(h, w) > _PREVIEW_SIZE:
        scale = _PREVIEW_SIZE / max(h, w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return rgb


def _resize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    if max(h, w) > _PREVIEW_SIZE:
        scale = _PREVIEW_SIZE / max(h, w)
        return cv2.resize(mask, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_NEAREST)
    return mask.copy()


def process_single_frame(path: str, params: cfd.DetectorParams) -> FrameResult:
    timestamp, time_source = extract_timestamp(path)
    image = cfd.load_gray_image(path)
    res = cfd.detect(image, params)

    feats = res["features"]
    fils = [f for f in feats if f.kind == "filament"]
    spots = [f for f in feats if f.kind == "sunspot"]

    cx, cy, radius = res["geometry"]
    display_u8 = cfd._to_uint8(
        image, cfd.radial_distance(image.shape, cx, cy) < radius
    )
    ov_edges = _make_overlay_rgb(
        display_u8, res["edges"], res["filament_mask"],
        res["sunspot_mask"], feats, res["geometry"]
    )
    ov_clean = _make_overlay_rgb(
        display_u8, None, res["filament_mask"],
        res["sunspot_mask"], feats, res["geometry"]
    )

    fil_area = sum(f.area_px for f in fils)
    spot_area = sum(f.area_px for f in spots)
    fil_mean_i = (
        float(np.average([f.mean_rel_intensity for f in fils],
                         weights=[f.area_px for f in fils]))
        if fils else float("nan")
    )
    spot_min_i = min((f.min_rel_intensity for f in spots), default=float("nan"))

    return FrameResult(
        path=path,
        filename=os.path.basename(path),
        timestamp=timestamp,
        time_source=time_source,
        disk_area_px=float(res["analysis_mask"].sum()),
        sigma=res["sigma"],
        canny_low=res["canny_low"],
        canny_high=res["canny_high"],
        filament_count=len(fils),
        filament_area_px=fil_area,
        filament_mean_i=fil_mean_i,
        sunspot_count=len(spots),
        sunspot_area_px=spot_area,
        sunspot_min_i=spot_min_i,
        features=feats,
        overlay_with_edges_rgb=ov_edges,
        overlay_no_edges_rgb=ov_clean,
        filament_mask_small=_resize_mask(res["filament_mask"]),
        sunspot_mask_small=_resize_mask(res["sunspot_mask"]),
    )


# --------------------------------------------------------------------------
# GUI Application
# --------------------------------------------------------------------------
class CannyTimeSeriesApp:
    def __init__(self, root: tk.Tk, initial_files: Optional[List[str]] = None):
        self.root = root
        self.root.title("Solar Filament & Sunspot Time-Series Comparison (Canny)")
        self.root.geometry("1280x820")
        self.root.minsize(1020, 680)

        self.file_paths: List[str] = []
        self.results: List[FrameResult] = []
        self._running = False
        self._cancel_requested = False

        # Parameter variables (defaults follow Hao, Fang & Chen 2013)
        d = cfd.DetectorParams()
        self.var_disk_frac = tk.StringVar(value=str(d.disk_fraction))
        self.var_blur = tk.StringVar(value=str(d.blur_sigma))
        self.var_non_edge_prob = tk.StringVar(value=str(d.canny_non_edge_prob))
        self.var_low_ratio = tk.StringVar(value=str(d.canny_low_ratio))
        self.var_weak_dark = tk.StringVar(value=str(d.weak_dark))
        self.var_strong_dark = tk.StringVar(value=str(d.strong_dark))
        self.var_spot_int = tk.StringVar(value=str(d.sunspot_max_intensity))
        self.var_fil_elong = tk.StringVar(value=str(d.filament_min_elongation))
        self.var_min_perim = tk.StringVar(value=str(d.min_perimeter))
        self.var_show_edges = tk.BooleanVar(value=False)

        # Inspector variables
        self.var_compare_mode = tk.StringVar(value="side_by_side")
        self.var_frame_a = tk.IntVar(value=0)
        self.var_frame_b = tk.IntVar(value=0)

        self._build_ui()

        if initial_files:
            self._add_paths(initial_files)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Left sidebar
        left = ttk.Frame(paned, width=320)
        paned.add(left, weight=0)
        self._build_sidebar(left)

        # Right tabbed area
        right = ttk.Frame(paned)
        paned.add(right, weight=1)
        self._build_tabs(right)

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        # --- File list ---
        files_frame = ttk.LabelFrame(parent, text="FITS / Solar Image Files", padding=6)
        files_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        btn_row1 = ttk.Frame(files_frame)
        btn_row1.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(btn_row1, text="Add Files...", command=self._on_add_files).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        ttk.Button(btn_row1, text="Add Folder...", command=self._on_add_folder).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0)
        )

        list_container = ttk.Frame(files_frame)
        list_container.pack(fill=tk.BOTH, expand=True)
        self.file_listbox = tk.Listbox(
            list_container, selectmode=tk.EXTENDED, activestyle="none"
        )
        sb = ttk.Scrollbar(list_container, orient=tk.VERTICAL,
                           command=self.file_listbox.yview)
        self.file_listbox.configure(yscrollcommand=sb.set)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        btn_row2 = ttk.Frame(files_frame)
        btn_row2.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(btn_row2, text="Remove", command=self._on_remove_files).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        ttk.Button(btn_row2, text="Clear All", command=self._on_clear_files).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0)
        )

        self.lbl_count = ttk.Label(files_frame, text="0 files queued")
        self.lbl_count.pack(anchor="w", pady=(4, 0))

        # --- Parameters ---
        param_frame = ttk.LabelFrame(
            parent, text="Detection Parameters (Hao et al. 2013 defaults)", padding=6
        )
        param_frame.pack(fill=tk.X, pady=(0, 6))
        param_frame.columnconfigure(1, weight=1)

        fields = [
            ("Disk fraction (r/R):", self.var_disk_frac),
            ("Blur sigma (px):", self.var_blur),
            ("Canny non-edge prob:", self.var_non_edge_prob),
            ("Canny low/high ratio:", self.var_low_ratio),
            ("Weak dark (sigma):", self.var_weak_dark),
            ("Strong dark (sigma):", self.var_strong_dark),
            ("Sunspot max I/I_bg:", self.var_spot_int),
            ("Axis ratio (elong):", self.var_fil_elong),
            ("Min perimeter (px):", self.var_min_perim),
        ]
        for row, (label, var) in enumerate(fields):
            ttk.Label(param_frame, text=label).grid(
                row=row, column=0, sticky="w", pady=2, padx=(0, 6)
            )
            ttk.Entry(param_frame, textvariable=var, width=10).grid(
                row=row, column=1, sticky="ew", pady=2
            )

        ttk.Checkbutton(
            param_frame,
            text="Show raw Canny edges (cyan) on overlay",
            variable=self.var_show_edges,
            command=self._refresh_inspector,
        ).grid(row=len(fields), column=0, columnspan=2, sticky="w", pady=(4, 0))

        # --- Run & Export ---
        run_frame = ttk.Frame(parent)
        run_frame.pack(fill=tk.X)

        self.btn_run = ttk.Button(
            run_frame, text="Run Time-Series Analysis", command=self._on_run
        )
        self.btn_run.pack(fill=tk.X, pady=(0, 4))

        self.btn_export = ttk.Button(
            run_frame, text="Export CSV & Plots...", command=self._on_export,
            state=tk.DISABLED
        )
        self.btn_export.pack(fill=tk.X, pady=(0, 6))

        self.progress = ttk.Progressbar(run_frame, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(0, 3))
        self.lbl_status = ttk.Label(
            run_frame, text="Add 2 or more FITS files to begin.", wraplength=300
        )
        self.lbl_status.pack(anchor="w")

    def _build_tabs(self, parent: ttk.Frame) -> None:
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Time-Series Plots
        tab_ts = ttk.Frame(self.notebook)
        self.notebook.add(tab_ts, text="Time-Series Plots")
        self.ts_fig = Figure(figsize=(8, 6.5), dpi=100)
        self.ts_canvas = FigureCanvasTkAgg(self.ts_fig, master=tab_ts)
        self.ts_toolbar = NavigationToolbar2Tk(self.ts_canvas, tab_ts)
        self.ts_toolbar.update()
        self.ts_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_empty_ts()

        # Tab 2: Frame Comparison
        tab_cmp = ttk.Frame(self.notebook)
        self.notebook.add(tab_cmp, text="Frame Comparison")

        ctrl = ttk.Frame(tab_cmp, padding=(6, 4))
        ctrl.pack(fill=tk.X)

        ttk.Label(ctrl, text="View:").pack(side=tk.LEFT, padx=(0, 4))
        for val, text in (
            ("single", "Single Frame"),
            ("side_by_side", "Side-by-Side (A vs B)"),
            ("diff", "Change Map (A -> B)"),
        ):
            ttk.Radiobutton(
                ctrl, text=text, value=val, variable=self.var_compare_mode,
                command=self._refresh_inspector
            ).pack(side=tk.LEFT, padx=4)

        sel_row = ttk.Frame(tab_cmp, padding=(6, 2))
        sel_row.pack(fill=tk.X)

        ttk.Label(sel_row, text="Frame A:").pack(side=tk.LEFT)
        self.combo_a = ttk.Combobox(sel_row, state="readonly", width=34)
        self.combo_a.pack(side=tk.LEFT, padx=(4, 12))
        self.combo_a.bind("<<ComboboxSelected>>", self._on_combo_changed)

        ttk.Label(sel_row, text="Frame B:").pack(side=tk.LEFT)
        self.combo_b = ttk.Combobox(sel_row, state="readonly", width=34)
        self.combo_b.pack(side=tk.LEFT, padx=(4, 12))
        self.combo_b.bind("<<ComboboxSelected>>", self._on_combo_changed)

        ttk.Button(sel_row, text="< Prev", width=7,
                   command=lambda: self._step_frame(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(sel_row, text="Next >", width=7,
                   command=lambda: self._step_frame(1)).pack(side=tk.LEFT, padx=2)

        self.cmp_fig = Figure(figsize=(9, 5.5), dpi=100)
        self.cmp_canvas = FigureCanvasTkAgg(self.cmp_fig, master=tab_cmp)
        self.cmp_toolbar = NavigationToolbar2Tk(self.cmp_canvas, tab_cmp)
        self.cmp_toolbar.update()
        self.cmp_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_empty_inspector()

        # Tab 3: Summary Table
        tab_tbl = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_tbl, text="Summary Table")

        cols = (
            "time", "file", "fil_n", "fil_area", "fil_pct",
            "spot_n", "spot_area", "spot_min_i", "sigma"
        )
        self.tree = ttk.Treeview(tab_tbl, columns=cols, show="headings")
        headings = {
            "time": ("Time (UTC)", 150),
            "file": ("Filename", 210),
            "fil_n": ("Filaments", 80),
            "fil_area": ("Fil. Area (px)", 100),
            "fil_pct": ("Fil. % Disk", 90),
            "spot_n": ("Sunspots", 80),
            "spot_area": ("Spot Area (px)", 100),
            "spot_min_i": ("Spot Min I/Ibg", 100),
            "sigma": ("Noise sigma", 85),
        }
        for key, (title, width) in headings.items():
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="center")
        self.tree.column("file", anchor="w")

        vsb = ttk.Scrollbar(tab_tbl, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_table_select)

    # ------------------------------------------------------------------
    # File queue actions
    # ------------------------------------------------------------------
    def _is_supported(self, path: str) -> bool:
        return os.path.isfile(path) and path.lower().endswith(_SUPPORTED_EXTS)

    def _add_paths(self, paths: List[str]) -> None:
        existing = set(self.file_paths)
        added = 0
        for p in paths:
            ap = os.path.abspath(p)
            if ap not in existing and self._is_supported(ap):
                self.file_paths.append(ap)
                existing.add(ap)
                added += 1
        if added:
            self.file_paths.sort(key=lambda p: os.path.basename(p).lower())
            self._refresh_listbox()

    def _refresh_listbox(self) -> None:
        self.file_listbox.delete(0, tk.END)
        for p in self.file_paths:
            self.file_listbox.insert(tk.END, os.path.basename(p))
        n = len(self.file_paths)
        self.lbl_count.configure(text=f"{n} file{'s' if n != 1 else ''} queued")

    def _on_add_files(self) -> None:
        selected = filedialog.askopenfilenames(
            parent=self.root,
            title="Select FITS or solar image files",
            filetypes=[
                ("FITS files", "*.fits *.fit *.fts *.fz *.gz"),
                ("All solar images",
                 "*.fits *.fit *.fts *.fz *.gz *.png *.jpg *.jpeg *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self._add_paths(list(selected))

    def _on_add_folder(self) -> None:
        folder = filedialog.askdirectory(
            parent=self.root, title="Select folder containing FITS files"
        )
        if not folder:
            return
        candidates = [
            os.path.join(folder, name)
            for name in sorted(os.listdir(folder))
        ]
        before = len(self.file_paths)
        self._add_paths(candidates)
        added = len(self.file_paths) - before
        if added == 0:
            messagebox.showinfo(
                "No new files",
                "No new FITS or image files were found in that folder.",
                parent=self.root,
            )

    def _on_remove_files(self) -> None:
        indices = list(self.file_listbox.curselection())
        for idx in reversed(indices):
            del self.file_paths[idx]
        self._refresh_listbox()

    def _on_clear_files(self) -> None:
        self.file_paths.clear()
        self._refresh_listbox()

    # ------------------------------------------------------------------
    # Running analysis
    # ------------------------------------------------------------------
    def _parse_params(self) -> cfd.DetectorParams:
        axis_ratio = float(self.var_fil_elong.get())
        return cfd.DetectorParams(
            disk_fraction=float(self.var_disk_frac.get()),
            blur_sigma=float(self.var_blur.get()),
            canny_non_edge_prob=float(self.var_non_edge_prob.get()),
            canny_low_ratio=float(self.var_low_ratio.get()),
            weak_dark=float(self.var_weak_dark.get()),
            strong_dark=float(self.var_strong_dark.get()),
            sunspot_max_intensity=float(self.var_spot_int.get()),
            sunspot_max_elongation=axis_ratio,
            filament_min_elongation=axis_ratio,
            min_perimeter=float(self.var_min_perim.get()),
        )

    def _on_run(self) -> None:
        if self._running:
            self._cancel_requested = True
            self.lbl_status.configure(text="Cancelling after current frame...")
            return

        if not self.file_paths:
            messagebox.showwarning(
                "No files", "Please add at least one FITS or image file.",
                parent=self.root,
            )
            return

        try:
            params = self._parse_params()
        except ValueError as err:
            messagebox.showerror("Invalid parameter", str(err), parent=self.root)
            return

        self._running = True
        self._cancel_requested = False
        self.btn_run.configure(text="Cancel")
        self.btn_export.configure(state=tk.DISABLED)
        self.progress.configure(maximum=len(self.file_paths), value=0)
        paths_snapshot = list(self.file_paths)

        thread = threading.Thread(
            target=self._worker_run, args=(paths_snapshot, params), daemon=True
        )
        thread.start()

    def _worker_run(self, paths: List[str], params: cfd.DetectorParams) -> None:
        results: List[FrameResult] = []
        errors: List[str] = []

        for idx, path in enumerate(paths):
            if self._cancel_requested:
                break
            name = os.path.basename(path)
            self.root.after(
                0,
                lambda i=idx, n=name, t=len(paths): self._update_progress(
                    i, f"Processing {i + 1}/{t}: {n}"
                ),
            )
            try:
                results.append(process_single_frame(path, params))
            except Exception as err:
                errors.append(f"{name}: {err}")

        results.sort(key=lambda r: (r.timestamp, r.filename))
        self.root.after(0, lambda: self._finish_run(results, errors))

    def _update_progress(self, value: int, message: str) -> None:
        self.progress.configure(value=value)
        self.lbl_status.configure(text=message)

    def _finish_run(self, results: List[FrameResult], errors: List[str]) -> None:
        self._running = False
        self.btn_run.configure(text="Run Time-Series Analysis")
        self.progress.configure(value=len(results))
        self.results = results

        if errors:
            messagebox.showwarning(
                "Some files failed",
                "\n".join(errors[:10])
                + ("\n..." if len(errors) > 10 else ""),
                parent=self.root,
            )

        if not results:
            self.lbl_status.configure(text="No frames completed.")
            return

        self.btn_export.configure(state=tk.NORMAL)
        self.lbl_status.configure(
            text=f"Done: {len(results)} frame{'s' if len(results) != 1 else ''} analyzed."
        )

        # Populate table & comboboxes
        self._populate_table()
        labels = [
            f"{i + 1}: {r.timestamp.strftime('%Y-%m-%d %H:%M:%S')} ({r.filename})"
            for i, r in enumerate(results)
        ]
        self.combo_a["values"] = labels
        self.combo_b["values"] = labels
        self.combo_a.current(0)
        self.combo_b.current(min(len(results) - 1, 1 if len(results) > 1 else 0))

        self._plot_timeseries()
        self._refresh_inspector()

    # ------------------------------------------------------------------
    # Rendering: Time-series plots
    # ------------------------------------------------------------------
    def _draw_empty_ts(self) -> None:
        self.ts_fig.clear()
        ax = self.ts_fig.add_subplot(111)
        ax.text(0.5, 0.5, "Add FITS files and click 'Run Time-Series Analysis'",
                ha="center", va="center", fontsize=12, color="#666666")
        ax.axis("off")
        self.ts_canvas.draw_idle()

    def _plot_timeseries(self) -> None:
        self.ts_fig.clear()
        if not self.results:
            self._draw_empty_ts()
            return

        times = [r.timestamp for r in self.results]
        fil_n = [r.filament_count for r in self.results]
        spot_n = [r.sunspot_count for r in self.results]
        fil_pct = [100.0 * r.filament_area_px / max(r.disk_area_px, 1.0)
                   for r in self.results]
        spot_pct = [100.0 * r.sunspot_area_px / max(r.disk_area_px, 1.0)
                    for r in self.results]
        fil_i = [r.filament_mean_i for r in self.results]
        spot_i = [r.sunspot_min_i for r in self.results]

        # 1. Counts
        ax1 = self.ts_fig.add_subplot(3, 1, 1)
        ax1.plot(times, fil_n, "o-", color="#1b9e3e", label="Filaments")
        ax1.plot(times, spot_n, "s-", color="#d62728", label="Sunspots")
        ax1.set_ylabel("Count")
        ax1.set_title("Solar Feature Time-Series Comparison")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right")

        # 2. Coverage (% of analysed disk)
        ax2 = self.ts_fig.add_subplot(3, 1, 2, sharex=ax1)
        ax2.plot(times, fil_pct, "o-", color="#1b9e3e", label="Filament area (%)")
        ax2.set_ylabel("Filament % disk", color="#1b9e3e")
        ax2.grid(True, alpha=0.3)
        ax2b = ax2.twinx()
        ax2b.plot(times, spot_pct, "s--", color="#d62728", label="Sunspot area (%)")
        ax2b.set_ylabel("Sunspot % disk", color="#d62728")
        lines1, lbl1 = ax2.get_legend_handles_labels()
        lines2, lbl2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, lbl1 + lbl2, loc="upper right")

        # 3. Relative Intensity
        ax3 = self.ts_fig.add_subplot(3, 1, 3, sharex=ax1)
        ax3.plot(times, fil_i, "o-", color="#1b9e3e",
                 label="Filament mean I / I_bg")
        ax3.plot(times, spot_i, "s-", color="#d62728",
                 label="Darkest sunspot core I / I_bg")
        ax3.set_ylabel("Relative Intensity")
        ax3.set_xlabel("Observation Time")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="lower right")

        locator = AutoDateLocator()
        formatter = ConciseDateFormatter(locator)
        ax3.xaxis.set_major_locator(locator)
        ax3.xaxis.set_major_formatter(formatter)
        for ax in (ax1, ax2):
            ax.tick_params(labelbottom=False)

        self.ts_fig.tight_layout()
        self.ts_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Rendering: Frame inspector & comparison
    # ------------------------------------------------------------------
    def _draw_empty_inspector(self) -> None:
        self.cmp_fig.clear()
        ax = self.cmp_fig.add_subplot(111)
        ax.text(0.5, 0.5, "Run analysis to inspect and compare frames",
                ha="center", va="center", fontsize=12, color="#666666")
        ax.axis("off")
        self.cmp_canvas.draw_idle()

    def _on_combo_changed(self, _event=None) -> None:
        self._refresh_inspector()

    def _step_frame(self, delta: int) -> None:
        if not self.results:
            return
        n = len(self.results)
        idx_a = max(0, min(n - 1, self.combo_a.current() + delta))
        self.combo_a.current(idx_a)
        if self.var_compare_mode.get() != "single" and n > 1:
            idx_b = max(0, min(n - 1, idx_a + 1))
            self.combo_b.current(idx_b)
        self._refresh_inspector()

    def _get_overlay(self, frame: FrameResult) -> np.ndarray:
        if self.var_show_edges.get():
            return frame.overlay_with_edges_rgb
        return frame.overlay_no_edges_rgb

    def _refresh_inspector(self) -> None:
        self.cmp_fig.clear()
        if not self.results:
            self._draw_empty_inspector()
            return

        idx_a = max(0, self.combo_a.current())
        idx_b = max(0, self.combo_b.current())
        fa = self.results[idx_a]
        fb = self.results[idx_b]
        mode = self.var_compare_mode.get()

        if mode == "single":
            ax = self.cmp_fig.add_subplot(1, 1, 1)
            ax.imshow(self._get_overlay(fa))
            ax.set_title(
                f"{fa.timestamp.strftime('%Y-%m-%d %H:%M:%S')}  |  "
                f"Filaments: {fa.filament_count} ({fa.filament_area_px} px)  |  "
                f"Sunspots: {fa.sunspot_count} ({fa.sunspot_area_px} px)"
            )
            ax.axis("off")

        elif mode == "side_by_side":
            ax1 = self.cmp_fig.add_subplot(1, 2, 1)
            ax1.imshow(self._get_overlay(fa))
            ax1.set_title(
                f"A: {fa.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Fil: {fa.filament_count} ({fa.filament_area_px} px) | "
                f"Spot: {fa.sunspot_count} ({fa.sunspot_area_px} px)",
                fontsize=10,
            )
            ax1.axis("off")

            ax2 = self.cmp_fig.add_subplot(1, 2, 2)
            ax2.imshow(self._get_overlay(fb))
            df = fb.filament_area_px - fa.filament_area_px
            ds = fb.sunspot_area_px - fa.sunspot_area_px
            ax2.set_title(
                f"B: {fb.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Fil: {fb.filament_count} ({df:+d} px) | "
                f"Spot: {fb.sunspot_count} ({ds:+d} px)",
                fontsize=10,
            )
            ax2.axis("off")

        else:  # mask change map A -> B
            mask_a = (fa.filament_mask_small > 0) | (fa.sunspot_mask_small > 0)
            mask_b = (fb.filament_mask_small > 0) | (fb.sunspot_mask_small > 0)
            if mask_a.shape != mask_b.shape:
                mask_b = cv2.resize(
                    mask_b.astype(np.uint8),
                    (mask_a.shape[1], mask_a.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0

            # Build RGB change map on dimmed Frame B background
            bg = (fb.overlay_no_edges_rgb.astype(np.float32) * 0.45).astype(np.uint8)
            if bg.shape[:2] != mask_a.shape:
                bg = cv2.resize(bg, (mask_a.shape[1], mask_a.shape[0]))
            persisted = mask_a & mask_b
            appeared = (~mask_a) & mask_b
            disappeared = mask_a & (~mask_b)

            bg[persisted] = [255, 255, 255]    # white = unchanged
            bg[appeared] = [0, 230, 255]       # cyan = new in B
            bg[disappeared] = [255, 70, 200]   # magenta = gone since A

            ax = self.cmp_fig.add_subplot(1, 1, 1)
            ax.imshow(bg)
            ax.set_title(
                f"Feature Mask Change: {fa.timestamp.strftime('%H:%M:%S')} -> "
                f"{fb.timestamp.strftime('%H:%M:%S')}\n"
                f"White = persisted   |   Cyan = new in B   |   Magenta = disappeared from A",
                fontsize=10,
            )
            ax.axis("off")

        self.cmp_fig.tight_layout()
        self.cmp_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Table & Export
    # ------------------------------------------------------------------
    def _populate_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for idx, r in enumerate(self.results):
            pct = 100.0 * r.filament_area_px / max(r.disk_area_px, 1.0)
            spot_i_str = (
                f"{r.sunspot_min_i:.3f}" if np.isfinite(r.sunspot_min_i) else "—"
            )
            self.tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    r.filename,
                    r.filament_count,
                    r.filament_area_px,
                    f"{pct:.3f}%",
                    r.sunspot_count,
                    r.sunspot_area_px,
                    spot_i_str,
                    f"{r.sigma:.4f}",
                ),
            )

    def _on_table_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel or not self.results:
            return
        idx = int(sel[0])
        self.combo_a.current(idx)
        self._refresh_inspector()

    def _on_export(self) -> None:
        if not self.results:
            return
        out_dir = filedialog.askdirectory(
            parent=self.root, title="Select output folder for time-series export"
        )
        if not out_dir:
            return

        summary_csv = os.path.join(out_dir, "timeseries_summary.csv")
        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "timestamp", "time_source", "filename", "path",
                "disk_area_px", "noise_sigma", "canny_low", "canny_high",
                "filament_count", "filament_area_px", "filament_disk_pct",
                "filament_mean_rel_intensity",
                "sunspot_count", "sunspot_area_px", "sunspot_disk_pct",
                "sunspot_min_rel_intensity",
            ])
            for r in self.results:
                writer.writerow([
                    r.timestamp.isoformat(),
                    r.time_source,
                    r.filename,
                    r.path,
                    int(r.disk_area_px),
                    round(r.sigma, 5),
                    round(r.canny_low, 2),
                    round(r.canny_high, 2),
                    r.filament_count,
                    r.filament_area_px,
                    round(100.0 * r.filament_area_px / max(r.disk_area_px, 1.0), 4),
                    "" if not np.isfinite(r.filament_mean_i) else round(r.filament_mean_i, 4),
                    r.sunspot_count,
                    r.sunspot_area_px,
                    round(100.0 * r.sunspot_area_px / max(r.disk_area_px, 1.0), 4),
                    "" if not np.isfinite(r.sunspot_min_i) else round(r.sunspot_min_i, 4),
                ])

        plot_png = os.path.join(out_dir, "timeseries_comparison.png")
        self.ts_fig.savefig(plot_png, dpi=150)

        messagebox.showinfo(
            "Export complete",
            f"Saved:\n- {summary_csv}\n- {plot_png}",
            parent=self.root,
        )


def main(argv: Optional[List[str]] = None) -> None:
    files = list(sys.argv[1:] if argv is None else argv)
    root = tk.Tk()
    CannyTimeSeriesApp(root, initial_files=files)
    root.mainloop()


if __name__ == "__main__":
    main()
