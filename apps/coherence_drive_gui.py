"""Tkinter GUI wrapper for `coherence_drive_pipeline.py`.

Provides:
- Google Drive account connection & switching (`drive/credentials.json` + `token.json`)
- Source/output Drive folder configuration
- Optional local FITS directory override for offline runs
- Class 1/2 CLAHE + 32px Structure Tensor + Near-Region percentile parameters
- Parallel workers, batch size, limit, resume, upload, and delete-local-after-upload
- Live progress bar, counters, scrollable log, graceful Stop button
- Embedded preview tabs for all 5 generated coherence statistical PNG charts
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional

from PIL import Image, ImageTk

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
_PIPELINES_DIR = os.path.join(_PROJECT_ROOT, "pipelines")
for _p in (_SCRIPT_DIR, _PIPELINES_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import coherence_drive_pipeline as pipe
from retriever.gdrive_sync import RetrieverDriveSync


_CHART_TABS = [
    ("High Coh Prob", "01_selected_region_high_coherence_probability.png"),
    ("Category Comp", "02_category_comparison.png"),
    ("Monthly Within", "04_within_region_probability.png"),
    ("Time Series", "05_coherence_near_region_timeseries.png"),
    ("Monthly Share", "06_share_of_all_high_coherence_probability.png"),
    ("Yearly Within", "07_yearly_within_region_probability.png"),
    ("Yearly Share", "08_yearly_share_of_all_high_coherence_probability.png"),
]

_STRUCTURE_KEYS = [
    "filament",
    "near_filament",
    "sunspot",
    "near_sunspot",
    "quiet_sun",
]
_BY_STRUCT_KEY = "__by_structure__"


class CoherenceDriveGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CLAHE + Structure Tensor Near-Region Coherence — Google Drive Pipeline")
        self.root.geometry("1180x820")
        self.root.minsize(980, 680)

        self._msg_queue: "queue.Queue[tuple]" = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._drive_sync: Optional[RetrieverDriveSync] = None
        self._photo_refs: Dict[str, ImageTk.PhotoImage] = {}

        # Variables
        self.var_account = tk.StringVar(value="Not connected (will connect on run)")
        self.var_source_folder = tk.StringVar(value="專題/原始檔")
        self.var_output_folder = tk.StringVar(value="專題/Coherence統計分析")
        self.var_local_output = tk.StringVar(value=os.path.join(_PROJECT_ROOT, "outputs", "coherence"))
        self.var_local_fits = tk.StringVar(value="")

        self.var_clip_limit = tk.DoubleVar(value=3.0)
        self.var_tile_grid = tk.IntVar(value=8)
        self.var_patch_size = tk.IntVar(value=32)
        self.var_stride = tk.IntVar(value=16)
        self.var_csv_patch_sizes = tk.StringVar(value="22,32,45")
        self.var_disk_margin = tk.DoubleVar(value=0.92)
        self.var_near_r = tk.DoubleVar(value=0.05)
        self.var_top_pct = tk.DoubleVar(value=5.0)
        self.var_bottom_pct = tk.DoubleVar(value=5.0)

        self.var_workers = tk.IntVar(value=max(1, min(4, (os.cpu_count() or 2) - 1)))
        self.var_batch_size = tk.IntVar(value=8)
        self.var_limit = tk.IntVar(value=0)
        self.var_resume = tk.BooleanVar(value=True)
        self.var_upload = tk.BooleanVar(value=True)
        self.var_delete_local = tk.BooleanVar(value=False)
        self.var_show_no_empty = tk.BooleanVar(value=False)
        self.var_selected_structure = tk.StringVar(value=_STRUCTURE_KEYS[0])

        self.var_status = tk.StringVar(value="Ready.")
        self.var_counts = tk.StringVar(value="Done: 0 / 0 | OK: 0 | Err: 0")

        self._build_ui()
        self._sync_delete_state()
        self._poll_queue()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # --- Google Drive Account Row ---
        acct_frame = ttk.LabelFrame(main, text="Google Drive Account", padding=6)
        acct_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(acct_frame, textvariable=self.var_account).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Button(acct_frame, text="Connect", command=self._on_connect_drive).pack(side=tk.RIGHT, padx=4)
        ttk.Button(acct_frame, text="Switch Account", command=self._on_switch_account).pack(side=tk.RIGHT, padx=4)

        # --- Folders ---
        folder_frame = ttk.LabelFrame(main, text="Folders", padding=6)
        folder_frame.pack(fill=tk.X, pady=(0, 6))
        folder_frame.columnconfigure(1, weight=1)

        ttk.Label(folder_frame, text="Drive Source Folder:").grid(row=0, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(folder_frame, textvariable=self.var_source_folder).grid(
            row=0, column=1, columnspan=2, sticky=tk.EW, padx=4, pady=2
        )

        ttk.Label(folder_frame, text="Drive Output Folder:").grid(row=1, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(folder_frame, textvariable=self.var_output_folder).grid(row=1, column=1, columnspan=2, sticky=tk.EW, padx=4, pady=2)

        ttk.Label(folder_frame, text="Local Output Folder:").grid(row=2, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(folder_frame, textvariable=self.var_local_output).grid(row=2, column=1, sticky=tk.EW, padx=4, pady=2)
        ttk.Button(folder_frame, text="Browse...", command=self._browse_local_output).grid(row=2, column=2, sticky=tk.EW, padx=4, pady=2)

        ttk.Label(folder_frame, text="Local FITS Override (optional):").grid(row=3, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(folder_frame, textvariable=self.var_local_fits).grid(row=3, column=1, sticky=tk.EW, padx=4, pady=2)
        ttk.Button(folder_frame, text="Browse...", command=self._browse_local_fits).grid(row=3, column=2, sticky=tk.EW, padx=4, pady=2)

        # --- Parameters ---
        param_frame = ttk.LabelFrame(
            main,
            text="CLAHE (Class 1/2: no limb flattening) · Structure Tensor · Near-Region Coherence",
            padding=6,
        )
        param_frame.pack(fill=tk.X, pady=(0, 6))

        def _add_spin(parent, r, c, label, var, width=7, from_=0, to=1000, inc=1):
            ttk.Label(parent, text=label).grid(row=r, column=c, sticky=tk.W, padx=(8, 2), pady=2)
            ttk.Spinbox(parent, textvariable=var, width=width, from_=from_, to=to, increment=inc).grid(
                row=r, column=c + 1, sticky=tk.W, padx=(0, 6), pady=2
            )

        _add_spin(param_frame, 0, 0, "CLAHE clip:", self.var_clip_limit, 6, 0.5, 10.0, 0.5)
        _add_spin(param_frame, 0, 2, "Tile grid:", self.var_tile_grid, 5, 2, 32, 1)
        _add_spin(param_frame, 0, 4, "Patch px:", self.var_patch_size, 5, 8, 128, 4)
        _add_spin(param_frame, 0, 6, "Stride px:", self.var_stride, 5, 4, 64, 4)
        _add_spin(param_frame, 0, 8, "Disk r/R:", self.var_disk_margin, 6, 0.5, 0.99, 0.01)

        _add_spin(param_frame, 1, 0, "Near r/R:", self.var_near_r, 6, 0.01, 0.25, 0.01)
        _add_spin(param_frame, 1, 2, "Top %:", self.var_top_pct, 5, 0.5, 50.0, 0.5)
        _add_spin(param_frame, 1, 4, "Bottom %:", self.var_bottom_pct, 5, 0.0, 50.0, 0.5)
        _add_spin(param_frame, 1, 6, "Workers:", self.var_workers, 5, 1, 16, 1)
        _add_spin(param_frame, 1, 8, "Batch:", self.var_batch_size, 5, 1, 50, 1)
        _add_spin(param_frame, 1, 10, "Limit (0=all):", self.var_limit, 6, 0, 10000, 1)

        opt_row = ttk.Frame(param_frame)
        opt_row.grid(row=2, column=0, columnspan=12, sticky=tk.W, pady=(4, 0))
        ttk.Label(opt_row, text="CSV Patch Sizes:").pack(side=tk.LEFT, padx=(6, 4))
        ttk.Entry(opt_row, textvariable=self.var_csv_patch_sizes, width=12).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(opt_row, text="Resume from CSV", variable=self.var_resume).pack(side=tk.LEFT, padx=(0, 14))
        self.chk_upload = ttk.Checkbutton(
            opt_row, text="Upload CSVs & charts to Drive", variable=self.var_upload, command=self._sync_delete_state
        )
        self.chk_upload.pack(side=tk.LEFT, padx=(0, 14))
        self.chk_delete_local = ttk.Checkbutton(
            opt_row, text="Delete local output after verified upload", variable=self.var_delete_local
        )
        self.chk_delete_local.pack(side=tk.LEFT, padx=(0, 14))

        # --- Controls & Progress ---
        ctrl_frame = ttk.Frame(main)
        ctrl_frame.pack(fill=tk.X, pady=(0, 6))
        self.btn_run = ttk.Button(ctrl_frame, text="Run Coherence Pipeline", command=self._on_run)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_charts_only = ttk.Button(ctrl_frame, text="Charts Only", command=self._on_charts_only)
        self.btn_charts_only.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_stop = ttk.Button(ctrl_frame, text="Stop", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(ctrl_frame, text="Refresh Charts", command=self._refresh_charts).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            ctrl_frame,
            text="No-Empty Version",
            variable=self.var_show_no_empty,
            command=self._refresh_charts,
        ).pack(side=tk.LEFT, padx=(0, 12))

        self.progress = ttk.Progressbar(ctrl_frame, mode="determinate")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        ttk.Label(ctrl_frame, textvariable=self.var_counts).pack(side=tk.RIGHT)

        # --- Notebook: Log + Chart Preview Tabs ---
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        log_tab = ttk.Frame(self.notebook)
        self.notebook.add(log_tab, text="Log")
        self.txt_log = tk.Text(log_tab, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9))
        sb = ttk.Scrollbar(log_tab, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=sb.set)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._chart_canvases: Dict[str, tk.Canvas] = {}
        self._chart_text_ids: Dict[str, int] = {}
        self._chart_img_ids: Dict[str, int] = {}
        self._chart_pil_imgs: Dict[str, Image.Image] = {}
        self._chart_zoom: Dict[str, float] = {}
        self._chart_zoom_vars: Dict[str, tk.StringVar] = {}
        for tab_title, fname in _CHART_TABS:
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=tab_title)
            tab.rowconfigure(1, weight=1)
            tab.columnconfigure(0, weight=1)

            zoom_var = tk.StringVar(value="100%")
            toolbar = ttk.Frame(tab)
            toolbar.grid(row=0, column=0, columnspan=2, sticky=tk.EW, padx=4, pady=2)
            ttk.Button(toolbar, text="−", width=3, command=lambda f=fname: self._zoom_chart(f, 0.8)).pack(side=tk.LEFT, padx=(0, 2))
            ttk.Label(toolbar, textvariable=zoom_var, width=6, anchor=tk.CENTER).pack(side=tk.LEFT, padx=2)
            ttk.Button(toolbar, text="+", width=3, command=lambda f=fname: self._zoom_chart(f, 1.25)).pack(side=tk.LEFT, padx=(2, 6))
            ttk.Button(toolbar, text="100%", width=5, command=lambda f=fname: self._set_chart_zoom(f, 1.0)).pack(side=tk.LEFT, padx=2)
            ttk.Button(toolbar, text="Fit", width=4, command=lambda f=fname: self._fit_chart(f)).pack(side=tk.LEFT, padx=2)

            canvas = tk.Canvas(tab, highlightthickness=0, bg="white")
            vbar = ttk.Scrollbar(tab, orient=tk.VERTICAL, command=canvas.yview)
            hbar = ttk.Scrollbar(tab, orient=tk.HORIZONTAL, command=canvas.xview)
            canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

            canvas.grid(row=1, column=0, sticky=tk.NSEW)
            vbar.grid(row=1, column=1, sticky=tk.NS)
            hbar.grid(row=2, column=0, sticky=tk.EW)

            txt_id = canvas.create_text(
                20, 20, anchor=tk.NW, text=f"Chart not generated yet: {fname}", fill="#555555"
            )
            img_id = canvas.create_image(0, 0, anchor=tk.NW)

            def _on_wheel(event, c=canvas, f=fname):
                if event.state & 0x0004:  # Ctrl held -> zoom
                    factor = 1.15 if event.delta > 0 else (1.0 / 1.15)
                    self._zoom_chart(f, factor)
                elif event.state & 0x0001:  # Shift held -> horizontal scroll
                    c.xview_scroll(int(-1 * (event.delta / 120)), "units")
                else:
                    c.yview_scroll(int(-1 * (event.delta / 120)), "units")

            canvas.bind("<Enter>", lambda _e, c=canvas, fn=_on_wheel: c.bind_all("<MouseWheel>", fn))
            canvas.bind("<Leave>", lambda _e, c=canvas: c.unbind_all("<MouseWheel>"))

            self._chart_canvases[fname] = canvas
            self._chart_text_ids[fname] = txt_id
            self._chart_img_ids[fname] = img_id
            self._chart_zoom[fname] = 1.0
            self._chart_zoom_vars[fname] = zoom_var

        # Dedicated "By Structure" tab with dropdown selector for large datasets
        bs_tab = ttk.Frame(self.notebook)
        self.notebook.add(bs_tab, text="By Structure")
        bs_tab.rowconfigure(1, weight=1)
        bs_tab.columnconfigure(0, weight=1)

        bs_zoom_var = tk.StringVar(value="100%")
        bs_toolbar = ttk.Frame(bs_tab)
        bs_toolbar.grid(row=0, column=0, columnspan=2, sticky=tk.EW, padx=4, pady=2)
        ttk.Label(bs_toolbar, text="Structure:").pack(side=tk.LEFT, padx=(0, 4))
        bs_combo = ttk.Combobox(
            bs_toolbar,
            textvariable=self.var_selected_structure,
            values=_STRUCTURE_KEYS,
            state="readonly",
            width=16,
        )
        bs_combo.pack(side=tk.LEFT, padx=(0, 12))
        bs_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_charts())
        ttk.Button(bs_toolbar, text="−", width=3, command=lambda: self._zoom_chart(_BY_STRUCT_KEY, 0.8)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Label(bs_toolbar, textvariable=bs_zoom_var, width=6, anchor=tk.CENTER).pack(side=tk.LEFT, padx=2)
        ttk.Button(bs_toolbar, text="+", width=3, command=lambda: self._zoom_chart(_BY_STRUCT_KEY, 1.25)).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Button(bs_toolbar, text="100%", width=5, command=lambda: self._set_chart_zoom(_BY_STRUCT_KEY, 1.0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(bs_toolbar, text="Fit", width=4, command=lambda: self._fit_chart(_BY_STRUCT_KEY)).pack(side=tk.LEFT, padx=2)

        bs_canvas = tk.Canvas(bs_tab, highlightthickness=0, bg="white")
        bs_vbar = ttk.Scrollbar(bs_tab, orient=tk.VERTICAL, command=bs_canvas.yview)
        bs_hbar = ttk.Scrollbar(bs_tab, orient=tk.HORIZONTAL, command=bs_canvas.xview)
        bs_canvas.configure(yscrollcommand=bs_vbar.set, xscrollcommand=bs_hbar.set)
        bs_canvas.grid(row=1, column=0, sticky=tk.NSEW)
        bs_vbar.grid(row=1, column=1, sticky=tk.NS)
        bs_hbar.grid(row=2, column=0, sticky=tk.EW)

        bs_txt_id = bs_canvas.create_text(20, 20, anchor=tk.NW, text="Chart not generated yet.", fill="#555555")
        bs_img_id = bs_canvas.create_image(0, 0, anchor=tk.NW)

        def _bs_wheel(event, c=bs_canvas):
            if event.state & 0x0004:
                self._zoom_chart(_BY_STRUCT_KEY, 1.15 if event.delta > 0 else (1.0 / 1.15))
            elif event.state & 0x0001:
                c.xview_scroll(int(-1 * (event.delta / 120)), "units")
            else:
                c.yview_scroll(int(-1 * (event.delta / 120)), "units")

        bs_canvas.bind("<Enter>", lambda _e, fn=_bs_wheel: bs_canvas.bind_all("<MouseWheel>", fn))
        bs_canvas.bind("<Leave>", lambda _e: bs_canvas.unbind_all("<MouseWheel>"))

        self._chart_canvases[_BY_STRUCT_KEY] = bs_canvas
        self._chart_text_ids[_BY_STRUCT_KEY] = bs_txt_id
        self._chart_img_ids[_BY_STRUCT_KEY] = bs_img_id
        self._chart_zoom[_BY_STRUCT_KEY] = 1.0
        self._chart_zoom_vars[_BY_STRUCT_KEY] = bs_zoom_var

        # Status bar
        ttk.Label(main, textvariable=self.var_status, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X, pady=(4, 0))

    def _sync_delete_state(self) -> None:
        if self.var_upload.get():
            self.chk_delete_local.configure(state=tk.NORMAL)
        else:
            self.var_delete_local.set(False)
            self.chk_delete_local.configure(state=tk.DISABLED)

    def _browse_local_output(self) -> None:
        d = filedialog.askdirectory(initialdir=self.var_local_output.get() or _PROJECT_ROOT)
        if d:
            self.var_local_output.set(d)

    def _browse_local_fits(self) -> None:
        d = filedialog.askdirectory(initialdir=self.var_local_fits.get() or _PROJECT_ROOT)
        if d:
            self.var_local_fits.set(d)

    def _log(self, text: str) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, text + "\n")
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _on_connect_drive(self) -> None:
        try:
            self._drive_sync = RetrieverDriveSync()
            acct = self._drive_sync.connect()
            label = f"{acct.display_name} <{acct.email}>"
            self.var_account.set(f"Connected: {label}")
            self._log(f"[DRIVE] Connected: {label}")
        except Exception as exc:
            messagebox.showerror("Google Drive Error", str(exc))

    def _on_switch_account(self) -> None:
        try:
            if self._drive_sync is None:
                self._drive_sync = RetrieverDriveSync()
            acct = self._drive_sync.switch_account()
            label = f"{acct.display_name} <{acct.email}>"
            self.var_account.set(f"Connected: {label}")
            self._log(f"[DRIVE] Switched account: {label}")
        except Exception as exc:
            messagebox.showerror("Switch Account Error", str(exc))

    def _on_run(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_charts_only.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.var_status.set("Running...")

        cfg = dict(
            source_folder=self.var_source_folder.get().strip(),
            output_folder=self.var_output_folder.get().strip(),
            local_output_dir=self.var_local_output.get().strip(),
            local_dir=self.var_local_fits.get().strip(),
            clip_limit=float(self.var_clip_limit.get()),
            tile_grid_size=int(self.var_tile_grid.get()),
            patch_size=int(self.var_patch_size.get()),
            stride=int(self.var_stride.get()),
            csv_patch_sizes=self.var_csv_patch_sizes.get().strip() or "22,32,45",
            disk_margin_ratio=float(self.var_disk_margin.get()),
            near_threshold_r=float(self.var_near_r.get()),
            top_percent=float(self.var_top_pct.get()),
            bottom_percent=float(self.var_bottom_pct.get()),
            batch_size=int(self.var_batch_size.get()),
            workers=int(self.var_workers.get()),
            limit=int(self.var_limit.get()),
            resume=bool(self.var_resume.get()),
            upload_to_drive=bool(self.var_upload.get()),
            delete_local_after_upload=bool(self.var_delete_local.get()),
        )

        def _worker() -> None:
            try:
                res = pipe.run_coherence_pipeline(
                    **cfg,
                    stop_event=self._stop_event,
                    log_fn=lambda s: self._msg_queue.put(("log", s)),
                    progress_fn=lambda d, t, ok, er: self._msg_queue.put(("prog", d, t, ok, er)),
                )
                self._msg_queue.put(("done", res))
            except Exception as exc:
                self._msg_queue.put(("err", f"{type(exc).__name__}: {exc}"))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _on_charts_only(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_charts_only.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.DISABLED)
        self.var_status.set("Regenerating charts only...")

        local_out = self.var_local_output.get().strip()
        out_folder = self.var_output_folder.get().strip()
        top_pct = float(self.var_top_pct.get())
        bot_pct = float(self.var_bottom_pct.get())
        do_upload = bool(self.var_upload.get())

        def _worker() -> None:
            try:
                res = pipe.regenerate_charts_only(
                    local_output_dir=local_out,
                    output_folder=out_folder,
                    top_percent=top_pct,
                    bottom_percent=bot_pct,
                    upload_to_drive=do_upload,
                    log_fn=lambda s: self._msg_queue.put(("log", s)),
                )
                self._msg_queue.put(("done", res))
            except Exception as exc:
                self._msg_queue.put(("err", f"{type(exc).__name__}: {exc}"))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _on_stop(self) -> None:
        self._stop_event.set()
        self.var_status.set("Stopping after current batch...")

    def _render_chart(self, fname: str, reset_view: bool = False) -> None:
        img = self._chart_pil_imgs.get(fname)
        if img is None:
            return
        canvas = self._chart_canvases[fname]
        txt_id = self._chart_text_ids[fname]
        img_id = self._chart_img_ids[fname]
        zoom = max(0.2, min(4.0, self._chart_zoom.get(fname, 1.0)))
        self._chart_zoom[fname] = zoom
        self._chart_zoom_vars[fname].set(f"{int(round(zoom * 100))}%")

        new_w = max(1, int(round(img.width * zoom)))
        new_h = max(1, int(round(img.height * zoom)))
        if zoom == 1.0:
            disp = img
        else:
            disp = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        photo = ImageTk.PhotoImage(disp)
        self._photo_refs[fname] = photo
        canvas.itemconfigure(txt_id, text="")
        canvas.itemconfigure(img_id, image=photo)
        canvas.configure(scrollregion=(0, 0, new_w, new_h))
        if reset_view:
            canvas.yview_moveto(0)
            canvas.xview_moveto(0)

    def _zoom_chart(self, fname: str, factor: float) -> None:
        if fname not in self._chart_pil_imgs:
            return
        self._chart_zoom[fname] = self._chart_zoom.get(fname, 1.0) * factor
        self._render_chart(fname)

    def _set_chart_zoom(self, fname: str, zoom: float) -> None:
        if fname not in self._chart_pil_imgs:
            return
        self._chart_zoom[fname] = zoom
        self._render_chart(fname, reset_view=True)

    def _fit_chart(self, fname: str) -> None:
        img = self._chart_pil_imgs.get(fname)
        if img is None:
            return
        canvas = self._chart_canvases[fname]
        cw = max(1, canvas.winfo_width() - 4)
        ch = max(1, canvas.winfo_height() - 4)
        zoom = min(cw / img.width, ch / img.height)
        self._chart_zoom[fname] = max(0.2, min(4.0, zoom))
        self._render_chart(fname, reset_view=True)

    def _refresh_charts(self) -> None:
        out_dir = self.var_local_output.get().strip()
        if self.var_show_no_empty.get():
            out_dir = os.path.join(out_dir, "no_empty")
        items = list(_CHART_TABS)
        sel_zone = self.var_selected_structure.get().strip() or _STRUCTURE_KEYS[0]
        items_to_load = [(fname, os.path.join(out_dir, fname)) for _, fname in items]
        items_to_load.append(
            (_BY_STRUCT_KEY, os.path.join(out_dir, "by_structure", f"{sel_zone}_coherence_summary.png"))
        )
        for fname, path in items_to_load:
            canvas = self._chart_canvases[fname]
            txt_id = self._chart_text_ids[fname]
            img_id = self._chart_img_ids[fname]
            if not os.path.isfile(path):
                self._chart_pil_imgs.pop(fname, None)
                canvas.itemconfigure(img_id, image="")
                canvas.itemconfigure(txt_id, text=f"Chart not found: {path}")
                canvas.configure(scrollregion=(0, 0, 0, 0))
                continue
            try:
                with Image.open(path) as raw:
                    img = raw.copy()
                self._chart_pil_imgs[fname] = img
                self._render_chart(fname, reset_view=True)
            except Exception as exc:
                self._chart_pil_imgs.pop(fname, None)
                canvas.itemconfigure(img_id, image="")
                canvas.itemconfigure(txt_id, text=f"Failed to load {fname}: {exc}")
                canvas.configure(scrollregion=(0, 0, 0, 0))

    def _poll_queue(self) -> None:
        while not self._msg_queue.empty():
            item = self._msg_queue.get_nowait()
            kind = item[0]
            if kind == "log":
                self._log(item[1])
            elif kind == "prog":
                done, total, ok, err = item[1], item[2], item[3], item[4]
                self.progress.configure(maximum=max(1, total), value=done)
                self.var_counts.set(f"Done: {done} / {total} | OK: {ok} | Err: {err}")
            elif kind == "done":
                self.btn_run.configure(state=tk.NORMAL)
                self.btn_charts_only.configure(state=tk.NORMAL)
                self.btn_stop.configure(state=tk.DISABLED)
                res = item[1]
                self.var_status.set(f"Done in {res['elapsed_sec']:.1f}s (OK={res['ok']}, Err={res['errors']})")
                self._refresh_charts()
            elif kind == "err":
                self.btn_run.configure(state=tk.NORMAL)
                self.btn_charts_only.configure(state=tk.NORMAL)
                self.btn_stop.configure(state=tk.DISABLED)
                self.var_status.set("Error occurred.")
                self._log(f"[FATAL ERROR] {item[1]}")
                messagebox.showerror("Pipeline Error", item[1])
        self.root.after(150, self._poll_queue)


def main() -> None:
    root = tk.Tk()
    CoherenceDriveGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
