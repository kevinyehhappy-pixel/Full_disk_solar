"""Tkinter GUI wrapper for `coherence_drive_pipeline.py`.

Provides:
- Google Drive account connection & switching (`drive/credentials.json` + `token.json`)
- Source/output Drive folder configuration with Monthly & Weekly preset buttons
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
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
for _p in (_SCRIPT_DIR, _PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import coherence_drive_pipeline as pipe
from retriever.gdrive_sync import RetrieverDriveSync


_CHART_TABS = [
    ("High Coh Rate", "01_high_coherence_rate_by_zone.png"),
    ("High Coh Share", "02_high_coherence_share_by_zone.png"),
    ("Low Coh Stats", "03_low_coherence_rate_and_share.png"),
    ("Distribution", "04_coherence_distribution_by_zone.png"),
    ("Time Series", "05_coherence_near_region_timeseries.png"),
]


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
        self.var_local_output = tk.StringVar(value=os.path.join(_PROJECT_ROOT, "coherence_output"))
        self.var_local_fits = tk.StringVar(value="")

        self.var_clip_limit = tk.DoubleVar(value=3.0)
        self.var_tile_grid = tk.IntVar(value=8)
        self.var_patch_size = tk.IntVar(value=32)
        self.var_stride = tk.IntVar(value=16)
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

        # --- Folders & Presets ---
        folder_frame = ttk.LabelFrame(main, text="Folders & Presets", padding=6)
        folder_frame.pack(fill=tk.X, pady=(0, 6))
        folder_frame.columnconfigure(1, weight=1)

        ttk.Label(folder_frame, text="Drive Source Folder:").grid(row=0, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(folder_frame, textvariable=self.var_source_folder).grid(row=0, column=1, sticky=tk.EW, padx=4, pady=2)

        preset_bar = ttk.Frame(folder_frame)
        preset_bar.grid(row=0, column=2, sticky=tk.E, padx=4)
        ttk.Button(preset_bar, text="Monthly Folders", command=self._preset_monthly).pack(side=tk.LEFT, padx=2)
        ttk.Button(preset_bar, text="Weekly Folders", command=self._preset_weekly).pack(side=tk.LEFT, padx=2)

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
        ttk.Checkbutton(opt_row, text="Resume from CSV", variable=self.var_resume).pack(side=tk.LEFT, padx=(6, 14))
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
        self.btn_stop = ttk.Button(ctrl_frame, text="Stop", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(ctrl_frame, text="Refresh Charts", command=self._refresh_charts).pack(side=tk.LEFT, padx=(0, 12))

        self.progress = ttk.Progressbar(ctrl_frame, mode="determinate")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        ttk.Label(ctrl_frame, textvariable=self.var_counts).pack(side=tk.RIGHT)

        # --- Notebook: Log + 5 Chart Preview Tabs ---
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        log_tab = ttk.Frame(self.notebook)
        self.notebook.add(log_tab, text="Log")
        self.txt_log = tk.Text(log_tab, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9))
        sb = ttk.Scrollbar(log_tab, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=sb.set)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._chart_labels: Dict[str, ttk.Label] = {}
        for tab_title, fname in _CHART_TABS:
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=tab_title)
            lbl = ttk.Label(tab, text=f"Chart not generated yet: {fname}", anchor=tk.CENTER)
            lbl.pack(fill=tk.BOTH, expand=True)
            self._chart_labels[fname] = lbl

        # Status bar
        ttk.Label(main, textvariable=self.var_status, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X, pady=(4, 0))

    def _preset_monthly(self) -> None:
        self.var_source_folder.set("專題/原始檔")
        self.var_output_folder.set("專題/Coherence統計分析")
        self.var_local_output.set(os.path.join(_PROJECT_ROOT, "coherence_output"))
        self.var_status.set("Preset applied: Monthly Folders")

    def _preset_weekly(self) -> None:
        self.var_source_folder.set("專題/原始檔_weekly")
        self.var_output_folder.set("專題/Coherence統計分析_weekly")
        self.var_local_output.set(os.path.join(_PROJECT_ROOT, "coherence_output_weekly"))
        self.var_status.set("Preset applied: Weekly Folders")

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
            email = getattr(self._drive_sync, "account_email", "") or "Connected"
            self.var_account.set(f"Connected: {email}")
            self._log(f"[DRIVE] Connected: {email}")
        except Exception as exc:
            messagebox.showerror("Google Drive Error", str(exc))

    def _on_switch_account(self) -> None:
        try:
            token_path = os.path.join(_PROJECT_ROOT, "drive", "token.json")
            if os.path.isfile(token_path):
                os.remove(token_path)
            self._on_connect_drive()
        except Exception as exc:
            messagebox.showerror("Switch Account Error", str(exc))

    def _on_run(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self.btn_run.configure(state=tk.DISABLED)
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

    def _on_stop(self) -> None:
        self._stop_event.set()
        self.var_status.set("Stopping after current batch...")

    def _refresh_charts(self) -> None:
        out_dir = self.var_local_output.get().strip()
        for _, fname in _CHART_TABS:
            path = os.path.join(out_dir, fname)
            lbl = self._chart_labels[fname]
            if not os.path.isfile(path):
                lbl.configure(image="", text=f"Chart not found: {path}")
                continue
            try:
                img = Image.open(path)
                img.thumbnail((1100, 620), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self._photo_refs[fname] = photo
                lbl.configure(image=photo, text="")
            except Exception as exc:
                lbl.configure(image="", text=f"Failed to load {fname}: {exc}")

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
                self.btn_stop.configure(state=tk.DISABLED)
                res = item[1]
                self.var_status.set(f"Done in {res['elapsed_sec']:.1f}s (OK={res['ok']}, Err={res['errors']})")
                self._refresh_charts()
            elif kind == "err":
                self.btn_run.configure(state=tk.NORMAL)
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
