"""Tkinter GUI wrapper for `solar_cycle_drive_pipeline.py`.

Provides:
- Google Drive account connection & account switching (`drive/credentials.json` + `token.json`)
- Source/output Drive folder configuration (path, URL, or Folder ID)
- Optional local FITS directory override for testing without Drive download
- Solar calibration & near-region parameters + parallel workers + resume options
- Live progress bar, counters, scrollable log, and graceful Stop button
- Embedded preview tabs for all 5 generated statistical PNG charts

Usage
-----
    python solar_cycle_drive_gui.py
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

import solar_cycle_drive_pipeline as pipe
from retriever.gdrive_sync import RetrieverDriveSync


_CHART_TABS = [
    ("Time Series", "01_solar_cycle_timeseries.png"),
    ("Area & Spine", "02_area_and_spine_distributions.png"),
    ("Butterfly Diagram", "03_butterfly_diagram.png"),
    ("Asymmetry", "04_hemispheric_asymmetry.png"),
    ("Latitude 10°", "05_latitude_distribution_10deg.png"),
    ("Tilt Angle 10°", "06_tilt_angle_distribution_10deg.png"),
    ("Near Regions", "07_near_region_stats.png"),
]


class SolarCycleDriveGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Solar Cycle Canny Statistics — Google Drive Pipeline")
        self.root.geometry("1180x800")
        self.root.minsize(980, 680)

        self._msg_queue: "queue.Queue[tuple]" = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._drive_sync: Optional[RetrieverDriveSync] = None
        self._photo_refs: Dict[str, ImageTk.PhotoImage] = {}

        # Form variables
        self.var_account = tk.StringVar(value="Not connected (will connect on run)")
        self.var_source_folder = tk.StringVar(value="專題/原始檔")
        self.var_output_folder = tk.StringVar(value="專題/Canny統計分析")
        self.var_local_output = tk.StringVar(value=os.path.join(_PROJECT_ROOT, "outputs", "solar_cycle"))
        self.var_local_fits = tk.StringVar(value="")
        self.var_near_r = tk.DoubleVar(value=0.05)
        self.var_limb_r = tk.DoubleVar(value=0.92)
        self.var_workers = tk.IntVar(value=max(1, min(4, (os.cpu_count() or 2) - 1)))
        self.var_batch_size = tk.IntVar(value=4)
        self.var_limit = tk.IntVar(value=0)
        self.var_flip_north = tk.BooleanVar(value=True)
        self.var_derotate = tk.BooleanVar(value=True)
        self.var_resume = tk.BooleanVar(value=True)
        self.var_resume_drive = tk.BooleanVar(value=False)
        self.var_upload = tk.BooleanVar(value=True)
        self.var_delete_local = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="Ready.")
        self.var_counts = tk.StringVar(value="OK: 0 | Skipped: 0 | Failed: 0 | Total: 0")

        self._build_ui()
        self._poll_queue()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left = ttk.Frame(outer, width=410)
        right = ttk.Frame(outer)
        outer.add(left, weight=0)
        outer.add(right, weight=1)

        # 1. Google Drive Account box
        acct_box = ttk.LabelFrame(left, text="Google Drive Account", padding=8)
        acct_box.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(acct_box, textvariable=self.var_account, wraplength=360).pack(anchor=tk.W, pady=(0, 4))
        acct_btns = ttk.Frame(acct_box)
        acct_btns.pack(fill=tk.X)
        ttk.Button(acct_btns, text="Connect Drive", command=self._connect_drive).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(acct_btns, text="Switch Account", command=self._switch_account).pack(side=tk.LEFT)

        # 2. Folders box
        fld_box = ttk.LabelFrame(left, text="Folders", padding=8)
        fld_box.pack(fill=tk.X, pady=(0, 6))
        fld_box.columnconfigure(1, weight=1)

        self._add_entry_row(fld_box, 0, "Drive Source:", self.var_source_folder)
        self._add_entry_row(fld_box, 1, "Drive Output:", self.var_output_folder)
        self._add_dir_row(fld_box, 2, "Local Output:", self.var_local_output)
        self._add_dir_row(fld_box, 3, "Local FITS (opt):", self.var_local_fits)
        ttk.Label(
            fld_box,
            text="Leave 'Local FITS (opt)' empty to stream FITS from Google Drive.",
            foreground="#555555",
            font=("TkDefaultFont", 8),
        ).grid(row=4, column=0, columnspan=3, sticky=tk.W, pady=(2, 0))
        preset_row = ttk.Frame(fld_box)
        preset_row.grid(row=5, column=0, columnspan=3, sticky=tk.W, pady=(6, 0))
        ttk.Button(preset_row, text="Monthly Folders", command=self._apply_monthly_preset).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(preset_row, text="Weekly Folders", command=self._apply_weekly_preset).pack(side=tk.LEFT)

        # 3. Parameters box
        param_box = ttk.LabelFrame(left, text="Solar Calibration & Batch Settings", padding=8)
        param_box.pack(fill=tk.X, pady=(0, 6))
        param_box.columnconfigure(1, weight=1)
        param_box.columnconfigure(3, weight=1)

        ttk.Label(param_box, text="Near (R_sun):").grid(row=0, column=0, sticky=tk.W, pady=2)
        ttk.Spinbox(param_box, from_=0.01, to=0.30, increment=0.01, textvariable=self.var_near_r, width=8).grid(row=0, column=1, sticky=tk.W, padx=(4, 10))
        ttk.Label(param_box, text="Limb cutoff:").grid(row=0, column=2, sticky=tk.W, pady=2)
        ttk.Spinbox(param_box, from_=0.60, to=0.99, increment=0.01, textvariable=self.var_limb_r, width=8).grid(row=0, column=3, sticky=tk.W, padx=(4, 0))

        ttk.Label(param_box, text="Workers:").grid(row=1, column=0, sticky=tk.W, pady=2)
        ttk.Spinbox(param_box, from_=1, to=max(1, os.cpu_count() or 4), textvariable=self.var_workers, width=8).grid(row=1, column=1, sticky=tk.W, padx=(4, 10))
        ttk.Label(param_box, text="Batch size:").grid(row=1, column=2, sticky=tk.W, pady=2)
        ttk.Spinbox(param_box, from_=1, to=32, textvariable=self.var_batch_size, width=8).grid(row=1, column=3, sticky=tk.W, padx=(4, 0))

        ttk.Label(param_box, text="Limit (0=all):").grid(row=2, column=0, sticky=tk.W, pady=2)
        ttk.Spinbox(param_box, from_=0, to=100000, textvariable=self.var_limit, width=8).grid(row=2, column=1, sticky=tk.W, padx=(4, 10))

        chk_frame = ttk.Frame(param_box)
        chk_frame.grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))
        ttk.Checkbutton(chk_frame, text="Orient Solar North Up (flipud)", variable=self.var_flip_north).pack(anchor=tk.W)
        ttk.Checkbutton(chk_frame, text="De-rotate CROTA2 / roll angle", variable=self.var_derotate).pack(anchor=tk.W)
        ttk.Checkbutton(chk_frame, text="Resume from existing checkpoint CSV", variable=self.var_resume).pack(anchor=tk.W)
        ttk.Checkbutton(chk_frame, text="Pull checkpoint CSV from Drive if missing locally", variable=self.var_resume_drive).pack(anchor=tk.W)
        ttk.Checkbutton(chk_frame, text="Upload CSVs & PNG charts to Google Drive", variable=self.var_upload, command=self._sync_delete_checkbox).pack(anchor=tk.W)
        self.chk_delete_local = ttk.Checkbutton(
            chk_frame,
            text="Delete local output files after verified upload",
            variable=self.var_delete_local,
        )
        self.chk_delete_local.pack(anchor=tk.W, padx=(18, 0))
        self._sync_delete_checkbox()

        # 4. Run controls
        ctrl_box = ttk.Frame(left)
        ctrl_box.pack(fill=tk.X, pady=(2, 6))
        self.btn_start = ttk.Button(ctrl_box, text="Start Pipeline", command=self._start_pipeline)
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.btn_stop = ttk.Button(ctrl_box, text="Stop", command=self._stop_pipeline, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ctrl_box, text="Load Charts", command=self._refresh_charts).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ctrl_box, text="Open Folder", command=self._open_output_dir).pack(side=tk.LEFT)

        # 5. Progress box
        prog_box = ttk.LabelFrame(left, text="Progress", padding=8)
        prog_box.pack(fill=tk.X, pady=(0, 6))
        self.progress = ttk.Progressbar(prog_box, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(prog_box, textvariable=self.var_counts).pack(anchor=tk.W)
        ttk.Label(prog_box, textvariable=self.var_status, foreground="#333333").pack(anchor=tk.W)

        # Right side: Notebook with Log + 5 chart tabs
        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        log_tab = ttk.Frame(self.notebook)
        self.notebook.add(log_tab, text="Live Log")
        self.log_text = tk.Text(log_tab, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9))
        log_scroll = ttk.Scrollbar(log_tab, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._chart_labels: Dict[str, ttk.Label] = {}
        for title, filename in _CHART_TABS:
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=title)
            lbl = ttk.Label(tab, text=f"No chart yet: {filename}", anchor=tk.CENTER)
            lbl.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
            self._chart_labels[filename] = lbl

        self._refresh_charts()

    def _add_entry_row(self, parent: ttk.Frame, row: int, label: str, var: tk.StringVar) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, columnspan=2, sticky=tk.EW, padx=(4, 0), pady=2)

    def _add_dir_row(self, parent: ttk.Frame, row: int, label: str, var: tk.StringVar) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky=tk.EW, padx=(4, 4), pady=2)
        ttk.Button(parent, text="...", width=3, command=lambda v=var: self._browse_dir(v)).grid(row=row, column=2, pady=2)

    def _apply_monthly_preset(self) -> None:
        self.var_source_folder.set("專題/原始檔")
        self.var_output_folder.set("專題/Canny統計分析")
        self.var_local_output.set(os.path.join(_PROJECT_ROOT, "outputs", "solar_cycle"))
        self._refresh_charts()

    def _apply_weekly_preset(self) -> None:
        weekly_dir = os.path.join(_PROJECT_ROOT, "outputs", "solar_cycle_weekly")
        os.makedirs(weekly_dir, exist_ok=True)
        self.var_source_folder.set("專題/原始檔_weekly")
        self.var_output_folder.set("專題/Canny統計分析_weekly")
        self.var_local_output.set(weekly_dir)
        self._refresh_charts()

    def _sync_delete_checkbox(self) -> None:
        if self.var_upload.get():
            self.chk_delete_local.configure(state=tk.NORMAL)
        else:
            self.var_delete_local.set(False)
            self.chk_delete_local.configure(state=tk.DISABLED)

    def _browse_dir(self, var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get() or _PROJECT_ROOT)
        if chosen:
            var.set(chosen)

    # ------------------------------------------------------------------
    # Google Drive auth actions
    # ------------------------------------------------------------------
    def _connect_drive(self) -> None:
        def _task() -> None:
            try:
                self._drive_sync = RetrieverDriveSync()
                acct = self._drive_sync.connect()
                self._msg_queue.put(("account", f"{acct.display_name} <{acct.email}>"))
                self._msg_queue.put(("log", f"Connected to Google Drive as {acct.display_name} <{acct.email}>"))
            except Exception as exc:
                self._msg_queue.put(("log", f"[Drive Connect Error] {exc}"))
                self._msg_queue.put(("error", str(exc)))

        threading.Thread(target=_task, daemon=True).start()

    def _switch_account(self) -> None:
        def _task() -> None:
            try:
                if self._drive_sync is None:
                    self._drive_sync = RetrieverDriveSync()
                acct = self._drive_sync.switch_account()
                self._msg_queue.put(("account", f"{acct.display_name} <{acct.email}>"))
                self._msg_queue.put(("log", f"Switched Google Drive account to {acct.display_name} <{acct.email}>"))
            except Exception as exc:
                self._msg_queue.put(("log", f"[Drive Switch Error] {exc}"))
                self._msg_queue.put(("error", str(exc)))

        threading.Thread(target=_task, daemon=True).start()

    # ------------------------------------------------------------------
    # Pipeline run/stop
    # ------------------------------------------------------------------
    def _start_pipeline(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        local_fits = self.var_local_fits.get().strip() or None
        cfg = pipe.PipelineConfig(
            source_folder=self.var_source_folder.get().strip(),
            output_folder=self.var_output_folder.get().strip(),
            local_output_dir=self.var_local_output.get().strip(),
            local_dir=local_fits,
            near_threshold_r=float(self.var_near_r.get()),
            limb_cutoff_r=float(self.var_limb_r.get()),
            flip_north_up=bool(self.var_flip_north.get()),
            derotate_crota2=bool(self.var_derotate.get()),
            workers=int(self.var_workers.get()),
            batch_size=int(self.var_batch_size.get()),
            limit=int(self.var_limit.get()),
            resume=bool(self.var_resume.get()),
            resume_from_drive=bool(self.var_resume_drive.get()),
            upload_to_drive=bool(self.var_upload.get()),
            delete_local_after_upload=bool(self.var_upload.get() and self.var_delete_local.get()),
        )

        self._stop_event.clear()
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.progress.configure(value=0)
        self.var_status.set("Running...")
        self.notebook.select(0)

        def _worker() -> None:
            try:
                summary = pipe.run_pipeline(
                    cfg,
                    log_fn=lambda m: self._msg_queue.put(("log", m)),
                    progress_fn=lambda ok, sk, fl, tot, st: self._msg_queue.put(("progress", ok, sk, fl, tot, st)),
                    stop_event=self._stop_event,
                )
                self._msg_queue.put(("done", summary))
            except Exception as exc:
                self._msg_queue.put(("log", f"[FATAL ERROR] {type(exc).__name__}: {exc}"))
                self._msg_queue.put(("error", f"{type(exc).__name__}: {exc}"))
                self._msg_queue.put(("done", None))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _stop_pipeline(self) -> None:
        self._stop_event.set()
        self.var_status.set("Stopping after current batch...")
        self.btn_stop.configure(state=tk.DISABLED)

    def _open_output_dir(self) -> None:
        out_dir = self.var_local_output.get().strip()
        if out_dir and os.path.isdir(out_dir):
            os.startfile(out_dir)  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("Output Folder", f"Directory does not exist yet:\n{out_dir}")

    def _refresh_charts(self) -> None:
        out_dir = self.var_local_output.get().strip()
        for _, filename in _CHART_TABS:
            lbl = self._chart_labels[filename]
            path = os.path.join(out_dir, filename)
            if not os.path.isfile(path):
                lbl.configure(image="", text=f"No chart yet: {filename}")
                continue
            try:
                img = Image.open(path)
                img.thumbnail((760, 680), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self._photo_refs[filename] = photo
                lbl.configure(image=photo, text="")
            except Exception as exc:
                lbl.configure(image="", text=f"Could not load {filename}: {exc}")

    # ------------------------------------------------------------------
    # Queue polling
    # ------------------------------------------------------------------
    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self._msg_queue.get_nowait()
                kind = item[0]
                if kind == "log":
                    self._append_log(item[1])
                elif kind == "account":
                    self.var_account.set(item[1])
                elif kind == "progress":
                    _, ok, sk, fl, tot, st = item
                    self.var_counts.set(f"OK: {ok} | Skipped: {sk} | Failed: {fl} | Total: {tot}")
                    self.var_status.set(st)
                    pct = (100.0 * (ok + sk + fl) / max(1, tot)) if tot > 0 else 0.0
                    self.progress.configure(value=min(100.0, pct))
                elif kind == "error":
                    messagebox.showerror("Pipeline Error", item[1])
                elif kind == "done":
                    self.btn_start.configure(state=tk.NORMAL)
                    self.btn_stop.configure(state=tk.DISABLED)
                    summary = item[1]
                    if summary is not None:
                        self.var_status.set(
                            "Stopped early." if summary.get("stopped_early") else "Completed."
                        )
                        self.progress.configure(value=100.0)
                        self._refresh_charts()
        except queue.Empty:
            pass
        self.root.after(120, self._poll_queue)


def main() -> None:
    root = tk.Tk()
    SolarCycleDriveGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
