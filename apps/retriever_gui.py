"""Tkinter GUI for `retriever` — supports Best Frame, Time Series, 132-Month Solar Cycle, and Google Drive Sync."""

from __future__ import annotations

from collections import OrderedDict
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Set

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from retriever.archive_client import GONG_SITE_NAMES, iter_monthly_targets, iter_weekly_targets, parse_datetime
from retriever.fits_loader import SolarFrame, load_solar_fits
from retriever.gdrive_sync import RetrieverDriveSync
from retriever.quality_filter import QualityReport
from retriever.retriever import _DEFAULT_CACHE_DIR, SolarFitsRetriever, save_quality_reports_csv


_MAX_PREVIEW_CACHE = 3  # keep at most 3 full 2048x2048 frames in RAM

_CYCLE_PRESETS = {
    "Sunspot Cycle (11 yr / GONG: 2010-07 – 2021-06)": (
        "2010-07-15 12:00:00",
        "2021-06-15 12:00:00",
        "Sunspot (Schwabe) Cycle: 11 years / 132 monthly targets from GONG Hα start.",
    ),
    "Weekly Cycle (11 yr / GONG: 2010-07 – 2021-06)": (
        "2010-07-15 12:00:00",
        "2021-06-15 12:00:00",
        "Weekly Cycle: 1 frame every 7 days (~570 weeks), 2 cands, ±2d, stop on 1st pass.",
    ),
    "Hale Cycle (22 yr / 264 mo)": (
        "2009-01-15 12:00:00",
        "2030-12-15 12:00:00",
        "Hale magnetic cycle: 22 years / 264 monthly targets (GONG Hα available ~2010-07 to present).",
    ),
    "Solar Cycle 24 (GONG: 2010-07 – 2019-12)": (
        "2010-07-15 12:00:00",
        "2019-12-15 12:00:00",
        "Solar Cycle 24 (GONG Hα era, cycle began Dec 2008).",
    ),
    "Solar Cycle 25 (2019-12 – 2026-12)": (
        "2019-12-15 12:00:00",
        "2026-12-15 12:00:00",
        "Solar Cycle 25 (ongoing, began Dec 2019).",
    ),
}


class RetrieverApp:
    def __init__(self, root: tk.Tk, default_cache_dir: str = _DEFAULT_CACHE_DIR):
        self.root = root
        self.root.title("Solar Full-Disk FITS Retriever (Best / Time Series / Monthly & Weekly Cycle + Google Drive)")
        self.root.geometry("1280x830")
        self.root.minsize(1040, 700)

        # Query & mode variables (default: 11-year Sunspot Cycle from GONG Hα start)
        self.var_mode = tk.StringVar(value="monthly")
        self.var_start = tk.StringVar(value="2010-07-15 12:00:00")
        self.var_end = tk.StringVar(value="2021-06-15 12:00:00")
        self.var_max = tk.StringVar(value="10")
        self.var_cadence = tk.StringVar(value="60")
        self.var_cand_per_month = tk.StringVar(value="3")
        self.var_fallback_days = tk.StringVar(value="3")
        self.var_cycle_preset = tk.StringVar(value="Sunspot Cycle (11 yr / GONG: 2010-07 – 2021-06)")
        self.var_site = tk.StringVar(value="Any")
        self.var_single_site = tk.BooleanVar(value=False)
        self.var_offline = tk.BooleanVar(value=False)
        self.var_prefer_fido = tk.BooleanVar(value=False)
        self.var_show_all_candidates = tk.BooleanVar(value=False)

        # Cache & Google Drive variables
        self.var_cache_dir = tk.StringVar(value=default_cache_dir)
        self.var_gdrive_folder = tk.StringVar(value="專題/原始檔")
        self.var_auto_upload = tk.BooleanVar(value=False)
        self.var_delete_local = tk.BooleanVar(value=False)

        self.drive_sync = RetrieverDriveSync()

        self._running = False
        self._cancel_requested = False
        self._all_reports: List[QualityReport] = []
        self._selected_reports: List[QualityReport] = []
        self._displayed_reports: List[QualityReport] = []
        self._selected_paths: Set[str] = set()
        self._uploaded_paths: Set[str] = set()
        self._preview_lru: "OrderedDict[str, SolarFrame]" = OrderedDict()

        self._build_ui()
        self._update_mode_controls()
        self._refresh_drive_badge()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        left = ttk.Frame(paned, width=350)
        paned.add(left, weight=0)
        self._build_sidebar(left)

        right = ttk.PanedWindow(paned, orient=tk.VERTICAL)
        paned.add(right, weight=1)

        tbl_frame = ttk.LabelFrame(right, text="Retrieved & Screened FITS Frames", padding=6)
        right.add(tbl_frame, weight=1)
        self._build_table(tbl_frame)

        prev_frame = ttk.LabelFrame(
            right, text="Frame Preview (Robust Normalized vs. Limb-Darkening Flattened)", padding=4
        )
        right.add(prev_frame, weight=2)
        self.fig = Figure(figsize=(8, 4.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=prev_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        # 1. Mode & Time Window
        mbox = ttk.LabelFrame(parent, text="1. Retrieval Mode & Time Range", padding=7)
        mbox.pack(fill=tk.X, pady=(0, 6))
        mbox.columnconfigure(1, weight=1)

        mode_bar = ttk.Frame(mbox)
        mode_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        for idx, (val, label) in enumerate((
            ("best", "Best Frame"),
            ("series", "Time Series"),
            ("monthly", "Monthly Cycle"),
            ("weekly", "Weekly Cycle"),
        )):
            ttk.Radiobutton(
                mode_bar, text=label, value=val, variable=self.var_mode,
                command=self._update_mode_controls
            ).grid(row=idx // 2, column=idx % 2, sticky="w", padx=(0, 12), pady=1)

        preset_row = ttk.Frame(mbox)
        preset_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        self.cmb_cycle_preset = ttk.Combobox(
            preset_row,
            textvariable=self.var_cycle_preset,
            values=list(_CYCLE_PRESETS.keys()),
            state="readonly",
        )
        self.cmb_cycle_preset.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.cmb_cycle_preset.bind("<<ComboboxSelected>>", lambda _e: self._apply_solar_cycle_preset())
        self.btn_preset_cycle = ttk.Button(
            preset_row,
            text="Apply",
            width=6,
            command=self._apply_solar_cycle_preset,
        )
        self.btn_preset_cycle.pack(side=tk.RIGHT)

        ttk.Label(mbox, text="Start (UTC):").grid(row=2, column=0, sticky="w", pady=2, padx=(0, 6))
        ttk.Entry(mbox, textvariable=self.var_start).grid(row=2, column=1, sticky="ew", pady=2)

        ttk.Label(mbox, text="End (UTC):").grid(row=3, column=0, sticky="w", pady=2, padx=(0, 6))
        ttk.Entry(mbox, textvariable=self.var_end).grid(row=3, column=1, sticky="ew", pady=2)

        ttk.Label(mbox, text="Max frames:").grid(row=4, column=0, sticky="w", pady=2, padx=(0, 6))
        self.ent_max = ttk.Entry(mbox, textvariable=self.var_max)
        self.ent_max.grid(row=4, column=1, sticky="ew", pady=2)

        ttk.Label(mbox, text="Cadence (sec):").grid(row=5, column=0, sticky="w", pady=2, padx=(0, 6))
        self.ent_cadence = ttk.Entry(mbox, textvariable=self.var_cadence)
        self.ent_cadence.grid(row=5, column=1, sticky="ew", pady=2)

        self.lbl_cand_mo = ttk.Label(mbox, text="Monthly cands / ±days:")
        self.lbl_cand_mo.grid(row=6, column=0, sticky="w", pady=2, padx=(0, 6))
        monthly_sub = ttk.Frame(mbox)
        monthly_sub.grid(row=6, column=1, sticky="ew", pady=2)
        self.ent_cand_mo = ttk.Entry(monthly_sub, textvariable=self.var_cand_per_month, width=6)
        self.ent_cand_mo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(monthly_sub, text=" / ±").pack(side=tk.LEFT)
        self.ent_fb_days = ttk.Entry(monthly_sub, textvariable=self.var_fallback_days, width=6)
        self.ent_fb_days.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(monthly_sub, text="d").pack(side=tk.LEFT, padx=(2, 0))

        site_values = ["Any"] + [f"{k} - {v}" for k, v in sorted(GONG_SITE_NAMES.items())]
        ttk.Label(mbox, text="GONG Site:").grid(row=7, column=0, sticky="w", pady=2, padx=(0, 6))
        ttk.Combobox(mbox, textvariable=self.var_site, values=site_values, state="readonly").grid(
            row=7, column=1, sticky="ew", pady=2
        )

        opts = ttk.Frame(mbox)
        opts.grid(row=8, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(opts, text="Lock to single site", variable=self.var_single_site).grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        ttk.Checkbutton(opts, text="Offline cache only", variable=self.var_offline).grid(
            row=0, column=1, sticky="w"
        )
        ttk.Checkbutton(opts, text="Try SunPy Fido first", variable=self.var_prefer_fido).grid(
            row=1, column=0, sticky="w", padx=(0, 8)
        )
        ttk.Checkbutton(
            opts, text="Show rejected candidates", variable=self.var_show_all_candidates,
            command=self._refresh_table
        ).grid(row=1, column=1, sticky="w")

        # 2. Local Cache & Google Drive Sync
        gbox = ttk.LabelFrame(parent, text="2. Local Cache & Google Drive Sync", padding=7)
        gbox.pack(fill=tk.X, pady=(0, 6))
        gbox.columnconfigure(1, weight=1)

        ttk.Label(gbox, text="Local Cache:").grid(row=0, column=0, sticky="w", pady=2, padx=(0, 6))
        cache_row = ttk.Frame(gbox)
        cache_row.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Entry(cache_row, textvariable=self.var_cache_dir).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(cache_row, text="...", width=3, command=self._browse_cache).pack(side=tk.RIGHT)

        ttk.Label(gbox, text="Drive Folder:").grid(row=1, column=0, sticky="w", pady=2, padx=(0, 6))
        ttk.Entry(gbox, textvariable=self.var_gdrive_folder).grid(row=1, column=1, sticky="ew", pady=2)

        self.lbl_drive_acct = ttk.Label(gbox, text="Drive Account: Checking...", foreground="#444444")
        self.lbl_drive_acct.grid(row=2, column=0, columnspan=2, sticky="w", pady=(3, 3))

        acct_btns = ttk.Frame(gbox)
        acct_btns.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        self.btn_drive_connect = ttk.Button(
            acct_btns, text="Connect / Check Drive", command=self._on_drive_connect
        )
        self.btn_drive_connect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        self.btn_drive_switch = ttk.Button(
            acct_btns, text="Switch Account", command=self._on_drive_switch
        )
        self.btn_drive_switch.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

        ttk.Checkbutton(
            gbox, text="Auto-upload selected FITS to Google Drive", variable=self.var_auto_upload
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=1)
        ttk.Checkbutton(
            gbox, text="Delete local FITS after verified Drive upload", variable=self.var_delete_local
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=1)

        self.btn_upload_now = ttk.Button(
            gbox, text="Upload Selected FITS to Drive Now",
            command=self._on_upload_selected_now, state=tk.DISABLED
        )
        self.btn_upload_now.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        # 3. Run, Progress & Export Actions
        abox = ttk.LabelFrame(parent, text="3. Run & Export", padding=7)
        abox.pack(fill=tk.X)

        self.btn_fetch = ttk.Button(abox, text="Retrieve & Screen FITS", command=self._on_fetch)
        self.btn_fetch.pack(fill=tk.X, pady=(0, 5))

        self.progress = ttk.Progressbar(abox, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(0, 4))

        out_btns = ttk.Frame(abox)
        out_btns.pack(fill=tk.X, pady=(0, 4))
        self.btn_export = ttk.Button(
            out_btns, text="Export CSV...", command=self._on_export, state=tk.DISABLED
        )
        self.btn_export.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        self.btn_canny = ttk.Button(
            out_btns, text="Open in Canny UI", command=self._on_open_canny, state=tk.DISABLED
        )
        self.btn_canny.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

        self.lbl_status = ttk.Label(abox, text="Ready.", wraplength=325)
        self.lbl_status.pack(anchor="w")

    def _build_table(self, parent: ttk.Frame) -> None:
        cols = ("status", "drive", "time", "site", "clarity", "unif", "cov", "rsun", "file", "reason")
        self.tree = ttk.Treeview(parent, columns=cols, show="headings", height=8)
        specs = {
            "status": ("Status", 72),
            "drive": ("Drive", 65),
            "time": ("DATE-OBS (UTC)", 145),
            "site": ("Site", 50),
            "clarity": ("Clarity", 72),
            "unif": ("Uniformity", 78),
            "cov": ("Coverage", 72),
            "rsun": ("R (px)", 62),
            "file": ("Filename", 185),
            "reason": ("Notes / Reject Reason", 195),
        }
        for k, (title, w) in specs.items():
            self.tree.heading(k, text=title)
            self.tree.column(k, width=w, anchor="center" if k not in ("file", "reason") else "w")

        vsb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_select_row)

    # ------------------------------------------------------------------
    # Mode & Preset Helpers
    # ------------------------------------------------------------------
    def _update_mode_controls(self) -> None:
        mode = self.var_mode.get()
        self.lbl_cand_mo.configure(
            text="Weekly cands / ±days:" if mode == "weekly" else "Monthly cands / ±days:"
        )
        if mode == "best":
            self.ent_max.configure(state=tk.NORMAL)
            self.ent_cadence.configure(state=tk.DISABLED)
            self.ent_cand_mo.configure(state=tk.DISABLED)
            self.ent_fb_days.configure(state=tk.DISABLED)
        elif mode == "series":
            self.ent_max.configure(state=tk.NORMAL)
            self.ent_cadence.configure(state=tk.NORMAL)
            self.ent_cand_mo.configure(state=tk.DISABLED)
            self.ent_fb_days.configure(state=tk.DISABLED)
        else:  # monthly / weekly
            self.ent_max.configure(state=tk.DISABLED)
            self.ent_cadence.configure(state=tk.DISABLED)
            self.ent_cand_mo.configure(state=tk.NORMAL)
            self.ent_fb_days.configure(state=tk.NORMAL)
            try:
                if mode == "weekly":
                    n_wk = len(iter_weekly_targets(
                        parse_datetime(self.var_start.get()),
                        parse_datetime(self.var_end.get()),
                    ))
                    self.lbl_status.configure(
                        text=f"Weekly Cycle mode: {n_wk} weekly target(s) in current [Start, End] span."
                    )
                else:
                    n_mo = len(iter_monthly_targets(
                        parse_datetime(self.var_start.get()),
                        parse_datetime(self.var_end.get()),
                    ))
                    self.lbl_status.configure(
                        text=f"Monthly Cycle mode: {n_mo} monthly target(s) in current [Start, End] span."
                    )
            except Exception:
                pass

    def _apply_solar_cycle_preset(self) -> None:
        preset_name = self.var_cycle_preset.get()
        start_str, end_str, note = _CYCLE_PRESETS.get(
            preset_name, _CYCLE_PRESETS["Sunspot Cycle (11 yr / GONG: 2010-07 – 2021-06)"]
        )
        is_weekly = preset_name.startswith("Weekly")
        self.var_mode.set("weekly" if is_weekly else "monthly")
        self.var_start.set(start_str)
        self.var_end.set(end_str)
        if is_weekly:
            self.var_cand_per_month.set("2")
            self.var_fallback_days.set("2")
            self.var_gdrive_folder.set("專題/原始檔_weekly")
        else:
            self.var_cand_per_month.set("3")
            self.var_fallback_days.set("3")
            self.var_gdrive_folder.set("專題/原始檔")
        self._update_mode_controls()
        try:
            if is_weekly:
                n_wk = len(iter_weekly_targets(parse_datetime(start_str), parse_datetime(end_str)))
                self.lbl_status.configure(text=f"{note} ({n_wk} weeks queued)")
            else:
                n_mo = len(iter_monthly_targets(parse_datetime(start_str), parse_datetime(end_str)))
                self.lbl_status.configure(text=f"{note} ({n_mo} months queued)")
        except Exception:
            self.lbl_status.configure(text=note)

    def _browse_cache(self) -> None:
        d = filedialog.askdirectory(parent=self.root, initialdir=self.var_cache_dir.get())
        if d:
            self.var_cache_dir.set(d)

    # ------------------------------------------------------------------
    # Google Drive Controls
    # ------------------------------------------------------------------
    def _refresh_drive_badge(self) -> None:
        if not self.drive_sync.packages_available():
            self.lbl_drive_acct.configure(
                text="Drive Account: google-api packages missing", foreground="#b91c1c"
            )
            return
        if self.drive_sync.account is not None:
            acct = self.drive_sync.account
            self.lbl_drive_acct.configure(
                text=f"Drive Account: {acct.email}", foreground="#15803d"
            )
        elif self.drive_sync.has_saved_token():
            self.lbl_drive_acct.configure(
                text="Drive Account: Saved token ready (click Connect to verify)",
                foreground="#1d4ed8",
            )
        elif self.drive_sync.has_credentials_file():
            self.lbl_drive_acct.configure(
                text="Drive Account: Not signed in (click Connect)", foreground="#444444"
            )
        else:
            self.lbl_drive_acct.configure(
                text="Drive Account: Place credentials.json in src/drive/", foreground="#b45309"
            )

    def _on_drive_connect(self) -> None:
        self._run_drive_auth(switch=False)

    def _on_drive_switch(self) -> None:
        if messagebox.askyesno(
            "Switch Google Account",
            "This removes the saved token.json and opens your browser to log into a different Google Drive account.\n\nContinue?",
            parent=self.root,
        ):
            self._run_drive_auth(switch=True)

    def _run_drive_auth(self, switch: bool) -> None:
        if self._running:
            return
        self.btn_drive_connect.configure(state=tk.DISABLED)
        self.btn_drive_switch.configure(state=tk.DISABLED)
        self.lbl_status.configure(text="Authenticating with Google Drive (check browser if prompted)...")

        def _task() -> None:
            err = None
            try:
                if switch:
                    self.drive_sync.switch_account()
                else:
                    self.drive_sync.connect()
            except Exception as exc:
                err = str(exc)
            self.root.after(0, lambda: self._finish_drive_auth(err))

        threading.Thread(target=_task, daemon=True).start()

    def _finish_drive_auth(self, err: Optional[str]) -> None:
        self.btn_drive_connect.configure(state=tk.NORMAL)
        self.btn_drive_switch.configure(state=tk.NORMAL)
        self._refresh_drive_badge()
        if err:
            self.lbl_status.configure(text="Google Drive authentication failed.")
            messagebox.showerror("Google Drive Error", err, parent=self.root)
        elif self.drive_sync.account:
            acct = self.drive_sync.account
            self.lbl_status.configure(
                text=f"Connected to Google Drive as {acct.display_name} <{acct.email}>."
            )

    def _on_upload_selected_now(self) -> None:
        if self._running or not self._selected_reports:
            return
        files = [r.fits_path for r in self._selected_reports if os.path.isfile(r.fits_path)]
        if not files:
            messagebox.showinfo(
                "Nothing to upload",
                "No local FITS files are present to upload (they may have already been cleaned up).",
                parent=self.root,
            )
            return

        folder_spec = self.var_gdrive_folder.get().strip() or "專題/原始檔"
        delete_local = self.var_delete_local.get()

        self._running = True
        self._cancel_requested = False
        self.btn_fetch.configure(text="Cancel")
        self.btn_upload_now.configure(state=tk.DISABLED)
        self.progress.configure(maximum=max(len(files), 1), value=0)

        def _task() -> None:
            err = None
            summary = {"uploaded": 0, "skipped": 0, "deleted_local": 0}
            try:
                self.drive_sync.connect()
                self.root.after(0, self._refresh_drive_badge)
                folder_id = self.drive_sync.resolve_target_folder(folder_spec)
                for idx, path in enumerate(files, 1):
                    if self._cancel_requested:
                        break
                    self.root.after(
                        0,
                        lambda i=idx, t=len(files), n=os.path.basename(path): self._set_progress(
                            i - 1, t, f"Uploading {i}/{t} to Google Drive: {n}"
                        ),
                    )
                    res = self.drive_sync.upload_files(
                        [path],
                        remote_folder=folder_id,
                        delete_local_after_upload=delete_local,
                    )
                    summary["uploaded"] += res["uploaded"]
                    summary["skipped"] += res["skipped"]
                    summary["deleted_local"] += res["deleted_local"]
                    self._uploaded_paths.add(os.path.abspath(path))
            except Exception as exc:
                err = str(exc)

            self.root.after(0, lambda: self._finish_manual_upload(summary, err))

        threading.Thread(target=_task, daemon=True).start()

    def _finish_manual_upload(self, summary: Dict[str, int], err: Optional[str]) -> None:
        self._running = False
        self.btn_fetch.configure(text="Retrieve & Screen FITS")
        local_exists = any(os.path.isfile(r.fits_path) for r in self._selected_reports)
        btn_state = tk.NORMAL if (self._selected_reports and local_exists) else tk.DISABLED
        self.btn_upload_now.configure(state=btn_state)
        self.btn_canny.configure(state=btn_state)
        self._refresh_table()
        if err:
            self.lbl_status.configure(text=f"Drive upload error: {err}")
            messagebox.showerror("Google Drive Upload Error", err, parent=self.root)
        else:
            msg = (
                f"Drive upload complete: {summary['uploaded']} uploaded, "
                f"{summary['skipped']} skipped (already on Drive)"
            )
            if summary["deleted_local"]:
                msg += f", {summary['deleted_local']} local file(s) deleted"
            self.lbl_status.configure(text=msg + ".")

    # ------------------------------------------------------------------
    # Retrieval Worker
    # ------------------------------------------------------------------
    def _on_fetch(self) -> None:
        if self._running:
            self._cancel_requested = True
            self.lbl_status.configure(text="Cancelling after current operation...")
            return

        mode = self.var_mode.get()
        try:
            max_n = int(self.var_max.get())
            cad = float(self.var_cadence.get())
            cand_mo = int(self.var_cand_per_month.get())
            fb_days = int(self.var_fallback_days.get())
        except ValueError as err:
            messagebox.showerror("Invalid parameter", str(err), parent=self.root)
            return

        site_raw = self.var_site.get()
        site = None if site_raw == "Any" else site_raw.split("-")[0].strip()

        try:
            retriever = SolarFitsRetriever(
                start_time=self.var_start.get(),
                end_time=self.var_end.get(),
                download_dir=self.var_cache_dir.get(),
                site=site,
                prefer_single_site=self.var_single_site.get(),
                offline_only=self.var_offline.get(),
                prefer_fido=self.var_prefer_fido.get(),
            )
        except Exception as err:
            messagebox.showerror("Invalid query", str(err), parent=self.root)
            return

        auto_upload = self.var_auto_upload.get()
        gdrive_folder = self.var_gdrive_folder.get().strip() or "專題/原始檔"
        delete_local = self.var_delete_local.get()

        self._running = True
        self._cancel_requested = False
        self._preview_lru.clear()
        self.btn_fetch.configure(text="Cancel")
        self.btn_upload_now.configure(state=tk.DISABLED)
        self.progress.configure(maximum=100, value=0)
        self.lbl_status.configure(text="Starting FITS retrieval...")

        threading.Thread(
            target=self._worker_retrieve,
            args=(retriever, mode, max_n, cad, cand_mo, fb_days, auto_upload, gdrive_folder, delete_local),
            daemon=True,
        ).start()

    def _set_progress(self, cur: int, total: int, text: str) -> None:
        self.progress.configure(maximum=max(total, 1), value=min(cur, max(total, 1)))
        self.lbl_status.configure(text=text)

    def _worker_retrieve(
        self,
        retriever: SolarFitsRetriever,
        mode: str,
        max_n: int,
        cad: float,
        cand_mo: int,
        fb_days: int,
        auto_upload: bool,
        gdrive_folder: str,
        delete_local: bool,
    ) -> None:
        err_msg: Optional[str] = None
        folder_id: Optional[str] = None
        upload_queue: Optional["queue.Queue[Optional[QualityReport]]"] = None
        upload_thread: Optional[threading.Thread] = None
        upload_errors: List[str] = []

        try:
            existing_drive_files = None
            if auto_upload:
                self.root.after(0, lambda: self._set_progress(0, 1, "Connecting to Google Drive..."))
                self.drive_sync.connect()
                self.root.after(0, self._refresh_drive_badge)
                folder_id = self.drive_sync.resolve_target_folder(gdrive_folder)
                if mode in ("monthly", "weekly"):
                    self.root.after(0, lambda: self._set_progress(0, 1, "Checking existing files on Google Drive..."))
                    existing_drive_files = self.drive_sync.list_existing_filenames(folder_id)
                    n_ex = len(existing_drive_files)
                    print(f"[Drive Check] Found {n_ex} existing file(s) in target Drive folder.")
                    self.root.after(0, lambda n=n_ex: self._set_progress(0, 1, f"Found {n} existing file(s) on Drive; will skip matching targets."))

            if auto_upload and folder_id and mode in ("monthly", "weekly", "series"):
                upload_queue = queue.Queue()

                def _upload_worker() -> None:
                    assert upload_queue is not None
                    while True:
                        rep = upload_queue.get()
                        try:
                            if rep is None:
                                break
                            if os.path.isfile(rep.fits_path):
                                self.drive_sync.upload_files(
                                    [rep.fits_path],
                                    remote_folder=folder_id,
                                    delete_local_after_upload=delete_local,
                                )
                                self._uploaded_paths.add(os.path.abspath(rep.fits_path))
                        except Exception as up_exc:
                            upload_errors.append(f"{os.path.basename(rep.fits_path)}: {up_exc}")
                        finally:
                            upload_queue.task_done()

                upload_thread = threading.Thread(target=_upload_worker, daemon=True)
                upload_thread.start()

            def _progress_cb(cur: int, total: int, msg: str) -> None:
                self.root.after(0, lambda c=cur, t=total, m=msg: self._set_progress(c, t, m))

            def _upload_one(rep: QualityReport) -> None:
                if not (auto_upload and folder_id):
                    return
                if upload_queue is not None:
                    upload_queue.put(rep)
                elif os.path.isfile(rep.fits_path):
                    self.drive_sync.upload_files(
                        [rep.fits_path],
                        remote_folder=folder_id,
                        delete_local_after_upload=delete_local,
                    )
                    self._uploaded_paths.add(os.path.abspath(rep.fits_path))

            if mode == "best":
                self.root.after(0, lambda: self._set_progress(0, max_n, "Screening candidates for best frame..."))
                frame, rep = retriever.fetch_best(max_candidates=max_n)
                self._preview_lru[os.path.abspath(frame.fits_path)] = frame
                _upload_one(rep)
            elif mode == "monthly":
                retriever.fetch_monthly(
                    candidates_per_month=cand_mo,
                    fallback_days=fb_days,
                    keep_frames_in_memory=False,
                    progress_cb=_progress_cb,
                    cancel_check=lambda: self._cancel_requested,
                    on_passed_report=_upload_one if auto_upload else None,
                    existing_drive_files=existing_drive_files,
                    max_workers=4,
                )
            elif mode == "weekly":
                retriever.fetch_weekly(
                    step_days=7,
                    candidates_per_week=cand_mo,
                    fallback_days=fb_days,
                    stop_on_first_pass=True,
                    keep_frames_in_memory=False,
                    progress_cb=_progress_cb,
                    cancel_check=lambda: self._cancel_requested,
                    on_passed_report=_upload_one if auto_upload else None,
                    existing_drive_files=existing_drive_files,
                    max_workers=4,
                )
            else:
                retriever.fetch_series(
                    max_frames=max_n,
                    cadence_seconds=cad,
                    keep_frames_in_memory=False,
                    progress_cb=_progress_cb,
                    cancel_check=lambda: self._cancel_requested,
                    on_passed_report=_upload_one if auto_upload else None,
                )

        except Exception as exc:
            err_msg = str(exc)
        finally:
            if upload_queue is not None and upload_thread is not None:
                pending_up = upload_queue.qsize()
                if pending_up > 0:
                    self.root.after(
                        0,
                        lambda n=pending_up: self._set_progress(0, n, f"Finishing {n} background Google Drive upload(s)..."),
                    )
                upload_queue.put(None)
                upload_thread.join()
            if upload_errors and err_msg is None:
                err_msg = "Some Drive uploads failed:\n" + "\n".join(upload_errors[:10])

        self.root.after(
            0,
            lambda: self._on_retrieve_done(
                retriever.last_reports, retriever.selected_reports, err_msg
            ),
        )

    def _on_retrieve_done(
        self,
        all_reports: List[QualityReport],
        selected_reports: List[QualityReport],
        err_msg: Optional[str],
    ) -> None:
        self._running = False
        self.btn_fetch.configure(text="Retrieve & Screen FITS")
        self._all_reports = all_reports
        self._selected_reports = selected_reports
        self._selected_paths = {os.path.abspath(r.fits_path) for r in selected_reports}

        self._refresh_table()

        has_selected = len(selected_reports) > 0
        local_exists = any(os.path.isfile(r.fits_path) for r in selected_reports)
        self.btn_export.configure(state=tk.NORMAL if all_reports else tk.DISABLED)
        self.btn_upload_now.configure(state=tk.NORMAL if (has_selected and local_exists) else tk.DISABLED)
        self.btn_canny.configure(state=tk.NORMAL if (has_selected and local_exists) else tk.DISABLED)

        if err_msg:
            self.lbl_status.configure(text=f"Error: {err_msg}")
            messagebox.showwarning("Retriever Notice", err_msg, parent=self.root)
        else:
            mode = self.var_mode.get()
            if mode == "monthly":
                self.lbl_status.configure(
                    text=f"Done: {len(selected_reports)} monthly FITS selected (out of {len(all_reports)} screened)."
                )
            elif mode == "weekly":
                self.lbl_status.configure(
                    text=f"Done: {len(selected_reports)} weekly FITS selected (out of {len(all_reports)} screened)."
                )
            else:
                self.lbl_status.configure(
                    text=f"Done: {len(selected_reports)} FITS selected (out of {len(all_reports)} screened)."
                )
            if self._displayed_reports:
                self.tree.selection_set("0")
                self._on_select_row()

    # ------------------------------------------------------------------
    # Table & Memory-Safe Preview
    # ------------------------------------------------------------------
    def _refresh_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        if self.var_show_all_candidates.get() or not self._selected_reports:
            rows = list(self._all_reports)
        else:
            rows = list(self._selected_reports)
        self._displayed_reports = rows

        mode = self.var_mode.get()
        for idx, r in enumerate(rows):
            apath = os.path.abspath(r.fits_path)
            is_sel = apath in self._selected_paths
            if is_sel:
                tag = (
                    "BEST" if mode == "best"
                    else ("MONTHLY" if mode == "monthly" else ("WEEKLY" if mode == "weekly" else "PASS"))
                )
            else:
                tag = "ALT-PASS" if r.passed else "REJECT"

            drive_state = "Synced" if apath in self._uploaded_paths else (
                "Local" if os.path.isfile(apath) else "Purged"
            )
            self.tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    tag,
                    drive_state,
                    r.time_obs,
                    r.site or "-",
                    f"{r.clarity_score:.2f}",
                    f"{r.quadrant_uniformity:.3f}",
                    f"{r.disk_coverage:.1%}",
                    f"{r.rsun_px:.1f}",
                    r.filename,
                    r.reject_reason,
                ),
            )

    def _get_preview_frame(self, fits_path: str) -> Optional[SolarFrame]:
        apath = os.path.abspath(fits_path)
        if apath in self._preview_lru:
            self._preview_lru.move_to_end(apath)
            return self._preview_lru[apath]
        if not os.path.isfile(apath):
            return None
        try:
            frame = load_solar_fits(apath)
        except Exception:
            return None
        self._preview_lru[apath] = frame
        while len(self._preview_lru) > _MAX_PREVIEW_CACHE:
            self._preview_lru.popitem(last=False)
        return frame

    def _on_select_row(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx >= len(self._displayed_reports):
            return
        rep = self._displayed_reports[idx]
        frame = self._get_preview_frame(rep.fits_path)

        self.fig.clear()
        if frame is None:
            ax = self.fig.add_subplot(111)
            note = (
                "Local file was deleted after Google Drive upload."
                if not os.path.isfile(rep.fits_path) and os.path.abspath(rep.fits_path) in self._uploaded_paths
                else f"Cannot preview: {rep.reject_reason}"
            )
            ax.text(0.5, 0.5, note, ha="center", va="center")
            ax.axis("off")
        else:
            ax1 = self.fig.add_subplot(1, 2, 1)
            ax1.imshow(frame.gray_u8, cmap="gray")
            ax1.set_title(
                f"Robust Normalized ({rep.filename})\n"
                f"R={frame.rsun_px:.1f}px, scale={frame.cdelt1:.4f}\"/px, B0={frame.b0_deg:+.2f}°",
                fontsize=9,
            )
            ax1.axis("off")

            ax2 = self.fig.add_subplot(1, 2, 2)
            flat_clip = np.clip(frame.flat_data, 0.75, 1.25)
            ax2.imshow(flat_clip, cmap="gray", vmin=0.75, vmax=1.25)
            ax2.set_title(
                f"Limb-Darkening Flattened (I / I_quiet)\n"
                f"Clarity={rep.clarity_score:.2f} | Cloud Uniformity={rep.quadrant_uniformity:.3f}",
                fontsize=9,
            )
            ax2.axis("off")

        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Export & Canny Time-Series Handoff
    # ------------------------------------------------------------------
    def _on_export(self) -> None:
        rows = self._displayed_reports or self._all_reports
        if not rows:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save Quality Screening CSV",
            defaultextension=".csv",
            initialfile="fits_quality_report.csv",
            filetypes=[("CSV file", "*.csv")],
        )
        if path:
            save_quality_reports_csv(rows, path)
            messagebox.showinfo("Saved", f"Saved {len(rows)} row(s) to:\n{path}", parent=self.root)

    def _on_open_canny(self) -> None:
        passed_paths = [r.fits_path for r in self._selected_reports if os.path.isfile(r.fits_path)]
        if not passed_paths:
            messagebox.showwarning(
                "No local FITS files",
                "Selected FITS files are not on local disk (disable 'Delete local FITS after Drive upload' to analyze locally).",
                parent=self.root,
            )
            return
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gui_script = os.path.join(project_root, "apps", "canny_timeseries_gui.py")
        if not os.path.isfile(gui_script):
            messagebox.showerror("Not found", f"Could not find:\n{gui_script}", parent=self.root)
            return
        subprocess.Popen([sys.executable, gui_script, *passed_paths])


def run_gui(default_cache_dir: str = _DEFAULT_CACHE_DIR) -> None:
    root = tk.Tk()
    RetrieverApp(root, default_cache_dir=default_cache_dir)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
