"""Interactive Chrome-Tab Tkinter GUI for Solar Latitude × Orientation Analysis.

Redesigned research workspace with:
- Extensible Chrome-like top tab bar (`ChromeTabBar`) starting on **長時間總覽**
  (Google Drive 2014–2025 weekly archive overview), plus **單幀分析**,
  **多尺度與半徑比較**, and **雲端設定與紀錄**.
- Compact 2-choice segmented toggle buttons (`SegmentedToggle`):
  `風花圖 | 熱區圖`, `大尺度 | 小紋路` (with contextual `暗條 / 黑子 / AR 譜斑 / 四分對照`
  sub-toggles when `大尺度` is active), `單張 0–180° | 雙張接縫 0–360°`,
  `方位角 | 赤道傾角`, `全盤 | 中央子午線`, `全量加權 | 同調度門檻`.
- Yellow-to-Blue (`YlGnBu_r`) 2D heatmaps (Yellow = highest, Blue = lowest),
  diverging `RdBu_r` difference maps, and instant zero-recompute re-binning
  across `weekly | monthly | quarterly` (+ `carrington / yearly / custom`).

Usage
-----
    python apps\\lat_orientation_explorer_gui.py [OPTIONAL_FITS_PATH]
"""

from __future__ import annotations

import math
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("TkAgg")
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "Microsoft YaHei",
    "Noto Sans CJK TC",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import numpy as np

# Resolve project paths per docs/SORTING_MANUAL.md
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
_PIPELINES_DIR = os.path.join(_PROJECT_ROOT, "pipelines")
for _p in (_SCRIPT_DIR, _PIPELINES_DIR, _SRC_DIR, os.path.join(_SRC_DIR, "stats")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lat_orientation_drive_pipeline as pipe
from features.large_scale_region_detector import (
    LargeScaleParams,
    LargeScaleResult,
    classify_concentric_shells,
    classify_patches_by_zone,
    detect_large_scale_regions,
)
from retriever.fits_loader import SolarFrame, load_solar_fits
from retriever.gdrive_sync import RetrieverDriveSync
from stats import axial_orientation_metrics as aom
from stats import lat_orientation_heatmap as loh


_FITS_EXTS = ("*.fits", "*.fit", "*.fts", "*.fits.fz", "*.fits.gz", "*.fz")

# Visual theme palette (light, crisp Chrome-inspired)
_BG_STRIP = "#DDE3EA"
_BG_TAB_INACTIVE = "#CBD5E1"
_BG_TAB_HOVER = "#E2E8F0"
_BG_TAB_ACTIVE = "#FFFFFF"
_FG_TAB_ACTIVE = "#0F172A"
_FG_TAB_INACTIVE = "#334155"
_ACCENT_BLUE = "#2563EB"
_ACCENT_BLUE_DARK = "#1D4ED8"
_BG_TOOLBAR = "#F8FAFC"
_BORDER_SUBTLE = "#CBD5E1"
_SEG_INACTIVE_BG = "#F1F5F9"
_SEG_INACTIVE_FG = "#334155"
_SEG_ACTIVE_BG = "#2563EB"
_SEG_ACTIVE_FG = "#FFFFFF"
_PILL_ON_BG = "#0F766E"
_PILL_ON_FG = "#FFFFFF"


# =============================================================================
# Reusable Chrome-Style Tab Bar & 2-Choice Segmented Toggle Widgets
# =============================================================================
class ChromeTabBar(tk.Frame):
    """Extensible Chrome-like top tab strip with registry-driven tab creation."""

    def __init__(
        self,
        parent: tk.Widget,
        content_host: tk.Widget,
        on_tab_change: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(parent, bg=_BG_STRIP, height=40)
        self.pack_propagate(False)
        self._content_host = content_host
        self._on_tab_change = on_tab_change
        self._tab_order: List[str] = []
        self._tab_frames: Dict[str, ttk.Frame] = {}
        self._tab_buttons: Dict[str, Tuple[tk.Frame, tk.Frame, tk.Label]] = {}
        self._active_key: Optional[str] = None

        self._strip_inner = tk.Frame(self, bg=_BG_STRIP)
        self._strip_inner.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=(6, 0))

        self._right_slot = tk.Frame(self, bg=_BG_STRIP)
        self._right_slot.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=(6, 4))

    @property
    def right_slot(self) -> tk.Frame:
        return self._right_slot

    @property
    def active_key(self) -> Optional[str]:
        return self._active_key

    @property
    def tab_keys(self) -> List[str]:
        return list(self._tab_order)

    def register_tab(self, key: str, title: str, builder: Callable[[ttk.Frame], None]) -> ttk.Frame:
        """Register and build a tab page; easy to append additional tabs later."""
        if key in self._tab_frames:
            raise ValueError(f"Duplicate tab key: {key!r}")
        page = ttk.Frame(self._content_host, padding=6)
        builder(page)

        tab_box = tk.Frame(self._strip_inner, bg=_BG_TAB_INACTIVE, bd=0, highlightthickness=0)
        tab_box.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 4))

        accent = tk.Frame(tab_box, bg=_BG_TAB_INACTIVE, height=3)
        accent.pack(side=tk.TOP, fill=tk.X)

        lbl = tk.Label(
            tab_box,
            text=f"  {title}  ",
            bg=_BG_TAB_INACTIVE,
            fg=_FG_TAB_INACTIVE,
            font=("Segoe UI", 10, "normal"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        lbl.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        for w in (tab_box, accent, lbl):
            w.bind("<Button-1>", lambda _e, k=key: self.select(k))
            w.bind("<Enter>", lambda _e, k=key: self._on_hover(k, True))
            w.bind("<Leave>", lambda _e, k=key: self._on_hover(k, False))

        self._tab_order.append(key)
        self._tab_frames[key] = page
        self._tab_buttons[key] = (tab_box, accent, lbl)
        return page

    def _on_hover(self, key: str, entering: bool) -> None:
        if key == self._active_key:
            return
        tab_box, accent, lbl = self._tab_buttons[key]
        bg = _BG_TAB_HOVER if entering else _BG_TAB_INACTIVE
        tab_box.configure(bg=bg)
        accent.configure(bg=bg)
        lbl.configure(bg=bg)

    def select(self, key: str) -> None:
        if key not in self._tab_frames:
            raise KeyError(f"Unknown tab key: {key!r}")
        if self._active_key == key:
            return
        for k, page in self._tab_frames.items():
            tab_box, accent, lbl = self._tab_buttons[k]
            if k == key:
                page.pack(fill=tk.BOTH, expand=True)
                tab_box.configure(bg=_BG_TAB_ACTIVE)
                accent.configure(bg=_ACCENT_BLUE)
                lbl.configure(bg=_BG_TAB_ACTIVE, fg=_FG_TAB_ACTIVE, font=("Segoe UI", 10, "bold"))
            else:
                page.pack_forget()
                tab_box.configure(bg=_BG_TAB_INACTIVE)
                accent.configure(bg=_BG_TAB_INACTIVE)
                lbl.configure(bg=_BG_TAB_INACTIVE, fg=_FG_TAB_INACTIVE, font=("Segoe UI", 10, "normal"))
        self._active_key = key
        if self._on_tab_change is not None:
            self._on_tab_change(key)


class SegmentedToggle(tk.Frame):
    """Clean 2-choice (or N-choice) segmented toggle button group bound to a StringVar."""

    def __init__(
        self,
        parent: tk.Widget,
        options: Sequence[Tuple[str, str]],
        variable: tk.StringVar,
        title: str = "",
        command: Optional[Callable[[str], None]] = None,
        active_bg: str = _SEG_ACTIVE_BG,
        font_size: int = 9,
    ) -> None:
        super().__init__(parent, bg=_BG_TOOLBAR)
        self._var = variable
        self._command = command
        self._active_bg = active_bg
        self._buttons: Dict[str, tk.Button] = {}

        if title:
            tk.Label(
                self, text=title, bg=_BG_TOOLBAR, fg="#475569",
                font=("Segoe UI", max(8, font_size - 1), "bold"),
            ).pack(side=tk.LEFT, padx=(0, 4))

        pill = tk.Frame(self, bg=_BORDER_SUBTLE, padx=1, pady=1)
        pill.pack(side=tk.LEFT)

        for label, val in options:
            btn = tk.Button(
                pill,
                text=label,
                relief=tk.FLAT,
                bd=0,
                padx=9,
                pady=3,
                font=("Segoe UI", font_size, "normal"),
                cursor="hand2",
                command=lambda v=val: self._select(v),
            )
            btn.pack(side=tk.LEFT)
            self._buttons[val] = btn

        self._trace_id = self._var.trace_add("write", lambda *_: self._refresh_styles())
        self.bind("<Destroy>", self._on_destroy)
        self._refresh_styles()

    def _on_destroy(self, _e: tk.Event) -> None:
        try:
            self._var.trace_remove("write", self._trace_id)
        except Exception:
            pass

    def _select(self, val: str) -> None:
        if self._var.get() != val:
            self._var.set(val)
        if self._command is not None:
            self._command(val)

    def _refresh_styles(self) -> None:
        cur = self._var.get()
        for val, btn in self._buttons.items():
            if val == cur:
                btn.configure(
                    bg=self._active_bg,
                    fg=_SEG_ACTIVE_FG,
                    activebackground=self._active_bg,
                    activeforeground=_SEG_ACTIVE_FG,
                    font=("Segoe UI", 9, "bold"),
                )
            else:
                btn.configure(
                    bg=_SEG_INACTIVE_BG,
                    fg=_SEG_INACTIVE_FG,
                    activebackground="#E2E8F0",
                    activeforeground="#0F172A",
                    font=("Segoe UI", 9, "normal"),
                )


class PillCheckToggle(tk.Button):
    """Lightweight toggleable pill button bound to a BooleanVar."""

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        variable: tk.BooleanVar,
        command: Optional[Callable[[], None]] = None,
        on_bg: str = _PILL_ON_BG,
    ) -> None:
        self._var = variable
        self._command = command
        self._on_bg = on_bg
        super().__init__(
            parent,
            text=text,
            relief=tk.FLAT,
            bd=1,
            padx=8,
            pady=2,
            font=("Segoe UI", 9),
            cursor="hand2",
            command=self._toggle,
        )
        self._trace_id = self._var.trace_add("write", lambda *_: self._refresh())
        self.bind("<Destroy>", self._on_destroy)
        self._refresh()

    def _on_destroy(self, _e: tk.Event) -> None:
        try:
            self._var.trace_remove("write", self._trace_id)
        except Exception:
            pass

    def _toggle(self) -> None:
        self._var.set(not bool(self._var.get()))
        if self._command is not None:
            self._command()

    def _refresh(self) -> None:
        if self._var.get():
            self.configure(
                bg=self._on_bg,
                fg=_PILL_ON_FG,
                activebackground=self._on_bg,
                activeforeground=_PILL_ON_FG,
                font=("Segoe UI", 9, "bold"),
            )
        else:
            self.configure(
                bg=_SEG_INACTIVE_BG,
                fg="#64748B",
                activebackground="#E2E8F0",
                activeforeground="#0F172A",
                font=("Segoe UI", 9, "normal"),
            )


# =============================================================================
# Main Application
# =============================================================================
class LatOrientationExplorerGUI:
    def __init__(self, root: tk.Tk, initial_fits: Optional[str] = None) -> None:
        self.root = root
        self.root.title("太陽緯度 × 方向熱區圖與風花圖探索器 (Solar Latitude × Orientation Explorer)")
        self.root.geometry("1460x920")
        self.root.minsize(1160, 740)
        self.root.configure(bg=_BG_STRIP)

        # ---- Shared 2-choice visualization state (synchronized across tabs) ----
        self.var_chart_type = tk.StringVar(value="heatmap")          # "wind_rose" | "heatmap"
        self.var_scale_focus = tk.StringVar(value="large")           # "large" | "small"
        self.var_stitch_mode = tk.StringVar(value="single")          # "single" (0-180) | "dual" (0-360)
        self.var_orient_axis = tk.StringVar(value="azimuth")         # "azimuth" | "equatorial_tilt"
        self.var_scope_mode = tk.StringVar(value="full")             # "full" | "cm"
        self.var_coh_mode = tk.StringVar(value="weighted_all")       # "weighted_all" | "threshold"
        self.var_coh_min = tk.DoubleVar(value=0.025)
        self.var_heatmap_cmap = tk.StringVar(value=loh.DEFAULT_HEATMAP_CMAP)

        # Contextual Large-Scale structure toggles + 4-panel comparison mode
        self.var_chk_fil = tk.BooleanVar(value=True)
        self.var_chk_spot = tk.BooleanVar(value=True)
        self.var_chk_ar = tk.BooleanVar(value=True)
        self.var_large_compare = tk.StringVar(value="4panel")        # "focus" | "4panel" | "4struct"

        # ---- Tab 1: Long-Term Overview (.npz store) state ----
        self.var_ov_time_bin = tk.StringVar(value="monthly")         # default monthly; quick weekly|monthly|quarterly
        self.var_ov_custom_days = tk.DoubleVar(value=30.0)
        self.var_ov_subview = tk.StringVar(value="main")             # "main" | "epoch" | "butterfly" | "timeseries" | "cm_hypb"
        self.var_ov_scale = tk.StringVar(value="32")
        self.var_ov_radius_idx = tk.IntVar(value=1)
        self.var_ov_excl_flares = tk.BooleanVar(value=False)
        self.var_ov_status = tk.StringVar(value="尚未載入長期彙整資料（請於「雲端設定與紀錄」執行或點選重新載入）。")
        self._ov_rebin_full: Optional[Dict[str, Any]] = None
        self._ov_rebin_cm: Optional[Dict[str, Any]] = None
        self._ov_meta: Dict[str, Any] = {}
        self._ov_redraw_after: Optional[str] = None

        # ---- Tab 2: Single-Frame Live Explorer state ----
        self._frame: Optional[SolarFrame] = None
        self._fits_path: str = ""
        self._det_cache: Dict[str, LargeScaleResult] = {}
        self._tensors: Dict[int, Dict[str, np.ndarray]] = {}
        self._loading_single = False
        self._single_redraw_after: Optional[str] = None

        self.var_fits_path = tk.StringVar(value="")
        self.var_meta_info = tk.StringVar(value="尚未載入單幀 FITS，請點選「載入 FITS...」。")
        self.var_single_stats = tk.StringVar(value="統計資訊：—")
        self.var_single_scale = tk.StringVar(value="32")
        self.var_near_mode = tk.StringVar(value="r_sun")             # "r_sun" | "r_struct"
        self.var_near_radius = tk.DoubleVar(value=0.05)
        self.var_near_label = tk.StringVar(value="0.050 R☉")
        self.var_dist_metric = tk.StringVar(value="geodesic")        # "geodesic" | "pixel"
        self.var_show_overlay = tk.BooleanVar(value=False)

        # ---- Tab 3: Multi-Scale & Radius Comparison state ----
        self.var_ms_source = tk.StringVar(value="batch")             # "batch" | "single"
        self.var_ms_view = tk.StringVar(value="multiscale")          # "multiscale" | "radius_sweep" | "radius_decay"
        self.var_ms_status = tk.StringVar(value="多尺度與半徑比較就緒。")

        # ---- Tab 4: Cloud Drive Settings & Log state ----
        self._msg_queue: "queue.Queue[tuple]" = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._drive_sync: Optional[RetrieverDriveSync] = None

        self.var_account = tk.StringVar(value="尚未連線（執行時自動連線 Google Drive）")
        self.var_input_mode = tk.StringVar(value="drive")
        self.var_source_folder = tk.StringVar(value=pipe.DEFAULT_SOURCE_FOLDER)  # 專題/原始檔_weekly
        self.var_output_folder = tk.StringVar(value=pipe.DEFAULT_OUTPUT_FOLDER)
        self.var_local_output = tk.StringVar(value=pipe.DEFAULT_LOCAL_OUTPUT_DIR)
        self.var_local_dir = tk.StringVar(value="")
        self.var_gong_start = tk.StringVar(value="2014-01-01 12:00:00")
        self.var_gong_end = tk.StringVar(value="2025-12-31 12:00:00")
        self.var_gong_cadence = tk.StringVar(value="weekly")
        self.var_gong_step = tk.IntVar(value=7)

        self.var_b_patch_sizes = tk.StringVar(value="16,22,32,45")
        self.var_b_near_radii = tk.StringVar(value="0.02,0.05,0.08,0.12")
        self.var_b_near_mode = tk.StringVar(value="r_sun")
        self.var_b_dist_metric = tk.StringVar(value="geodesic")
        self.var_b_ar_method = tk.StringVar(value="hysteresis")
        self.var_b_fil = tk.BooleanVar(value=True)
        self.var_b_spot = tk.BooleanVar(value=True)
        self.var_b_ar = tk.BooleanVar(value=True)
        self.var_b_excl_flares = tk.BooleanVar(value=False)

        self.var_b_time_bin = tk.StringVar(value="monthly")
        self.var_b_time_step_days = tk.DoubleVar(value=30.0)
        self.var_make_gif = tk.BooleanVar(value=False)
        self.var_workers = tk.IntVar(value=max(1, min(4, (os.cpu_count() or 2) - 1)))
        self.var_batch_size = tk.IntVar(value=8)
        self.var_limit = tk.IntVar(value=0)
        self.var_resume = tk.BooleanVar(value=True)
        self.var_upload = tk.BooleanVar(value=False)

        self.var_b_status = tk.StringVar(value="待命中（預設雲端來源：專題/原始檔_weekly）。")
        self.var_b_counts = tk.StringVar(value="進度：0 / 0 | 成功：0 | 錯誤：0")

        # Keep references to contextual Large-Scale sub-bars so all tabs sync cleanly
        self._contextual_large_bars: List[tk.Frame] = []

        self._build_ui()
        self._poll_queue()

        # Startup initialization
        self.root.after(120, self._startup_load)
        if initial_fits and os.path.isfile(initial_fits):
            self.root.after(180, lambda: self._load_fits_async(os.path.abspath(initial_fits), switch_to_single=True))

    # =========================================================================
    # Top-Level Chrome Window Layout
    # =========================================================================
    def _build_ui(self) -> None:
        # 1. Chrome-like top tab bar
        self._content_host = tk.Frame(self.root, bg=_BG_TAB_ACTIVE)
        self.tab_bar = ChromeTabBar(self.root, self._content_host, on_tab_change=self._on_tab_changed)
        self.tab_bar.pack(side=tk.TOP, fill=tk.X)

        # Quick status badge on right end of tab bar
        self.lbl_top_badge = tk.Label(
            self.tab_bar.right_slot,
            text="黃→藍熱區 (YlGnBu_r) | 雲端 2014–2025 每週庫",
            bg=_BG_STRIP,
            fg="#334155",
            font=("Segoe UI", 8, "bold"),
        )
        self.lbl_top_badge.pack(side=tk.RIGHT)

        # Thin separator line + content host
        tk.Frame(self.root, bg=_BORDER_SUBTLE, height=1).pack(side=tk.TOP, fill=tk.X)
        self._content_host.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Register the 4 initial tabs (extensible: add more via self.tab_bar.register_tab(...))
        self.tab_bar.register_tab("overview", "1. 長時間總覽", self._build_tab_overview)
        self.tab_bar.register_tab("single", "2. 單幀分析", self._build_tab_single)
        self.tab_bar.register_tab("multiscale", "3. 多尺度與半徑比較", self._build_tab_multiscale)
        self.tab_bar.register_tab("cloud", "4. 雲端設定與紀錄", self._build_tab_cloud)

        # Default landing tab: 長時間總覽
        self.tab_bar.select("overview")

    def _startup_load(self) -> None:
        self._refresh_contextual_large_bars()
        self._load_overview_data(silent_if_empty=True)

    def _on_tab_changed(self, key: str) -> None:
        self._refresh_contextual_large_bars()
        if key == "overview":
            if self._ov_rebin_full is not None:
                self._redraw_overview()
        elif key == "single":
            if self._frame is not None:
                self._schedule_single_redraw()
        elif key == "multiscale":
            self._redraw_multiscale()

    # =========================================================================
    # Shared 2-Choice Segmented Control Ribbon (reused on Overview & Single)
    # =========================================================================
    def _build_shared_toggle_bar(
        self,
        parent: tk.Widget,
        on_change: Callable[[], None],
        include_chart_and_scale: bool = True,
    ) -> tk.Frame:
        wrap = tk.Frame(parent, bg=_BG_TOOLBAR, bd=1, relief=tk.SOLID, highlightbackground=_BORDER_SUBTLE)
        wrap.pack(fill=tk.X, pady=(0, 5))

        row1 = tk.Frame(wrap, bg=_BG_TOOLBAR, padx=8, pady=5)
        row1.pack(fill=tk.X)

        if include_chart_and_scale:
            SegmentedToggle(
                row1,
                options=[("風花圖", "wind_rose"), ("熱區圖", "heatmap")],
                variable=self.var_chart_type,
                title="圖表：",
                command=lambda _v: on_change(),
            ).pack(side=tk.LEFT, padx=(0, 12))

            SegmentedToggle(
                row1,
                options=[("大尺度", "large"), ("小紋路", "small")],
                variable=self.var_scale_focus,
                title="尺度：",
                command=lambda _v: self._on_scale_focus_toggled(on_change),
            ).pack(side=tk.LEFT, padx=(0, 12))

        SegmentedToggle(
            row1,
            options=[("單張 0–180°", "single"), ("雙張接縫 0–360°", "dual")],
            variable=self.var_stitch_mode,
            title="熱區範圍：",
            command=lambda _v: on_change(),
        ).pack(side=tk.LEFT, padx=(0, 12))

        SegmentedToggle(
            row1,
            options=[("方位角 θ", "azimuth"), ("赤道傾角 α", "equatorial_tilt")],
            variable=self.var_orient_axis,
            title="縱軸：",
            command=lambda _v: on_change(),
        ).pack(side=tk.LEFT, padx=(0, 12))

        SegmentedToggle(
            row1,
            options=[("全盤", "full"), ("中央子午線", "cm")],
            variable=self.var_scope_mode,
            title="空間：",
            command=lambda _v: on_change(),
        ).pack(side=tk.LEFT, padx=(0, 12))

        SegmentedToggle(
            row1,
            options=[("全量加權", "weighted_all"), ("同調度門檻", "threshold")],
            variable=self.var_coh_mode,
            title="權重：",
            command=lambda _v: on_change(),
        ).pack(side=tk.LEFT)

        # Contextual Large-Scale Sub-bar (shown only when scale_focus == "large")
        if include_chart_and_scale:
            ctx_bar = tk.Frame(wrap, bg="#EFF6FF", padx=10, pady=4)
            tk.Label(
                ctx_bar,
                text="大尺度結構篩選：",
                bg="#EFF6FF",
                fg="#1E3A8A",
                font=("Segoe UI", 9, "bold"),
            ).pack(side=tk.LEFT, padx=(0, 6))
            PillCheckToggle(ctx_bar, "暗條 (Filament)", self.var_chk_fil, command=on_change, on_bg="#16A34A").pack(side=tk.LEFT, padx=3)
            PillCheckToggle(ctx_bar, "黑子 (Sunspot)", self.var_chk_spot, command=on_change, on_bg="#EA580C").pack(side=tk.LEFT, padx=3)
            PillCheckToggle(ctx_bar, "AR 譜斑 (Plage)", self.var_chk_ar, command=on_change, on_bg="#D97706").pack(side=tk.LEFT, padx=3)

            tk.Frame(ctx_bar, bg="#BFDBFE", width=1, height=20).pack(side=tk.LEFT, padx=10, fill=tk.Y)

            SegmentedToggle(
                ctx_bar,
                options=[("四分對照", "4panel"), ("四結構拆分", "4struct"), ("單區聚焦", "focus")],
                variable=self.var_large_compare,
                title="大尺度檢視：",
                active_bg="#1D4ED8",
                command=lambda _v: on_change(),
            ).pack(side=tk.LEFT)

            self._contextual_large_bars.append(ctx_bar)

        return wrap

    def _on_scale_focus_toggled(self, callback: Callable[[], None]) -> None:
        self._refresh_contextual_large_bars()
        callback()

    def _refresh_contextual_large_bars(self) -> None:
        show = self.var_scale_focus.get() == "large"
        for bar in self._contextual_large_bars:
            if show:
                if not bar.winfo_ismapped():
                    bar.pack(fill=tk.X)
            else:
                if bar.winfo_ismapped():
                    bar.pack_forget()

    def _selected_structures(self) -> Tuple[str, ...]:
        out: List[str] = []
        if self.var_chk_fil.get():
            out.append("filament")
        if self.var_chk_spot.get():
            out.append("sunspot")
        if self.var_chk_ar.get():
            out.append("active_region")
        return tuple(out)

    # =========================================================================
    # Tab 1: 長時間總覽 (Default Landing Tab — Google Drive 2014–2025 Weekly)
    # =========================================================================
    def _build_tab_overview(self, parent: ttk.Frame) -> None:
        # Row A: Time-binning & Solar-Cycle Subview Ribbon
        top_bar = tk.Frame(parent, bg=_BG_TOOLBAR, bd=1, relief=tk.SOLID, highlightbackground=_BORDER_SUBTLE, padx=8, pady=5)
        top_bar.pack(fill=tk.X, pady=(0, 5))

        SegmentedToggle(
            top_bar,
            options=[("每週 (weekly)", "weekly"), ("每月 (monthly)", "monthly"), ("每季 (quarterly)", "quarterly")],
            variable=self.var_ov_time_bin,
            title="時間分箱：",
            active_bg="#0F766E",
            command=lambda _v: self._load_overview_data(silent_if_empty=False),
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Combobox(
            top_bar,
            textvariable=self.var_ov_time_bin,
            values=("weekly", "monthly", "quarterly", "carrington", "yearly", "custom"),
            width=10,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(0, 10))

        SegmentedToggle(
            top_bar,
            options=[
                ("主視覺圖", "main"),
                ("時期演化熱圖", "epoch"),
                ("方向蝴蝶圖", "butterfly"),
                ("R(t) 時間序列", "timeseries"),
                ("中央子午線 (Hyp.B)", "cm_hypb"),
            ],
            variable=self.var_ov_subview,
            title="長期圖表：",
            active_bg="#1D4ED8",
            command=lambda _v: self._redraw_overview(),
        ).pack(side=tk.LEFT, padx=(0, 10))

        # Scale & Radius selectors for .npz
        tk.Label(top_bar, text="尺度:", bg=_BG_TOOLBAR, fg="#334155", font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.cmb_ov_scale = ttk.Combobox(
            top_bar, textvariable=self.var_ov_scale, values=("16", "22", "32", "45"), width=4, state="readonly"
        )
        self.cmb_ov_scale.pack(side=tk.LEFT, padx=(2, 8))
        self.cmb_ov_scale.bind("<<ComboboxSelected>>", lambda _e: self._load_overview_data(silent_if_empty=False))

        tk.Label(top_bar, text="半徑:", bg=_BG_TOOLBAR, fg="#334155", font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.cmb_ov_radius = ttk.Combobox(top_bar, values=("0.02R", "0.05R", "0.08R", "0.12R"), width=7, state="readonly")
        self.cmb_ov_radius.current(1)
        self.cmb_ov_radius.pack(side=tk.LEFT, padx=(2, 8))
        self.cmb_ov_radius.bind("<<ComboboxSelected>>", self._on_ov_radius_selected)

        ttk.Checkbutton(
            top_bar, text="排除閃焰", variable=self.var_ov_excl_flares,
            command=lambda: self._load_overview_data(silent_if_empty=False),
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(top_bar, text="重新載入 .npz", command=lambda: self._load_overview_data(silent_if_empty=False)).pack(side=tk.RIGHT, padx=2)
        ttk.Button(top_bar, text="匯出 PNG...", command=lambda: self._export_figure(self.fig_overview, "overview")).pack(side=tk.RIGHT, padx=2)

        # Row B: Shared 2-Choice Toggle Bar
        self._build_shared_toggle_bar(parent, on_change=self._on_overview_toggle_changed, include_chart_and_scale=True)

        # Status bar + Empty-state quick action bar
        st_row = tk.Frame(parent, bg="#F1F5F9", bd=1, relief=tk.SUNKEN)
        st_row.pack(fill=tk.X, pady=(0, 4))
        tk.Label(st_row, textvariable=self.var_ov_status, bg="#F1F5F9", fg="#0F172A", anchor=tk.W, padx=8, pady=3, font=("Segoe UI", 9)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(st_row, text="前往雲端擷取 (2014–2025 每週)", command=lambda: self.tab_bar.select("cloud")).pack(side=tk.RIGHT, padx=4, pady=2)
        ttk.Button(st_row, text="改看單幀本地 FITS", command=lambda: self.tab_bar.select("single")).pack(side=tk.RIGHT, padx=2, pady=2)

        # Canvas
        self.fig_overview = Figure(figsize=(12.4, 7.2), dpi=105)
        self.canvas_overview = FigureCanvasTkAgg(self.fig_overview, master=parent)
        self.canvas_overview.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tb = ttk.Frame(parent)
        tb.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas_overview, tb).update()

    def _on_ov_radius_selected(self, _e: tk.Event) -> None:
        idx = self.cmb_ov_radius.current()
        if idx >= 0:
            self.var_ov_radius_idx.set(idx)
            self._load_overview_data(silent_if_empty=False)

    def _on_overview_toggle_changed(self) -> None:
        # Coherence mode requires reloading from .npz; visual toggles redraw instantaneously
        if self._ov_meta.get("coherence_mode") != self.var_coh_mode.get():
            self._load_overview_data(silent_if_empty=True)
        else:
            self._redraw_overview()

    def _get_hist_dir(self) -> Tuple[str, str]:
        out_dir = self.var_local_output.get().strip() or pipe.DEFAULT_LOCAL_OUTPUT_DIR
        return os.path.join(out_dir, "frame_histograms"), os.path.join(out_dir, "frame_orientation_summary.csv")

    def _load_overview_data(self, silent_if_empty: bool = False) -> None:
        hist_dir, summary_csv = self._get_hist_dir()
        if not os.path.isdir(hist_dir):
            self._ov_rebin_full = None
            self._ov_rebin_cm = None
            self._draw_overview_empty_state(hist_dir)
            if not silent_if_empty:
                self.var_ov_status.set(f"尚未找到長期彙整快取：{hist_dir}（請先至「4. 雲端設定與紀錄」執行批次分析）。")
            return

        npz_files = sorted(f for f in os.listdir(hist_dir) if f.lower().endswith(".npz"))
        if not npz_files:
            self._ov_rebin_full = None
            self._ov_rebin_cm = None
            self._draw_overview_empty_state(hist_dir)
            if not silent_if_empty:
                self.var_ov_status.set(f"目錄內尚無 .npz 檔案：{hist_dir}")
            return

        try:
            with np.load(os.path.join(hist_dir, npz_files[0]), allow_pickle=False) as z0:
                avail_ps = [int(x) for x in z0["patch_sizes"].tolist()]
                near_radii = [float(x) for x in z0["near_radii"].tolist()]
                near_mode = str(z0["near_mode"].item()) if "near_mode" in z0.files else "r_sun"
                ar_method = str(z0["ar_method"].item()) if "ar_method" in z0.files else "hysteresis"

            self.cmb_ov_scale.configure(values=[str(p) for p in avail_ps])
            req_ps = int(self.var_ov_scale.get()) if self.var_ov_scale.get().isdigit() else avail_ps[0]
            prim_ps = req_ps if req_ps in avail_ps else (32 if 32 in avail_ps else avail_ps[0])
            self.var_ov_scale.set(str(prim_ps))

            unit = "R" if near_mode == "r_sun" else "Rs"
            r_labels = [f"{rv:g}{unit}" for rv in near_radii]
            self.cmb_ov_radius.configure(values=r_labels)
            r_idx = max(0, min(int(self.var_ov_radius_idx.get()), len(near_radii) - 1))
            self.var_ov_radius_idx.set(r_idx)
            self.cmb_ov_radius.current(r_idx)

            time_bin = self.var_ov_time_bin.get().strip() or "monthly"
            coh_mode = self.var_coh_mode.get().strip() or "weighted_all"
            excl_flares = bool(self.var_ov_excl_flares.get())

            self._ov_rebin_full = loh.load_and_rebin_frame_histograms(
                hist_dir=hist_dir,
                summary_csv=summary_csv,
                time_bin=time_bin,
                custom_step_days=float(self.var_ov_custom_days.get()),
                patch_size=prim_ps,
                scope="full",
                coherence_mode=coh_mode,
                near_radius_idx=r_idx,
                exclude_flares=excl_flares,
            )
            self._ov_rebin_cm = loh.load_and_rebin_frame_histograms(
                hist_dir=hist_dir,
                summary_csv=summary_csv,
                time_bin=time_bin,
                custom_step_days=float(self.var_ov_custom_days.get()),
                patch_size=prim_ps,
                scope="cm",
                coherence_mode=coh_mode,
                near_radius_idx=r_idx,
                exclude_flares=excl_flares,
            )
            self._ov_meta = {
                "avail_ps": avail_ps,
                "prim_ps": prim_ps,
                "near_radii": near_radii,
                "near_mode": near_mode,
                "r_idx": r_idx,
                "r_label": r_labels[r_idx],
                "time_bin": time_bin,
                "coherence_mode": coh_mode,
                "ar_method": ar_method,
            }
            epochs = self._ov_rebin_full["epochs"]
            span = f"{epochs[0]['label']} ~ {epochs[-1]['label']}" if epochs else "—"
            self.var_ov_status.set(
                f"已載入 {self._ov_rebin_full['n_frames_total']} 幀 ({len(epochs)} 個時期：{span}) | "
                f"time_bin={time_bin} | {prim_ps}px | r={r_labels[r_idx]} | AR={ar_method}"
            )
            self._redraw_overview()
        except Exception as exc:
            self.var_ov_status.set(f"載入長期資料失敗：{type(exc).__name__}: {exc}")

    def _draw_overview_empty_state(self, hist_dir: str) -> None:
        self.fig_overview.clear()
        ax = self.fig_overview.add_subplot(111)
        ax.set_axis_off()
        ax.text(
            0.5, 0.56,
            "長時間總覽（2014–2025 太陽週期每週 H-α 資料庫）\n\n"
            "目前尚未偵測到已彙整的 .npz 直方圖快取。\n"
            "請點擊上方「4. 雲端設定與紀錄」分頁，直接從 Google Drive（專題/原始檔_weekly）\n"
            "啟動批次分析；完成後即可在此即時切換 每週 / 每月 / 每季、\n"
            "風花圖 / 熱區圖、大尺度 / 小紋路 與 單張 0–180° / 雙張接縫 0–360°。",
            ha="center", va="center", fontsize=11.5, color="#334155",
            bbox=dict(boxstyle="round,pad=1.0", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2),
            transform=ax.transAxes,
        )
        ax.text(
            0.5, 0.24,
            f"監控目錄：{hist_dir}",
            ha="center", va="center", fontsize=9.0, color="#64748B", transform=ax.transAxes,
        )
        self.canvas_overview.draw_idle()

    def _combine_pooled_large_grid(self, pooled: Dict[str, Dict[str, Any]], structs: Tuple[str, ...]) -> Tuple[Dict[str, Any], str]:
        """Select or combine pooled structure grids according to contextual 暗條/黑子/AR toggles."""
        all_three = {"filament", "sunspot", "active_region"}
        if set(structs) == all_three or not structs:
            return pooled["large_selected"], "Large+Near (FIL+SPO+ACT)"
        if len(structs) == 1:
            key = structs[0]
            return pooled[key], loh.STRUCTURE_DISPLAY_NAMES[key]
        # Sum 2 selected structure histograms cleanly
        w_sum = sum(pooled[k]["w_hist_lat_az"] for k in structs)
        c_sum = sum(pooled[k]["c_hist_lat_az"] for k in structs)
        u_sum = sum(pooled[k]["n_unique_blocks"] for k in structs)
        ref = pooled[structs[0]]
        comb = loh.grid_from_accumulated_histograms(w_sum, c_sum, u_sum, ref["lat_edges"], ref["az_edges"])
        lbl = "+".join(s[:3].upper() for s in structs)
        return comb, f"Large+Near ({lbl})"

    def _redraw_overview(self) -> None:
        if self._ov_rebin_full is None or self._ov_rebin_cm is None:
            hist_dir, _ = self._get_hist_dir()
            self._draw_overview_empty_state(hist_dir)
            return

        scope = self.var_scope_mode.get()
        rb = self._ov_rebin_cm if scope == "cm" else self._ov_rebin_full
        pooled = rb["pooled"]
        epochs = rb["epochs"]
        epochs_cm = self._ov_rebin_cm["epochs"]

        subview = self.var_ov_subview.get()
        chart_type = self.var_chart_type.get()
        scale_focus = self.var_scale_focus.get()
        stitch_dual = self.var_stitch_mode.get() == "dual"
        axis_mode = self.var_orient_axis.get()
        cmap = self.var_heatmap_cmap.get()
        structs = self._selected_structures()
        large_cmp = self.var_large_compare.get()

        ps = self._ov_meta.get("prim_ps", 32)
        r_lbl = self._ov_meta.get("r_label", "0.05R")
        tbin = self._ov_meta.get("time_bin", "monthly")
        n_f = rb["n_frames_total"]
        scope_lbl = "CM Control" if scope == "cm" else "Full Disk"
        rng_lbl = "0–360° 雙張接縫" if stitch_dual else "0–180° 單張"
        meta_tag = f"(N={n_f} | {ps}px | r={r_lbl} | {scope_lbl} | {tbin})"

        grid_large, large_lbl = self._combine_pooled_large_grid(pooled, structs)

        if subview == "epoch":
            loh.plot_epoch_stratified_heatmaps(
                epochs, view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap,
                fig=self.fig_overview,
                title=f"Epoch-Stratified 2D Heatmaps ({rng_lbl}) {meta_tag}",
            )
        elif subview == "butterfly":
            loh.plot_orientation_butterfly_diagram(
                epochs, fig=self.fig_overview,
                title=f"Orientation Butterfly Diagram {meta_tag}",
            )
        elif subview == "timeseries":
            loh.plot_time_series_r_and_significance(
                self._ov_rebin_full["epochs"], epochs_cm=epochs_cm,
                fig=self.fig_overview,
                title=f"Solar-Cycle Concentration R(t) & Rayleigh Significance {meta_tag}",
            )
        elif subview == "cm_hypb":
            loh.plot_central_meridian_control(
                self._ov_rebin_full["pooled"]["small_scale"],
                self._ov_rebin_cm["pooled"]["small_scale"],
                self._ov_rebin_cm["pooled"]["large_selected"],
                view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap,
                fig=self.fig_overview,
                title=f"Central-Meridian Limb-Free Control — Hypothesis B ({rng_lbl}) {meta_tag}",
            )
        else:
            # Main view driven strictly by the 2-choice toggles: 風花圖|熱區圖 × 大尺度|小紋路
            if chart_type == "wind_rose":
                if scale_focus == "small":
                    loh.plot_single_zone_wind_rose(
                        pooled["small_scale"],
                        bar_color=loh.STRUCTURE_COLORS["small_scale"],
                        fig=self.fig_overview,
                        title=f"Small-Scale Quiet Sun Wind Rose {meta_tag}",
                    )
                elif large_cmp == "4struct":
                    loh.plot_wind_rose_4panel_structures(
                        pooled, by_latitude=False, fig=self.fig_overview,
                        title=f"4-Structure Wind Rose Breakdown {meta_tag}",
                    )
                elif large_cmp == "4panel":
                    loh.plot_wind_rose_subset_comparison(
                        pooled["all"], grid_large, pooled["small_scale"],
                        selected_label=large_lbl, fig=self.fig_overview,
                        title=f"Wind Rose Comparison: All vs {large_lbl} vs Small-Scale {meta_tag}",
                    )
                else:
                    loh.plot_single_zone_wind_rose(
                        grid_large,
                        bar_color=loh.STRUCTURE_COLORS["large_selected"],
                        fig=self.fig_overview,
                        title=f"{large_lbl} Wind Rose {meta_tag}",
                    )
            else:
                # 2D Heatmap (YlGnBu_r Yellow=High, Blue=Low)
                if scale_focus == "small":
                    loh.plot_single_zone_heatmap(
                        pooled["small_scale"],
                        view_mode=axis_mode,
                        stitch_dual=stitch_dual,
                        cmap=cmap,
                        bar_color=loh.STRUCTURE_COLORS["small_scale"],
                        fig=self.fig_overview,
                        title=f"Small-Scale Quiet Sun 2D Heatmap ({rng_lbl}) {meta_tag}",
                    )
                elif large_cmp == "4struct":
                    loh.plot_4structure_2d_heatmaps(
                        pooled,
                        view_mode=axis_mode,
                        stitch_dual=stitch_dual,
                        cmap=cmap,
                        fig=self.fig_overview,
                        title=f"4-Structure Breakdown 2D Heatmaps ({rng_lbl}) {meta_tag}",
                    )
                elif large_cmp == "4panel":
                    loh.plot_4panel_main_comparison(
                        pooled["all"], grid_large, pooled["small_scale"],
                        view_mode=axis_mode,
                        stitch_dual=stitch_dual,
                        cmap=cmap,
                        selected_label=large_lbl,
                        fig=self.fig_overview,
                        title=f"2D Latitude × Orientation 4-Panel Comparison ({rng_lbl}) {meta_tag}",
                    )
                else:
                    loh.plot_single_zone_heatmap(
                        grid_large,
                        view_mode=axis_mode,
                        stitch_dual=stitch_dual,
                        cmap=cmap,
                        bar_color=loh.STRUCTURE_COLORS["large_selected"],
                        fig=self.fig_overview,
                        title=f"{large_lbl} 2D Heatmap ({rng_lbl}) {meta_tag}",
                    )

        self.canvas_overview.draw_idle()

    # =========================================================================
    # Tab 2: 單幀分析 (Clean Top Ribbon + Live Near-Radius Slider, No Bottom-Left Radio List)
    # =========================================================================
    def _build_tab_single(self, parent: ttk.Frame) -> None:
        # Row A: File Loader & Near-Radius Slider Bar
        top = tk.Frame(parent, bg=_BG_TOOLBAR, bd=1, relief=tk.SOLID, highlightbackground=_BORDER_SUBTLE, padx=8, pady=5)
        top.pack(fill=tk.X, pady=(0, 5))

        f_row = tk.Frame(top, bg=_BG_TOOLBAR)
        f_row.pack(fill=tk.X, pady=(0, 4))
        tk.Label(f_row, text="單幀 FITS：", bg=_BG_TOOLBAR, fg="#334155", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Entry(f_row, textvariable=self.var_fits_path, width=42).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Button(f_row, text="載入 FITS...", command=self._on_browse_single_fits).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(f_row, textvariable=self.var_meta_info, bg=_BG_TOOLBAR, fg="#334155", font=("Segoe UI", 8)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(f_row, text="匯出 PNG...", command=lambda: self._export_figure(self.fig_single, "single")).pack(side=tk.RIGHT)

        r_row = tk.Frame(top, bg=_BG_TOOLBAR)
        r_row.pack(fill=tk.X)

        SegmentedToggle(
            r_row,
            options=[("16px", "16"), ("22px", "22"), ("32px", "32"), ("45px", "45")],
            variable=self.var_single_scale,
            title="Patch 尺度：",
            active_bg="#0F766E",
            command=lambda _v: self._schedule_single_redraw(),
        ).pack(side=tk.LEFT, padx=(0, 10))

        SegmentedToggle(
            r_row,
            options=[("R☉", "r_sun"), ("R_struct", "r_struct")],
            variable=self.var_near_mode,
            title="近區單位：",
            command=lambda _v: self._on_near_mode_changed(),
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(r_row, text="近區半徑：", bg=_BG_TOOLBAR, fg="#475569", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.slider_near = ttk.Scale(
            r_row, from_=0.01, to=0.20, variable=self.var_near_radius,
            orient=tk.HORIZONTAL, length=180, command=self._on_near_slider_moved,
        )
        self.slider_near.pack(side=tk.LEFT, padx=4)
        tk.Label(r_row, textvariable=self.var_near_label, bg=_BG_TOOLBAR, fg="#B91C1C", font=("Segoe UI", 9, "bold"), width=11).pack(side=tk.LEFT, padx=(0, 10))

        SegmentedToggle(
            r_row,
            options=[("球面 Geodesic", "geodesic"), ("平面 Pixel", "pixel")],
            variable=self.var_dist_metric,
            title="距離：",
            command=lambda _v: self._on_dist_metric_changed(),
        ).pack(side=tk.LEFT, padx=(0, 10))

        PillCheckToggle(
            r_row, "日盤結構疊圖 (Disk Overlay)", self.var_show_overlay,
            command=self._schedule_single_redraw, on_bg="#7C3AED",
        ).pack(side=tk.RIGHT)

        # Row B: Shared 2-Choice Toggle Bar
        self._build_shared_toggle_bar(parent, on_change=self._schedule_single_redraw, include_chart_and_scale=True)

        # Live stats bar
        ttk.Label(parent, textvariable=self.var_single_stats, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)).pack(fill=tk.X, pady=(0, 4))

        # Canvas
        self.fig_single = Figure(figsize=(12.4, 7.2), dpi=105)
        self.canvas_single = FigureCanvasTkAgg(self.fig_single, master=parent)
        self.canvas_single.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tb = ttk.Frame(parent)
        tb.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas_single, tb).update()
        self._draw_single_empty_state()

    def _draw_single_empty_state(self) -> None:
        self.fig_single.clear()
        ax = self.fig_single.add_subplot(111)
        ax.set_axis_off()
        ax.text(
            0.5, 0.52,
            "單幀互動分析（Single-Frame Live Explorer）\n\n"
            "請點擊左上角「載入 FITS...」選擇任一全日面 H-α FITS 影像。\n"
            "載入後可即時拖曳近區半徑滑桿，並透過上方 2 選 1 按鈕切換：\n"
            "風花圖 / 熱區圖、大尺度 / 小紋路、單張 0–180° / 雙張接縫 0–360° 與日盤結構疊圖。",
            ha="center", va="center", fontsize=11.0, color="#334155",
            bbox=dict(boxstyle="round,pad=0.9", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2),
            transform=ax.transAxes,
        )
        self.canvas_single.draw_idle()

    def _on_browse_single_fits(self) -> None:
        default_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
        if not os.path.isdir(default_dir):
            default_dir = _PROJECT_ROOT
        path = filedialog.askopenfilename(
            title="選擇太陽 H-α FITS 影像",
            initialdir=default_dir,
            filetypes=[("Solar FITS files", _FITS_EXTS), ("All files", "*.*")],
        )
        if path:
            self._load_fits_async(path, switch_to_single=False)

    def _load_fits_async(self, path: str, switch_to_single: bool = False) -> None:
        if self._loading_single:
            return
        self._loading_single = True
        self._fits_path = path
        self.var_fits_path.set(path)
        self.var_meta_info.set("載入與校正中 (North-up + CROTA2 + 多尺度結構張量)...")
        self.var_single_stats.set("正在計算大尺度結構偵測與 16/22/32/45px 結構張量...")
        if switch_to_single:
            self.tab_bar.select("single")
        metric = self.var_dist_metric.get()

        def _worker() -> None:
            try:
                frame = load_solar_fits(path, flip_north_up=True, derotate_crota2=True, use_sunpy=False)
                params = LargeScaleParams(limb_cutoff_r=0.92, include_plage=True, dist_metric=metric, kdtree_workers=-1)
                det = detect_large_scale_regions(
                    frame.raw_data, params=params, geometry=(frame.xc, frame.yc, frame.rsun_px), b0_deg=frame.b0_deg
                )
                _, blurred = pipe.compute_flattened_clahe_blur(frame.flat_data, det.usable_mask)
                tensors = aom.compute_patch_tensor_multiscale(
                    blurred, frame.xc, frame.yc, frame.rsun_px, frame.b0_deg, frame.l0_deg,
                    patch_sizes=(16, 22, 32, 45), disk_margin_ratio=0.92,
                )
                self._msg_queue.put(("single_loaded", frame, det, metric, tensors))
            except Exception as exc:
                self._msg_queue.put(("single_err", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_dist_metric_changed(self) -> None:
        if self._frame is None:
            return
        metric = self.var_dist_metric.get()
        if metric in self._det_cache:
            self._redraw_single()
            return
        self.var_single_stats.set(f"正在重新計算 '{metric}' 距離場...")

        def _worker() -> None:
            try:
                assert self._frame is not None
                f = self._frame
                params = LargeScaleParams(limb_cutoff_r=0.92, include_plage=True, dist_metric=metric, kdtree_workers=-1)
                det = detect_large_scale_regions(
                    f.raw_data, params=params, geometry=(f.xc, f.yc, f.rsun_px), b0_deg=f.b0_deg
                )
                self._msg_queue.put(("det_ready", metric, det))
            except Exception as exc:
                self._msg_queue.put(("single_err", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_near_mode_changed(self) -> None:
        if self.var_near_mode.get() == "r_sun":
            self.slider_near.configure(from_=0.01, to=0.20)
            self.var_near_radius.set(0.05)
        else:
            self.slider_near.configure(from_=0.5, to=4.0)
            self.var_near_radius.set(1.5)
        self._update_near_label()
        self._schedule_single_redraw()

    def _update_near_label(self) -> None:
        val = float(self.var_near_radius.get())
        if self.var_near_mode.get() == "r_sun":
            self.var_near_label.set(f"{val:.3f} R☉")
        else:
            self.var_near_label.set(f"{val:.2f} × R_eq")

    def _on_near_slider_moved(self, _val_str: str) -> None:
        self._update_near_label()
        self._schedule_single_redraw(delay_ms=40)

    def _schedule_single_redraw(self, delay_ms: int = 20) -> None:
        if self._single_redraw_after is not None:
            try:
                self.root.after_cancel(self._single_redraw_after)
            except Exception:
                pass
        self._single_redraw_after = self.root.after(delay_ms, self._redraw_single)

    def _build_single_grids_for_scale(
        self,
        ps: int,
        det: LargeScaleResult,
        near_r: float,
        near_mode: str,
        selected_structs: Tuple[str, ...],
        coh_mode: str,
        coh_min: float,
        cm_only: bool,
    ) -> Dict[str, Dict[str, Any]]:
        assert self._frame is not None
        td = self._tensors[ps]
        c_x, c_y, coh = td["cx"], td["cy"], td["coherence"]
        lat, lon, az, af = td["solar_lat"], td["solar_lon"], td["surface_azimuth_deg"], td["area_factor"]

        coh_valid, weights = aom.compute_patch_weights(coh, area_factor=af, coherence_mode=coh_mode, coherence_min=coh_min)
        r_norm = np.hypot(c_x - self._frame.xc, c_y - self._frame.yc) / max(self._frame.rsun_px, 1e-6)
        base = np.isfinite(lat) & np.isfinite(az) & coh_valid & (weights > 0.0)
        if cm_only:
            base &= (np.abs(lon) <= 30.0) & (r_norm <= 0.80)

        zones = classify_patches_by_zone(
            c_x, c_y, det, near_radius=near_r, near_mode=near_mode,
            selected_structures=selected_structs if selected_structs else ("filament",),
        )
        if not selected_structs:
            zones["large_selected"] = np.zeros_like(base, dtype=bool)
            zones["small_scale"] = zones["all_usable"].copy()

        def _mk(m: np.ndarray) -> Dict[str, Any]:
            sel = base & m
            return loh.build_2d_lat_orientation_grid(
                lat[sel], az[sel], weights[sel],
                cx=c_x[sel], cy=c_y[sel], coherence=coh[sel], block_size=float(ps),
            )

        return {
            "all": _mk(zones["all_usable"]),
            "large_selected": _mk(zones["large_selected"]),
            "small_scale": _mk(zones["small_scale"]),
            "filament": _mk(zones["filament"]),
            "sunspot": _mk(zones["sunspot"]),
            "active_region": _mk(zones["active_region"]),
        }

    def _render_disk_overlay(
        self, det: LargeScaleResult, near_r: float, near_mode: str, selected_structs: Tuple[str, ...]
    ) -> None:
        rel = det.relative
        valid = det.usable_mask & np.isfinite(rel)
        lo, hi = np.percentile(rel[valid], [0.5, 99.5]) if np.any(valid) else (0.5, 1.5)
        u8 = np.clip((np.nan_to_num(rel, nan=lo) - lo) * 255.0 / max(hi - lo, 1e-5), 0, 255).astype(np.uint8)
        rgb = np.stack([u8, u8, u8], axis=-1).astype(np.float32)

        d_fil = det.dist_fil_R if near_mode == "r_sun" else det.dist_fil_over_r_struct
        d_spot = det.dist_spot_R if near_mode == "r_sun" else det.dist_spot_over_r_struct
        d_ar = det.dist_ar_R if near_mode == "r_sun" else det.dist_ar_over_r_struct

        fil_near = det.usable_mask & (~det.fil_struct) & (d_fil <= near_r)
        spot_near = det.usable_mask & (~det.spot_struct) & (d_spot <= near_r)
        ar_near = det.usable_mask & (~det.ar_plage_struct) & (d_ar <= near_r)

        if "active_region" in selected_structs:
            rgb[ar_near] = rgb[ar_near] * 0.65 + np.array([253, 224, 71]) * 0.35
            rgb[det.ar_plage_struct] = rgb[det.ar_plage_struct] * 0.30 + np.array([217, 119, 6]) * 0.70
        if "filament" in selected_structs:
            rgb[fil_near] = rgb[fil_near] * 0.60 + np.array([0, 205, 255]) * 0.40
            rgb[det.fil_struct] = rgb[det.fil_struct] * 0.25 + np.array([0, 220, 90]) * 0.75
        if "sunspot" in selected_structs:
            rgb[spot_near] = rgb[spot_near] * 0.55 + np.array([255, 195, 40]) * 0.45
            rgb[det.spot_struct] = rgb[det.spot_struct] * 0.20 + np.array([255, 70, 70]) * 0.80

        rgb[~det.usable_mask] *= 0.35
        out = np.clip(rgb, 0, 255).astype(np.uint8)

        self.fig_single.clear()
        ax = self.fig_single.add_subplot(111)
        ax.imshow(out, origin="upper")
        cx, cy, rsun = det.geometry
        circ = mpatches.Circle((cx, cy), 0.92 * rsun, fill=False, edgecolor="#E2E8F0", lw=1.2)
        ax.add_patch(circ)
        if self.var_scope_mode.get() == "cm":
            cm_c = mpatches.Circle((cx, cy), 0.80 * rsun, fill=False, edgecolor="#38BDF8", ls="--", lw=1.3)
            ax.add_patch(cm_c)
        ax.set_axis_off()
        unit = "R☉" if near_mode == "r_sun" else "R_struct"
        ax.set_title(
            f"Disk Overlay — {os.path.basename(self._fits_path)} | Near = {near_r:.3g} {unit} ({det.dist_metric}, AR={det.ar_method})\n"
            f"Green=Filament | Red=Sunspot | Amber=AR Plage | Cyan/Yellow=Near Shells",
            fontsize=10.5, fontweight="bold",
        )
        self.fig_single.tight_layout(pad=0.6)

    def _redraw_single(self) -> None:
        self._single_redraw_after = None
        if self._frame is None or not self._tensors:
            self._draw_single_empty_state()
            return
        metric = self.var_dist_metric.get()
        det = self._det_cache.get(metric)
        if det is None:
            return

        near_r = float(self.var_near_radius.get())
        near_mode = self.var_near_mode.get()
        structs = self._selected_structures()
        coh_mode = self.var_coh_mode.get()
        coh_min = float(self.var_coh_min.get())
        cm_only = self.var_scope_mode.get() == "cm"
        axis_mode = self.var_orient_axis.get()
        stitch_dual = self.var_stitch_mode.get() == "dual"
        cmap = self.var_heatmap_cmap.get()
        chart_type = self.var_chart_type.get()
        scale_focus = self.var_scale_focus.get()
        large_cmp = self.var_large_compare.get()
        ps = int(self.var_single_scale.get())

        sel_lbl = "+".join(s[:3].upper() for s in structs) if structs else "NONE"
        unit = "R☉" if near_mode == "r_sun" else "R_s"
        scope_tag = "CM Control" if cm_only else "Full Disk"
        rng_lbl = "0–360° 雙張接縫" if stitch_dual else "0–180° 單張"

        if self.var_show_overlay.get():
            self._render_disk_overlay(det, near_r, near_mode, structs)
            self.var_single_stats.set(
                f"日盤疊圖 | Fil={det.fil_count} Spot={det.spot_count} AR={det.ar_plage_count} ({det.ar_method}) | "
                f"Near={near_r:.3g}{unit} ({metric}) | Flare={det.is_flare_frame}"
            )
            self.canvas_single.draw_idle()
            return

        grids = self._build_single_grids_for_scale(ps, det, near_r, near_mode, structs, coh_mode, coh_min, cm_only)
        st_l = grids["large_selected"]["overall_stats"]
        st_s = grids["small_scale"]["overall_stats"]
        sep = loh._axial_dist_deg(st_l["axial_mean_deg"], st_s["axial_mean_deg"])
        self.var_single_stats.set(
            f"{ps}px | {scope_tag} | Near={near_r:.3g}{unit} | "
            f"大尺度({sel_lbl}): R={st_l['resultant_R']:.2f}, μ={st_l['axial_mean_deg']:.1f}°, n={int(st_l['n_unique_blocks'])} | "
            f"小紋路: R={st_s['resultant_R']:.2f}, μ={st_s['axial_mean_deg']:.1f}°, n={int(st_s['n_unique_blocks'])} | Δθ={sep:.1f}°"
        )

        tag = f"({ps}px | {scope_tag} | r={near_r:.3g}{unit})"
        if chart_type == "wind_rose":
            if scale_focus == "small":
                loh.plot_single_zone_wind_rose(
                    grids["small_scale"], bar_color=loh.STRUCTURE_COLORS["small_scale"],
                    fig=self.fig_single, title=f"Small-Scale Quiet Sun Wind Rose {tag}",
                )
            elif large_cmp == "4struct":
                loh.plot_wind_rose_4panel_structures(
                    grids, by_latitude=False, fig=self.fig_single,
                    title=f"4-Structure Wind Roses {tag}",
                )
            elif large_cmp == "4panel":
                loh.plot_wind_rose_subset_comparison(
                    grids["all"], grids["large_selected"], grids["small_scale"],
                    selected_label=f"Large+Near ({sel_lbl})", fig=self.fig_single,
                    title=f"Wind Rose Subset Comparison {tag}",
                )
            else:
                loh.plot_single_zone_wind_rose(
                    grids["large_selected"], bar_color=loh.STRUCTURE_COLORS["large_selected"],
                    fig=self.fig_single, title=f"Large+Near ({sel_lbl}) Wind Rose {tag}",
                )
        else:
            if scale_focus == "small":
                loh.plot_single_zone_heatmap(
                    grids["small_scale"], view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap,
                    bar_color=loh.STRUCTURE_COLORS["small_scale"], fig=self.fig_single,
                    title=f"Small-Scale Quiet Sun 2D Heatmap ({rng_lbl}) {tag}",
                )
            elif large_cmp == "4struct":
                loh.plot_4structure_2d_heatmaps(
                    grids, view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap,
                    fig=self.fig_single, title=f"4-Structure Breakdown 2D Heatmaps ({rng_lbl}) {tag}",
                )
            elif large_cmp == "4panel":
                loh.plot_4panel_main_comparison(
                    grids["all"], grids["large_selected"], grids["small_scale"],
                    view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap,
                    selected_label=f"Large+Near ({sel_lbl})", fig=self.fig_single,
                    title=f"2D Latitude × Orientation 4-Panel Comparison ({rng_lbl}) {tag}",
                )
            else:
                loh.plot_single_zone_heatmap(
                    grids["large_selected"], view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap,
                    bar_color=loh.STRUCTURE_COLORS["large_selected"], fig=self.fig_single,
                    title=f"Large+Near ({sel_lbl}) 2D Heatmap ({rng_lbl}) {tag}",
                )

        self.canvas_single.draw_idle()

    # =========================================================================
    # Tab 3: 多尺度與半徑比較 (16/22/32/45px + Multi-Radius Sweep + Radial Decay)
    # =========================================================================
    def _build_tab_multiscale(self, parent: ttk.Frame) -> None:
        top = tk.Frame(parent, bg=_BG_TOOLBAR, bd=1, relief=tk.SOLID, highlightbackground=_BORDER_SUBTLE, padx=8, pady=5)
        top.pack(fill=tk.X, pady=(0, 5))

        SegmentedToggle(
            top,
            options=[("長期彙整 (.npz)", "batch"), ("目前單幀 FITS", "single")],
            variable=self.var_ms_source,
            title="資料來源：",
            active_bg="#0F766E",
            command=lambda _v: self._redraw_multiscale(),
        ).pack(side=tk.LEFT, padx=(0, 12))

        SegmentedToggle(
            top,
            options=[
                ("多尺度四面板 (16/22/32/45px)", "multiscale"),
                ("多半徑風花圖帶 (Radius Sweep)", "radius_sweep"),
                ("半徑敏感度衰減診斷", "radius_decay"),
            ],
            variable=self.var_ms_view,
            title="比較模式：",
            active_bg="#1D4ED8",
            command=lambda _v: self._redraw_multiscale(),
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Button(top, text="立即重繪", command=self._redraw_multiscale).pack(side=tk.RIGHT, padx=2)
        ttk.Button(top, text="匯出 PNG...", command=lambda: self._export_figure(self.fig_ms, "multiscale")).pack(side=tk.RIGHT, padx=2)

        # Shared heatmap / axis / scope controls
        self._build_shared_toggle_bar(parent, on_change=self._redraw_multiscale, include_chart_and_scale=False)

        ttk.Label(parent, textvariable=self.var_ms_status, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)).pack(fill=tk.X, pady=(0, 4))

        self.fig_ms = Figure(figsize=(12.4, 7.2), dpi=105)
        self.canvas_ms = FigureCanvasTkAgg(self.fig_ms, master=parent)
        self.canvas_ms.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tb = ttk.Frame(parent)
        tb.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas_ms, tb).update()

    def _draw_ms_empty(self, msg: str) -> None:
        self.fig_ms.clear()
        ax = self.fig_ms.add_subplot(111)
        ax.set_axis_off()
        ax.text(
            0.5, 0.5, msg, ha="center", va="center", fontsize=11.0, color="#334155",
            bbox=dict(boxstyle="round,pad=0.9", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
            transform=ax.transAxes,
        )
        self.canvas_ms.draw_idle()

    def _redraw_multiscale(self) -> None:
        src = self.var_ms_source.get()
        view = self.var_ms_view.get()
        axis_mode = self.var_orient_axis.get()
        stitch_dual = self.var_stitch_mode.get() == "dual"
        cmap = self.var_heatmap_cmap.get()
        scope = self.var_scope_mode.get()
        coh_mode = self.var_coh_mode.get()

        if src == "single":
            if self._frame is None or not self._tensors:
                self._draw_ms_empty("尚未載入單幀 FITS。\n請先於「2. 單幀分析」載入 FITS，或將資料來源切換為「長期彙整 (.npz)」。")
                return
            det = self._det_cache.get(self.var_dist_metric.get())
            if det is None:
                return
            near_r = float(self.var_near_radius.get())
            near_mode = self.var_near_mode.get()
            structs = self._selected_structures()
            coh_min = float(self.var_coh_min.get())
            cm_only = scope == "cm"
            unit = "R☉" if near_mode == "r_sun" else "R_s"
            ps_cur = int(self.var_single_scale.get())

            if view == "multiscale":
                gs_map, gl_map = {}, {}
                for s_ps in (16, 22, 32, 45):
                    g = self._build_single_grids_for_scale(s_ps, det, near_r, near_mode, structs, coh_mode, coh_min, cm_only)
                    gs_map[s_ps] = g["small_scale"]
                    gl_map[s_ps] = g["large_selected"]
                loh.plot_multiscale_4panel(
                    gs_map, gl_map, patch_sizes=(16, 22, 32, 45),
                    view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap, fig=self.fig_ms,
                    title=f"Single-Frame Multi-Scale Comparison (r={near_r:.3g}{unit})",
                )
            elif view == "radius_sweep":
                radii = (0.02, 0.05, 0.08, 0.12) if near_mode == "r_sun" else (0.5, 1.0, 2.0, 3.0)
                gl_list, gs_list, r_lbls = [], [], []
                for rv in radii:
                    g = self._build_single_grids_for_scale(ps_cur, det, rv, near_mode, structs, coh_mode, coh_min, cm_only)
                    gl_list.append(g["large_selected"])
                    gs_list.append(g["small_scale"])
                    r_lbls.append(f"{rv:g}{unit}")
                loh.plot_wind_rose_radius_sweep(
                    gl_list, gs_list, r_lbls, fig=self.fig_ms,
                    title=f"Single-Frame Multi-Radius Wind Rose Sweep ({ps_cur}px)",
                )
            else:
                radii = (0.02, 0.05, 0.08, 0.12) if near_mode == "r_sun" else (0.5, 1.0, 2.0, 3.0)
                td = self._tensors[ps_cur]
                coh_v, w = aom.compute_patch_weights(td["coherence"], area_factor=td["area_factor"], coherence_mode=coh_mode, coherence_min=coh_min)
                base = np.isfinite(td["solar_lat"]) & np.isfinite(td["surface_azimuth_deg"]) & coh_v & (w > 0.0)
                shells = classify_concentric_shells(td["cx"], td["cy"], det, shell_edges_r=radii, near_mode=near_mode, selected_structures=structs or ("filament",))
                az_e = loh.DEFAULT_AZ_EDGES
                far_m = base & shells.get("far_small_scale", np.zeros_like(base))
                far_h, _ = np.histogram(np.mod(td["surface_azimuth_deg"][far_m], 180.0), bins=az_e, weights=w[far_m])
                far_u = float(max(1, np.count_nonzero(far_m)))
                shell_rows, cum_rows = [], []
                for sk, sm in shells.items():
                    m = base & sm
                    sh_h, _ = np.histogram(np.mod(td["surface_azimuth_deg"][m], 180.0), bins=az_e, weights=w[m])
                    u_m = int(np.count_nonzero(m))
                    st = loh.compute_axial_summary_from_hist(sh_h, az_e, n_patches=u_m, n_unique_blocks=u_m)
                    cmp_s = loh.compare_histograms_axial(sh_h, float(u_m), far_h, far_u, az_e)
                    shell_rows.append({"shell_label": sk, "R_large_near": st["resultant_R"], "js_divergence": cmp_s["js_divergence"], "p_value": cmp_s["watson_p"]})
                for rv in radii:
                    g = self._build_single_grids_for_scale(ps_cur, det, rv, near_mode, structs, coh_mode, coh_min, cm_only)
                    wl = np.sum(g["large_selected"]["w_hist_lat_az"], axis=0)
                    ws = np.sum(g["small_scale"]["w_hist_lat_az"], axis=0)
                    cmp_c = loh.compare_histograms_axial(wl, float(np.sum(g["large_selected"]["n_unique_blocks"])), ws, float(np.sum(g["small_scale"]["n_unique_blocks"])), az_e)
                    cum_rows.append({"radius_label": f"{rv:g}{unit}", "R_large_near": g["large_selected"]["overall_stats"]["resultant_R"], "R_small": g["small_scale"]["overall_stats"]["resultant_R"], "js_divergence": cmp_c["js_divergence"]})
                loh.plot_radius_sensitivity_diagnostics(shell_rows, cum_rows, fig=self.fig_ms, title=f"Single-Frame Radial Decay Diagnostics ({ps_cur}px)")
            self.var_ms_status.set(f"單幀比較完成：{os.path.basename(self._fits_path)} | 模式={view}")
            self.canvas_ms.draw_idle()
            return

        # Batch (.npz) source
        hist_dir, summary_csv = self._get_hist_dir()
        if not os.path.isdir(hist_dir) or not any(f.lower().endswith(".npz") for f in os.listdir(hist_dir)):
            self._draw_ms_empty("尚未找到長期彙整 .npz 資料。\n請先於「4. 雲端設定與紀錄」執行批次分析，或切換至「目前單幀 FITS」。")
            return
        try:
            npz_files = sorted(os.path.join(hist_dir, f) for f in os.listdir(hist_dir) if f.lower().endswith(".npz"))
            with np.load(npz_files[0], allow_pickle=False) as z0:
                avail_ps = [int(x) for x in z0["patch_sizes"].tolist()]
                near_radii = [float(x) for x in z0["near_radii"].tolist()]
                near_mode = str(z0["near_mode"].item()) if "near_mode" in z0.files else "r_sun"
                shell_keys = [str(x) for x in z0["shell_keys"].tolist()] if "shell_keys" in z0.files else []
                az_edges = z0["az_edges"].astype(np.float64)
            unit = "R" if near_mode == "r_sun" else "Rs"
            r_labels = [f"{rv:g}{unit}" for rv in near_radii]
            prim_ps = int(self.var_ov_scale.get()) if self.var_ov_scale.get().isdigit() and int(self.var_ov_scale.get()) in avail_ps else avail_ps[0]
            r_idx = max(0, min(int(self.var_ov_radius_idx.get()), len(near_radii) - 1))
            excl_flares = bool(self.var_ov_excl_flares.get())

            if view == "multiscale":
                gs_map, gl_map = {}, {}
                n_used = 0
                for ps in avail_ps:
                    rb = loh.load_and_rebin_frame_histograms(
                        hist_dir=hist_dir, summary_csv=summary_csv, time_bin="yearly",
                        patch_size=ps, scope=scope, coherence_mode=coh_mode,
                        near_radius_idx=r_idx, exclude_flares=excl_flares,
                    )
                    gs_map[ps] = rb["pooled"]["small_scale"]
                    gl_map[ps] = rb["pooled"]["large_selected"]
                    n_used = rb["n_frames_total"]
                loh.plot_multiscale_4panel(
                    gs_map, gl_map, patch_sizes=avail_ps,
                    view_mode=axis_mode, stitch_dual=stitch_dual, cmap=cmap, fig=self.fig_ms,
                    title=f"Pooled Multi-Scale Comparison ({'/'.join(f'{p}px' for p in avail_ps)} | N={n_used} | r={r_labels[r_idx]})",
                )
            elif view == "radius_sweep":
                gl_list, gs_list = [], []
                n_used = 0
                for ri in range(len(near_radii)):
                    rb = loh.load_and_rebin_frame_histograms(
                        hist_dir=hist_dir, summary_csv=summary_csv, time_bin="yearly",
                        patch_size=prim_ps, scope=scope, coherence_mode=coh_mode,
                        near_radius_idx=ri, exclude_flares=excl_flares,
                    )
                    gl_list.append(rb["pooled"]["large_selected"])
                    gs_list.append(rb["pooled"]["small_scale"])
                    n_used = rb["n_frames_total"]
                loh.plot_wind_rose_radius_sweep(
                    gl_list, gs_list, r_labels, fig=self.fig_ms,
                    title=f"Pooled Multi-Radius Wind Rose Sweep ({prim_ps}px | N={n_used})",
                )
            else:
                # Radial decay diagnostics from .npz concentric shells + cumulative radii
                n_az = len(az_edges) - 1
                sh_w = {sk: np.zeros(n_az, dtype=np.float64) for sk in shell_keys}
                sh_u = {sk: 0 for sk in shell_keys}
                key_prefix = f"ps{int(prim_ps)}_{scope}_{coh_mode}"
                for p in npz_files:
                    with np.load(p, allow_pickle=False) as z:
                        if f"{key_prefix}_w" not in z.files:
                            continue
                        if excl_flares and "is_flare_frame" in z.files and int(z["is_flare_frame"]) == 1:
                            continue
                        cnames = [str(x) for x in z["cat_names"].tolist()]
                        cidx = {n: i for i, n in enumerate(cnames)}
                        w_all = z[f"{key_prefix}_w"]
                        u_all = z[f"{key_prefix}_u"]
                        for sk in shell_keys:
                            ci = cidx.get(f"shell::{sk}")
                            if ci is not None:
                                sh_w[sk] += np.sum(w_all[ci], axis=0)
                                sh_u[sk] += int(np.sum(u_all[ci]))
                far_w = sh_w.get("far_small_scale", np.zeros(n_az))
                far_u = float(sh_u.get("far_small_scale", 0))
                shell_rows = []
                for sk in shell_keys:
                    st = loh.compute_axial_summary_from_hist(sh_w[sk], az_edges, n_unique_blocks=sh_u[sk])
                    cmp_s = loh.compare_histograms_axial(sh_w[sk], float(sh_u[sk]), far_w, far_u, az_edges)
                    shell_rows.append({"shell_label": sk, "R_large_near": st["resultant_R"], "js_divergence": cmp_s["js_divergence"], "p_value": cmp_s["watson_p"]})
                cum_rows = []
                for ri in range(len(near_radii)):
                    rb = loh.load_and_rebin_frame_histograms(
                        hist_dir=hist_dir, summary_csv=summary_csv, time_bin="yearly",
                        patch_size=prim_ps, scope=scope, coherence_mode=coh_mode,
                        near_radius_idx=ri, exclude_flares=excl_flares,
                    )
                    gl = rb["pooled"]["large_selected"]
                    gs_d = rb["pooled"]["small_scale"]
                    cmp_c = loh.compare_histograms_axial(
                        np.sum(gl["w_hist_lat_az"], axis=0), float(np.sum(gl["n_unique_blocks"])),
                        np.sum(gs_d["w_hist_lat_az"], axis=0), float(np.sum(gs_d["n_unique_blocks"])),
                        az_edges,
                    )
                    cum_rows.append({"radius_label": r_labels[ri], "R_large_near": gl["overall_stats"]["resultant_R"], "R_small": gs_d["overall_stats"]["resultant_R"], "js_divergence": cmp_c["js_divergence"]})
                loh.plot_radius_sensitivity_diagnostics(shell_rows, cum_rows, fig=self.fig_ms, title=f"Pooled Radial Decay Diagnostics ({prim_ps}px | {near_mode})")

            self.var_ms_status.set(f"長期彙整比較完成：{len(npz_files)} 幀 | 模式={view}")
            self.canvas_ms.draw_idle()
        except Exception as exc:
            self.var_ms_status.set(f"比較繪圖失敗：{type(exc).__name__}: {exc}")

    # =========================================================================
    # Tab 4: 雲端設定與紀錄 (Google Drive Weekly Default, Non-Overlapping Layout)
    # =========================================================================
    def _build_tab_cloud(self, parent: ttk.Frame) -> None:
        # 1. Google Drive Account & Quick Cadence Presets
        acct = ttk.LabelFrame(parent, text="1. Google Drive 連線與雲端資料庫預設（2014–2025）", padding=6)
        acct.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(acct, textvariable=self.var_account).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Button(acct, text="每週資料庫預設 (專題/原始檔_weekly)", command=lambda: self._apply_preset("weekly")).pack(side=tk.LEFT, padx=4)
        ttk.Button(acct, text="每月資料庫 (專題/原始檔)", command=lambda: self._apply_preset("monthly")).pack(side=tk.LEFT, padx=4)
        ttk.Button(acct, text="連線 Google Drive", command=self._on_connect_drive).pack(side=tk.RIGHT, padx=4)
        ttk.Button(acct, text="切換帳號", command=self._on_switch_account).pack(side=tk.RIGHT, padx=4)

        # 2. Input Source & Folder Paths (clean 6-column grid — zero overlapping widgets)
        src_lf = ttk.LabelFrame(parent, text="2. 資料來源與輸出路徑", padding=6)
        src_lf.pack(fill=tk.X, pady=(0, 6))
        src_lf.columnconfigure(1, weight=1)
        src_lf.columnconfigure(4, weight=1)

        mode_row = ttk.Frame(src_lf)
        mode_row.grid(row=0, column=0, columnspan=6, sticky=tk.W, pady=(0, 5))
        ttk.Label(mode_row, text="來源模式：").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Radiobutton(mode_row, text="Google Drive 雲端資料夾（預設每週庫）", value="drive", variable=self.var_input_mode).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(mode_row, text="NSO GONG 線上擷取", value="gong", variable=self.var_input_mode).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(mode_row, text="本地 FITS 資料夾", value="local", variable=self.var_input_mode).pack(side=tk.LEFT, padx=6)

        ttk.Label(src_lf, text="Drive 來源：").grid(row=1, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(src_lf, textvariable=self.var_source_folder).grid(row=1, column=1, columnspan=2, sticky=tk.EW, padx=4, pady=2)
        ttk.Label(src_lf, text="Drive 輸出：").grid(row=1, column=3, sticky=tk.W, padx=(12, 4), pady=2)
        ttk.Entry(src_lf, textvariable=self.var_output_folder).grid(row=1, column=4, columnspan=2, sticky=tk.EW, padx=4, pady=2)

        ttk.Label(src_lf, text="本地 FITS 目錄：").grid(row=2, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Entry(src_lf, textvariable=self.var_local_dir).grid(row=2, column=1, sticky=tk.EW, padx=4, pady=2)
        ttk.Button(src_lf, text="瀏覽...", command=self._browse_local_fits_dir).grid(row=2, column=2, sticky=tk.W, padx=2, pady=2)

        ttk.Label(src_lf, text="本地輸出目錄：").grid(row=2, column=3, sticky=tk.W, padx=(12, 4), pady=2)
        ttk.Entry(src_lf, textvariable=self.var_local_output).grid(row=2, column=4, sticky=tk.EW, padx=4, pady=2)
        ttk.Button(src_lf, text="瀏覽...", command=self._browse_local_output_dir).grid(row=2, column=5, sticky=tk.W, padx=2, pady=2)

        gong_row = ttk.Frame(src_lf)
        gong_row.grid(row=3, column=0, columnspan=6, sticky=tk.W, pady=(4, 0))
        ttk.Label(gong_row, text="GONG 線上區間：").pack(side=tk.LEFT, padx=(4, 4))
        ttk.Entry(gong_row, textvariable=self.var_gong_start, width=19).pack(side=tk.LEFT, padx=2)
        ttk.Label(gong_row, text="~").pack(side=tk.LEFT, padx=2)
        ttk.Entry(gong_row, textvariable=self.var_gong_end, width=19).pack(side=tk.LEFT, padx=2)
        ttk.Combobox(gong_row, textvariable=self.var_gong_cadence, values=("weekly", "monthly"), width=8, state="readonly").pack(side=tk.LEFT, padx=6)
        ttk.Label(gong_row, text="步距(天):").pack(side=tk.LEFT)
        ttk.Spinbox(gong_row, textvariable=self.var_gong_step, from_=1, to=30, width=4).pack(side=tk.LEFT, padx=2)

        # 3. Analysis, AR Method & Time-Evolution Parameters
        param_lf = ttk.LabelFrame(parent, text="3. 分析參數、AR 偵測方式與時間分箱", padding=6)
        param_lf.pack(fill=tk.X, pady=(0, 6))

        p1 = ttk.Frame(param_lf)
        p1.pack(fill=tk.X, pady=2)
        ttk.Label(p1, text="Patch 尺度:").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Entry(p1, textvariable=self.var_b_patch_sizes, width=14).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(p1, text="近區半徑:").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Entry(p1, textvariable=self.var_b_near_radii, width=18).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(p1, text="單位:").pack(side=tk.LEFT)
        ttk.Combobox(p1, textvariable=self.var_b_near_mode, values=("r_sun", "r_struct"), width=8, state="readonly").pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(p1, text="距離:").pack(side=tk.LEFT)
        ttk.Combobox(p1, textvariable=self.var_b_dist_metric, values=("geodesic", "pixel"), width=9, state="readonly").pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(p1, text="AR 偵測:").pack(side=tk.LEFT)
        ttk.Combobox(p1, textvariable=self.var_b_ar_method, values=("hysteresis",), width=11, state="readonly").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Label(p1, text="(規則式亮斑；已預留 ML 擴充介面)", foreground="#64748B", font=("Segoe UI", 8)).pack(side=tk.LEFT)

        p2 = ttk.Frame(param_lf)
        p2.pack(fill=tk.X, pady=3)
        ttk.Label(p2, text="時間分箱:").pack(side=tk.LEFT)
        ttk.Combobox(
            p2, textvariable=self.var_b_time_bin,
            values=("weekly", "monthly", "quarterly", "carrington", "yearly", "custom"),
            width=10, state="readonly",
        ).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(p2, text="Custom 天數:").pack(side=tk.LEFT)
        ttk.Spinbox(p2, textvariable=self.var_b_time_step_days, from_=1, to=365, width=5).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Checkbutton(p2, text="暗條", variable=self.var_b_fil).pack(side=tk.LEFT, padx=3)
        ttk.Checkbutton(p2, text="黑子", variable=self.var_b_spot).pack(side=tk.LEFT, padx=3)
        ttk.Checkbutton(p2, text="AR 譜斑", variable=self.var_b_ar).pack(side=tk.LEFT, padx=3)
        ttk.Checkbutton(p2, text="排除閃焰幀", variable=self.var_b_excl_flares).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(p2, text="輸出動態 GIF", variable=self.var_make_gif).pack(side=tk.LEFT, padx=6)

        p3 = ttk.Frame(param_lf)
        p3.pack(fill=tk.X, pady=2)
        ttk.Label(p3, text="Workers:").pack(side=tk.LEFT)
        ttk.Spinbox(p3, textvariable=self.var_workers, from_=1, to=16, width=4).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(p3, text="Batch:").pack(side=tk.LEFT)
        ttk.Spinbox(p3, textvariable=self.var_batch_size, from_=1, to=64, width=4).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(p3, text="上限(0=全部):").pack(side=tk.LEFT)
        ttk.Spinbox(p3, textvariable=self.var_limit, from_=0, to=9999, width=6).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Checkbutton(p3, text="斷點續跑 (Resume)", variable=self.var_resume).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(p3, text="完成後上傳至 Drive", variable=self.var_upload).pack(side=tk.LEFT, padx=6)

        # 4. Run / Re-Bin / Stop Controls & Progress Bar
        ctrl_row = ttk.Frame(parent)
        ctrl_row.pack(fill=tk.X, pady=(0, 6))
        self.btn_b_run = ttk.Button(ctrl_row, text="開始雲端/批次分析 (Run)", command=self._on_run_batch)
        self.btn_b_run.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_b_rebin = ttk.Button(ctrl_row, text="僅重新分箱並產圖 (Re-Bin Only)", command=self._on_rebin_charts_only)
        self.btn_b_rebin.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_b_stop = ttk.Button(ctrl_row, text="停止 (Stop)", command=self._on_stop_batch, state=tk.DISABLED)
        self.btn_b_stop.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(ctrl_row, text="回到「長時間總覽」檢視圖表", command=self._jump_to_overview_reload).pack(side=tk.RIGHT)

        prog_row = ttk.Frame(parent)
        prog_row.pack(fill=tk.X, pady=(0, 6))
        self.progress_b = ttk.Progressbar(prog_row, mode="determinate")
        self.progress_b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        ttk.Label(prog_row, textvariable=self.var_b_counts, width=32).pack(side=tk.LEFT)
        ttk.Label(prog_row, textvariable=self.var_b_status, foreground="#1D4ED8").pack(side=tk.LEFT, padx=(8, 0))

        # 5. Scrollable Execution Log
        log_lf = ttk.LabelFrame(parent, text="4. 執行紀錄 (Log)", padding=4)
        log_lf.pack(fill=tk.BOTH, expand=True)
        self.txt_log = tk.Text(log_lf, state=tk.DISABLED, wrap=tk.WORD, font=("Consolas", 9), bg="#0F172A", fg="#E2E8F0")
        log_sb = ttk.Scrollbar(log_lf, orient=tk.VERTICAL, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_sb.set)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_sb.pack(side=tk.RIGHT, fill=tk.Y)

    # =========================================================================
    # Batch Runner & Drive Callbacks
    # =========================================================================
    def _apply_preset(self, kind: str) -> None:
        self.var_input_mode.set("drive")
        self.var_source_folder.set(pipe.CADENCE_PRESET_FOLDERS[kind])
        self._log(f"[PRESET] 套用 {kind} 預設 -> Drive 來源：{self.var_source_folder.get()}")

    def _browse_local_fits_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.var_local_dir.get() or _PROJECT_ROOT)
        if d:
            self.var_local_dir.set(d)
            self.var_input_mode.set("local")

    def _browse_local_output_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.var_local_output.get() or _PROJECT_ROOT)
        if d:
            self.var_local_output.set(d)

    def _on_connect_drive(self) -> None:
        try:
            self._drive_sync = RetrieverDriveSync()
            acct = self._drive_sync.connect()
            lbl = f"{acct.display_name} <{acct.email}>"
            self.var_account.set(f"已連線：{lbl}")
            self._log(f"[DRIVE] Connected: {lbl}")
        except Exception as exc:
            messagebox.showerror("Google Drive 連線錯誤", str(exc))

    def _on_switch_account(self) -> None:
        try:
            if self._drive_sync is None:
                self._drive_sync = RetrieverDriveSync()
            acct = self._drive_sync.switch_account()
            lbl = f"{acct.display_name} <{acct.email}>"
            self.var_account.set(f"已連線：{lbl}")
            self._log(f"[DRIVE] Switched account: {lbl}")
        except Exception as exc:
            messagebox.showerror("切換帳號錯誤", str(exc))

    def _log(self, text: str) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, text + "\n")
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _collect_batch_cfg(self, charts_only: bool) -> Dict[str, Any]:
        structs = []
        if self.var_b_fil.get():
            structs.append("filament")
        if self.var_b_spot.get():
            structs.append("sunspot")
        if self.var_b_ar.get():
            structs.append("active_region")
        mode = self.var_input_mode.get()
        return dict(
            source_folder=self.var_source_folder.get().strip() if mode == "drive" else "",
            fetch_gong=(mode == "gong"),
            start_time=self.var_gong_start.get().strip(),
            end_time=self.var_gong_end.get().strip(),
            gong_cadence=self.var_gong_cadence.get().strip(),
            step_days=int(self.var_gong_step.get()),
            local_dir=self.var_local_dir.get().strip() if mode == "local" else "",
            local_output_dir=self.var_local_output.get().strip() or pipe.DEFAULT_LOCAL_OUTPUT_DIR,
            patch_sizes=self.var_b_patch_sizes.get().strip() or "16,22,32,45",
            near_radii=self.var_b_near_radii.get().strip() or "0.02,0.05,0.08,0.12",
            near_mode=self.var_b_near_mode.get().strip(),
            dist_metric=self.var_b_dist_metric.get().strip(),
            ar_method=self.var_b_ar_method.get().strip() or "hysteresis",
            structures=structs or ["filament", "sunspot", "active_region"],
            coherence_mode=self.var_coh_mode.get().strip(),
            coherence_min=float(self.var_coh_min.get()),
            exclude_flares=bool(self.var_b_excl_flares.get()),
            time_bin=self.var_b_time_bin.get().strip() or "monthly",
            time_step_days=float(self.var_b_time_step_days.get()),
            cmap=self.var_heatmap_cmap.get(),
            stitch_dual=(self.var_stitch_mode.get() == "dual"),
            make_gif=bool(self.var_make_gif.get()),
            workers=int(self.var_workers.get()),
            batch_size=int(self.var_batch_size.get()),
            limit=int(self.var_limit.get()),
            resume=bool(self.var_resume.get()),
            upload_to_drive=bool(self.var_upload.get()),
            output_folder=self.var_output_folder.get().strip(),
            charts_only=charts_only,
        )

    def _launch_batch(self, charts_only: bool) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self.btn_b_run.configure(state=tk.DISABLED)
        self.btn_b_rebin.configure(state=tk.DISABLED)
        self.btn_b_stop.configure(state=tk.NORMAL)
        self.var_b_status.set("重新分箱產圖中..." if charts_only else "批次分析執行中...")

        cfg = self._collect_batch_cfg(charts_only=charts_only)

        def _worker() -> None:
            try:
                res = pipe.run_lat_orientation_pipeline(
                    **cfg,
                    stop_event=self._stop_event,
                    log_fn=lambda s: self._msg_queue.put(("log", s)),
                    progress_fn=lambda d, t, ok, er: self._msg_queue.put(("prog", d, t, ok, er)),
                )
                self._msg_queue.put(("batch_done", res))
            except Exception as exc:
                self._msg_queue.put(("batch_err", f"{type(exc).__name__}: {exc}"))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _on_run_batch(self) -> None:
        self._launch_batch(charts_only=False)

    def _on_rebin_charts_only(self) -> None:
        self._launch_batch(charts_only=True)

    def _on_stop_batch(self) -> None:
        self._stop_event.set()
        self.var_b_status.set("正在於當前批次完成後安全停止...")

    def _jump_to_overview_reload(self) -> None:
        self.var_ov_time_bin.set(self.var_b_time_bin.get())
        self.tab_bar.select("overview")
        self._load_overview_data(silent_if_empty=False)

    def _export_figure(self, fig: Figure, prefix: str) -> None:
        save_path = filedialog.asksaveasfilename(
            title="匯出目前檢視為 PNG",
            defaultextension=".png",
            initialfile=f"lat_orientation_{prefix}.png",
            filetypes=[("PNG Image", "*.png")],
            initialdir=self.var_local_output.get().strip() or pipe.DEFAULT_LOCAL_OUTPUT_DIR,
        )
        if save_path:
            fig.savefig(save_path, dpi=180, bbox_inches="tight")
            messagebox.showinfo("匯出成功", f"已儲存圖檔至：\n{save_path}")

    # =========================================================================
    # Thread-Safe Event Loop Polling
    # =========================================================================
    def _poll_queue(self) -> None:
        while not self._msg_queue.empty():
            item = self._msg_queue.get_nowait()
            kind = item[0]
            if kind == "single_loaded":
                _, frame, det, metric, tensors = item
                self._loading_single = False
                self._frame = frame
                self._det_cache = {metric: det}
                self._tensors = tensors
                rot = float(frame.meta.get("applied_rotation_deg", 0.0) or 0.0)
                obs = str(frame.meta.get("time_obs", "unknown"))
                site = str(frame.meta.get("site", ""))
                self.var_meta_info.set(
                    f"Obs: {obs} ({site}) | B0={frame.b0_deg:+.2f}° | Roll={rot:+.2f}° | R☉={frame.rsun_px:.1f}px | "
                    f"Fil={det.fil_count} Spot={det.spot_count} AR={det.ar_plage_count} | "
                    f"Flare={'YES' if det.is_flare_frame else 'No'}"
                )
                self._redraw_single()
            elif kind == "det_ready":
                _, metric, det = item
                self._det_cache[metric] = det
                self._redraw_single()
            elif kind == "single_err":
                self._loading_single = False
                self.var_meta_info.set(f"載入失敗：{item[1]}")
                messagebox.showerror("FITS 載入錯誤", item[1])
            elif kind == "log":
                self._log(item[1])
            elif kind == "prog":
                done, total, ok, err = item[1], item[2], item[3], item[4]
                self.progress_b.configure(maximum=max(1, total), value=done)
                self.var_b_counts.set(f"進度：{done} / {total} | 成功：{ok} | 錯誤：{err}")
            elif kind == "batch_done":
                self.btn_b_run.configure(state=tk.NORMAL)
                self.btn_b_rebin.configure(state=tk.NORMAL)
                self.btn_b_stop.configure(state=tk.DISABLED)
                res = item[1]
                self.var_b_status.set(
                    f"完成！耗時 {res['elapsed_sec']:.1f}s（成功={res['ok']}，略過={res['skipped']}，錯誤={res['errors']}）"
                )
                self.var_ov_time_bin.set(self.var_b_time_bin.get())
                self._load_overview_data(silent_if_empty=True)
            elif kind == "batch_err":
                self.btn_b_run.configure(state=tk.NORMAL)
                self.btn_b_rebin.configure(state=tk.NORMAL)
                self.btn_b_stop.configure(state=tk.DISABLED)
                self.var_b_status.set("發生錯誤。")
                self._log(f"[FATAL ERROR] {item[1]}")
                messagebox.showerror("批次管線錯誤", item[1])
        self.root.after(120, self._poll_queue)


def main() -> None:
    initial_fits = sys.argv[1] if len(sys.argv) > 1 else None
    root = tk.Tk()
    LatOrientationExplorerGUI(root, initial_fits=initial_fits)
    root.mainloop()


if __name__ == "__main__":
    main()
