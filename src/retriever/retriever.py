"""Main solar full-disk FITS retriever orchestrator and CLI.

Combines dual-track retrieval (SunPy Fido + NSO GONG direct HTTP archive),
time-accurate cache matching, atomic downloads, eclipse/cloud/sharpness quality
filtering, and scientific FITS loading into one cohesive interface.

Supports both:
- `fetch_best()`: pick the sharpest unobstructed full-disk FITS frame in a window
- `fetch_series()`: retrieve a quality-screened multi-FITS time series across
  any time range (including cross-midnight / multi-day windows)
- `get_processed_gray()`: backward-compatible `(gray_u8, meta_dict)` tuple with
  `raw_data`, `flat_data`, and `valid_mask` included in `meta_dict`.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, time, timedelta
import threading
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .archive_client import (
    CandidateFile,
    build_day_probe_order,
    download_candidate_atomic,
    iter_monthly_targets,
    iter_weekly_targets,
    list_nso_gong_remote_candidates,
    parse_datetime,
    parse_filename_metadata,
    query_via_sunpy_fido,
    read_fits_header_timestamp,
    scan_local_cache,
    select_candidates,
)
from .fits_loader import SolarFrame, load_solar_fits
from .quality_filter import QualityCriteria, QualityReport, evaluate_fits_file


_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
_DEFAULT_CACHE_DIR = os.path.join(_PROJECT_ROOT, "data", "fits_cache")


class SolarFitsRetriever:
    """Robust full-disk solar H-alpha FITS retriever replacing Class 1."""

    def __init__(
        self,
        start_time: str = "2024-05-10 12:00:00",
        end_time: str = "2024-05-10 12:15:00",
        instrument: str = "GONG",
        wavelength: float = 6562.8,
        download_dir: str = _DEFAULT_CACHE_DIR,
        site: Optional[str] = None,
        prefer_single_site: bool = False,
        offline_only: bool = False,
        prefer_fido: bool = False,
        strict_quality: bool = True,
        quality_criteria: Optional[QualityCriteria] = None,
    ):
        self.t_start = parse_datetime(start_time)
        self.t_end = parse_datetime(end_time)
        if self.t_end < self.t_start:
            raise ValueError(f"end_time ({self.t_end}) must be >= start_time ({self.t_start})")

        self.start_time = self.t_start.strftime("%Y-%m-%d %H:%M:%S")
        self.end_time = self.t_end.strftime("%Y-%m-%d %H:%M:%S")
        self.instrument = instrument.strip()
        self.wavelength = float(wavelength)
        self.download_dir = os.path.abspath(download_dir)
        os.makedirs(self.download_dir, exist_ok=True)

        self.site = site.strip().upper()[:1] if site else None
        self.prefer_single_site = bool(prefer_single_site)
        self.offline_only = bool(offline_only)
        self.prefer_fido = bool(prefer_fido)
        self.strict_quality = bool(strict_quality)
        self.quality_criteria = quality_criteria or QualityCriteria()

        self.best_frame: Optional[SolarFrame] = None
        self.best_fits_path: Optional[str] = None
        self.clarity_score: float = -1.0
        self.last_reports: List[QualityReport] = []
        self.selected_reports: List[QualityReport] = []

    def _is_gong(self) -> bool:
        return self.instrument.upper().replace("-", "_") in ("GONG", "NSO_GONG", "GONG_HALPHA")

    def resolve_candidates(
        self,
        max_candidates: Optional[int] = 5,
        cadence_seconds: Optional[float] = None,
        query_remote_even_if_cached: bool = False,
    ) -> List[str]:
        """Find & download candidate FITS paths in `[start_time, end_time]`."""
        cached = scan_local_cache(
            self.download_dir, self.t_start, self.t_end, site=self.site
        )
        cached_by_name = {c.filename.lower(): c for c in cached}

        if self.offline_only:
            selected = select_candidates(
                cached,
                max_candidates=max_candidates,
                cadence_seconds=cadence_seconds,
                prefer_single_site=self.prefer_single_site,
            )
            if not selected:
                raise FileNotFoundError(
                    f"No valid cached FITS found in {self.download_dir} between "
                    f"{self.start_time} and {self.end_time}."
                )
            return [c.local_path for c in selected if c.local_path]

        # Fast path: cache already has enough exact-window matches and caller didn't force remote sync
        if not query_remote_even_if_cached and cached and (
            max_candidates is not None and len(cached) >= max_candidates
        ):
            selected = select_candidates(
                cached,
                max_candidates=max_candidates,
                cadence_seconds=cadence_seconds,
                prefer_single_site=self.prefer_single_site,
            )
            print(f"[Retriever] Using {len(selected)} time-matched cached FITS file(s).")
            return [c.local_path for c in selected if c.local_path]

        # Track 1: Optional SunPy Fido search (mandatory for non-GONG instruments)
        if self.prefer_fido or not self._is_gong():
            try:
                print(f"[Retriever] Querying SunPy Fido for {self.instrument} ({self.wavelength} A)...")
                fido_paths = query_via_sunpy_fido(
                    self.t_start,
                    self.t_end,
                    instrument=self.instrument,
                    wavelength_aa=self.wavelength,
                    cache_dir=self.download_dir,
                    max_candidates=max_candidates,
                )
                if fido_paths:
                    fido_cands: List[CandidateFile] = []
                    for p in fido_paths:
                        ts, sc = parse_filename_metadata(p)
                        if ts is None:
                            ts, sc = read_fits_header_timestamp(p)
                        if ts is not None:
                            fido_cands.append(CandidateFile(ts, os.path.basename(p), sc, local_path=p))
                    selected = select_candidates(
                        fido_cands,
                        max_candidates=max_candidates,
                        cadence_seconds=cadence_seconds,
                        prefer_single_site=self.prefer_single_site,
                    )
                    if selected:
                        return [c.local_path for c in selected if c.local_path]
                if not self._is_gong():
                    raise RuntimeError(
                        f"SunPy Fido returned no files for instrument={self.instrument!r} "
                        f"in [{self.start_time}, {self.end_time}]."
                    )
            except Exception as exc:
                if not self._is_gong():
                    raise
                print(f"[Retriever] SunPy Fido unavailable ({exc}); switching to NSO GONG HTTP archive...")

        # Track 2: Direct NSO GONG HTTP archive (multi-day + site-aware + cache merge)
        try:
            remote_cands, exact_match = list_nso_gong_remote_candidates(
                self.t_start, self.t_end, site=self.site
            )
            if not exact_match:
                print(
                    f"[Retriever] No exact frames in [{self.start_time}, {self.end_time}]; "
                    f"selecting closest observation(s) on those date(s)."
                )
            merged: List[CandidateFile] = []
            seen_names = set()
            for rc in remote_cands:
                key = rc.filename.lower()
                seen_names.add(key)
                if key in cached_by_name:
                    cc = cached_by_name[key]
                    merged.append(
                        CandidateFile(
                            timestamp=rc.timestamp,
                            filename=rc.filename,
                            site_code=rc.site_code or cc.site_code,
                            local_path=cc.local_path,
                            remote_url=rc.remote_url,
                        )
                    )
                else:
                    merged.append(rc)

            if exact_match:
                for key, cc in cached_by_name.items():
                    if key not in seen_names:
                        merged.append(cc)

            if exact_match:
                selected = select_candidates(
                    merged,
                    max_candidates=max_candidates,
                    cadence_seconds=cadence_seconds,
                    prefer_single_site=self.prefer_single_site,
                )
            else:
                # Keep closest-to-midpoint order for nearest-frame fallback
                limit = max_candidates if (max_candidates and max_candidates > 0) else 5
                selected = merged[:limit]

            local_paths: List[str] = []
            for cand in selected:
                try:
                    path = download_candidate_atomic(cand, self.download_dir)
                    local_paths.append(path)
                except Exception as dl_err:
                    print(f"[Retriever] Skipping failed download {cand.filename}: {dl_err}")
            if local_paths:
                return local_paths
        except Exception as net_err:
            if cached:
                print(
                    f"[Retriever] Online query failed ({net_err}); "
                    f"falling back to {len(cached)} time-matched cached file(s)."
                )
                selected = select_candidates(
                    cached,
                    max_candidates=max_candidates,
                    cadence_seconds=cadence_seconds,
                    prefer_single_site=self.prefer_single_site,
                )
                return [c.local_path for c in selected if c.local_path]
            raise

        raise RuntimeError(
            f"Could not retrieve any FITS files for [{self.start_time}, {self.end_time}]."
        )

    def fetch_best(
        self,
        max_candidates: int = 5,
        use_sunpy: bool = False,
    ) -> Tuple[SolarFrame, QualityReport]:
        """Download/screen up to `max_candidates` and return `(best_frame, best_report)`."""
        paths = self.resolve_candidates(max_candidates=max_candidates)

        passed_pairs: List[Tuple[SolarFrame, QualityReport]] = []
        readable_pairs: List[Tuple[SolarFrame, QualityReport]] = []
        reports: List[QualityReport] = []

        for fpath in paths:
            frame, report = evaluate_fits_file(
                fpath, criteria=self.quality_criteria, use_sunpy=use_sunpy
            )
            reports.append(report)
            status = "PASS" if report.passed else f"REJECT ({report.reject_reason})"
            print(
                f"  [Screen] {report.filename} | site={report.site or '?'} | "
                f"clarity={report.clarity_score:.2f} | unif={report.quadrant_uniformity:.3f} | {status}"
            )
            if frame is not None:
                readable_pairs.append((frame, report))
                if report.passed:
                    passed_pairs.append((frame, report))

        self.last_reports = reports

        if passed_pairs:
            best_frame, best_report = max(passed_pairs, key=lambda pair: pair[1].clarity_score)
        elif not self.strict_quality and readable_pairs:
            # Safe fallback: only readable full-disk FITS, and always populates best_fits_path
            best_frame, best_report = max(
                readable_pairs,
                key=lambda pair: (pair[1].disk_coverage * pair[1].quadrant_uniformity),
            )
            print(
                f"[Retriever Warning] All {len(reports)} candidate(s) failed strict quality checks; "
                f"strict_quality=False selected least-degraded frame {best_report.filename}."
            )
        else:
            details = "\n".join(f"  - {r.filename}: {r.reject_reason}" for r in reports)
            raise ValueError(
                f"No FITS candidate passed full-disk quality screening in "
                f"[{self.start_time}, {self.end_time}]:\n{details}"
            )

        self.best_frame = best_frame
        self.best_fits_path = best_frame.fits_path
        self.clarity_score = best_report.clarity_score
        self.selected_reports = [best_report]
        best_frame.meta["clarity_score"] = best_report.clarity_score
        best_frame.meta["quality_report"] = asdict(best_report)

        print(
            f"[Retriever Selected] {best_report.filename} "
            f"(clarity={best_report.clarity_score:.2f}, R={best_frame.rsun_px:.1f}px, "
            f"B0={best_frame.b0_deg:+.2f} deg, scale={best_frame.cdelt1:.4f} arcsec/px)"
        )
        return best_frame, best_report

    def fetch_series(
        self,
        max_frames: Optional[int] = 30,
        cadence_seconds: Optional[float] = 60.0,
        query_remote: bool = True,
        use_sunpy: bool = False,
        keep_frames_in_memory: bool = True,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_passed_report: Optional[Callable[[QualityReport], None]] = None,
    ) -> List[Tuple[Optional[SolarFrame], QualityReport]]:
        """Retrieve a chronologically sorted, quality-screened FITS time series."""
        paths = self.resolve_candidates(
            max_candidates=max_frames,
            cadence_seconds=cadence_seconds,
            query_remote_even_if_cached=query_remote and not self.offline_only,
        )

        series: List[Tuple[Optional[SolarFrame], QualityReport]] = []
        reports: List[QualityReport] = []
        selected: List[QualityReport] = []

        for idx, fpath in enumerate(paths, 1):
            if cancel_check and cancel_check():
                break
            if progress_cb:
                progress_cb(idx - 1, len(paths), f"Screening {idx}/{len(paths)}: {os.path.basename(fpath)}")

            frame, report = evaluate_fits_file(
                fpath, criteria=self.quality_criteria, use_sunpy=use_sunpy
            )
            reports.append(report)
            if frame is not None and (report.passed or not self.strict_quality):
                frame.meta["quality_report"] = asdict(report)
                selected.append(report)
                if on_passed_report:
                    on_passed_report(report)
                series.append((frame if keep_frames_in_memory else None, report))
            else:
                print(f"  [Series Skip] {report.filename}: {report.reject_reason}")

        self.last_reports = reports
        selected.sort(key=lambda r: (r.time_obs, r.filename))
        self.selected_reports = selected
        series.sort(key=lambda pair: (pair[1].time_obs, pair[1].filename))
        return series

    def _index_drive_files(
        self,
        existing_drive_files: Optional[Set[str]],
    ) -> List[Tuple[datetime, str, str]]:
        """Pre-parse `(timestamp, site_upper, filename)` once for O(1)-overhead lookups."""
        if not existing_drive_files:
            return []
        indexed: List[Tuple[datetime, str, str]] = []
        for fname in sorted(existing_drive_files):
            ts, sc = parse_filename_metadata(fname)
            if ts is None:
                continue
            sc_up = sc.upper() if sc else ""
            if self.site and sc_up and sc_up != self.site.upper():
                continue
            indexed.append((ts, sc_up, fname))
        return indexed

    def _find_existing_drive_match(
        self,
        existing_drive_files: Optional[Set[str]],
        win_lo: datetime,
        win_hi: datetime,
        _indexed: Optional[List[Tuple[datetime, str, str]]] = None,
    ) -> Optional[str]:
        """Return a Drive filename whose parsed timestamp falls inside `[win_lo, win_hi]`."""
        entries = _indexed if _indexed is not None else self._index_drive_files(existing_drive_files)
        for ts, _, fname in entries:
            if win_lo <= ts <= win_hi:
                return fname
        return None

    def fetch_monthly(
        self,
        anchor_day: Optional[int] = None,
        candidates_per_month: int = 3,
        fallback_days: int = 3,
        keep_only_selected_downloads: bool = True,
        keep_frames_in_memory: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_passed_report: Optional[Callable[[QualityReport], None]] = None,
        existing_drive_files: Optional[Set[str]] = None,
        max_workers: int = 4,
    ) -> List[Tuple[Optional[SolarFrame], QualityReport]]:
        """Retrieve 1 sharpest quality-passed FITS per calendar month (e.g. 132 months for an 11-yr cycle).

        Instead of scanning every day across years, jumps directly to 1 target day
        per month and probes `+/- fallback_days` only when clouds/outages occur.
        Uses `max_workers` threads to overlap remote I/O while keeping identical
        per-month selection results and deterministic chronological output order.
        """
        targets = iter_monthly_targets(self.t_start, self.t_end, anchor_day=anchor_day)
        total_months = len(targets)
        drive_index = self._index_drive_files(existing_drive_files)
        lock = threading.Lock()
        completed = 0

        def _process_month(m_idx: int, target_dt: datetime):
            nonlocal completed
            if cancel_check and cancel_check():
                return m_idx, [], None, None
            ym_label = target_dt.strftime("%Y-%m")
            local_reports: List[QualityReport] = []
            best_pair: Optional[Tuple[SolarFrame, QualityReport]] = None

            # 1. Compute month bounds
            month_start = datetime(target_dt.year, target_dt.month, 1, 0, 0, 0)
            if target_dt.month == 12:
                month_end = datetime(target_dt.year + 1, 1, 1, 0, 0, 0) - timedelta(seconds=1)
            else:
                month_end = datetime(target_dt.year, target_dt.month + 1, 1, 0, 0, 0) - timedelta(seconds=1)

            win_lo = max(month_start, target_dt - timedelta(days=max(1, fallback_days)))
            win_hi = min(month_end, target_dt + timedelta(days=max(1, fallback_days), hours=12))

            # 0. Skip downloading if this month already exists on Google Drive
            drive_match = self._find_existing_drive_match(existing_drive_files, month_start, month_end, _indexed=drive_index)
            if drive_match is not None:
                print(f"[Monthly {ym_label}] Already on Drive: {drive_match} — skipping download.")
                with lock:
                    completed += 1
                    cur = completed
                if progress_cb:
                    progress_cb(cur, total_months, f"Month {cur}/{total_months} ({ym_label}): already on Drive (skipped)")
                return m_idx, local_reports, None, None

            cached_month = scan_local_cache(self.download_dir, win_lo, win_hi, site=self.site)
            if cached_month:
                cached_month.sort(key=lambda c: abs((c.timestamp - target_dt).total_seconds()))
                cached_passed: List[Tuple[SolarFrame, QualityReport]] = []
                for cc in cached_month[: max(1, candidates_per_month)]:
                    if not cc.local_path:
                        continue
                    frame, rep = evaluate_fits_file(cc.local_path, criteria=self.quality_criteria)
                    local_reports.append(rep)
                    if frame is not None and rep.passed:
                        cached_passed.append((frame, rep))
                if cached_passed:
                    best_pair = max(cached_passed, key=lambda p: p[1].clarity_score)
                    print(f"[Monthly {ym_label}] Reused cached {best_pair[1].filename} (clarity={best_pair[1].clarity_score:.2f})")

            # 2. Online day-by-day probe around target_dt if cache didn't satisfy this month
            if best_pair is None and not self.offline_only:
                if not self._is_gong():
                    raise RuntimeError("Monthly archive probing currently requires instrument='GONG'.")

                probe_dates = build_day_probe_order(target_dt, max_offset_days=fallback_days)
                for probe_day in probe_dates:
                    if cancel_check and cancel_check():
                        break
                    day_start = datetime.combine(probe_day, time(0, 0, 0))
                    day_end = datetime.combine(probe_day, time(23, 59, 59))
                    day_target = datetime.combine(probe_day, target_dt.time())

                    try:
                        day_cands, _ = list_nso_gong_remote_candidates(
                            day_start, day_end, site=self.site
                        )
                    except Exception as exc:
                        print(f"  [Monthly {ym_label}] {probe_day} unavailable ({exc}); trying fallback day...")
                        continue

                    day_cands.sort(key=lambda c: abs((c.timestamp - day_target).total_seconds()))
                    shortlist = day_cands[: max(1, candidates_per_month)]

                    day_passed: List[Tuple[SolarFrame, QualityReport]] = []
                    newly_downloaded: List[str] = []

                    for cand in shortlist:
                        if cancel_check and cancel_check():
                            break
                        dest = os.path.join(self.download_dir, cand.filename)
                        was_cached = os.path.isfile(dest)
                        try:
                            fpath = download_candidate_atomic(cand, self.download_dir)
                        except Exception as dl_err:
                            print(f"  [Monthly {ym_label}] Download failed {cand.filename}: {dl_err}")
                            continue
                        if not was_cached:
                            newly_downloaded.append(fpath)

                        frame, rep = evaluate_fits_file(fpath, criteria=self.quality_criteria)
                        local_reports.append(rep)
                        if frame is not None and rep.passed:
                            day_passed.append((frame, rep))

                    if day_passed:
                        best_pair = max(day_passed, key=lambda p: p[1].clarity_score)
                        winner_path = os.path.abspath(best_pair[0].fits_path)
                        if keep_only_selected_downloads:
                            for dl_path in newly_downloaded:
                                if os.path.abspath(dl_path) != winner_path and os.path.isfile(dl_path):
                                    try:
                                        os.remove(dl_path)
                                    except OSError:
                                        pass
                        print(
                            f"[Monthly {ym_label}] Selected {best_pair[1].filename} "
                            f"(clarity={best_pair[1].clarity_score:.2f})"
                        )
                        break
                    else:
                        if keep_only_selected_downloads:
                            for dl_path in newly_downloaded:
                                if os.path.isfile(dl_path):
                                    try:
                                        os.remove(dl_path)
                                    except OSError:
                                        pass

            win_frame = None
            win_rep = None
            if best_pair is not None:
                win_frame, win_rep = best_pair
                win_frame.meta["quality_report"] = asdict(win_rep)
                if on_passed_report:
                    on_passed_report(win_rep)
            else:
                print(f"[Monthly {ym_label}] WARNING: No valid full-disk FITS found for {ym_label}.")

            with lock:
                completed += 1
                cur = completed
            if progress_cb:
                status_txt = f"selected {win_rep.filename}" if win_rep else "no valid frame"
                progress_cb(cur, total_months, f"Month {cur}/{total_months} ({ym_label}): {status_txt}")
            return m_idx, local_reports, (win_frame if keep_frames_in_memory else None), win_rep

        items = []
        workers = max(1, int(max_workers or 1))
        if workers > 1 and total_months > 1 and not self.offline_only:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_process_month, i, t) for i, t in enumerate(targets, 1)]
                for fut in as_completed(futs):
                    items.append(fut.result())
        else:
            for i, t in enumerate(targets, 1):
                if cancel_check and cancel_check():
                    break
                items.append(_process_month(i, t))

        items.sort(key=lambda x: x[0])
        all_reports: List[QualityReport] = []
        selected_reports: List[QualityReport] = []
        monthly_results: List[Tuple[Optional[SolarFrame], QualityReport]] = []
        for _, reps, wf, wr in items:
            all_reports.extend(reps)
            if wr is not None:
                selected_reports.append(wr)
                monthly_results.append((wf, wr))

        self.last_reports = all_reports
        self.selected_reports = selected_reports
        if progress_cb:
            progress_cb(
                total_months,
                total_months,
                f"Monthly cycle complete: {len(selected_reports)}/{total_months} month(s) retrieved.",
            )
        return monthly_results

    def fetch_weekly(
        self,
        step_days: int = 7,
        candidates_per_week: int = 2,
        fallback_days: int = 2,
        stop_on_first_pass: bool = True,
        keep_only_selected_downloads: bool = True,
        keep_frames_in_memory: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_passed_report: Optional[Callable[[QualityReport], None]] = None,
        existing_drive_files: Optional[Set[str]] = None,
        max_workers: int = 4,
    ) -> List[Tuple[Optional[SolarFrame], QualityReport]]:
        """Retrieve 1 quality-passed FITS per week (default every 7 days).

        Uses `max_workers` threads to overlap remote I/O while keeping **identical**
        per-week selection results and deterministic chronological output order.
        """
        targets = iter_weekly_targets(self.t_start, self.t_end, step_days=step_days)
        total_weeks = len(targets)
        drive_index = self._index_drive_files(existing_drive_files)
        lock = threading.Lock()
        completed = 0

        def _process_week(w_idx: int, target_dt: datetime):
            nonlocal completed
            if cancel_check and cancel_check():
                return w_idx, [], None, None
            wk_label = target_dt.strftime("%Y-%m-%d")
            local_reports: List[QualityReport] = []
            best_pair: Optional[Tuple[SolarFrame, QualityReport]] = None

            # 1. Check Drive & local cache around target_dt
            half_win = max(1, min(fallback_days, max(1, step_days // 2)))
            win_lo = target_dt - timedelta(days=half_win)
            win_hi = target_dt + timedelta(days=half_win, hours=12)

            # 0. Skip downloading if this week already exists on Google Drive
            drive_match = self._find_existing_drive_match(existing_drive_files, win_lo, win_hi, _indexed=drive_index)
            if drive_match is not None:
                print(f"[Weekly {wk_label}] Already on Drive: {drive_match} — skipping download.")
                with lock:
                    completed += 1
                    cur = completed
                if progress_cb:
                    progress_cb(cur, total_weeks, f"Week {cur}/{total_weeks} ({wk_label}): already on Drive (skipped)")
                return w_idx, local_reports, None, None

            cached_week = scan_local_cache(self.download_dir, win_lo, win_hi, site=self.site)
            if cached_week:
                cached_week.sort(key=lambda c: abs((c.timestamp - target_dt).total_seconds()))
                cached_passed: List[Tuple[SolarFrame, QualityReport]] = []
                for cc in cached_week[: max(1, candidates_per_week)]:
                    if not cc.local_path:
                        continue
                    frame, rep = evaluate_fits_file(cc.local_path, criteria=self.quality_criteria)
                    local_reports.append(rep)
                    if frame is not None and rep.passed:
                        cached_passed.append((frame, rep))
                        if stop_on_first_pass:
                            break
                if cached_passed:
                    best_pair = max(cached_passed, key=lambda p: p[1].clarity_score)
                    print(f"[Weekly {wk_label}] Reused cached {best_pair[1].filename} (clarity={best_pair[1].clarity_score:.2f})")

            # 2. Online day-by-day probe around target_dt if cache didn't satisfy this week
            if best_pair is None and not self.offline_only:
                if not self._is_gong():
                    raise RuntimeError("Weekly archive probing currently requires instrument='GONG'.")

                probe_dates = build_day_probe_order(target_dt, max_offset_days=fallback_days)
                for probe_day in probe_dates:
                    if cancel_check and cancel_check():
                        break
                    day_start = datetime.combine(probe_day, time(0, 0, 0))
                    day_end = datetime.combine(probe_day, time(23, 59, 59))
                    day_target = datetime.combine(probe_day, target_dt.time())

                    try:
                        day_cands, _ = list_nso_gong_remote_candidates(
                            day_start, day_end, site=self.site
                        )
                    except Exception as exc:
                        print(f"  [Weekly {wk_label}] {probe_day} unavailable ({exc}); trying fallback day...")
                        continue

                    day_cands.sort(key=lambda c: abs((c.timestamp - day_target).total_seconds()))
                    shortlist = day_cands[: max(1, candidates_per_week)]

                    day_passed: List[Tuple[SolarFrame, QualityReport]] = []
                    newly_downloaded: List[str] = []

                    for cand in shortlist:
                        if cancel_check and cancel_check():
                            break
                        dest = os.path.join(self.download_dir, cand.filename)
                        was_cached = os.path.isfile(dest)
                        try:
                            fpath = download_candidate_atomic(cand, self.download_dir)
                        except Exception as dl_err:
                            print(f"  [Weekly {wk_label}] Download failed {cand.filename}: {dl_err}")
                            continue
                        if not was_cached:
                            newly_downloaded.append(fpath)

                        frame, rep = evaluate_fits_file(fpath, criteria=self.quality_criteria)
                        local_reports.append(rep)
                        if frame is not None and rep.passed:
                            day_passed.append((frame, rep))
                            if stop_on_first_pass:
                                break

                    if day_passed:
                        best_pair = max(day_passed, key=lambda p: p[1].clarity_score)
                        winner_path = os.path.abspath(best_pair[0].fits_path)
                        if keep_only_selected_downloads:
                            for dl_path in newly_downloaded:
                                if os.path.abspath(dl_path) != winner_path and os.path.isfile(dl_path):
                                    try:
                                        os.remove(dl_path)
                                    except OSError:
                                        pass
                        print(
                            f"[Weekly {wk_label}] Selected {best_pair[1].filename} "
                            f"(clarity={best_pair[1].clarity_score:.2f})"
                        )
                        break
                    else:
                        if keep_only_selected_downloads:
                            for dl_path in newly_downloaded:
                                if os.path.isfile(dl_path):
                                    try:
                                        os.remove(dl_path)
                                    except OSError:
                                        pass

            win_frame = None
            win_rep = None
            if best_pair is not None:
                win_frame, win_rep = best_pair
                win_frame.meta["quality_report"] = asdict(win_rep)
                if on_passed_report:
                    on_passed_report(win_rep)
            else:
                print(f"[Weekly {wk_label}] WARNING: No valid full-disk FITS found for {wk_label}.")

            with lock:
                completed += 1
                cur = completed
            if progress_cb:
                status_txt = f"selected {win_rep.filename}" if win_rep else "no valid frame"
                progress_cb(cur, total_weeks, f"Week {cur}/{total_weeks} ({wk_label}): {status_txt}")
            return w_idx, local_reports, (win_frame if keep_frames_in_memory else None), win_rep

        items = []
        workers = max(1, int(max_workers or 1))
        if workers > 1 and total_weeks > 1 and not self.offline_only:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_process_week, i, t) for i, t in enumerate(targets, 1)]
                for fut in as_completed(futs):
                    items.append(fut.result())
        else:
            for i, t in enumerate(targets, 1):
                if cancel_check and cancel_check():
                    break
                items.append(_process_week(i, t))

        items.sort(key=lambda x: x[0])
        all_reports: List[QualityReport] = []
        selected_reports: List[QualityReport] = []
        weekly_results: List[Tuple[Optional[SolarFrame], QualityReport]] = []
        for _, reps, wf, wr in items:
            all_reports.extend(reps)
            if wr is not None:
                selected_reports.append(wr)
                weekly_results.append((wf, wr))

        self.last_reports = all_reports
        self.selected_reports = selected_reports
        if progress_cb:
            progress_cb(
                total_weeks,
                total_weeks,
                f"Weekly cycle complete: {len(selected_reports)}/{total_weeks} week(s) retrieved.",
            )
        return weekly_results

    # ------------------------------------------------------------------
    # Drop-in Class 1 compatibility methods
    # ------------------------------------------------------------------
    def fetch_best_full_disk_image(self, max_candidates: int = 5) -> Any:
        frame, _ = self.fetch_best(max_candidates=max_candidates, use_sunpy=True)
        return frame.sunpy_map

    def get_processed_gray(self, max_candidates: int = 5) -> Tuple[Any, Dict[str, Any]]:
        """Return `(gray_u8, meta_dict)` compatible with Class 1, plus float arrays."""
        if self.best_frame is None:
            self.fetch_best(max_candidates=max_candidates)
        assert self.best_frame is not None
        meta = dict(self.best_frame.meta)
        meta["raw_data"] = self.best_frame.raw_data
        meta["flat_data"] = self.best_frame.flat_data
        meta["valid_mask"] = self.best_frame.valid_mask
        return self.best_frame.gray_u8, meta


def save_quality_reports_csv(reports: List[QualityReport], csv_path: str) -> str:
    """Write screening diagnostics for all inspected FITS candidates to CSV."""
    out = os.path.abspath(csv_path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fields = [
        "filename", "time_obs", "site", "passed", "clarity_score",
        "header_sharpness", "disk_coverage", "quadrant_uniformity",
        "sky_to_disk_ratio", "saturated_fraction", "eclipse_flag",
        "rsun_px", "image_shape", "reject_reason", "fits_path",
    ]
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in reports:
            row = asdict(r)
            row["image_shape"] = f"{r.image_shape[1]}x{r.image_shape[0]}"
            writer.writerow(row)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve and quality-screen full-disk solar H-alpha FITS files."
    )
    parser.add_argument("--start", default="2024-05-10 12:00:00", help="UTC start time")
    parser.add_argument("--end", default="2024-05-10 12:15:00", help="UTC end time")
    parser.add_argument(
        "--mode",
        choices=("best", "series", "monthly", "weekly", "gui"),
        default="best",
        help="'best' picks sharpest frame; 'series' fetches cadence series; "
             "'monthly' fetches 1 best frame per month; 'weekly' fetches 1 frame per week; 'gui' opens UI",
    )
    parser.add_argument("--instrument", default="GONG", help="Instrument name (default: GONG)")
    parser.add_argument("--wavelength", type=float, default=6562.8, help="Wavelength in Angstroms")
    parser.add_argument("--cache-dir", default=_DEFAULT_CACHE_DIR, help="Local FITS cache folder")
    parser.add_argument("--site", default=None, help="Optional GONG site filter (B/C/L/M/T/U)")
    parser.add_argument("--single-site", action="store_true", help="Lock time series to dominant site")
    parser.add_argument("--max-candidates", type=int, default=5, help="Max candidates/frames to fetch")
    parser.add_argument("--cadence", type=float, default=60.0, help="Min cadence in seconds (series mode)")
    parser.add_argument("--anchor-day", type=int, default=None, help="Target day of month 1..31 (monthly mode)")
    parser.add_argument("--candidates-per-month", type=int, default=3, help="Candidates tested per month (monthly mode)")
    parser.add_argument("--candidates-per-week", type=int, default=2, help="Candidates tested per week (weekly mode)")
    parser.add_argument("--step-days", type=int, default=7, help="Spacing in days between targets (weekly mode)")
    parser.add_argument("--no-stop-first-pass", action="store_true", help="Evaluate all weekly candidates instead of stopping at 1st pass")
    parser.add_argument("--fallback-days", type=int, default=3, help="Cloud fallback +/- days (monthly/weekly mode)")
    parser.add_argument("--offline", action="store_true", help="Only search local cache_dir")
    parser.add_argument("--prefer-fido", action="store_true", help="Try SunPy Fido before direct GONG HTTP")
    parser.add_argument("--report-csv", default=None, help="Optional path to export screening report CSV")
    parser.add_argument("--upload-gdrive", action="store_true", help="Upload selected FITS to Google Drive")
    parser.add_argument("--gdrive-folder", default="專題/原始檔", help="Google Drive target folder path or ID")
    parser.add_argument("--delete-local-after-upload", action="store_true",
                        help="Delete local FITS file after verified Google Drive upload")
    args = parser.parse_args(argv)

    if args.mode == "gui":
        apps_dir = os.path.join(_PROJECT_ROOT, "apps")
        if apps_dir not in sys.path:
            sys.path.insert(0, apps_dir)
        from retriever_gui import run_gui
        run_gui(default_cache_dir=args.cache_dir)
        return

    drive_sync = None
    drive_folder_id = None
    if args.upload_gdrive:
        from .gdrive_sync import RetrieverDriveSync
        drive_sync = RetrieverDriveSync()
        acct = drive_sync.connect()
        print(f"[Google Drive] Connected as {acct.display_name} <{acct.email}>")
        drive_folder_id = drive_sync.resolve_target_folder(args.gdrive_folder)

    def _upload_hook(rep: QualityReport) -> None:
        if drive_sync is not None and drive_folder_id is not None and os.path.isfile(rep.fits_path):
            drive_sync.upload_files(
                [rep.fits_path],
                remote_folder=drive_folder_id,
                delete_local_after_upload=args.delete_local_after_upload,
            )

    retriever = SolarFitsRetriever(
        start_time=args.start,
        end_time=args.end,
        instrument=args.instrument,
        wavelength=args.wavelength,
        download_dir=args.cache_dir,
        site=args.site,
        prefer_single_site=args.single_site,
        offline_only=args.offline,
        prefer_fido=args.prefer_fido,
    )

    if args.mode == "best":
        frame, report = retriever.fetch_best(max_candidates=args.max_candidates)
        _upload_hook(report)
        print(f"\nBest FITS: {frame.fits_path}")
        print(f"  Time (UTC) : {frame.meta['time_obs']}  (Site: {report.site or 'N/A'})")
        print(f"  Disk Center: ({frame.xc:.2f}, {frame.yc:.2f}) px, R = {frame.rsun_px:.2f} px")
        print(f"  Scale      : {frame.cdelt1:.5f} arcsec/px ({frame.s0_km_per_px:.2f} km/px)")
        print(f"  Angles     : B0 = {frame.b0_deg:+.3f} deg, L0 = {frame.l0_deg:.3f} deg")
    elif args.mode == "monthly":
        monthly = retriever.fetch_monthly(
            anchor_day=args.anchor_day,
            candidates_per_month=args.candidates_per_month,
            fallback_days=args.fallback_days,
            keep_frames_in_memory=False,
            on_passed_report=_upload_hook if args.upload_gdrive else None,
        )
        print(f"\nRetrieved {len(monthly)} monthly FITS frame(s):")
        for idx, (_, rep) in enumerate(monthly, 1):
            print(f"  {idx:3d}. {rep.time_obs} | {rep.filename} | site={rep.site or '-'} | clarity={rep.clarity_score:.2f}")
    elif args.mode == "weekly":
        weekly = retriever.fetch_weekly(
            step_days=args.step_days,
            candidates_per_week=args.candidates_per_week,
            fallback_days=args.fallback_days,
            stop_on_first_pass=not args.no_stop_first_pass,
            keep_frames_in_memory=False,
            on_passed_report=_upload_hook if args.upload_gdrive else None,
        )
        print(f"\nRetrieved {len(weekly)} weekly FITS frame(s):")
        for idx, (_, rep) in enumerate(weekly, 1):
            print(f"  {idx:3d}. {rep.time_obs} | {rep.filename} | site={rep.site or '-'} | clarity={rep.clarity_score:.2f}")
    else:
        series = retriever.fetch_series(
            max_frames=args.max_candidates,
            cadence_seconds=args.cadence,
            keep_frames_in_memory=False,
            on_passed_report=_upload_hook if args.upload_gdrive else None,
        )
        print(f"\nRetrieved {len(series)} quality-screened FITS frame(s):")
        for idx, (_, rep) in enumerate(series, 1):
            print(
                f"  {idx:2d}. {rep.time_obs} | {rep.filename} | "
                f"clarity={rep.clarity_score:.2f}"
            )

    if args.report_csv and retriever.last_reports:
        saved = save_quality_reports_csv(retriever.last_reports, args.report_csv)
        print(f"Quality report CSV saved to: {saved}")
        if drive_sync is not None and drive_folder_id is not None:
            drive_sync.upload_files([saved], remote_folder=drive_folder_id)


if __name__ == "__main__":
    main()
