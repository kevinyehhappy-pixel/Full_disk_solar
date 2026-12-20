"""Archive search, time-accurate local cache scanning, and atomic FITS downloading.

Fixes over Class 1 (`class1_ingestor.py`):
1. Strict FITS extension check (`.fits`, `.fit`, `.fts`, `.fits.fz`, `.fits.gz`) so
   sidecar files like `*_ranges.json` or `.part` downloads are never matched.
2. Cache lookup filters by the exact `[start_time, end_time]` UTC timestamp
   (not just the `YYYYMMDD` date prefix) and sorts chronologically.
3. Multi-day / cross-midnight NSO GONG archive queries iterate across every UTC
   calendar date in `[start_time, end_time]`.
4. Respects the requested `instrument` in SunPy Fido instead of hardcoding GONG,
   and only uses the GONG HTTP fallback when `instrument` is GONG.
5. Atomic downloads with HTTP timeout to a `.part` temporary file + FITS header
   verification before `os.replace`, preventing corrupt cached files.
6. Supports GONG observatory site filtering (`B`, `C`, `L`, `M`, `T`, `U`),
   single-site consistency for time series, and even cadence sampling across
   long windows instead of blindly taking the first N files.
"""

from __future__ import annotations

import os
import re
import shutil
import urllib.request
import calendar
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Iterable, List, Optional, Sequence, Tuple

from astropy.io import fits
import astropy.units as u


VALID_FITS_EXTENSIONS = (".fits.fz", ".fits.gz", ".fits", ".fit", ".fts")

# NSO GONG 6-station network codes appearing in `<YYYYMMDDHHMMSS><Site>h.fits.fz`
GONG_SITE_NAMES = {
    "B": "Big Bear",
    "C": "Cerro Tololo",
    "L": "Learmonth",
    "M": "Mauna Loa",
    "T": "Teide",
    "U": "Udaipur",
}

_FILENAME_TS_SITE_RE = re.compile(r"^(\d{14})([A-Za-z])?h\.fits(?:\.fz|\.gz)?$", re.IGNORECASE)
_GENERIC_TS_RE = re.compile(r"(\d{4})(\d{2})(\d{2})[_T-]?(\d{2})(\d{2})(\d{2})")


@dataclass(frozen=True)
class CandidateFile:
    """Metadata for a local or remote FITS candidate prior to full loading."""
    timestamp: datetime
    filename: str
    site_code: str = ""
    local_path: Optional[str] = None
    remote_url: Optional[str] = None

    @property
    def site_name(self) -> str:
        return GONG_SITE_NAMES.get(self.site_code.upper(), self.site_code or "Unknown")


def is_valid_fits_filename(path_or_name: str) -> bool:
    """Return True only for real FITS extensions (rejects .json, .png, .part)."""
    lower = os.path.basename(path_or_name).lower()
    if lower.endswith(".part") or lower.endswith(".tmp"):
        return False
    return lower.endswith(VALID_FITS_EXTENSIONS)


def parse_datetime(value: str | datetime) -> datetime:
    """Parse flexible UTC datetime strings ('YYYY-MM-DD HH:MM:SS' or ISO-8601)."""
    if isinstance(value, datetime):
        return value
    text = value.strip().rstrip("Z")
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y%m%d%H%M%S",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported datetime format: {value!r}")


def parse_filename_metadata(filename: str) -> Tuple[Optional[datetime], str]:
    """Extract (timestamp, site_code) from a GONG or generic timestamped filename."""
    base = os.path.basename(filename)
    m = _FILENAME_TS_SITE_RE.match(base)
    if m:
        try:
            ts = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
            site = (m.group(2) or "").upper()
            return ts, site
        except ValueError:
            pass

    m2 = _GENERIC_TS_RE.search(base)
    if m2:
        try:
            parts = [int(v) for v in m2.groups()]
            return datetime(*parts), ""
        except ValueError:
            pass

    return None, ""


def read_fits_header_timestamp(path: str) -> Tuple[Optional[datetime], str]:
    """Fallback: read DATE-OBS and SITENAME directly from FITS headers."""
    try:
        with fits.open(path) as hdus:
            for hdu in hdus:
                hdr = hdu.header
                date_obs = hdr.get("DATE-OBS")
                if date_obs:
                    text = str(date_obs).strip()
                    time_obs = hdr.get("TIME-OBS")
                    if "T" not in text and " " not in text and time_obs:
                        text = f"{text}T{str(time_obs).strip()}"
                    site = str(hdr.get("SITENAME", hdr.get("SITE", ""))).strip()[:1].upper()
                    return parse_datetime(text), site
    except Exception:
        pass
    return None, ""


def verify_fits_integrity(path: str) -> bool:
    """Verify a downloaded FITS file is non-empty and contains a readable 2D image HDU."""
    if not os.path.isfile(path) or os.path.getsize(path) <= 0:
        return False
    try:
        with fits.open(path) as hdus:
            for hdu in hdus:
                data = getattr(hdu, "data", None)
                if data is not None and getattr(data, "ndim", 0) == 2:
                    return True
    except Exception:
        return False
    return False


def scan_local_cache(
    cache_dir: str,
    start_time: datetime,
    end_time: datetime,
    site: Optional[str] = None,
) -> List[CandidateFile]:
    """Scan local cache strictly for valid FITS files within [start_time, end_time]."""
    if not os.path.isdir(cache_dir):
        return []

    wanted_site = site.strip().upper()[:1] if site else None
    matches: List[CandidateFile] = []

    for entry in sorted(os.listdir(cache_dir)):
        if not is_valid_fits_filename(entry):
            continue
        full_path = os.path.join(cache_dir, entry)
        if not os.path.isfile(full_path):
            continue

        ts, site_code = parse_filename_metadata(entry)
        if ts is None:
            ts, site_code = read_fits_header_timestamp(full_path)
        if ts is None:
            continue

        if not (start_time <= ts <= end_time):
            continue
        if wanted_site and site_code and site_code.upper() != wanted_site:
            continue

        matches.append(
            CandidateFile(
                timestamp=ts,
                filename=entry,
                site_code=site_code,
                local_path=full_path,
            )
        )

    matches.sort(key=lambda c: (c.timestamp, c.filename.lower()))
    return matches


def _iter_dates(start_dt: datetime, end_dt: datetime) -> Iterable[date]:
    cur = start_dt.date()
    last = end_dt.date()
    while cur <= last:
        yield cur
        cur += timedelta(days=1)


def iter_monthly_targets(
    start_dt: datetime,
    end_dt: datetime,
    anchor_day: Optional[int] = None,
) -> List[datetime]:
    """Generate one target UTC datetime per calendar month between `start_dt` and `end_dt`.

    Example: `2014-01-15 12:00` .. `2024-12-15 12:00` -> 132 monthly anchor timestamps.
    Clamps `anchor_day` safely to each month's length (e.g. Feb 28/29).
    """
    day_pref = anchor_day if (anchor_day and 1 <= anchor_day <= 31) else start_dt.day
    year, month = start_dt.year, start_dt.month
    end_ym = (end_dt.year, end_dt.month)

    targets: List[datetime] = []
    while (year, month) <= end_ym:
        max_day = calendar.monthrange(year, month)[1]
        d = min(day_pref, max_day)
        target = datetime(year, month, d, start_dt.hour, start_dt.minute, start_dt.second)
        if target < start_dt and (year, month) == (start_dt.year, start_dt.month):
            target = start_dt
        elif target > end_dt and (year, month) == end_ym:
            target = end_dt
        targets.append(target)

        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return targets


def iter_weekly_targets(
    start_dt: datetime,
    end_dt: datetime,
    step_days: int = 7,
) -> List[datetime]:
    """Generate one target UTC datetime every `step_days` (default 7 = weekly) between `start_dt` and `end_dt`."""
    step = timedelta(days=max(1, int(step_days)))
    targets: List[datetime] = []
    cur = start_dt
    while cur <= end_dt:
        targets.append(cur)
        cur = cur + step
    return targets


def build_day_probe_order(target_dt: datetime, max_offset_days: int = 3) -> List[date]:
    """Return `[target_date, +1d, -1d, +2d, -2d, ...]` constrained to the same month first,
    then allowing cross-month fallback only if same-month days are exhausted."""
    base = target_dt.date()
    same_month: List[date] = [base]
    spillover: List[date] = []
    for delta in range(1, max(0, max_offset_days) + 1):
        for sign in (+1, -1):
            cand = base + timedelta(days=sign * delta)
            if cand.month == base.month and cand.year == base.year:
                same_month.append(cand)
            else:
                spillover.append(cand)
    return same_month + spillover



def list_nso_gong_remote_candidates(
    start_time: datetime,
    end_time: datetime,
    site: Optional[str] = None,
    timeout: float = 20.0,
) -> Tuple[List[CandidateFile], bool]:
    """Query NSO GONG H-alpha archive across all UTC dates in [start_time, end_time].

    Returns `(candidates, exact_window_matched)`. If no frame falls inside the
    exact window, returns the nearest frames from the queried day(s) with
    `exact_window_matched = False`.
    """
    wanted_site = site.strip().upper()[:1] if site else None
    all_day_items: List[CandidateFile] = []

    for day in _iter_dates(start_time, end_time):
        ym = day.strftime("%Y%m")
        ymd = day.strftime("%Y%m%d")
        dir_url = f"https://gong2.nso.edu/HA/haf/{ym}/{ymd}/"
        req = urllib.request.Request(dir_url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
        except Exception as exc:
            # Continue checking other days if multi-day, else re-raise on empty
            if start_time.date() == end_time.date():
                raise RuntimeError(f"Failed to query NSO GONG directory {dir_url}: {exc}") from exc
            continue

        links = re.findall(r'href=[\'"]([^\'"]+h\.fits(?:\.fz|\.gz)?)[\'"]', html, flags=re.IGNORECASE)
        for fname in links:
            fname_clean = os.path.basename(fname)
            if not is_valid_fits_filename(fname_clean):
                continue
            ts, site_code = parse_filename_metadata(fname_clean)
            if ts is None:
                continue
            if wanted_site and site_code and site_code != wanted_site:
                continue
            all_day_items.append(
                CandidateFile(
                    timestamp=ts,
                    filename=fname_clean,
                    site_code=site_code,
                    remote_url=dir_url + fname_clean,
                )
            )

    if not all_day_items:
        raise RuntimeError(
            f"No NSO GONG H-alpha FITS files found between {start_time} and {end_time}"
            + (f" for site {wanted_site!r}." if wanted_site else ".")
        )

    in_window = [c for c in all_day_items if start_time <= c.timestamp <= end_time]
    if in_window:
        in_window.sort(key=lambda c: (c.timestamp, c.filename.lower()))
        return in_window, True

    # Fallback: sort by closeness to midpoint of requested window
    midpoint = start_time + (end_time - start_time) / 2
    all_day_items.sort(key=lambda c: (abs((c.timestamp - midpoint).total_seconds()), c.filename.lower()))
    return all_day_items, False


def select_candidates(
    candidates: Sequence[CandidateFile],
    max_candidates: Optional[int] = 5,
    cadence_seconds: Optional[float] = None,
    prefer_single_site: bool = False,
) -> List[CandidateFile]:
    """Subsample candidates evenly or by cadence, optionally locking to dominant site."""
    items = list(candidates)
    if not items:
        return []

    if prefer_single_site:
        sites = [c.site_code for c in items if c.site_code]
        if sites:
            dominant_site = Counter(sites).most_common(1)[0][0]
            items = [c for c in items if c.site_code == dominant_site]

    items.sort(key=lambda c: (c.timestamp, c.filename.lower()))

    if cadence_seconds is not None and cadence_seconds > 0:
        spaced: List[CandidateFile] = []
        last_ts: Optional[datetime] = None
        for c in items:
            if last_ts is None or (c.timestamp - last_ts).total_seconds() >= cadence_seconds - 0.5:
                spaced.append(c)
                last_ts = c.timestamp
        items = spaced

    if max_candidates is not None and max_candidates > 0 and len(items) > max_candidates:
        if max_candidates == 1:
            items = [items[len(items) // 2]]
        else:
            # Evenly sample across the entire window rather than taking [:max_candidates]
            indices = [
                round(i * (len(items) - 1) / (max_candidates - 1))
                for i in range(max_candidates)
            ]
            seen = set()
            sampled = []
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    sampled.append(items[idx])
            items = sampled

    return items


def download_candidate_atomic(
    candidate: CandidateFile,
    cache_dir: str,
    timeout: float = 30.0,
    verify: bool = True,
) -> str:
    """Download a remote FITS candidate atomically via `.part` temp file + validation."""
    os.makedirs(cache_dir, exist_ok=True)
    target_path = candidate.local_path or os.path.join(cache_dir, candidate.filename)

    if os.path.isfile(target_path):
        if not verify or verify_fits_integrity(target_path):
            return target_path
        # Corrupt file left over from an earlier interrupted run: remove and re-fetch
        try:
            os.remove(target_path)
        except OSError:
            pass

    if not candidate.remote_url:
        raise FileNotFoundError(f"Candidate has neither valid local file nor remote URL: {candidate}")

    part_path = f"{target_path}.part.{os.getpid()}"
    req = urllib.request.Request(candidate.remote_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part_path, "wb") as out_fh:
            shutil.copyfileobj(resp, out_fh, length=64 * 1024)

        if verify and not verify_fits_integrity(part_path):
            raise IOError(f"Downloaded file failed FITS integrity check: {candidate.filename}")

        os.replace(part_path, target_path)
        return target_path
    except Exception:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        raise


def query_via_sunpy_fido(
    start_time: datetime,
    end_time: datetime,
    instrument: str,
    wavelength_aa: float,
    cache_dir: str,
    max_candidates: Optional[int] = 5,
) -> List[str]:
    """Query and fetch FITS via SunPy Fido while actually respecting `instrument`."""
    from sunpy.net import Fido, attrs as a

    inst_clean = instrument.strip()
    inst_key = inst_clean.lower().replace("-", "_")
    if inst_key in ("nso_gong", "gong"):
        inst_attr = a.Instrument.gong
    elif hasattr(a.Instrument, inst_key):
        inst_attr = getattr(a.Instrument, inst_key)
    else:
        inst_attr = a.Instrument(inst_clean)

    query = Fido.search(
        a.Time(start_time.strftime("%Y-%m-%d %H:%M:%S"), end_time.strftime("%Y-%m-%d %H:%M:%S")),
        inst_attr,
        a.Wavelength(wavelength_aa * u.AA),
    )
    if len(query) == 0 or getattr(query, "file_num", 0) <= 0:
        return []

    table = query[0]
    if max_candidates is not None and max_candidates > 0 and len(table) > max_candidates:
        if max_candidates == 1:
            table = table[len(table) // 2 : len(table) // 2 + 1]
        else:
            idxs = sorted({
                round(i * (len(table) - 1) / (max_candidates - 1))
                for i in range(max_candidates)
            })
            table = table[idxs]

    os.makedirs(cache_dir, exist_ok=True)
    fetched = Fido.fetch(table, path=os.path.join(cache_dir, "{file}"))
    valid_paths = [
        str(p) for p in fetched
        if is_valid_fits_filename(str(p)) and verify_fits_integrity(str(p))
    ]
    return sorted(valid_paths)
