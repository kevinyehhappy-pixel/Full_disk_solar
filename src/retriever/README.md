# `retriever` — Full-Disk Solar FITS Retriever & Quality Screener

Standalone FITS retrieval and pre-screening package located outside `【Process】` and `【Analyze】`. Uses the same dual-track retrieval approach as Class 1 (**SunPy Fido** + direct **NSO GONG Hα archive**), while fixing the retrieval, caching, quality-filtering, normalization, and FITS header bugs.

## Module Layout

- `archive_client.py` — Time-accurate cache scanner, multi-day NSO GONG archive scraper, instrument-aware SunPy Fido wrapper, site/cadence subsampler, and atomic `.part` downloader.
- `quality_filter.py` — Full-disk geometry check, `ECLIPSE=1` rejection, 4-quadrant cloud/haze asymmetry check, sky-scatter ratio, saturation check, and inner-disk (`r < 0.88R`) despiked percentile Laplacian sharpness scoring.
- `fits_loader.py` — Unit-aware WCS & GONG header parser (`SOLAR-R`/`RADIUS` → `cdelt1/2`, `SOLAR-B0` → `b0_deg`, `SOLAR-L0` → `l0_deg`), local-median `NaN` repair, radial limb-darkening flattening (`flat_data`), robust percentile `uint8` conversion (`gray_u8`), and exact `1 / cos(rho)` spherical area helper.
- `gdrive_sync.py` — Google Drive OAuth 2.0 wrapper around `drive/gdrive_uploader.py` showing the signed-in Google account email, account switching, folder path/URL/ID resolution, resumable upload, and optional local file cleanup.
- `retriever.py` — `SolarFitsRetriever` (`fetch_best`, `fetch_series`, `fetch_monthly` for 132-month solar cycles, and Class-1-compatible `get_processed_gray`) + CLI.
- `retriever_gui.py` — Tkinter GUI supporting **Best Frame**, **Time Series**, **Monthly Cycle (132-month preset)**, **Google Drive account & sync**, quality report export, and launching passed frames in `canny_timeseries_gui.py`.

## Usage

### CLI
```powershell
# Pick the sharpest full-disk FITS frame in a UTC window
.venv\Scripts\python.exe -m retriever --start "2024-05-10 12:00:00" --end "2024-05-10 12:15:00" --mode best

# Fetch a quality-screened time series (e.g. 1-minute cadence, single GONG site)
.venv\Scripts\python.exe -m retriever --start "2024-05-10 12:00:00" --end "2024-05-10 12:10:00" --mode series --cadence 60 --single-site --report-csv fits_cache\quality_report.csv

# Fetch an 11-year (132-month) solar cycle (1 sharpest frame/month) and upload to Google Drive
.venv\Scripts\python.exe -m retriever --start "2014-01-15 12:00:00" --end "2024-12-15 12:00:00" --mode monthly --upload-gdrive --gdrive-folder "專題/原始檔" --report-csv fits_cache\solar_cycle_report.csv

# Launch the graphical retriever & screener UI
.venv\Scripts\python.exe -m retriever --mode gui
```

### Python API
```python
from retriever import SolarFitsRetriever

ret = SolarFitsRetriever(
    start_time="2024-05-10 12:00:00",
    end_time="2024-05-10 12:15:00",
    prefer_single_site=True,
)
frame, report = ret.fetch_best(max_candidates=5)

# Physical float32 data, limb-darkening flattened data, and display uint8:
raw_f32 = frame.raw_data
flat_rel = frame.flat_data      # quiet Sun ~= 1.0 (unbiased across latitudes)
gray_u8 = frame.gray_u8         # flare-safe percentile uint8

# Drop-in replacement for Class 1:
gray, meta = ret.get_processed_gray()
```
