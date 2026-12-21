"""Standalone full-disk solar FITS retrieval, quality screening, and loading package."""

from .archive_client import (
    CandidateFile,
    GONG_SITE_NAMES,
    VALID_FITS_EXTENSIONS,
    build_day_probe_order,
    download_candidate_atomic,
    is_valid_fits_filename,
    iter_monthly_targets,
    list_nso_gong_remote_candidates,
    scan_local_cache,
    select_candidates,
    verify_fits_integrity,
)
from .fits_loader import (
    R_SUN_KM_IAU,
    SolarFrame,
    load_solar_fits,
    normalize_to_uint8_robust,
    parse_header_geometry,
    remove_limb_darkening_radial,
    repair_bad_pixels,
)
from .gdrive_sync import (
    DriveAccountInfo,
    RetrieverDriveSync,
)
from .quality_filter import (
    QualityCriteria,
    QualityReport,
    compute_inner_disk_clarity,
    evaluate_fits_file,
    evaluate_frame_quality,
)
from .retriever import (
    SolarFitsRetriever,
    save_quality_reports_csv,
)

__all__ = [
    "CandidateFile",
    "DriveAccountInfo",
    "GONG_SITE_NAMES",
    "VALID_FITS_EXTENSIONS",
    "R_SUN_KM_IAU",
    "RetrieverDriveSync",
    "SolarFrame",
    "QualityCriteria",
    "QualityReport",
    "SolarFitsRetriever",
    "build_day_probe_order",
    "download_candidate_atomic",
    "is_valid_fits_filename",
    "iter_monthly_targets",
    "list_nso_gong_remote_candidates",
    "scan_local_cache",
    "select_candidates",
    "verify_fits_integrity",
    "load_solar_fits",
    "normalize_to_uint8_robust",
    "parse_header_geometry",
    "remove_limb_darkening_radial",
    "repair_bad_pixels",
    "compute_inner_disk_clarity",
    "evaluate_fits_file",
    "evaluate_frame_quality",
    "save_quality_reports_csv",
]
