"""Google Drive integration for `retriever`, wrapping `drive/gdrive_uploader.py`.

Features:
- Connects via existing `drive/credentials.json` and `drive/token.json` OAuth flow.
- Queries the signed-in Google account (`displayName` & `emailAddress`) so users
  always see whose Google Drive is active.
- Supports switching accounts (clears `token.json` and re-authenticates).
- Accepts either a slash-separated Drive folder path (e.g. `專題/原始檔`) or a
  Google Drive folder URL / Folder ID.
- Uploads only selected quality-passed FITS (and optional CSV reports) with
  duplicate skipping, resumable chunks, progress callbacks, and optional local
  cleanup after verified upload.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set


_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
_DRIVE_DIR = os.path.join(_SRC_DIR, "drive")
if _DRIVE_DIR not in sys.path:
    sys.path.insert(0, _DRIVE_DIR)

from gdrive_uploader import GOOGLE_PACKAGES_AVAILABLE, GoogleDriveUploader, resolve_smart_path


_DRIVE_URL_RE = re.compile(r"/folders/([A-Za-z0-9_-]{15,})")
_RAW_FOLDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{25,}$")


@dataclass
class DriveAccountInfo:
    email: str
    display_name: str
    token_path: str
    credentials_path: str


class RetrieverDriveSync:
    """Manages Google Drive authentication, account inspection, and FITS uploads."""

    def __init__(
        self,
        credentials_path: Optional[str] = None,
        token_path: Optional[str] = None,
    ):
        self.credentials_path = resolve_smart_path(
            credentials_path or "credentials.json", prefer_drive_dir=True
        )
        self.token_path = resolve_smart_path(
            token_path or "token.json", prefer_drive_dir=True
        )
        self._uploader: Optional[GoogleDriveUploader] = None
        self.account: Optional[DriveAccountInfo] = None

    @staticmethod
    def packages_available() -> bool:
        return bool(GOOGLE_PACKAGES_AVAILABLE)

    def has_saved_token(self) -> bool:
        return os.path.isfile(self.token_path)

    def has_credentials_file(self) -> bool:
        return os.path.isfile(self.credentials_path) or os.path.isfile(
            os.path.join(_PROJECT_ROOT, "credentials.json")
        )

    def connect(self) -> DriveAccountInfo:
        """Authenticate (reusing token.json or launching browser login) & fetch user email."""
        self._uploader = GoogleDriveUploader(
            credentials_path=self.credentials_path,
            token_path=self.token_path,
        )
        email = "unknown"
        display_name = "Google User"
        try:
            about = (
                self._uploader.service.about()
                .get(fields="user(displayName,emailAddress)")
                .execute()
            )
            user = about.get("user", {})
            email = user.get("emailAddress", email)
            display_name = user.get("displayName", display_name)
        except Exception:
            pass

        self.account = DriveAccountInfo(
            email=email,
            display_name=display_name,
            token_path=self._uploader.token_path,
            credentials_path=self._uploader.credentials_path,
        )
        return self.account

    def switch_account(self) -> DriveAccountInfo:
        """Delete saved token.json so browser prompts to pick a different Google account."""
        if os.path.isfile(self.token_path):
            os.remove(self.token_path)
        self._uploader = None
        self.account = None
        return self.connect()

    def resolve_target_folder(self, folder_spec: str) -> str:
        """Resolve a Drive folder path ('專題/原始檔'), folder URL, or raw Folder ID."""
        if self._uploader is None:
            self.connect()
        assert self._uploader is not None

        spec = folder_spec.strip()
        if not spec:
            return "root"

        url_match = _DRIVE_URL_RE.search(spec)
        if url_match:
            return url_match.group(1)

        if "/" not in spec and "\\" not in spec and _RAW_FOLDER_ID_RE.match(spec):
            return spec

        return self._uploader.resolve_folder_path(spec)

    def list_existing_filenames(self, remote_folder: str) -> Set[str]:
        """Return the set of non-trashed filenames currently in `remote_folder`."""
        folder_id = self.resolve_target_folder(remote_folder)
        assert self._uploader is not None
        names: Set[str] = set()
        page_token: Optional[str] = None
        while True:
            resp = (
                self._uploader.service.files()
                .list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    spaces="drive",
                    fields="nextPageToken, files(name, mimeType)",
                    pageSize=1000,
                    pageToken=page_token,
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=True,
                )
                .execute()
            )
            for item in resp.get("files", []):
                if item.get("mimeType") == "application/vnd.google-apps.folder":
                    continue
                name = item.get("name", "")
                if name:
                    names.add(name)
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return names

    def upload_files(
        self,
        file_paths: Sequence[str],
        remote_folder: str = "專題/原始檔",
        overwrite: bool = False,
        delete_local_after_upload: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, int]:
        """Upload specific local files to Google Drive with optional progress & cleanup."""
        valid_paths = [os.path.abspath(p) for p in file_paths if os.path.isfile(p)]
        summary = {"total": len(valid_paths), "uploaded": 0, "skipped": 0, "deleted_local": 0}
        if not valid_paths:
            return summary

        folder_id = self.resolve_target_folder(remote_folder)
        assert self._uploader is not None

        for idx, path in enumerate(valid_paths, 1):
            if cancel_check and cancel_check():
                break
            fname = os.path.basename(path)
            if progress_cb:
                progress_cb(idx - 1, len(valid_paths), f"Uploading {idx}/{len(valid_paths)}: {fname}")

            res = self._uploader.upload_single_file(
                path, target_folder_id=folder_id, overwrite=overwrite
            )
            if res.get("status") == "uploaded":
                summary["uploaded"] += 1
            else:
                summary["skipped"] += 1

            if delete_local_after_upload and res.get("status") in ("uploaded", "skipped"):
                try:
                    os.remove(path)
                    summary["deleted_local"] += 1
                except OSError:
                    pass

        if progress_cb:
            progress_cb(
                summary["uploaded"] + summary["skipped"],
                len(valid_paths),
                f"Drive sync done: {summary['uploaded']} uploaded, {summary['skipped']} already on Drive.",
            )
        return summary
