"""Development HTTP server for the baked volume-viewer bundle.

Unlike ``python -m http.server``, this server keeps navigation/config responses
uncached and supports single byte-range requests.  Viewer-generated versioned
WebM/PNG URLs are immutable for the lifetime of that page, so temporal segments
can loop from browser cache without mixing assets from another bake directory.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).parent / "web"


_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)\Z")


class VolumeRequestHandler(SimpleHTTPRequestHandler):
    """Serve cache-isolated static files with WebM-friendly byte ranges."""

    protocol_version = "HTTP/1.1"

    def __init__(
        self,
        *args,
        viewer_path: Path | None = None,
        **kwargs,
    ) -> None:  # type: ignore[no-untyped-def]
        self.viewer_path = Path(viewer_path) if viewer_path is not None else WEB / "index.html"
        super().__init__(*args, **kwargs)

    def end_headers(self) -> None:
        cache_control = self._cache_control_for_target(self.path)
        self.send_header("Cache-Control", cache_control)
        if cache_control.startswith("no-store"):
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    @staticmethod
    def _cache_control_for_target(target: str) -> str:
        """Return a safe policy for one request target.

        ``index.html`` first bypasses config cache, then uses the parsed
        ``bundle_id`` as its ``__volume_build`` namespace.  Caching only those
        versioned heavy assets avoids repeated downloads during loops and
        reloads, while a new bake receives a different UUID and cannot reuse
        stale bytes.
        """

        parts = urllib.parse.urlsplit(target)
        query = urllib.parse.parse_qs(parts.query, keep_blank_values=True)
        suffix = Path(urllib.parse.unquote(parts.path)).suffix.lower()
        filename = Path(urllib.parse.unquote(parts.path)).name
        if (
            "__volume_build" in query
            and filename != "volume_config.json"
            and suffix in {".webm", ".png", ".json"}
        ):
            return "private, max-age=31536000, immutable"
        return "no-store, no-cache, must-revalidate, max-age=0"

    def send_head(self):  # type: ignore[no-untyped-def]
        self._range_remaining: int | None = None
        request_path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if request_path in {
            "/",
            "/index.html",
            "/index.htm",
        }:
            path = str(self.viewer_path)
        else:
            path = self.translate_path(self.path)
            if not os.path.isfile(path):
                viewer_root = self.viewer_path.parent.resolve()
                viewer_asset = (viewer_root / request_path.lstrip("/\\")).resolve()
                if viewer_asset.is_relative_to(viewer_root) and viewer_asset.is_file():
                    path = str(viewer_asset)

        if os.path.isdir(path):
            parts = urllib.parse.urlsplit(self.path)
            if not parts.path.endswith("/"):
                self.send_response(HTTPStatus.MOVED_PERMANENTLY)
                redirected = parts._replace(path=parts.path + "/")
                self.send_header("Location", urllib.parse.urlunsplit(redirected))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            for filename in ("index.html", "index.htm"):
                candidate = os.path.join(path, filename)
                if os.path.isfile(candidate):
                    path = candidate
                    break
            else:
                return self.list_directory(path)

        if path.endswith("/"):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        try:
            source = open(path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        try:
            stat = os.fstat(source.fileno())
            size = stat.st_size
            parsed_range = self._parse_range(self.headers.get("Range"), size)
            if parsed_range is False:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                source.close()
                return None

            content_type = self.guess_type(path)
            if parsed_range is None:
                start, end = 0, max(size - 1, 0)
                status = HTTPStatus.OK
                content_length = size
            else:
                start, end = parsed_range
                status = HTTPStatus.PARTIAL_CONTENT
                content_length = end - start + 1
                source.seek(start)
                self._range_remaining = content_length

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(content_length))
            self.send_header("Last-Modified", self.date_time_string(stat.st_mtime))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            return source
        except Exception:
            source.close()
            raise

    @staticmethod
    def _parse_range(value: str | None, size: int) -> tuple[int, int] | None | bool:
        """Return inclusive byte bounds, None for no range, or False if invalid."""

        if value is None:
            return None
        match = _RANGE_RE.fullmatch(value.strip())
        if match is None or size <= 0:
            return False

        first, last = match.groups()
        if not first and not last:
            return False

        if first:
            start = int(first)
            if start >= size:
                return False
            end = min(int(last), size - 1) if last else size - 1
            if end < start:
                return False
            return start, end

        suffix_length = int(last)
        if suffix_length <= 0:
            return False
        suffix_length = min(suffix_length, size)
        return size - suffix_length, size - 1

    def copyfile(self, source, outputfile) -> None:  # type: ignore[no-untyped-def]
        try:
            remaining = getattr(self, "_range_remaining", None)
            if remaining is None:
                shutil.copyfileobj(source, outputfile)
                return

            while remaining:
                chunk = source.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            # Browsers routinely cancel an obsolete media request after a
            # reload or seek. This is expected and should not print a traceback.
            self.close_connection = True


class VolumeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:  # type: ignore[no-untyped-def]
        error_type = sys.exc_info()[0]
        if error_type is not None and issubclass(
            error_type, (BrokenPipeError, ConnectionResetError)
        ):
            return
        super().handle_error(request, client_address)
