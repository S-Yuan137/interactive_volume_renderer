"""Embed a baked viewer and its assets in a single HTML file."""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
import re
from typing import Any, Mapping


_MODULE_MARKER = '<script type="module">'
_EMBED_MARKER = "<!-- embedded-volume-bundle -->"
_IMPORTMAP_PATTERN = re.compile(
    r'(<script\s+type=["\']importmap["\']\s*>)(.*?)(</script>)',
    flags=re.IGNORECASE | re.DOTALL,
)
_ASSET_FIELDS = ("video", "transfer", "preintegrated_transfer", "indirection")
_REQUIRED_ASSETS = {
    3: ("video", "transfer"),
    4: ("video", "transfer", "preintegrated_transfer"),
    5: ("video", "transfer", "preintegrated_transfer", "indirection"),
    6: ("transfer", "preintegrated_transfer"),
    7: ("transfer", "preintegrated_transfer"),
}
_PINNED_THREE_RELEASE = "r165"
_PINNED_RESOURCES = {
    "three": (
        "https://raw.githubusercontent.com/mrdoob/three.js/"
        "r165/build/three.module.min.js",
        "1af5bef9a9fd79fcb73fcfd3e4dd2ac0cea8720205bc7607d67369ce194a87fa",
    ),
    "three/addons/controls/OrbitControls.js": (
        "https://raw.githubusercontent.com/mrdoob/three.js/"
        "r165/examples/jsm/controls/OrbitControls.js",
        "f260591ef315aa04888152e7f121865214e33fb54727145cf4e4445058db1297",
    ),
    "license": (
        "https://raw.githubusercontent.com/mrdoob/three.js/r165/LICENSE",
        "4c40a1ef62450b857c3b2aaf294936304cd552d965fbcd9d32d4c5bcf4ba4454",
    ),
}
_JAVASCRIPT_SPECIFIERS = frozenset(
    {"three", "three/addons/controls/OrbitControls.js"}
)


def _bytes_data_url(payload: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return _bytes_data_url(path.read_bytes(), mime_type)


def _embed_javascript_importmap(
    index_html: str,
    *,
    modules: Mapping[str, bytes],
    license_text: str,
) -> str:
    missing = sorted(_JAVASCRIPT_SPECIFIERS - set(modules))
    if missing:
        raise ValueError(
            "offline JavaScript modules are missing: " + ", ".join(missing)
        )
    if not license_text.strip():
        raise ValueError("offline JavaScript license text must not be empty")
    match = _IMPORTMAP_PATTERN.search(index_html)
    if match is None:
        raise ValueError("index HTML does not contain a JSON import map")
    try:
        importmap = json.loads(match.group(2))
    except json.JSONDecodeError as error:
        raise ValueError(f"index HTML import map is invalid JSON ({error})") from error
    imports = importmap.get("imports") if isinstance(importmap, dict) else None
    if not isinstance(imports, dict):
        raise ValueError("index HTML import map does not contain an imports object")

    for specifier in _JAVASCRIPT_SPECIFIERS:
        payload = modules[specifier]
        if not isinstance(payload, bytes) or not payload:
            raise ValueError(f"offline module {specifier!r} must be non-empty bytes")
        try:
            payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"offline module {specifier!r} is not valid UTF-8"
            ) from error
        imports[specifier] = _bytes_data_url(payload, "text/javascript")
    # The exact OrbitControls mapping above supersedes the online prefix.
    imports.pop("three/addons/", None)

    importmap_json = json.dumps(importmap, separators=(",", ":"))
    license_json = json.dumps(
        {f"Three.js {_PINNED_THREE_RELEASE}": license_text},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    license_element = (
        '<script id="third-party-licenses" type="application/json">'
        f"{license_json}</script>\n"
    )
    rewritten_importmap = (
        f"{license_element}{match.group(1)}\n{importmap_json}\n{match.group(3)}"
    )
    return (
        index_html[: match.start()]
        + rewritten_importmap
        + index_html[match.end() :]
    )


def _bundle_asset_paths(config: dict[str, Any]) -> dict[str, str]:
    """Validate a legacy or temporal config and return deduplicated paths."""

    schema_version = config.get("schema_version")
    if schema_version not in _REQUIRED_ASSETS:
        raise ValueError(
            f"unsupported schema {schema_version!r}; expected 3, 4, 5, 6, or 7"
        )

    paths: dict[str, str] = {}

    def add_assets(source: Mapping[str, Any], schema: int, context: str) -> None:
        for field in _REQUIRED_ASSETS[schema]:
            relative = source.get(field)
            if not isinstance(relative, str) or not relative:
                raise ValueError(
                    f"{context} schema {schema} requires a non-empty {field!r} path"
                )
        for field in _ASSET_FIELDS:
            relative = source.get(field)
            if relative is None:
                continue
            if not isinstance(relative, str) or not relative:
                raise ValueError(
                    f"{context} field {field!r} must be a non-empty string"
                )
            paths.setdefault(relative, f"{context} {field}")
        if schema == 7:
            frame_images = source.get("frame_images")
            if not isinstance(frame_images, list) or not frame_images:
                raise ValueError(f"{context} schema 7 requires non-empty frame_images")
            for index, relative in enumerate(frame_images):
                if not isinstance(relative, str) or not relative:
                    raise ValueError(f"{context} frame_images[{index}] must be a non-empty path")
                paths.setdefault(relative, f"{context} frame_images[{index}]")

    add_assets(config, schema_version, "config")
    streamlines = config.get("streamlines")
    if streamlines is not None:
        if not isinstance(streamlines, dict):
            raise ValueError("config streamlines metadata must be a JSON object")
        streamline_asset = streamlines.get("asset")
        if not isinstance(streamline_asset, str) or not streamline_asset:
            raise ValueError("config streamlines metadata requires a non-empty asset path")
        paths.setdefault(streamline_asset, "config streamlines asset")
    if schema_version != 6:
        return paths

    if config.get("encoding") != "temporal_segments_v1":
        raise ValueError("schema 6 requires encoding='temporal_segments_v1'")
    segments = config.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("schema 6 requires a non-empty segments list")
    expected_first = 0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"segment {index} must be a JSON object")
        storage_schema = segment.get("schema_version")
        if storage_schema not in (4, 5):
            raise ValueError(
                f"segment {index} storage schema must be 4 or 5, got {storage_schema!r}"
            )
        first_frame = segment.get("first_frame")
        frame_count = segment.get("frame_count")
        if first_frame != expected_first or not isinstance(frame_count, int) or frame_count <= 0:
            raise ValueError(
                f"segment {index} must start at frame {expected_first} and contain positive frame_count"
            )
        expected_first += frame_count
        add_assets(segment, storage_schema, f"segment {index}")
    if expected_first != config.get("frames"):
        raise ValueError(
            f"schema 6 segments cover {expected_first} frames; expected {config.get('frames')!r}"
        )
    return paths


def _script_json(value: Any) -> str:
    """Encode data safely inside a script tag, including user-controlled labels."""
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _viewer_template(
    index_path: Path,
    javascript_modules: Mapping[str, bytes] | None,
    javascript_license: str | None,
) -> tuple[str, int, int]:
    """Prepare one viewer for either a bundled volume or a browser bake."""
    index_html = index_path.read_text(encoding="utf-8")
    favicon = index_path.parent / "favicon.svg"
    favicon_bytes = favicon.stat().st_size if favicon.is_file() and 'href="favicon.svg"' in index_html else 0
    index_html = index_html.replace('href="favicon.svg"', f'href="{_data_url(favicon) if favicon_bytes else "data:,"}"')
    language_marker = '<script src="language.js"></script>'
    if language_marker in index_html:
        language_path = index_path.parent / "language.js"
        language_source = language_path.read_text(encoding="utf-8")
        if "</script" in language_source.lower():
            raise ValueError("language.js cannot contain a closing script tag when packed")
        index_html = index_html.replace(language_marker, f"<script>\n{language_source}\n</script>", 1)
    if _EMBED_MARKER in index_html:
        raise ValueError(f"{index_path} already contains an embedded bundle")
    if _MODULE_MARKER not in index_html:
        raise ValueError(f"{index_path} does not contain {_MODULE_MARKER!r}")
    if (javascript_modules is None) != (javascript_license is None):
        raise ValueError(
            "javascript_modules and javascript_license must be supplied together"
        )

    javascript_bytes = 0
    if javascript_modules is not None and javascript_license is not None:
        javascript_bytes = sum(len(payload) for payload in javascript_modules.values())
        javascript_bytes += len(javascript_license.encode("utf-8"))
        index_html = _embed_javascript_importmap(
            index_html, modules=javascript_modules, license_text=javascript_license,
        )
    return index_html, favicon_bytes, javascript_bytes


def fits_viewer_html(
    web: Path, modules: Mapping[str, bytes], license_text: str, work: Path,
    *, example_fits: Path | None = None, example_settings: Path | None = None,
) -> str:
    """Package the browser FITS application."""
    from ._bake import _write_preintegrated_transfer_function, _write_transfer_function

    viewer, _, _ = _viewer_template(web / "index.html", modules, license_text)
    before, after = viewer.split(_MODULE_MARKER, 1)
    # These schema-7 lookup tables are independent of the input cube.
    transfer = work / "transfer.png"
    integrated = work / "transfer_preintegrated.png"
    rgba = _write_transfer_function(transfer, "turbo", "linear")
    _write_preintegrated_transfer_function(integrated, rgba, 32)
    source = web / "fits"
    resources = {
        "before": before,
        "after": _MODULE_MARKER + after,
        "assets": {path.name: _data_url(path) for path in (transfer, integrated)},
        "worker": "\n".join((source / name).read_text(encoding="utf-8")
                            for name in ("reader.js", "spectral.js", "worker.js")),
    }
    if example_fits is not None:
        fits_bytes = example_fits.read_bytes()
        if not fits_bytes.startswith(b"SIMPLE  ="):
            raise ValueError("the browser example must be an uncompressed FITS file")
        example = {
            "name": example_fits.name,
            "data": base64.b64encode(fits_bytes).decode("ascii"),
        }
        if example_settings is not None:
            export = json.loads(example_settings.read_text(encoding="utf-8"))
            if (
                not isinstance(export, dict) or export.get("format") != "interactive-mhd-viewer-settings"
                or export.get("version") != 1 or not isinstance(export.get("settings"), dict)
            ):
                raise ValueError("example_settings must be a viewer settings export (version 1)")
            example["settings"] = export["settings"]
        resources["example"] = example
    app = (source / "viewer.html").read_text(encoding="utf-8")
    app = app.replace('href="../favicon.svg"', f'href="{_data_url(web / "favicon.svg")}"')
    marker = "<!-- ivr-fits-resources -->"
    if app.count(marker) != 1:
        raise ValueError("missing or duplicated FITS viewer resource marker")
    return app.replace(marker, _script_json(resources))


def build_standalone_html(
    *,
    index_path: Path,
    config_path: Path,
    maximum_embed_bytes: int,
    javascript_modules: Mapping[str, bytes] | None = None,
    javascript_license: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return packed HTML and a small build report without writing output."""

    if maximum_embed_bytes <= 0:
        raise ValueError("maximum_embed_bytes must be positive")
    index_html, favicon_bytes, javascript_bytes = _viewer_template(
        index_path, javascript_modules, javascript_license,
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("volume config must be a JSON object")
    if any(view.get("bundle_url") for view in config.get("views", [])):
        raise ValueError("a single-file pack requires all views to use this bundle")
    schema_version = config.get("schema_version")
    asset_references = _bundle_asset_paths(config)

    assets: dict[str, str] = {}
    asset_sizes: dict[str, int] = {}
    for relative, description in asset_references.items():
        asset_path = (config_path.parent / relative).resolve()
        if not asset_path.is_relative_to(config_path.parent.resolve()):
            raise ValueError(f"bundle asset leaves its directory: {relative}")
        if not asset_path.is_file():
            raise FileNotFoundError(f"missing {description} asset: {asset_path}")
        asset_sizes[relative] = asset_path.stat().st_size

    total_asset_bytes = sum(asset_sizes.values())
    total_embed_bytes = total_asset_bytes + javascript_bytes + favicon_bytes
    if total_embed_bytes > maximum_embed_bytes:
        raise ValueError(
            f"embedded payloads total {total_embed_bytes / 1024**2:.1f} MiB, above "
            f"the {maximum_embed_bytes / 1024**2:.1f} MiB standalone limit; "
            "use static web hosting or raise --max-embed-mib explicitly"
        )

    for relative in asset_sizes:
        assets[relative] = _data_url((config_path.parent / relative).resolve())

    bundle_json = _script_json({"config": config, "assets": assets})
    injection = (
        f"{_EMBED_MARKER}\n"
        "<script>\n"
        f"window.__VOLUME_BUNDLE__ = {bundle_json};\n"
        "</script>\n"
    )
    packed = index_html.replace(_MODULE_MARKER, injection + _MODULE_MARKER, 1)
    report = {
        "schema_version": schema_version,
        "bundle_id": config.get("bundle_id"),
        "asset_bytes": total_asset_bytes,
        "asset_count": len(assets),
        "javascript_bytes": javascript_bytes,
        "favicon_bytes": favicon_bytes,
        "embedded_bytes": total_embed_bytes,
        "standalone_bytes": len(packed.encode("utf-8")),
        "requires_network_for_javascript": javascript_modules is None,
    }
    return packed, report
