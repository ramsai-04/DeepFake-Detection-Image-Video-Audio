"""Reusable helpers for the VS Code interactive DeepFake local image tester notebook."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import html
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import urllib.request
import warnings

from PIL import Image, ImageDraw, ImageFont

from backend.image_service import THRESHOLD_PROFILES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_INVISIBLE_PATH_CHARS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\ufeff"

_NOTEBOOK_THEME_CSS = """
.cell-output-ipywidget-background {
    background-color: transparent !important;
    color: var(--vscode-editor-foreground, inherit) !important;
}
:root, .df-tester-root {
    --jp-widgets-color: var(--vscode-editor-foreground, CanvasText);
    --jp-widgets-font-family: var(--vscode-font-family, system-ui, -apple-system, sans-serif);
    --jp-widgets-input-background: var(--vscode-input-background, transparent);
    --jp-widgets-input-color: var(--vscode-input-foreground, var(--vscode-editor-foreground, CanvasText));
    --jp-widgets-input-border-color: var(--vscode-input-border, rgba(128, 128, 128, 0.45));
    --jp-widgets-input-focus-border-color: var(--vscode-focusBorder, #38bdf8);
    --jp-layout-color0: transparent;
    --jp-layout-color1: var(--vscode-editor-background, Canvas);
    --jp-layout-color2: var(--vscode-editorWidget-background, rgba(128, 128, 128, 0.14));
    --jp-ui-font-color1: var(--vscode-editor-foreground, CanvasText);
    --df-card-bg: var(--vscode-editor-background, Canvas);
    --df-card-surface: var(--vscode-editorWidget-background, rgba(128, 128, 128, 0.12));
    --df-card-border: var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
    --df-card-fg: var(--vscode-editor-foreground, CanvasText);
    --df-card-muted: var(--vscode-descriptionForeground, rgba(128, 128, 128, 0.85));
    --df-code-bg: var(--vscode-textCodeBlock-background, rgba(128, 128, 128, 0.16));
    --df-bar-track: var(--vscode-scrollbarSlider-background, rgba(128, 128, 128, 0.25));
}
.df-tester-root {
    background: transparent !important;
    color: var(--df-card-fg) !important;
}
.df-tester-root .widget-label,
.df-tester-root .widget-checkbox span {
    color: var(--df-card-fg) !important;
}
.df-tester-root select,
.df-tester-root input[type="text"],
.df-tester-root .widget-dropdown > select,
.df-tester-root .widget-text > input {
    background-color: var(--vscode-input-background, var(--df-card-surface)) !important;
    color: var(--vscode-input-foreground, var(--df-card-fg)) !important;
    border: 1px solid var(--vscode-input-border, var(--df-card-border)) !important;
    border-radius: 4px !important;
}
.df-tester-root select option {
    background-color: var(--vscode-dropdown-background, var(--df-card-bg));
    color: var(--vscode-dropdown-foreground, var(--df-card-fg));
}
.df-tester-root .jupyter-button:not(.mod-success) {
    background-color: var(--vscode-button-secondaryBackground, var(--df-card-surface)) !important;
    color: var(--vscode-button-secondaryForeground, var(--df-card-fg)) !important;
    border: 1px solid var(--df-card-border) !important;
}
.df-card, .df-banner {
    font-family: var(--vscode-font-family, system-ui, -apple-system, Segoe UI, sans-serif);
    background: var(--df-card-bg, var(--vscode-editor-background, Canvas));
    color: var(--df-card-fg, var(--vscode-editor-foreground, CanvasText));
    border: 1px solid var(--df-card-border, var(--vscode-panel-border, rgba(128, 128, 128, 0.35)));
}
.df-metric {
    background: var(--df-card-surface, var(--vscode-editorWidget-background, rgba(128, 128, 128, 0.12)));
    border: 1px solid var(--df-card-border, rgba(128, 128, 128, 0.25));
}
"""


@dataclass(frozen=True)
class TestImageEntry:
    """Metadata for a single local visual test image."""

    category: str
    filename: str
    display_name: str
    path: str
    expected_label: Optional[str]
    size_kb: float


def configure_safe_threads(num_threads: int = 2) -> int:
    """Apply laptop thermal safety limits (2-4 CPU threads) before local inference."""
    safe_n = max(1, min(4, int(num_threads)))
    os.environ["OMP_NUM_THREADS"] = str(safe_n)
    os.environ["MKL_NUM_THREADS"] = str(safe_n)
    try:
        import torch

        torch.set_num_threads(safe_n)
    except Exception:
        pass
    return safe_n


def resolve_repo_root(start_dir: Optional[str] = None) -> Path:
    """Walk upward from `start_dir` (or cwd) to locate the project repository root."""
    cur = Path(start_dir or os.getcwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "backend" / "image_service.py").is_file():
            return candidate
    return cur


def infer_expected_label(category: str) -> Optional[str]:
    """Infer ground-truth visual expectation ('Real' or 'Fake') from folder name."""
    norm = category.replace("\\", "/").strip().lower()
    first = norm.split("/")[0] if norm else ""
    if first == "real" or first.startswith("real_") or "authentic" in norm:
        return "Real"
    if first.startswith("fake") or "ai" in first or "synth" in norm or "edit" in norm:
        return "Fake"
    return None


def discover_local_test_images(suite_root: str | Path) -> List[TestImageEntry]:
    """Discover readable test images under `suite_root`, grouped cleanly by category."""
    root = Path(suite_root).resolve()
    if not root.is_dir():
        return []

    entries: List[TestImageEntry] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        category = "root" if rel_dir == "." else rel_dir
        expected = infer_expected_label(category)
        tag = f"[{expected}]" if expected else "[Unknown]"

        for fn in sorted(filenames):
            ext = Path(fn).suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            abs_path = Path(dirpath) / fn
            size_kb = round(abs_path.stat().st_size / 1024.0, 1)
            entries.append(
                TestImageEntry(
                    category=category,
                    filename=fn,
                    display_name=f"{tag} {category}/{fn} ({size_kb:.0f} KB)",
                    path=str(abs_path),
                    expected_label=expected,
                    size_kb=size_kb,
                )
            )
    entries.sort(key=lambda e: (e.expected_label != "Real", e.category, e.filename))
    return entries


def list_categories(entries: Sequence[TestImageEntry]) -> List[str]:
    """Return sorted unique categories prefixed by 'All'."""
    cats = sorted({e.category for e in entries})
    return ["All", *cats]


def filter_entries_by_category(
    entries: Sequence[TestImageEntry],
    category: str,
) -> List[TestImageEntry]:
    """Filter discovered entries by category dropdown choice."""
    if not category or category == "All":
        return list(entries)
    return [e for e in entries if e.category == category]


def list_available_checkpoints(repo_root: str | Path) -> List[Tuple[str, str]]:
    """Return selectable local checkpoints as `(label, path)` pairs without downloading anything."""
    ckpt_dir = Path(repo_root) / "image_model" / "checkpoints"
    if not ckpt_dir.is_dir():
        return []
    found: List[Tuple[str, str]] = []
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".pth", ".pt"}:
            gb = p.stat().st_size / (1024.0 ** 3)
            found.append((f"{p.name} ({gb:.2f} GB)", str(p)))
    return found


def resolve_input_image_path(
    raw_path: str,
    repo_root: Optional[str | Path] = None,
) -> Path:
    """Clean pasted Windows/file-URI/relative paths cleanly and verify they point to a file."""
    cleaned = raw_path.strip()
    for ch in _INVISIBLE_PATH_CHARS:
        cleaned = cleaned.replace(ch, "")
    cleaned = cleaned.strip().strip('"').strip("'").strip()
    if not cleaned:
        raise FileNotFoundError("Image path is empty.")

    if cleaned.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(cleaned)
        cleaned = urllib.request.url2pathname(parsed.path)
        if os.name == "nt" and cleaned.startswith("\\") and len(cleaned) > 2 and cleaned[2] == ":":
            cleaned = cleaned.lstrip("\\")

    cand = Path(cleaned).expanduser()
    candidates = [cand]
    if not cand.is_absolute() and repo_root is not None:
        candidates.append(Path(repo_root).resolve() / cand)

    for probe in candidates:
        if probe.is_dir():
            raise IsADirectoryError(
                f"Expected an image file path, but got a folder: {probe}"
            )
        if probe.is_file():
            return probe.resolve()

    raise FileNotFoundError(f"Image file not found: {candidates[-1]}")


def decode_data_url_to_pil(data_url: Optional[str]) -> Optional[Image.Image]:
    """Decode an inline base64 data URL returned by ImageModelService into an RGB PIL image."""
    if not data_url or "," not in data_url:
        return None
    try:
        _, b64_part = data_url.split(",", 1)
        raw = base64.b64decode(b64_part)
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except Exception:
        return None


def _fit_tile(
    img: Image.Image,
    title: str,
    tile_w: int = 340,
    tile_h: int = 250,
    header_h: int = 28,
) -> Image.Image:
    """Resize `img` smoothly inside a neutral charcoal forensic tile with header text."""
    tile = Image.new("RGB", (tile_w, tile_h + header_h), color=(18, 18, 20))
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, tile_w, header_h], fill=(28, 28, 32))
    font = ImageFont.load_default()
    draw.text((10, 7), title[:44], fill=(235, 235, 240), font=font)

    src = img.convert("RGB")
    src.thumbnail((tile_w - 8, tile_h - 8), Image.Resampling.LANCZOS)
    px = (tile_w - src.width) // 2
    py = header_h + (tile_h - src.height) // 2
    tile.paste(src, (px, py))
    return tile


def render_visual_montage(
    result: Dict[str, Any],
    cols: int = 3,
    tile_w: int = 340,
    tile_h: int = 250,
) -> Optional[Image.Image]:
    """Stitch decoded ImageModelService visual maps into one compact grid image."""
    visuals = result.get("visuals") or {}
    if not isinstance(visuals, dict):
        return None

    panel_specs = [
        ("original_png", f"Original Scene ({result.get('image_width', '?')}x{result.get('image_height', '?')})"),
        ("full_gradcam_png", "Full Scene Grad-CAM (Focus Map)"),
        ("full_anomaly_png", "Spatial Anomaly Map (V2 Mask)"),
        ("full_confidence_png", "Region Trust Map"),
        ("face_crop_png", f"Highest-Risk Face Crop (#{result.get('selected_face_index', '-')})"),
        ("face_gradcam_png", "Face Grad-CAM (Artifact Focus)"),
    ]
    tiles: List[Image.Image] = []
    for key, label in panel_specs:
        pil_panel = decode_data_url_to_pil(visuals.get(key))
        if pil_panel is not None:
            tiles.append(_fit_tile(pil_panel, label, tile_w=tile_w, tile_h=tile_h))

    if not tiles:
        return None

    n_cols = max(1, min(int(cols), len(tiles)))
    n_rows = (len(tiles) + n_cols - 1) // n_cols
    pad = 12
    full_tile_h = tile_h + 28
    canvas_w = pad + n_cols * (tile_w + pad)
    canvas_h = pad + n_rows * (full_tile_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(10, 10, 12))

    for idx, tile in enumerate(tiles):
        r = idx // n_cols
        c = idx % n_cols
        x = pad + c * (tile_w + pad)
        y = pad + r * (full_tile_h + pad)
        canvas.paste(tile, (x, y))
    return canvas


def pil_to_png_bytes(img: Image.Image) -> bytes:
    """Encode a PIL image cleanly as in-memory PNG bytes for ipywidgets.Image."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_domain_bars(domain_probs: Dict[str, Any]) -> str:
    order = [
        ("REAL", "Real / Authentic", "#22c55e"),
        ("LOCAL_FACE_EDIT", "Local Face Edit", "#f59e0b"),
        ("FULL_SYNTHETIC", "Full AI / Synthetic", "#ef4444"),
    ]
    rows: List[str] = []
    for key, label, color in order:
        if key not in domain_probs:
            continue
        pct = max(0.0, min(100.0, float(domain_probs[key]) * 100.0))
        rows.append(
            f"""
            <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
              <span style="width:132px;font-size:12px;color:var(--df-card-fg,inherit);">{html.escape(label)}</span>
              <div style="flex:1;height:8px;background:var(--df-bar-track,rgba(128,128,128,0.25));border-radius:4px;overflow:hidden;">
                <div style="width:{pct:.1f}%;height:100%;background:{color};"></div>
              </div>
              <span style="width:48px;text-align:right;font-size:12px;color:var(--df-card-fg,inherit);">{pct:.1f}%</span>
            </div>
            """
        )
    return "".join(rows)


def format_forensic_html_card(
    result: Dict[str, Any],
    image_path: str,
    expected_label: Optional[str] = None,
) -> str:
    """Format a theme-adaptive HTML summary card from an `ImageModelService.analyze_image` result."""
    label = str(result.get("label", "Unknown"))
    is_fake = label.lower() == "fake"
    verdict_color = "#ef4444" if is_fake else "#22c55e"
    verdict_bg = "rgba(239,68,68,0.14)" if is_fake else "rgba(34,197,94,0.14)"

    fake_pct = float(result.get("fake_probability", 0.0)) * 100.0
    real_pct = float(result.get("real_probability", 0.0)) * 100.0
    cutoff_pct = float(result.get("decision_threshold", 0.5)) * 100.0
    trust_val = result.get("confidence_score")
    trust_str = f"{float(trust_val) * 100.0:.1f}%" if trust_val is not None else "N/A"
    temp_val = result.get("temperature")
    temp_str = f"T={float(temp_val):.4f}" if temp_val is not None else "N/A"

    match_badge = ""
    if expected_label in {"Real", "Fake"}:
        matched = label.lower() == expected_label.lower()
        m_color = "#22c55e" if matched else "#f59e0b"
        m_bg = "rgba(34,197,94,0.16)" if matched else "rgba(245,158,11,0.16)"
        m_text = f"MATCH (Expected {expected_label})" if matched else f"MISS (Expected {expected_label})"
        match_badge = (
            f'<span style="margin-left:10px;padding:3px 10px;border-radius:999px;'
            f'background:{m_bg};color:{m_color};border:1px solid {m_color};'
            f'font-size:12px;font-weight:600;">{html.escape(m_text)}</span>'
        )

    face_scores = result.get("face_scores") or []
    if face_scores:
        face_tags = " · ".join(
            f"Face #{int(f.get('face_index', 0)) + 1}: {float(f.get('fake_probability', 0.0)) * 100.0:.1f}%"
            for f in face_scores
        )
    else:
        face_tags = "No foreground non-blurry face detected (full-scene inference)"

    domain_html = _render_domain_bars(result.get("domain_probabilities") or {})
    domain_section = (
        f'<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--df-card-border,rgba(128,128,128,0.35));">'
        f'<div style="font-size:11px;letter-spacing:0.06em;color:var(--df-card-muted,rgba(128,128,128,0.85));margin-bottom:4px;">'
        f'DOMAIN ROUTER ({html.escape(str(result.get("domain_tag") or "N/A"))})</div>'
        f'{domain_html}</div>'
        if domain_html
        else ""
    )

    fname = html.escape(Path(image_path).name)
    full_escaped = html.escape(str(image_path))
    ckpt = html.escape(str(result.get("checkpoint_name") or "N/A"))
    cutoff_label = html.escape(str(result.get("threshold_label") or result.get("threshold_profile") or ""))
    latency = float(result.get("latency_ms", 0.0))
    version = html.escape(str(result.get("model_version", "?")).upper())

    return f"""
    <div class="df-card" style="border-radius:10px;padding:14px 16px;max-width:1060px;margin:8px 0;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
        <div>
          <span style="padding:4px 12px;border-radius:6px;background:{verdict_bg};color:{verdict_color};
                       border:1px solid {verdict_color};font-size:16px;font-weight:700;">
            LIKELY {html.escape(label.upper())}
          </span>
          {match_badge}
        </div>
        <div style="font-size:12px;color:var(--df-card-muted,rgba(128,128,128,0.85));" title="{full_escaped}">
          File: <strong style="color:var(--df-card-fg,inherit);">{fname}</strong> · Model: <strong style="color:var(--df-card-fg,inherit);">{version}</strong> ({ckpt}) · {latency:.0f} ms
        </div>
      </div>

      <div style="display:grid;grid-template-columns:repeat(4,minmax(120px,1fr));gap:10px;margin-top:12px;">
        <div class="df-metric" style="padding:8px 10px;border-radius:6px;">
          <div style="font-size:11px;color:var(--df-card-muted,rgba(128,128,128,0.85));">Fake Risk</div>
          <div style="font-size:18px;font-weight:700;color:{verdict_color};">{fake_pct:.1f}%</div>
        </div>
        <div class="df-metric" style="padding:8px 10px;border-radius:6px;">
          <div style="font-size:11px;color:var(--df-card-muted,rgba(128,128,128,0.85));">Real Confidence</div>
          <div style="font-size:18px;font-weight:700;color:var(--df-card-fg,inherit);">{real_pct:.1f}%</div>
        </div>
        <div class="df-metric" style="padding:8px 10px;border-radius:6px;">
          <div style="font-size:11px;color:var(--df-card-muted,rgba(128,128,128,0.85));">Active Cutoff</div>
          <div style="font-size:15px;font-weight:600;color:#0ea5e9;">{cutoff_pct:.1f}%</div>
          <div style="font-size:11px;color:var(--df-card-muted,rgba(128,128,128,0.85));white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{cutoff_label}</div>
        </div>
        <div class="df-metric" style="padding:8px 10px;border-radius:6px;">
          <div style="font-size:11px;color:var(--df-card-muted,rgba(128,128,128,0.85));">Region Trust / Temp</div>
          <div style="font-size:15px;font-weight:600;color:var(--df-card-fg,inherit);">{trust_str}</div>
          <div style="font-size:11px;color:var(--df-card-muted,rgba(128,128,128,0.85));">{temp_str}</div>
        </div>
      </div>

      <div style="margin-top:10px;font-size:12px;color:var(--df-card-fg,inherit);">
        <strong style="color:var(--df-card-muted,rgba(128,128,128,0.85));">Faces Checked ({int(result.get("num_faces_checked", 0))}):</strong> {html.escape(face_tags)}
      </div>
      {domain_section}
    </div>
    """


def _format_ui_payload(
    service: Any,
    rgb_img: Image.Image,
    source_label: str,
    threshold_profile: str = "pooled",
    include_gradcam: bool = True,
    expected_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Run inference on an already-opened RGB PIL image and build HTML + montage bytes."""
    analysis = service.analyze_image(
        rgb_img,
        threshold_profile=threshold_profile,
        include_gradcam=include_gradcam,
    )
    html_card = format_forensic_html_card(
        analysis,
        image_path=source_label,
        expected_label=expected_label,
    )
    montage = render_visual_montage(analysis) if include_gradcam else None
    if montage is None:
        preview = rgb_img.copy()
        preview.thumbnail((720, 480), Image.Resampling.LANCZOS)
        montage = preview

    return {
        "analysis": analysis,
        "html_card": html_card,
        "montage_pil": montage,
        "montage_png_bytes": pil_to_png_bytes(montage),
    }


def run_single_test(
    service: Any,
    image_path: str,
    threshold_profile: str = "pooled",
    include_gradcam: bool = True,
    expected_label: Optional[str] = None,
    repo_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load an image safely in-memory from disk, run `service.analyze_image`, and prepare UI payloads."""
    path_obj = resolve_input_image_path(image_path, repo_root=repo_root)
    with Image.open(path_obj) as raw_img:
        rgb_img = raw_img.convert("RGB")

    inferred_expected = expected_label
    if inferred_expected is None:
        inferred_expected = infer_expected_label(path_obj.parent.name)

    return _format_ui_payload(
        service=service,
        rgb_img=rgb_img,
        source_label=str(path_obj),
        threshold_profile=threshold_profile,
        include_gradcam=include_gradcam,
        expected_label=inferred_expected,
    )


def _extract_uploaded_item(upload_value: Any) -> Optional[Tuple[str, bytes]]:
    """Normalize `ipywidgets.FileUpload.value` across ipywidgets 7 (dict) and 8 (tuple)."""
    if not upload_value:
        return None
    if isinstance(upload_value, dict):
        first = next(iter(upload_value.values()), None)
    elif isinstance(upload_value, (list, tuple)):
        first = upload_value[0] if upload_value else None
    else:
        return None

    if not isinstance(first, dict):
        return None
    raw_content = first.get("content")
    if raw_content is None:
        return None
    name = str(first.get("name") or "uploaded_image.png")
    return name, bytes(raw_content)


class LocalTesterUI:
    """Theme-adaptive VS Code ipywidgets dashboard with preset dropdowns, path input, and upload."""

    def __init__(
        self,
        service: Any,
        suite_root: str | Path,
        threshold_profiles: Optional[Dict[str, Any]] = None,
    ) -> None:
        import ipywidgets as widgets

        self.widgets = widgets
        self.service = service
        self.suite_root = Path(suite_root).resolve()
        self.repo_root = resolve_repo_root(str(self.suite_root))
        self.profiles = threshold_profiles or THRESHOLD_PROFILES
        self.entries: List[TestImageEntry] = discover_local_test_images(self.suite_root)
        self._uploaded_file: Optional[Tuple[str, bytes]] = None
        self._is_running: bool = False
        self._clearing_custom: bool = False

        self.theme_style = widgets.HTML(
            value=f"<style>{_NOTEBOOK_THEME_CSS}</style>",
            layout=widgets.Layout(height="0px", margin="0px", padding="0px", overflow="hidden"),
        )
        self.category_dropdown = widgets.Dropdown(
            options=list_categories(self.entries),
            value="All",
            description="Folder:",
            layout=widgets.Layout(width="240px"),
            style={"description_width": "52px"},
        )
        self.image_dropdown = widgets.Dropdown(
            options=self._build_image_options("All"),
            description="Image:",
            layout=widgets.Layout(width="390px"),
            style={"description_width": "50px"},
        )
        cutoff_opts = [(prof.label, key) for key, prof in self.profiles.items()]
        default_cutoff = "pooled" if "pooled" in self.profiles else cutoff_opts[0][1]
        self.cutoff_dropdown = widgets.Dropdown(
            options=cutoff_opts,
            value=default_cutoff,
            description="Cutoff:",
            layout=widgets.Layout(width="255px"),
            style={"description_width": "50px"},
        )
        self.gradcam_checkbox = widgets.Checkbox(
            value=True,
            description="Visual Maps",
            indent=False,
            layout=widgets.Layout(width="115px"),
        )
        self.run_button = widgets.Button(
            description="Run Test",
            button_style="success",
            icon="play",
            layout=widgets.Layout(width="125px"),
        )
        self.upload_button = widgets.FileUpload(
            accept=".jpg,.jpeg,.png,.webp,.bmp",
            multiple=False,
            description="Upload Image",
            layout=widgets.Layout(width="145px"),
        )
        self.custom_path_input = widgets.Text(
            value="",
            placeholder="Paste any local image path (C:\\... or relative path) & press Enter / Run Test",
            description="Custom:",
            continuous_update=True,
            layout=widgets.Layout(width="525px"),
            style={"description_width": "58px"},
        )
        self.clear_custom_button = widgets.Button(
            description="Clear",
            button_style="",
            icon="times",
            layout=widgets.Layout(width="90px"),
        )
        self.refresh_button = widgets.Button(
            description="Refresh List",
            button_style="",
            icon="refresh",
            layout=widgets.Layout(width="130px"),
        )

        self.status_html = widgets.HTML(value=self._initial_banner_html())
        self.result_html = widgets.HTML(value="")
        self.montage_image = widgets.Image(value=b"", format="png", layout=widgets.Layout(max_width="1060px"))
        self.output_area = widgets.VBox([self.status_html, self.result_html, self.montage_image])

        self.category_dropdown.observe(self._on_category_change, names="value")
        self.image_dropdown.observe(self._on_image_change, names="value")
        self.upload_button.observe(self._on_upload_change, names="value")
        self.custom_path_input.observe(self._on_custom_text_change, names="value")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            if hasattr(self.custom_path_input, "on_submit"):
                self.custom_path_input.on_submit(self._on_run_clicked)
        self.clear_custom_button.on_click(self._on_clear_clicked)
        self.run_button.on_click(self._on_run_clicked)
        self.refresh_button.on_click(self._on_refresh_clicked)

        menu_row = widgets.HBox(
            [self.category_dropdown, self.image_dropdown, self.cutoff_dropdown, self.gradcam_checkbox, self.run_button],
            layout=widgets.Layout(grid_gap="8px", align_items="center", flex_flow="row wrap"),
        )
        extra_row = widgets.HBox(
            [self.upload_button, self.custom_path_input, self.clear_custom_button, self.refresh_button],
            layout=widgets.Layout(grid_gap="8px", align_items="center", flex_flow="row wrap", margin="6px 0 8px 0"),
        )
        self.container = widgets.VBox([self.theme_style, menu_row, extra_row, self.output_area])
        self.container.add_class("df-tester-root")

    def _active_source_note(self) -> str:
        if self._uploaded_file is not None:
            return f"Source: <strong>Uploaded ({html.escape(self._uploaded_file[0])})</strong>"
        if self.custom_path_input.value.strip():
            return f"Source: <strong>Custom Path</strong>"
        return "Source: <strong>Suite Dropdown</strong>"

    def _initial_banner_html(self) -> str:
        st = self.service.status_dict() if hasattr(self.service, "status_dict") else {}
        ckpt = html.escape(str(st.get("checkpoint_name") or "not loaded"))
        dev = html.escape(str(st.get("device") or "unknown"))
        ver = html.escape(str(st.get("model_version") or "?").upper())
        count = len(self.entries)
        code_style = "background:var(--df-code-bg,rgba(128,128,128,0.16));padding:1px 5px;border-radius:4px;"
        return (
            f'<div class="df-banner" style="font-size:12px;border-radius:6px;padding:6px 12px;max-width:1060px;margin:4px 0;">'
            f'Loaded <strong>{count}</strong> images from '
            f'<code style="{code_style}">{html.escape(self.suite_root.name)}/</code> · '
            f'Active model: <strong>{ver}</strong> (<code style="{code_style}">{ckpt}</code> on '
            f'<code style="{code_style}">{dev}</code>) · {self._active_source_note()}.'
            f"</div>"
        )

    def _build_image_options(self, category: str) -> List[Tuple[str, str]]:
        filtered = filter_entries_by_category(self.entries, category)
        if not filtered:
            return [("(No images found in folder)", "")]
        return [(e.display_name, e.path) for e in filtered]

    def _clear_custom_state(self) -> None:
        self._clearing_custom = True
        try:
            self._uploaded_file = None
            if self.custom_path_input.value:
                self.custom_path_input.value = ""
            if self.upload_button.value:
                self.upload_button.value = ()
        finally:
            self._clearing_custom = False
        self.status_html.value = self._initial_banner_html()

    def _on_category_change(self, change: Dict[str, Any]) -> None:
        new_cat = str(change.get("new") or "All")
        opts = self._build_image_options(new_cat)
        self.image_dropdown.options = opts
        self.image_dropdown.value = opts[0][1]
        self._clear_custom_state()

    def _on_image_change(self, _change: Dict[str, Any]) -> None:
        if not self._clearing_custom and (self._uploaded_file is not None or self.custom_path_input.value.strip()):
            self._clear_custom_state()

    def _on_custom_text_change(self, change: Dict[str, Any]) -> None:
        if self._clearing_custom:
            return
        if str(change.get("new") or "").strip():
            self._uploaded_file = None
        self.status_html.value = self._initial_banner_html()

    def _on_upload_change(self, change: Dict[str, Any]) -> None:
        if self._clearing_custom:
            return
        extracted = _extract_uploaded_item(change.get("new"))
        if extracted is None:
            return
        self._clearing_custom = True
        try:
            self.custom_path_input.value = ""
        finally:
            self._clearing_custom = False
        self._uploaded_file = extracted
        self.status_html.value = self._initial_banner_html()
        self.run_active_selection()

    def _on_clear_clicked(self, _btn: Any = None) -> None:
        self._clear_custom_state()

    def _on_refresh_clicked(self, _btn: Any = None) -> None:
        self.entries = discover_local_test_images(self.suite_root)
        cats = list_categories(self.entries)
        cur_cat = self.category_dropdown.value if self.category_dropdown.value in cats else "All"
        self.category_dropdown.options = cats
        self.category_dropdown.value = cur_cat
        opts = self._build_image_options(cur_cat)
        self.image_dropdown.options = opts
        self.image_dropdown.value = opts[0][1]
        self.status_html.value = self._initial_banner_html()

    def run_active_selection(self) -> Optional[Dict[str, Any]]:
        """Execute inference for uploaded bytes, custom path, or currently selected dropdown image."""
        if self._is_running:
            return None

        self._is_running = True
        self.run_button.disabled = True
        self.run_button.description = "Running..."
        try:
            cutoff = str(self.cutoff_dropdown.value)
            use_maps = bool(self.gradcam_checkbox.value)

            if self._uploaded_file is not None:
                fname, raw_bytes = self._uploaded_file
                with Image.open(io.BytesIO(raw_bytes)) as raw_img:
                    rgb_img = raw_img.convert("RGB")
                payload = _format_ui_payload(
                    self.service,
                    rgb_img=rgb_img,
                    source_label=fname,
                    threshold_profile=cutoff,
                    include_gradcam=use_maps,
                    expected_label=None,
                )
            else:
                custom_raw = self.custom_path_input.value.strip()
                if custom_raw:
                    payload = run_single_test(
                        self.service,
                        image_path=custom_raw,
                        threshold_profile=cutoff,
                        include_gradcam=use_maps,
                        expected_label=None,
                        repo_root=self.repo_root,
                    )
                else:
                    selected = str(self.image_dropdown.value or "")
                    if not selected:
                        self.result_html.value = (
                            '<div class="df-banner" style="color:#f59e0b;border-radius:6px;padding:8px 12px;">'
                            "Please choose an image from the dropdown, upload a file, or paste a custom image path."
                            "</div>"
                        )
                        return None
                    expected = next((e.expected_label for e in self.entries if e.path == selected), None)
                    payload = run_single_test(
                        self.service,
                        image_path=selected,
                        threshold_profile=cutoff,
                        include_gradcam=use_maps,
                        expected_label=expected,
                        repo_root=self.repo_root,
                    )

            self.result_html.value = payload["html_card"]
            self.montage_image.value = payload["montage_png_bytes"]
            return payload
        except Exception as exc:
            self.result_html.value = (
                f'<div class="df-banner" style="color:#ef4444;border-radius:6px;padding:8px 12px;">'
                f"Test failed: {html.escape(str(exc))}</div>"
            )
            self.montage_image.value = b""
            return None
        finally:
            self.run_button.disabled = False
            self.run_button.description = "Run Test"
            self._is_running = False

    def _on_run_clicked(self, _btn: Any = None) -> None:
        self.run_active_selection()

    def display(self) -> None:
        """Render the complete theme-adaptive dashboard once inside VS Code Jupyter cell output."""
        from IPython.display import HTML, display

        display(HTML(f"<style>{_NOTEBOOK_THEME_CSS}</style>"))
        display(self.container)


def build_tester_widget(
    service: Any,
    suite_root: Optional[str | Path] = None,
    threshold_profiles: Optional[Dict[str, Any]] = None,
) -> LocalTesterUI:
    """Create a configured `LocalTesterUI` pointing at `local_test_suite/`."""
    repo_root = resolve_repo_root()
    resolved_suite = Path(suite_root) if suite_root else (repo_root / "local_test_suite")
    return LocalTesterUI(
        service=service,
        suite_root=resolved_suite,
        threshold_profiles=threshold_profiles,
    )
