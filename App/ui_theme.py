"""Hệ thống thiết kế, biểu tượng SVG (CSS mask), bộ lọc và hàm thuần cho giao diện SteelVision.

Module này KHÔNG gọi bất kỳ API Streamlit nào ở mức top-level để có thể import và kiểm thử
trực tiếp bằng unittest chuẩn của Python.
"""
from __future__ import annotations

import base64
import hashlib
import html as _html
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

CLASS_DESC = [
    "Vết chấm / giọt nhỏ",
    "Vệt mảnh dọc",
    "Vạch / vết xước",
    "Mảng sần, bong tróc",
]

CLASS_LONG = [
    "Chấm, giọt hoặc vết ngắn rời rạc, tối hoặc sáng hơn nền.",
    "Vệt rất hẹp, dài theo chiều dọc ảnh, hay đi kèm Class 1.",
    "Vạch dọc, cụm vết xước hoặc mảng nhiều vạch; lớp phổ biến nhất.",
    "Mảng lớn có kết cấu sần, gờ nổi hoặc bong tróc.",
]

DEFAULT_CLASS_NAMES = ["Class 1", "Class 2", "Class 3", "Class 4"]
DEFAULT_CLASS_FULL = [f"{n} · {d}" for n, d in zip(DEFAULT_CLASS_NAMES, CLASS_DESC)]
DEFAULT_PALETTE_RGB: list[tuple[int, int, int]] = [
    (235, 77, 75),
    (249, 202, 36),
    (46, 204, 113),
    (52, 152, 219),
]

SAMPLE_FILTER_MODES = [
    "Tất cả",
    "Có lỗi",
    "Không lỗi",
    "Class 1",
    "Class 2",
    "Class 3",
    "Class 4",
]

_SVG_PATHS: dict[str, str] = {
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "shield_check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "alert_triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m2 12 8.58 3.91a2 2 0 0 0 1.66 0L21 12"/><path d="m2 17 8.58 3.91a2 2 0 0 0 1.66 0L21 17"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "sliders": '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/><line x1="18" x2="22" y1="16" y2="16"/>',
    "image": '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>',
    "zoom_in": '<circle cx="11" cy="11" r="8"/><line x1="21" x2="16.65" y1="21" y2="16.65"/><line x1="11" x2="11" y1="8" y2="14"/><line x1="8" x2="14" y1="11" y2="11"/>',
    "table": '<path d="M12 3v18"/><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/>',
    "git_compare": '<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M13 6h3a2 2 0 0 1 2 2v7"/><path d="M11 18H8a2 2 0 0 1-2-2V9"/>',
    "book_open": '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
}


def _mask_data_uri(svg_body: str, stroke_width: float = 2.0) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="#000" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round">{svg_body}</svg>'
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


_ICON_MASK_CSS = "\n".join(
    f'.sv-ico-{name} {{ -webkit-mask-image: url("{_mask_data_uri(body)}"); mask-image: url("{_mask_data_uri(body)}"); }}'
    for name, body in _SVG_PATHS.items()
)

_BASE_CSS = """<style>
:root {
  --bg-canvas: #f8fafc;
  --bg-surface: #ffffff;
  --bg-subtle: #f1f5f9;
  --bg-muted: #e2e8f0;

  --ink-primary: #0f172a;
  --ink-secondary: #334155;
  --ink-muted: #475569;

  --hero-ink: #ffffff;
  --hero-muted: #e2e8f0;
  --hero-badge-bg: rgba(255, 255, 255, 0.14);
  --hero-badge-border: rgba(248, 250, 252, 0.28);
  --hero-badge-ink: #f8fafc;

  --brand-navy: #0f172a;
  --brand-primary: #1e40af;
  --brand-primary-hover: #1d4ed8;
  --brand-accent: #2563eb;
  --brand-tint: #eff6ff;
  --brand-border: #bfdbfe;

  --status-pass-bg: #ecfdf5;
  --status-pass-border: #a7f3d0;
  --status-pass-ink: #065f46;
  --status-pass-solid: #059669;

  --status-defect-bg: #fff1f2;
  --status-defect-border: #fecdd3;
  --status-defect-ink: #9f1239;
  --status-defect-solid: #e11d48;

  --status-info-bg: #eff6ff;
  --status-info-border: #bfdbfe;
  --status-info-ink: #1e3a8a;

  --border-subtle: #e2e8f0;
  --border-strong: #cbd5e1;
  --radius-sm: 6px;
  --radius-md: 10px;
  --radius-lg: 14px;
  --radius-xl: 18px;
  --radius-pill: 9999px;

  --shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow-sm: 0 2px 6px -1px rgba(15, 23, 42, 0.06), 0 1px 2px -1px rgba(15, 23, 42, 0.04);
  --shadow-hero: 0 12px 28px -12px rgba(15, 23, 42, 0.45);

  --space-1: 0.25rem;
  --space-2: 0.5rem;
  --space-3: 0.75rem;
  --space-4: 1rem;
  --space-5: 1.25rem;
  --space-6: 1.5rem;

  --font-sans: "Be Vietnam Pro", "Segoe UI", "Inter", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
  --font-mono: "JetBrains Mono", "Cascadia Mono", Consolas, ui-monospace, SFMono-Regular, Menlo, monospace;

  --focus-ring: 0 0 0 3px rgba(37, 99, 235, 0.35);
  --transition-fast: 150ms cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [data-testid="stAppViewContainer"] {
  font-family: var(--font-sans);
  color: var(--ink-primary);
  background-color: var(--bg-canvas);
}

.block-container {
  padding-top: 3.75rem;
  padding-bottom: 2.25rem;
  max-width: 1320px;
}

/* DOMPurify-safe CSS mask icons */
.sv-ico {
  display: inline-block;
  flex: none;
  background-color: currentColor;
  -webkit-mask-size: contain;
  mask-size: contain;
  -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat;
  -webkit-mask-position: center;
  mask-position: center;
  vertical-align: middle;
}
.sv-ico-12 { width: 12px; height: 12px; }
.sv-ico-14 { width: 14px; height: 14px; }
.sv-ico-16 { width: 16px; height: 16px; }
.sv-ico-18 { width: 18px; height: 18px; }
.sv-ico-22 { width: 22px; height: 22px; }
__ICON_MASK_CSS__

/* Focus accessibility & reduced motion */
button:focus-visible,
[role="tab"]:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
a:focus-visible {
  outline: 2px solid var(--brand-accent) !important;
  outline-offset: 2px !important;
  box-shadow: var(--focus-ring) !important;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--bg-surface);
  border-right: 1px solid var(--border-subtle);
}

[data-testid="stSidebar"] [data-testid="stMetricValue"] {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--ink-primary);
}

[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
  font-size: 0.78rem;
  color: var(--ink-muted);
  font-weight: 600;
}

.sv-brand {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding-bottom: var(--space-2);
  border-bottom: 1px solid var(--border-subtle);
  margin-bottom: var(--space-2);
}

.sv-brand-mark {
  width: 36px;
  height: 36px;
  border-radius: var(--radius-md);
  background: linear-gradient(135deg, var(--brand-navy), var(--brand-primary));
  color: var(--hero-ink);
  display: grid;
  place-items: center;
  flex: none;
  box-shadow: var(--shadow-xs);
}

.sv-brand-title {
  font-size: 1.08rem;
  font-weight: 800;
  color: var(--ink-primary);
  line-height: 1.2;
  letter-spacing: -0.01em;
}

.sv-brand-sub {
  font-size: 0.78rem;
  color: var(--ink-muted);
  line-height: 1.3;
}

.side-step {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin: 0.85rem 0 0.25rem 0;
}

.side-step-num {
  display: inline-grid;
  place-items: center;
  width: 18px;
  height: 18px;
  border-radius: var(--radius-sm);
  background: var(--brand-tint);
  border: 1px solid var(--brand-border);
  color: var(--brand-primary);
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 700;
}

/* Hero */
.hero {
  background: linear-gradient(120deg, var(--brand-navy) 0%, var(--brand-primary) 100%);
  border-radius: var(--radius-xl);
  padding: 1.25rem 1.6rem;
  color: var(--hero-ink);
  margin-bottom: var(--space-4);
  box-shadow: var(--shadow-hero);
  border: 1px solid rgba(255, 255, 255, 0.1);
}

.hero-top {
  display: flex;
  align-items: center;
  gap: 0.85rem;
}

.hero-icon {
  width: 42px;
  height: 42px;
  border-radius: var(--radius-md);
  background: var(--hero-badge-bg);
  border: 1px solid var(--hero-badge-border);
  color: var(--hero-ink);
  display: grid;
  place-items: center;
  flex: none;
  margin: 0;
}

.hero h1 {
  color: var(--hero-ink);
  font-size: clamp(1.25rem, 2.2vw, 1.75rem);
  font-weight: 800;
  line-height: 1.25;
  letter-spacing: -0.015em;
  margin: 0 !important;
  padding: 0 !important;
}

/* Sequential Headings */
h2.section-h {
  font-size: 1.125rem;
  font-weight: 700;
  color: var(--ink-primary);
  margin: 0.35rem 0 0.25rem 0;
  padding: 0;
  line-height: 1.35;
}

.section-sub {
  font-size: 0.875rem;
  color: var(--ink-muted);
  margin: 0 0 0.75rem 0;
  line-height: 1.45;
}

h3.card-title,
.card-title {
  font-weight: 700;
  color: var(--ink-primary);
  font-size: 0.98rem;
  line-height: 1.35;
  margin: 0 0 0.55rem 0;
  padding: 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.6rem;
  flex-wrap: wrap;
}

.card-title-left {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
}

.muted {
  color: var(--ink-muted);
  font-weight: 500;
  font-size: 0.84rem;
}

.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

/* Verdict Banner */
.verdict {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  padding: 0.9rem 1.15rem;
  border-radius: var(--radius-lg);
  font-weight: 700;
  font-size: 1.02rem;
  margin-bottom: var(--space-4);
  box-shadow: var(--shadow-xs);
}

.verdict .ico {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  color: #ffffff;
  flex: none;
}

.verdict.ok {
  background: var(--status-pass-bg);
  color: var(--status-pass-ink);
  border: 1px solid var(--status-pass-border);
}

.verdict.ok .ico {
  background: var(--status-pass-solid);
}

.verdict.bad {
  background: var(--status-defect-bg);
  color: var(--status-defect-ink);
  border: 1px solid var(--status-defect-border);
}

.verdict.bad .ico {
  background: var(--status-defect-solid);
}

.verdict small {
  display: block;
  font-weight: 500;
  font-size: 0.86rem;
  margin-top: 0.12rem;
  opacity: 0.92;
}

/* KPI Grid */
.kpis {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: var(--space-3);
  margin-bottom: var(--space-4);
}

.kpi {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: 0.85rem 1rem;
  box-shadow: var(--shadow-xs);
  min-width: 0;
}

.kpi .lbl {
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

.kpi .val {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.6rem;
  font-weight: 800;
  color: var(--ink-primary);
  line-height: 1.25;
  margin-top: 0.2rem;
}

.kpi .val span {
  font-size: 0.92rem;
  font-weight: 600;
  color: var(--ink-muted);
  margin-left: 0.18rem;
}

/* Chips & Swatches */
.chip {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.2rem 0.62rem;
  border-radius: var(--radius-pill);
  font-size: 0.8rem;
  font-weight: 600;
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  color: var(--ink-secondary);
  margin: 0 0.3rem 0.3rem 0;
}

.chip.chip-ok {
  background: var(--status-pass-bg);
  border-color: var(--status-pass-border);
  color: var(--status-pass-ink);
}

.chip i,
.clsname i,
.legend i,
.swatch-dot {
  width: 11px;
  height: 11px;
  border-radius: 3px;
  display: inline-block;
  flex: none;
  box-shadow: inset 0 0 0 1px rgba(15, 23, 42, 0.16);
}

.legend i {
  width: 13px;
  height: 13px;
}

/* Class Bars */
.clsrow {
  display: grid;
  grid-template-columns: 195px 1fr 150px;
  align-items: center;
  gap: 0.8rem;
  padding: 0.48rem 0;
  border-bottom: 1px dashed var(--border-subtle);
}

.clsrow:last-child {
  border-bottom: none;
}

.clsname {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-weight: 600;
  color: var(--ink-primary);
  min-width: 0;
}

.clsname small {
  display: block;
  font-weight: 500;
  color: var(--ink-muted);
  font-size: 0.78rem;
}

.bar {
  height: 10px;
  background: var(--bg-subtle);
  border-radius: var(--radius-pill);
  overflow: hidden;
  border: 1px solid var(--border-subtle);
}

.bar > div {
  height: 100%;
  border-radius: var(--radius-pill);
  box-shadow: inset 0 0 0 1px rgba(15, 23, 42, 0.16);
  transition: width var(--transition-fast);
}

.clsval {
  text-align: right;
  color: var(--ink-secondary);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.88rem;
}

.clsval b {
  color: var(--ink-primary);
}

/* Legend */
.legend {
  display: flex;
  gap: 0.9rem 1.2rem;
  flex-wrap: wrap;
  margin: 0.6rem 0 0.1rem 0;
  padding-top: 0.55rem;
  border-top: 1px solid var(--border-subtle);
}

.legend span {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  font-size: 0.84rem;
  font-weight: 500;
  color: var(--ink-secondary);
}

/* Onboarding Steps */
.steps-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--space-3);
  margin-bottom: var(--space-4);
}

.step {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow-xs);
}

.step .n {
  width: 28px;
  height: 28px;
  border-radius: var(--radius-sm);
  background: var(--brand-tint);
  border: 1px solid var(--brand-border);
  color: var(--brand-primary);
  font-family: var(--font-mono);
  font-weight: 800;
  font-size: 0.88rem;
  display: grid;
  place-items: center;
  margin-bottom: 0.55rem;
}

.step h3 {
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--ink-primary);
  margin: 0 0 0.25rem 0;
}

.step p {
  color: var(--ink-muted);
  font-size: 0.875rem;
  line-height: 1.45;
  margin: 0;
}

/* Defect Class Guide Cards */
.defect-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: 0.95rem 1.1rem;
  box-shadow: var(--shadow-xs);
  margin-bottom: var(--space-3);
}

.defect-card h3 {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--ink-primary);
  margin: 0 0 0.35rem 0;
}

.defect-card p {
  font-size: 0.875rem;
  color: var(--ink-secondary);
  line-height: 1.5;
  margin: 0;
}

/* Active Input Banner */
.active-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: 0.65rem 1rem;
  margin-bottom: var(--space-3);
  box-shadow: var(--shadow-xs);
}

.active-bar-meta {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  flex-wrap: wrap;
  font-size: 0.88rem;
  color: var(--ink-secondary);
}

.active-bar-tag {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.18rem 0.55rem;
  border-radius: var(--radius-sm);
  background: var(--brand-tint);
  border: 1px solid var(--brand-border);
  color: var(--brand-primary);
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

/* Tabs & Interactive Controls */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.4rem;
  border-bottom: 1px solid var(--border-subtle);
  padding-bottom: 0;
}

.stTabs [data-baseweb="tab"] {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-bottom: none;
  border-radius: var(--radius-md) var(--radius-md) 0 0;
  padding: 0.55rem 1.05rem;
  font-weight: 600;
  color: var(--ink-secondary);
  min-height: 42px;
  transition: color var(--transition-fast), background-color var(--transition-fast);
}

.stTabs [data-baseweb="tab"]:hover {
  color: var(--brand-primary);
  background: var(--brand-tint);
}

.stTabs [aria-selected="true"] {
  color: var(--brand-primary) !important;
  background: var(--bg-surface) !important;
  border-color: var(--border-strong) !important;
}

[data-testid="stImage"] img {
  border-radius: var(--radius-md);
}

[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
  min-height: 40px;
  border-radius: var(--radius-md);
  font-weight: 600;
  transition: background-color var(--transition-fast), border-color var(--transition-fast), transform var(--transition-fast);
}

/* Tablet Breakpoint */
@media (max-width: 1023px) {
  .kpis {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .clsrow {
    grid-template-columns: minmax(150px, 180px) 1fr auto;
  }
  .steps-grid {
    grid-template-columns: 1fr;
  }
}

/* Mobile Breakpoint */
@media (max-width: 640px) {
  .block-container {
    padding-top: 3.75rem !important;
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
    padding-bottom: 1.75rem !important;
  }
  .hero {
    padding: 0.95rem 1.1rem;
    border-radius: var(--radius-lg);
  }
  .hero-top {
    gap: 0.75rem;
  }
  .hero-icon {
    width: 38px;
    height: 38px;
  }
  .hero h1 {
    font-size: clamp(1.2rem, 4.5vw, 1.5rem);
    line-height: 1.28;
  }
  .kpis {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-2);
  }
  .kpi {
    padding: 0.65rem 0.75rem;
  }
  .kpi .val {
    font-size: 1.3rem;
  }
  .clsrow {
    grid-template-columns: 1fr;
    gap: 0.35rem;
  }
  .clsval {
    text-align: left;
  }
  button,
  [data-testid="stBaseButton-primary"],
  [data-testid="stBaseButton-secondary"],
  [data-testid="stDownloadButton"] button {
    min-height: 44px;
  }
  .stTabs [data-baseweb="tab"] {
    padding: 0.45rem 0.75rem;
    font-size: 0.88rem;
  }
}

@media (max-width: 340px) {
  .kpis {
    grid-template-columns: 1fr;
  }
}
</style>"""

THEME_CSS = _BASE_CSS.replace("__ICON_MASK_CSS__", _ICON_MASK_CSS)


def escape_html(text: Any) -> str:
    """Escape văn bản an toàn trước khi chèn vào HTML."""
    return _html.escape("" if text is None else str(text), quote=True)


def svg_icon(name: str, size: int = 16, stroke_width: float = 2.0) -> str:
    """Trả về phần tử span dùng CSS mask-image data-URI an toàn qua DOMPurify."""
    del stroke_width
    safe_name = name if name in _SVG_PATHS else "search"
    sz_cls = f"sv-ico-{size}" if size in (12, 14, 16, 18, 22) else "sv-ico-16"
    return f'<span class="sv-ico {sz_cls} sv-ico-{safe_name}" aria-hidden="true"></span>'


# ------------------------------------------------------------------ HTML Render Helpers
def sidebar_brand_html() -> str:
    return (
        '<div class="sv-brand">'
        f'<div class="sv-brand-mark">{svg_icon("search", size=18)}</div>'
        '<div><div class="sv-brand-title">SteelVision</div>'
        '<div class="sv-brand-sub">Phân đoạn khuyết tật bề mặt thép · Severstal</div></div>'
        '</div>'
    )


def side_step_html(step_num: int, label: str) -> str:
    return (
        f'<div class="side-step"><span class="side-step-num">{int(step_num)}</span>'
        f'<span>{escape_html(label)}</span></div>'
    )


def hero_html(
    model_badge: str = "",
    device_name: str = "",
    use_tta: bool = False,
    dataset_name: str = "Severstal",
) -> str:
    del model_badge, device_name, use_tta, dataset_name
    return (
        '<div class="hero">'
        '<div class="hero-top">'
        f'<div class="hero-icon">{svg_icon("layers", size=22)}</div>'
        '<h1>Phát hiện &amp; phân loại khuyết tật bề mặt thép</h1>'
        '</div>'
        '</div>'
    )


def section_heading_html(title: str, subtitle: str = "") -> str:
    sub = f'<p class="section-sub">{escape_html(subtitle)}</p>' if subtitle else ""
    return f'<h2 class="section-h">{escape_html(title)}</h2>{sub}'


def card_title_html(
    title: str,
    subtitle: str = "",
    icon_name: str = "",
    swatch_hex: str | None = None,
    as_heading: bool = True,
) -> str:
    tag = "h3" if as_heading else "div"
    left_parts = []
    if swatch_hex:
        left_parts.append(f'<span class="swatch-dot" style="background:{escape_html(swatch_hex)}"></span>')
    if icon_name:
        left_parts.append(svg_icon(icon_name, size=16))
    left_parts.append(f'<span>{escape_html(title)}</span>')
    right = f'<span class="muted mono">{escape_html(subtitle)}</span>' if subtitle else ""
    return f'<{tag} class="card-title"><span class="card-title-left">{"".join(left_parts)}</span>{right}</{tag}>'


def active_input_bar_html(img_name: str, width: int, height: int, source_label: str) -> str:
    return (
        '<div class="active-bar">'
        '<div class="active-bar-meta">'
        f'<span class="active-bar-tag">{escape_html(source_label)}</span>'
        f'<b class="mono">{escape_html(img_name)}</b>'
        f'<span class="muted mono">{int(width)}×{int(height)} px</span>'
        '</div>'
        '</div>'
    )


def verdict_html(has_defect: bool, defect_names: str, num_regions: int, total_area: float) -> str:
    if has_defect:
        return (
            '<div class="verdict bad">'
            f'<div class="ico">{svg_icon("alert_triangle", size=18)}</div>'
            f'<div>Phát hiện khuyết tật: {escape_html(defect_names)}'
            f'<small>{int(num_regions)} vùng lỗi, chiếm {total_area:.2f}% diện tích bề mặt</small></div>'
            '</div>'
        )
    return (
        '<div class="verdict ok">'
        f'<div class="ico">{svg_icon("shield_check", size=18)}</div>'
        '<div>Không phát hiện khuyết tật'
        '<small>Bề mặt đạt yêu cầu theo mô hình hiện tại</small></div>'
        '</div>'
    )


def kpis_html(num_classes: int, num_regions: int, total_area: float, elapsed_ms: float) -> str:
    return (
        '<div class="kpis">'
        f'<div class="kpi"><div class="lbl">Số lớp lỗi</div><div class="val">{int(num_classes)}<span>/ 4</span></div></div>'
        f'<div class="kpi"><div class="lbl">Số vùng lỗi</div><div class="val">{int(num_regions)}</div></div>'
        f'<div class="kpi"><div class="lbl">Diện tích lỗi</div><div class="val">{total_area:.2f}<span>%</span></div></div>'
        f'<div class="kpi"><div class="lbl">Thời gian xử lý</div><div class="val">{elapsed_ms:.0f}<span>ms</span></div></div>'
        '</div>'
    )


def chip_html(cls_idx: int, class_full: list[str], class_hex: list[str], extra: str = "") -> str:
    label = escape_html(class_full[cls_idx])
    extra_esc = escape_html(extra) if extra else ""
    color = escape_html(class_hex[cls_idx])
    return f'<span class="chip"><i style="background:{color}"></i>{label}{extra_esc}</span>'


def _valid_class_ids(raw_val: Any, max_cls: int) -> list[int] | None:
    if not isinstance(raw_val, list):
        return None
    return [c for c in raw_val if isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= max_cls]


def gt_chips_html(
    name: str | None,
    labels: dict[str, list[int]] | Any,
    class_full: list[str],
    class_hex: list[str],
    prefix: str = "Nhãn đối chiếu (ground truth):",
) -> str:
    if not name or not isinstance(labels, dict) or name not in labels:
        return ""
    raw_cl = labels[name]
    max_cls = min(len(class_full), len(class_hex))
    valid_cl = _valid_class_ids(raw_cl, max_cls)
    if valid_cl is None:
        return ""
    if len(raw_cl) == 0:
        inner = f'<span class="chip chip-ok">{svg_icon("check", size=12)} Không lỗi</span>'
    elif not valid_cl:
        return ""
    else:
        inner = "".join(chip_html(c - 1, class_full, class_hex) for c in valid_cl)
    return f'<div style="margin-top:.45rem"><span class="muted">{escape_html(prefix)}</span> {inner}</div>'


def class_bars_html(
    info: dict,
    class_names: list[str],
    class_desc: list[str],
    class_hex: list[str],
) -> str:
    defects = info.get("defects") or {}
    areas = [defects.get(n, {}).get("area_percent", 0.0) for n in class_names]
    top = max(max(areas), 1e-9)
    rows = []
    for i, n in enumerate(class_names):
        d = defects.get(n)
        a = float(d["area_percent"]) if d else 0.0
        r = int(d["num_regions"]) if d else 0
        w = 0.0 if a == 0.0 else max(a / top * 100.0, 2.0)
        color = escape_html(class_hex[i])
        rows.append(
            f'<div class="clsrow">'
            f'<div class="clsname"><i style="background:{color}"></i><span>{escape_html(n)}<small>{escape_html(class_desc[i])}</small></span></div>'
            f'<div class="bar"><div style="width:{w:.1f}%;background:{color}"></div></div>'
            f'<div class="clsval"><b>{a:.2f}%</b> · {r} vùng</div>'
            f'</div>'
        )
    return "".join(rows)


def legend_html(class_full: list[str], class_hex: list[str]) -> str:
    items = "".join(
        f'<span><i style="background:{escape_html(h)}"></i>{escape_html(n)}</span>'
        for n, h in zip(class_full, class_hex)
    )
    return f'<div class="legend">{items}</div>'


def workflow_steps_html(steps: list[tuple[str, str]]) -> str:
    cards = []
    for i, (title, desc) in enumerate(steps, 1):
        cards.append(
            f'<div class="step"><div class="n">{i}</div>'
            f'<h3>{escape_html(title)}</h3><p>{escape_html(desc)}</p></div>'
        )
    return f'<div class="steps-grid">{"".join(cards)}</div>'


def model_card_header_html(display_name: str, ms: float, miou_text: str) -> str:
    return (
        '<h3 class="card-title">'
        f'<span class="card-title-left">{svg_icon("cpu", size=16)}<span>{escape_html(display_name)}</span></span>'
        f'<span class="muted mono">{svg_icon("clock", size=14)} {ms:.0f} ms · mIoU test {escape_html(miou_text)}</span>'
        '</h3>'
    )


def defect_class_card_html(title: str, desc: str, color_hex: str) -> str:
    return (
        '<div class="defect-card">'
        f'<h3><span class="swatch-dot" style="background:{escape_html(color_hex)}"></span>{escape_html(title)}</h3>'
        f'<p>{escape_html(desc)}</p>'
        '</div>'
    )


# ------------------------------------------------------------------ Pure Logic Helpers
def image_digest(data: bytes) -> str:
    """Tính SHA-256 hex digest của buffer ảnh hoặc mô hình."""
    return hashlib.sha256(data).hexdigest()


def safe_thumb(path_str: str, size: tuple[int, int] = (800, 128)) -> np.ndarray | None:
    """Đọc và tạo ảnh thu nhỏ RGB an toàn; trả về None nếu file lỗi/không đọc được."""
    img = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def rgb_to_data_uri(rgb: np.ndarray, ext: str = ".png", jpeg_quality: int = 90) -> str:
    """Mã hóa mảng RGB thành data URI để trình duyệt hiển thị trực tiếp không qua /media/."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr_to_data_uri(bgr, ext=ext, jpeg_quality=jpeg_quality)


def bgr_to_data_uri(bgr: np.ndarray, ext: str = ".png", jpeg_quality: int = 90) -> str:
    """Mã hóa mảng BGR thành data URI (PNG hoặc JPEG) để tránh lỗi 404 /media/ khi rerun."""
    norm_ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if norm_ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(norm_ext, bgr, params)
    if not ok:
        return ""
    mime = "image/jpeg" if norm_ext in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def thumb_data_uri(path_str: str, size: tuple[int, int] = (800, 128), quality: int = 86) -> str | None:
    """Tạo JPEG data URI cho ảnh mẫu thu nhỏ; trả về None nếu file không đọc được."""
    rgb = safe_thumb(path_str, size=size)
    if rgb is None:
        return None
    uri = rgb_to_data_uri(rgb, ext=".jpg", jpeg_quality=quality)
    return uri or None


def filter_samples(samples: list[Path], labels: dict[str, list[int]] | Any, mode: str) -> list[Path]:
    """Lọc danh sách ảnh mẫu theo trạng thái lỗi hoặc Class 1..4, an toàn trước dữ liệu lỗi."""
    labels_dict = labels if isinstance(labels, dict) else {}
    if mode == "Tất cả":
        return list(samples)
    if mode == "Có lỗi":
        out = []
        for p in samples:
            valid = _valid_class_ids(labels_dict.get(p.name), 4)
            if valid:
                out.append(p)
        return out
    if mode == "Không lỗi":
        out = []
        for p in samples:
            raw_val = labels_dict.get(p.name)
            if isinstance(raw_val, list) and len(raw_val) == 0:
                out.append(p)
        return out
    if mode.startswith("Class "):
        try:
            cls_num = int(mode.split()[-1])
        except ValueError:
            return list(samples)
        if not (1 <= cls_num <= 4):
            return []
        out = []
        for p in samples:
            valid = _valid_class_ids(labels_dict.get(p.name), 4)
            if valid and cls_num in valid:
                out.append(p)
        return out
    return list(samples)


def build_mask_rgb(
    label: np.ndarray,
    palette_rgb: list[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Tạo ảnh bản đồ mask RGB (nền xám đậm (15,23,42) cho nhãn 0, màu lớp cho 1..4)."""
    palette = DEFAULT_PALETTE_RGB if palette_rgb is None else palette_rgb
    h, w = label.shape[:2]
    out = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)
    for c, rgb in enumerate(palette, start=1):
        mask = label == c
        if mask.any():
            out[mask] = np.asarray(rgb, dtype=np.uint8)
    return out


def regions_table(
    regions: list[dict],
    mm_per_px: float = 0.0,
    class_full: list[str] | None = None,
) -> pd.DataFrame:
    """Chuyển danh sách vùng lỗi từ measure_regions thành DataFrame hiển thị/xuất CSV."""
    labels_full = DEFAULT_CLASS_FULL if class_full is None else class_full
    rows = []
    for r in regions:
        c_idx = int(r["cls"])
        cls_label = labels_full[c_idx] if 0 <= c_idx < len(labels_full) else f"Class {c_idx + 1}"
        row: dict[str, Any] = {
            "#": r["id"],
            "Loại lỗi": cls_label,
            "Độ tin cậy (%)": round(r["conf"], 1) if r.get("conf") is not None else None,
            "Dài (px)": round(r["length"]),
            "Rộng (px)": round(r["width"]),
            "Diện tích (px²)": r["area"],
        }
        if mm_per_px > 0:
            row.update(
                {
                    "Dài (mm)": round(r["length_mm"], 1),
                    "Rộng (mm)": round(r["width_mm"], 1),
                    "Diện tích (mm²)": round(r["area_mm2"], 1),
                }
            )
        row.update(
            {
                "Hướng": r["orient"],
                "Vị trí x, y": f'{r["x"]}, {r["y"]}',
                "Khung w×h": f'{r["w"]}×{r["h"]}',
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def stats_table(
    info: dict,
    class_names: list[str] | None = None,
    class_full: list[str] | None = None,
) -> pd.DataFrame:
    """Tạo bảng thống kê tổng hợp theo 4 lớp khuyết tật."""
    names = DEFAULT_CLASS_NAMES if class_names is None else class_names
    labels_full = DEFAULT_CLASS_FULL if class_full is None else class_full
    defects = info.get("defects") or {}
    rows = []
    for idx, name in enumerate(names):
        d = defects.get(name)
        cls_label = labels_full[idx] if idx < len(labels_full) else name
        rows.append(
            {
                "Lớp": cls_label,
                "Số điểm ảnh": d["pixels"] if d else 0,
                "Diện tích (%)": d["area_percent"] if d else 0.0,
                "Số vùng lỗi": d["num_regions"] if d else 0,
            }
        )
    return pd.DataFrame(rows)


def build_export_payload(
    image_name: str,
    model_id: str,
    tta: bool,
    summary: dict,
    regions: list[dict],
    class_full: list[str] | None = None,
) -> dict:
    """Tạo JSON payload giữ nguyên schema top-level: image, model, tta, has_defect, defects, regions."""
    labels_full = DEFAULT_CLASS_FULL if class_full is None else class_full
    counts_by_cls: dict[int, int] = {}
    for r in regions:
        c_idx = int(r["cls"])
        counts_by_cls[c_idx] = counts_by_cls.get(c_idx, 0) + 1

    defects_copy: dict[str, dict] = {}
    for cls_name, cls_info in (summary.get("defects") or {}).items():
        entry = dict(cls_info)
        matched_idx: int | None = None
        for i, full_label in enumerate(labels_full):
            if full_label == cls_name or full_label.startswith(f"{cls_name} "):
                matched_idx = i
                break
        if matched_idx is not None:
            entry["num_regions"] = counts_by_cls.get(matched_idx, 0)
        defects_copy[cls_name] = entry

    formatted_regions = [
        {
            **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()},
            "class": labels_full[r["cls"]] if 0 <= int(r["cls"]) < len(labels_full) else f"Class {int(r['cls']) + 1}",
        }
        for r in regions
    ]
    return {
        "image": image_name,
        "model": model_id,
        "tta": bool(tta),
        "has_defect": bool(summary.get("has_defect")),
        "defects": defects_copy,
        "regions": formatted_regions,
    }
