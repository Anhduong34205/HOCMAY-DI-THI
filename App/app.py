"""Ứng dụng SteelVision: phát hiện và phân đoạn khuyết tật bề mặt thép.

Chạy:  streamlit run app.py
Đặt các file mô hình (model_<ID>_torchscript.pt, model_B2.pt, kèm model_<ID>_config.json nếu có) vào thư mục models/.
"""
from __future__ import annotations

import json
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from measure import annotate, measure_regions, zoom_crop
from model_loader import LoadedModel, discover_models, display_name_for, load_model
from predict import CLASS_NAMES, PALETTE_RGB, overlay, predict, summarize
from ui_theme import (
    CLASS_DESC,
    CLASS_LONG,
    SAMPLE_FILTER_MODES,
    THEME_CSS,
    active_input_bar_html,
    bgr_to_data_uri,
    build_export_payload,
    build_mask_rgb,
    card_title_html,
    chip_html,
    class_bars_html,
    defect_class_card_html,
    escape_html,
    filter_samples,
    gt_chips_html,
    hero_html,
    image_digest,
    kpis_html,
    legend_html,
    model_card_header_html,
    regions_table,
    rgb_to_data_uri,
    section_heading_html,
    side_step_html,
    sidebar_brand_html,
    stats_table,
    thumb_data_uri,
    verdict_html,
    workflow_steps_html,
)

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
SAMPLES_DIR = APP_DIR / "samples"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
NO_SAMPLE = "(không dùng)"
MAX_INFER_CACHE = 24
CLASS_HEX = ["#%02x%02x%02x" % tuple(c) for c in PALETTE_RGB]
# Severstal chỉ đánh số lớp, không công bố tên gọi. Mô tả dựa theo hình thái quan sát được (Chương 2 của báo cáo).
CLASS_FULL = [f"{n} · {d}" for n, d in zip(CLASS_NAMES, CLASS_DESC)]

st.set_page_config(
    page_title="SteelVision · Phát hiện khuyết tật bề mặt thép",
    page_icon=":material/search:",
    layout="wide",
)
st.html(THEME_CSS)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ Tiện ích & Cache
@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_model(path_str: str, mtime: float) -> LoadedModel:
    lm = load_model(path_str, DEVICE)
    # Chạy nháp một lần để khởi tạo bộ nhớ/luồng: thời gian hiển thị sau đó không bị tính cả bước khởi động.
    warm = np.random.default_rng(0).integers(0, 255, (256, 1600, 3), dtype=np.uint8)
    for _ in range(2):  # TorchScript tối ưu đồ thị sau ~2 lần chạy
        predict(lm.module, warm, DEVICE)
    return lm


@st.cache_data
def sample_labels() -> dict[str, list[int]]:
    p = SAMPLES_DIR / "labels.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, list[int]] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, list):
            cleaned[k] = [c for c in v if isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= 4]
    return cleaned


@st.cache_data
def cached_thumb_uri(path_str: str) -> str | None:
    return thumb_data_uri(path_str)


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def fmt(v, pattern: str = "{:.4f}", empty: str = "--") -> str:
    return pattern.format(v) if isinstance(v, (int, float)) and v is not None else empty


def png_bytes(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    return buf.tobytes() if ok else b""


def cached_inference(
    lm: LoadedModel,
    bgr: np.ndarray,
    img_hash: str,
    tta: bool,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Trả về (mask nhãn, thời gian ms, bản đồ độ tin cậy 0..1)."""
    cache: OrderedDict = st.session_state["infer_cache"]
    key = (str(lm.path), float(lm.path.stat().st_mtime), img_hash, bool(tta), "conf")
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    t0 = time.perf_counter()
    label, conf = predict(lm.module, bgr, DEVICE, tta=tta, return_conf=True)
    ms = (time.perf_counter() - t0) * 1000.0
    cache[key] = (label, ms, conf)
    while len(cache) > MAX_INFER_CACHE:
        cache.popitem(last=False)
    return label, ms, conf


# ------------------------------------------------------------------ Trạng thái & Callbacks
samples = (
    sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES)
    if SAMPLES_DIR.is_dir()
    else []
)
sample_names = [p.name for p in samples]

if "sample_sel" not in st.session_state or (
    st.session_state["sample_sel"] != NO_SAMPLE and st.session_state["sample_sel"] not in sample_names
):
    st.session_state["sample_sel"] = NO_SAMPLE
if "img_upload_nonce" not in st.session_state:
    st.session_state["img_upload_nonce"] = 0
if "active_source" not in st.session_state:
    st.session_state["active_source"] = None
if "sample_filter" not in st.session_state:
    st.session_state["sample_filter"] = "Tất cả"
if "infer_cache" not in st.session_state:
    st.session_state["infer_cache"] = OrderedDict()
if "cmp_cache" not in st.session_state:
    st.session_state["cmp_cache"] = {}
if "uploaded_model_hashes" not in st.session_state:
    st.session_state["uploaded_model_hashes"] = {}


def pick_sample(name: str) -> None:
    st.session_state["sample_sel"] = name
    st.session_state["active_source"] = "sample"
    st.session_state["img_upload_nonce"] += 1


def clear_input() -> None:
    st.session_state["sample_sel"] = NO_SAMPLE
    st.session_state["active_source"] = None
    st.session_state["img_upload_nonce"] += 1


def on_sample_selectbox_change() -> None:
    if st.session_state["sample_sel"] != NO_SAMPLE:
        st.session_state["active_source"] = "sample"
        st.session_state["img_upload_nonce"] += 1
    elif st.session_state.get("active_source") == "sample":
        st.session_state["active_source"] = None


# ------------------------------------------------------------------ Thanh bên
st.sidebar.html(sidebar_brand_html())

st.sidebar.html(side_step_html(1, "Mô hình"))
available = discover_models(MODELS_DIR)
model_slot = st.sidebar.container()
with st.sidebar.expander("Dùng file mô hình khác"):
    uploaded_model = st.file_uploader("Tải file mô hình (.pt)", type=["pt"], key="model_upload")

if uploaded_model is not None:
    safe_model_name = Path(uploaded_model.name).name
    raw_model_bytes = uploaded_model.getvalue()
    model_hash = image_digest(raw_model_bytes)
    tmp_dir = Path(tempfile.gettempdir()) / "steel_app_models"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / safe_model_name
    known_hashes: dict[str, str] = st.session_state["uploaded_model_hashes"]
    existing_hash = known_hashes.get(str(tmp_path))
    if existing_hash is None and tmp_path.is_file():
        existing_hash = image_digest(tmp_path.read_bytes())
        known_hashes[str(tmp_path)] = existing_hash
    if not tmp_path.is_file() or existing_hash != model_hash:
        tmp_path.write_bytes(raw_model_bytes)
        known_hashes[str(tmp_path)] = model_hash
    available = {f"{safe_model_name} (tải lên)": tmp_path, **available}

if not available:
    model_slot.error("Chưa có mô hình. Chép file model_<ID>_torchscript.pt vào thư mục models/.")
    model_key = None
else:
    model_labels = {k: display_name_for(v, k) for k, v in available.items()}
    model_key = model_slot.selectbox(
        "Chọn mô hình",
        list(available),
        index=0,
        format_func=lambda k: model_labels.get(k, k),
        label_visibility="collapsed",
    )

st.sidebar.html(side_step_html(2, "Ảnh đầu vào"))
uploader_key = f"img_upload_{st.session_state['img_upload_nonce']}"
uploaded_img = st.sidebar.file_uploader("Tải ảnh bề mặt thép", type=IMAGE_TYPES, key=uploader_key)
if samples:
    st.sidebar.selectbox(
        "Hoặc chọn ảnh mẫu",
        [NO_SAMPLE] + sample_names,
        key="sample_sel",
        on_change=on_sample_selectbox_change,
    )
if uploaded_img is not None or st.session_state["sample_sel"] != NO_SAMPLE:
    st.sidebar.button(
        "Xóa ảnh / Về thư viện mẫu",
        on_click=clear_input,
        width="stretch",
        key="sidebar_clear_btn",
    )

st.sidebar.html(side_step_html(3, "Tùy chọn hiển thị & đo lường"))
use_tta = st.sidebar.toggle("TTA lật ảnh (chính xác hơn, chậm ~4×)", value=False)
alpha = st.sidebar.slider("Độ đậm lớp màu", 0.10, 0.90, 0.45, 0.05)
show_boxes = st.sidebar.toggle("Đánh số & khung vùng lỗi", value=True)
with st.sidebar.expander("Hiệu chuẩn & Lọc nhiễu"):
    min_px = st.number_input(
        "Bỏ qua vùng nhỏ hơn (px²)",
        0,
        5000,
        30,
        10,
        help="Vùng quá nhỏ thường là nhiễu của mô hình.",
    )
    mm_per_px = st.number_input(
        "Tỉ lệ mm / điểm ảnh",
        0.0,
        10.0,
        0.0,
        0.01,
        format="%.3f",
        help="Bộ dữ liệu Severstal không công bố tỉ lệ này. Để 0 thì chỉ đo bằng điểm ảnh; nhập tỉ lệ của camera thật để quy ra mm.",
    )

lm: LoadedModel | None = None
if model_key is not None:
    model_path = available[model_key]
    try:
        lm = get_model(str(model_path), model_path.stat().st_mtime)
    except Exception as exc:
        st.sidebar.error(f"Không nạp được mô hình: {exc}")

# ------------------------------------------------------------------ Giải quyết đầu vào hiện tại
img_bytes: bytes | None = None
img_name: str | None = None
source_label = "Ảnh mẫu"

if uploaded_img is not None:
    img_bytes = uploaded_img.getvalue()
    img_name = Path(uploaded_img.name).name
    st.session_state["active_source"] = "upload"
    source_label = "Ảnh tải lên"
elif st.session_state["sample_sel"] != NO_SAMPLE:
    sample_file = SAMPLES_DIR / st.session_state["sample_sel"]
    if sample_file.is_file():
        img_bytes = sample_file.read_bytes()
        img_name = sample_file.name
        st.session_state["active_source"] = "sample"
        source_label = "Ảnh mẫu"

bgr = decode_image(img_bytes) if img_bytes is not None else None
img_hash = image_digest(img_bytes) if img_bytes is not None else ""

# ------------------------------------------------------------------ Phần đầu trang
st.html(hero_html())


def welcome() -> None:
    st.html(section_heading_html("Quy trình kiểm tra 3 bước"))
    steps = [
        ("Chọn mô hình", "MAIN (YOLO11s + Swin-Tiny + SE), B1 hoặc B2 ở thanh bên trái."),
        ("Chọn hoặc tải ảnh", "Tải ảnh bề mặt thép (JPG/PNG/BMP) hoặc chọn một ảnh mẫu bên dưới."),
        ("Phân tích & xuất báo cáo", "Xem bản đồ khuyết tật, phóng to từng vùng, đo kích thước và xuất PNG/JSON/CSV."),
    ]
    st.html(workflow_steps_html(steps))

    st.html(
        section_heading_html(
            "Thư viện ảnh mẫu Severstal",
            "Lọc theo trạng thái lỗi hoặc loại khuyết tật, sau đó bấm «Phân tích ảnh này». Nhãn đối chiếu chỉ dùng để tham khảo.",
        )
    )
    if not samples:
        st.info(
            "Chưa có ảnh mẫu trong thư mục `samples/`. Hãy tải ảnh bề mặt thép (JPG, JPEG, PNG, BMP) ở thanh bên trái để bắt đầu."
        )
        return

    filter_mode = st.radio(
        "Lọc ảnh mẫu",
        SAMPLE_FILTER_MODES,
        horizontal=True,
        key="sample_filter",
    )
    labels_map = sample_labels()
    filtered = filter_samples(samples, labels_map, filter_mode)
    st.caption(f"Hiển thị {len(filtered)}/{len(samples)} ảnh mẫu ({filter_mode}).")

    if not filtered:
        st.info(f"Không có ảnh mẫu nào khớp bộ lọc «{filter_mode}».")
        return

    grid = st.columns(2)
    for idx, p in enumerate(filtered):
        with grid[idx % 2]:
            with st.container(border=True):
                thumb_uri = cached_thumb_uri(str(p))
                if thumb_uri is not None:
                    st.image(thumb_uri, width="stretch")
                else:
                    st.warning(f"Không đọc được ảnh xem trước `{p.name}`.")

                cl = labels_map.get(p.name)
                if isinstance(cl, list):
                    valid_cl = [c for c in cl if isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= len(CLASS_FULL)]
                    if len(cl) == 0:
                        tag = '<span class="chip chip-ok">Không lỗi</span>'
                    else:
                        tag = "".join(chip_html(c - 1, CLASS_FULL, CLASS_HEX) for c in valid_cl)
                else:
                    tag = ""

                col_info, col_btn = st.columns([2.7, 1.4])
                col_info.html(f'<div><code class="mono">{escape_html(p.name)}</code></div><div style="margin-top:.3rem">{tag}</div>')
                col_btn.button(
                    "Phân tích ảnh này",
                    key=f"try_{p.name}",
                    on_click=pick_sample,
                    args=(p.name,),
                    type="primary",
                    width="stretch",
                )


tab_seg, tab_cmp, tab_help = st.tabs(["Phân đoạn", "So sánh mô hình", "Hướng dẫn"])

with tab_seg:
    if img_bytes is not None and bgr is None:
        st.error(f"Không đọc được ảnh `{img_name}`. Vui lòng chọn file JPG, JPEG, PNG hoặc BMP hợp lệ.")
        st.button("Xóa ảnh lỗi / Thử lại", on_click=clear_input, type="primary", key="corrupt_reset_btn")
    elif lm is None:
        st.info("Chọn hoặc tải lên một file mô hình (.pt) ở thanh bên trái để bắt đầu phân đoạn.")
    elif bgr is None:
        welcome()
    else:
        assert img_name is not None
        bar_left, bar_right = st.columns([3.0, 1.35])
        with bar_left:
            st.html(active_input_bar_html(img_name, bgr.shape[1], bgr.shape[0], source_label))
        with bar_right:
            st.button(
                "Xóa ảnh / Về thư viện mẫu",
                on_click=clear_input,
                width="stretch",
                key="main_clear_btn",
            )

        if samples:
            with st.expander("Chuyển nhanh ảnh mẫu khác"):
                labels_quick = sample_labels()
                q_cols = st.columns(3)
                for idx, sp in enumerate(samples):
                    cl = labels_quick.get(sp.name)
                    tag = f"Class {','.join(str(c) for c in cl)}" if cl else "Không lỗi"
                    with q_cols[idx % 3]:
                        st.button(
                            f"{sp.name} · {tag}",
                            key=f"quick_{sp.name}",
                            on_click=pick_sample,
                            args=(sp.name,),
                            width="stretch",
                        )

        with st.spinner("Đang nhận diện khuyết tật..."):
            label, ms, conf_map = cached_inference(lm, bgr, img_hash, use_tta)

        summary = summarize(label)
        regions = measure_regions(label, int(min_px), float(mm_per_px), conf_map)
        info = build_export_payload(img_name, lm.model_id, use_tta, summary, regions, CLASS_FULL)

        result = overlay(bgr, label, alpha=alpha)
        if show_boxes:
            result = annotate(result, regions)
        total_area = sum(d["area_percent"] for d in info["defects"].values())

        st.html(section_heading_html("Kết quả kiểm tra bề mặt"))
        if info["has_defect"]:
            defect_names = ", ".join(CLASS_FULL[CLASS_NAMES.index(n)] for n in info["defects"])
            st.html(verdict_html(True, defect_names, len(regions), total_area))
        else:
            st.html(verdict_html(False, "", 0, 0.0))

        st.html(kpis_html(len(info["defects"]), len(regions), total_area, ms))

        with st.container(border=True):
            view_mode = st.radio(
                "Chế độ hiển thị",
                ["Xếp dọc", "Song song", "Chỉ kết quả", "Bản đồ mask"],
                horizontal=True,
                key="inspection_view_mode",
            )
            labels_map = sample_labels()
            gt_html = gt_chips_html(img_name, labels_map, CLASS_FULL, CLASS_HEX) if img_name in labels_map else ""
            orig_uri = bgr_to_data_uri(bgr, ext=".jpg", jpeg_quality=92)
            res_uri = bgr_to_data_uri(result, ext=".png")

            if view_mode == "Xếp dọc":
                st.html(card_title_html("Ảnh gốc", f"{img_name} · {bgr.shape[1]}×{bgr.shape[0]} px", icon_name="image"))
                st.image(orig_uri, width="stretch")
                if gt_html:
                    st.html(gt_html)
                st.html(
                    card_title_html(
                        "Kết quả phân đoạn",
                        f"{lm.display_name}{' · TTA' if use_tta else ''}",
                        icon_name="layers",
                    )
                )
                st.image(res_uri, width="stretch")
            elif view_mode == "Song song":
                col_orig, col_res = st.columns(2)
                with col_orig:
                    st.html(card_title_html("Ảnh gốc", f"{bgr.shape[1]}×{bgr.shape[0]} px", icon_name="image"))
                    st.image(orig_uri, width="stretch")
                    if gt_html:
                        st.html(gt_html)
                with col_res:
                    st.html(
                        card_title_html(
                            "Kết quả phân đoạn",
                            f"{lm.display_name}{' · TTA' if use_tta else ''}",
                            icon_name="layers",
                        )
                    )
                    st.image(res_uri, width="stretch")
            elif view_mode == "Chỉ kết quả":
                st.html(
                    card_title_html(
                        "Kết quả phân đoạn",
                        f"{lm.display_name}{' · TTA' if use_tta else ''}",
                        icon_name="layers",
                    )
                )
                st.image(res_uri, width="stretch")
                if gt_html:
                    st.html(gt_html)
            else:
                mask_rgb = build_mask_rgb(label, PALETTE_RGB)
                mask_uri = rgb_to_data_uri(mask_rgb, ext=".png")
                col_mask, col_over = st.columns(2)
                with col_mask:
                    st.html(card_title_html("Bản đồ mask thuần", "Nền xám đậm · 4 lớp lỗi", icon_name="layers"))
                    st.image(mask_uri, width="stretch")
                with col_over:
                    st.html(card_title_html("Kết quả chồng ảnh", f"alpha = {alpha:.2f}", icon_name="image"))
                    st.image(res_uri, width="stretch")
                if gt_html:
                    st.html(gt_html)

            st.html(legend_html(CLASS_FULL, CLASS_HEX))

        if regions:
            with st.container(border=True):
                n_show = min(len(regions), 12)
                st.html(
                    card_title_html(
                        "Phóng to vùng lỗi",
                        f"{n_show}/{len(regions)} vùng lớn nhất · trái: ảnh gốc, phải: vùng khoanh",
                        icon_name="zoom_in",
                    )
                )
                zcols = st.columns(2)
                over_plain = overlay(bgr, label, alpha=alpha)
                for j, r in enumerate(regions[:n_show]):
                    crop, scale_k = zoom_crop(bgr, over_plain, r)
                    if mm_per_px > 0:
                        dim = f'{r["length_mm"]:.1f} × {r["width_mm"]:.1f} mm · {r["area_mm2"]:.1f} mm²'
                    else:
                        dim = f'{r["length"]:.0f} × {r["width"]:.0f} px · {r["area"]:,} px²'.replace(",", ".")
                    with zcols[j % 2]:
                        with st.container(border=True):
                            st.html(
                                card_title_html(
                                    f'#{r["id"]} · {CLASS_FULL[r["cls"]]} · tin cậy {r["conf"]:.0f}%',
                                    f"×{scale_k:.1f}",
                                    swatch_hex=CLASS_HEX[r["cls"]],
                                )
                            )
                            st.image(bgr_to_data_uri(crop, ext=".png"), width="stretch")
                            st.html(
                                f'<div class="muted">Độ tin cậy: <b class="mono" style="color:var(--ink-primary)">{r["conf"]:.1f}%</b> · '
                                f'Dài × rộng: <b class="mono" style="color:var(--ink-primary)">{escape_html(dim)}</b> '
                                f'· hướng {escape_html(r["orient"])} · vị trí <span class="mono">({r["x"]}, {r["y"]})</span></div>'
                            )
                            st.download_button(
                                "Tải ảnh phóng to",
                                png_bytes(crop),
                                f'{Path(img_name).stem}_vung{r["id"]}.png',
                                "image/png",
                                key=f'dlz_{r["id"]}',
                            )

        regions_df = regions_table(regions, float(mm_per_px), CLASS_FULL)
        with st.container(border=True):
            unit = "mm" if mm_per_px > 0 else "px"
            if regions:
                biggest = regions[0]
                big_len = biggest["length_mm"] if mm_per_px > 0 else biggest["length"]
                big_wid = biggest["width_mm"] if mm_per_px > 0 else biggest["width"]
                st.html(
                    card_title_html(
                        "Kích thước từng vùng lỗi",
                        f"{len(regions)} vùng · lớn nhất #{biggest['id']} ({big_len:.0f}×{big_wid:.0f} {unit})",
                        icon_name="table",
                    )
                )
                st.dataframe(
                    regions_df,
                    hide_index=True,
                    width="stretch",
                    height=min(38 + 35 * len(regions), 420),
                )
                st.caption(
                    f"Đo trên ảnh gốc {bgr.shape[1]}×{bgr.shape[0]} px. Dài/rộng lấy theo hình chữ nhật xoay nhỏ nhất "
                    "bao vùng lỗi; số # khớp với số trên ảnh kết quả. "
                    + (
                        "Quy đổi mm theo tỉ lệ bạn nhập."
                        if mm_per_px > 0
                        else "Muốn ra mm hãy nhập tỉ lệ mm/điểm ảnh ở thanh bên (Severstal không cung cấp tỉ lệ này)."
                    )
                )
            else:
                st.html(card_title_html("Kích thước từng vùng lỗi", icon_name="table"))
                st.caption("Không có vùng lỗi nào vượt ngưỡng diện tích tối thiểu.")

        left_col, right_col = st.columns([1.6, 1.0])
        with left_col:
            with st.container(border=True):
                st.html(
                    card_title_html("Thống kê theo lớp", icon_name="sliders")
                    + class_bars_html(info, CLASS_NAMES, CLASS_DESC, CLASS_HEX)
                )
        with right_col:
            with st.container(border=True):
                st.html(card_title_html("Xuất báo cáo", icon_name="download"))
                stem = Path(img_name).stem
                st.download_button(
                    "Tải ảnh kết quả (PNG)",
                    png_bytes(result),
                    f"{stem}_{lm.model_id}_overlay.png",
                    "image/png",
                    width="stretch",
                    key="dl_overlay_png",
                )
                st.download_button(
                    "Tải báo cáo JSON",
                    json.dumps(info, ensure_ascii=False, indent=2).encode("utf-8"),
                    f"{stem}_{lm.model_id}.json",
                    "application/json",
                    width="stretch",
                    key="dl_report_json",
                )
                if regions:
                    st.download_button(
                        "Tải bảng vùng lỗi (CSV)",
                        regions_df.to_csv(index=False).encode("utf-8-sig"),
                        f"{stem}_{lm.model_id}_regions.csv",
                        "text/csv",
                        width="stretch",
                        key="dl_regions_csv",
                    )
                else:
                    st.caption("Không có vùng lỗi để xuất CSV.")
                with st.expander("Xem bảng thống kê theo lớp"):
                    st.dataframe(stats_table(info, CLASS_NAMES, CLASS_FULL), hide_index=True, width="stretch")

with tab_cmp:
    st.html(
        section_heading_html(
            "So sánh các mô hình",
            "Chạy cùng một ảnh qua toàn bộ mô hình trong thư mục models/ để đối chiếu tốc độ và kết quả phân đoạn.",
        )
    )
    all_models = discover_models(MODELS_DIR)
    if img_bytes is not None and bgr is None:
        st.error(f"Không đọc được ảnh `{img_name}`. Hãy xóa ảnh lỗi ở thẻ Phân đoạn hoặc thanh bên trái.")
    elif bgr is None:
        st.info("Chọn ảnh ở thanh bên trái (hoặc bấm «Phân tích ảnh này» ở thẻ Phân đoạn) để so sánh các mô hình.")
    elif len(all_models) < 2:
        st.info("Cần ít nhất hai mô hình trong thư mục `models/` để so sánh.")
    else:
        assert img_name is not None
        with st.container(border=True):
            st.html(card_title_html("Ảnh gốc đang đối chiếu", f"{img_name} · {bgr.shape[1]}×{bgr.shape[0]} px", icon_name="image"))
            st.image(bgr_to_data_uri(bgr, ext=".jpg", jpeg_quality=92), width="stretch")
            labels_cmp = sample_labels()
            if img_name in labels_cmp:
                st.html(gt_chips_html(img_name, labels_cmp, CLASS_FULL, CLASS_HEX))

        model_sig = tuple((mid, str(p), float(p.stat().st_mtime)) for mid, p in all_models.items())
        cmp_key = (img_hash, bool(use_tta), model_sig)

        run_cmp = st.button("Chạy so sánh tất cả mô hình", type="primary", key="run_cmp_btn")
        if run_cmp:
            items = []
            rows = []
            for mid, m_path in all_models.items():
                try:
                    m_obj = get_model(str(m_path), m_path.stat().st_mtime)
                except Exception as exc:
                    st.warning(f"{mid}: không nạp được ({exc})")
                    continue
                with st.spinner(f"Đang chạy {m_obj.display_name}..."):
                    lab, cmp_ms, _ = cached_inference(m_obj, bgr, img_hash, use_tta)
                inf = summarize(lab)
                items.append(
                    {
                        "model_id": mid,
                        "display_name": m_obj.display_name,
                        "label": lab,
                        "ms": cmp_ms,
                        "miou": fmt(m_obj.metrics.get("test_miou_4class")),
                        "summary": inf,
                    }
                )
                row = {
                    "Mô hình": m_obj.display_name,
                    "Thời gian (ms)": round(cmp_ms, 1),
                    "mIoU test": m_obj.metrics.get("test_miou_4class"),
                }
                for idx_cls, cls_name in enumerate(CLASS_NAMES):
                    row[f"C{idx_cls + 1} (%)"] = inf["defects"].get(cls_name, {}).get("area_percent", 0.0)
                rows.append(row)
            st.session_state["cmp_cache"] = {"key": cmp_key, "items": items, "rows": rows}

        cached_cmp = st.session_state.get("cmp_cache") or {}
        if cached_cmp.get("key") == cmp_key:
            for item in cached_cmp["items"]:
                inf = item["summary"]
                found = (
                    "".join(chip_html(CLASS_NAMES.index(n), CLASS_FULL, CLASS_HEX) for n in inf["defects"])
                    or '<span class="chip chip-ok">Không lỗi</span>'
                )
                with st.container(border=True):
                    st.html(model_card_header_html(item["display_name"], item["ms"], item["miou"]))
                    st.image(bgr_to_data_uri(overlay(bgr, item["label"], alpha=alpha), ext=".png"), width="stretch")
                    st.html(f'<div style="margin-top:.45rem"><span class="muted">Dự đoán:</span> {found}</div>')
            st.html(legend_html(CLASS_FULL, CLASS_HEX))
            with st.container(border=True):
                st.html(card_title_html("Bảng so sánh diện tích lỗi dự đoán", icon_name="table"))
                st.dataframe(pd.DataFrame(cached_cmp["rows"]), hide_index=True, width="stretch")
        else:
            model_list = ", ".join(all_models.keys())
            st.info(
                f"Sẵn sàng so sánh {len(all_models)} mô hình ({model_list}) trên ảnh `{img_name}`. "
                "Bấm «Chạy so sánh tất cả mô hình» ở trên để bắt đầu."
            )

with tab_help:
    st.html(section_heading_html("Hướng dẫn & Phân loại khuyết tật"))
    col_guide, col_pipe = st.columns(2)
    with col_guide:
        with st.container(border=True):
            st.html(card_title_html("Cách sử dụng", icon_name="book_open"))
            st.markdown(
                "1. Chọn mô hình ở thanh bên trái (`models/`), hoặc tải lên một file `.pt` tùy chọn.\n"
                "2. Tải ảnh bề mặt thép (JPG, JPEG, PNG, BMP) hoặc chọn một ảnh mẫu Severstal.\n"
                "3. Xem kết quả ở thẻ **Phân đoạn**: chuyển đổi chế độ hiển thị, phóng to vùng lỗi, và tải PNG / JSON / CSV.\n"
                "4. Mở thẻ **So sánh mô hình** và bấm nút chạy để đối chiếu trực tiếp các mô hình trên cùng một ảnh."
            )
    with col_pipe:
        with st.container(border=True):
            st.html(card_title_html("Quy trình xử lý ảnh", icon_name="layers"))
            st.markdown(
                "Ảnh được chuyển từ BGR sang RGB, thu phóng về **256×800** và chuẩn hóa theo thống kê ImageNet. "
                "Mô hình dự đoán **5 kênh** (nền + 4 lớp lỗi); nhãn mỗi điểm ảnh lấy theo `argmax`, sau đó "
                "phóng về kích thước gốc bằng phép nội suy gần nhất (`INTER_NEAREST`). "
                "Bật **TTA** để lấy trung bình xác suất trên 4 bản lật ảnh. "
                "**Độ tin cậy** của mỗi vùng lỗi là xác suất softmax trung bình của lớp được dự đoán trên các điểm ảnh "
                "thuộc vùng đó (tương tự điểm confidence của YOLO phát hiện đối tượng)."
            )
            st.html(legend_html(CLASS_FULL, CLASS_HEX))

    st.html(section_heading_html("Bốn loại khuyết tật Severstal"))
    d_cols = st.columns(2)
    for i in range(4):
        with d_cols[i % 2]:
            st.html(defect_class_card_html(CLASS_FULL[i], CLASS_LONG[i], CLASS_HEX[i]))
    st.caption(
        "Ban tổ chức Severstal chỉ đánh số lớp 1–4, không công bố tên gọi chính thức. "
        "Tên trên là mô tả theo hình thái quan sát được trên ảnh có nhãn, thống nhất với Chương 2 của báo cáo."
    )
