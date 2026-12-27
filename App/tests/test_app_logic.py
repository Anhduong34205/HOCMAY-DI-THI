"""Black-box unit and integration tests for SteelVision backend preservation and UI helpers."""
from __future__ import annotations

import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from measure import annotate, measure_regions, zoom_crop  # noqa: E402
from model_loader import discover_models, load_model  # noqa: E402
from predict import CLASS_NAMES, PALETTE_RGB, overlay, predict, summarize  # noqa: E402


MODELS_DIR = APP_DIR / "models"
SAMPLES_DIR = APP_DIR / "samples"
DEFECT_SAMPLE = SAMPLES_DIR / "0002cc93b.jpg"
CLEAN_SAMPLE = SAMPLES_DIR / "00031f466.jpg"


def _load_labels() -> dict[str, list[int]]:
    return json.loads((SAMPLES_DIR / "labels.json").read_text(encoding="utf-8"))


def _list_samples() -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts)


class TestBackendPreservation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.discovered = discover_models(MODELS_DIR)
        cls.loaded_b1 = load_model(cls.discovered["B1"], "cpu")
        cls.defect_bgr = cv2.imread(str(DEFECT_SAMPLE), cv2.IMREAD_COLOR)
        cls.clean_bgr = cv2.imread(str(CLEAN_SAMPLE), cv2.IMREAD_COLOR)
        assert cls.defect_bgr is not None, f"Missing sample: {DEFECT_SAMPLE}"
        assert cls.clean_bgr is not None, f"Missing sample: {CLEAN_SAMPLE}"

    def test_discover_models_finds_main_b1_b2(self) -> None:
        self.assertEqual(set(["MAIN", "B1", "B2"]).issubset(self.discovered.keys()), True)
        for mid in ("MAIN", "B1", "B2"):
            self.assertTrue(self.discovered[mid].is_file(), f"Model file missing for {mid}")

    def test_load_model_succeeds_for_all_models(self) -> None:
        expected_kinds = {"MAIN": "torchscript", "B1": "torchscript", "B2": "state_dict"}
        for mid, expected_kind in expected_kinds.items():
            with self.subTest(model=mid):
                lm = load_model(self.discovered[mid], "cpu")
                self.assertEqual(lm.model_id, mid)
                self.assertEqual(lm.kind, expected_kind)
                self.assertTrue(bool(lm.display_name))
                self.assertIsNotNone(lm.module)

    def test_predict_defect_and_clean_samples(self) -> None:
        for name, bgr, expect_defect in (
            ("defect", self.defect_bgr, True),
            ("clean", self.clean_bgr, False),
        ):
            with self.subTest(sample=name):
                label = predict(self.loaded_b1.module, bgr, "cpu", tta=False)
                self.assertEqual(label.shape, bgr.shape[:2])
                self.assertEqual(label.dtype, np.uint8)
                unique_vals = set(np.unique(label).tolist())
                self.assertTrue(unique_vals.issubset({0, 1, 2, 3, 4}), f"Unexpected label values: {unique_vals}")
                summary = summarize(label)
                self.assertEqual(summary["has_defect"], expect_defect)

        label_tta = predict(self.loaded_b1.module, self.defect_bgr, "cpu", tta=True)
        self.assertEqual(label_tta.shape, self.defect_bgr.shape[:2])
        self.assertEqual(label_tta.dtype, np.uint8)
        self.assertTrue(set(np.unique(label_tta).tolist()).issubset({0, 1, 2, 3, 4}))

    def test_summarize_overlay_measure_annotate_zoom(self) -> None:
        label = predict(self.loaded_b1.module, self.defect_bgr, "cpu", tta=False)
        summary = summarize(label)
        self.assertEqual(set(summary.keys()), {"has_defect", "defects"})
        self.assertTrue(summary["has_defect"])
        for cls_name, stats in summary["defects"].items():
            self.assertIn(cls_name, CLASS_NAMES)
            self.assertEqual(set(stats.keys()), {"pixels", "area_percent", "num_regions", "boxes_xywh"})
            self.assertGreater(stats["pixels"], 0)
            self.assertGreaterEqual(stats["area_percent"], 0.0)

        over = overlay(self.defect_bgr, label, alpha=0.45)
        self.assertEqual(over.shape, self.defect_bgr.shape)
        self.assertEqual(over.dtype, np.uint8)

        regions_px = measure_regions(label, min_px=10, mm_per_px=0.0)
        self.assertIsInstance(regions_px, list)
        self.assertGreater(len(regions_px), 0)
        first = regions_px[0]
        for key in ("id", "cls", "x", "y", "w", "h", "area", "length", "width", "orient"):
            self.assertIn(key, first)
        self.assertNotIn("length_mm", first)

        regions_mm = measure_regions(label, min_px=10, mm_per_px=0.25)
        self.assertGreater(len(regions_mm), 0)
        for key in ("length_mm", "width_mm", "area_mm2"):
            self.assertIn(key, regions_mm[0])

        annotated = annotate(over, regions_px)
        self.assertEqual(annotated.shape, over.shape)
        self.assertEqual(annotated.dtype, np.uint8)

        crop, zoom_factor = zoom_crop(self.defect_bgr, over, first)
        self.assertEqual(crop.ndim, 3)
        self.assertEqual(crop.shape[2], 3)
        self.assertEqual(crop.dtype, np.uint8)
        self.assertGreater(zoom_factor, 0.0)


class TestUIThemeHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import ui_theme  # noqa: PLC0415

        cls.ui_theme = ui_theme
        cls.samples = _list_samples()
        cls.labels = _load_labels()

    def test_image_digest_is_deterministic_sha256(self) -> None:
        d1 = self.ui_theme.image_digest(b"steel-surface-test")
        d2 = self.ui_theme.image_digest(b"steel-surface-test")
        d3 = self.ui_theme.image_digest(b"steel-surface-other")
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)
        self.assertEqual(len(d1), 64)

    def test_safe_thumb_valid_missing_and_corrupt(self) -> None:
        thumb = self.ui_theme.safe_thumb(str(DEFECT_SAMPLE))
        self.assertIsNotNone(thumb)
        self.assertIsInstance(thumb, np.ndarray)
        self.assertEqual(thumb.ndim, 3)
        self.assertEqual(thumb.shape[2], 3)
        self.assertEqual(thumb.dtype, np.uint8)

        self.assertIsNone(self.ui_theme.safe_thumb(str(SAMPLES_DIR / "does_not_exist_12345.jpg")))

        with tempfile.TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "corrupt.jpg"
            corrupt.write_bytes(b"not a valid jpeg payload")
            self.assertIsNone(self.ui_theme.safe_thumb(str(corrupt)))

    def test_escape_html_escapes_script_and_quotes(self) -> None:
        raw = '<script>alert("xss" & \'1\')</script>'
        escaped = self.ui_theme.escape_html(raw)
        self.assertNotIn("<script>", escaped)
        self.assertNotIn(">", escaped)
        self.assertNotIn('"', escaped)
        self.assertIn("&lt;script&gt;", escaped)
        self.assertIn("&amp;", escaped)
        self.assertIn("&quot;", escaped)

    def _invoke_filter_samples(self, mode: str) -> list[Path]:
        fn = self.ui_theme.filter_samples
        params = list(inspect.signature(fn).parameters.keys())
        if len(params) >= 3 and params[1] in ("mode", "filter_by", "filter_mode", "criteria", "query"):
            return fn(self.samples, mode, self.labels)
        return fn(self.samples, self.labels, mode)

    def test_filter_samples_against_labels_json(self) -> None:
        all_items = self._invoke_filter_samples("Tất cả")
        self.assertEqual(len(all_items), len(self.samples))

        clean_items = self._invoke_filter_samples("Không lỗi")
        expected_clean = [p for p in self.samples if self.labels.get(p.name) == []]
        self.assertEqual([p.name for p in clean_items], [p.name for p in expected_clean])
        self.assertEqual(len(clean_items), 3)

        defect_items = self._invoke_filter_samples("Có lỗi")
        expected_defect = [p for p in self.samples if bool(self.labels.get(p.name))]
        self.assertEqual([p.name for p in defect_items], [p.name for p in expected_defect])

        for cls_idx in range(1, 5):
            with self.subTest(cls=f"Class {cls_idx}"):
                filtered = self._invoke_filter_samples(f"Class {cls_idx}")
                expected = [p for p in self.samples if cls_idx in self.labels.get(p.name, [])]
                self.assertEqual([p.name for p in filtered], [p.name for p in expected])
                self.assertGreater(len(filtered), 0)

    def test_build_mask_rgb_colors_and_shape(self) -> None:
        mask = np.zeros((16, 20), dtype=np.uint8)
        mask[0:4, 0:4] = 1
        mask[4:8, 4:8] = 2
        mask[8:12, 8:12] = 3
        mask[12:16, 12:16] = 4

        rgb = self.ui_theme.build_mask_rgb(mask, PALETTE_RGB)
        self.assertEqual(rgb.shape, (16, 20, 3))
        self.assertEqual(rgb.dtype, np.uint8)

        bg_pixel = tuple(int(v) for v in rgb[0, 19])
        self.assertEqual(bg_pixel, (15, 23, 42))
        for c in range(1, 5):
            expected_rgb = tuple(PALETTE_RGB[c - 1])
            self.assertNotEqual(bg_pixel, expected_rgb)
            pos = (c - 1) * 4
            actual_rgb = tuple(int(v) for v in rgb[pos, pos])
            self.assertEqual(actual_rgb, expected_rgb)

    def test_regions_table_and_stats_table_columns(self) -> None:
        class_full = [f"{n} · {d}" for n, d in zip(CLASS_NAMES, self.ui_theme.CLASS_DESC)]
        regions_px = [
            {
                "id": 1,
                "cls": 0,
                "x": 10,
                "y": 20,
                "w": 30,
                "h": 40,
                "area": 450,
                "length": 42.0,
                "width": 15.0,
                "orient": "dọc",
            }
        ]
        df_px = self.ui_theme.regions_table(regions_px, 0.0, class_full)
        self.assertIsInstance(df_px, pd.DataFrame)
        self.assertEqual(len(df_px), 1)
        for col in ("#", "Loại lỗi", "Dài (px)", "Rộng (px)", "Diện tích (px²)", "Hướng"):
            self.assertIn(col, df_px.columns)
        self.assertNotIn("Dài (mm)", df_px.columns)

        regions_mm = [
            {
                **regions_px[0],
                "length_mm": 4.2,
                "width_mm": 1.5,
                "area_mm2": 4.5,
            }
        ]
        df_mm = self.ui_theme.regions_table(regions_mm, 0.1, class_full)
        self.assertIsInstance(df_mm, pd.DataFrame)
        for col in ("Dài (mm)", "Rộng (mm)", "Diện tích (mm²)"):
            self.assertIn(col, df_mm.columns)

        sample_info = {
            "defects": {
                "Class 1": {"pixels": 450, "area_percent": 1.25, "num_regions": 1, "boxes_xywh": [[10, 20, 30, 40]]}
            }
        }
        df_stats = self.ui_theme.stats_table(sample_info, CLASS_NAMES, class_full)
        self.assertIsInstance(df_stats, pd.DataFrame)
        self.assertEqual(len(df_stats), 4)
        for col in ("Lớp", "Số điểm ảnh", "Diện tích (%)", "Số vùng lỗi"):
            self.assertIn(col, df_stats.columns)

    def test_build_export_payload_schema(self) -> None:
        label = np.zeros((32, 64), dtype=np.uint8)
        label[4:14, 10:25] = 1
        summary = summarize(label)
        regions = measure_regions(label, min_px=5, mm_per_px=0.0)

        fn = self.ui_theme.build_export_payload
        params = list(inspect.signature(fn).parameters.keys())
        kwargs_or_pos: list[object] = []
        for p in params:
            if p in ("img_name", "image_name", "image", "name"):
                kwargs_or_pos.append("0002cc93b.jpg")
            elif p in ("model_id", "model"):
                kwargs_or_pos.append("B1")
            elif p in ("use_tta", "tta"):
                kwargs_or_pos.append(False)
            elif p in ("label", "mask"):
                kwargs_or_pos.append(label)
            elif p in ("summary", "info"):
                kwargs_or_pos.append(summary)
            elif p == "regions":
                kwargs_or_pos.append(regions)
            elif p in ("class_full", "class_names"):
                kwargs_or_pos.append([f"{n} · desc" for n in CLASS_NAMES])

        if len(kwargs_or_pos) == len(params):
            payload = fn(*kwargs_or_pos)
        else:
            payload = fn("0002cc93b.jpg", "B1", False, label, regions)

        self.assertIsInstance(payload, dict)
        self.assertEqual(
            set(payload.keys()),
            {"image", "model", "tta", "has_defect", "defects", "regions"},
        )
        self.assertEqual(payload["image"], "0002cc93b.jpg")
        self.assertEqual(payload["model"], "B1")
        self.assertIs(payload["tta"], False)
        self.assertTrue(payload["has_defect"])
        self.assertIsInstance(payload["regions"], list)
        self.assertEqual(len(payload["regions"]), len(regions))


if __name__ == "__main__":
    unittest.main()
