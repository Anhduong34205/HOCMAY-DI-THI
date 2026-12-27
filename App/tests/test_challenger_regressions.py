"""Gate 2 Challenger regression tests for boundary and malformed-input handling."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from predict import CLASS_NAMES, PALETTE_RGB  # noqa: E402
import ui_theme  # noqa: E402


CLASS_FULL = [f"{n} · {d}" for n, d in zip(CLASS_NAMES, ui_theme.CLASS_DESC)]
CLASS_HEX = ["#%02x%02x%02x" % tuple(c) for c in PALETTE_RGB]


class TestChallengerMalformedLabelsRegressions(unittest.TestCase):
    def test_filter_samples_handles_malformed_label_values(self) -> None:
        samples = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
        malformed = {
            "a.jpg": None,
            "b.jpg": "not-a-list",
            "c.jpg": [],
        }
        clean = ui_theme.filter_samples(samples, malformed, "Không lỗi")
        self.assertEqual([p.name for p in clean], ["c.jpg"])

        cls1 = ui_theme.filter_samples(samples, malformed, "Class 1")
        self.assertEqual(cls1, [])

    def test_gt_chips_html_ignores_out_of_range_and_non_list_classes(self) -> None:
        out_oob = ui_theme.gt_chips_html("x.jpg", {"x.jpg": [0, 5, 1]}, CLASS_FULL, CLASS_HEX)
        self.assertIn("Class 1", out_oob)
        self.assertNotIn("Class 4", out_oob)

        out_none = ui_theme.gt_chips_html("x.jpg", {"x.jpg": None}, CLASS_FULL, CLASS_HEX)
        self.assertEqual(out_none, "")


if __name__ == "__main__":
    unittest.main()
