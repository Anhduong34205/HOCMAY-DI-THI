"""Live headless Chromium (Playwright) E2E verification for SteelVision UI/UX."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

APP_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = APP_DIR / "samples"
DEFAULT_SCREENSHOT_DIR = Path(
    r"C:\Users\DELL\.gemini\antigravity\scratch\teamwork_tmp\e9e3402a-d0c9-4bdb-8f30-edd87bf37048\screenshots"
)
SCREENSHOT_DIR = Path(os.environ.get("STEELVISION_SCREENSHOT_DIR", str(DEFAULT_SCREENSHOT_DIR)))
BANNED_EMOJIS = ("🔍", "🎯", "⚖️", "📘", "⬇️", "⏱")


def _launch_chromium(p):
    """Launch headless Chromium, falling back to installed ms-playwright or system Chrome/Edge."""
    try:
        return p.chromium.launch(headless=True)
    except Exception:
        ms_pw = Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright"
        candidates: list[Path] = []
        if ms_pw.is_dir():
            candidates.extend(sorted(ms_pw.glob("chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe"), reverse=True))
            candidates.extend(sorted(ms_pw.glob("chromium-*/chrome-win64/chrome.exe"), reverse=True))
        candidates.extend(
            [
                Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            ]
        )
        for exe in candidates:
            if exe.is_file():
                return p.chromium.launch(headless=True, executable_path=str(exe))
        raise


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ready(url: str, proc: subprocess.Popen[bytes], timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Streamlit server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
        time.sleep(0.4)
    raise TimeoutError(f"Streamlit server not ready at {url} within {timeout_s}s: {last_err}")


def _wait_settled(page: Page, target: Locator | None = None, timeout_ms: int = 45_000) -> None:
    """Wait for Streamlit's running indicator to settle and target DOM locator to be visible."""
    page.wait_for_timeout(200)
    status = page.locator('[data-testid="stStatusWidget"]')
    try:
        if status.count() > 0 and status.first.is_visible():
            status.first.wait_for(state="hidden", timeout=timeout_ms)
    except Exception:
        status.first.wait_for(state="detached", timeout=timeout_ms)

    if target is not None:
        target.first.wait_for(state="visible", timeout=timeout_ms)

    page.wait_for_timeout(250)
    if status.count() > 0 and status.first.is_visible():
        status.first.wait_for(state="hidden", timeout=timeout_ms)
    page.evaluate(
        """() => Promise.all(
            Array.from(document.images).map(img =>
                img.complete ? Promise.resolve() : new Promise(res => {
                    img.addEventListener('load', res, { once: true });
                    img.addEventListener('error', res, { once: true });
                    setTimeout(res, 3000);
                })
            )
        )"""
    )


def _assert_no_horizontal_overflow(test_case: unittest.TestCase, page: Page, context_label: str) -> None:
    """Check scrollWidth <= clientWidth + 1 across root, main, block-container, .kpis, and .clsrow."""
    failures = page.evaluate(
        """() => {
            const offenders = [];
            const check = (label, el) => {
                if (!el) return;
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') return;
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 && rect.height === 0) return;
                if (el.scrollWidth > el.clientWidth + 1) {
                    offenders.push({
                        label,
                        scrollWidth: el.scrollWidth,
                        clientWidth: el.clientWidth
                    });
                }
            };
            check('document.documentElement', document.documentElement);
            check('[data-testid="stMain"]', document.querySelector('[data-testid="stMain"]'));
            check('.block-container', document.querySelector('.block-container'));
            document.querySelectorAll('.kpis').forEach((el, idx) => check(`.kpis[${idx}]`, el));
            document.querySelectorAll('.clsrow').forEach((el, idx) => check(`.clsrow[${idx}]`, el));
            return offenders;
        }"""
    )
    test_case.assertEqual(
        failures,
        [],
        f"Horizontal overflow detected in {context_label}: {failures}",
    )


def _has_rendered_icon(page: Page, container_selector: str) -> bool:
    """Verify container renders a visible vector icon via <svg>, loaded <img>, or CSS mask-image."""
    return bool(
        page.evaluate(
            """(sel) => {
                const container = document.querySelector(sel);
                if (!container) return false;
                const cRect = container.getBoundingClientRect();
                if (cRect.width <= 0 || cRect.height <= 0) return false;

                const svg = container.querySelector('svg');
                if (svg) {
                    const sRect = svg.getBoundingClientRect();
                    if (sRect.width > 0 && sRect.height > 0 && svg.children.length > 0) return true;
                }
                const img = container.querySelector('img');
                if (img && img.complete && img.naturalWidth > 0) {
                    const iRect = img.getBoundingClientRect();
                    if (iRect.width > 0 && iRect.height > 0) return true;
                }
                const candidates = [container, ...container.querySelectorAll('.sv-ico, span, i, div')];
                for (const el of candidates) {
                    const r = el.getBoundingClientRect();
                    if (r.width <= 0 || r.height <= 0) continue;
                    const cs = window.getComputedStyle(el);
                    const mask = cs.maskImage || cs.webkitMaskImage || 'none';
                    if (mask && mask !== 'none') return true;
                }
                return false;
            }""",
            container_selector,
        )
    )


def _save_screenshot(page: Page, filename: str) -> Path:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    out = SCREENSHOT_DIR / filename
    page.screenshot(path=str(out), full_page=False)
    return out


def _click_sample_card_button(page: Page, sample_filename: str, timeout_ms: int = 20_000) -> None:
    """Click 'Phân tích ảnh này' for a specific sample card."""
    stem_slug = sample_filename.replace(".", "-")
    key_btn = page.locator(f'[class*="st-key-try_{stem_slug}"] button, [class*="st-key-try_{sample_filename}"] button')
    if key_btn.count() > 0:
        key_btn.first.scroll_into_view_if_needed()
        key_btn.first.click()
        return

    # Fallback: find card container carrying the sample filename text without matching outer ancestors
    card_btn = page.evaluate_handle(
        """(fname) => {
            const buttons = Array.from(document.querySelectorAll('[data-testid="stMain"] button'));
            for (const btn of buttons) {
                if (!btn.innerText.includes('Phân tích ảnh này')) continue;
                let node = btn.parentElement;
                for (let depth = 0; depth < 6 && node; depth++, node = node.parentElement) {
                    if (node.innerText && node.innerText.includes(fname)) {
                        // Ensure we didn't walk up to the entire gallery containing multiple buttons
                        if (node.querySelectorAll('button').length <= 2) {
                            return btn;
                        }
                    }
                }
            }
            return null;
        }""",
        sample_filename,
    )
    el = card_btn.as_element()
    if el is not None:
        el.scroll_into_view_if_needed()
        el.click()
        return
    raise AssertionError(f"Could not find 'Phân tích ảnh này' button for sample {sample_filename}")


class TestSteelVisionPlaywrightUI(unittest.TestCase):
    proc: subprocess.Popen[bytes]
    port: int
    log_path: Path
    log_file: object

    @classmethod
    def setUpClass(cls) -> None:
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        cls.port = _free_port()
        cls.log_path = Path(tempfile.gettempdir()) / f"steelvision_st_{cls.port}.log"
        cls.log_file = open(cls.log_path, "wb")
        cls.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.port",
                str(cls.port),
                "--server.address",
                "127.0.0.1",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(APP_DIR),
            stdout=cls.log_file,
            stderr=subprocess.STDOUT,
        )
        _wait_http_ready(f"http://127.0.0.1:{cls.port}/_stcore/health", cls.proc, timeout_s=45.0)

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "proc", None) is not None and cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=5)
        if getattr(cls, "log_file", None) is not None:
            try:
                cls.log_file.close()
            except OSError:
                pass

    def test_end_to_end_desktop_and_mobile_flows(self) -> None:
        base_url = f"http://127.0.0.1:{self.port}"
        console_errors: list[str] = []
        page_errors: list[str] = []
        svg_defects: list[str] = []

        with sync_playwright() as p:
            browser = _launch_chromium(p)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(f"{msg.text} ({msg.location})")
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            try:
                # ------------------------------------------------------------------
                # Flow 1: Desktop (1440x900) - Welcome, hero, chrome, filter
                # ------------------------------------------------------------------
                page.goto(base_url, wait_until="domcontentloaded")
                _wait_settled(page, page.locator(".hero"), timeout_ms=45_000)

                hero_h1 = page.locator(".hero h1")
                self.assertTrue(hero_h1.is_visible())
                if not _has_rendered_icon(page, ".hero-icon"):
                    svg_defects.append("Missing rendered vector icon in .hero-icon")
                if not _has_rendered_icon(page, ".sv-brand-mark"):
                    svg_defects.append("Missing rendered vector icon in .sv-brand-mark")

                # Zero emoji in tabs & sidebar brand
                tab_texts = page.locator('[role="tab"]').all_inner_texts()
                self.assertGreaterEqual(len(tab_texts), 3)
                sidebar_header = page.locator('[data-testid="stSidebar"]').inner_text()
                for emoji in BANNED_EMOJIS:
                    for t in tab_texts:
                        self.assertNotIn(emoji, t, f"Emoji {emoji!r} found in tab {t!r}")
                    self.assertNotIn(emoji, sidebar_header.splitlines()[0] if sidebar_header else "")

                # Deploy button hidden via toolbarMode="minimal"
                deploy_btn = page.locator('[data-testid="stAppDeployButton"]')
                if deploy_btn.count() > 0:
                    self.assertFalse(deploy_btn.first.is_visible(), "Deploy button should be hidden")

                # Sequential heading hierarchy (h1 -> h2, no h1 -> h4 skip)
                headings = page.evaluate(
                    """() => Array.from(document.querySelectorAll('[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] h4'))
                        .filter(el => el.offsetParent !== null)
                        .map(el => Number(el.tagName.slice(1)))"""
                )
                self.assertIn(1, headings)
                self.assertIn(2, headings)
                first_h2 = headings.index(2)
                for lvl in headings[:first_h2]:
                    self.assertLessEqual(lvl, 2, f"Heading skip before h2: {headings}")

                # Sample filtering: "Không lỗi" -> 3 cards, then "Class 4", then "Tất cả"
                main_panel = page.locator('[data-testid="stMain"]')
                filter_radio = main_panel.locator('[data-testid="stRadio"]').filter(has_text="Lọc ảnh mẫu").first
                filter_radio.locator("label", has_text="Không lỗi").first.click()
                _wait_settled(page, main_panel.get_by_text(re.compile(r"Hiển thị 3/21 ảnh mẫu \(Không lỗi\)")))
                clean_cards = main_panel.get_by_role("button", name="Phân tích ảnh này").count()
                self.assertEqual(clean_cards, 3, f"Expected 3 clean samples, got {clean_cards}")

                filter_radio.locator("label", has_text="Class 4").first.click()
                _wait_settled(page, main_panel.get_by_text(re.compile(r"Hiển thị \d+/21 ảnh mẫu \(Class 4\)")))
                self.assertTrue(main_panel.get_by_text("0030401a5.jpg").first.is_visible())
                c4_cards = main_panel.get_by_role("button", name="Phân tích ảnh này").count()
                self.assertGreaterEqual(c4_cards, 4)

                filter_radio.locator("label", has_text="Tất cả").first.click()
                _wait_settled(page, main_panel.get_by_text(re.compile(r"Hiển thị 21/21 ảnh mẫu \(Tất cả\)")))
                all_cards = main_panel.get_by_role("button", name="Phân tích ảnh này").count()
                self.assertEqual(all_cards, 21)

                _assert_no_horizontal_overflow(self, page, "flow1_home_desktop")
                _save_screenshot(page, "01_home_desktop.png")

                # ------------------------------------------------------------------
                # Flow 2: Desktop (1440x900) - Defect Sample Inference & Controls
                # ------------------------------------------------------------------
                _click_sample_card_button(page, "0002cc93b.jpg")
                _wait_settled(page, page.locator(".verdict.bad"), timeout_ms=90_000)
                _wait_settled(page, page.locator('[data-testid="stDataFrame"]'), timeout_ms=30_000)
                _wait_settled(
                    page,
                    main_panel.get_by_role("button", name=re.compile(r"CSV", re.I)),
                    timeout_ms=30_000,
                )

                self.assertTrue(page.locator(".verdict.bad").is_visible())
                if not _has_rendered_icon(page, ".verdict.bad .ico"):
                    svg_defects.append("Missing rendered vector icon in .verdict.bad .ico")
                self.assertEqual(page.locator(".kpis .kpi").count(), 4)
                self.assertEqual(page.locator(".clsrow").count(), 4)
                self.assertTrue(page.get_by_text("Phóng to vùng lỗi").first.is_visible())
                self.assertGreater(page.locator('[data-testid="stDataFrame"]').count(), 0)

                # Verify PNG, JSON, CSV download buttons
                self.assertTrue(
                    main_panel.get_by_role("button", name=re.compile(r"PNG", re.I)).first.is_visible()
                )
                self.assertTrue(
                    main_panel.get_by_role("button", name=re.compile(r"JSON", re.I)).first.is_visible()
                )
                self.assertTrue(
                    main_panel.get_by_role("button", name=re.compile(r"CSV", re.I)).first.is_visible()
                )

                _assert_no_horizontal_overflow(self, page, "flow2_defect_analysis")
                _save_screenshot(page, "02_defect_analysis.png")

                # Interactive controls: show_boxes toggle, alpha slider, view modes
                sidebar = page.locator('[data-testid="stSidebar"]')
                boxes_toggle = sidebar.locator("label", has_text=re.compile(r"Đánh số")).first
                boxes_toggle.click()
                _wait_settled(page, page.locator(".verdict.bad"))

                alpha_slider = sidebar.locator('[data-testid="stSlider"] [role="slider"]').first
                alpha_slider.focus()
                alpha_slider.press("ArrowRight")
                alpha_slider.press("ArrowRight")
                _wait_settled(page, page.locator(".verdict.bad"))

                view_radio = main_panel.locator('[data-testid="stRadio"]').filter(has_text="Chế độ hiển thị").first
                view_radio.locator("label", has_text="Song song").first.click()
                _wait_settled(page, page.locator(".verdict.bad"))
                _assert_no_horizontal_overflow(self, page, "flow2_view_song_song")

                view_radio.locator("label", has_text="Bản đồ mask").first.click()
                _wait_settled(page, main_panel.get_by_text("Bản đồ mask thuần"))
                _assert_no_horizontal_overflow(self, page, "flow2_view_mask")
                _save_screenshot(page, "03_view_modes.png")

                # Restore default stacked view for clean flow transitions
                view_radio.locator("label", has_text="Xếp dọc").first.click()
                _wait_settled(page, page.locator(".verdict.bad"))

                # ------------------------------------------------------------------
                # Flow 3: Desktop (1440x900) - Clean Sample
                # ------------------------------------------------------------------
                sample_sb = sidebar.locator('[data-testid="stSelectbox"]').filter(
                    has_text=re.compile(r"ảnh mẫu", re.I)
                ).first
                sample_sb.scroll_into_view_if_needed()
                sample_sb.locator("input").click()
                page.locator('[role="option"]').first.wait_for(state="visible", timeout=10_000)
                page.keyboard.type("00031f466.jpg")
                page.locator('[role="option"]', has_text="00031f466.jpg").first.click()
                _wait_settled(page, page.locator(".verdict.ok"), timeout_ms=60_000)
                _wait_settled(
                    page,
                    main_panel.get_by_role("button", name=re.compile(r"JSON", re.I)),
                    timeout_ms=30_000,
                )

                self.assertTrue(page.locator(".verdict.ok").is_visible())
                if not _has_rendered_icon(page, ".verdict.ok .ico"):
                    svg_defects.append("Missing rendered vector icon in .verdict.ok .ico")
                self.assertIn("Không phát hiện khuyết tật", page.locator(".verdict.ok").inner_text())
                _assert_no_horizontal_overflow(self, page, "flow3_clean_sample")
                _save_screenshot(page, "04_clean_sample.png")

                # ------------------------------------------------------------------
                # Flow 4: Desktop (1440x900) - Image File Upload & Clear
                # ------------------------------------------------------------------
                img_uploader = sidebar.locator('[data-testid="stFileUploader"]').filter(
                    has_text=re.compile(r"Tải ảnh|bề mặt thép|JPG", re.I)
                ).first
                img_uploader.scroll_into_view_if_needed()
                img_uploader.locator('input[type="file"]').set_input_files(str(SAMPLES_DIR / "0030401a5.jpg"))
                _wait_settled(page, page.locator(".verdict.bad"), timeout_ms=90_000)
                _wait_settled(page, page.locator('[data-testid="stDataFrame"]'), timeout_ms=30_000)
                self.assertTrue(main_panel.get_by_text("0030401a5.jpg").first.is_visible())

                clear_btn = page.get_by_role("button", name=re.compile(r"Xóa ảnh|Về thư viện", re.I)).first
                clear_btn.click()
                _wait_settled(page, main_panel.get_by_role("button", name="Phân tích ảnh này"))
                self.assertGreaterEqual(main_panel.get_by_role("button", name="Phân tích ảnh này").count(), 1)

                # ------------------------------------------------------------------
                # Flow 5: Desktop (1440x900) - Model Comparison & Help Tabs
                # ------------------------------------------------------------------
                _click_sample_card_button(page, "0002cc93b.jpg")
                _wait_settled(page, page.locator(".verdict.bad"), timeout_ms=90_000)

                page.get_by_role("tab", name=re.compile(r"So sánh mô hình", re.I)).click()
                cmp_btn = page.get_by_role("button", name=re.compile(r"Chạy so sánh tất cả mô hình", re.I))
                _wait_settled(page, cmp_btn)

                active_panel = page.locator('[role="tabpanel"]:not([hidden])')
                self.assertEqual(
                    active_panel.locator('[data-testid="stDataFrame"]').count(),
                    0,
                    "Model comparison must NOT auto-run before button click",
                )

                cmp_btn.click()
                _wait_settled(
                    page,
                    active_panel.locator('[data-testid="stDataFrame"]'),
                    timeout_ms=120_000,
                )
                panel_text = active_panel.inner_text()
                for mid in ("MAIN", "B1", "B2"):
                    self.assertIn(mid, panel_text, f"Expected model {mid} in comparison results")

                _assert_no_horizontal_overflow(self, page, "flow5_model_comparison")
                _save_screenshot(page, "05_model_comparison.png")

                page.get_by_role("tab", name=re.compile(r"Hướng dẫn", re.I)).click()
                help_panel = page.locator('[role="tabpanel"]:not([hidden])')
                _wait_settled(page, help_panel.locator(".defect-card").nth(3))
                page.wait_for_timeout(350)
                for cls_label in ("Class 1", "Class 2", "Class 3", "Class 4"):
                    self.assertTrue(help_panel.get_by_text(cls_label).first.is_visible())

                _assert_no_horizontal_overflow(self, page, "flow5_help_tab")
                _save_screenshot(page, "06_help_tab.png")

                # ------------------------------------------------------------------
                # Flow 6: Mobile (375x812) - Responsive Layout & Mobile Sidebar
                # ------------------------------------------------------------------
                page.get_by_role("tab", name=re.compile(r"Phân đoạn", re.I)).click()
                _wait_settled(page, page.locator(".verdict.bad"))

                page.set_viewport_size({"width": 375, "height": 812})
                page.wait_for_timeout(450)

                # Verify stHeader does not obscure .hero
                layout_check = page.evaluate(
                    """() => {
                        const header = document.querySelector('[data-testid="stHeader"]');
                        const hero = document.querySelector('.hero');
                        const heroH1 = document.querySelector('.hero h1');
                        const hRect = header ? header.getBoundingClientRect() : null;
                        const heroRect = hero ? hero.getBoundingClientRect() : null;
                        const h1Rect = heroH1 ? heroH1.getBoundingClientRect() : null;
                        return { hRect, heroRect, h1Rect };
                    }"""
                )
                self.assertIsNotNone(layout_check["heroRect"])
                self.assertIsNotNone(layout_check["h1Rect"])
                if layout_check["hRect"] is not None:
                    self.assertGreaterEqual(
                        layout_check["h1Rect"]["y"],
                        layout_check["hRect"]["height"] - 2,
                        f"Header obscures hero h1 on mobile: {layout_check}",
                    )

                # Open mobile sidebar
                expand_btn = page.locator(
                    '[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button'
                ).first
                expand_btn.wait_for(state="visible", timeout=10_000)
                expand_btn.click()
                sidebar.wait_for(state="visible", timeout=10_000)
                self.assertTrue(sidebar.locator(".side-step", has_text="Mô hình").first.is_visible())

                # Close mobile sidebar
                collapse_btn = sidebar.locator(
                    '[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"], '
                    'button[aria-label*="Close"], button[data-testid="stBaseButton-headerNoPadding"]'
                ).first
                collapse_btn.click()
                page.wait_for_timeout(350)

                _assert_no_horizontal_overflow(self, page, "flow6_mobile_analysis")
                _save_screenshot(page, "07_mobile_analysis.png")

                self.assertEqual(console_errors, [], f"Console errors observed: {console_errors}")
                self.assertEqual(page_errors, [], f"Uncaught page errors observed: {page_errors}")
                self.assertEqual(svg_defects, [], f"SVG icon rendering defects: {svg_defects}")
            finally:
                context.close()
                browser.close()


if __name__ == "__main__":
    unittest.main()
