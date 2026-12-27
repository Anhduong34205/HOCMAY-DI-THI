"""Đo kích thước, đánh số và phóng to từng vùng lỗi trên mask nhãn (dùng chung cho app.py và script vẽ hình báo cáo)."""
from __future__ import annotations

import cv2
import numpy as np

from predict import PALETTE_RGB


def measure_regions(label: np.ndarray, min_px: int, mm_per_px: float, conf: np.ndarray | None = None) -> list[dict]:
    """Đo từng vùng lỗi liên thông: khung bao, chiều dài/rộng theo hình chữ nhật xoay nhỏ nhất, diện tích.
    conf (nếu có): bản đồ xác suất của lớp dự đoán; độ tin cậy của vùng = xác suất trung bình trên các điểm ảnh của vùng."""
    out = []
    for c in range(1, 5):
        mask = (label == c).astype(np.uint8)
        if not mask.any():
            continue
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[k])
            if area < min_px:
                continue
            sub = comp[y:y + h, x:x + w] == k
            ys, xs = np.nonzero(sub)
            pts = np.stack([xs + x, ys + y], axis=1).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            length, width = max(rw, rh) + 1, min(rw, rh) + 1   # +1: tính cả điểm ảnh ở hai đầu
            out.append({"cls": c - 1, "x": x, "y": y, "w": w, "h": h, "area": area,
                        "length": length, "width": width,
                        "orient": "dọc" if h >= w * 1.5 else ("ngang" if w >= h * 1.5 else "xiên / tròn"),
                        "conf": float(conf[y:y + h, x:x + w][sub].mean()) * 100 if conf is not None else None})
    out.sort(key=lambda r: -r["area"])
    for i, r in enumerate(out, 1):
        r["id"] = i
        if mm_per_px > 0:
            r.update(length_mm=r["length"] * mm_per_px, width_mm=r["width"] * mm_per_px,
                     area_mm2=r["area"] * mm_per_px ** 2)
    return out


def annotate(img: np.ndarray, regions: list[dict], max_labels: int = 30) -> np.ndarray:
    """Vẽ khung bao kèm nhãn kiểu YOLO (#số, lớp, độ tin cậy) lên ảnh kết quả; nhãn tự né nhau khi các vùng sát nhau."""
    out = img.copy()
    H, W = img.shape[:2]
    scale = max(W / 1600, 0.5)
    fs, th = 0.95 * scale, max(2, int(round(2 * scale)))   # chữ đủ lớn để đọc khi ảnh 1600 px bị thu nhỏ
    shown = regions[:max_labels]
    for r in shown:                                   # vẽ hết khung trước để khung không đè lên chữ
        rr, gg, bb = PALETTE_RGB[r["cls"]]
        cv2.rectangle(out, (r["x"], r["y"]), (r["x"] + r["w"] - 1, r["y"] + r["h"] - 1), (bb, gg, rr), 2)
    placed: list[tuple[int, int, int, int]] = []
    boxes = [(r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]) for r in shown]

    def hit(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    for r in shown:
        rr, gg, bb = PALETTE_RGB[r["cls"]]
        txt = f'#{r["id"]} C{r["cls"] + 1}' + (f' {r["conf"]:.0f}%' if r.get("conf") is not None else "")
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        lw, lh = tw + 6, tht + 6
        x0, y0, x1, y1 = r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]
        cands = [(x0, y0 - lh), (x0, y1), (x1 + 2, y0), (x0 - lw - 2, y0), (x1 + 2, y1 - lh), (x0 - lw - 2, y1 - lh)]
        best = None
        for cx, cy in cands:
            cx, cy = int(min(max(cx, 0), W - lw)), int(min(max(cy, 0), H - lh))
            rect = (cx, cy, cx + lw, cy + lh)
            if not any(hit(rect, q) for q in placed) and not any(hit(rect, b) for b in boxes):
                best = rect
                break
        if best is None:                              # không còn chỗ trống: chọn vị trí trùng ít nhãn nhất
            for cx, cy in cands:
                cx, cy = int(min(max(cx, 0), W - lw)), int(min(max(cy, 0), H - lh))
                rect = (cx, cy, cx + lw, cy + lh)
                if not any(hit(rect, q) for q in placed):
                    best = rect
                    break
        if best is None:
            cx, cy = int(min(max(x0, 0), W - lw)), int(min(max(y0 - lh, 0), H - lh))
            best = (cx, cy, cx + lw, cy + lh)
        placed.append(best)
        cv2.rectangle(out, (best[0], best[1]), (best[2], best[3]), (bb, gg, rr), -1)
        cv2.putText(out, txt, (best[0] + 3, best[3] - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (15, 23, 42), th, cv2.LINE_AA)
    return out


def zoom_crop(bgr: np.ndarray, over: np.ndarray, r: dict, out_h: int = 260) -> tuple[np.ndarray, float]:
    """Cắt vùng lỗi (có lề), đặt ảnh gốc cạnh ảnh tô màu rồi phóng to; vẽ thanh tỉ lệ 10/50 px."""
    H, W = bgr.shape[:2]
    pad = max(12, int(0.3 * max(r["w"], r["h"])))
    cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    cw, ch = max(r["w"] + 2 * pad, 96), max(r["h"] + 2 * pad, 96)
    x0, y0 = int(max(0, min(cx - cw / 2, W - cw))), int(max(0, min(cy - ch / 2, H - ch)))
    x1, y1 = int(min(W, x0 + cw)), int(min(H, y0 + ch))
    a, b = bgr[y0:y1, x0:x1], over[y0:y1, x0:x1].copy()
    rr, gg, bb = PALETTE_RGB[r["cls"]]
    cv2.rectangle(b, (r["x"] - x0, r["y"] - y0), (r["x"] - x0 + r["w"] - 1, r["y"] - y0 + r["h"] - 1), (bb, gg, rr), 1)
    k = out_h / a.shape[0]
    if a.shape[1] * k > 700:                      # vùng rất rộng: giới hạn bề ngang
        k = 700 / a.shape[1]
    size = (max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k)))
    a = cv2.resize(a, size, interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(b, size, interpolation=cv2.INTER_NEAREST)
    bar = 10 if r["w"] * k < 200 else 50          # thanh tỉ lệ
    for im in (a, b):
        L = int(bar * k); x, y = 8, im.shape[0] - 12
        cv2.rectangle(im, (x - 4, y - 18), (x + L + 52, y + 6), (255, 255, 255), -1)
        cv2.line(im, (x, y), (x + L, y), (15, 23, 42), 3)
        cv2.putText(im, f"{bar} px", (x + L + 8, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 23, 42), 1, cv2.LINE_AA)
    gap = np.full((size[1], 8, 3), 255, np.uint8)
    return np.hstack([a, gap, b]), k
