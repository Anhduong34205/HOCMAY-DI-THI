"""Nhận diện khuyết tật bề mặt thép trên ảnh thật bằng mô hình đã xuất từ notebook.

Cách dùng:
    python predict.py --model model_MAIN_torchscript.pt --image anh_thep.jpg
    python predict.py --model model_MAIN_torchscript.pt --image thu_muc_anh/ --out ket_qua/
    python predict.py --model model_MAIN_torchscript.pt --image anh_thep.jpg --tta   (chính xác hơn, chậm ~4 lần)

Cần cài: pip install torch opencv-python numpy
Không cần ultralytics hay code kiến trúc, vì file TorchScript đã chứa sẵn mô hình.
Riêng model_B2.pt (gói trọng số) được dựng lại bằng segformer_b0.py đi kèm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

INPUT_HW = (256, 800)                      # phải khớp INPUT_HW lúc huấn luyện
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ["Class 1", "Class 2", "Class 3", "Class 4"]
PALETTE_RGB = [(235, 77, 75), (249, 202, 36), (46, 204, 113), (52, 152, 219)]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    """Nạp TorchScript (model_<ID>_torchscript.pt) hoặc gói trọng số B2 (model_B2.pt), xem model_loader.py."""
    from model_loader import load_model as _load
    return _load(path, device).module


def preprocess(bgr: np.ndarray) -> torch.Tensor:
    """Giống notebook: BGR -> RGB -> resize tuyến tính -> /255 -> chuẩn hóa ImageNet -> NCHW."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


@torch.inference_mode()
def predict(model: torch.nn.Module, bgr: np.ndarray, device: torch.device, tta: bool = False,
            return_conf: bool = False):
    """Trả về mask nhãn cùng kích thước ảnh gốc: 0 = nền, 1..4 = Class 1..4.
    tta=True: trung bình xác suất của 4 bản lật (gốc, ngang, dọc, cả hai) giống Mục 10 của notebook.
    return_conf=True: trả thêm bản đồ độ tin cậy (xác suất softmax của lớp được chọn tại mỗi điểm ảnh, 0..1)."""
    x = preprocess(bgr).to(device)
    if tta:
        probs = sum(torch.flip(torch.softmax(model(torch.flip(x, d)), dim=1), d) if d
                    else torch.softmax(model(x), dim=1) for d in ([], [3], [2], [2, 3])) / 4.0
    else:
        probs = torch.softmax(model(x), dim=1)          # mô hình xuất logits
    conf_t, label_t = probs.max(dim=1)
    label = label_t[0].to("cpu").numpy().astype(np.uint8)
    h, w = bgr.shape[:2]
    label = cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST)
    if not return_conf:
        return label
    conf = cv2.resize(conf_t[0].to("cpu").numpy().astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return label, conf


def summarize(label: np.ndarray) -> dict:
    total = int(label.size)
    regions = {}
    for c, name in enumerate(CLASS_NAMES, start=1):
        mask = (label == c).astype(np.uint8)
        n_px = int(mask.sum())
        if n_px == 0:
            continue
        n_comp, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = [[int(x), int(y), int(bw), int(bh)] for x, y, bw, bh, _ in stats[1:]]
        regions[name] = {"pixels": n_px, "area_percent": round(100.0 * n_px / total, 3),
                         "num_regions": int(n_comp - 1), "boxes_xywh": boxes}
    return {"has_defect": bool(regions), "defects": regions}


def overlay(bgr: np.ndarray, label: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = bgr.copy()
    for c, (r, g, b) in enumerate(PALETTE_RGB, start=1):
        m = label == c
        if m.any():
            out[m] = (out[m] * (1 - alpha) + np.array([b, g, r]) * alpha).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (b, g, r), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Nhận diện khuyết tật bề mặt thép")
    ap.add_argument("--model", required=True, type=Path, help="file model_<ID>_torchscript.pt hoặc model_B2.pt")
    ap.add_argument("--image", required=True, type=Path, help="một ảnh hoặc một thư mục ảnh")
    ap.add_argument("--out", type=Path, default=Path("ket_qua"), help="thư mục lưu ảnh tô màu và JSON")
    ap.add_argument("--cpu", action="store_true", help="bắt buộc chạy CPU")
    ap.add_argument("--tta", action="store_true", help="suy luận 4 bản lật rồi lấy trung bình (chính xác hơn, chậm ~4 lần)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = load_model(args.model, device)
    paths = sorted(p for p in args.image.iterdir() if p.suffix.lower() in IMAGE_EXTS) if args.image.is_dir() else [args.image]
    args.out.mkdir(parents=True, exist_ok=True)

    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[bỏ qua] không đọc được ảnh: {p}")
            continue
        label = predict(model, bgr, device, tta=args.tta)
        info = {"image": p.name, **summarize(label)}
        cv2.imwrite(str(args.out / f"{p.stem}_overlay.png"), overlay(bgr, label))
        (args.out / f"{p.stem}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        found = ", ".join(f"{k}: {v['area_percent']}%" for k, v in info["defects"].items()) or "không phát hiện lỗi"
        print(f"{p.name}: {found}")


if __name__ == "__main__":
    main()
