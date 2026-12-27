"""Nạp mô hình phân đoạn khuyết tật thép cho ứng dụng và cho predict.py.

Hỗ trợ hai loại file do notebook xuất ra:
  1. model_<ID>_torchscript.pt  : TorchScript tự chứa (MAIN, B1, ...), nạp bằng torch.jit.load.
  2. model_<ID>.pt               : gói trọng số định dạng severstal_web_model_v1. Chỉ hỗ trợ B2 (SegFormer-B0),
                                   vì kiến trúc B2 có sẵn trong segformer_b0.py. Với MAIN/B1 hãy dùng file _torchscript.
Thông tin hiển thị (tên, mIoU test, độ trễ) lấy từ model_<ID>_config.json nằm cạnh file nếu có.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

WEB_FORMAT = "severstal_web_model_v1"
DEFAULT_NAMES = {"MAIN": "MAIN: YOLO11s + Swin-Tiny + SE", "B1": "B1: YOLO11s-CNN",
                 "B2": "B2: SegFormer-B0", "B3": "B3: YOLO11s + Swin-Tiny (không SE)"}
_ID_RE = re.compile(r"model_([A-Za-z0-9]+?)(?:_torchscript)?\.pt$")


@dataclass
class LoadedModel:
    model_id: str
    display_name: str
    path: Path
    kind: str                                   # "torchscript" hoặc "state_dict"
    module: nn.Module
    num_params: int
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> dict[str, Any]:
        return self.info.get("metrics_summary") or {}


def model_id_from_name(path: Path) -> str | None:
    m = _ID_RE.search(path.name)
    return m.group(1) if m else None


def _read_sidecar(path: Path, model_id: str | None) -> dict[str, Any]:
    if not model_id:
        return {}
    cfg = path.with_name(f"model_{model_id}_config.json")
    if cfg.is_file():
        try:
            return json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def display_name_for(path: Path, fallback: str) -> str:
    """Tên hiển thị lấy từ model_<ID>_config.json nếu có, không cần nạp mô hình."""
    mid = model_id_from_name(Path(path))
    return str(_read_sidecar(Path(path), mid).get("display_name") or DEFAULT_NAMES.get(mid or "", fallback))


def _build_from_bundle(bundle: dict[str, Any]) -> nn.Module:
    model_id = str(bundle.get("model_id", ""))
    cfg = bundle.get("web_inference_config") or {}
    out_ch = int(cfg.get("out_channels", 5))
    if model_id == "B2":
        from segformer_b0 import SegFormerB0
        net = SegFormerB0(out_channels=out_ch)
        net.load_state_dict(bundle["model_state_dict"], strict=True)
        return net
    raise ValueError(
        f"File trọng số của mô hình {model_id} cần code kiến trúc để nạp. "
        f"Hãy dùng file model_{model_id}_torchscript.pt do notebook xuất ra."
    )


def load_model(path: str | Path, device: torch.device | str = "cpu") -> LoadedModel:
    path = Path(path)
    device = torch.device(device)
    model_id = model_id_from_name(path)
    info = _read_sidecar(path, model_id)
    try:
        module = torch.jit.load(str(path), map_location=device)
        kind = "torchscript"
    except RuntimeError:
        bundle = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(bundle, dict) or bundle.get("format_version") != WEB_FORMAT:
            raise ValueError(f"{path.name}: không phải TorchScript và không phải định dạng {WEB_FORMAT}.")
        module = _build_from_bundle(bundle).to(device)
        kind = "state_dict"
        model_id = str(bundle.get("model_id") or model_id or path.stem)
        info = {**(bundle.get("web_inference_config") or {}), **info}
    module.eval()
    model_id = model_id or str(info.get("model_id") or path.stem)
    num_params = int(sum(p.numel() for p in module.parameters()))
    if num_params == 0:  # TorchScript đã freeze: trọng số thành hằng số, lấy số tham số từ file cấu hình
        num_params = int((info.get("metrics_summary") or {}).get("total_params") or 0)
    return LoadedModel(
        model_id=model_id,
        display_name=str(info.get("display_name") or DEFAULT_NAMES.get(model_id, model_id)),
        path=path,
        kind=kind,
        module=module,
        num_params=num_params,
        info=info,
    )


def discover_models(folder: str | Path) -> dict[str, Path]:
    """Tìm file mô hình trong thư mục; mỗi ID chọn một file, ưu tiên bản TorchScript."""
    found: dict[str, Path] = {}
    folder = Path(folder)
    if not folder.is_dir():
        return found
    for p in sorted(folder.glob("*.pt")):
        mid = model_id_from_name(p)
        if mid is None:
            continue
        if mid not in found or p.name.endswith("_torchscript.pt"):
            found[mid] = p
    order = {"MAIN": 0, "B1": 1, "B2": 2, "B3": 3}
    return dict(sorted(found.items(), key=lambda kv: (order.get(kv[0], 9), kv[0])))
