"""Kiến trúc SegFormer-B0 (MiT-B0 + All-MLP) dùng cho mô hình B2.

Tách nguyên văn từ notebook segformer-b0-transformer-baseline.ipynb (cell 16, phần kiến trúc),
chỉ bỏ phần tải trọng số huấn luyện trước. Dùng để nạp file model_B2.pt (định dạng
severstal_web_model_v1) mà không cần mở notebook.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MIT_B0_IN_CHANNELS = (3, 32, 64, 160)
MIT_B0_HIDDEN_SIZES = (32, 64, 160, 256)
MIT_B0_PATCH_SIZES = (7, 3, 3, 3)
MIT_B0_STRIDES = (4, 2, 2, 2)
MIT_B0_DEPTHS = (2, 2, 2, 2)
MIT_B0_SR_RATIOS = (8, 4, 2, 1)
MIT_B0_NUM_HEADS = (1, 2, 5, 8)
MIT_B0_MLP_RATIOS = (4, 4, 4, 4)
MIT_B0_DECODER_DIM = 256
MIT_B0_DROP_PATH_RATE = 0.1
MIT_B0_LAYER_NORM_EPS = 1e-5


def _mit_drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class _MiTDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _mit_drop_path(x, self.drop_prob, self.training)


class _MiTOverlapPatchEmbeddings(nn.Module):
    def __init__(self, patch_size: int, stride: int, in_channels: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.layer_norm = nn.LayerNorm(hidden_size, eps=MIT_B0_LAYER_NORM_EPS)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        emb = self.proj(x)
        height, width = int(emb.shape[2]), int(emb.shape[3])
        emb = emb.flatten(2).transpose(1, 2)
        emb = self.layer_norm(emb)
        return emb, height, width


class _MiTEfficientSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) phải chia hết cho num_heads ({num_heads}).")
        self.hidden_size = hidden_size
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.scale = math.sqrt(self.attention_head_size)

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(0.0)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(hidden_size, hidden_size, kernel_size=sr_ratio, stride=sr_ratio)
            self.layer_norm = nn.LayerNorm(hidden_size, eps=MIT_B0_LAYER_NORM_EPS)

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], x.shape[1], self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        query_layer = self._transpose_for_scores(self.query(hidden_states))
        kv_states = hidden_states
        if self.sr_ratio > 1:
            bsz, _, channels = kv_states.shape
            kv_states = kv_states.permute(0, 2, 1).reshape(bsz, channels, height, width)
            kv_states = self.sr(kv_states)
            kv_states = kv_states.reshape(bsz, channels, -1).permute(0, 2, 1)
            kv_states = self.layer_norm(kv_states)

        key_layer = self._transpose_for_scores(self.key(kv_states))
        value_layer = self._transpose_for_scores(self.value(kv_states))

        attn_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / self.scale
        attn_probs = self.dropout(F.softmax(attn_scores, dim=-1))
        context = torch.matmul(attn_probs, value_layer).permute(0, 2, 1, 3).contiguous()
        return context.view(context.shape[0], context.shape[1], self.all_head_size)


class _MiTSelfOutput(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.dense(x))


class _MiTAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        self.self = _MiTEfficientSelfAttention(hidden_size, num_heads, sr_ratio)
        self.output = _MiTSelfOutput(hidden_size)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return self.output(self.self(x, height, width))


class _MiTDWConv(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bsz, _, channels = x.shape
        x = x.transpose(1, 2).view(bsz, channels, height, width)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class _MiTMixFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.dense1 = nn.Linear(in_features, hidden_features)
        self.dwconv = _MiTDWConv(hidden_features)
        self.dense2 = nn.Linear(hidden_features, in_features)
        self.dropout = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.dense1(x)
        x = self.dwconv(x, height, width)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.dense2(x)
        x = self.dropout(x)
        return x


class _MiTLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: int,
        drop_path_prob: float,
    ) -> None:
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(hidden_size, eps=MIT_B0_LAYER_NORM_EPS)
        self.attention = _MiTAttention(hidden_size, num_heads, sr_ratio)
        self.drop_path: nn.Module = _MiTDropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()
        self.layer_norm_2 = nn.LayerNorm(hidden_size, eps=MIT_B0_LAYER_NORM_EPS)
        self.mlp = _MiTMixFFN(hidden_size, hidden_size * mlp_ratio)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.attention(self.layer_norm_1(x), height, width))
        x = x + self.drop_path(self.mlp(self.layer_norm_2(x), height, width))
        return x


class _MiTEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        drop_probs = [float(v.item()) for v in torch.linspace(0.0, MIT_B0_DROP_PATH_RATE, sum(MIT_B0_DEPTHS))]
        self.patch_embeddings = nn.ModuleList([
            _MiTOverlapPatchEmbeddings(
                patch_size=MIT_B0_PATCH_SIZES[i],
                stride=MIT_B0_STRIDES[i],
                in_channels=MIT_B0_IN_CHANNELS[i],
                hidden_size=MIT_B0_HIDDEN_SIZES[i],
            )
            for i in range(4)
        ])
        blocks: list[nn.ModuleList] = []
        cursor = 0
        for i in range(4):
            stage_layers = nn.ModuleList([
                _MiTLayer(
                    hidden_size=MIT_B0_HIDDEN_SIZES[i],
                    num_heads=MIT_B0_NUM_HEADS[i],
                    sr_ratio=MIT_B0_SR_RATIOS[i],
                    mlp_ratio=MIT_B0_MLP_RATIOS[i],
                    drop_path_prob=drop_probs[cursor + j],
                )
                for j in range(MIT_B0_DEPTHS[i])
            ])
            cursor += MIT_B0_DEPTHS[i]
            blocks.append(stage_layers)
        self.block = nn.ModuleList(blocks)
        self.layer_norm = nn.ModuleList([
            nn.LayerNorm(MIT_B0_HIDDEN_SIZES[i], eps=MIT_B0_LAYER_NORM_EPS)
            for i in range(4)
        ])

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = int(pixel_values.shape[0])
        hidden = pixel_values
        stages: list[torch.Tensor] = []
        for patch_emb, stage_blocks, norm in zip(self.patch_embeddings, self.block, self.layer_norm):
            hidden, height, width = patch_emb(hidden)
            for blk in stage_blocks:
                hidden = blk(hidden, height, width)
            hidden = norm(hidden)
            hidden = hidden.reshape(bsz, height, width, -1).permute(0, 3, 1, 2).contiguous()
            stages.append(hidden)
        return stages[0], stages[1], stages[2], stages[3]


class _MiTModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _MiTEncoder()

    def encode_stages(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(pixel_values)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(pixel_values)


class _MiTMLP(nn.Module):
    def __init__(self, input_dim: int, decoder_dim: int = MIT_B0_DECODER_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, decoder_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(2).transpose(1, 2))


class _MiTAllMLPDecodeHead(nn.Module):
    def __init__(self, out_channels: int, decoder_dim: int = MIT_B0_DECODER_DIM) -> None:
        super().__init__()
        self.linear_c = nn.ModuleList([_MiTMLP(in_dim, decoder_dim) for in_dim in MIT_B0_HIDDEN_SIZES])
        self.linear_fuse = nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=1, bias=False)
        self.batch_norm = nn.BatchNorm2d(decoder_dim, eps=1e-5)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Conv2d(decoder_dim, out_channels, kernel_size=1)

    def forward(self, encoder_hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        bsz = int(encoder_hidden_states[-1].shape[0])
        quarter_hw = (int(encoder_hidden_states[0].shape[2]), int(encoder_hidden_states[0].shape[3]))
        projected: list[torch.Tensor] = []
        for feat, mlp in zip(encoder_hidden_states, self.linear_c):
            height, width = int(feat.shape[2]), int(feat.shape[3])
            feat_proj = mlp(feat).permute(0, 2, 1).reshape(bsz, -1, height, width)
            feat_up = F.interpolate(feat_proj, size=quarter_hw, mode="bilinear", align_corners=False)
            projected.append(feat_up)
        fused = self.linear_fuse(torch.cat(projected[::-1], dim=1))
        fused = self.dropout(self.activation(self.batch_norm(fused)))
        return self.classifier(fused)


def _init_segformer_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


class _MiTForSemanticSegmentation(nn.Module):
    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.segformer = _MiTModel()
        self.decode_head = _MiTAllMLPDecodeHead(out_channels=out_channels)
        self.apply(_init_segformer_weights)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.decode_head(self.segformer(pixel_values))


_BLOCK_SUBKEY_PREFIX_MAP = (
    ("layernorm_before.", "layer_norm_1."),
    ("layer_norm_1.", "layer_norm_1."),
    ("norm1.", "layer_norm_1."),
    ("layernorm_after.", "layer_norm_2."),
    ("layer_norm_2.", "layer_norm_2."),
    ("norm2.", "layer_norm_2."),
    ("attention.self.query.", "attention.self.query."),
    ("attention.q_proj.", "attention.self.query."),
    ("attn.q.", "attention.self.query."),
    ("attention.self.key.", "attention.self.key."),
    ("attention.k_proj.", "attention.self.key."),
    ("attn.k.", "attention.self.key."),
    ("attention.self.value.", "attention.self.value."),
    ("attention.v_proj.", "attention.self.value."),
    ("attn.v.", "attention.self.value."),
    ("attention.output.dense.", "attention.output.dense."),
    ("attention.o_proj.", "attention.output.dense."),
    ("attn.proj.", "attention.output.dense."),
    ("attention.self.sr.", "attention.self.sr."),
    ("attention.sequence_reduction.sequence_reduction.", "attention.self.sr."),
    ("attention.sequence_reduction.sr.", "attention.self.sr."),
    ("attention.sr.", "attention.self.sr."),
    ("attn.sr.", "attention.self.sr."),
    ("attention.self.layer_norm.", "attention.self.layer_norm."),
    ("attention.sequence_reduction.layer_norm.", "attention.self.layer_norm."),
    ("attention.layer_norm.", "attention.self.layer_norm."),
    ("attn.norm.", "attention.self.layer_norm."),
    ("mlp.dense1.", "mlp.dense1."),
    ("mlp.fc1.", "mlp.dense1."),
    ("mlp.dense2.", "mlp.dense2."),
    ("mlp.fc2.", "mlp.dense2."),
    ("mlp.dwconv.dwconv.", "mlp.dwconv.dwconv."),
)


class SegFormerB0(nn.Module):
    """Vỏ bọc giống notebook: khóa trọng số bắt đầu bằng 'net.', logits được phóng x4 về kích thước ảnh vào."""

    def __init__(self, out_channels: int = 5) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.net = _MiTForSemanticSegmentation(out_channels=self.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_hw = (int(x.shape[2]), int(x.shape[3]))
        logits_quarter = self.net(x)
        return F.interpolate(logits_quarter, size=target_hw, mode="bilinear", align_corners=False)
