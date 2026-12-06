"""Codificador de la nube de puntos de entrada (5b): PointNet compartido entre cuadros, estilo DP3.

Sin T-Net y sin BatchNorm (LayerNorm, como DP3/iDP3). Los puntos están en METROS en el marco de la cámara y NO pasan por
``Normalize``: la LayerNorm absorbe la escala. La definición geométrica de la nube está en
``visuomotor_core/geometry/pointcloud.py``.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


def points_indicator(valid: Tensor, min_points: int) -> Tensor:
    """Indicador de nube por cuadro: ``valid [..., N]`` bool -> ``[...]`` bool (True con al menos ``min_points`` válidos).

    Es la misma regla que ``geometry.pointcloud.has_cloud`` (NumPy), para que dataset, modelo y robot coincidan.
    """
    return valid.sum(dim=-1) >= int(min_points)


class PointCloudEncoder(nn.Module):
    """MLP por punto ``3 -> h1 -> h2 -> ... `` (Linear, LayerNorm, ReLU), max-pool con máscara y Linear a ``feature_dim``.

    Por defecto 3 -> 64 -> 128 -> 256 y Linear 256 -> 64 (unos 50 mil parámetros). Los puntos inválidos o de relleno no
    aportan al máximo; un cuadro con menos de ``min_points`` válidos (indicador 0) da rasgos EXACTAMENTE en cero.

    Args:
        hidden_dims: anchos del MLP por punto.
        feature_dim: dimensión de la salida por cuadro (Zp).
        min_points: válidos mínimos para que el cuadro cuente (por defecto 64).
    """

    def __init__(self, hidden_dims: Sequence[int] = (64, 128, 256), feature_dim: int = 64, min_points: int = 64):
        super().__init__()
        layers: list = []
        width = 3
        for hidden in hidden_dims:
            layers += [nn.Linear(width, int(hidden)), nn.LayerNorm(int(hidden)), nn.ReLU()]
            width = int(hidden)
        self.mlp = nn.Sequential(*layers)
        self.proj = nn.Linear(width, int(feature_dim))
        self.feature_dim = int(feature_dim)
        self.min_points = int(min_points)

    def forward(self, points: Tensor, valid: Tensor) -> Tensor:
        """``points [M, N, 3]`` (m), ``valid [M, N]`` bool -> rasgos ``[M, feature_dim]`` (cero sin nube)."""
        frame_ok = points_indicator(valid, self.min_points)                      # (M,)
        per_point = self.mlp(points)                                             # (M, N, h)
        lowest = torch.finfo(per_point.dtype).min
        pooled = per_point.masked_fill(~valid.unsqueeze(-1), lowest).amax(dim=1)  # (M, h)
        pooled = torch.where(frame_ok.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        return self.proj(pooled) * frame_ok.unsqueeze(-1).to(pooled.dtype)
