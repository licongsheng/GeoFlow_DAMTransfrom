"""GeoFlowNet-Q: Quantification-Aware Probabilistic Geometric Inference for Echocardiography.

Implements the data audit, differentiable single/biplane Simpson quantification layer,
measurement Jacobian & medical risk propagation (Q1/Q2), uncertainty calibration,
and statistical evaluation protocols specified in:
the quantitative echocardiography geometry and motion modeling framework.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import torch


@dataclass
class GeometryState:
    contour: torch.Tensor     # [B, T, P, 2], x/y in declared pixel coordinates
    landmarks: torch.Tensor   # [B, T, 3, 2], apex / annulus-left / annulus-right
    pose: torch.Tensor        # [B, T, 4], tx, ty, angle, log-scale
    coeff: torch.Tensor       # [B, T, Kflat, 2]
    reference: torch.Tensor   # [P, 2] or [B, T, P, 2]


@dataclass
class Evidence:
    displacement: torch.Tensor   # [B, T, P], px
    sigma: torch.Tensor          # [B, T, P], positive, px
    prior_inlier: torch.Tensor   # [B, T, P], in (0, 1)
    responsibility: torch.Tensor # [B, T, P], in [0, 1]
    valid: torch.Tensor          # [B, T, P], bool


@dataclass
class QuantResult:
    ed_idx: torch.Tensor
    es_idx: torch.Tensor
    edv: torch.Tensor
    esv: torch.Tensor
    sv: torch.Tensor
    ef: torch.Tensor          # percent [0, 100], not fraction
    valid: torch.Tensor       # bool [B]
    unit: str                 # 'mL' or 'px3_proxy'
    reason: List[str] = field(default_factory=list)
    diameters_ed: Optional[torch.Tensor] = None
    diameters_es: Optional[torch.Tensor] = None
    length_ed: Optional[torch.Tensor] = None
    length_es: Optional[torch.Tensor] = None
