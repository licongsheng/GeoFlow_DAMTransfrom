"""GeoFlowNet: Evidence-Guided, Structure-Adaptive Diffeomorphic Geometric Inference."""
from .config import GeoFlowConfig, TheoryConstraints, build_geoflownet_scale_config
from .types import (
    CertificateReport,
    GeometricState,
    MetricPacket,
    ObservationPacket,
    RingContour,
    Sim2Pose,
    SolverReport,
)
from .basis import CompactWendlandBasis2D, PeriodicFourierBasis1D
from .diffeomorphism import (
    GeoFlowLayer,
    count_inter_ring_intersections,
    count_polygon_self_intersections,
    curvature_adaptive_subdivide_ref_contour,
    signed_polygon_area,
)
from .local_metric import StructureMetricHead, assemble_periodic_derivative_matrices
from .evidence import EvidenceHead, mixture_likelihood_and_responsibility
from .energy import UnifiedGeometricEnergy
from .gn_solver import DifferentiableGeometricSolver
from .topology import TopologyProposalModule
from .model import GeoFlowNet

__all__ = [
    "GeoFlowConfig",
    "TheoryConstraints",
    "build_geoflownet_scale_config",
    "CertificateReport",
    "GeometricState",
    "MetricPacket",
    "ObservationPacket",
    "RingContour",
    "Sim2Pose",
    "SolverReport",
    "CompactWendlandBasis2D",
    "PeriodicFourierBasis1D",
    "GeoFlowLayer",
    "count_inter_ring_intersections",
    "count_polygon_self_intersections",
    "curvature_adaptive_subdivide_ref_contour",
    "signed_polygon_area",
    "StructureMetricHead",
    "assemble_periodic_derivative_matrices",
    "EvidenceHead",
    "mixture_likelihood_and_responsibility",
    "UnifiedGeometricEnergy",
    "DifferentiableGeometricSolver",
    "TopologyProposalModule",
    "GeoFlowNet",
]
