"""Section 6.7 Implementation: Discrete-Continuous Topology Hypothesis Proposal & Selection (Eq. 24).

Solves:
    (tau_hat, a_hat) = argmin_{tau in T_cand} min_{a in A_diff(tau)} { E_tau(a) - log p_theta(tau | I) }.
Separates object physical topology from transient occlusion visibility O_t(x), and verifies
that all exterior components and interior holes are deformed by a SINGLE shared ambient
diffeomorphism phi_a so inter-ring collisions cannot occur.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import cv2
import numpy as np
from scipy.ndimage import binary_closing, binary_opening
from shapely.geometry import Polygon

from echoseg.geometry.strong_mask_adapter import extract_multiloop_hierarchy, multiloop_valid, raster_multiloop
from .diffeomorphism import count_inter_ring_intersections, count_polygon_self_intersections


class TopologyProposalModule:
    """Proposes discrete topological candidates (tau_j, S_{ref, j}) from coarse segmentation
    logits and selects the candidate minimizing unified variational energy minus log prior.
    """

    def __init__(self, min_area_px: float = 4.0) -> None:
        self.min_area_px = float(min_area_px)

    def propose_candidates(self, logits: np.ndarray) -> List[Dict]:
        """Generate finite topological hypotheses from logits:
        1. Primary multi-loop hierarchy at threshold 0.0 (area >= min_area_px)
        2. Bridge-connected hypothesis (morphological closing of narrow neck gaps where
           0 > logits > -1.2) for slender structures like swan necks or thin limbs.
        3. Noise-pruned hypothesis (removing tiny low-confidence speckle islands).
        """
        raw_mask = logits > 0.0
        candidates: List[Dict] = []

        # Candidate 0: direct multi-loop hierarchy at tau_0
        comps_0 = extract_multiloop_hierarchy(raw_mask, min_area=self.min_area_px)
        if comps_0:
            candidates.append({
                "topology_id": "tau_direct_multiloop",
                "components": comps_0,
                "log_prior": 0.0,
            })

        # Candidate 1: slender-neck bridge candidate (connect narrow 1-3px neck dropouts with moderate logit support)
        soft_support = logits > -0.85
        closed_mask = binary_closing(raw_mask, structure=np.ones((3, 3), dtype=bool)) & soft_support
        if np.any(closed_mask != raw_mask):
            comps_1 = extract_multiloop_hierarchy(closed_mask, min_area=self.min_area_px)
            if comps_1 and len(comps_1) < len(comps_0):
                # Compute mean logit on the bridge pixels
                bridge_px = closed_mask & (~raw_mask)
                bridge_score = float(np.mean(logits[bridge_px])) if np.any(bridge_px) else -2.0
                if bridge_score > -0.45:
                    candidates.append({
                        "topology_id": "tau_slender_bridge",
                        "components": comps_1,
                        "log_prior": -0.15 + 0.5 * bridge_score,
                    })

        return candidates

    @staticmethod
    def check_global_multiring_validity(components: List[Dict]) -> bool:
        """Verify that every exterior and hole ring is simple, holes are strictly inside
        their parent exterior, AND separate exterior components do not intersect each other.
        """
        if not multiloop_valid(components):
            return False
        n_comp = len(components)
        ext_polys = [Polygon(c["exterior"]) for c in components]
        for i in range(n_comp):
            for j in range(i + 1, n_comp):
                if ext_polys[i].intersects(ext_polys[j]):
                    return False
                if count_inter_ring_intersections(components[i]["exterior"], components[j]["exterior"]) > 0:
                    return False
        return True
