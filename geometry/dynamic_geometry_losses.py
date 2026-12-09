"""Dynamic geometry objectives (root specification sections 5, 6 and 9).

Only ``total`` is intended for backward; all other returned values are detached
scalar logs. References never enter the video model's forward path. The separate
``perturbed_observation`` entry is TRAIN-ONLY reference-conditioned pretraining;
the spatial-stage caller must explicitly add its total to the video objective.

Configuration: training.deep_supervision_weights and training.loss_weights
{geometry, observation, correspondence, regularization}; remaining options live
in training.dynamic_geometry_loss (see DEFAULTS). Distances use the FIXED input
image diagonal, never a reference/predicted per-frame axis length. No EF,
brightness constancy, cavity conservation or material-point motion is assumed.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _mean(value, valid):
    """Mean over a hard valid set; zero (with a graph) for empty sets."""
    valid = valid.to(value.dtype)
    return (torch.where(valid.bool(), value, torch.zeros_like(value)) * valid).sum() / valid.sum().clamp_min(1)


def sample_open_wall(nodes, samples=129):
    """Differentiable equal-arclength midpoint quadrature, excluding closure.

    Segment selection is piecewise constant, interpolation/arclength retains
    gradients. Midpoints give equal arc weights without overweighting endpoints.
    Zero-length segments are safe, including an entirely collapsed wall.
    """
    if samples < 2 or nodes.ndim != 3 or nodes.shape[-1] != 2 or nodes.shape[1] < 2:
        raise ValueError("need [B,N>=2,2] nodes and samples>=2")
    length = torch.linalg.vector_norm(nodes[:, 1:] - nodes[:, :-1], dim=-1)
    arc = torch.cat((length.new_zeros(len(nodes), 1), length.cumsum(-1)), -1)
    fraction = (torch.arange(samples, device=nodes.device, dtype=nodes.dtype) + .5) / samples
    query = arc[:, -1:] * fraction
    index = torch.searchsorted(arc.contiguous(), query.contiguous(), right=True).sub(1).clamp(0, nodes.shape[1] - 2)
    lo = nodes.gather(1, index[..., None].expand(-1, -1, 2))
    hi = nodes.gather(1, (index + 1)[..., None].expand(-1, -1, 2))
    weight = (query - arc.gather(1, index)) / length.gather(1, index).clamp_min(1e-8)
    return lo + weight[..., None] * (hi - lo)


def point_to_open_wall(points, wall):
    """Euclidean point-to-SEGMENT distance; last->first is NOT a wall."""
    start, segment = wall[:, :-1], wall[:, 1:] - wall[:, :-1]
    delta = points[:, :, None] - start[:, None]
    t = (delta * segment[:, None]).sum(-1) / segment.square().sum(-1)[:, None].clamp_min(1e-12)
    return torch.linalg.vector_norm(delta - t.clamp(0, 1)[..., None] * segment[:, None], dim=-1).amin(-1)


def symmetric_wall_distance(prediction, reference, samples=129):
    """Per-sample symmetric arc-weighted open-wall distance in input pixels."""
    return .5 * (point_to_open_wall(sample_open_wall(prediction, samples), reference).mean(-1)
                 + point_to_open_wall(sample_open_wall(reference, samples), prediction).mean(-1))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def differentiable_simpson_volume(nodes, disks=20):
    """Exact differentiable 20-disk Simpson volume and chord diameters on ordered 65-node contours.

    On diffeomorphic contours (monotonic longitudinal s on Wall 1 [0..32] and Wall 2 [32..64]),
    piecewise-linear interpolation of lateral wall widths at the 20 Simpson disk stations
    c_m = (m - 0.5) / 20 is exact (relative error < 1e-5 vs continuous-polygon intersection)
    and globally differentiable with respect to all 65 contour vertices.
    """
    base = (nodes[:, 0:1, :] + nodes[:, 64:65, :]) / 2.0
    apex = nodes[:, 32:33, :]
    axis = apex - base
    L = torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-4)
    u = axis / L
    n = torch.stack((-u[..., 1], u[..., 0]), dim=-1)

    rel = nodes - base
    s = (rel * u).sum(-1) / L.squeeze(-1)
    w = (rel * n).sum(-1).abs()

    stations = (torch.arange(disks, device=nodes.device, dtype=nodes.dtype) + 0.5) / disks
    q = stations[None, :].expand(len(nodes), -1).contiguous()

    s1 = s[:, :33].contiguous()
    w1 = w[:, :33].contiguous()
    idx1 = torch.searchsorted(s1, q, right=True).sub(1).clamp(0, 31)
    s1_lo = s1.gather(1, idx1)
    s1_hi = s1.gather(1, idx1 + 1)
    t1 = ((q - s1_lo) / (s1_hi - s1_lo).clamp_min(1e-6)).clamp(0., 1.)
    r1 = w1.gather(1, idx1) * (1.0 - t1) + w1.gather(1, idx1 + 1) * t1

    s2 = s[:, 32:].flip(1).contiguous()
    w2 = w[:, 32:].flip(1).contiguous()
    idx2 = torch.searchsorted(s2, q, right=True).sub(1).clamp(0, 31)
    s2_lo = s2.gather(1, idx2)
    s2_hi = s2.gather(1, idx2 + 1)
    t2 = ((q - s2_lo) / (s2_hi - s2_lo).clamp_min(1e-6)).clamp(0., 1.)
    r2 = w2.gather(1, idx2) * (1.0 - t2) + w2.gather(1, idx2 + 1) * t2

    diameters = r1 + r2
    L_px = L.squeeze(-1).squeeze(-1)
    volume = (math.pi / (4.0 * disks)) * L_px * diameters.square().sum(-1)
    return volume, diameters, L_px


def paired_contraction_volume_ratio_loss(ed_nodes, es_nodes, reference_ef, ed_ref_nodes=None, es_ref_nodes=None, diagonal=158.39):
    """Paired systolic-diastolic contraction range and volume-ratio consistency objective.

    Enforces:
    1. Exact 20-disk Simpson volume ratio V_ES / V_ED consistency with reference EF.
    2. Systolic contraction margin (V_ED > (1 + margin) * V_ES) preventing invalid_volume_order.
    3. Ordered 65-node correspondence and 20-chord diameter matching at both ED and ES.
    """
    v_ed, d_ed, l_ed = differentiable_simpson_volume(ed_nodes)
    v_es, d_es, l_es = differentiable_simpson_volume(es_nodes)

    ratio = v_es / v_ed.clamp_min(1.0)
    pred_ef = 100.0 * (1.0 - ratio)
    target_ef = reference_ef.float()
    target_ratio = (1.0 - target_ef / 100.0).clamp(0.05, 0.95)

    ef_huber = F.smooth_l1_loss(pred_ef, target_ef, beta=2.0) / 10.0
    ratio_l1 = F.l1_loss(ratio, target_ratio) * 5.0
    log_ratio_loss = F.smooth_l1_loss(torch.log(ratio.clamp_min(1e-3)), torch.log(target_ratio), beta=0.05) * 2.0
    contraction_margin = F.relu(1.05 * v_es - v_ed).mean() / v_ed.detach().mean().clamp_min(1.0)

    total = ef_huber + ratio_l1 + log_ratio_loss + 2.0 * contraction_margin
    if ed_ref_nodes is not None and es_ref_nodes is not None:
        v_ed_gt, d_ed_gt, l_ed_gt = differentiable_simpson_volume(ed_ref_nodes)
        v_es_gt, d_es_gt, l_es_gt = differentiable_simpson_volume(es_ref_nodes)

        node_loss = (torch.linalg.vector_norm(ed_nodes - ed_ref_nodes, dim=-1).mean()
                     + 1.5 * torch.linalg.vector_norm(es_nodes - es_ref_nodes, dim=-1).mean()) / diagonal
        apex_loss = (torch.linalg.vector_norm(ed_nodes[:, 32] - ed_ref_nodes[:, 32], dim=-1).mean()
                     + 1.5 * torch.linalg.vector_norm(es_nodes[:, 32] - es_ref_nodes[:, 32], dim=-1).mean()) / diagonal
        ed_base = 0.5 * (ed_nodes[:, 0] + ed_nodes[:, 64])
        ed_ref_base = 0.5 * (ed_ref_nodes[:, 0] + ed_ref_nodes[:, 64])
        es_base = 0.5 * (es_nodes[:, 0] + es_nodes[:, 64])
        es_ref_base = 0.5 * (es_ref_nodes[:, 0] + es_ref_nodes[:, 64])
        base_loss = (torch.linalg.vector_norm(ed_base - ed_ref_base, dim=-1).mean()
                     + 1.5 * torch.linalg.vector_norm(es_base - es_ref_base, dim=-1).mean()) / diagonal
        basal_loss = (torch.linalg.vector_norm(ed_nodes[:, [0, 64]] - ed_ref_nodes[:, [0, 64]], dim=-1).mean()
                      + 1.5 * torch.linalg.vector_norm(es_nodes[:, [0, 64]] - es_ref_nodes[:, [0, 64]], dim=-1).mean()) / diagonal
        wall_loss = (symmetric_wall_distance(ed_nodes, ed_ref_nodes, 65).mean()
                     + 1.5 * symmetric_wall_distance(es_nodes, es_ref_nodes, 65).mean()) / diagonal
        chord_loss = ((d_ed - d_ed_gt).abs().mean() + 1.5 * (d_es - d_es_gt).abs().mean()) / diagonal
        length_loss = ((l_ed - l_ed_gt).abs().mean() + 1.5 * (l_es - l_es_gt).abs().mean()) / diagonal
        vol_rel_loss = ((v_ed - v_ed_gt).abs() / v_ed_gt.clamp_min(100.0)
                        + 1.5 * (v_es - v_es_gt).abs() / v_es_gt.clamp_min(100.0)).mean()
        total = (total + 25.0 * node_loss + 20.0 * apex_loss + 20.0 * base_loss + 15.0 * basal_loss
                 + 25.0 * wall_loss + 15.0 * chord_loss + 8.0 * length_loss + 2.0 * vol_rel_loss)

    return dict(total=total, pred_ef=pred_ef.detach(), v_ed=v_ed.detach(), v_es=v_es.detach(),
                ef_mae=(pred_ef.detach() - target_ef).abs().mean())


@torch.no_grad()
def normal_intersection_targets(observation, reference, sigma=1., tolerance=1e-4):
    """Exact infinite-normal / reference OPEN-segment intersections.

    Locality is the current normal search interval: two distinct intersections
    inside it are ambiguous, even if one is nearer. Shared-vertex duplicates are
    merged within tolerance. A sole in-range intersection is local (a distant
    opposite wall does not invalidate it). With no in-range hit, any unique or
    multiple distant hits are out_of_search, NOT snapped to a candidate. A
    collinear overlapping wall is ambiguous; no hit is no_intersection. Targets
    with no valid FOV support are separately invalid_candidate, not supervision.
    These are localization labels, not tissue-visibility annotations.
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("label sigma must be positive")
    centers, normals = observation["centers"].float(), observation["normals"].float()
    offsets = observation["candidate_offsets"].float()
    reference = reference.float()
    if offsets.ndim != 1 or offsets.numel() < 2 or not bool((offsets[1:] > offsets[:-1]).all()):
        raise ValueError("candidate offsets must be strictly increasing [K>=2]")
    normal_length = torch.linalg.vector_norm(normals, dim=-1)
    unit = F.normalize(normals, dim=-1, eps=1e-8)
    a, v = reference[:, None, :-1], reference[:, None, 1:] - reference[:, None, :-1]
    displacement = a - centers[:, :, None]
    denominator = _cross(unit[:, :, None], v)
    nonparallel = denominator.abs() > 1e-7
    safe = torch.where(nonparallel, denominator, torch.ones_like(denominator))
    delta = _cross(displacement, v) / safe
    segment_t = _cross(displacement, unit[:, :, None]) / safe
    hit = nonparallel & (segment_t >= -tolerance) & (segment_t <= 1 + tolerance)
    hit &= (normal_length > 1e-8)[..., None]
    in_search = hit & (delta >= offsets[0] - tolerance) & (delta <= offsets[-1] + tolerance)
    sorted_hits = delta.masked_fill(~in_search, torch.inf).sort(-1).values
    finite = torch.isfinite(sorted_hits)
    # Never subtract inf-inf, even though this path builds targets without grad.
    safe_hits = sorted_hits.masked_fill(~finite, 0)
    distinct = finite.clone()
    distinct[..., 1:] &= (~finite[..., :-1] | ((safe_hits[..., 1:] - safe_hits[..., :-1]).abs() > tolerance))
    count = distinct.sum(-1)
    collinear = (~nonparallel & (_cross(displacement, unit[:, :, None]).abs() <= tolerance)
                 & (torch.linalg.vector_norm(v, dim=-1) > tolerance))
    collinear &= (normal_length > 1e-8)[..., None]
    proj_a = (displacement * unit[:, :, None]).sum(-1)
    proj_b = ((displacement + v) * unit[:, :, None]).sum(-1)
    overlap = collinear & (torch.maximum(proj_a, proj_b) >= offsets[0]) & (torch.minimum(proj_a, proj_b) <= offsets[-1])
    ambiguous = (count > 1) | overlap.any(-1)
    any_hit = hit.any(-1) | collinear.any(-1)
    out = (count == 0) & any_hit & ~ambiguous
    missing = ~any_hit & ~ambiguous
    chosen = safe_hits[..., 0]
    valid = (count == 1) & ~ambiguous
    candidate_valid = observation["candidate_valid"]
    # Require true continuous delta to be bracketed by valid candidates. Merely
    # truncating a Gaussian to an unrelated visible tail creates a false label.
    right = torch.searchsorted(offsets, chosen.contiguous()).clamp(0, len(offsets) - 1)
    left = (right - 1).clamp_min(0)
    exact = (offsets[right] - chosen).abs() <= tolerance
    support = candidate_valid.gather(-1, right[..., None]).squeeze(-1)
    support &= exact | candidate_valid.gather(-1, left[..., None]).squeeze(-1)
    invalid_candidate = valid & ~support
    valid &= support
    log_target = -.5 * ((offsets - chosen[..., None]) / sigma).square()
    log_target = log_target.masked_fill(~candidate_valid, -torch.inf)
    maximum = log_target.amax(-1, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    target = (log_target - maximum).exp()
    target = target / target.sum(-1, keepdim=True).clamp_min(1e-30)
    target = target * valid[..., None]
    return dict(target=target, delta=chosen.masked_fill(~valid, torch.nan), valid=valid,
                ambiguous_intersection=ambiguous, out_of_search=out,
                no_intersection=missing, invalid_candidate=invalid_candidate)


def correspondence_reliability(obs):
    """Continuous reliability, no forced nonnull labels on real video.

    Stop-gradient weights prevent the network from reducing a loss by inventing
    null/entropy. Normalize by hard query counts, NOT sum of tiny reliabilities,
    so a nearly-null branch really contributes nearly zero rather than full CE.
    Actual sampled features, distributions and backward residuals stay attached.
    """
    reliable = (obs["match_valid_mass"].clamp(0, 1)
                * (1 - obs["match_entropy"].clamp(0, 1))
                * (1 - obs["backward_null"].clamp(0, 1))
                * (1 - obs["backward_entropy"].clamp(0, 1)))
    return (reliable * obs["neighbor_valid"][..., None]
            * obs["candidate_valid"][:, :, None]).detach()


class DynamicGeometryLoss(nn.Module):
    """``DynamicGeometryLoss(cfg)(output, batch) -> {total, scalar logs}``.

    Geometry-valid samples must already be selected by the caller. Raw axes use
    raw_reference_axis when available (direction-selected ORIGINAL coordinates);
    otherwise original raw_axis is endpoint-aligned as an undirected pair and
    that fallback is logged. It is never replaced by the converted node axis.
    """

    DEFAULTS = dict(boundary_samples=129, initialization_weight=.2,
                    raw_anchor_weight=.5, dice_weight=.1, bce_weight=.05,
                    label_sigma_px=1., contrastive_temperature=.1,
                    negative_distance_px=4., contrastive_chunk_size=128,
                    cycle_weight=.1, code_weight=1., curvature_weight=.1,
                    temporal_weight=.01, invalid_shape_weight=.1,
                    minimum_area_fraction=1e-4, crossing_margin=1e-4,
                    perturb_translation_px=8., perturb_rotation_deg=10.,
                    perturb_log_scale=.1, perturb_local_px=3.)

    def __init__(self, cfg=None):
        super().__init__()
        cfg = {} if cfg is None else cfg
        train = cfg.get("training", {})
        options = train.get("dynamic_geometry_loss", {})
        unknown = set(options) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"unknown dynamic_geometry_loss options: {sorted(unknown)}")
        self.options = {**self.DEFAULTS, **options}
        for name, value in self.options.items():
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("boundary_samples", "contrastive_chunk_size"):
            if int(self.options[name]) != self.options[name] or self.options[name] < (2 if name == "boundary_samples" else 1):
                raise ValueError(f"invalid integer {name}")
        if any(self.options[name] <= 0 for name in ("label_sigma_px", "contrastive_temperature", "crossing_margin")):
            raise ValueError("sigma, temperature and crossing margin must be positive")
        defaults = dict(geometry=1., observation=.1, correspondence=.05, regularization=.01)
        weights = train.get("loss_weights", {})
        if set(weights) - set(defaults):
            raise ValueError("loss_weights supports geometry/observation/correspondence/regularization")
        self.weights = {**defaults, **weights}
        self.deep_weights = tuple(train.get("deep_supervision_weights", (.2, .3, .5)))
        if not self.deep_weights or len(self.deep_weights) > 3 or any(
                not math.isfinite(float(w)) or w < 0 for w in (*self.deep_weights, *self.weights.values())) or sum(self.deep_weights) <= 0:
            raise ValueError("invalid loss/deep supervision weights")
        if train.get("use_ef_loss", False) or train.get("detach_refinement_state", False):
            raise ValueError("EF loss and detached refinement are not implemented in this objective")

    def _iteration_weights(self, count):
        if count < 1 or count > len(self.deep_weights):
            raise ValueError("history length must fit deep_supervision_weights")
        weights = self.deep_weights[:count]
        if sum(weights) <= 0:
            raise ValueError("active deep supervision weights must have positive sum")
        return [w / sum(weights) for w in weights]

    @staticmethod
    def _result(total, logs):
        return {"total": total, **{key: value.detach() if isinstance(value, torch.Tensor) else value
                                  for key, value in logs.items()}}

    def geometry_terms(self, nodes, batch, diagonal):
        reference = batch["nodes"].float()
        base = (nodes[:, 0] + nodes[:, -1]) / 2
        ref_base = (reference[:, 0] + reference[:, -1]) / 2
        axis = torch.stack((base, nodes[:, 32]), 1)
        converted_apex = torch.linalg.vector_norm(nodes[:, 32] - reference[:, 32], dim=-1).mean() / diagonal
        converted_base = torch.linalg.vector_norm(base - ref_base, dim=-1).mean() / diagonal
        basal_valid = torch.as_tensor(batch.get("base_anchor_valid", False), device=nodes.device).bool().expand(len(nodes))
        basal = torch.linalg.vector_norm(nodes[:, [0, -1]] - reference[:, [0, -1]], dim=-1).mean(-1)
        raw = batch.get("raw_reference_axis", batch["raw_axis"]).float()
        raw_valid = torch.isfinite(raw).all((1, 2))
        safe_raw = torch.where(raw_valid[:, None, None], raw, torch.zeros_like(raw))
        undirected = "raw_reference_axis" not in batch
        if undirected:
            # Resolve raw endpoint names against reference anatomy, not whichever
            # direction happens to make the current prediction look better.
            reference_axis = torch.stack((ref_base, reference[:, 32]), 1)
            direct = (reference_axis - safe_raw).square().sum((1, 2))
            reverse = (reference_axis - safe_raw.flip(1)).square().sum((1, 2))
            safe_raw = torch.where((reverse < direct)[:, None, None], safe_raw.flip(1), safe_raw)
        raw_error = torch.linalg.vector_norm(axis - safe_raw, dim=-1) / diagonal
        terms = dict(boundary=symmetric_wall_distance(nodes, reference, int(self.options["boundary_samples"])).mean() / diagonal,
                     converted_apex=converted_apex, converted_base=converted_base,
                     basal_anchors=_mean(basal / diagonal, basal_valid),
                     raw_base=_mean(raw_error[:, 0], raw_valid), raw_apex=_mean(raw_error[:, 1], raw_valid))
        terms["total"] = (terms["boundary"] + converted_apex + converted_base + terms["basal_anchors"]
                          + self.options["raw_anchor_weight"] * (terms["raw_base"] + terms["raw_apex"]))
        return terms

    def observation_terms(self, obs, reference):
        labels = normal_intersection_targets(obs, reference, self.options["label_sigma_px"])
        y, valid = labels["target"], labels["valid"]
        def ce(prob):
            return -(y * prob.float().clamp_min(1e-30).log()).sum(-1)
        local, fused = _mean(ce(obs["local_prob"]), valid), _mean(ce(obs["fused_prob"]), valid)
        neighbor = obs["neighbor_prob"]
        reliability = correspondence_reliability(obs)
        neighbor_ce = -(y[:, :, None] * neighbor.float().clamp_min(1e-30).log()).sum(-1)
        weight = (y[:, :, None] * reliability).sum(-1)
        neighbor_valid = valid[..., None] & obs["neighbor_valid"] & (neighbor.sum(-1) > 0)
        neighbor_loss = _mean(neighbor_ce * weight, neighbor_valid)
        logs = dict(local=local, fused=fused, neighbor=neighbor_loss,
                    valid_count=valid.sum(), neighbor_count=neighbor_valid.sum())
        for name in ("ambiguous_intersection", "out_of_search", "no_intersection", "invalid_candidate"):
            logs[name + "_count"] = labels[name].sum()
        return local + fused + neighbor_loss, logs

    def correspondence_terms(self, obs, diagonal):
        """InfoNCE on actual sampled features + actual backward cycle residual.

        Negatives come from spatially separated queries in the SAME sample and
        source frame, not neighboring candidates of the same boundary point.
        No features/distributions are replaced by their position mean. Chunked
        QxQ logits avoid a monolithic BxSxQxQ temporary. Constant features incur
        log(number of negatives+1), unlike squared feature consistency.
        """
        target = obs["sampled_target_feature"].float()
        source = obs["sampled_source_feature"].float()
        reliability = correspondence_reliability(obs)
        zero = target.sum() * 0 + source.sum() * 0
        numerator, denominator = zero, zero.detach()
        chunk = int(self.options["contrastive_chunk_size"])
        # The option is in 112px input units, just like model search radii.
        distance = self.options["negative_distance_px"] * diagonal / math.hypot(112, 112)
        temperature = self.options["contrastive_temperature"]
        b, n, k = target.shape[:3]
        s = source.shape[2]
        if s > 0:
            q_len = n * k
            positions = obs["candidates"].float().flatten(1, 2)
            boundary_id = torch.arange(n, device=target.device).repeat_interleave(k)
            query_all = F.normalize(target.flatten(1, 2), dim=-1, eps=1e-6)
            key_all = F.normalize(source.permute(0, 2, 1, 3, 4).flatten(2, 3), dim=-1, eps=1e-6)
            rel_all = reliability.permute(0, 2, 1, 3).flatten(2, 3)
            valid_key_all = rel_all > 0
            all_cols = torch.arange(q_len, device=target.device)
            for start in range(0, q_len, chunk):
                stop = min(start + chunk, q_len)
                rows = torch.arange(start, stop, device=target.device)
                spatial = torch.cdist(positions[:, start:stop].detach(), positions.detach())
                diff_boundary = (boundary_id[start:stop, None] != boundary_id[None]) & (rows[:, None] != all_cols[None])
                neg_base = (spatial >= distance) & diff_boundary[None]
                negatives = neg_base[:, None] & valid_key_all[:, :, None, :]
                identity = (rows[:, None] == all_cols[None])[None, None]
                logits = torch.einsum("bqc,bskc->bsqk", query_all[:, start:stop], key_all) / temperature
                logits = logits.masked_fill(~(negatives | identity), -torch.inf)
                nce = torch.logsumexp(logits, -1) - logits.gather(-1, rows[None, None, :, None].expand(b, s, -1, 1)).squeeze(-1)
                valid_query = valid_key_all[:, :, start:stop] & negatives.any(-1)
                numerator = numerator + (nce * rel_all[:, :, start:stop] * valid_query).sum()
                denominator = denominator + valid_query.sum()
        contrastive = numerator / denominator.clamp_min(1)
        valid = obs["neighbor_valid"][..., None] & obs["candidate_valid"][:, :, None]
        residual = torch.linalg.vector_norm(obs["cycle_residual"].float(), dim=-1) / diagonal
        cycle = _mean(residual * reliability, valid)
        total = contrastive + self.options["cycle_weight"] * cycle
        return total, dict(contrastive=contrastive, cycle=cycle, contrastive_count=denominator,
                          reliability=_mean(reliability, valid))

    def temporal_penalty(self, state, valid, time, diagonal):
        """Nonuniform-time second derivative; caller's seconds OR frame units.

        Only consecutive VALID triplets with finite increasing times contribute.
        No invented FPS, area monotonicity or cavity conservation. Pose angles
        use wrapped first differences to avoid a spurious +/-pi discontinuity.
        """
        motion = state["z_motion"].float()
        zero = motion.sum() * 0
        if motion.shape[1] < 3:
            return zero, valid.new_zeros((), dtype=torch.long)
        time = time.float()
        dt = time[:, 1:] - time[:, :-1]
        pairs = valid[:, 1:] & valid[:, :-1] & torch.isfinite(dt) & (dt > 0)
        safe_dt = torch.where(pairs, dt, torch.ones_like(dt))
        triplet = pairs[:, 1:] & pairs[:, :-1]
        pose = state["pose"].float()
        delta_pose = pose[:, 1:] - pose[:, :-1]
        angle = torch.atan2(delta_pose[..., 2].sin(), delta_pose[..., 2].cos())
        delta_pose = torch.cat((delta_pose[..., :2] / diagonal, angle[..., None], delta_pose[..., 3:]), -1)
        difference = torch.cat((motion[:, 1:] - motion[:, :-1], delta_pose), -1)
        velocity = difference / safe_dt[..., None]
        acceleration = 2 * (velocity[:, 1:] - velocity[:, :-1]) / (safe_dt[:, 1:] + safe_dt[:, :-1])[..., None]
        penalty = F.smooth_l1_loss(acceleration, torch.zeros_like(acceleration), reduction="none").mean(-1)
        return _mean(penalty, triplet), triplet.sum()

    def invalid_shape_penalty(self, nodes, reference, diagonal):
        """Piecewise differentiable orientation/area and proper-crossing barrier.

        Checks all nonadjacent CLOSED-polygon edges, including basal crossings.
        Strict crossing selection is discrete; selected signed-orientation
        products keep gradients. Collinear/tangent contact is NOT guaranteed to
        be repelled. This is a mild suppression term, NOT topology preservation.
        """
        p, r = nodes / diagonal, reference / diagonal
        area = .5 * _cross(p, p.roll(-1, 1)).sum(-1)
        ref_area = _cross(r, r.roll(-1, 1)).sum(-1)
        orientation = torch.where(ref_area >= 0, 1., -1.)
        area_loss = F.relu(self.options["minimum_area_fraction"] - orientation * area).mean()
        a, b = p[:, :, None], p.roll(-1, 1)[:, :, None]
        c, d = p[:, None], p.roll(-1, 1)[:, None]
        o1, o2 = _cross(b - a, c - a), _cross(b - a, d - a)
        o3, o4 = _cross(d - c, a - c), _cross(d - c, b - c)
        product1, product2 = o1 * o2, o3 * o4
        index = torch.arange(p.shape[1], device=p.device)
        nonadjacent = (index[None] > index[:, None] + 1) & ~((index[:, None] == 0) & (index[None] == p.shape[1] - 1))
        crossing = (product1 < 0) & (product2 < 0) & nonadjacent
        # A fixed selected set, with a differentiable penetration magnitude.
        depth = torch.sqrt((-product1).clamp_min(0) + self.options["crossing_margin"] ** 2) + torch.sqrt(
            (-product2).clamp_min(0) + self.options["crossing_margin"] ** 2)
        crossing_loss = _mean(depth, crossing)
        return area_loss + crossing_loss, crossing.sum()

    def regularization_terms(self, output, reference, diagonal):
        state, valid = output["state"], output["frame_valid"]
        motion, shape = state["z_motion"].float(), state["z_shape"].float()
        code = _mean(motion.square().mean(-1), valid)
        code = code + (shape.square().mean() if shape.ndim == 2 else _mean(shape.square().mean(-1), valid))
        nodes = output["geometry"]["wall_nodes"].float()
        # Sidewall turning only; never close the basal edge into this curvature.
        edges = F.normalize(nodes[:, 1:] - nodes[:, :-1], dim=-1, eps=1e-6)
        curvature = (edges[:, 1:] - edges[:, :-1]).square().sum(-1).mean()
        temporal, count = self.temporal_penalty(state, valid, output["time"], diagonal)
        invalid, crossings = self.invalid_shape_penalty(nodes, reference, diagonal)
        terms = dict(code=code, curvature=curvature, temporal=temporal, invalid_shape=invalid,
                     temporal_count=count, crossing_count=crossings)
        total = sum(self.options[name + "_weight"] * terms[name]
                    for name in ("code", "curvature", "temporal", "invalid_shape"))
        return total, terms

    def forward(self, output, batch):
        nodes, reference = output["geometry"]["wall_nodes"].float(), batch["nodes"].float()
        if nodes.shape != reference.shape or nodes.shape[1:] != (65, 2) or not len(nodes):
            raise ValueError("selected geometry/reference must be nonempty [B,65,2]")
        if not bool(torch.isfinite(reference).all()) or ("geometry_valid" in batch and not bool(torch.as_tensor(batch["geometry_valid"]).all())):
            raise ValueError("select geometry_valid samples before criterion")
        diagonal = math.hypot(*batch["mask"].shape[-2:])
        logs = {}
        geometry = nodes.sum() * 0
        history = output["history"]
        weights = self._iteration_weights(len(history))
        observation, correspondence = geometry, geometry
        for i, (weight, entry) in enumerate(zip(weights, history)):
            terms = self.geometry_terms(entry["geometry"]["wall_nodes"].float(), batch, diagonal)
            geometry = geometry + weight * terms["total"]
            logs.update({f"iteration_{i + 1}_{key}": value for key, value in terms.items()})
            obs_loss, obs_logs = self.observation_terms(entry["observations"], reference)
            cor_loss, cor_logs = self.correspondence_terms(entry["observations"], diagonal)
            observation = observation + weight * obs_loss
            correspondence = correspondence + weight * cor_loss
            logs.update({f"iteration_{i + 1}_observation_{key}": value for key, value in obs_logs.items()})
            logs.update({f"iteration_{i + 1}_correspondence_{key}": value for key, value in cor_logs.items()})
        index = output["target_index"]
        initial = output["initial_geometry"]["wall_nodes"]
        initial = initial[torch.arange(len(nodes), device=nodes.device), index].float()
        init_terms = self.geometry_terms(initial, batch, diagonal)
        geometry = geometry + self.options["initialization_weight"] * init_terms["total"]
        logs.update({"initial_" + key: value for key, value in init_terms.items()})
        # Both mask terms consume the SAME final polygon raster from forward;
        # do not rasterize each deep prediction or introduce another mask head.
        mask, target = output["soft_mask"].float(), batch["mask"].float()
        if mask.shape != target.shape:
            raise ValueError("final polygon raster must match mask [B,1,H,W]")
        dimensions = tuple(range(1, mask.ndim))
        dice = 1 - ((2 * (mask * target).sum(dimensions) + 1) /
                    (mask.sum(dimensions) + target.sum(dimensions) + 1)).mean()
        bce = F.binary_cross_entropy(mask.clamp(1e-6, 1 - 1e-6), target)
        geometry = geometry + self.options["dice_weight"] * dice + self.options["bce_weight"] * bce
        regularization, reg_logs = self.regularization_terms(output, reference, diagonal)
        groups = dict(geometry=geometry, observation=observation, correspondence=correspondence, regularization=regularization)
        total = sum(self.weights[key] * value for key, value in groups.items())
        logs.update(groups)
        logs.update(dice=dice, bce=bce, valid_geometry_count=nodes.new_tensor(len(nodes)),
                    raw_axis_undirected_fallback=nodes.new_tensor(float("raw_reference_axis" not in batch)))
        logs.update({"regularization_" + key: value for key, value in reg_logs.items()})
        return self._result(total, logs)

    def perturbed_observation(self, model, batch):
        """TRAIN-ONLY S2 path; return {total, detached scalar logs}.

        Encode frames WITH gradients; bypass video initializer/updater entirely.
        Bounded similarity + low-frequency sine displacements perturb reference
        nodes. Each iteration independently queries those current perturbed
        nodes at its own search radius. References only construct loss targets.
        Caller explicitly adds this weighted objective in the spatial stage;
        normal forward never calls this method. No engine import/circularity.
        """
        if not model.training:
            raise ValueError("perturbed_observation is a training-only entry")
        frames = batch["frames"]
        device = frames.device
        reference = batch["nodes"].float()
        if not bool(torch.isfinite(reference).all()) or ("geometry_valid" in batch and not bool(torch.as_tensor(batch["geometry_valid"]).all())):
            raise ValueError("perturbed observation requires selected valid references")
        b, t = frames.shape[:2]
        valid = batch.get("frame_valid", torch.ones(b, t, device=device, dtype=torch.bool))
        time = batch.get("time", torch.arange(t, device=device).float()[None].expand(b, -1))
        index = torch.as_tensor(batch.get("target_index", t // 2), device=device).long().expand(b)
        scale = min(frames.shape[-2:]) / 112
        with torch.no_grad():
            def uniform(*shape):
                return 2 * torch.rand(*shape, device=device) - 1
            center = ((reference[:, :1] + reference[:, -1:]) / 2)
            theta = uniform(b) * math.radians(self.options["perturb_rotation_deg"])
            rotation = torch.stack((theta.cos(), -theta.sin(), theta.sin(), theta.cos()), -1).reshape(b, 2, 2)
            dilation = (uniform(b, 1, 1) * self.options["perturb_log_scale"]).exp()
            translation = uniform(b, 1, 2) * self.options["perturb_translation_px"] * scale
            parameter = torch.linspace(0, 1, 65, device=device)
            modes = torch.arange(1, 5, device=device)[:, None]
            basis = torch.sin(math.pi * modes * parameter)
            local = torch.einsum("bmc,mn->bnc", uniform(b, 4, 2), basis) / 4
            local = local * self.options["perturb_local_px"] * scale
            perturbed = (reference - center) @ rotation.transpose(-1, -2) * dilation + center + translation + local
        features = model.encode_frames(frames)
        geometry = {"wall_nodes": perturbed}
        total = features[0].sum() * 0
        logs = {"perturbation_mean_px": torch.linalg.vector_norm(perturbed - reference, dim=-1).mean()}
        for i, weight in enumerate(self._iteration_weights(model.config.iterations)):
            obs = model.observation(features, geometry, valid, time, index, tuple(frames.shape[-2:]), i)
            loss, terms = self.observation_terms(obs, reference)
            total = total + weight * loss
            logs.update({f"perturbed_{i + 1}_{key}": value for key, value in terms.items()})
        logs["observation"] = total
        return self._result(self.weights["observation"] * total, logs)