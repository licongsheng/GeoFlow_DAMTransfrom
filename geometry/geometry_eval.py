"""Per-sample open-wall quadrature, independent raw/converted references."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.draw import polygon as draw_polygon

from echoseg.data.geometry_targets import parse_raw_trace
from echoseg.geometry import measure_geometry, shared_anchors
from echoseg.geometry.measurement import measure_polygon
from .artifacts import array


def sample_wall(wall, samples=257):
    p = np.asarray(wall, dtype=float)
    if p.ndim != 2 or p.shape[1:] != (2,) or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("invalid open wall")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(arc) > 1e-12]
    if arc[-1] <= 1e-12:
        raise ValueError("degenerate wall")
    query = (np.arange(samples) + .5) / samples * arc[-1]
    return np.column_stack([np.interp(query, arc[keep], p[keep, j]) for j in range(2)])


def point_wall_distance(points, wall):
    a, v = wall[:-1], np.diff(wall, axis=0)
    delta = points[:, None] - a
    t = (delta * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-20)
    return np.linalg.norm(delta - np.clip(t, 0, 1)[..., None] * v, axis=-1).min(-1)


def wall_metrics(prediction, reference, samples=257):
    """Symmetric arc-weighted point-to-segment ASSD; max directional HD95."""
    p, r = np.asarray(prediction, float), np.asarray(reference, float)
    a = point_wall_distance(sample_wall(p, samples), r)
    b = point_wall_distance(sample_wall(r, samples), p)
    return {"wall_assd": float((a.mean() + b.mean()) / 2),
            "wall_hd95": float(max(np.quantile(a, .95), np.quantile(b, .95)))}


def axis_metrics(prediction, reference):
    out = {key: float("nan") for key in ("apex_error", "base_error", "axis_length_error", "axis_angle_error")}
    p, r = np.asarray(prediction, float), np.asarray(reference, float)
    if p.shape != (2, 2) or r.shape != (2, 2) or not np.isfinite([p, r]).all():
        return out
    out.update(base_error=float(np.linalg.norm(p[0] - r[0])), apex_error=float(np.linalg.norm(p[1] - r[1])))
    u, v = p[1] - p[0], r[1] - r[0]
    lp, lr = np.linalg.norm(u), np.linalg.norm(v)
    out["axis_length_error"] = float(abs(lp - lr))
    if min(lp, lr) > 1e-10:
        out["axis_angle_error"] = float(np.degrees(np.arccos(np.clip(u @ v / (lp * lr), -1, 1))))
    return out


def raster(polygon, image_size):
    p = np.asarray(polygon)
    mask = np.zeros(image_size, bool)
    if p.ndim != 2 or p.shape[1:] != (2,) or len(p) < 3 or not np.isfinite(p).all():
        return None
    rr, cc = draw_polygon(p[:, 1], p[:, 0], image_size)
    mask[rr, cc] = True
    return mask


def prediction_from_output(output):
    return {key: array(value)[0] for key, value in output["geometry"].items()}


def baseline_prediction(output, image_size, threshold=.5):
    """Frozen mask -> un-smoothed cv2 contour; axis remains independently predicted.

    Multiple external contours/holes fail, rather than silently retaining one.
    Wall approximation removes the 1px basal projection band; never used to
    change the measured polygon or project/repair the original axis.
    """
    logits = output["refined"] if "refined" in output else output["coarse"][0]
    mask = (logits[0, 0].sigmoid().detach().cpu().numpy() > threshold).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    p = contours[0][:, 0].astype(float) if len(contours) == 1 else np.empty((0, 2))
    axis = array(output["axis_points"])[0] * np.asarray([image_size[1] - 1, image_size[0] - 1]) if "axis_points" in output else np.full((2, 2), np.nan)
    wall = np.empty((0, 2))
    if len(p) and np.isfinite(axis).all() and np.linalg.norm(axis[1] - axis[0]) > 0:
        projection = (p - axis[0]) @ (axis[1] - axis[0]) / np.linalg.norm(axis[1] - axis[0])
        cut = int(np.argmin(projection))
        ordered = np.roll(p, -cut, axis=0)
        keep = np.roll(projection, -cut) > 1.
        groups = np.split(np.arange(len(p)), np.flatnonzero(np.diff(keep)) + 1)
        groups = [g for g in groups if len(g) and keep[g[0]]]
        if groups:
            wall = ordered[max(groups, key=len)]
    return dict(polygon=p, wall_nodes=wall, axis=axis, base=axis[0], apex=axis[1],
                contour_approximation="cv2_CHAIN_APPROX_NONE; no morphology; open_wall=longest arc beyond basal 1px band",
                contour_count=len(contours), contour_holes=bool(hierarchy is not None and (hierarchy[0, :, 3] >= 0).any()))


def measure_prediction(prediction, image_size, spacing=None, physical_unit=None):
    if "contour_approximation" in prediction:
        result = measure_polygon(prediction["polygon"], prediction["axis"], image_size, spacing=spacing)
    else:
        result = measure_geometry(prediction["wall_nodes"], image_size, spacing=spacing)
    if spacing is not None:
        if not physical_unit:
            raise ValueError("physical spacing requires a declared length unit")
        result.update(coordinate_unit=physical_unit, volume_unit=physical_unit + "^3")
    return result


def empty_prediction():
    nodes = np.full((65, 2), np.nan)
    return dict(wall_nodes=nodes, polygon=nodes, **shared_anchors(nodes))


def evaluate_geometry(prediction, reference, image_size, spacing=None):
    """Invalid reference does not suppress independent raw-reference evaluation.

    Raw directed anchors require a resolvable raw direction. Original endpoint
    order is saved, never aligned to prediction to make its error smaller.
    """
    result = {}
    versions = ("raw", "converted")
    for version in versions:
        for key in ("dice", "wall_assd", "wall_hd95", "apex_error", "base_error", "axis_length_error", "axis_angle_error",
                    "apex_local_assd", "base_local_assd", "diameter_mae", "volume_error"):
            result[f"{version}_{key}"] = float("nan")
    raw = parse_raw_trace(array(reference["raw_trace"]))
    # Use the dataset's explicit direction decision if supplied by reference_options.
    raw_axis = array(reference["raw_reference_axis"])
    if raw_axis.shape == (2, 2) and np.isfinite(raw_axis).all() and len(raw.get("raw_axis", [])):
        original = raw["raw_axis"]
        endpoint = int(np.linalg.norm(original[1] - raw_axis[0]) < np.linalg.norm(original[0] - raw_axis[0]))
        raw = parse_raw_trace(array(reference["raw_trace"]), base_endpoint=endpoint)
    chords = raw.get("chords", np.empty((0, 2, 2)))
    raw_wall = np.concatenate((chords[:, 0], chords[::-1, 1])) if len(chords) else np.empty((0, 2))
    converted = array(reference["nodes"])
    ref_data = [("raw", raw_wall, raw_axis, bool(raw["valid"])),
                ("converted", converted, shared_anchors(converted)["axis"], bool(reference["geometry_valid"]))]
    for version, wall, axis, valid in ref_data:
        result[version + "_reference_valid"] = valid
        if not valid:
            continue
        for suffix, scale in (("", np.ones(2)), ("_physical", np.asarray(spacing))) if spacing is not None else (("", np.ones(2)),):
            result.update({version + "_" + k + suffix: v for k, v in
                           axis_metrics(prediction["axis"] * scale, axis * scale).items()})
            try:
                values = wall_metrics(prediction["wall_nodes"] * scale, wall * scale)
                # Reference-local point-to-predicted-wall errors (no invented node semantics).
                points = sample_wall(wall * scale)
                dist = point_wall_distance(points, prediction["wall_nodes"] * scale)
                direction = (axis[1] - axis[0]) * scale
                projection = (points - axis[0] * scale) @ direction / max(direction @ direction, 1e-20)
                for name, region in (("apex", projection >= .8), ("base", projection <= .2)):
                    values[name + "_local_assd"] = float(dist[region].mean()) if region.any() else float("nan")
                result.update({version + "_" + k + suffix: v for k, v in values.items()})
            except ValueError:
                pass
        pm, rm = raster(prediction["polygon"], image_size), raster(wall, image_size)
        if pm is not None and rm is not None and pm.sum() + rm.sum() > 0:
            result[version + "_dice"] = float(2 * (pm & rm).sum() / (pm.sum() + rm.sum()))
        measured = measure_polygon(wall, axis, image_size, spacing=spacing)
        predicted = measure_polygon(prediction["polygon"], prediction["axis"], image_size, spacing=spacing)
        result[version + "_measurement_valid"] = measured["valid"]
        result[version + "_reference_volume"] = measured["volume"]
        result[version + "_reference_measurement_status"] = measured["status"]
        if measured["valid"] and predicted["valid"]:
            result[version + "_diameter_mae"] = float(np.abs(measured["diameters"] - predicted["diameters"]).mean())
            result[version + "_volume_error"] = float(predicted["volume"] - measured["volume"])
    # Default paper endpoints are raw; converted metrics stay explicitly separate.
    for key in ("dice", "wall_assd", "wall_hd95", "apex_error", "base_error", "axis_length_error", "axis_angle_error"):
        result[key] = result["raw_" + key]
    result["raw_reference_qc"] = raw["qc"]
    return result


def extract_history(output):
    result = []
    for entry in output.get("history", []):
        obs = entry["observations"]
        row = {"nodes": array(entry["geometry"]["wall_nodes"])[0]}
        for key in ("candidates", "fused_prob", "local_prob", "match_null", "match_entropy", "frame_weights", "out_of_view_fraction"):
            if key in obs:
                row[key] = array(obs[key])[0]
        row["candidate_offsets"] = array(obs["candidate_offsets"])
        if "match_prob" in obs:
            q = array(obs["match_prob"])[0]
            winner = q.argmax(-1)
            offsets = array(obs["match_offsets"])
            row["match_argmax_offset"] = offsets[np.minimum(winner, len(offsets) - 1)]
            row["match_argmax_offset"][winner == q.shape[-1] - 1] = np.nan
        result.append(row)
    return result


def evaluate_history(history, reference):
    """Offline per-iteration localization; references NEVER go back into inference."""
    previous = None
    for row in history:
        p = row["nodes"]
        row["node_displacement_mean_px"] = np.asarray(np.linalg.norm(p - previous, axis=-1).mean() if previous is not None else np.nan)
        if bool(reference["geometry_valid"]):
            for key, value in wall_metrics(p, array(reference["nodes"])).items():
                row["converted_" + key] = np.asarray(value)
            for key, value in axis_metrics(shared_anchors(p)["axis"], shared_anchors(array(reference["nodes"]))["axis"]).items():
                row["converted_" + key] = np.asarray(value)
        previous = p
    return history