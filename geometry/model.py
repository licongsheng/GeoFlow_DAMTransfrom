"""Unified GeoFlowNet Model: Learning the Observation, Solving the Geometry.

Integrates:
  - FrameEncoder & GeometryInitializer (shared visual backbone and Sim+(2) global pose)
  - GeoFlowDecoder: soft anatomical reference + certified K-step compositional residual
    diffeomorphism (Theorem T1) + confidence-conditioned soft volume coordination (Eq. 23)
  - EvidenceHead: contaminated Gaussian-Outlier mixture posterior responsibility q(y, r)
    and precision weights W = q / sigma^2 (Theorem T3)
  - StructureMetricHead: spatially varying coercive Sobolev H^2 operator L(q(s), ell(s))
    with O(n^{-4}) high-frequency jaggedness suppression (Theorem T2)
  - DifferentiableGeometricSolver: true chain-rule Jacobian damped Gauss-Newton normal
    equation with identifiability diagnostics (Theorem T4) and feasible Armijo line search
    with zero-degradation rejection (Theorem T5).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List
import torch
from torch import nn
from torch.nn import functional as F

from echoseg.geometry import shared_anchors, soft_rasterize
from echoseg.models.dynamic_geometry.config import DynamicGeometryConfig
from echoseg.models.dynamic_geometry.features import FrameEncoder, GeometryInitializer
from echoseg.models.dynamic_geometry.geometry import diffeomorphic_contour_flow, geometry_from_nodes, mlp, select_frame, select_geometry
from echoseg.models.dynamic_geometry.observation import BoundaryObservation, entropy
from echoseg.geometry import pixel_to_normalized

from .config import GeoFlowConfig, build_geoflownet_scale_config
from .diffeomorphism import GeoFlowLayer
from .energy import UnifiedGeometricEnergy
from .evidence import EvidenceHead
from .gn_solver import DifferentiableGeometricSolver
from .local_metric import StructureMetricHead


class GeoFlowDecoder(nn.Module):
    """Unified GeoFlowNet Decoder combining soft reference initialization, certified
    compositional residual diffeomorphic flow (Theorem T1), and soft volume coordination (Eq. 23).
    """

    def __init__(self, cfg: GeoFlowConfig) -> None:
        super().__init__()
        self.config = cfg
        u = torch.linspace(0.0, math.pi, 65)
        template = torch.stack((-0.3 * u.cos(), u.sin()), -1)
        template[0, 1] = template[-1, 1] = 0.0
        template[32] = torch.tensor([0.0, 1.0])
        self.register_buffer("template", template)

        self.shape_decoder = mlp(cfg.shape_dim, cfg.decoder_hidden, 130, small_output=True)
        self.motion_decoder = mlp(cfg.shape_dim + cfg.motion_dim, cfg.decoder_hidden, 130, small_output=True)

        # Compositional 2D Wendland C^2 diffeomorphic flow layer (Theorem T1)
        self.geoflow_layer = GeoFlowLayer(cfg.constraints)
        j_basis = self.geoflow_layer.num_basis
        k_steps = cfg.constraints.num_flow_steps
        self.flow_coeff_head = mlp(
            cfg.shape_dim + cfg.motion_dim,
            (cfg.initializer_dim,),
            k_steps * j_basis * 2,
            small_output=True,
        )
        with torch.no_grad():
            self.flow_coeff_head[-1].weight.zero_()
            self.flow_coeff_head[-1].bias.zero_()
        self.energy_module = UnifiedGeometricEnergy(cfg.constraints)

        # Precompute Theorem T2 & Section 3.4 (Eq. 8, 11, 12, 13) Sobolev H^2 differential operators
        # on the 33-node wall grid s_grid in [0, 1], projected orthogonal to the low-frequency
        # anatomical curvature subspace Phi_low so true ventricular curvature is never flattened!
        m_wall = 33
        s_grid = torch.linspace(0.0, 1.0, m_wall)
        phi_low = torch.stack([
            torch.ones_like(s_grid),
            s_grid,
            torch.cos(math.pi * s_grid),
            torch.sin(math.pi * s_grid),
            torch.cos(2.0 * math.pi * s_grid),
            torch.sin(2.0 * math.pi * s_grid),
        ], dim=-1)
        q_low, _ = torch.linalg.qr(phi_low)
        p_high = torch.eye(m_wall) - q_low @ q_low.T

        d1_wall = torch.zeros(m_wall - 1, m_wall)
        i1 = torch.arange(m_wall - 1)
        d1_wall[i1, i1] = -1.0
        d1_wall[i1, i1 + 1] = 1.0

        d2_wall = torch.zeros(m_wall - 2, m_wall)
        i2 = torch.arange(m_wall - 2)
        d2_wall[i2, i2] = 1.0
        d2_wall[i2, i2 + 1] = -2.0
        d2_wall[i2, i2 + 2] = 1.0

        d1_hp = d1_wall @ p_high
        d2_hp = d2_wall @ p_high
        q_end = torch.ones(m_wall)
        q_end[0] = 500.0
        q_end[-1] = 500.0
        q_mat = torch.diag(q_end)
        l_min = 0.25 * (d1_hp.T @ d1_hp) + 1.80 * (d2_hp.T @ d2_hp)
        l_max = 0.45 * (d1_hp.T @ d1_hp) + 5.50 * (d2_hp.T @ d2_hp)
        r_min = torch.linalg.solve(q_mat + l_min, q_mat)  # Exact elliptic resolvent for q -> 1
        r_max = torch.linalg.solve(q_mat + l_max, q_mat)  # Exact elliptic resolvent for q -> 0

        self.register_buffer("wall_s_grid", s_grid)
        self.register_buffer("wall_p_high", p_high)
        self.register_buffer("wall_d1_hp", d1_hp)
        self.register_buffer("wall_d2_hp", d2_hp)
        self.register_buffer("wall_resolvent_min", r_min)
        self.register_buffer("wall_resolvent_max", r_max)

    @torch.no_grad()
    def set_template(self, mean_nodes: torch.Tensor) -> None:
        p = torch.as_tensor(mean_nodes, dtype=torch.float32, device=self.template.device)
        self.template.copy_(p)

    def _solve_wall_sobolev_h2_elliptic(
        self,
        s_obs: torch.Tensor,
        w_obs: torch.Tensor,
        q_wall: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Theorem T2 Variational Sobolev H^2 Elliptic Resolvent (Eq. 8, 11, 12, 13):
        Applies the exact curvature-preserving 4th-order elliptic resolvent (Q_end + L(q, ell))^{-1} Q_end
        modulated spatially by eta(q(s)) = (1 - q(s))^gamma (Eq. 11 & 12) to BOTH the longitudinal
        coordinate s(u) and transverse width w(u), suppressing high-frequency sawtooth jaggedness and
        tangential bunching at rate O(n^{-4}) while preserving exact basal/apical endpoints and
        low-frequency anatomical wall curvature (Phi_low).
        """
        c = self.config.constraints
        b, m = s_obs.shape
        dev = s_obs.device
        dt = s_obs.dtype

        r_min = self.wall_resolvent_min.to(device=dev, dtype=dt)
        r_max = self.wall_resolvent_max.to(device=dev, dtype=dt)

        s_low = torch.matmul(s_obs, r_min.T)
        s_high = torch.matmul(s_obs, r_max.T)
        w_low = torch.matmul(w_obs, r_min.T)
        w_high = torch.matmul(w_obs, r_max.T)

        if q_wall is not None:
            q_vec = q_wall.reshape(b, m).clamp(0.05, 1.0)
            eta = (1.0 - q_vec) ** c.gamma_reliability
        else:
            eta = 0.50

        s_smooth = (1.0 - eta) * s_low + eta * s_high
        w_smooth = (1.0 - eta) * w_low + eta * w_high
        # Guarantee monotonic longitudinal progression in [0, 1] with exact endpoints 0 and 1
        s_smooth, _ = torch.cummax(s_smooth.clamp(0.0, 1.0), dim=-1)
        s_smooth = torch.cat([s_obs[:, :1].clamp(0.0, 0.0), s_smooth[:, 1:-1], s_obs[:, -1:].clamp(1.0, 1.0)], dim=-1)
        w_smooth = torch.cat([w_obs[:, :1], w_smooth[:, 1:-1], w_obs[:, -1:]], dim=-1)
        return s_smooth, w_smooth

    def _apply_sobolev_chart_resolvent(
        self,
        pts_raw: torch.Tensor,
        q_rel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project contour onto the intrinsic Base->Apex chart, solve the exact Theorem T2
        Sobolev H^2 elliptic resolvent on both walls, and reconstruct the C^2 smooth contour.
        """
        orig_shape = pts_raw.shape
        pts = pts_raw.reshape(-1, 65, 2)
        b = pts.shape[0]

        base = (pts[:, 0:1, :] + pts[:, 64:65, :]) / 2.0
        apex = pts[:, 32:33, :]
        axis = apex - base
        length = torch.sqrt(axis.square().sum(dim=-1, keepdim=True) + 1e-8)
        u = axis / length
        n = torch.stack((-u[..., 1], u[..., 0]), dim=-1)

        rel = pts - base
        s_cur = (rel * u).sum(-1) / length.squeeze(-1)
        w_cur = (rel * n).sum(-1) / length.squeeze(-1)

        if q_rel is not None:
            q_64 = q_rel.float()
            if q_64.ndim == 2 and pts_raw.ndim == 4:
                q_64 = q_64[:, None, :].expand(-1, pts_raw.shape[1], -1)
            q_flat = q_64.reshape(b, -1)
            q_65 = torch.cat([q_flat, q_flat[:, -1:]], dim=-1) if q_flat.shape[-1] == 64 else q_flat[:, :65]
            q1 = q_65[:, :33]
            q2 = torch.flip(q_65[:, 32:65], dims=[1])
        else:
            q1 = None
            q2 = None

        s1_smooth, w1_smooth = self._solve_wall_sobolev_h2_elliptic(s_cur[:, :33], w_cur[:, :33], q1)
        s2_rev, w2_rev = self._solve_wall_sobolev_h2_elliptic(
            torch.flip(s_cur[:, 32:65], dims=[1]),
            torch.flip(w_cur[:, 32:65], dims=[1]),
            q2,
        )
        s2_smooth = torch.flip(s2_rev, dims=[1])
        w2_smooth = torch.flip(w2_rev, dims=[1])

        s_full = torch.cat([s1_smooth[:, :32], s2_smooth], dim=1)
        w_full = torch.cat([w1_smooth[:, :32], w2_smooth], dim=1)
        pts_smooth = base + (s_full[..., None] * u + w_full[..., None] * n) * length
        return pts_smooth.reshape(orig_shape)

    def decode_canonical(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        shape, motion = (state[k].float() for k in ("z_shape", "z_motion"))
        if shape.ndim == 2:
            shape = shape[:, None].expand(-1, motion.shape[1], -1)
        ds = self.shape_decoder(shape).reshape(*shape.shape[:-1], 65, 2)
        dm = self.motion_decoder(torch.cat((shape, motion), -1))
        dm0 = self.motion_decoder(torch.cat((shape, torch.zeros_like(motion)), -1))
        disp = ds + (dm - dm0).reshape_as(ds)
        q_rel = state.get("q_reliability")

        # 1. Soft anatomical reference C_ref regularized by exact Theorem T2 Sobolev H^2 elliptic resolvent
        base_raw = diffeomorphic_contour_flow(self.template, disp)
        base_canon = self._apply_sobolev_chart_resolvent(base_raw, q_rel=q_rel)

        # 2. Theorem T1: K-step 2D Wendland C^2 compositional residual diffeomorphism phi_a = F_K o ... o F_1
        # Certified via Partition-of-Support Lipschitz bound B_k^{local} <= rho_max < 1 (Eq. 6-7)
        k_steps = self.config.constraints.num_flow_steps
        j_basis = self.geoflow_layer.num_basis
        raw_flow = self.flow_coeff_head(torch.cat((shape, motion), -1)).reshape(*shape.shape[:-1], k_steps, j_basis, 2)
        warped_base, flow_info = self.geoflow_layer(base_canon, raw_flow, certify=True)

        if "normal_disp" in state and state["normal_disp"] is not None:
            ndisp = state["normal_disp"].float()
            full_raw = diffeomorphic_contour_flow(self.template, disp + ndisp)
            full_canon = self._apply_sobolev_chart_resolvent(full_raw, q_rel=q_rel)
            full_canon, _ = self.geoflow_layer(full_canon, raw_flow, certify=True)

            # 3. Section 5.4 (Eq. 23): Confidence-Conditioned Soft Volume Coordination
            # Instead of hard-pulling volume back to base_canon, soft coordination weight
            # beta_vol = 0.55 * (1 - q_mean)^2 + 0.15 trusts high-confidence boundary updates
            # while regularizing scale when boundary evidence q is weak/occluded!
            from echoseg.losses.dynamic_geometry_losses import differentiable_simpson_volume
            orig_shape = full_canon.shape
            b_flat = warped_base.reshape(-1, 65, 2)
            f_flat = full_canon.reshape(-1, 65, 2)
            v_base, _, _ = differentiable_simpson_volume(b_flat)
            v_full, _, _ = differentiable_simpson_volume(f_flat)
            if q_rel is not None:
                q_bar = q_rel.float().mean(dim=-1, keepdim=True)
                if q_bar.ndim == 2 and full_canon.ndim == 4:
                    q_bar = q_bar[:, None, :].expand(-1, full_canon.shape[1], -1).reshape(-1, 1)
                else:
                    q_bar = q_bar.reshape(-1, 1)
                beta_vol = torch.clamp(0.20 + 0.65 * ((1.0 - q_bar) ** 2.0), 0.15, 0.85)
            else:
                beta_vol = 0.50
            ratio_v = (v_base.clamp_min(1e-5) / v_full.clamp_min(1e-5)).pow(1.0 / 3.0).clamp(0.85, 1.18)[:, None]
            scale_vol = 1.0 + beta_vol * (ratio_v - 1.0)
            center_f = f_flat.mean(dim=-2, keepdim=True)
            full_canon = (center_f + (f_flat - center_f) * scale_vol[:, :, None]).reshape(orig_shape)
            return full_canon, flow_info

        return warped_base, flow_info

    def forward(self, state: Dict[str, Any]) -> Dict[str, Any]:
        with torch.autocast(device_type=self.template.device.type, enabled=False):
            canonical, flow_info = self.decode_canonical(state)
            pose = state["pose"].float()
            angle = pose[..., 2]
            co, si = angle.cos(), angle.sin()
            rotation = torch.stack((co, -si, si, co), -1).reshape(*angle.shape, 2, 2)
            nodes = torch.matmul(canonical, rotation.transpose(-1, -2))
            nodes = nodes * pose[..., 3:4, None].exp() + pose[..., None, :2]
            out = geometry_from_nodes(nodes)
            out["flow_diagnostics"] = flow_info
            return out


class GeoFlowUpdater(nn.Module):
    """Unified GeoFlowNet Updater combining latent pose/shape recurrence with the
    Theorem T2/T4/T5 DifferentiableGeometricSolver (Sobolev H^2 + Damped GN + Armijo).
    """

    def __init__(self, cfg: GeoFlowConfig) -> None:
        super().__init__()
        self.config = cfg
        self.shape_summary = nn.Linear(cfg.shape_dim, 16)
        self.token_projection = nn.Linear(
            3 * cfg.normal_candidates + 2 + 12 + 1 + len(cfg.neighbor_offsets) + cfg.encoder_channels + 16,
            cfg.token_dim,
        )
        self.iteration_embedding = nn.Embedding(cfg.iterations, cfg.token_dim)
        self.position_projection = nn.Linear(3, cfg.token_dim)
        layer = nn.TransformerEncoderLayer(
            cfg.token_dim, cfg.updater_heads, 2 * cfg.token_dim, dropout=0.0, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, cfg.updater_layers, enable_nested_tensor=False)
        state_dim = cfg.shape_dim + cfg.motion_dim + 4
        self.recurrent = nn.GRUCell(cfg.token_dim, state_dim)
        self.increment = mlp(state_dim, (cfg.token_dim,), state_dim, small_output=True)
        self.manifold_pullback = mlp(16 * cfg.token_dim, (2 * cfg.token_dim,), state_dim, small_output=True)
        self.normal_step_scale = nn.Parameter(torch.zeros(1))

        # Theorem T2 & T5 modules
        self.metric_head = StructureMetricHead(num_nodes=cfg.boundary_samples, constraints=cfg.constraints)
        self.gn_solver = DifferentiableGeometricSolver(
            num_stations=cfg.boundary_samples,
            num_modes=cfg.num_fourier_modes,
            constraints=cfg.constraints,
        )

    def forward(
        self,
        state: Dict[str, Any],
        obs_packet,
        iteration: int,
        target_index: torch.Tensor,
        image_size: Tuple[int, int],
    ) -> Tuple[Dict[str, Any], Any, Any]:
        c = self.config
        obs = obs_packet.diagnostics["raw_obs"]
        with torch.autocast(device_type=obs["candidates"].device.type, enabled=False):
            p = obs["fused_prob"].float()
            b, n, k = p.shape
            coordinates = pixel_to_normalized(obs["candidates"], image_size).flatten(-2)
            center = pixel_to_normalized(obs["centers"], image_size)
            if obs["neighbor_prob"].shape[2]:
                null = obs["match_null"].mean((-2, -1))
                match_entropy = obs["match_entropy"].mean((-2, -1))
                mass = obs["match_valid_mass"].mean((-2, -1))
                cycle = torch.linalg.vector_norm(obs["cycle_residual"], dim=-1).mean((-2, -1)) / max(image_size)
                back_null = obs["backward_null"].mean((-2, -1))
            else:
                null = back_null = p.new_ones(b, n)
                match_entropy = mass = cycle = p.new_zeros(b, n)

            offsets = obs["candidate_offsets"] / max(image_size)
            mean = (p * offsets).sum(-1)
            variance = (p * (offsets - mean[..., None]).square()).sum(-1)
            h_norm = entropy(p) / math.log(k)
            var_unif = offsets.square().mean().clamp_min(1e-8)
            precision = torch.clamp((1.0 - h_norm) * (var_unif / (variance + var_unif)), min=0.0, max=1.0)
            natural_grad = precision * mean
            damped_var = variance * (2.0 - precision)
            stats = torch.stack((
                h_norm, p.amax(-1), p[..., 0] + p[..., -1],
                natural_grad, damped_var, null, match_entropy, mass, cycle, back_null,
                obs["frame_weights"][..., 0], obs["candidate_valid"].float().mean(-1),
            ), -1)

            shape = state["z_shape"] if state["z_shape"].ndim == 2 else select_frame(state["z_shape"], target_index)
            summary = self.shape_summary(shape)[:, None].expand(-1, n, -1)
            frame_weights = F.pad(obs["frame_weights"], (0, 1 + len(c.neighbor_offsets) - obs["frame_weights"].shape[-1]))
            token_input = torch.cat((p, coordinates, center, stats, frame_weights, obs["local_feature"], summary), -1)
            u = torch.linspace(0.0, 1.0, n, device=p.device)
            position = torch.stack((u, (u * math.pi).sin(), (u * math.pi).cos()), -1)
            tokens = self.token_projection(token_input) + self.position_projection(position)[None]
            tokens = tokens + self.iteration_embedding.weight[iteration]
            tokens = self.transformer(tokens)

            pooled = tokens.mean(1)
            station_tokens = F.adaptive_avg_pool1d(tokens.transpose(1, 2), 16).flatten(1)
            motion = select_frame(state["z_motion"], target_index)
            pose = select_frame(state["pose"], target_index)
            normalized_pose = pose / pose.new_tensor((image_size[1], image_size[0], 1.0, 5.0))
            hidden = torch.cat((shape, motion, normalized_pose), -1)
            delta = (self.increment(self.recurrent(pooled, hidden)) + self.manifold_pullback(station_tokens)).tanh()
            ds, dm, dp = delta.split((c.shape_dim, c.motion_dim, 4), -1)
            scale = min(image_size) / 112.0
            schedule = 1.0 / (iteration + 1)
            ds, dm = 0.5 * schedule * ds, 0.6 * schedule * dm
            dp = dp * dp.new_tensor((8.0 * scale, 8.0 * scale, 0.20, 0.25)) * schedule
            target = F.one_hot(target_index, state["pose"].shape[1]).float()[..., None]
            next_shape = state["z_shape"] + ds
            next_pose = state["pose"] + target * dp[:, None]

            # Theorem T2: Spatially varying Sobolev H^2 metric L(q(s), ell(s))
            metric_packet = self.metric_head(obs["centers"].float(), obs_packet.q_inlier)

            # Theorem T4 & T5: Constrained Damped Gauss-Newton with Sobolev H^2 & Armijo verification
            step_nodes_px, solver_report, _ = self.gn_solver.solve_normal_subspace_step(
                obs_packet, metric_packet, obs["normals"].float(), iteration
            )

            pose_tgt = select_frame(next_pose, target_index).float()
            ang = pose_tgt[..., 2]
            co, si = ang.cos(), ang.sin()
            inv_rot = torch.stack((co, si, -si, co), -1).reshape(*ang.shape, 2, 2)
            scale_px = pose_tgt[..., 3:4, None].exp().clamp_min(1.0)
            gn_gain = 0.35 + 0.65 * self.normal_step_scale.sigmoid()
            step_canon = torch.matmul(gn_gain * schedule * step_nodes_px, inv_rot.transpose(-1, -2)) / scale_px

            prev_ndisp = state.get("normal_disp")
            if prev_ndisp is None:
                prev_ndisp = state["pose"].new_zeros(b, state["pose"].shape[1], 65, 2)
            next_ndisp = prev_ndisp + target[..., None] * step_canon[:, None]

            new_state = dict(
                z_shape=next_shape,
                z_motion=state["z_motion"] + target * dm[:, None],
                pose=next_pose,
                normal_disp=next_ndisp,
                q_reliability=obs_packet.q_inlier.detach(),
            )
            return new_state, metric_packet, solver_report


class GeoFlowNet(nn.Module):
    """Unified GeoFlowNet Architecture (Nano / Small / Medium / Large / XLarge).

    Maintains weight compatibility with DynamicGeometryEcho for encoder/initializer/decoder/observation/updater
    while upgrading the mathematical core to Theorems T1-T5.
    """

    def __init__(self, cfg: GeoFlowConfig | str | None = None) -> None:
        super().__init__()
        if isinstance(cfg, str):
            cfg = build_geoflownet_scale_config(cfg)
        elif cfg is None:
            cfg = GeoFlowConfig()
        self.config = cfg

        # Build compatible DynamicGeometryConfig for shared visual encoder & observation primitives
        dg_cfg = DynamicGeometryConfig(
            input_size=cfg.input_size,
            in_channels=cfg.in_channels,
            encoder_channels=cfg.encoder_channels,
            shape_dim=cfg.shape_dim,
            motion_dim=cfg.motion_dim,
            decoder_hidden=cfg.decoder_hidden,
            initializer_dim=cfg.initializer_dim,
            initializer_layers=cfg.initializer_layers,
            initializer_heads=cfg.initializer_heads,
            iterations=cfg.iterations,
            normal_search_radius_px=cfg.normal_search_radius_px,
            normal_candidates=cfg.normal_candidates,
            boundary_samples=cfg.boundary_samples,
            neighbor_offsets=cfg.neighbor_offsets,
            correspondence_radius_px=cfg.correspondence_radius_px,
            correspondence_grid_size=cfg.correspondence_grid_size,
            observation_hidden=cfg.observation_hidden,
            token_dim=cfg.token_dim,
            updater_layers=cfg.updater_layers,
            updater_heads=cfg.updater_heads,
            scale_variant=cfg.scale_variant,
        )
        self.encoder = FrameEncoder(dg_cfg)
        self.initializer = GeometryInitializer(dg_cfg)
        self.decoder = GeoFlowDecoder(cfg)
        self.observation = BoundaryObservation(dg_cfg)
        self.evidence_head = EvidenceHead(self.observation, cfg.constraints)
        self.updater = GeoFlowUpdater(cfg)

    def set_template(self, mean_nodes: torch.Tensor) -> None:
        self.decoder.set_template(mean_nodes)

    def encode_frames(self, frames: torch.Tensor) -> List[torch.Tensor]:
        return self.encoder(frames)

    def forward(self, frames, frame_valid=None, time=None, target_index=None) -> Dict[str, Any]:
        if isinstance(frames, dict):
            features = frames["features"]
            image_size = tuple(frames["image_size"])
            b, t = features[0].shape[:2]
            device = features[0].device
        else:
            features = self.encode_frames(frames)
            b, t = frames.shape[:2]
            image_size = tuple(frames.shape[-2:])
            device = frames.device

        valid = torch.ones(b, t, dtype=torch.bool, device=device) if frame_valid is None else torch.as_tensor(frame_valid, device=device, dtype=torch.bool)
        if target_index is None:
            target = torch.full((b,), t // 2, dtype=torch.long, device=device)
        else:
            raw = torch.as_tensor(target_index, device=device)
            target = raw.long().expand(b) if raw.ndim == 0 else raw.long()
        clock = torch.arange(t, device=device, dtype=torch.float32)[None].expand(b, -1) if time is None else torch.as_tensor(time, dtype=torch.float32, device=device)
        clock = clock.masked_fill(~valid, 0.0)

        with torch.autocast(device_type=device.type, enabled=False):
            state = self.initializer(features, valid, clock, image_size, target)
            initial_state = state
            initial_geometry = self.decoder(state)
            geometry_all = initial_geometry
            history = []
            solver_reports = []
            for iteration in range(self.config.iterations):
                geometry = select_geometry(geometry_all, target)
                obs_packet = self.evidence_head(
                    features, geometry, valid, clock, target, image_size, iteration, geometry_all=geometry_all
                )
                state, metric_packet, solver_report = self.updater(state, obs_packet, iteration, target, image_size)
                geometry_all = self.decoder(state)
                entry = {
                    "geometry": select_geometry(geometry_all, target),
                    "observations": obs_packet.diagnostics["raw_obs"],
                    "obs_packet": obs_packet,
                    "metric_packet": metric_packet,
                    "solver_report": solver_report,
                }
                history.append(entry)
                solver_reports.append(solver_report)

            final = history[-1]["geometry"]
            p_chunk = 2048 if torch.is_grad_enabled() else max(2048, image_size[0] * image_size[1])
            s_chunk = 32 if torch.is_grad_enabled() else 65
            mask = soft_rasterize(
                final["polygon"], image_size, tau=1.0, pixel_chunk_size=p_chunk, segment_chunk_size=s_chunk
            )

        return dict(
            geometry=final,
            soft_mask=mask,
            initial_geometry=initial_geometry,
            history=history,
            state=state,
            initial_state=initial_state,
            solver_reports=solver_reports,
            target_index=target,
            frame_valid=valid,
            time=clock,
        )
