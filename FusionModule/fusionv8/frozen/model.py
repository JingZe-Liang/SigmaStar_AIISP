"""Selected v8: preserved v16 joint computation with explicit sensor calibration."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from correspondence import SoftCorrespondence, correspondence_loss, warp
from motion import reliable_static_mask
from multiscale import Reconstruction, DetailReconstruction
from temporal_v8 import SignedEvidenceCorrection, temporal_statistics

class FGRFv8(nn.Module):
    def __init__(self, channels: int = 48, match_channels: int = 16, search_radius: int = 3,
                 residual_max: float = 0.03, motion_flow_limit: float = 0.75,
                 motion_difference_limit: float = 0.003, motion_confidence_floor: float = 0.7,
                 motion_ambiguity_ceiling: float = 0.999, motion_boundary_radius: int = 4, deep_blocks: int = 4, temporal_variant: str = "v8_sensor"):
        super().__init__()
        self.reconstruction = Reconstruction(channels, deep_blocks)
        self.matcher = SoftCorrespondence(match_channels, search_radius)
        self.temporal_variant = temporal_variant
        self.detail_net = DetailReconstruction(channels, residual_max)
        self.temporal_corrector = SignedEvidenceCorrection(channels, residual_max, sensor_calibration=(temporal_variant=="v8_sensor")) if temporal_variant in ("v8","v8_sensor") else None
        self.motion_settings = (motion_flow_limit, motion_difference_limit,
                                motion_confidence_floor, motion_ambiguity_ceiling,
                                motion_boundary_radius)

    def forward(self, batch: dict[str, torch.Tensor], support: torch.Tensor | None = None,
                match_objective: bool = False) -> dict[str, torch.Tensor]:
        noisy, base, temporal = batch["noisy"], batch["base"], batch["temporal"]
        aligned_noisy, aligned_base, confidences, matching = [], [], [], []
        nearest_base, nearest_flow, nearest_confidence, nearest_ambiguity = [], [], [], []
        neighbor_count = batch["neighbors_base"].shape[1]
        use_linear = self.temporal_variant in ('v8','v8_sensor') and 'neighbors_linear_noisy' in batch
        raw_neighbors = batch['neighbors_noisy']
        if neighbor_count < 2 or neighbor_count % 2:
            raise ValueError("Expected paired past and future neighbors")
        nearest_indices = (neighbor_count // 2 - 1, neighbor_count // 2)
        for index in range(neighbor_count):
            neighbor_base = batch["neighbors_base"][:, index]
            # Coordinate precision matters for Bayer textures and full-frame use.
            with torch.autocast(device_type=base.device.type, enabled=False):
                forward, backward, confidence, aligned, valid, ambiguity = self.matcher(base.float(), neighbor_base.float())
                warped_noisy, noisy_valid = warp(raw_neighbors[:, index].float(), forward)
            difference = F.avg_pool2d((base - neighbor_base).abs().mean(1, keepdim=True),
                                      5, 1, 2, count_include_pad=False)
            # A certified stationary patch is already in the reference pixel
            # grid. Avoid bilinear low-pass filtering of this detail evidence.
            stationary = ((difference <= self.motion_settings[1])
                          & (forward.detach().square().sum(1, keepdim=True).sqrt() <= self.motion_settings[0])
                          & (confidence >= self.motion_settings[2]))
            stationary = stationary & ~(F.max_pool2d((~stationary).float(), 7, 1, 3) > 0)
            warped_noisy = torch.where(stationary, raw_neighbors[:, index], warped_noisy)
            aligned = torch.where(stationary, neighbor_base, aligned)
            aligned_base.append(aligned)
            aligned_noisy.append(warped_noisy)
            confidences.append(confidence * noisy_valid * stationary)
            if index in nearest_indices:
                nearest_base.append(neighbor_base)
                nearest_flow.append(forward.detach())
                nearest_confidence.append((confidence * noisy_valid).detach())
                nearest_ambiguity.append(ambiguity)
            if match_objective:
                # Warmup must use the actual warped image, not the zero-flow
                # detail bypass, or correspondence photometric gradients vanish.
                with torch.autocast(device_type=base.device.type, enabled=False):
                    actual_aligned, _ = warp(neighbor_base.float(), forward)
                    matching.append(correspondence_loss(base.float(), neighbor_base.float(), forward, backward, actual_aligned, valid))
        neighbors_noisy = torch.stack(aligned_noisy, dim=1)
        neighbors_base = torch.stack(aligned_base, dim=1)
        confidence = torch.stack(confidences, dim=1)
        availability = batch.get("neighbor_available")
        if availability is None:
            availability = base.new_ones((base.shape[0], neighbor_count))
        static_mask = reliable_static_mask(
            base, torch.stack(nearest_base, dim=1), torch.stack(nearest_flow, dim=1),
            torch.stack(nearest_confidence, dim=1), torch.stack(nearest_ambiguity, dim=1),
            availability[:, list(nearest_indices)], *self.motion_settings)
        motion_mask = 1.0 - static_mask
        safe_static = static_mask * F.avg_pool2d(static_mask, 5, 1, 2, count_include_pad=False)
        # Erode then blur by the same radius: exactly zero on every invalid
        # pixel, while tapering the low branch smoothly into safe static regions.
        eroded=1-F.max_pool2d(1-static_mask,21,1,10)
        low_window=F.avg_pool2d(eroded,21,1,10,count_include_pad=False)
        low_window=low_window*static_mask
        features = self.reconstruction.encode(noisy, base, temporal)
        band_gates, fusion_delta = self.reconstruction.fuse(features, base, temporal, safe_static.detach())
        alpha_raw = band_gates.mean(1, keepdim=True)
        alpha = alpha_raw * safe_static
        fused = base.float() + safe_static.float() * fusion_delta
        residual = torch.zeros_like(base)
        temporal_confidence = torch.zeros_like(alpha)
        if support is not None:
            selections = support[:, None] if support.ndim == 2 else support
            if selections.ndim != 3 or selections.shape[2] != neighbor_count:
                raise ValueError("Support must have shape [batch, neighbors] or [batch, groups, neighbors]")
            residuals, group_confidences = [], []
            variance_groups, effective_groups = [], []
            rho = batch.get("noise_rho", base.new_zeros((base.shape[0],4)))
            radius = neighbor_count//2
            offsets = torch.tensor([i for i in range(-radius,radius+1) if i],device=base.device)
            for selection in selections.unbind(dim=1):
                selection = selection * availability
                weights = confidence * selection[:, :, None, None, None]
                total = weights.sum(dim=1).clamp_min(1e-6)
                mean_noisy = (neighbors_noisy * weights).sum(dim=1) / total
                mean_base = (neighbors_base * weights).sum(dim=1) / total
                group_confidence = (weights.sum(dim=1) / selection.sum(dim=1)[:, None, None, None].clamp_min(1)).clamp(0, 1)
                correction = self.detail_net(fused, base, temporal, mean_noisy, mean_base, group_confidence, features)
                residuals.append(correction*safe_static)
                group_confidences.append(group_confidence)
            residual = torch.stack(residuals).mean(dim=0)
            temporal_confidence = torch.stack(group_confidences).mean(dim=0)
            if self.temporal_variant in ('v8','v8_sensor'):
                if not use_linear:raise ValueError('v8 signed evidence requires linear RAW and ADC validity')
                joint=selections.sum(1).clamp(0,1)*availability
                physical=batch['neighbors_linear_valid'].amin(2,keepdim=True)
                weights=confidence*joint[:,:,None,None,None]*physical
                # Every nonzero weight certifies the unchanged, stationary pixel
                # grid. No interpolated/warped RAW detail is introduced here.
                mean_raw,variance,effective,noise_features=temporal_statistics(batch['neighbors_linear_noisy'],weights,offsets,rho)
                total=weights.sum(1)
                mean_base=(neighbors_base.float()*weights).sum(1)/total.clamp_min(1e-7)
                reliability=(total/joint.sum(1)[:,None,None,None].clamp_min(1)).clamp(0,1)
                supported_static=static_mask*(total>1e-7).float()
                low_window=F.avg_pool2d(1-F.max_pool2d(1-supported_static,21,1,10),21,1,10,count_include_pad=False)*supported_static
                extra=self.temporal_corrector(fused+residual,base,temporal,mean_raw,mean_base,reliability,noise_features,features[0],safe_static,low_window,sensor_id=batch.get('sensor_id'))
                residual=residual+extra

        return {"band_gates": band_gates, "alpha": alpha, "alpha_raw": alpha_raw, "base": base, "temporal": temporal, "fused": fused, "residual": residual, "output": fused + residual,
                "aligned_noisy": neighbors_noisy, "confidence": confidence,
                "temporal_confidence": temporal_confidence, "static_mask": static_mask,
                "motion_mask": motion_mask,
                "match_loss": torch.stack(matching).mean() if matching else fused.new_zeros(())}
