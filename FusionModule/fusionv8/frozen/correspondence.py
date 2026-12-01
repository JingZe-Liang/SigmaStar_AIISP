"""Trainable coarse-to-fine local soft correspondence, without pretrained flow."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def warp(source: torch.Tensor, displacement: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, height, width = source.shape
    yy, xx = torch.meshgrid(torch.arange(height, device=source.device), torch.arange(width, device=source.device), indexing="ij")
    x = xx[None].to(displacement.dtype) + displacement[:, 0]
    y = yy[None].to(displacement.dtype) + displacement[:, 1]
    valid = ((x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)).unsqueeze(1).to(source.dtype)
    grid = torch.stack((2 * x / max(width - 1, 1) - 1, 2 * y / max(height - 1, 1) - 1), dim=-1)
    return F.grid_sample(source, grid, padding_mode="border", align_corners=True), valid


def resize_flow(flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    old_h, old_w = flow.shape[-2:]
    result = F.interpolate(flow, size=size, mode="bilinear", align_corners=True)
    result[:, 0] *= size[1] / old_w
    result[:, 1] *= size[0] / old_h
    return result


class SoftCorrespondence(nn.Module):
    def __init__(self, channels: int = 16, search_radius: int = 3):
        super().__init__()
        self.search_radius = search_radius
        self.encoder = nn.Sequential(nn.Conv2d(4, channels, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU())
        self.temperature = nn.Parameter(torch.tensor(5.0))

    def _local(self, reference: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        radius = self.search_radius
        batch, channels, height, width = reference.shape
        reference = F.normalize(reference, dim=1)
        source = F.normalize(source, dim=1)
        patches = F.unfold(source, 2 * radius + 1, padding=radius).reshape(batch, channels, (2 * radius + 1) ** 2, height, width)
        scores = (reference.unsqueeze(2) * patches).sum(dim=1)
        weights = torch.softmax(scores * self.temperature.clamp(1.0, 30.0), dim=1)
        probabilities = weights.float().clamp_min(1e-8)
        ambiguity = -(probabilities * probabilities.log()).sum(dim=1, keepdim=True)
        ambiguity = (ambiguity / math.log(weights.shape[1])).clamp(0, 1)
        offsets = torch.arange(-radius, radius + 1, device=reference.device, dtype=reference.dtype)
        yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
        displacement = torch.stack(((weights * xx.flatten()[None, :, None, None]).sum(dim=1),
                                    (weights * yy.flatten()[None, :, None, None]).sum(dim=1)), dim=1)
        return displacement, ambiguity

    def _direction(self, reference: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        full_size = reference.shape[-2:]
        flow = None
        for divisor in (8, 2):
            size = (max(1, full_size[0] // divisor), max(1, full_size[1] // divisor))
            ref = self.encoder(F.interpolate(reference, size=size, mode="area"))
            src = self.encoder(F.interpolate(source, size=size, mode="area"))
            if flow is not None:
                flow = resize_flow(flow, size)
                src, _ = warp(src, flow)
            update, ambiguity = self._local(ref, src)
            flow = update if flow is None else flow + update
        return resize_flow(flow, full_size), F.interpolate(ambiguity, size=full_size, mode="bilinear", align_corners=False)

    def forward(self, reference: torch.Tensor, source: torch.Tensor):
        forward, ambiguity = self._direction(reference, source)
        backward, _ = self._direction(source, reference)
        aligned, valid = warp(source, forward)
        backward_aligned, _ = warp(backward, forward)
        cycle = (forward + backward_aligned).square().sum(dim=1, keepdim=True).sqrt()
        photometric = (reference - aligned).abs().mean(dim=1, keepdim=True)
        confidence = (valid * torch.exp(-cycle.detach() / 2.0) * torch.exp(-photometric.detach() / 0.06)).detach()
        return forward, backward, confidence, aligned, valid, ambiguity.detach()


def correspondence_loss(reference: torch.Tensor, source: torch.Tensor, forward: torch.Tensor,
                        backward: torch.Tensor, aligned: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    reverse_aligned, reverse_valid = warp(reference, backward)
    reverse_flow, _ = warp(backward, forward)
    cycle = (forward + reverse_flow).abs().mean(dim=1, keepdim=True)
    photo = ((reference - aligned).square() + 1e-4).sqrt().mean(dim=1, keepdim=True)
    reverse_photo = ((source - reverse_aligned).square() + 1e-4).sqrt().mean(dim=1, keepdim=True)
    edge_x = (reference[..., :, 1:] - reference[..., :, :-1]).abs().mean(dim=1, keepdim=True)
    edge_y = (reference[..., 1:, :] - reference[..., :-1, :]).abs().mean(dim=1, keepdim=True)
    smooth = ((forward[..., :, 1:] - forward[..., :, :-1]).abs() * torch.exp(-10 * edge_x)).mean()
    smooth += ((forward[..., 1:, :] - forward[..., :-1, :]).abs() * torch.exp(-10 * edge_y)).mean()
    return (photo * valid).sum() / valid.sum().clamp_min(1) + (reverse_photo * reverse_valid).sum() / reverse_valid.sum().clamp_min(1) + 0.05 * (cycle * valid).sum() / valid.sum().clamp_min(1) + 0.01 * smooth
