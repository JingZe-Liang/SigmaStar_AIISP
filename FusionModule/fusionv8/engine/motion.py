"""Binary motion risk from the two nearest neighbors, without external flow."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reliable_static_mask(base: torch.Tensor, neighbors: torch.Tensor,
                         flows: torch.Tensor, confidence: torch.Tensor,
                         ambiguity: torch.Tensor, available: torch.Tensor,
                         flow_limit: float, difference_limit: float,
                         confidence_floor: float, ambiguity_ceiling: float,
                         boundary_radius: int) -> torch.Tensor:
    """Only pixels passing both temporal checks are static; all others are motion."""
    static = torch.ones_like(confidence[:, 0], dtype=torch.bool)
    observed = torch.zeros_like(static)
    for index in range(2):
        usable = available[:, index, None, None, None] > 0
        difference = (base - neighbors[:, index]).abs().mean(dim=1, keepdim=True)
        difference = F.avg_pool2d(difference, 5, stride=1, padding=2, count_include_pad=False)
        flow_size = flows[:, index].square().sum(dim=1, keepdim=True).sqrt()
        ambiguous_change = ((ambiguity[:, index] > ambiguity_ceiling)
                            & (difference > difference_limit / 3.0))
        consistent = ((flow_size <= flow_limit)
                      & (difference <= difference_limit)
                      & (confidence[:, index] >= confidence_floor)
                      & ~ambiguous_change)
        static = static & (~usable | consistent)
        observed = observed | usable
    static = static & observed
    if boundary_radius:
        motion = F.max_pool2d((~static).float(), 2 * boundary_radius + 1,
                              stride=1, padding=boundary_radius)
        static = motion == 0
    return static.float().detach()
