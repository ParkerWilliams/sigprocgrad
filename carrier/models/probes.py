"""Probe heads: family logits and per-family normalised slots (spec 5.3).

These are **load-bearing at walk time**, not diagnostics (spec 5.3, 6.1). At every
walk step the family comes from ``argmax(family_logits(z))`` -- hard, no gradient --
and the slots come from ``slot_head(z)``, which is the *only* path by which the
task gradient reaches ``z``. If the walk misbehaves, gates M2-G4 and M2-G10 are
the first suspects.

The slot head emits ``N_FAMILIES x MAX_SLOTS`` values, read by family index. Spec
5.3 says "12 sigmoid slots" but also requires per-family slots selected by family
index with at most 3 slots each, which is 8 x 3 = 24; see decision D5. A single
shared 3-slot head across families is exactly what spec 12 warns will tangle
gradients and fail M2-G10.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import AE, AECfg
from ..grammar import FAMILIES, MAX_SLOTS, N_FAMILIES

__all__ = ["ProbeHeads", "SLOT_MASK_TABLE"]

# [N_FAMILIES, MAX_SLOTS] float: 1 where the family really has that slot.
SLOT_MASK_TABLE = torch.zeros(N_FAMILIES, MAX_SLOTS)
for _fam in FAMILIES:
    SLOT_MASK_TABLE[_fam.fid, : _fam.n_slots] = 1.0


class ProbeHeads(nn.Module):
    def __init__(self, cfg: AECfg = AE):
        super().__init__()
        self.cfg = cfg
        self.trunk = nn.Sequential(
            nn.Linear(cfg.d_z, cfg.probe_hidden),
            nn.GELU(),
        )
        self.family = nn.Linear(cfg.probe_hidden, N_FAMILIES)
        self.slots = nn.Linear(cfg.probe_hidden, N_FAMILIES * MAX_SLOTS)
        self.register_buffer("slot_mask", SLOT_MASK_TABLE.clone(), persistent=False)
        for module in (self.family, self.slots):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``z``: ``[B, d_z]`` -> (family logits ``[B, 8]``, slots ``[B, 8, 3]`` in (0,1))."""
        h = self.trunk(z)
        logits = self.family(h)
        slots = torch.sigmoid(self.slots(h)).reshape(-1, N_FAMILIES, MAX_SLOTS)
        return logits, slots

    def slots_for(self, z: torch.Tensor, fids: torch.Tensor) -> torch.Tensor:
        """Normalised slots of the selected family per item: ``[B, MAX_SLOTS]``."""
        _, slots = self(z)
        idx = fids.view(-1, 1, 1).expand(-1, 1, MAX_SLOTS)
        return torch.gather(slots, 1, idx).squeeze(1)

    def predict(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Hard family choice and its normalised slots -- the walk's read of ``z``."""
        logits, slots = self(z)
        fids = logits.argmax(dim=-1)
        idx = fids.view(-1, 1, 1).expand(-1, 1, MAX_SLOTS)
        return fids, torch.gather(slots, 1, idx).squeeze(1)
