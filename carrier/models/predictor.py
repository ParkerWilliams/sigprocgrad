"""The edit predictor ``P`` (spec 5.3, 5.4).

``P(z_A, e)`` predicts ``z_B`` for ``B = apply_edit(A, e)``. This is the carrier of
directional structure in the latent space: it does not supervise where programs
*are*, it supervises how latents *move* under edits -- which is training data for
the geometry the walk will traverse.

    MLP: [z (64) || e (15)] -> 256 -> 256 -> 64, GELU, residual from z

The residual is initialised near zero so an untrained predictor says "this edit
barely moves z", which is the right prior for a small nudge and keeps early
training from thrashing the encoder through the EMA target.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import AE, AECfg

__all__ = ["EditPredictor", "edit_loss"]


class EditPredictor(nn.Module):
    def __init__(self, cfg: AECfg = AE):
        super().__init__()
        self.cfg = cfg
        h = cfg.pred_hidden
        self.net = nn.Sequential(
            nn.Linear(cfg.d_z + cfg.edit_dim, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, cfg.d_z),
        )
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # near-zero output at init -> P(z, e) ~ z
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, z: torch.Tensor, edit: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, edit], dim=-1))


def edit_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    z_a: torch.Tensor | None = None,
    w_displacement: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """The JEPA-over-edits objective (spec 5.4), in two halves.

        absolute:     1 - cos(P(z_A, e),       sg[E_ema(src_B)])
        displacement: 1 - cos(P(z_A, e) - z_A, sg[E_ema(src_B) - z_A])

    The spec writes only the absolute term, but its prose describes the
    displacement one ("it supervises how latents *move* under edits") and its own
    gate M2-G6 measures exactly the displacement cosine. Measured on a 1500-step
    run, the absolute term alone cannot carry that: it scored 0.0377 while a
    predictor that simply returns ``z_A`` scores 0.0463, because the embedding
    cloud sits in a narrow cone (||mean z|| = 21.3 against a spread of 7.6, median
    pairwise cosine 0.887). Nearly all of the absolute cosine is explained by
    where the cloud *is*, leaving about 0.009 of usable signal, and the measured
    displacement cosine was 0.0138 against a threshold of 0.80.

    So both terms are optimised. The spec's formula is kept, not replaced, so
    retrieval (M2-G5) is still directly supervised. See notes/decisions.md D13.

    ``target`` must already be detached. With the residual predictor,
    ``pred - z_a`` is exactly the MLP's output, so the displacement term
    supervises the MLP directly.
    """
    cos = torch.nn.functional.cosine_similarity
    l_abs = (1.0 - cos(pred, target, dim=-1)).mean()
    if z_a is None or w_displacement <= 0.0:
        return l_abs, {"edit_abs": l_abs.item(), "edit_disp": float("nan")}
    z_det = z_a.detach()
    l_disp = (1.0 - cos(pred - z_det, target - z_det, dim=-1)).mean()
    total = (1.0 - w_displacement) * l_abs + w_displacement * l_disp
    return total, {"edit_abs": l_abs.item(), "edit_disp": l_disp.item()}
