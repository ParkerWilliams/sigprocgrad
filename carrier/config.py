"""All constants from the spec, one frozen dataclass per section.

No magic numbers anywhere else in the package: if a number appears in the spec,
it appears here and is read from here.

Structural tables (the family/slot definitions) live in ``grammar.py`` because
they are structure, not scalars; every scalar in them is still a literal from
spec section 4.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# section 3 -- the task
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalCfg:
    """Spec section 3.1 / 3.3 / 3.4."""

    n: int = 8192
    fs: float = 1024.0
    trim: int = 256  # discarded at each end before SI-SNR (part of the metric)

    # per-episode sampling ranges; log-uniform for frequencies and amplitudes,
    # uniform for phases (spec 3.1).
    a_c: tuple[float, float] = (5.0, 10.0)
    f_c: tuple[float, float] = (1.0, 4.0)
    a_s: tuple[float, float] = (0.1, 0.3)
    f_s: tuple[float, float] = (60.0, 160.0)
    sigma: tuple[float, float] = (0.05, 0.25)

    # oracle: ideal brick-wall bandpass of half-width this many Hz, centred on
    # the true f_s, exempt from the attenuation budget (spec 3.4).
    oracle_halfwidth_hz: float = 2.0

    # episode sets (spec 3.1). half-open [lo, hi).
    walk_dev_seeds: tuple[int, int] = (0, 200)
    test_seeds: tuple[int, int] = (10000, 10200)

    # generation-time assertions (spec 3.1 "derived properties").
    assert_csr_db: tuple[float, float] = (24.0, 41.0)
    assert_raw_si_snr_max_db: float = -20.0

    @property
    def duration_s(self) -> float:
        return self.n / self.fs

    @property
    def bin_hz(self) -> float:
        return self.fs / self.n

    @property
    def nyquist_hz(self) -> float:
        return self.fs / 2.0


# --------------------------------------------------------------------------
# section 4 -- program space
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GrammarCfg:
    """Spec section 4.1 / 4.2 / 4.3.

    ``floor`` deviates from the spec's 0.0562 (-25 dB); see
    ``notes/decisions.md`` decision D1 for the arithmetic and the measurement
    that motivated -30 dB. Everything else is as written.
    """

    # exactly representable at the rendered precision below, so the literal and
    # differentiable executors see the *same* number rather than one seeing a
    # rounded copy (see D1 and D7). 0.0316 is -30.0006 dB.
    floor: float = 0.0316
    ceil: float = 4.0

    # softplus sharpness used *only* in the differentiable executor (spec 4.3).
    # the literal executor is hard-clamped. See D7: the spec's beta=50 leaves a
    # 12% gain error at the stopband floor, which is exactly where the carrier
    # is being rejected.
    soft_beta: float = 400.0

    # sharpness of the soft harmonic-count weighting for comb_notch in the
    # differentiable executor only (decision D4).
    harm_beta: float = 8.0

    # fixed shape constant of the comb_notch harmonics (decision D8): each notch
    # is a Gaussian of this full width at half maximum, set by the ``bw`` slot.
    # 2*sqrt(2*ln 2) = 2.35482..., rounded to the rendered precision so that the
    # literal source and the differentiable executor use the same number.
    comb_fwhm_to_sigma: float = 2.355

    max_slots: int = 3  # widest family (bandpass / bandstop / comb_notch / band_mask)
    n_families: int = 8

    # rendered-source numeric precision. render/parse must round-trip exactly
    # at this precision (spec 4.2, gate M1-G1).
    fmt: str = "%.4g"

    # guard against division by zero at f = 0 in highpass-like responses; this
    # literal appears in the rendered source text too.
    f_eps: float = 1e-9

    @property
    def floor_db(self) -> float:
        return -20.0 * float(np.log10(self.floor))


# --------------------------------------------------------------------------
# section 5 -- the code + edit autoencoder
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AECfg:
    """Spec section 5 and the hyperparameter summary in section 11."""

    # corpus (spec 5.1)
    n_programs: int = 150_000
    split: tuple[int, int, int] = (140_000, 5_000, 5_000)  # train / val / held-out
    n_edits: int = 450_000
    edit_mix: tuple[float, float, float] = (0.60, 0.20, 0.20)  # nudge / set / switch
    nudge_frac_range: tuple[float, float] = (0.01, 0.30)  # of normalised slot range
    edit_dim: int = 15  # 3 type + 8 family target + 3 slot + 1 magnitude

    # tokenizer (spec 5.2). max_len raised from the spec's 320; see D9 -- the
    # spec's own section 4.2 example renders to 396 bytes and the longest
    # program in this grammar is 433, so 320 cannot hold a rendered program.
    vocab: int = 259
    max_len: int = 448

    # architecture (spec 5.3)
    d_model: int = 256
    n_heads: int = 4
    enc_layers: int = 6
    dec_layers: int = 4
    d_z: int = 64
    n_prefix: int = 4
    probe_hidden: int = 128
    pred_hidden: int = 256

    # training (spec 5.4 / 11)
    lr: float = 3e-4
    lr_final: float = 3e-5
    weight_decay: float = 0.01
    batch_programs: int = 256
    batch_edits: int = 256
    steps: int = 40_000
    grad_clip: float = 1.0
    lambda_edit: float = 1.0
    lambda_vic: float = 0.1
    vic_std_target: float = 1.0
    ema_tau: tuple[float, float] = (0.996, 0.9999)

    # denoising sigma calibration (spec 5.4)
    sigma_lat_warmup_steps: int = 2_000
    sigma_lat_recalib_every: int = 5_000
    sigma_lat_scale: float = 0.5  # x median nearest-neighbour distance
    sigma_lat_sample: int = 4_096  # embeddings used for the NN estimate


@dataclass(frozen=True)
class AEGateCfg:
    """Spec section 5.5, table M2-G1..G10. Thresholds are not to be widened."""

    g1_decode_validity: float = 0.98
    g2_roundtrip_semantics: float = 0.95
    g2_slot_tol_norm: float = 0.01
    g3_probe_family_acc: float = 0.995
    g4_slot_r2_clean: float = 0.99
    g4_slot_r2_noisy: float = 0.97
    g5_edit_retrieval_top1: float = 0.90
    g5_n_candidates: int = 1024
    g6_edit_direction_cos: float = 0.80
    g7_effective_rank: float = 24.0
    g8_edit_sensitivity: tuple[float, float] = (0.05, 0.8)
    g9_chord_validity: float = 0.90
    g9_n_chords: int = 200
    g9_interior_points: int = 9
    g10_slot_direction_cos: float = 0.5


# --------------------------------------------------------------------------
# section 6 -- the walk
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WalkCfg:
    """Spec section 6.2 / 6.3 and section 11."""

    lr: float = 3e-2
    steps: int = 400
    cosine_decay_from: int = 200
    warmup_steps: int = 60  # T_w; soft-family mixture phase
    tau: tuple[float, float] = (2.0, 0.1)  # annealed cosine over warmup
    verify_every: int = 20
    patience: int = 5  # verification checks without improvement
    divergence_radius: float = 6.0  # x median inter-program distance
    n_nodes: int = 2

    # neutral init program (spec 6.3)
    neutral_family: str = "gauss_smooth"
    neutral_slots: tuple[float, ...] = (150.0,)

    # failure taxonomy thresholds (spec 6.4), in dB of gap-to-oracle
    gap_ok_db: float = 3.0
    gap_partial_db: float = 10.0


# --------------------------------------------------------------------------
# section 8 -- experiments
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpCfg:
    """Spec section 8 and section 11."""

    n_test_episodes: int = 200
    walk_seeds: tuple[int, ...] = (0, 1, 2)
    bootstrap_resamples: int = 10_000
    ci: float = 0.95

    # E1 success gates (spec 8)
    e1_median_gap_db: float = 3.0
    e1_frac_within_db: float = 6.0
    e1_frac_within_target: float = 0.80
    e1_b2_margin_db: float = 10.0
    e1_max_bad_frac: float = 0.05  # diverged + decode_invalid

    # M1-G4 attenuation-budget calibration gate (spec 9, tightened -- see D1)
    g4_n_episodes: int = 20
    g4_single_min_gap_db: float = 10.0
    g4_cascade_max_median_gap_db: float = 2.0
    g4_cascade_max_p90_gap_db: float = 4.0

    # M0 gates (spec 9)
    g0_oracle_median_range_db: tuple[float, float] = (12.0, 32.0)
    g0_oracle_beats_naive_db: float = 3.0
    g0_raw_median_max_db: float = -20.0

    # M3 gates (spec 9)
    g3_easy_episodes: int = 20
    g3_easy_frac: float = 0.80
    g3_b4_median_gap_db: float = 3.0


# --------------------------------------------------------------------------
# run-wide handles
# --------------------------------------------------------------------------

SIGNAL = SignalCfg()
GRAMMAR = GrammarCfg()
AE = AECfg()
AE_GATES = AEGateCfg()
WALK = WalkCfg()
EXP = ExpCfg()

# every stochastic stream is derived from an explicit (salt, seed) pair so that
# no two purposes can ever share a stream (spec 12, determinism).
SALT_EPISODE = 0x00E9
SALT_CORPUS = 0x00C0
SALT_EDITS = 0x00ED
SALT_TRAIN = 0x00A1
SALT_WALK = 0x005A


@dataclass(frozen=True)
class Episode:
    """One sampled task instance (spec 1, "Episode")."""

    seed: int
    x: np.ndarray  # raw waveform, float64 [n]
    s: np.ndarray  # ground-truth signal(t), the recovery target, float64 [n]
    a_c: float
    f_c: float
    phi_c: float
    a_s: float
    f_s: float
    phi_s: float
    sigma: float
    csr_db: float  # carrier-to-signal power ratio, 20*log10(a_c / a_s)
    raw_si_snr_db: float  # SI-SNR of x against s

    def __post_init__(self) -> None:
        if self.x.shape != self.s.shape:
            raise ValueError(f"x/s shape mismatch: {self.x.shape} vs {self.s.shape}")


@dataclass(frozen=True)
class VerifyPoint:
    """One verification decode during a walk (spec 6.3)."""

    step: int
    sources: tuple[str, ...]  # one rendered source per node, as decoded
    valid: bool  # all nodes parsed and executed
    si_snr_db: float  # literal-execution SI-SNR; nan if not valid
    gap_db: float  # oracle - achieved; nan if not valid


@dataclass(frozen=True)
class WalkRecord:
    """Serialised to JSONL, one per walk (spec 7.1)."""

    episode_seed: int
    walk_seed: int
    protocol: dict
    n_nodes: int
    oracle_db: float
    trace: dict  # downsampled x5 per-step arrays: loss, families, slots, grad norms
    verifications: tuple[VerifyPoint, ...]
    best_verify_step: int
    best_si_snr_db: float
    best_gap_db: float
    final_families: tuple[int, ...]
    label: str  # spec 6.4 failure taxonomy
    wall_time_s: float
