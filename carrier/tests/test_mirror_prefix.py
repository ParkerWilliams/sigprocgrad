"""Prefix margins, latent-only optimization and replay of greedy source."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from carrier.config import AE
from carrier.render import parse
from carrier.tokenizer import BOS, PAD, encode
from scripts.mirror_prefix import MARGIN, fit_prefix, objective, prefix_ids, request
from scripts.mirror_readout import control, literal_source, open_panels, rows


class ToyDecoder(torch.nn.Module):
    """One byte changes at z = 0. Every other byte is a weak competitor."""

    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(d_z=1, max_len=8)
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, z, ids):
        assert ids.shape == (1, 1) and ids.item() == BOS
        scores = z.new_full((1, 1, AE.vocab), -5)
        scores[..., ord("a")] = self.weight * z[:, 0]
        scores[..., ord("b")] = 0.0
        return scores


@pytest.mark.parametrize("ce", [False, True])
def test_inverse_changes_the_latent_only(ce):
    decoder = ToyDecoder().eval()
    z0 = torch.tensor([-1.5])
    result = fit_prefix(decoder, z0, "a", ce=ce)
    assert result.margin > 0 and result.start_margin == -1.5
    assert 1 < result.best_at <= result.calls <= 80
    assert result.z.item() > 0 and z0.item() == -1.5
    assert decoder.weight.item() == 1.0 and decoder.weight.grad is None
    with torch.no_grad():
        good = fit_prefix(decoder, result.z, "a", ce=ce)
    assert good.calls == 1
    torch.testing.assert_close(result.z, good.z)
    stuck = fit_prefix(decoder, z0, "a", budget=1)
    assert stuck.calls == 1 and stuck.z.item() == z0.item()


def test_objective_compares_every_byte_and_its_competitors():
    scores = torch.tensor([[[5., 2., 3.], [1., 3., 2.]]], requires_grad=True)
    target = torch.tensor([[0, 0]])
    loss, margin = objective(scores, target)
    assert margin.item() == -2
    assert loss.item() == pytest.approx((2 + MARGIN)**2 + (1 + MARGIN)**2)
    loss.backward()
    assert scores.grad[0, 1, 0] < 0
    assert (scores.grad[0, 1, 1:] > 0).all()
    assert not scores.grad[0, 0].any()
    ce, other = objective(scores, target, ce=True)
    torch.testing.assert_close(other, margin)
    torch.testing.assert_close(ce, torch.nn.functional.cross_entropy(
        scores[0], target[0], reduction="sum"))


def test_prefix_length_counts_bytes_and_skips_suffix():
    decoder = ToyDecoder().eval()
    assert prefix_ids("é", decoder).tolist() == [[BOS, 195, 169]]
    for prefix in ("", "é" * 4):
        with pytest.raises(ValueError):
            prefix_ids(prefix, decoder)
    with pytest.raises(ValueError):
        fit_prefix(decoder, torch.tensor([1.]), "x", budget=0)
    with pytest.raises(ValueError):
        fit_prefix(decoder.train(), torch.tensor([1.]), "x")


@pytest.mark.parametrize("m", [60, 99, 100, 158, 160])
def test_request_format_and_unedited_output(m):
    src, prefix = request(m)
    assert src.startswith(prefix)
    assert prefix.endswith("edge = " + str(m) + ".")
    assert request(m, "plain")[1] == request(m, "ce")[1] == prefix
    assert request(m, "line")[1].endswith(", 3.006, 0.5433\n")
    assert parse(src).slots[1:] == (3.006, 0.5433)
    assert literal_source(encode(src)) == src
    assert literal_source(encode(src + "# changed\n")) is None
    assert literal_source([BOS, 255, PAD]) is None


def test_matched_controls():
    a, b = np.arange(8, dtype=np.float32), np.ones(8, dtype=np.float32)
    np.testing.assert_array_equal(control(a, b, "reverse", 70), 2 * a - b)
    random = control(a, b, "random", 70)
    assert np.linalg.norm(random - a) == pytest.approx(np.linalg.norm(a - b))
    np.testing.assert_array_equal(random, control(a, b, "random", 70))
    assert not np.array_equal(random, control(a, b, "random", 71))
    np.testing.assert_array_equal(a, control(a, a, "random", 70))


def test_pair_ranking_matches_literal_directional_derivatives():
    from carrier.exec_literal import run_cascade
    from carrier.metrics import si_snr
    from carrier.signals import make_episode
    from scripts.repeated_source import impulse_responses
    from scripts.report_mirror_prefix import pair_order

    ep = make_episode(17)
    sources = [request(m)[0] for m in (69, 70, 71)]
    h = impulse_responses(sources, len(ep.x))
    candidates = pair_order(ep.x, ep.s, h, 10)
    expected = {}
    for i, j in zip(*np.triu_indices(len(sources)), strict=True):
        out = run_cascade([sources[i], sources[j]], ep.x)
        delta = out / np.linalg.norm(out) - ep.x
        a, b = (si_snr(ep.x + sign * 1e-4 * delta, ep.s) for sign in (1, -1))
        expected[(i, j)] = (a - b) / 2e-4
    assert candidates == sorted(expected, key=expected.get, reverse=True)
    with pytest.raises(ValueError):
        pair_order(ep.x, ep.s, h, 0)


def test_archived_prefixes_and_controls():
    from scripts.mirror_prefix import CENTERS
    from scripts.mirror_readout import ARMS, MIDPOINT, start_vectors

    panels = open_panels()
    all_rows = list(rows(panels))
    assert len(all_rows) == len(ARMS) * len(CENTERS)
    sample = [r for r in all_rows if r["arm"] == "prefix"]
    assert sum(r["prefix"] for r in sample) == 97
    assert sum(r["canonical"] for r in sample) == len(CENTERS)
    shared = start_vectors(panels, "shared")
    assert np.unique(shared, axis=0).shape == (1, AE.d_z)
    np.testing.assert_array_equal(shared[0], panels["initial"]["z"][CENTERS.index(MIDPOINT)])


def test_lookup_returns_the_latents_of_the_literal_winners():
    from carrier.exec_literal import run_cascade
    from carrier.metrics import si_snr
    from carrier.signals import make_episode
    from scripts.report_mirror_prefix import choose_decoded, choose_decoded_pair

    ep = make_episode(17)
    z, src = choose_decoded(ep.x, ep.s)
    score, latents, pair = choose_decoded_pair(ep.x, ep.s)
    assert score == pytest.approx(si_snr(run_cascade(pair, ep.x), ep.s))
    data = open_panels()["prefix"]
    for code, latent in zip([src, *pair], [z, *latents], strict=True):
        assert code is not None
        match = np.flatnonzero((data["z"] == latent).all(axis=1))
        assert match.size == 1
        assert literal_source(data["ids"][match[0]]) == code
