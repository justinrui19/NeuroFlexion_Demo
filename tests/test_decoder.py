"""Filters, quality gate, decision rule and the live decoder."""

import numpy as np
import pytest

from neuroflexion import CHANNELS, CTX, FS, HOP, N_CH, WEIGHTS, ch
from neuroflexion.decision import TwoVote, adjust_prior
from neuroflexion.decoder import DECIDE_AFTER, Classifier, Decoder
from neuroflexion.filters import StreamingCleaner, clean
from neuroflexion.quality import QualityGate


def tone(hz, seconds=6, uv=10.0, offset=4200.0):
    """One rhythm on FC5, each sensor at its own electrode offset."""
    x = np.repeat(offset + 50.0 * np.arange(N_CH)[:, None], int(seconds * FS), axis=1)
    x[ch("FC5")] += uv * np.sin(2 * np.pi * hz * np.arange(x.shape[1]) / FS)
    return x


def gain(hz):
    y = clean(tone(hz))[ch("FC5"), 2 * FS:-FS]
    return y.std() * np.sqrt(2) / (10.0 * (1 - 1 / N_CH))


def test_filters_keep_mu_and_beta_and_remove_offset_and_hum():
    assert gain(10) == pytest.approx(1, abs=0.02)
    assert gain(22) == pytest.approx(1, abs=0.02)
    assert gain(60) < 0.01
    assert gain(0.2) < 0.01


def test_average_reference_sums_to_zero():
    x = np.random.default_rng(0).normal(0, 10, (N_CH, CTX))
    assert np.abs(clean(x).sum(axis=0)).max() < 1e-9


def test_display_filter_is_the_same_whatever_the_block_size():
    x = tone(10)
    whole = StreamingCleaner().push(x)["car"]
    s = StreamingCleaner()
    parts = np.concatenate([s.push(x[:, i:i + 8])["car"] for i in range(0, x.shape[1], 8)], axis=1)
    assert np.allclose(whole, parts)


def test_two_votes_close_and_two_votes_open():
    r = TwoVote()
    scores = [0.71, 0.59, 0.69, 0.74, 0.91, 0.28, 0.21]     # the worked example in docs/APPROACH.md
    assert [r.update(p) for p in scores] == [None, None, None, "flex", None, None, "rest"]


def test_hovering_scores_never_switch():
    r = TwoVote()
    assert all(r.update(p) is None for p in [0.64, 0.66, 0.6, 0.66, 0.4, 0.7, 0.5] * 5)


def test_prior_adjustment_raises_the_bar():
    assert adjust_prior(0.77, 0.38, 0.25) < 0.65 < adjust_prior(0.78, 0.38, 0.25)
    assert adjust_prior(0.3, 0.4, 0.4) == pytest.approx(0.3)


def test_quality_gate():
    rng = np.random.default_rng(0)
    g, good = QualityGate(), rng.normal(0, 10, (N_CH, 768))
    assert g.check(good)[0] == "ok"
    assert g.check(good * 0.15)[0] == "weak"                # dry sensors
    blink = good.copy()
    blink[0, 300:400] += 180
    assert g.check(blink)[0] == "artifact"


def test_model_matches_the_documented_size_and_torch():
    clf = Classifier(WEIGHTS / "base")
    assert clf.meta["parameters"] == 2610
    torch = pytest.importorskip("torch")
    from neuroflexion.model import EEGNet
    net = EEGNet()
    net.load_state_dict(torch.load(WEIGHTS / "base" / "eegnet.pt", weights_only=True))
    x = np.random.default_rng(0).normal(0, 1, (N_CH, 768)).astype(np.float32)
    with torch.no_grad():
        p = net.eval()(torch.from_numpy(x[None])).softmax(1)[0, 1].item()
    assert clf.raw_score(x) == pytest.approx(p, abs=1e-5)


class Scripted:
    """Stands in for EEGNet so the tests below decide what each window scores."""

    name = "scripted"

    def __init__(self, score):
        self.meta = {**Classifier(WEIGHTS / "base").meta, "name": "scripted"}
        self.score = lambda window: score()


def noise(seconds, uv=10.0, seed=0):
    return 4200 + np.random.default_rng(seed).normal(0, uv, (N_CH, int(seconds * FS)))


def feed(decoder, x):
    return [m for a in range(0, x.shape[1], 8) for m in decoder.push(x[:, a:a + 8]) if m["type"] == "hop"]


def test_decoder_waits_then_decides_every_half_second():
    hops = feed(Decoder(Scripted(lambda: 0.9)), noise(14))
    assert all(h["p_flex"] is None for h in hops if h["sample"] < DECIDE_AFTER)
    assert {b["sample"] - a["sample"] for a, b in zip(hops, hops[1:])} == {HOP}
    assert [h["sample"] for h in hops if h.get("transition") == "flex"] == [DECIDE_AFTER + HOP]


def test_bad_signal_opens_a_closed_hand():
    d = Decoder(Scripted(lambda: 0.9))
    feed(d, noise(12))
    assert d.rule.state == "flex"
    hops = feed(d, noise(6, uv=0.5))                        # the sensors lose contact
    assert d.rule.state == "rest"
    assert next(h for h in hops if h.get("transition"))["reason"] == "no usable signal"


def test_channel_order():
    assert len(CHANNELS) == 14 and CHANNELS[3] == "FC5" and CHANNELS[10] == "FC6"
