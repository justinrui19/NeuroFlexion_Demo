"""Guided sessions and how they are scored."""

import json

import numpy as np
import pytest
from test_decoder import Scripted, noise

from neuroflexion import FS, session as sess
from neuroflexion.decoder import Decoder
from neuroflexion.glove import NoGlove
from neuroflexion.recordings import load
from neuroflexion.scoring import Score, wilson
from neuroflexion.session import Session, plan


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(sess, "ROOT", tmp_path)
    monkeypatch.setattr(sess, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(sess, "RESULTS", tmp_path / "results")
    return tmp_path


def play(mode, trials, blocks, score, lose_signal_at=None, seconds=400):
    messages = []
    holder = {}
    d = Decoder(Scripted(lambda: score(holder["s"])))
    s = holder["s"] = Session(mode, d, messages.append, NoGlove(), trials, blocks, seed=3)
    s.begin()
    for k in range(seconds * 4):
        x = noise(0.25, seed=k)
        for a in range(0, x.shape[1], 8):
            for m in d.push(x[:, a:a + 8]):
                if m["type"] == "hop":
                    s.hop(m, 128)
            s.advance(x[:, a:a + 8])
        if lose_signal_at and k == lose_signal_at * 4:
            d.restart()
            s.signal_lost()
        if s.state == "done":
            return s, messages
    raise AssertionError("session did not finish")


def perfect(s):
    return 0.9 if s.step and s.step.kind == "flex" else 0.1


def test_plan_is_balanced_and_shuffled():
    steps = [x for x in plan("record", 60, 4, seed=1) if x.kind in ("flex", "rest")]
    for b in range(4):
        kinds = [x.kind for x in steps if x.block == b]
        assert kinds.count("flex") == kinds.count("rest") == 30
        assert kinds != sorted(kinds)


def test_perfect_decoder_scores_every_trial(folders):
    s, _ = play("test", 8, 1, perfect)
    assert (s.result["grasps_detected"], s.result["rests_kept"]) == (4, 4)
    assert s.result["false_grasps"] == 0
    saved = json.loads(next((folders / "results").glob("*_test.json")).read_text())
    assert saved["accuracy"] == 1 and len(saved["trial_table"]) == 8


def test_always_closing_fails_every_rest_trial():
    s, _ = play("test", 8, 1, lambda s: 0.9)
    assert (s.result["grasps_detected"], s.result["rests_kept"]) == (4, 0)


def test_recording_round_trip(folders):
    s, _ = play("record", 6, 2, perfect)
    rec = load(next((folders / "sessions").glob("*_record.npz")))
    assert len(rec.cues) == 12 and sorted(set(rec.blocks)) == [0, 1]
    first = rec.cues[0]
    original = np.concatenate(s._chunks, axis=1)
    assert np.abs(rec.eeg[:, first:first + FS] - original[:, first:first + FS]).max() < 0.1


def test_lost_signal_repeats_the_trial():
    s, messages = play("test", 8, 1, perfect, lose_signal_at=25)
    assert s.result["trials"] == 8 and s.result["accuracy"] == 1
    assert sum(m.get("state") == "settling" for m in messages if m["type"] == "session") == 2


def test_late_grasp_belongs_to_the_instruction_that_just_ended():
    sc = Score()
    sc.cue("flex", 0, 4.0)
    sc.cue("rest", 4 * FS, 4.0)
    assert sc.hop({"sample": 4 * FS + 128, "p_flex": 0.9, "state": "flex", "transition": "flex"}, 128)["kind"] == "hit"
    assert sc.hop({"sample": 6 * FS, "p_flex": 0.9, "state": "flex", "transition": "flex"}, 128)["kind"] == "false grasp"


def test_a_hand_that_stays_closed_fails_the_rest_trial():
    sc = Score()
    sc.cue("rest", 0, 4.0)
    for k in range(1, 9):
        sc.hop({"sample": k * 128, "p_flex": 0.9, "state": "flex"}, 128)     # closed before it began
    assert not sc.trials[0].correct


def test_wilson_interval():
    lo, hi = wilson(50, 64)
    assert lo == pytest.approx(0.666, abs=0.002) and hi == pytest.approx(0.865, abs=0.002)
