"""Checks on simulated signals where the right answer is known."""
import mne
import numpy as np

from sleepstager.bandpower import BANDS, relative_bandpower
from sleepstager.data import CHANNEL, epochs_from_raw, find_pairs, subject_id

SFREQ = 100


def make_raw(stages, seconds_each):
    n = int(sum(seconds_each) * SFREQ)
    sig = np.random.default_rng(0).normal(size=n) * 1e-6
    raw = mne.io.RawArray(sig[None], mne.create_info([CHANNEL], SFREQ, "eeg"), verbose="error")
    onsets = np.cumsum([0] + seconds_each[:-1])
    raw.set_annotations(mne.Annotations(onsets, seconds_each, stages))
    return raw


def test_labels_and_dropped_epochs():
    raw = make_raw(["Sleep stage 2", "Sleep stage 3", "Sleep stage 4", "Sleep stage ?", "Sleep stage R"],
                   [60, 30, 30, 30, 60])
    X, y, _ = epochs_from_raw(raw)
    assert y.tolist() == [2, 2, 3, 3, 4, 4]
    assert X.shape == (6, 3000)


def test_long_wake_is_trimmed():
    raw = make_raw(["Sleep stage W", "Sleep stage 2", "Sleep stage W"], [7200, 60, 7200])
    _, y, _ = epochs_from_raw(raw, wake_margin_minutes=30)
    assert (y == 2).sum() == 2
    assert (y == 0).sum() == 120


def test_bandpower_finds_the_right_band():
    t = np.arange(3000) / SFREQ
    X = np.stack([np.sin(2 * np.pi * f * t) for f in (2, 6, 10, 14, 20)])
    P = relative_bandpower(X, SFREQ)
    assert P.argmax(axis=1).tolist() == list(range(len(BANDS)))
    assert np.allclose(P.sum(axis=1), 1)


def test_nights_share_a_subject_and_pair_up(tmp_path):
    for f in ("SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf", "SC4002E0-PSG.edf", "SC4002EC-Hypnogram.edf"):
        (tmp_path / f).touch()
    pairs = find_pairs(tmp_path)
    assert [(a.name[:6], b.name[:6]) for a, b in pairs] == [("SC4001", "SC4001"), ("SC4002", "SC4002")]
    assert subject_id("SC4001E0-PSG.edf") == subject_id("SC4002E0-PSG.edf") != subject_id("SC4011E0-PSG.edf")
