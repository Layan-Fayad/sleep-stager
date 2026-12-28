"""Checks on simulated signals where the right answer is known."""
import mne
import numpy as np

from sleepstager.bandpower import BANDS, amplitude, relative_bandpower
from sleepstager.corrupt import PROBLEMS, corrupt
from sleepstager.data import CHANNEL, epochs_from_raw, find_pairs, subject_id
from sleepstager.random_conv import sample_kernels, transform
from sleepstager.splits import leave_one_subject_out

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


def test_no_person_is_on_both_sides():
    who = np.array(["a", "a", "b", "c", "c", "c"])
    seen = []
    for train, test in leave_one_subject_out(who):
        assert not set(who[train]) & set(who[test])
        assert len(train) + len(test) == len(who)
        seen += test.tolist()
    assert sorted(seen) == list(range(len(who)))


def test_random_conv_matches_a_slow_simple_version():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3, 200))
    kernels = sample_kernels(40, 200, rng)
    fast = transform(X, kernels)
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    for k, (w, b, d, p) in enumerate(kernels):
        spread = np.zeros((len(w) - 1) * d + 1)
        spread[::d] = w
        for e in range(3):
            out = np.correlate(np.pad(Z[e], p), spread, "valid") + b
            assert np.isclose(fast[e, 2 * k], out.max(), atol=1e-3)
            assert abs(fast[e, 2 * k + 1] - (out > 0).mean()) <= 1.5 / len(out)


def test_corruption_does_what_it_says():
    rng = np.random.default_rng(2)
    X = 10 * rng.normal(size=(50, 3000))
    sd = np.full(50, 10.0)
    for problem in PROBLEMS:
        assert np.array_equal(corrupt(X, 100, problem, 0, sd, rng), X)
    assert np.isclose((corrupt(X, 100, "noise", 3, sd, rng) - X).std(), 10, rtol=0.05)
    assert np.isclose((corrupt(X, 100, "muscle", 3, sd, rng) - X).std(), 10, rtol=0.05)
    assert np.isclose((corrupt(X, 100, "drift", 3, sd, rng) - X).std(), 40, rtol=0.1)
    assert np.isclose((corrupt(X, 100, "dropout", 3, sd, rng) == 0).mean(), 0.4, atol=0.01)


def test_amplitude_ranks_wave_size_and_ignores_headset_gain():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(6, 3000)) * np.array([[30], [5], [10]] * 2)
    X[3:] *= 4                                  # night 2: same sleep, higher gain
    night = np.array(["a"] * 3 + ["b"] * 3)
    size = amplitude(X, night)[:, 0]
    assert size[0] > size[2] > size[1]
    assert np.allclose(size[:3], size[3:], atol=0.03)
