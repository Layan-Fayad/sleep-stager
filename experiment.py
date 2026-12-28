"""How well does sleep staging survive simulated low-cost EEG?

python experiment.py           run on the recordings in data/
python experiment.py --demo    quick check on made-up signals (not a result)
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from sleepstager.bandpower import amplitude, relative_bandpower
from sleepstager.corrupt import PROBLEMS, SEVERITIES, corrupt, corrupt_at_random
from sleepstager.data import STAGES, find_pairs, load_night, subject_id
from sleepstager.models import MODELS
from sleepstager.random_conv import sample_kernels, transform
from sleepstager.simulate import simulate_people
from sleepstager.splits import leave_one_subject_out

COLORS = {
    "Band power, linear": "#d95f02",
    "Band power, random forest": "#7570b3",
    "Band power + amplitude, random forest": "#e7298a",
    "Random convolutions, linear": "#1b9e77",
}


def load_all(folder):
    X, y, who, night, sd = [], [], [], [], []
    for psg, hyp in find_pairs(folder):
        Xn, yn, sfreq = load_night(psg, hyp)
        X.append(Xn)
        y.append(yn)
        who += [subject_id(psg)] * len(yn)
        night += [psg.name[:6]] * len(yn)
        sd += [np.median(Xn.std(axis=1))] * len(yn)
        print(f"  {psg.name}: {len(yn)} epochs")
    if not X:
        sys.exit(f"No recordings in {folder}/. Run: python download.py 3")
    return np.concatenate(X), np.concatenate(y), np.array(who), np.array(night), np.array(sd), sfreq


def features(X, night, sfreq, kernels):
    bp = np.log10(relative_bandpower(X, sfreq) + 1e-12)
    return {
        "bandpower": bp,
        "bandpower+amplitude": np.concatenate([bp, amplitude(X, night)], axis=1),
        "randomconv": transform(X, kernels),
    }


def score(y_true, y_pred):
    # Average over the stages this person actually had.
    return f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)


def run(X, y, who, night, sd, sfreq, n_kernels, seed=0):
    rng = np.random.default_rng(seed)
    kernels = sample_kernels(n_kernels, X.shape[1], rng)
    start = time.time()

    print("Computing features...")
    clean = features(X, night, sfreq, kernels)
    noisy_train = features(corrupt_at_random(X, sfreq, sd, rng), night, sfreq, kernels)
    test = {}
    for problem in PROBLEMS:
        for s in SEVERITIES:
            test[problem, s] = clean if s == 0 else features(
                corrupt(X, sfreq, problem, s, sd, rng), night, sfreq, kernels)
        print(f"  {problem} done ({time.time() - start:.0f} s)")

    rows, confusion = [], {m: np.zeros((len(STAGES),) * 2, int) for m in MODELS}
    for train_idx, test_idx in leave_one_subject_out(who):
        person = who[test_idx[0]]
        print(f"Testing on {person}, training on everyone else")
        for name, (kind, make) in MODELS.items():
            for training in ("clean", "clean + noisy"):
                F, target = clean[kind][train_idx], y[train_idx]
                if training != "clean":
                    F = np.concatenate([F, noisy_train[kind][train_idx]])
                    target = np.concatenate([target, target])
                model = make().fit(F, target)
                clean_pred = model.predict(clean[kind][test_idx])
                if training == "clean":
                    confusion[name] += confusion_matrix(y[test_idx], clean_pred, labels=range(len(STAGES)))
                for (problem, s), f in test.items():
                    pred = clean_pred if s == 0 else model.predict(f[kind][test_idx])
                    rows.append((person, name, training, problem, s, score(y[test_idx], pred)))
        guess = np.full(len(test_idx), np.bincount(y[train_idx]).argmax())
        for problem in PROBLEMS:
            for s in SEVERITIES:
                rows.append((person, "Always guess the commonest stage", "clean", problem, s,
                             score(y[test_idx], guess)))
    columns = ["subject", "model", "training", "problem", "severity", "macro_f1"]
    return pd.DataFrame(rows, columns=columns), confusion


def plot(results, path, note):
    fig, axes = plt.subplots(2, len(PROBLEMS), figsize=(13, 6.6), sharex=True, sharey=True)
    for r, training in enumerate(("clean", "clean + noisy")):
        for c, problem in enumerate(PROBLEMS):
            ax = axes[r, c]
            part = results[(results.training == training) & (results.problem == problem)]
            for name, color in COLORS.items():
                by_person = part[part.model == name].pivot(index="severity", columns="subject", values="macro_f1")
                mean, spread = by_person.mean(axis=1), by_person.std(axis=1)
                ax.plot(mean.index, mean, "o-", color=color, label=name, lw=2, ms=5)
                ax.fill_between(mean.index, mean - spread, mean + spread, color=color, alpha=0.13, lw=0)
            guess = results[results.model.str.startswith("Always")].macro_f1.mean()
            ax.axhline(guess, color="grey", ls=":", lw=1.2, label="Always guess the commonest stage")
            ax.set_ylim(0, 1)
            ax.set_xticks(SEVERITIES)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(problem.capitalize())
            else:
                ax.set_xlabel("Severity")
        axes[r, 0].set_ylabel(f"Trained on {training}\nMacro F1, unseen people")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Sleep staging as the EEG gets worse ({note})")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo", action="store_true", help="use made-up signals")
    p.add_argument("--data", default="data")
    p.add_argument("--kernels", type=int, default=500)
    a = p.parse_args()

    if a.demo:
        out, note = Path("results_demo"), "made-up signals, not a result"
        X, y, who, night, sd, sfreq = simulate_people()
    else:
        out = Path("results")
        X, y, who, night, sd, sfreq = load_all(a.data)
        note = f"Sleep-EDF, {len(np.unique(who))} people"
    if len(np.unique(who)) < 2:
        sys.exit("Need at least 2 people, to test on someone the model has not seen.")

    results, confusion = run(X, y, who, night, sd, sfreq, a.kernels)
    out.mkdir(exist_ok=True)
    results.to_csv(out / "scores.csv", index=False)
    plot(results, out / "robustness.png", note)

    base = results[(results.problem == PROBLEMS[0]) & (results.severity == 0)]
    table = base.groupby(["model", "training"]).macro_f1.agg(["mean", "std", "min", "max"]).round(3)
    print(f"\nMacro F1 on clean recordings, unseen people ({note})\n{table}\n")
    lines = []
    for name, m in confusion.items():
        frame = pd.DataFrame(m, index=[f"true {s}" for s in STAGES], columns=STAGES)
        lines.append(f"{name}\n{frame}\n")
    (out / "confusion.txt").write_text("\n".join(lines))
    print(f"Saved scores.csv, robustness.png and confusion.txt in {out}/")


if __name__ == "__main__":
    main()
