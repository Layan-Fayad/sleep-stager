# Sleep stager

**Status: in progress.** No classification results yet.

Can random convolution features stage human sleep EEG better than plain band power, on people the model has never seen? This project builds both from scratch on open data and compares them.

## Progress

- [x] Load Sleep-EDF recordings into labelled 30-second epochs
- [x] Relative band-power features
- [ ] Leave-one-subject-out splits
- [ ] Band-power classifier (baseline)
- [ ] ROCKET-style random convolution features and classifier
- [ ] Results: macro F1 per held-out subject

## Why split by subject

Epochs from one person look alike. If they land in both training and test data, the score measures how well the model recognizes that person, not how well it stages sleep. Every test here will be on people left out of training.

## Data

[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) from PhysioNet. Download the `PSG` and `Hypnogram` files for a few nights into `data/`. Recordings are not included in this repo. Stages 3 and 4 are merged into N3, and unscored and movement epochs are dropped.

## Run it

```bash
pip install -r requirements.txt
python explore.py          # stage counts and a band-power plot
python -m pytest           # checks on simulated signals
```

## Reference

Dempster, Petitjean and Webb (2020), *ROCKET: exceptionally fast and accurate time series classification using random convolutional kernels*.

## AI assistance

The data loading, band-power code, tests and project setup were written with Claude.
