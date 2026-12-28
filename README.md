# Sleep stager

**Status: in progress.** First results below are from 3 people, so treat them as a first look and not a finding.

**Question:** how well does automatic sleep staging hold up on cheap, noisy EEG, and which method breaks first?

Models learn from clean recordings, then get tested on recordings damaged on purpose, from people they have never seen.

## What is compared

| Model | What it looks at |
|---|---|
| Band power, linear | Share of power in delta, theta, alpha, sigma and beta |
| Band power, random forest | The same five numbers, with a more flexible classifier |
| Band power + amplitude, random forest | Band power, plus wave size compared with that night's typical epoch |
| Random convolutions, linear | 500 random patterns slid along the signal (ROCKET) |

Each is trained twice: on clean data, and on clean plus damaged data.

## The simulated damage

Broadband noise, muscle noise (20-45 Hz), slow drift and signal dropouts, each at four severities. This imitates a low-cost headset. It is not a recording from one.

## How it is tested

- **Leave one person out.** Epochs from one person look alike, so nobody is ever in both training and testing.
- **Macro F1.** Every sleep stage counts equally, so a model cannot score well by ignoring rare N1.

## First results

![Macro F1 for each kind of damage, by severity](results/robustness.png)

Macro F1 on people the model has not seen (3 people, 6 nights):

| Model, trained on clean data | Clean EEG | Mild noise | Mild muscle | 60% dropout |
|---|---|---|---|---|
| Band power, random forest | 0.59 | 0.21 | 0.14 | 0.47 |
| Band power + amplitude, random forest | 0.64 | 0.30 | 0.25 | 0.56 |
| Random convolutions, linear | 0.70 | 0.56 | 0.42 | 0.20 |

- Which method breaks first depends on the damage. Band power fails first with noise and muscle activity, random convolutions with drift and dropouts.
- Training on some damaged data helps. With moderate noise, random convolutions go from 0.25 to 0.62.
- N1 is the hardest stage for every model.

Next: more people, then a check on real low-cost recordings.

## Run it

```bash
pip install -r requirements.txt
python download.py 3        # 3 people, both nights, from PhysioNet
python explore.py           # band power by sleep stage
python experiment.py        # the full comparison, saved in results/
python -m pytest            # tests
```

`python experiment.py --demo` runs on made-up signals to check the setup.

## Data

[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), sleep cassette recordings, channel Fpz-Cz at 100 Hz. Recordings are not included here. Stages 3 and 4 are merged into N3, and unscored and movement epochs are dropped.

## Reference

Dempster, Petitjean and Webb (2020), *ROCKET: exceptionally fast and accurate time series classification using random convolutional kernels*.
