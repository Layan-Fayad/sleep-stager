"""Splits that keep every epoch from one person on the same side."""
import numpy as np


def leave_one_subject_out(subjects):
    """Yield (train_idx, test_idx) pairs, holding out one subject each time.

    subjects: one subject id per epoch. Both nights of a person share an id,
    so a person can never be in training and testing at once.
    """
    subjects = np.asarray(subjects)
    for person in np.unique(subjects):
        yield np.where(subjects != person)[0], np.where(subjects == person)[0]
