"""Splits that keep every epoch from one person on the same side."""


def leave_one_subject_out(subjects):
    """Yield (train_idx, test_idx) pairs, holding out one subject each time.

    subjects: array with one subject id per epoch.
    """
    raise NotImplementedError("In progress")
