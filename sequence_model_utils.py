import numpy as np


def pad_or_trim_sequence(sequence, target_length):
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2:
        raise ValueError("Ожидалась последовательность формы (T, F)")

    current_length = sequence.shape[0]
    if current_length == target_length:
        return sequence

    if current_length == 0:
        raise ValueError("Нельзя дополнить пустую последовательность")

    if current_length > target_length:
        return sequence[:target_length]

    pad_count = target_length - current_length
    padding = np.repeat(sequence[-1:, :], pad_count, axis=0)
    return np.concatenate([sequence, padding], axis=0)


def prepare_sequence_features(sequence, include_velocity=True):
    base_sequence = np.asarray(sequence, dtype=np.float32)
    if base_sequence.ndim != 2:
        raise ValueError("Ожидалась последовательность формы (T, F)")

    if not include_velocity:
        return base_sequence

    velocity = np.diff(base_sequence, axis=0, prepend=base_sequence[:1])
    return np.concatenate([base_sequence, velocity], axis=1)