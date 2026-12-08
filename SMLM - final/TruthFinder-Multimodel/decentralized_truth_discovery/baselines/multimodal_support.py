"""Assemble a symmetric support matrix from baseline pairwise evidence."""

import numpy as np


def support_matrix(count, pairs, mix):
    affinity = np.zeros((count, count))
    for i, j, components in pairs:
        affinity[i, j] = affinity[j, i] = mix(*components)
    return affinity
