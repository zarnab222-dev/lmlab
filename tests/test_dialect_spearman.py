from importlib import import_module

import numpy as np

replicate = import_module("dialect-replication.replication.replicate")


def test_average_ranks_and_spearman_with_ties():
    shifts = np.array([[5, 5, 2, 9], [2, 5, 5, 9]])
    ratings = np.array([0, 1, 0, 2])
    np.testing.assert_array_equal(
        replicate.rank_rows(shifts), [[1.5, 1.5, 0, 3], [0, 1.5, 1.5, 3]]
    )

    # both midrank vectors have centered sum of squares 4.5.
    expected = [3.75 / 4.5, 3.75 / 4.5]
    np.testing.assert_allclose(replicate.spearman_rows(shifts, ratings), expected)
    order = [1, 0, 3, 2]
    np.testing.assert_allclose(replicate.spearman_rows(shifts[:, order], ratings[order]), expected)
