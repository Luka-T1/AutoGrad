import numpy as np
import pytest

from micro_autograd.data import DataLoader


@pytest.mark.parametrize(
    ("drop_last", "sizes"), [(False, [4, 4, 2]), (True, [4, 4])], ids=["keep", "drop"]
)
def test_batch_sizes_and_len(drop_last, sizes):
    loader = DataLoader(np.arange(10), batch_size=4, drop_last=drop_last)
    assert [len(xb) for (xb,) in loader] == sizes
    assert len(loader) == len(sizes)


def test_exact_multiple_has_no_partial_batch():
    for drop_last in (False, True):
        loader = DataLoader(np.arange(8), batch_size=4, drop_last=drop_last)
        assert [len(xb) for (xb,) in loader] == [4, 4]


def test_batch_larger_than_dataset():
    assert [len(xb) for (xb,) in DataLoader(np.arange(3), batch_size=8)] == [3]
    assert list(DataLoader(np.arange(3), batch_size=8, drop_last=True)) == []


def test_order_is_kept_without_shuffle():
    X = np.arange(14).reshape(7, 2)
    np.testing.assert_array_equal(np.concatenate([xb for (xb,) in DataLoader(X, batch_size=3)]), X)


def test_every_shuffled_epoch_covers_the_data_and_keeps_arrays_aligned():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    loader = DataLoader(X, y, batch_size=3, shuffle=True, seed=0)
    epochs = []
    for _ in range(3):
        batches = list(loader)
        seen = np.concatenate([yb for _, yb in batches])
        np.testing.assert_array_equal(np.sort(seen), y)
        np.testing.assert_array_equal(np.concatenate([xb for xb, _ in batches]), X[seen])
        epochs.append(seen.tolist())
    assert epochs[0] != epochs[1]


def test_shuffling_is_reproducible_with_a_seed():
    def two_epochs(seed):
        loader = DataLoader(np.arange(50), batch_size=8, shuffle=True, seed=seed)
        return [np.concatenate([xb for (xb,) in loader]).tolist() for _ in range(2)]

    assert two_epochs(1) == two_epochs(1)
    assert two_epochs(1) != two_epochs(2)


def test_batches_do_not_alias_the_source():
    X = np.zeros(4)
    for (xb,) in DataLoader(X, batch_size=2):
        xb += 1.0
    np.testing.assert_array_equal(X, np.zeros(4))


def test_loader_validation():
    with pytest.raises(ValueError, match="equal lengths"):
        DataLoader(np.zeros(4), np.zeros(5))
    with pytest.raises(ValueError, match="at least one array"):
        DataLoader()
    with pytest.raises(ValueError, match="dimension"):
        DataLoader(np.array(1.0))
    with pytest.raises(ValueError, match="empty"):
        DataLoader(np.zeros((0, 2)))
    with pytest.raises(ValueError, match="batch_size"):
        DataLoader(np.zeros(4), batch_size=0)
