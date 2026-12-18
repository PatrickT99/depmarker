import numpy as np

from depmarker.splits import lineage_folds, random_folds, train_index


def test_random_folds_partition_the_lines():
    folds = random_folds(103, 5, seed=0)
    assert sorted(np.concatenate(folds)) == list(range(103))
    assert max(map(len, folds)) - min(map(len, folds)) <= 1


def test_lineage_folds_never_split_a_lineage():
    rng = np.random.default_rng(1)
    sizes = {"Lung": 120, "Skin": 60, "Bowel": 45, "Breast": 40, "Bone": 30, "Eye": 12, "Liver": 20}
    lineage = rng.permutation(np.repeat(list(sizes), list(sizes.values())))
    folds = lineage_folds(lineage, 5, seed=0)

    assert sorted(np.concatenate(folds)) == list(range(len(lineage)))
    seen = [set(lineage[f]) for f in folds]
    for i, a in enumerate(seen):
        for b in seen[i + 1 :]:
            assert not a & b


def test_lineage_folds_are_reproducible_and_seed_dependent():
    lineage = np.repeat([f"L{i}" for i in range(12)], 10)
    a = lineage_folds(lineage, 4, seed=3)
    b = lineage_folds(lineage, 4, seed=3)
    c = lineage_folds(lineage, 4, seed=4)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert any(not np.array_equal(x, y) for x, y in zip(a, c, strict=True))
    assert [len(f) for f in a] == [30, 30, 30, 30]


def test_train_index_is_the_complement():
    test = np.array([1, 4, 5])
    assert train_index(7, test).tolist() == [0, 2, 3, 6]
