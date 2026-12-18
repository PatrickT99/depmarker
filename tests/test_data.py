import numpy as np
from conftest import CONFIG, N_LINES

from depmarker.data import build_dataset, gene_symbol, load_dataset, save_dataset


def test_gene_symbol_strips_the_entrez_id():
    assert gene_symbol("KRAS (3845)") == "KRAS"
    assert gene_symbol("KRAS") == "KRAS"


def test_only_tumour_lines_with_every_data_type_are_kept(raw_dir):
    data, _ = build_dataset(raw_dir, CONFIG)
    assert len(data.lines) == N_LINES
    assert not data.lines["model_id"].str.startswith("ACH-9").any()
    assert data.x.shape[0] == data.y.shape[0] == N_LINES


def test_small_lineages_are_pooled(raw_dir):
    data, _ = build_dataset(raw_dir, CONFIG)
    assert set(data.lines["lineage"]) == {"Lung", "Skin", "Bowel", "Other"}
    assert (data.lines["lineage"] == "Other").sum() == 3
    assert set(data.lines.loc[data.lines["lineage"] == "Other", "oncotree_lineage"]) == {"Eye"}


def test_target_screening(raw_dir):
    data, screened = build_dataset(raw_dir, CONFIG)
    status = dict(zip(screened["gene"], screened["status"], strict=True))
    assert status == {
        "TARGET": "target",
        "ESSENTIAL": "common essential",
        "RARE": "dependency in too few lines",
        "PANDEP": "needed by almost every line",
        "GAPPY": "not screened in every line",
    }
    assert data.genes == ["TARGET"]
    assert (data.y[:, 0] < -0.5).sum() == 20


def test_feature_filters(raw_dir):
    data, _ = build_dataset(raw_dir, CONFIG)
    assert data.features["name"].tolist() == [
        "VARIED expression",
        "MUTATED damaging mutation",
        "HOT hotspot mutation",
        "VARIED copy number",
    ]
    assert data.features["type"].tolist() == ["expression", "mutation", "mutation", "copy_number"]
    # allele counts are collapsed to mutated / not mutated
    assert set(np.unique(data.x[:, 1])) == {0.0, 1.0}
    assert data.x[:, 1].sum() == 8
    assert np.isfinite(data.x).all()


def test_type_columns_and_subset(raw_dir):
    data, _ = build_dataset(raw_dir, CONFIG)
    cols = data.type_columns()
    assert {k: v.tolist() for k, v in cols.items()} == {
        "expression": [0],
        "mutation": [1, 2],
        "copy_number": [3],
    }
    assert data.subset_targets(np.array([0])).genes == ["TARGET"]


def test_save_and_load_round_trip(raw_dir, tmp_path):
    data, screened = build_dataset(raw_dir, CONFIG)
    out = tmp_path / "processed"
    save_dataset(data, screened, out)
    again = load_dataset(out)
    np.testing.assert_array_equal(again.x, data.x)
    np.testing.assert_array_equal(again.y, data.y)
    assert again.genes == data.genes
    assert again.features["name"].tolist() == data.features["name"].tolist()
