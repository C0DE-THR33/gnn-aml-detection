"""
End-to-end pipeline tests using the synthetic fixture (not the real
HI-Small data — see README "First thing to do" before trusting any result
beyond "does the code run").
"""

from pathlib import Path

import pytest
import torch

from src.data.graph_builder import add_edge_aggregate_features, build_transaction_graph
from src.data.load_raw import load_accounts, load_transactions, parse_patterns
from src.data.make_splits import make_temporal_split
from src.eval.metrics import classification_metrics
from src.explain.fidelity import score_typology_fidelity
from src.explain.run_explainer import build_explainer, explain_edge, select_explanation_sample
from src.models.baseline_sage import BaselineSAGE
from src.models.heterophily_gnn import HeterophilyGNN
from src.training.train import TrainConfig, train_model

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def fixtures_exist():
    if not (FIXTURE_DIR / "Toy-Small_Trans.csv").exists():
        pytest.skip("Run tests/make_synthetic_fixture.py first.")


@pytest.fixture(scope="module")
def loaded_data(fixtures_exist):
    trans = load_transactions(FIXTURE_DIR / "Toy-Small_Trans.csv")
    patterns = parse_patterns(FIXTURE_DIR / "Toy-Small_Patterns.txt")
    accounts = load_accounts(FIXTURE_DIR / "Toy-Small_accounts.csv")
    return trans, patterns, accounts


def test_load_raw_preserves_leading_zeros(loaded_data):
    trans, _, accounts = loaded_data
    assert trans["from_bank"].str.len().min() == 5  # e.g. "00004", not "4"
    assert accounts["bank_id"].str.len().min() == 5


def test_graph_construction(loaded_data):
    trans, patterns, _ = loaded_data
    result = build_transaction_graph(trans, patterns)
    data = result.data
    assert data.edge_index.shape[1] == len(trans)
    assert int(data.y.sum()) == int(patterns["is_laundering"].sum()) or int(data.y.sum()) == len(patterns)
    # every illicit edge should have a non-None typology (fan_out.. or unclassified)
    illicit_typologies = [t for t, y in zip(data.edge_typology, data.y.tolist()) if y == 1]
    assert all(t is not None for t in illicit_typologies)


def test_temporal_split_is_disjoint_and_covers_all_edges(loaded_data):
    trans, _, _ = loaded_data
    splits = make_temporal_split(trans)
    all_idx = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
    assert len(all_idx) == len(trans)
    assert set(splits["train"]) & set(splits["val"]) == set()
    assert set(splits["train"]) & set(splits["test"]) == set()


@pytest.mark.parametrize("model_cls", [BaselineSAGE, HeterophilyGNN])
def test_model_trains_without_error(loaded_data, model_cls):
    trans, patterns, _ = loaded_data
    # Same feature path and schedule as scripts/train.py.
    data = add_edge_aggregate_features(build_transaction_graph(trans, patterns).data)
    splits = make_temporal_split(trans)
    model = model_cls(in_dim=data.x.shape[1], edge_attr_dim=data.edge_attr.shape[1])
    result = train_model(model, data, splits, TrainConfig(epochs=5, log_every=5, warmup_epochs=2))
    assert len(result.history) >= 1
    assert torch.isfinite(torch.tensor(result.history[-1]["train_loss"]))

    from scripts.train import score

    overall, per_typ = score(model, data, splits)
    assert 0.0 <= overall["threshold"] <= 1.0
    assert {"f1", "f1_at_0.5", "auprc"} <= overall.keys()
    assert len(per_typ) > 0


def test_training_restores_the_best_val_epoch(loaded_data):
    """A long run that peaks and then overfits must be checkpointed and
    test-scored at its best val AUPRC, not at its final epoch."""
    trans, patterns, _ = loaded_data
    data = build_transaction_graph(trans, patterns).data
    splits = make_temporal_split(trans)
    # Seeded so this run's val AUPRC peaks at epoch 6 of 20; without that the
    # best epoch can be the last one and the restore goes untested.
    torch.manual_seed(0)
    model = HeterophilyGNN(in_dim=data.x.shape[1], edge_attr_dim=data.edge_attr.shape[1])
    result = train_model(model, data, splits, TrainConfig(epochs=20, log_every=2))

    val_auprcs = {r["epoch"]: r["val_auprc"] for r in result.history}
    assert result.best_epoch == max(val_auprcs, key=val_auprcs.get)
    assert result.best_epoch < 20, "best epoch is the last; the restore is not exercised"
    assert result.best_val_auprc == val_auprcs[result.best_epoch]

    # The returned weights reproduce the best epoch's val AUPRC.
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(data.x, data.edge_index, data.edge_attr), dim=1)[:, 1]
    val_idx = splits["val"]
    y = data.y.numpy()[val_idx]
    restored = classification_metrics(y, (probs.numpy()[val_idx] >= 0.5).astype(int), probs.numpy()[val_idx])
    assert restored["auprc"] == pytest.approx(result.best_val_auprc)


def test_explainer_runs_on_heterophily_gnn(loaded_data):
    """Regression test for the MessagePassing requirement — a hand-rolled
    scatter layer would fail here with 'Could not compute gradients for
    edges' (see heterophily_gnn.py's _MeanAggregator docstring)."""
    trans, patterns, _ = loaded_data
    data = build_transaction_graph(trans, patterns).data
    splits = make_temporal_split(trans)
    model = HeterophilyGNN(in_dim=data.x.shape[1], edge_attr_dim=data.edge_attr.shape[1])
    train_model(model, data, splits, TrainConfig(epochs=5, log_every=5))

    illicit_idx = [i for i in splits["test"] if data.y[i] == 1]
    if not illicit_idx:
        pytest.skip("No illicit edges landed in the test split for this fixture run.")

    explainer = build_explainer(model, explain_epochs=20)
    exp = explain_edge(explainer, data, illicit_idx[0])
    assert exp.edge_mask.shape[0] == data.edge_index.shape[1]
    assert exp.node_mask.shape[0] == data.num_nodes


def test_fidelity_scorer_handles_all_typologies(loaded_data):
    trans, patterns, _ = loaded_data
    data = build_transaction_graph(trans, patterns).data
    from src.data.typologies import EVALUATED_TYPOLOGIES

    for typ in EVALUATED_TYPOLOGIES:
        score = score_typology_fidelity(data.edge_index, torch.rand(data.edge_index.shape[1]), typ.value)
        if typ.value == "random":
            assert score is None  # random has no defined signature — see fidelity.py
        else:
            assert score is None or 0.0 <= score <= 1.0


def test_load_accounts_on_real_schema_has_unique_columns(tmp_path):
    """The real HI-Small_accounts.csv has 'Bank Name' AND 'Bank ID'. A substring
    match on 'bank' used to rename the NAME onto bank_id, producing two columns
    with the same name."""
    path = tmp_path / "accounts.csv"
    path.write_text(
        "Bank Name,Bank ID,Account Number,Entity ID,Entity Name\n"
        "Portugal Bank #4507,331579,80B779D80,80062E240,Sole Proprietorship #50438\n"
        "Canada Bank #27,210,809D86900,800C998A0,Corporation #33520\n",
        encoding="utf-8",
    )
    df = load_accounts(path)
    assert list(df.columns).count("bank_id") == 1, list(df.columns)
    assert df["bank_id"].tolist() == ["331579", "210"]  # the ID, not the name
    assert df["bank_name"].tolist() == ["Portugal Bank #4507", "Canada Bank #27"]
    assert df["account_id"].tolist() == ["80B779D80", "809D86900"]


def test_focal_loss_uses_config_settings():
    """gamma/alpha used to be hard-coded at focal_loss's defaults. With gamma=0
    and alpha=0.5, focal loss is exactly half of plain cross-entropy."""
    import torch.nn.functional as F

    from src.training.train import _compute_loss

    torch.manual_seed(0)
    logits, y = torch.randn(32, 2), torch.randint(0, 2, (32,))
    cfg = TrainConfig(loss_type="focal", focal_gamma=0.0, focal_alpha=0.5)
    expected = 0.5 * F.cross_entropy(logits, y)
    assert _compute_loss(logits, y, cfg, pos_weight=1.0) == pytest.approx(float(expected))
    assert _compute_loss(logits, y, TrainConfig(loss_type="focal"), 1.0) != pytest.approx(float(expected))
