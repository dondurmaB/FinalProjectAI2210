"""Random-search trials (src.train_seq.search_configs): round 1 still draws exactly the configurations it
ran, and the second Transformer round (DECISIONS #46) draws 24 new ones over its larger space."""
import pytest

from src.experiment_log import load_run
from src.train_seq import load_spec, search_configs, trial_id


@pytest.mark.parametrize("path", ["configs/gru.yaml", "configs/transformer.yaml"])
def test_round_one_draws_are_unchanged(path):
    spec = load_spec(path)
    for i, trial in enumerate(search_configs(spec)):
        assert load_run(trial_id(spec, i))["details"]["config"] == trial["config"]


def test_round_two_space():
    spec = load_spec("configs/transformer_round2.yaml")
    trials = search_configs(spec)
    assert len(trials) == 24 and all(t["overrides"] for t in trials)  # no base trial
    assert [trial_id(spec, i) for i in (0, 23)] == ["E122", "E145"]
    for t in trials:
        c = t["config"]
        assert c["window"] in (32, 64, 128, 256) and c["model_params"]["positions"] in (True, False)
        assert c["model_params"]["d_model"] % c["model_params"]["heads"] == 0
        assert set(c) == set(spec["base"])
