"""With a separate output folder (cluster), logging must leave the tracked records untouched."""
import csv
import json

import src.experiment_log as el


def rows(path):
    with open(path) as f:
        return {r["exp_id"]: r for r in csv.DictReader(f)}


def test_output_folder_overlays_tracked_log(tmp_path, monkeypatch):
    tracked, out = tmp_path / "repo" / "experiments", tmp_path / "outputs" / "experiments"
    (tracked / "runs").mkdir(parents=True)
    with open(tracked / "experiment_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=el.COLUMNS)
        w.writeheader()
        w.writerows([{"exp_id": "E001", "model": "a"}, {"exp_id": "E002", "model": "b"}])
    (tracked / "runs" / "E002.json").write_text(json.dumps({"exp_id": "E002", "model": "b"}))
    before = (tracked / "experiment_log.csv").read_text()
    monkeypatch.setattr(el, "TRACKED_LOG", tracked / "experiment_log.csv")
    monkeypatch.setattr(el, "TRACKED_RUNS", tracked / "runs")
    monkeypatch.setattr(el, "LOG_PATH", out / "experiment_log.csv")
    monkeypatch.setattr(el, "RUNS_DIR", out / "runs")

    el.log_experiment({"exp_id": "E003", "model": "c"})
    el.log_experiment({"exp_id": "E002", "model": "b2"})
    assert (tracked / "experiment_log.csv").read_text() == before  # tracked log untouched
    assert {k: r["model"] for k, r in rows(out / "experiment_log.csv").items()} == {"E001": "a", "E002": "b2", "E003": "c"}
    assert el.load_run("E003")["model"] == "c" and el.run_json_path("E003").parent == out / "runs"
    assert not (tracked / "runs" / "E003.json").exists()
    el.log_experiment({"exp_id": "E004", "model": "d"})  # earlier output rows are kept
    assert set(rows(out / "experiment_log.csv")) == {"E001", "E002", "E003", "E004"}
