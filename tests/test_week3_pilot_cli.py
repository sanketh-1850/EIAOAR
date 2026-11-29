import json
import subprocess
import sys

import pytest

from eiaoar.cli import main
from eiaoar.config import PROJECT_ROOT, load_config
from eiaoar.week3 import (CAMPAIGN_RUNS, candidate_state, estimates, select_learning_rates,
                          write_selected_config)

WEEK3 = PROJECT_ROOT / "configs" / "week3"


def outcome(method, lr, score, status="completed"):
    return {"method": method, "learning_rate": lr, "status": status, "score": score,
            "metric": "validation_correct" if method == "clean" else "monitor_robust_correct",
            "sample_count": 5000 if method == "clean" else 256}


def full(scores, invalid=()):
    rows = []
    for method in ("clean", "fgsm", "rfgsm", "pgd7"):
        for lr in (.01, .05, .1):
            if (method, lr) in invalid:
                rows.append({"method": method, "learning_rate": lr, "status": "invalid"})
            else:
                rows.append(outcome(method, lr, scores.get((method, lr), 10)))
    return rows


def test_selection_rule_ties_invalid_and_uninformative():
    rows = full({("clean", .05): 3000, ("clean", .1): 3000, ("fgsm", .1): 40,
                 ("rfgsm", .01): 0, ("rfgsm", .05): 0, ("rfgsm", .1): 0},
                invalid={("pgd7", .1), ("fgsm", .05)})
    selected = select_learning_rates(rows, 5)
    assert selected["clean"]["learning_rate"] == .05 and selected["clean"]["tie_rule_applied"]
    assert selected["fgsm"]["learning_rate"] == .1 and selected["fgsm"]["invalid_candidates"] == [.05]
    assert selected["rfgsm"]["learning_rate"] == .01 and selected["rfgsm"]["uninformative"]
    assert "not evidence of optimality" in selected["rfgsm"]["note"]
    assert selected["pgd7"]["learning_rate"] == .01 and selected["pgd7"]["invalid_candidates"] == [.1]


def test_selection_incomplete_without_valid_candidate():
    rows = full({}, invalid={("pgd7", lr) for lr in (.01, .05, .1)})
    assert select_learning_rates(rows, 5)["pgd7"]["status"] == "incomplete"


def test_constant_predictions_cannot_win_even_with_a_higher_score():
    rows = full({("pgd7", .05): 25, ("pgd7", .1): 12})
    pgd = [row for row in rows if row["method"] == "pgd7"]
    pgd[1]["constant_prediction"] = True
    selected = select_learning_rates(rows, 5)["pgd7"]
    assert selected["learning_rate"] == .1 and selected["collapsed_candidates"] == [.05]
    for row in pgd:
        row["constant_prediction"] = True
    assert select_learning_rates(rows, 5)["pgd7"]["status"] == "incomplete"


def test_selected_config_roundtrip(tmp_path):
    target = tmp_path / "pgd7.yaml"
    write_selected_config(WEEK3 / "pgd7.yaml", .05, target)
    config = load_config(target)
    assert config.optimizer["learning_rate"] == .05 and config.attack["method"] == "pgd7"
    assert config.training["epochs"] == 20


def test_candidate_state_detection(tmp_path):
    assert candidate_state(tmp_path / "none", 5) == "missing"
    (tmp_path / "empty").mkdir()
    assert candidate_state(tmp_path / "empty", 5) == "empty"
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "invalid.json").write_text("{}")
    assert candidate_state(tmp_path / "bad", 5) == "invalid"


def test_campaign_estimate_counts_original_matrix():
    assert CAMPAIGN_RUNS == {"clean": 1, "fgsm": 6, "rfgsm": 3, "pgd7": 2} and sum(CAMPAIGN_RUNS.values()) == 12
    result = estimates({m: 10. for m in CAMPAIGN_RUNS}, {m: 1. for m in CAMPAIGN_RUNS}, {"seconds_per_image": .001})
    assert result["campaign_seconds"] == 12 * (20 * 10 + 1)
    assert result["future_test_evaluation"]["seconds"] == pytest.approx(12 * 10000 * .001)
    assert result["status"] == "estimate"


def test_week3_help_imports_no_computation_modules():
    commands = ["prepare-monitor", "evaluate-pgd", "attack-sanity", "train-monitored", "resume-check",
                "profile-methods", "pilot-lrs"]
    code = ("import sys\nfrom eiaoar.cli import main\n"
            f"for c in {commands!r}:\n"
            "    try:\n        main([c, '--help'])\n    except SystemExit:\n        pass\n"
            "bad = [m for m in ('torch', 'torchvision', 'numpy', 'eiaoar.data', 'eiaoar.week3') if m in sys.modules]\n"
            "assert not bad, bad\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("argv", [
    ["train-monitored", "--purpose", "pilot", "--learning-rate", "0.2"],
    ["train-monitored", "--purpose", "pilot", "--train-limit", "10"],
    ["train-monitored", "--purpose", "pilot", "--stop-epoch", "21"],
    ["train-monitored", "--purpose", "pilot", "--resume"],
    ["evaluate-pgd", "--checkpoint", "x.pt", "--config", str(PROJECT_ROOT / "configs" / "week2.yaml")],
    ["pilot-lrs", "--pilot-epochs", "0"],
    ["pilot-lrs", "--resume-suite"],
])
def test_invalid_week3_options_rejected_before_torch_or_outputs(tmp_path, argv):
    target = tmp_path / "must_not_exist"
    code = (f"from eiaoar.cli import main; import sys; "
            f"assert main({argv + ['--output-dir', str(target)]!r} if '--resume-suite' not in {argv!r} and '--resume' not in {argv!r} else {argv!r}) == 2; "
            "assert 'torch' not in sys.modules")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not target.exists()


def test_new_run_requires_new_directory(tmp_path):
    target = tmp_path / "existing"
    target.mkdir()
    (target / "marker.txt").write_text("keep")
    assert main(["train-monitored", "--purpose", "pilot", "--output-dir", str(target)]) == 2
    assert (target / "marker.txt").read_text() == "keep"
    assert main(["train-monitored", "--purpose", "pilot", "--resume", "--output-dir", str(tmp_path / "absent")]) == 2


def test_week3_acceptance_partial_and_failed(tmp_path):
    from eiaoar.week3_report import summarize
    (tmp_path / "stages.json").write_text("[]")
    partial = summarize(tmp_path)
    assert partial["status"] == "incomplete"
    (tmp_path / "stages.json").write_text(json.dumps([{"name": "unit_tests", "status": "failed"}]))
    assert summarize(tmp_path)["status"] == "failed"
