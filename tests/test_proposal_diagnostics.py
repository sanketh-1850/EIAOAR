import csv

import pytest
import torch

from eiaoar.analysis import proposal_diagnostics as diagnostics
from eiaoar.analysis.reference_gap import measure_reference_gap
from eiaoar.evaluation.pgd import PGDSettings, batched, evaluate_pgd
from eiaoar.week2_diagnostics import assert_unchanged, snapshot
from test_week3_training import build, fixture


def rows(*counts, n=100):
    return [{"epoch": i, "monitor_samples": n, "monitor_robust_correct": c} for i, c in enumerate(counts, 1)]


def test_collapse_flag_threshold_and_window():
    assert diagnostics.collapse_flags(rows(40, 21))[0] == []
    flags, largest = diagnostics.collapse_flags(rows(40, 20))
    assert flags == [{"before_epoch": 1, "after_epoch": 2, "drop_pp": 20.}] and largest == 20
    assert diagnostics.collapse_flags(rows(40, 30, 20))[0][0]["after_epoch"] == 3
    # The same loss spread over three epochs is outside the rule.
    assert diagnostics.collapse_flags(rows(40, 34, 27, 20))[0] == []
    # 51 of 256 is 19.9 points, 52 of 256 is 20.3 points.
    assert not diagnostics.collapse_flags(rows(100, 49, n=256))[0]
    assert diagnostics.collapse_flags(rows(100, 48, n=256))[0]


@pytest.mark.parametrize("last, triggered", [(35, True), (10, False)])
def test_collapse_report_decides_fallback_from_fgsm_runs(tmp_path, last, triggered):
    path = tmp_path / "history.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "method", "l2", "seed", "epoch", "monitor_samples", "monitor_robust_correct"])
        for name, method, counts in (("clean_default_s0", "clean", (90, 0)), ("fgsm_default_s0", "fgsm", (40, last)),
                                     ("rfgsm_default_s0", "rfgsm", (40, 0))):
            for epoch, count in enumerate(counts, 1):
                writer.writerow([name, method, .0005, 0, epoch, 100, count])
    report = diagnostics.collapse_report(path)
    assert report["eps16_fallback_triggered"] is triggered
    assert "rfgsm_default_s0" in report["flagged_runs"] and "clean_default_s0" not in report["flagged_runs"]


class Quadratic(torch.nn.Module):
    """Logits that make cross-entropy differ from its linearization by a known amount."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, x):
        score = self.weight * x.flatten(1).sum(1)
        return torch.stack([score, *[torch.zeros_like(score)] * 9], 1)


def test_residual_matches_closed_form_and_vanishes_without_perturbation():
    model = Quadratic()
    x = torch.full((2, 3, 32, 32), .001)
    y = torch.tensor([0, 1])
    residual, _ = diagnostics.first_order_residual(model, x, y, x)
    assert residual.max() == 0
    moved = x + .0002
    residual, _ = diagnostics.first_order_residual(model, x, y, moved)
    s, d = x[0].double().sum().item(), (moved - x)[0].double().sum().item()
    log_z = lambda t: torch.log(torch.exp(torch.tensor(t, dtype=torch.float64)) + 9).item()
    p = torch.exp(torch.tensor(s, dtype=torch.float64)).item() / (torch.exp(torch.tensor(s, dtype=torch.float64)).item() + 9)
    expected = abs(log_z(s + d) - log_z(s) - p * d)
    assert residual.tolist() == pytest.approx([expected, expected], abs=1e-5)
    assert expected > 1e-3


@pytest.mark.parametrize("method", ["fgsm", "rfgsm", "pgd7"])
def test_replay_reproduces_the_monitor_attack_without_side_effects(tmp_path, method):
    config, split, manifest = fixture(tmp_path, method=method)
    model, _, _, _, batch, _ = build(config, split, manifest)
    images, labels, ids = batch
    saved = evaluate_pgd(model, batched(images, labels, ids, 128), ids, PGDSettings.from_config(config, 1), "monitor")
    measure_reference_gap(model, batch, saved, config)
    before, rng = snapshot(model), torch.get_rng_state()
    residuals, losses = diagnostics.measure_linearity(model, batch, config)
    assert_unchanged(model, before)
    assert torch.equal(rng, torch.get_rng_state())
    assert losses == [row["training_attack_ce"] for row in saved["images"]]
    assert len(residuals) == len(ids) and min(residuals) >= 0 and max(residuals) > 0
    with pytest.raises(ValueError, match="validation images only"):
        diagnostics.measure_linearity(model, (images, labels, ["official_test:0", *ids[1:]]), config)


def test_clean_training_has_no_linearity_measure(tmp_path):
    config, split, manifest = fixture(tmp_path, method="clean")
    model, _, _, _, batch, _ = build(config, split, manifest)
    with pytest.raises(ValueError, match="no training-attack"):
        diagnostics.measure_linearity(model, batch, config)


def supplement_values(method):
    from eiaoar.config import PROJECT_ROOT, load_config, with_method

    base = load_config(PROJECT_ROOT / "configs" / "week3" / "fgsm.yaml")
    values = with_method(base, "pgd7" if method == "pgd3" else "fgsm").resolved()
    if method == "pgd3":
        values["attack"].update(method="pgd3", alpha=4/255, steps=3)
    else:
        values["attack"].update(epsilon=16/255, alpha=16/255)
        values["evaluation"]["alpha"] = 4/255
    return values


@pytest.mark.parametrize("method", ["pgd3", "fgsm16"])
def test_supplement_configs_are_restored_exactly_and_only_for_fixed_contracts(method):
    values = supplement_values(method)
    assert diagnostics.restored_config(values).resolved() == values
    bad = {**values, "attack": {**values["attack"], "alpha": 3/255}}
    with pytest.raises(ValueError):
        diagnostics.restored_config(bad)
    with pytest.raises(ValueError):
        diagnostics.restored_config({**values, "optimizer": {**values["optimizer"], "momentum": .5}})
