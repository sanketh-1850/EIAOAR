from pathlib import Path
import json
import subprocess
import sys
import pytest
import yaml

from eiaoar.cli import main
from eiaoar.config import DEFAULT_CONFIG


@pytest.mark.parametrize("command", [None, "validate-config", "environment", "prepare-data", "check-data", "smoke", "benchmark", "check-reproducibility", "attack-check", "train-smoke", "train", "validate-clean"])
def test_help_does_not_import_compute_or_make_files(tmp_path, command):
    code = "from eiaoar.cli import main; import sys; "
    args = ([command] if command else []) + ["--help"]
    code += f"\ntry: main({args!r})\nexcept SystemExit as error: assert error.code == 0\nassert 'torch' not in sys.modules\nassert 'eiaoar.data' not in sys.modules\n"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


def test_bad_config_has_no_output_or_compute(tmp_path):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["loader"]["batch_size"] = -1
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump(raw))
    output = tmp_path / "must_not_exist"
    code = f"from eiaoar.cli import main; import sys; assert main(['smoke','--config',{str(config)!r},'--output-dir',{str(output)!r}]) == 2; assert 'torch' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not output.exists()


def test_adversarial_mode_rejected_before_data(tmp_path):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["attack"].update(method="fgsm", steps=1, alpha="8/255", random_start=False)
    path = tmp_path / "future.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "unused"
    assert main(["smoke", "--config", str(path), "--output-dir", str(output)]) == 2
    assert not output.exists()


def test_failed_stage_preserves_traceback(tmp_path):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["data"]["root"] = str(tmp_path / "missing_dataset")
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "evidence"
    assert main(["prepare-data", "--config", str(path), "--output-dir", str(output)]) == 1
    result = json.loads((output / "stage.json").read_text())
    assert result["status"] == "failed" and "traceback" in result


def test_report_incomplete_without_cuda_and_manual_review(tmp_path):
    from eiaoar.report import summarize
    (tmp_path / "stages.json").write_text(json.dumps([{"name": "config", "status": "passed"}]))
    assert summarize(tmp_path)["status"] == "incomplete"


def test_failed_benchmark_child_preserves_evidence(config, tmp_path, monkeypatch):
    from eiaoar.diagnostics import benchmark
    from eiaoar.runtime import write_json
    def fail(arguments, **kwargs):
        write_json(Path(arguments[4]), {"status": "failed", "error": "Nonfinite benchmark loss"})
        return subprocess.CompletedProcess(arguments, 1, "", "")
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="invariant failed"):
        benchmark(DEFAULT_CONFIG, tmp_path, "cpu", [32], [0])
    assert (tmp_path / "benchmark_partial.json").exists()


def test_benchmark_child_missing_output_is_failure(tmp_path, monkeypatch):
    from eiaoar.diagnostics import benchmark
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: subprocess.CompletedProcess(args, 9, "", "worker crashed"))
    with pytest.raises(RuntimeError, match="worker crashed"):
        benchmark(DEFAULT_CONFIG, tmp_path, "cpu", [32], [0])
