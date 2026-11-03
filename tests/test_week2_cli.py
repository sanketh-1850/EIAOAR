import json
import subprocess
import sys

from eiaoar.cli import main
from eiaoar.config import DEFAULT_CONFIG, load_config, with_method
from eiaoar.week2_report import summarize


def test_week2_preset_and_validated_derivation():
    path = DEFAULT_CONFIG.with_name("week2.yaml")
    config = load_config(path)
    assert config.training["epochs"] == 20 and config.loader["batch_size"] == 128 and config.loader["workers"] == 2
    derived = with_method(config, "rfgsm", batch_size=4)
    assert derived.attack["steps"] == 1 and derived.attack["alpha"] == 10/255
    assert config.attack["method"] == "clean" and config.loader["batch_size"] == 128


def test_invalid_week2_options_do_not_import_torch_or_create_outputs(tmp_path):
    target = tmp_path / "must_not_exist"
    code = f"from eiaoar.cli import main; import sys; assert main(['attack-check','--batch-size','0','--output-dir',{str(target)!r}]) == 2; assert 'torch' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not target.exists()


def test_existing_week2_destination_not_overwritten(tmp_path):
    target = tmp_path / "existing"
    target.mkdir()
    marker = target / "marker.txt"
    marker.write_text("preserve me")
    assert main(["train", "--output-dir", str(target)]) == 2
    assert marker.read_text() == "preserve me"


def test_week2_partial_and_failed_acceptance(tmp_path):
    path = tmp_path / "stages.json"
    path.write_text("[]")
    partial = summarize(tmp_path)
    assert partial["status"] == "incomplete"
    assert partial["stories"]["E09-US01"]["status"] == "in_progress"
    path.write_text(json.dumps([{"name": "unit_tests", "status": "failed"}]))
    assert summarize(tmp_path)["status"] == "failed"
