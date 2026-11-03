"""Week 2 acceptance, including a partial E09 story and explicit visual review."""

import argparse
from pathlib import Path
import json
import math

from eiaoar.runtime import write_json

REQUIRED = {
    "E03-US02": ["unit_tests", "clean_baseline"],
    "E03-US03": ["unit_tests", "smoke_cpu", "smoke_cuda"],
    "E03-US04": ["clean_baseline", "validate_best", "validate_last"],
    "E04-US01": ["unit_tests", "attack_cpu", "attack_cuda", "trained_attack_check"],
    "E04-US02": ["unit_tests", "attack_cpu", "attack_cuda", "trained_attack_check"],
    "E04-US03": ["unit_tests", "attack_cpu", "attack_cuda", "smoke_cpu", "smoke_cuda", "trained_attack_check"],
    "E04-US04": ["unit_tests", "attack_cpu", "attack_cuda", "smoke_cpu", "smoke_cuda", "trained_attack_check"],
    "E06-US01": ["unit_tests", "smoke_cpu", "smoke_cuda"],
}


def summarize(output, reviewed=False):
    output = Path(output)
    stages = json.loads((output / "stages.json").read_text(encoding="utf-8-sig"))
    indexed = {stage["name"]: stage for stage in stages}
    review_file = output / "preview_review.json"
    if reviewed:
        previews = [output / group / f"{method}_preview.png"
                    for group in ("attack_cuda", "trained_attack_check") for method in ("fgsm", "rfgsm", "pgd7")]
        if not all(path.exists() for path in previews):
            raise ValueError("Both untrained/trained sets of three previews must exist")
        write_json(review_file, {"status": "passed", "images": [str(path.relative_to(output)) for path in previews],
                                "checks": ["original/source labels", "adversarial renderings", "labeled amplified deltas"]})
    review = json.loads(review_file.read_text()) if review_file.exists() else {"status": "incomplete", "action": "Inspect six attack preview PNGs, then record --previews-reviewed"}
    stories = {}
    for story, required in REQUIRED.items():
        statuses = [indexed.get(stage, {"status": "incomplete"})["status"] for stage in required]
        state = "failed" if "failed" in statuses else ("incomplete" if "incomplete" in statuses else "passed")
        stories[story] = {"status": state, "evidence_stages": required}
    training_file = output / "clean_baseline" / "training.json"
    training = json.loads(training_file.read_text()) if training_file.exists() else None
    if training:
        config = json.loads((output / "clean_baseline" / "config.json").read_text())
        epochs, batch = config["training"]["epochs"], config["loader"]["batch_size"]
        expected_steps = epochs * math.ceil(45000 / batch)
        if training["completed_epochs"] != epochs or training["global_step"] != expected_steps or training["training_examples_processed"] != epochs * 45000:
            stories["E03-US04"]["status"] = "failed"
        before, after = output / "attack_cuda" / "attack_check.json", output / "trained_attack_check" / "attack_check.json"
        if before.exists() and after.exists():
            if json.loads(before.read_text())["input_hash"] != json.loads(after.read_text())["input_hash"]:
                stories["E04-US01"]["status"] = "failed"
    required_stages = {"dependencies", "environment", "config", "prepare_data", "integration_tests", "cuda_tests"}
    statuses = [s["status"] for s in stories.values()] + [indexed.get(s, {"status": "incomplete"})["status"] for s in required_stages] + [review["status"]]
    if any(stage["status"] == "failed" for stage in stages):
        statuses.append("failed")
    overall = "failed" if "failed" in statuses else ("incomplete" if "incomplete" in statuses else "passed")
    stories["E09-US01"] = {"status": "in_progress", "week2_checks": "passed" if all(indexed.get(s, {}).get("status") == "passed" for s in ("unit_tests", "integration_tests", "cuda_tests")) else "incomplete",
                           "deferred": ["PGD-50 evaluation correctness", "exact checkpoint resume"]}
    result = {"status": overall, "stories": stories, "stages": stages, "preview_review": review,
              "baseline": None if training is None else {k: training[k] for k in ("completed_epochs", "global_step", "training_examples_processed", "best_epoch", "best_validation_accuracy", "last_validation_accuracy", "run_id")},
              "purpose": "Week 2 development acceptance; no final robust evaluation or adversarial-training comparison"}
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previews-reviewed", action="store_true", help="Record actual visual inspection of all six attack previews")
    args = parser.parse_args()
    result = summarize(args.output, args.previews_reviewed)
    print(f"Week 2 summary: {result['status']}; {args.output / 'summary.json'}")
    return {"passed": 0, "failed": 1, "incomplete": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
