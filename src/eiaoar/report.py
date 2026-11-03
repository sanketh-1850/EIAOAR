"""Consolidate stage evidence and explicitly record manual preview acceptance."""

import argparse
from pathlib import Path
import json
from eiaoar.runtime import write_json

STORY_STAGES = {
    "E01-US01": ["config", "unit_tests"],
    "E01-US02": ["config", "unit_tests", "environment"],
    "E01-US03": ["environment", "synthetic_cpu", "synthetic_cuda", "real_cpu", "real_cuda", "benchmark_cuda"],
    "E01-US04": ["unit_tests", "prepare_data", "reproducibility"],
    "E02-US01": ["prepare_data", "integration_tests"],
    "E02-US02": ["prepare_data", "unit_tests", "reproducibility"],
    "E02-US03": ["data_checks", "unit_tests"],
    "E02-US04": ["data_checks", "integration_tests", "benchmark_cuda"],
    "E03-US01": ["unit_tests", "synthetic_cpu", "synthetic_cuda", "real_cpu", "real_cuda", "cuda_tests"],
}


def summarize(output, reviewed=False):
    output = Path(output)
    stages = json.loads((output / "stages.json").read_text(encoding="utf-8-sig"))
    records = {r["name"]: r for r in stages}
    preview_review = output / "preview_review.json"
    if reviewed:
        if not all((output / "data_checks" / f"{name}_preview.png").exists() for name in ("train", "validation")):
            raise ValueError("Both preview images must exist before recording visual review")
        write_json(preview_review, {"status": "passed", "checks": ["recognizable images", "labels/source IDs", "training augmentation", "consistent validation rendering"]})
    manual = json.loads(preview_review.read_text()) if preview_review.exists() else {"status": "incomplete", "action": "Inspect both preview PNGs, then run eiaoar.report with --previews-reviewed"}
    stories = {}
    for story, required in STORY_STAGES.items():
        statuses = [records.get(stage, {"status": "incomplete"})["status"] for stage in required]
        if story == "E02-US03":
            statuses.append(manual["status"])
        status = "failed" if "failed" in statuses else ("incomplete" if "incomplete" in statuses else "passed")
        stories[story] = {"status": status, "evidence_stages": required}
    automated_failed = any(s["status"] == "failed" for s in stages)
    values = [s["status"] for s in stories.values()]
    status = "failed" if automated_failed or "failed" in values else ("incomplete" if "incomplete" in values else "passed")
    result = {"status": status, "stories": stories, "stages": stages,
              "preview_review": manual, "purpose": "Week 1 infrastructure acceptance; no research experiment results"}
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previews-reviewed", action="store_true", help="Record that both preview images have actually been visually inspected")
    args = parser.parse_args()
    result = summarize(args.output, args.previews_reviewed)
    print(f"Week 1 summary: {result['status']}; {args.output / 'summary.json'}")
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
