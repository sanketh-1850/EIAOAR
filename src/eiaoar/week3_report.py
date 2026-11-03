"""Week 3 acceptance: PGD-50 evaluator, monitoring, resume, profiling and LR pilots."""

import argparse
from pathlib import Path
import json

from eiaoar.runtime import write_json

REQUIRED = {
    "E07-US01": ["unit_tests", "evaluate_baseline_r1", "evaluate_baseline_r3"],
    "E07-US02": ["prepare_monitor", "unit_tests", "pilots"],
    "E07-US05": ["unit_tests", "accelerator_tests", "evaluate_baseline_r1"],
    "E04-US05": ["sanity_baseline", "sanity_pilot"],
    "E05-US01": ["unit_tests", "profile", "pilots"],
    "E05-US02": ["pilots"],
    "E05-US03": ["unit_tests", "resume_check_cpu", "resume_check_accelerator"],
    "E05-US04": ["profile", "pilots"],
}
SHARED = ["config", "dependencies", "environment", "prepare_data", "integration_tests"]


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else None


def summarize(output, reviewed=False):
    output = Path(output)
    stages = load(output / "stages.json") or []
    indexed = {stage["name"]: stage for stage in stages}
    previews = [output / name / "attack_sanity_preview.png" for name in ("sanity_baseline", "sanity_pilot")]
    review_file = output / "preview_review.json"
    if reviewed:
        if not all(path.exists() for path in previews):
            raise ValueError("Both attack-sanity previews must exist before recording visual review")
        write_json(review_file, {"status": "passed", "images": [str(p.relative_to(output)) for p in previews],
                                 "checks": ["labels/predictions legible", "adversarial images visually plausible",
                                            "amplified PGD-50 deltas confined and labeled as display-only"]})
    review = load(review_file) or {"status": "incomplete",
                                   "action": "Inspect both attack-sanity previews, then rerun with --previews-reviewed"}
    stories = {}
    for story, required in REQUIRED.items():
        statuses = [indexed.get(stage, {"status": "incomplete"})["status"] for stage in required]
        if story == "E04-US05":
            statuses.append(review["status"])
        state = "failed" if "failed" in statuses else ("incomplete" if "incomplete" in statuses else "passed")
        stories[story] = {"status": state, "evidence_stages": required}
    pilots = load(output / "pilots" / "pilot_lrs.json")
    checks = {}
    if pilots:
        checks["pilot_candidates"] = pilots["candidate_count"] == 12
        checks["each_method_selected"] = all(s["status"] == "selected" for s in pilots["selections"].values())
        checks["pilot_epochs"] = all(o.get("epoch") == pilots["plan"]["pilot_epochs"]
                                     for o in pilots["outcomes"] if o["status"] == "completed")
        checks["remaining_compute_estimated"] = pilots["estimates"] is not None
        for story in ("E05-US02", "E07-US02"):
            if not (checks["pilot_candidates"] and checks["each_method_selected"] and checks["pilot_epochs"]):
                stories[story]["status"] = "failed"
        if not checks["remaining_compute_estimated"]:
            stories["E05-US04"]["status"] = "incomplete"
    evidence = ["evaluate_baseline_r1/evaluate_pgd.json", "evaluate_baseline_r3/evaluate_pgd.json",
                "evaluate_pilot_r3/evaluate_pgd.json", "sanity_baseline/attack_sanity.json", "sanity_pilot/attack_sanity.json"]
    records = [load(output / name) for name in evidence]
    checks["test_set_untouched"] = not any(r and r.get("test_set_used") is not False for r in records)
    statuses = [s["status"] for s in stories.values()] + [indexed.get(s, {"status": "incomplete"})["status"] for s in SHARED]
    if any(stage["status"] == "failed" for stage in stages) or not checks["test_set_untouched"]:
        statuses.append("failed")
    overall = "failed" if "failed" in statuses else ("incomplete" if "incomplete" in statuses else "passed")
    implementation = all(indexed.get(s, {}).get("status") == "passed"
                         for s in ("unit_tests", "integration_tests", "accelerator_tests", "resume_check_cpu"))
    result = {"status": overall, "stories": stories, "checks": checks, "stages": stages, "preview_review": review,
              "progress": {"implementation_verified": implementation,
                           "pilots_completed": bool(pilots) and pilots["status"] == "passed",
                           "main_experiments": "pending (Week 4)", "final_test_evaluation": "deferred; no test-set model results"},
              "selections": None if not pilots else {m: {k: s.get(k) for k in ("status", "learning_rate", "score", "sample_count", "metric", "uninformative")}
                                                     for m, s in pilots["selections"].items()},
              "estimates": None if not pilots else pilots["estimates"],
              "purpose": "Week 3 acceptance; Week 4 main campaign, ablations, loss-gap analysis and test evaluation remain"}
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previews-reviewed", action="store_true", help="Record actual visual inspection of both sanity previews")
    args = parser.parse_args()
    result = summarize(args.output, args.previews_reviewed)
    print(f"Week 3 summary: {result['status']}; {args.output / 'summary.json'}")
    return {"passed": 0, "failed": 1, "incomplete": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
