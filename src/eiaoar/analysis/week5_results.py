"""Assemble the Week 5 results from frozen validation and official-test evidence."""

import os
from statistics import mean, stdev

from eiaoar.analysis.robustness import METHOD_NAMES, screen_fgsm
from eiaoar.runtime import replace_file, write_json
from eiaoar.training.monitored import EXPERIMENT_EPOCH_FIELDS, write_csv_atomic

RESULT_FIELDS = ("clean_validation_accuracy", "monitor_robust_accuracy", "test_clean_accuracy", "test_robust_accuracy",
                 "train_seconds", "train_input_gradient_calls")


def results_rows(entries, runs, metrics):
    rows = []
    for selection in entries:
        name = selection["name"]
        run, test = runs[name], metrics[name]
        row = {k: selection[k] for k in ("name", "method", "l2", "seed", "learning_rate", "run_id", "origin",
                                        "checkpoint", "sha256", "config_hash", "epoch", "metric", "score", "sample_count",
                                        "clean_validation_accuracy", "monitor_robust_accuracy")}
        row.update(training_epochs=run["epochs"], **run["committed_cost"], test_sample_count=test["sample_count"],
                   test_clean_correct=test["clean_correct"], test_robust_correct=test["robust_correct"],
                   test_clean_accuracy=test["clean_accuracy"], test_robust_accuracy=test["robust_accuracy"],
                   test_input_gradient_calls=test["input_gradient_calls"], test_scoring_seconds=test["scoring_seconds"])
        rows.append(row)
    return rows


def seed_statistics(rows):
    families = {}
    for row in rows:
        families.setdefault((row["method"], row["l2"]), []).append(row)
    output = []
    for (method, l2), family in families.items():
        summary = {"method": method, "l2": l2, "n": len(family),
                   "seeds": ",".join(str(r["seed"]) for r in sorted(family, key=lambda r: r["seed"]))}
        for key in RESULT_FIELDS:
            values = [row[key] for row in family]
            summary[f"{key}_mean"] = mean(values)
            summary[f"{key}_sample_sd"] = stdev(values) if len(values) > 1 else None
        output.append(summary)
    return output


def ablation_pairs(rows):
    default = {(row["method"], row["seed"]): row for row in rows if row["l2"] == .0005}
    pairs = []
    for without in rows:
        if without["l2"] != 0:
            continue
        with_decay = default[without["method"], without["seed"]]
        if any(with_decay[key] != without[key] for key in ("learning_rate", "training_epochs", "train_examples",
                                                           "train_input_gradient_calls", "optimizer_updates")):
            raise ValueError("Ablation pair does not share its planned training budget")
        pair = {"method": without["method"], "seed": without["seed"], "learning_rate": without["learning_rate"],
                "default_run": with_decay["name"], "no_decay_run": without["name"]}
        for metric in RESULT_FIELDS:
            a, b = with_decay[metric], without[metric]
            pair[f"default_{metric}"] = a
            pair[f"no_decay_{metric}"] = b
            if metric.endswith("accuracy"):
                pair[f"delta_{metric}_pp"] = 100 * (b - a)
            else:
                pair[f"delta_{metric}"] = b - a
        pairs.append(pair)
    return pairs


def screen_runs(runs):
    diagnostics = []
    for name, run in runs.items():
        if run["method"] not in ("fgsm", "rfgsm"):
            continue
        flags = screen_fgsm(run["history"], companion=run["method"])
        for flag in flags:
            for side in ("before", "after"):
                archive = run["epoch_archives"][flag[f"{side}_epoch"] - 1]
                flag[f"{side}_checkpoint"] = {**archive, "run_id": run["run_id"]}
        diagnostics.append({"name": name, "run_id": run["run_id"], "method": run["method"], "seed": run["seed"],
                            "l2": run["l2"], "companion_attack": run["method"], "flagged_intervals": flags,
                            "finding": "Review flagged intervals and same-image losses" if flags else
                                       "No interval met the predeclared screen"})
    return diagnostics


def save_plot(figure, output, name):
    path = output / name
    temporary = path.with_suffix(".png.tmp")
    figure.savefig(temporary, format="png", dpi=160)
    replace_file(temporary, path)


def make_figures(output, main, pairs, runs):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(METHOD_NAMES, ("#59636e", "#cb5b13", "#176ca7", "#157b62")))
    offsets = {"clean": (5, 7), "fgsm": (7, 6), "rfgsm": (7, -14), "pgd7": (5, 7)}
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 4.5), layout="constrained")
    for axis, (cost, label) in zip(axes, (("train_seconds", "Training wall time (s)"),
                                         ("train_input_gradient_calls", "Training input-gradient calls"))):
        for row in main:
            x, y = row[cost], 100 * row["test_robust_accuracy"]
            axis.scatter(x, y, color=colors[row["method"]])
            dx, dy = offsets[row["method"]]
            axis.annotate(METHOD_NAMES[row["method"]], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8)
        axis.margins(x=.19, y=.18)
        axis.set_ylim(bottom=-1)
        axis.set_xlabel(label)
        axis.grid(alpha=.22)
    axes[0].set_ylabel("Official test PGD-50 accuracy (%)")
    figure.suptitle("Default L2, seed 0 · 20 training epochs per model")
    save_plot(figure, output, "cost_robustness.png")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for axis, (metric, title) in zip(axes, (("test_clean_accuracy", "Clean test accuracy (%)"),
                                           ("test_robust_accuracy", "PGD-50 test accuracy (%)"))):
        for pair in pairs:
            label = f"{METHOD_NAMES[pair['method']]} seed {pair['seed']}"
            axis.plot([0, 1], [100 * pair[f"default_{metric}"], 100 * pair[f"no_decay_{metric}"]],
                      label=label, marker="o", alpha=.8)
        axis.set(xticks=[0, 1], xticklabels=["λ = 0.0005", "λ = 0"], ylabel=title)
        axis.grid(axis="y", alpha=.22)
    axes[0].legend(fontsize=8)
    figure.suptitle("Matched L2 ablations")
    save_plot(figure, output, "l2_pairs.png")
    plt.close(figure)

    families = (("fgsm", .0005), ("rfgsm", .0005), ("fgsm", 0.), ("pgd7", None))
    figure, axes = plt.subplots(len(families), 2, sharex=True, figsize=(12, 12), layout="constrained")
    for (method, l2), (accuracy, gap) in zip(families, axes):
        family = [run for run in runs.values() if run["method"] == method and (l2 is None or run["l2"] == l2)]
        for run in family:
            history = run["history"]
            epochs = [row["epoch"] for row in history]
            label = f"Seed {run['seed']}" if l2 is not None else f"λ = {run['l2']:g}"
            line, = accuracy.plot(epochs, [100 * r["monitor_robust_accuracy"] for r in history], label=label)
            color = line.get_color()
            accuracy.plot(epochs, [100 * r["monitor_training_attack_correct"] / r["monitor_samples"] for r in history],
                          color=color, linestyle="--", alpha=.65)
            gap.plot(epochs, [r["reference_loss_gap_median"] for r in history], color=color)
            gap.fill_between(epochs, [r["reference_loss_gap_p10"] for r in history],
                             [r["reference_loss_gap_p90"] for r in history], color=color, alpha=.1)
        gap.axhline(0, color=".45", linewidth=.7)
        accuracy.legend(fontsize=8)
        title = METHOD_NAMES[method] if l2 is None else f"{METHOD_NAMES[method]} · λ = {l2:g}"
        accuracy.set(title=title, ylabel="Accuracy (%)", ylim=(0, 100))
        gap.set(title="Median gap and 10th–90th percentiles", ylabel="Cross-entropy difference")
        for axis in (accuracy, gap):
            axis.grid(axis="y", alpha=.22)
    for axis in axes[-1]:
        axis.set(xlabel="Training epoch", xticks=[1, 5, 10, 15, 20])
    figure.suptitle("Fixed validation monitor · PGD-50 solid, training attack dashed")
    save_plot(figure, output, "validation_diagnostics.png")
    plt.close(figure)


def write_final_report(output, sealed, runs, metrics, state, report_dir=None):
    report = report_dir or output
    entries = sealed["freeze"]["selected"]
    if set(runs) != set(metrics) or set(runs) != {entry["name"] for entry in entries} or len(entries) != 12:
        raise ValueError("All 12 frozen evaluations are required for the final report")
    rows = results_rows(entries, runs, metrics)
    main = [row for row in rows if row["seed"] == 0 and row["l2"] == .0005]
    seeds, pairs = seed_statistics(rows), ablation_pairs(rows)
    diagnostics = screen_runs(runs)
    if len(main) != 4 or len(pairs) != 4 or len(diagnostics) != 9:
        raise ValueError("Final comparison or diagnostic matrix is incomplete")
    for filename, table in (("final_test_metrics.csv", rows), ("main_comparison.csv", main),
                            ("seed_statistics.csv", seeds), ("l2_comparison.csv", pairs)):
        write_csv_atomic(report / filename, list(table[0]), table)
    histories = [{"experiment": name, "method": run["method"], "l2": run["l2"], "seed": run["seed"], **row}
                 for name, run in runs.items() for row in run["history"]]
    write_csv_atomic(report / "validation_history.csv", ["experiment", "method", "l2", "seed", *EXPERIMENT_EPOCH_FIELDS], histories)
    screen = read_drop_rule(output)
    flagged = [entry["name"] for entry in diagnostics if entry["flagged_intervals"]]
    write_json(report / "fgsm_drop_screen.json", {"rule": screen, "runs": diagnostics, "flagged_runs": flagged})
    make_figures(report, main, pairs, runs)

    note = report / "results_notes.txt.tmp"
    notes = ["Week 5 CIFAR-10 results", "", "Default-decay controls at seed 0"]
    notes += [f"{METHOD_NAMES[row['method']]} at epoch {row['epoch']} had {row['test_clean_accuracy']:.2%} clean and "
              f"{row['test_robust_accuracy']:.2%} PGD-50 test accuracy in {row['train_seconds']:.1f} training seconds."
              for row in main]
    notes += ["", "L2 ablations, no decay minus matched default decay"]
    notes += [f"{METHOD_NAMES[pair['method']]} seed {pair['seed']} changed clean accuracy by "
              f"{pair['delta_test_clean_accuracy_pp']:+.2f} pp and robust accuracy by "
              f"{pair['delta_test_robust_accuracy_pp']:+.2f} pp." for pair in pairs]
    notes += ["", (f"Screen flags occurred in {', '.join(flagged)}. Review each interval and its paired loss gap."
                   if flagged else "None of the nine FGSM-family runs met the predeclared drop screen."), "",
              "PGD-50 is an empirical attack under this threat model. The paired loss gap compares specific attacks on the same validation images.",
              "The seed summaries use sample standard deviation where multiple seeds are available. PGD-7 and clean use one seed per setting.",
              "The cost comparison measures four configurations and does not identify an optimal PGD step count.",
              "Any timing relationship between a robustness drop and a loss gap is descriptive. These results are specific to this model, dataset, and protocol."]
    note.write_text("\n".join(notes) + "\n", encoding="utf-8")
    replace_file(note, report / "results_notes.txt")
    stories = {"E06-US02": "l2_comparison.csv and l2_pairs.png", "E06-US03": "seed_statistics.csv and final_test_metrics.csv",
               "E07-US04": "frozen manifest, final_test batches and final_test_metrics.csv", "E08-US01": "validation_history.csv and validation_diagnostics.png",
               "E08-US02": "fgsm_drop_screen.json and validation_diagnostics.png", "E08-US03": "main_comparison.csv and cost_robustness.png",
               "E08-US04": "l2_comparison.csv, seed_statistics.csv and results_notes.txt"}
    write_json(report / "summary.json", {"status": "passed", "freeze_digest": sealed["digest"],
                                        "reused_runs": sum(r["origin"] == "week4" for r in rows),
                                        "new_runs": sum(r["origin"] == "week5" for r in rows),
                                        "test_checkpoints": len(metrics), "test_images_per_checkpoint": state["sample_count"],
                                        "test_images_scored": sum(m["sample_count"] for m in metrics.values()),
                                        "evaluation_seconds": state["invocation_elapsed_seconds"], "flagged_runs": flagged,
                                        "test_set_used_for_inference": True,
                                        "evaluation_revision": {k: state[k] for k in ("revision_reason", "supersedes") if k in state},
                                        "stories": {k: {"status": "passed", "evidence": v} for k, v in stories.items()},
                                        "main_comparison": main})


def read_drop_rule(output):
    import json
    return json.loads((output / "campaign.json").read_text(encoding="utf-8"))["plan"]["fgsm_drop_screen"]
