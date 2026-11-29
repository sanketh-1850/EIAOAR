"""Validation curves and the predeclared screen for sudden robustness drops."""

import os

from eiaoar.runtime import replace_file

DROP_SCREEN = {"max_epoch_interval": 3, "min_pgd50_drop_pp": 10, "max_clean_or_fgsm_drop_pp": 5}
METHOD_NAMES = {"clean": "Clean", "fgsm": "FGSM", "rfgsm": "Random-start FGSM", "pgd7": "PGD-7"}


def screen_fgsm(history, companion="fgsm"):
    flags = []
    keys = {"pgd50": "monitor_robust_correct", "clean": "monitor_clean_correct",
            companion: "monitor_training_attack_correct"}
    for index, before in enumerate(history):
        for after in history[index + 1:index + 1 + DROP_SCREEN["max_epoch_interval"]]:
            n = before["monitor_samples"]
            if n <= 0 or n != after["monitor_samples"]:
                raise ValueError("Drop screening requires the same monitoring denominator at each epoch")
            drops = {name: 100 * (before[key] - after[key]) for name, key in keys.items()}
            if (drops["pgd50"] >= DROP_SCREEN["min_pgd50_drop_pp"] * n
                    and min(drops["clean"], drops[companion]) <= DROP_SCREEN["max_clean_or_fgsm_drop_pp"] * n):
                flags.append({
                    "before_epoch": before["epoch"], "after_epoch": after["epoch"], "sample_count": n,
                    "drop_pp": {name: value / n for name, value in drops.items()},
                    "before_correct": {name: before[key] for name, key in keys.items()},
                    "after_correct": {name: after[key] for name, key in keys.items()},
                    "before_mean_gap": before["reference_loss_gap_mean"], "after_mean_gap": after["reference_loss_gap_mean"],
                    "before_median_gap": before["reference_loss_gap_median"],
                    "after_median_gap": after["reference_loss_gap_median"],
                })
    return flags


def plot_validation(histories, output):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, layout="constrained")
    try:
        for method, rows in histories.items():
            epochs = [r["epoch"] for r in rows]
            line, = axes[0].plot(epochs, [r["monitor_robust_accuracy"] * 100 for r in rows],
                                 label=METHOD_NAMES[method], marker=".")
            if method != "clean":
                x = axes[2]
                color = line.get_color()
                x.plot(epochs, [r["reference_loss_gap_median"] for r in rows], color=color, label=METHOD_NAMES[method])
                x.fill_between(epochs, [r["reference_loss_gap_p10"] for r in rows],
                               [r["reference_loss_gap_p90"] for r in rows], color=color, alpha=.12)

        fgsm = histories["fgsm"]
        for key, label in (("monitor_clean_correct", "Clean"), ("monitor_training_attack_correct", "FGSM"),
                           ("monitor_robust_correct", "PGD-50")):
            axes[1].plot([r["epoch"] for r in fgsm], [100 * r[key] / r["monitor_samples"] for r in fgsm], label=label)
        axes[0].set(title="PGD-50 by training method", ylabel="Accuracy (%)", ylim=(0, 100))
        axes[1].set(title="FGSM training — same 256 validation images", ylabel="Accuracy (%)", ylim=(0, 100))
        axes[2].set(title="Paired loss gap (median and 10th–90th percentiles)", ylabel="PGD-50 CE − training-attack CE",
                    xlabel="Training epoch")
        axes[2].axhline(0, color="0.5", linewidth=.8)
        for axis in axes:
            axis.grid(axis="y", alpha=.22)
            axis.legend(loc="upper left", ncols=2)
        axes[2].set_xticks([1, 5, 10, 15, 20])
        temporary = output / "validation_curves.png.tmp"
        figure.savefig(temporary, format="png", dpi=160)
        replace_file(temporary, output / "validation_curves.png")
    finally:
        plt.close(figure)
