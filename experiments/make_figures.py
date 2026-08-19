import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from photonic import clements_topology, reck_topology

INK = "#1b1b1f"
PALETTE = ["#2f6fb2", "#c8542a", "#3f8f6b", "#8a5fb0", "#b08a2a"]

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def band(ax, rows, label, color, key="value"):
    x = np.array([r[key] for r in rows])
    mean = np.array([r["mean"] for r in rows])
    std = np.array([r["std"] for r in rows])
    ax.plot(x, mean, "-o", color=color, label=label, markersize=3.2, linewidth=1.5)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)
    return x, mean


def figure_phase(results, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    band(ax, results["phase_transferred"], "mapped from digital weights", PALETTE[0])
    band(ax, results["phase_native"], "trained on phases", PALETTE[2])
    band(ax, results["phase_robust"],
         f"noise-aware training ($\\sigma$={results['injected_phase_std']})", PALETTE[1])
    ax.axhline(1.0 / results["n_classes"], color=INK, linestyle=":", linewidth=1)
    ax.set_xlabel("phase error std per shifter (rad)")
    ax.set_ylabel("test accuracy")
    ax.set_title("classification under static phase error")
    ax.legend(loc="upper right")

    ax = axes[1]
    rows = results["phase_transferred"]
    x = np.array([r["value"] for r in rows])
    err = np.array([r["matrix_error"] for r in rows])
    acc = np.array([r["mean"] for r in rows])
    ax.plot(x, err, "-o", color=PALETTE[3], markersize=3.2, linewidth=1.5)
    ax.set_xlabel("phase error std per shifter (rad)")
    ax.set_ylabel("relative matrix error", color=PALETTE[3])
    twin = ax.twinx()
    twin.plot(x, acc, "-s", color=PALETTE[0], markersize=3.2, linewidth=1.5)
    twin.set_ylabel("test accuracy", color=PALETTE[0])
    twin.grid(False)
    ax.set_title("realised matrix error tracks accuracy loss")

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_phase_noise.png"), bbox_inches="tight")
    plt.close(fig)


def figure_loss(results, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    band(ax, results["loss_clements_raw"], "uncompensated, unbalanced", PALETTE[1])
    band(ax, results["loss_balanced_raw"], "uncompensated, balanced paths", PALETTE[4])
    band(ax, results["loss_balanced_calibrated"], "gain calibrated, balanced paths", PALETTE[2])
    band(ax, results["loss_clements_calibrated"], "gain calibrated, unbalanced", PALETTE[0])
    ax.set_xlabel("insertion loss per MZI (dB)")
    ax.set_ylabel("test accuracy")
    ax.set_title("loss hurts through the activation, not the matrix")
    ax.legend(loc="lower left")

    ax = axes[1]
    band(ax, results["loss_clements_calibrated"],
         f"Clements, depth {results['clements_depth']}", PALETTE[0])
    band(ax, results["loss_reck_calibrated"],
         f"Reck, depth {results['reck_depth']}", PALETTE[1])
    ax.set_xlabel("insertion loss per MZI (dB)")
    ax.set_ylabel("test accuracy")
    ax.set_title("topology comparison after gain calibration")
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_loss.png"), bbox_inches="tight")
    plt.close(fig)


def figure_topology(outdir, n_modes=16):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, (name, spec) in zip(
        axes, [("Clements", clements_topology(n_modes)), ("Reck", reck_topology(n_modes))]
    ):
        counts = np.zeros(n_modes, dtype=int)
        for z in spec.mzis:
            counts[z.mode] += 1
            counts[z.mode + 1] += 1
        ax.bar(np.arange(n_modes), counts, color=PALETTE[0] if name == "Clements" else PALETTE[1])
        ax.set_xlabel("optical mode")
        ax.set_ylabel("MZIs traversed")
        ax.set_title(f"{name}: depth {spec.depth}, spread {counts.min()}-{counts.max()}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_path_length.png"), bbox_inches="tight")
    plt.close(fig)


def figure_budget(budget, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    keys = sorted(budget["curves"].keys())
    for ax, topology in zip(axes, ["clements", "reck"]):
        index = 0
        for key in keys:
            if not key.startswith(topology):
                continue
            rows = budget["curves"][key]
            x = np.array([r["mzi_loss_db"] for r in rows])
            mean = np.array([r["mean"] for r in rows])
            std = np.array([r["std"] for r in rows])
            label = key.split("_")[1]
            ax.plot(x, mean, "-o", color=PALETTE[index], markersize=3.2,
                    linewidth=1.5, label=f"launch {label}")
            ax.fill_between(x, mean - std, mean + std, color=PALETTE[index],
                            alpha=0.16, linewidth=0)
            index += 1
        ax.set_xlabel("insertion loss per MZI (dB)")
        ax.set_ylabel("test accuracy")
        ax.set_title(f"{topology}, depth {budget[f'{topology}_depth']} columns")
        ax.legend(loc="lower left")

    fig.suptitle(
        f"accuracy at fixed laser power, {budget['rate_ghz']} GHz, "
        f"{budget['fixed_db']} dB fixed coupling loss",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_link_budget.png"), bbox_inches="tight")
    plt.close(fig)


def figure_photons(budget, outdir):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for index, (key, rows) in enumerate(sorted(budget["curves"].items())):
        photons = np.array([max(r["photons"], 1e-3) for r in rows])
        mean = np.array([r["mean"] for r in rows])
        ax.plot(photons, mean, "-o", markersize=3.2, linewidth=1.5,
                color=PALETTE[index % len(PALETTE)], label=key.replace("_", " "))
    ax.set_xscale("log")
    ax.set_xlabel("photons per inference at the detector")
    ax.set_ylabel("test accuracy")
    ax.set_title("accuracy collapses with the photon budget")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig5_photons.png"), bbox_inches="tight")
    plt.close(fig)


def figure_insitu(results, outdir):
    rows = results["in_situ"]
    sigmas = sorted({r["phase_std"] for r in rows})
    before = [np.mean([r["before"] for r in rows if r["phase_std"] == s]) for s in sigmas]
    after = [np.mean([r["after"] for r in rows if r["phase_std"] == s]) for s in sigmas]
    before_err = [np.std([r["before"] for r in rows if r["phase_std"] == s]) for s in sigmas]
    after_err = [np.std([r["after"] for r in rows if r["phase_std"] == s]) for s in sigmas]

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    x = np.arange(len(sigmas))
    ax.bar(x - 0.19, before, 0.36, yerr=before_err, capsize=3,
           color=PALETTE[1], label="as fabricated")
    ax.bar(x + 0.19, after, 0.36, yerr=after_err, capsize=3,
           color=PALETTE[2], label="after in-situ calibration")
    ax.axhline(results["baseline_accuracy"], color=INK, linestyle="--",
               linewidth=1, label="ideal hardware")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\sigma$ = {s}" for s in sigmas])
    ax.set_ylabel("test accuracy")
    ax.set_title("retraining phases on the fabricated device")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig6_in_situ.png"), bbox_inches="tight")
    plt.close(fig)


def figure_scaling(results, outdir):
    entries = [e for e in results["scaling"] if e["critical_phase_std"] is not None]
    if len(entries) < 2:
        return
    modes = np.array([e["modes"] for e in entries], dtype=float)
    sigma = np.array([e["critical_phase_std"] for e in entries])
    depth = np.array([e["optical_depth"] for e in entries], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    for index, entry in enumerate(entries):
        rows = entry["curve"]
        ax.plot([r["value"] for r in rows], [r["mean"] for r in rows], "-o",
                markersize=3.0, linewidth=1.4,
                color=PALETTE[index % len(PALETTE)], label=f"{entry['modes']} modes")
    ax.set_xlabel("phase error std per shifter (rad)")
    ax.set_ylabel("test accuracy")
    ax.set_title("larger meshes are less tolerant")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    ax.plot(depth, sigma, "o", color=PALETTE[0], markersize=5)
    slope, intercept = np.polyfit(np.log(depth), np.log(sigma), 1)
    grid = np.linspace(depth.min(), depth.max(), 50)
    ax.plot(grid, np.exp(intercept) * grid**slope, "-", color=PALETTE[1],
            linewidth=1.4, label=f"fit exponent {slope:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("optical depth (columns)")
    ax.set_ylabel("tolerable phase error $\\sigma^*$ (rad)")
    ax.set_title("phase tolerance vs mesh depth")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig7_scaling.png"), bbox_inches="tight")
    plt.close(fig)


def figure_coupler(results, outdir):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    band(ax, results["coupler_transferred"], "splitting ratio error", PALETTE[3])
    ax.axhline(1.0 / results["n_classes"], color=INK, linestyle=":", linewidth=1)
    ax.set_xlabel("coupler angle error std (rad from $\\pi/4$)")
    ax.set_ylabel("test accuracy")
    ax.set_title("directional coupler fabrication error")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig8_coupler.png"), bbox_inches="tight")
    plt.close(fig)


def figure_theory(theory, outdir):
    rows = theory["laws"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    for index, topology in enumerate(["clements", "reck"]):
        subset = [r for r in rows if r["topology"] == topology]
        modes = np.array([r["modes"] for r in subset], dtype=float)
        ax.plot(modes, [r["phase_measured"] for r in subset], "o",
                color=PALETTE[index], markersize=5, label=f"{topology}, phase")
        ax.plot(modes, [r["coupler_measured"] for r in subset], "s",
                color=PALETTE[index], markersize=5, markerfacecolor="none",
                label=f"{topology}, coupler")
    grid = np.linspace(4, max(r["modes"] for r in rows), 200)
    sigma = theory["law_sigma"]
    ax.plot(grid, sigma * np.sqrt(grid), "-", color=INK, linewidth=1.2,
            label="$\\sigma\\sqrt{N}$")
    ax.plot(grid, sigma * np.sqrt(2 * (grid - 1)), "--", color=INK, linewidth=1.2,
            label="$\\sigma\\sqrt{2(N-1)}$")
    ax.set_xlabel("mesh size N")
    ax.set_ylabel(f"relative matrix error at $\\sigma$={sigma}")
    ax.set_title("first order error laws")
    ax.legend(fontsize=7, loc="upper left")

    ax = axes[1]
    ratios = ([r["phase_measured"] / r["phase_predicted"] for r in rows]
              + [r["coupler_measured"] / r["coupler_predicted"] for r in rows])
    modes = [r["modes"] for r in rows] * 2
    ax.plot(modes, ratios, "o", color=PALETTE[3], markersize=5)
    ax.axhline(1.0, color=INK, linewidth=1)
    ax.set_ylim(0.9, 1.1)
    ax.set_xlabel("mesh size N")
    ax.set_ylabel("measured / predicted")
    ax.set_title(f"agreement within {theory['law_max_deviation'] * 100:.1f} percent")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig9_error_laws.png"), bbox_inches="tight")
    plt.close(fig)


def figure_collapse(theory, outdir):
    entries = theory["scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for index, entry in enumerate(entries):
        color = PALETTE[index % len(PALETTE)]
        rows = entry["curve"]
        label = f"width {entry['width']} ({entry['n_mzis']} MZIs)"
        axes[0].plot([r["value"] for r in rows], [r["mean"] for r in rows], "-o",
                     color=color, markersize=3.0, linewidth=1.4, label=label)
        axes[1].plot([r["matrix_error"] for r in rows], [r["mean"] for r in rows], "-o",
                     color=color, markersize=3.0, linewidth=1.4, label=label)
    axes[0].set_xlabel("phase error std per shifter (rad)")
    axes[0].set_title("tolerance depends on mesh size")
    axes[1].set_xlabel("predicted relative matrix error")
    axes[1].set_title(
        f"rescaled by theory, spread {theory['matrix_error_spread']:.2f}x"
    )
    for ax in axes:
        ax.set_ylabel("test accuracy")
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig10_collapse.png"), bbox_inches="tight")
    plt.close(fig)


def figure_crosstalk(theory, outdir):
    rows = theory["crosstalk"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    ax.plot([r["value"] for r in rows], [r["matrix_error_raw"] for r in rows], "-o",
            color=PALETTE[1], markersize=3.2, linewidth=1.5, label="raw Frobenius")
    ax.plot([r["value"] for r in rows], [r["matrix_error"] for r in rows], "-o",
            color=PALETTE[0], markersize=3.2, linewidth=1.5, label="global phase removed")
    ax.set_xlabel("crosstalk coefficient $\\gamma$")
    ax.set_ylabel("relative matrix error")
    ax.set_title("most of the raw error is unobservable phase")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    recovery = theory["crosstalk_recovery"]
    x = np.arange(len(recovery))
    ax.bar(x - 0.19, [r["before"] for r in recovery], 0.36,
           color=PALETTE[1], label="uncalibrated")
    ax.bar(x + 0.19, [r["after"] for r in recovery], 0.36,
           color=PALETTE[2], label="after in-situ calibration")
    ax.axhline(theory["crosstalk_clean"], color=INK, linestyle="--", linewidth=1,
               label="ideal hardware")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\gamma$ = {r['crosstalk']}" for r in recovery])
    ax.set_ylabel("test accuracy")
    ax.set_title("crosstalk is deterministic and fully correctable")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig11_crosstalk.png"), bbox_inches="tight")
    plt.close(fig)


def figure_validation(validation, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    sizes = sorted(validation["split_distribution"].keys(), key=int)
    edges = np.linspace(0.0, 1.0, 41)
    centres = 0.5 * (edges[:-1] + edges[1:])
    for index, key in enumerate(sizes):
        counts = np.array(validation["split_distribution"][key]["histogram"], dtype=float)
        ax.plot(centres, counts / counts.sum(), "-", linewidth=1.5,
                color=PALETTE[index % len(PALETTE)], label=f"N = {key}")
    ax.set_yscale("log")
    ax.set_xlabel("splitting ratio the MZI must produce")
    ax.set_ylabel("fraction of MZIs")
    ax.set_title("Haar unitaries demand near cross state settings")
    ax.legend(fontsize=8)

    ax = axes[1]
    rows = validation["unreachable_fraction"]
    modes = [r["modes"] for r in rows]
    for index, delta in enumerate(validation["deltas"]):
        ax.plot(modes, [100 * r[str(delta)] for r in rows], "-o", markersize=4,
                linewidth=1.5, color=PALETTE[index % len(PALETTE)],
                label=f"$\\delta$ = {delta} rad")
    ax.set_xscale("log")
    ax.set_xlabel("mesh size N")
    ax.set_ylabel("percent of MZIs unreachable")
    ax.set_title("imperfect couplers cannot reach the cross state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig12_unreachable.png"), bbox_inches="tight")
    plt.close(fig)


def figure_achievable(validation, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    rows = validation["achievable"]
    deltas = sorted({r["delta"] for r in rows})
    for index, delta in enumerate(deltas):
        subset = sorted([r for r in rows if r["delta"] == delta], key=lambda r: r["modes"])
        modes = [r["modes"] for r in subset]
        color = PALETTE[index % len(PALETTE)]
        ax.plot(modes, [r["naive"] for r in subset], "-o", markersize=4,
                linewidth=1.5, color=color, label=f"$\\delta$ = {delta}")
        ax.plot(modes, [r["reoptimised"] for r in subset], "--s", markersize=4,
                linewidth=1.4, color=color, markerfacecolor="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mesh size N")
    ax.set_ylabel("relative matrix error")
    ax.set_title("solid: as decomposed.  dashed: after re-optimising")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    dac = validation["dac"]
    ax.plot([d["bits"] for d in dac], [d["mean"] for d in dac], "-o",
            color=PALETTE[0], markersize=4, linewidth=1.5)
    ax.axhline(validation["dac_clean"], color=INK, linestyle="--", linewidth=1,
               label="ideal drivers")
    ax.set_xlabel("phase shifter driver resolution (bits)")
    ax.set_ylabel("test accuracy")
    ax.set_title("6 bits is the floor, 8 gives margin")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig13_achievable_dac.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--outdir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    sweeps_path = os.path.join(args.results, "sweeps.json")
    budget_path = os.path.join(args.results, "budget.json")

    if os.path.exists(sweeps_path):
        with open(sweeps_path) as handle:
            results = json.load(handle)
        figure_phase(results, args.outdir)
        figure_loss(results, args.outdir)
        figure_insitu(results, args.outdir)
        figure_scaling(results, args.outdir)
        figure_coupler(results, args.outdir)
    theory_path = os.path.join(args.results, "theory.json")
    if os.path.exists(theory_path):
        with open(theory_path) as handle:
            theory = json.load(handle)
        figure_theory(theory, args.outdir)
        figure_collapse(theory, args.outdir)
        figure_crosstalk(theory, args.outdir)
    validation_path = os.path.join(args.results, "validation.json")
    if os.path.exists(validation_path):
        with open(validation_path) as handle:
            validation = json.load(handle)
        figure_validation(validation, args.outdir)
        figure_achievable(validation, args.outdir)
    figure_topology(args.outdir)
    if os.path.exists(budget_path):
        with open(budget_path) as handle:
            budget = json.load(handle)
        figure_budget(budget, args.outdir)
        figure_photons(budget, args.outdir)

    print("figures written to", args.outdir)


if __name__ == "__main__":
    main()
