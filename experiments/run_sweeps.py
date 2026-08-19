import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from photonic.theory import relative_matrix_error
from photonic import (
    Imperfections,
    OpticalNetwork,
    load_dataset,
    monte_carlo_accuracy,
    train,
    transfer_dense_to_mesh,
)

PHASE_GRID = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
COUPLER_GRID = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15]
LOSS_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
PHOTON_GRID = [1e6, 1e5, 3e4, 1e4, 3e3, 1e3, 3e2, 1e2]
RETENTION = 0.9


def build_transferred(dataset, dims, topology, epochs, lr, seed):
    digital = OpticalNetwork(dims, np.random.default_rng(seed), parameterization="dense")
    train(digital, dataset, epochs=epochs, lr=lr, seed=seed, verbose=False, eval_every=10**6)
    mesh = OpticalNetwork(
        dims, np.random.default_rng(seed), parameterization="mesh", topology=topology
    )
    transfer_dense_to_mesh(digital, mesh)
    return mesh


def build_native(dataset, dims, epochs, lr, seed, imperfections=None):
    net = OpticalNetwork(dims, np.random.default_rng(seed), parameterization="mesh")
    train(net, dataset, epochs=epochs, lr=lr, seed=seed, imperfections=imperfections,
          verbose=False, eval_every=10**6)
    return net


def matrix_fidelity(network, imperfections, trials, seed, calibrate=False):
    rng = np.random.default_rng(seed)
    ideal = [layer.matrix() for layer in network.layers]
    errors = []
    for _ in range(trials):
        devices = network.sample_devices(imperfections, rng)
        realized = network.matrices(devices, None, calibrate)
        errors.append(relative_matrix_error(realized, ideal))
    return float(np.mean(errors))


def sweep(network, dataset, grid, factory, trials, seed, fidelity=False, calibrate=False):
    rows = []
    for value in grid:
        imperfections = factory(value)
        mean, std, _ = monte_carlo_accuracy(
            network, dataset, imperfections, trials, seed, calibrate
        )
        row = {"value": value, "mean": mean, "std": std}
        if fidelity:
            row["matrix_error"] = matrix_fidelity(network, imperfections, trials, seed, calibrate)
        rows.append(row)
        suffix = f"   matrix error {row['matrix_error']:.4f}" if fidelity else ""
        print(f"    {value:<9.4g} accuracy {mean:.4f} +- {std:.4f}{suffix}")
    return rows


def critical_value(rows, baseline, n_classes, retention=RETENTION):
    chance = 1.0 / n_classes
    target = chance + retention * (baseline - chance)
    previous = None
    for row in rows:
        if row["mean"] < target and previous is not None:
            span = previous["mean"] - row["mean"]
            if span <= 0:
                return row["value"]
            weight = (previous["mean"] - target) / span
            return float(previous["value"] + weight * (row["value"] - previous["value"]))
        previous = row
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="digits")
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inject", type=float, default=0.1)
    parser.add_argument("--scaling-modes", type=int, nargs="*", default=[8, 12, 16, 24, 32])
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    start = time.time()
    dataset = load_dataset(args.dataset, n_modes=args.modes, seed=args.seed)
    dims = [args.modes, args.hidden, dataset.n_classes]
    classes = dataset.n_classes
    results = {
        "dims": dims,
        "trials": args.trials,
        "dataset": dataset.name,
        "n_classes": classes,
        "retention": RETENTION,
        "injected_phase_std": args.inject,
    }

    print("training reference models")
    clements_net = build_transferred(dataset, dims, "clements", args.epochs, args.lr, args.seed)
    reck_net = build_transferred(dataset, dims, "reck", args.epochs, args.lr, args.seed)
    native_net = build_native(dataset, dims, args.epochs, args.lr, args.seed + 3)
    robust_net = build_native(dataset, dims, args.epochs, args.lr, args.seed + 5,
                              Imperfections(phase_std=args.inject))

    baseline = clements_net.evaluate(dataset.x_test, dataset.y_test)
    reck_baseline = reck_net.evaluate(dataset.x_test, dataset.y_test)
    native_baseline = native_net.evaluate(dataset.x_test, dataset.y_test)
    robust_baseline = robust_net.evaluate(dataset.x_test, dataset.y_test)

    results.update({
        "baseline_accuracy": baseline,
        "reck_baseline_accuracy": reck_baseline,
        "native_baseline_accuracy": native_baseline,
        "robust_baseline_accuracy": robust_baseline,
        "clements_depth": clements_net.optical_depth,
        "reck_depth": reck_net.optical_depth,
        "n_mzis": clements_net.n_mzis,
    })
    print(f"  transferred {baseline:.4f}  native {native_baseline:.4f}  "
          f"noise-aware {robust_baseline:.4f}")
    print(f"  clements depth {clements_net.optical_depth}  reck depth {reck_net.optical_depth}"
          f"  mzis {clements_net.n_mzis}")

    print("\nphase noise, transferred weights")
    results["phase_transferred"] = sweep(
        clements_net, dataset, PHASE_GRID, lambda v: Imperfections(phase_std=v),
        args.trials, args.seed, fidelity=True
    )

    print("\nphase noise, trained on phases without noise")
    results["phase_native"] = sweep(
        native_net, dataset, PHASE_GRID, lambda v: Imperfections(phase_std=v),
        args.trials, args.seed
    )

    print(f"\nphase noise, noise-aware training at sigma {args.inject}")
    results["phase_robust"] = sweep(
        robust_net, dataset, PHASE_GRID, lambda v: Imperfections(phase_std=v),
        args.trials, args.seed
    )

    print("\ncoupler splitting error")
    results["coupler_transferred"] = sweep(
        clements_net, dataset, COUPLER_GRID, lambda v: Imperfections(coupler_std=v),
        args.trials, args.seed, fidelity=True
    )

    print("\nloss, clements, no gain calibration")
    results["loss_clements_raw"] = sweep(
        clements_net, dataset, LOSS_GRID, lambda v: Imperfections(mzi_loss_db=v),
        args.trials, args.seed
    )

    print("\nloss, clements, balanced bypass, no gain calibration")
    results["loss_balanced_raw"] = sweep(
        clements_net, dataset, LOSS_GRID,
        lambda v: Imperfections(mzi_loss_db=v, bypass_loss_db=v), args.trials, args.seed
    )

    print("\nloss, clements, balanced bypass, gain calibrated")
    results["loss_balanced_calibrated"] = sweep(
        clements_net, dataset, LOSS_GRID,
        lambda v: Imperfections(mzi_loss_db=v, bypass_loss_db=v), args.trials, args.seed,
        calibrate=True
    )

    print("\nloss, clements, unbalanced bypass, gain calibrated")
    results["loss_clements_calibrated"] = sweep(
        clements_net, dataset, LOSS_GRID, lambda v: Imperfections(mzi_loss_db=v),
        args.trials, args.seed, calibrate=True
    )

    print("\nloss, reck, unbalanced bypass, gain calibrated")
    results["loss_reck_calibrated"] = sweep(
        reck_net, dataset, LOSS_GRID, lambda v: Imperfections(mzi_loss_db=v),
        args.trials, args.seed, calibrate=True
    )

    print("\ndetector shot noise")
    results["shot_noise"] = sweep(
        clements_net, dataset, PHOTON_GRID, lambda v: Imperfections(detector_photons=v),
        args.trials, args.seed
    )

    print("\nin-situ calibration on a single fabricated device")
    insitu = []
    for sigma in [0.05, 0.1, 0.2]:
        for trial in range(4):
            imperfections = Imperfections(phase_std=sigma)
            fresh = build_transferred(dataset, dims, "clements", args.epochs, args.lr, args.seed)
            device = fresh.sample_devices(imperfections, np.random.default_rng(100 + trial))
            before = fresh.evaluate(dataset.x_test, dataset.y_test, device)
            train(fresh, dataset, epochs=25, lr=args.lr / 3, seed=trial,
                  fixed_device=device, verbose=False, eval_every=10**6)
            after = fresh.evaluate(dataset.x_test, dataset.y_test, device)
            insitu.append({"trial": trial, "phase_std": sigma, "before": before, "after": after})
            print(f"    sigma {sigma} trial {trial}: {before:.4f} -> {after:.4f}")
    results["in_situ"] = insitu

    print("\nmesh size scaling of phase noise tolerance")
    scaling = []
    for n in args.scaling_modes:
        ds = load_dataset(args.dataset, n_modes=n, seed=args.seed)
        local_dims = [n, n, ds.n_classes]
        net = build_transferred(ds, local_dims, "clements", args.epochs, args.lr, args.seed)
        clean = net.evaluate(ds.x_test, ds.y_test)
        rows = sweep(net, ds, PHASE_GRID, lambda v: Imperfections(phase_std=v),
                     max(8, args.trials // 2), args.seed)
        sigma_star = critical_value(rows, clean, ds.n_classes)
        scaling.append({
            "modes": n,
            "dims": local_dims,
            "n_mzis": net.n_mzis,
            "optical_depth": net.optical_depth,
            "clean_accuracy": clean,
            "critical_phase_std": sigma_star,
            "curve": rows,
        })
        print(f"  modes {n}: clean {clean:.4f}  mzis {net.n_mzis}"
              f"  depth {net.optical_depth}  sigma* {sigma_star}")
    results["scaling"] = scaling

    results["critical"] = {
        "phase_transferred": critical_value(results["phase_transferred"], baseline, classes),
        "phase_native": critical_value(results["phase_native"], native_baseline, classes),
        "phase_robust": critical_value(results["phase_robust"], robust_baseline, classes),
        "coupler": critical_value(results["coupler_transferred"], baseline, classes),
        "loss_clements_raw": critical_value(results["loss_clements_raw"], baseline, classes),
        "loss_balanced_raw": critical_value(results["loss_balanced_raw"], baseline, classes),
        "loss_clements_calibrated": critical_value(
            results["loss_clements_calibrated"], baseline, classes
        ),
        "loss_reck_calibrated": critical_value(
            results["loss_reck_calibrated"], reck_baseline, classes
        ),
    }
    results["runtime_seconds"] = time.time() - start

    with open(os.path.join(args.outdir, "sweeps.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {os.path.join(args.outdir, 'sweeps.json')} "
          f"in {results['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
