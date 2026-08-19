import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from photonic import (
    Imperfections,
    Mesh,
    OpticalNetwork,
    clements,
    haar_unitary,
    load_dataset,
    monte_carlo_accuracy,
    reck,
    train,
    transfer_dense_to_mesh,
)
from photonic.mesh import sample_device
from photonic.theory import (
    mesh_coupler_error,
    mesh_phase_error,
    network_phase_error,
    relative_matrix_error,
)

PHASE_GRID = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3]
CROSSTALK_GRID = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]


def verify_laws(sizes, trials, sigma, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for name, decompose in [("clements", clements), ("reck", reck)]:
            mesh = Mesh(decompose(haar_unitary(n, rng)))
            ideal = mesh.matrix()
            reference = np.linalg.norm(ideal)
            phase, coupler = [], []
            for _ in range(trials):
                device = sample_device(mesh, Imperfections(phase_std=sigma), rng)
                phase.append(np.linalg.norm(mesh.matrix(device) - ideal) / reference)
                device = sample_device(mesh, Imperfections(coupler_std=sigma), rng)
                coupler.append(np.linalg.norm(mesh.matrix(device) - ideal) / reference)
            rows.append({
                "modes": n,
                "topology": name,
                "n_mzis": mesh.n_mzis,
                "depth": mesh.depth,
                "phase_measured": float(np.mean(phase)),
                "phase_predicted": float(mesh_phase_error(n, sigma)),
                "coupler_measured": float(np.mean(coupler)),
                "coupler_predicted": float(mesh_coupler_error(n, sigma)),
            })
            row = rows[-1]
            print(f"  N={n:<3d} {name:<9s} phase {row['phase_measured']:.5f} vs "
                  f"{row['phase_predicted']:.5f} ({row['phase_measured']/row['phase_predicted']:.3f})"
                  f"   coupler {row['coupler_measured']:.5f} vs "
                  f"{row['coupler_predicted']:.5f} "
                  f"({row['coupler_measured']/row['coupler_predicted']:.3f})")
    return rows


def build(dataset, dims, epochs, lr, seed, topology="clements"):
    digital = OpticalNetwork(dims, np.random.default_rng(seed), parameterization="dense")
    train(digital, dataset, epochs=epochs, lr=lr, seed=seed, verbose=False, eval_every=10**6)
    mesh = OpticalNetwork(
        dims, np.random.default_rng(seed), parameterization="mesh", topology=topology
    )
    return transfer_dense_to_mesh(digital, mesh)


def critical(rows, clean, n_classes, retention=0.9, key="value"):
    chance = 1.0 / n_classes
    target = chance + retention * (clean - chance)
    previous = None
    for row in rows:
        if row["mean"] < target and previous is not None:
            span = previous["mean"] - row["mean"]
            if span <= 0:
                return float(row[key])
            weight = (previous["mean"] - target) / span
            return float(previous[key] + weight * (row[key] - previous[key]))
        previous = row
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="digits")
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--widths", type=int, nargs="*", default=[12, 16, 24, 32, 48, 64])
    parser.add_argument("--law-sizes", type=int, nargs="*", default=[4, 8, 16, 24, 32, 48, 64])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    start = time.time()
    results = {"law_sigma": 0.01, "trials": args.trials, "seeds": args.seeds}

    print("first order error laws versus Monte Carlo")
    results["laws"] = verify_laws(args.law_sizes, 60, 0.01, args.seed)
    ratios = [r["phase_measured"] / r["phase_predicted"] for r in results["laws"]]
    ratios += [r["coupler_measured"] / r["coupler_predicted"] for r in results["laws"]]
    results["law_max_deviation"] = float(np.max(np.abs(np.array(ratios) - 1.0)))
    print(f"  worst deviation from theory {results['law_max_deviation'] * 100:.1f} percent")

    dataset = load_dataset(args.dataset, n_modes=args.modes, seed=args.seed)
    classes = dataset.n_classes

    print("\ncontrolled width scaling, task held fixed")
    scaling = []
    for width in args.widths:
        dims = [args.modes, width, classes]
        curves, cleans = [], []
        for s in range(args.seeds):
            net = build(dataset, dims, args.epochs, args.lr, args.seed + s)
            clean = net.evaluate(dataset.x_test, dataset.y_test)
            rows = []
            for sigma in PHASE_GRID:
                mean, std, _ = monte_carlo_accuracy(
                    net, dataset, Imperfections(phase_std=sigma), args.trials, args.seed + s
                )
                rows.append({
                    "value": sigma,
                    "mean": mean,
                    "std": std,
                    "matrix_error": float(network_phase_error(net, sigma)),
                })
            curves.append(rows)
            cleans.append(clean)

        merged = []
        for i, sigma in enumerate(PHASE_GRID):
            values = [c[i]["mean"] for c in curves]
            merged.append({
                "value": sigma,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "matrix_error": float(np.mean([c[i]["matrix_error"] for c in curves])),
            })
        reference = build(dataset, dims, args.epochs, args.lr, args.seed)
        entry = {
            "width": width,
            "dims": dims,
            "n_mzis": reference.n_mzis,
            "optical_depth": reference.optical_depth,
            "clean_accuracy": float(np.mean(cleans)),
            "clean_std": float(np.std(cleans)),
            "critical_sigma": critical(merged, float(np.mean(cleans)), classes),
            "critical_matrix_error": critical(
                merged, float(np.mean(cleans)), classes, key="matrix_error"
            ),
            "curve": merged,
        }
        scaling.append(entry)
        print(f"  width {width:<3d} mzis {entry['n_mzis']:<5d} depth {entry['optical_depth']:<4d}"
              f" clean {entry['clean_accuracy']:.4f}+-{entry['clean_std']:.4f}"
              f"  sigma* {entry['critical_sigma']:.4f}"
              f"  matrix error* {entry['critical_matrix_error']:.4f}")
    results["scaling"] = scaling

    valid = [e for e in scaling if e["critical_sigma"] is not None]
    depth = np.array([e["optical_depth"] for e in valid], dtype=float)
    sigma_star = np.array([e["critical_sigma"] for e in valid])
    error_star = np.array([e["critical_matrix_error"] for e in valid])
    results["sigma_exponent"] = float(np.polyfit(np.log(depth), np.log(sigma_star), 1)[0])
    results["matrix_error_spread"] = float(error_star.max() / error_star.min())
    print(f"  sigma* scales as depth^{results['sigma_exponent']:.3f}")
    print(f"  tolerable matrix error varies by only {results['matrix_error_spread']:.2f}x")

    print("\nthermal crosstalk between neighbouring heaters")
    dims = [args.modes, 24, classes]
    net = build(dataset, dims, args.epochs, args.lr, args.seed)
    clean = net.evaluate(dataset.x_test, dataset.y_test)
    crosstalk = []
    for gamma in CROSSTALK_GRID:
        imperfections = Imperfections(crosstalk=gamma)
        mean, std, _ = monte_carlo_accuracy(net, dataset, imperfections, 1, args.seed)
        devices = net.sample_devices(imperfections, np.random.default_rng(args.seed))
        ideal = [layer.matrix() for layer in net.layers]
        realized = net.matrices(devices)
        crosstalk.append({
            "value": gamma,
            "mean": mean,
            "std": std,
            "matrix_error": relative_matrix_error(realized, ideal, True),
            "matrix_error_raw": relative_matrix_error(realized, ideal, False),
        })
        print(f"  gamma {gamma:<6.3f} accuracy {mean:.4f}  "
              f"error {crosstalk[-1]['matrix_error']:.4f} "
              f"(raw {crosstalk[-1]['matrix_error_raw']:.4f})")
    results["crosstalk"] = crosstalk
    results["crosstalk_clean"] = clean

    print("\nin-situ calibration against deterministic crosstalk")
    recovery = []
    for gamma in [0.02, 0.05, 0.12]:
        fresh = build(dataset, dims, args.epochs, args.lr, args.seed)
        imperfections = Imperfections(crosstalk=gamma)
        device = fresh.sample_devices(imperfections, np.random.default_rng(args.seed))
        before = fresh.evaluate(dataset.x_test, dataset.y_test, device)
        train(fresh, dataset, epochs=30, lr=args.lr / 3, seed=args.seed,
              fixed_device=device, verbose=False, eval_every=10**6)
        after = fresh.evaluate(dataset.x_test, dataset.y_test, device)
        recovery.append({"crosstalk": gamma, "before": before, "after": after})
        print(f"  gamma {gamma}: {before:.4f} -> {after:.4f}")
    results["crosstalk_recovery"] = recovery
    results["runtime_seconds"] = time.time() - start

    with open(os.path.join(args.outdir, "theory.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {os.path.join(args.outdir, 'theory.json')} "
          f"in {results['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
