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
from photonic.mzi import NOMINAL_KAPPA
from photonic.theory import mesh_coupler_error, phase_invariant_distance

DAC_BITS = [12, 10, 9, 8, 7, 6, 5, 4, 3]


def required_split_ratios(n_modes, samples, rng, decompose=clements):
    values = []
    for _ in range(samples):
        spec = decompose(haar_unitary(n_modes, rng))
        values.append(np.sin(spec.thetas() / 2.0) ** 2)
    return np.concatenate(values)


def reachable_floor(delta):
    return float(np.cos(2.0 * NOMINAL_KAPPA + 2.0 * delta) ** 2)


def fit_unitary(mesh, target, kappa1, kappa2, steps=400, lr=0.05):
    params = {
        "theta": mesh.theta.copy(),
        "phi": mesh.phi.copy(),
        "output_phase": mesh.output_phase.copy(),
    }
    moment1 = {k: np.zeros_like(v) for k, v in params.items()}
    moment2 = {k: np.zeros_like(v) for k, v in params.items()}
    device = {
        "dtheta": np.zeros(mesh.n_mzis),
        "dphi": np.zeros(mesh.n_mzis),
        "dpsi": np.zeros(mesh.n_modes),
        "kappa1": kappa1,
        "kappa2": kappa2,
        "mzi_amp": 1.0,
        "bypass_amp": 1.0,
        "crosstalk": 0.0,
        "dac_bits": 0,
    }
    best = np.inf
    for step in range(steps):
        mesh.theta = params["theta"]
        mesh.phi = params["phi"]
        mesh.output_phase = params["output_phase"]
        cache = {}
        realized = mesh.matrix(device, cache)
        residual = realized - target
        best = min(best, float(np.linalg.norm(residual)))
        grads = mesh.vjp(residual, cache)
        for key in params:
            g = grads[key]
            moment1[key] = 0.9 * moment1[key] + 0.1 * g
            moment2[key] = 0.999 * moment2[key] + 0.001 * g * g
            m = moment1[key] / (1 - 0.9 ** (step + 1))
            v = moment2[key] / (1 - 0.999 ** (step + 1))
            params[key] = params[key] - lr * m / (np.sqrt(v) + 1e-8)
    return best / np.linalg.norm(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="*", default=[4, 8, 16, 32])
    parser.add_argument("--dist-sizes", type=int, nargs="*", default=[8, 16, 32, 64])
    parser.add_argument("--deltas", type=float, nargs="*", default=[0.01, 0.02, 0.05, 0.1])
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--fits", type=int, default=4)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    start = time.time()
    rng = np.random.default_rng(args.seed)
    results = {"deltas": args.deltas}

    print("required MZI splitting ratios for Haar random unitaries")
    distribution = {}
    for n in args.dist_sizes:
        values = required_split_ratios(n, args.samples, rng)
        distribution[str(n)] = {
            "median": float(np.median(values)),
            "quantiles": [float(np.quantile(values, q)) for q in [0.05, 0.25, 0.5, 0.75, 0.95]],
            "histogram": np.histogram(values, bins=40, range=(0.0, 1.0))[0].tolist(),
        }
        print(f"  N={n:<3d} median required split {np.median(values):.4f}"
              f"   fraction below 0.01: {float(np.mean(values < 0.01)):.4f}")
    results["split_distribution"] = distribution

    print("\nfraction of MZIs demanding a setting the couplers cannot reach")
    unreachable = []
    for n in args.dist_sizes:
        values = required_split_ratios(n, args.samples, rng)
        row = {"modes": n}
        for delta in args.deltas:
            row[str(delta)] = float(np.mean(values < reachable_floor(delta)))
        unreachable.append(row)
        print(f"  N={n:<3d} " + "  ".join(
            f"delta={d}: {row[str(d)] * 100:5.2f}%" for d in args.deltas
        ))
    results["unreachable_fraction"] = unreachable
    results["reachable_floor"] = {str(d): reachable_floor(d) for d in args.deltas}

    print("\nbest achievable matrix error after re-optimising the phases")
    achievable = []
    for n in args.sizes:
        for delta in args.deltas:
            naive, fitted = [], []
            for _ in range(args.fits):
                target = haar_unitary(n, rng)
                mesh = Mesh(clements(target))
                k1 = np.full(mesh.n_mzis, NOMINAL_KAPPA + delta)
                k2 = np.full(mesh.n_mzis, NOMINAL_KAPPA + delta)
                device = {
                    "dtheta": np.zeros(mesh.n_mzis), "dphi": np.zeros(mesh.n_mzis),
                    "dpsi": np.zeros(mesh.n_modes), "kappa1": k1, "kappa2": k2,
                    "mzi_amp": 1.0, "bypass_amp": 1.0, "crosstalk": 0.0, "dac_bits": 0,
                }
                naive.append(
                    phase_invariant_distance(mesh.matrix(device), target)
                    / np.linalg.norm(target)
                )
                fitted.append(fit_unitary(mesh, target, k1, k2, args.steps))
            entry = {
                "modes": n,
                "delta": delta,
                "naive": float(np.mean(naive)),
                "reoptimised": float(np.mean(fitted)),
                "first_order": float(mesh_coupler_error(n, delta)),
            }
            achievable.append(entry)
            print(f"  N={n:<3d} delta={delta:<5.3g} naive {entry['naive']:.4f}"
                  f"  re-optimised {entry['reoptimised']:.4f}"
                  f"  first order {entry['first_order']:.4f}")
    results["achievable"] = achievable

    print("\nphase shifter driver resolution")
    dataset = load_dataset("digits", n_modes=16, seed=args.seed)
    dims = [16, 24, dataset.n_classes]
    digital = OpticalNetwork(dims, np.random.default_rng(args.seed), parameterization="dense")
    train(digital, dataset, epochs=args.epochs, lr=args.lr, seed=args.seed,
          verbose=False, eval_every=10**6)
    net = OpticalNetwork(dims, np.random.default_rng(args.seed), parameterization="mesh")
    transfer_dense_to_mesh(digital, net)
    clean = net.evaluate(dataset.x_test, dataset.y_test)
    dac = []
    for bits in DAC_BITS:
        mean, _, _ = monte_carlo_accuracy(net, dataset, Imperfections(dac_bits=bits), 1, args.seed)
        step = 2.0 * np.pi / (2**bits)
        dac.append({
            "bits": bits,
            "step": step,
            "rms": step / np.sqrt(12.0),
            "mean": mean,
        })
        print(f"  {bits:2d} bits  step {step:.4f} rad  rms {step / np.sqrt(12):.4f}"
              f"  accuracy {mean:.4f}")
    results["dac"] = dac
    results["dac_clean"] = clean
    results["runtime_seconds"] = time.time() - start

    with open(os.path.join(args.outdir, "validation.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {os.path.join(args.outdir, 'validation.json')} "
          f"in {results['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
