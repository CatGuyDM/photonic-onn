import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from photonic import Imperfections, OpticalNetwork, load_dataset, monte_carlo_accuracy, train
from photonic import transfer_dense_to_mesh
from photonic.budget import detected_photons, energy_per_inference_pj, link_loss_db

LOSS_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def build(dataset, dims, topology, epochs, lr, seed):
    digital = OpticalNetwork(dims, np.random.default_rng(seed), parameterization="dense")
    train(digital, dataset, epochs=epochs, lr=lr, seed=seed, verbose=False, eval_every=10**6)
    mesh = OpticalNetwork(
        dims, np.random.default_rng(seed), parameterization="mesh", topology=topology
    )
    return transfer_dense_to_mesh(digital, mesh)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="digits")
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate-ghz", type=float, default=10.0)
    parser.add_argument("--fixed-db", type=float, default=6.0)
    parser.add_argument("--powers-mw", type=float, nargs="*", default=[0.1, 1.0, 10.0])
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    dataset = load_dataset(args.dataset, n_modes=args.modes, seed=args.seed)
    dims = [args.modes, args.hidden, dataset.n_classes]

    networks = {
        "clements": build(dataset, dims, "clements", args.epochs, args.lr, args.seed),
        "reck": build(dataset, dims, "reck", args.epochs, args.lr, args.seed),
    }

    results = {
        "dims": dims,
        "rate_ghz": args.rate_ghz,
        "fixed_db": args.fixed_db,
        "energy_per_inference_pj": {
            str(p): energy_per_inference_pj(p, args.rate_ghz) for p in args.powers_mw
        },
        "curves": {},
    }

    for topology, network in networks.items():
        depth = network.optical_depth
        clean = network.evaluate(dataset.x_test, dataset.y_test)
        results[f"{topology}_depth"] = depth
        results[f"{topology}_clean_accuracy"] = clean
        print(f"\n{topology}: depth {depth} columns, clean accuracy {clean:.4f}")

        for power in args.powers_mw:
            rows = []
            print(f"  launch {power} mW at {args.rate_ghz} GHz")
            for loss in LOSS_GRID:
                photons = detected_photons(
                    loss, depth, power, args.rate_ghz, args.fixed_db
                )
                imperfections = Imperfections(
                    mzi_loss_db=loss, detector_photons=max(photons, 1.0)
                )
                mean, std, _ = monte_carlo_accuracy(
                    network, dataset, imperfections, args.trials, args.seed, calibrate=True
                )
                rows.append({
                    "mzi_loss_db": loss,
                    "total_loss_db": link_loss_db(loss, depth, args.fixed_db),
                    "photons": photons,
                    "mean": mean,
                    "std": std,
                })
                print(f"    {loss:<5.2f} dB/MZI  total {rows[-1]['total_loss_db']:6.1f} dB  "
                      f"photons {photons:10.3g}  accuracy {mean:.4f} +- {std:.4f}")
            results["curves"][f"{topology}_{power}mW"] = rows

    with open(os.path.join(args.outdir, "budget.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nwrote {os.path.join(args.outdir, 'budget.json')}")


if __name__ == "__main__":
    main()
