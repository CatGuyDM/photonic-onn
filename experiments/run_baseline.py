import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from photonic import OpticalNetwork, load_dataset, train, transfer_dense_to_mesh
from photonic.storage import save_network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="digits")
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topology", default="clements")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    dataset = load_dataset(args.dataset, n_modes=args.modes, seed=args.seed)
    dims = [args.modes, args.hidden, dataset.n_classes]

    print(f"dataset={dataset.name} modes={args.modes} "
          f"train={len(dataset.x_train)} test={len(dataset.x_test)}")
    print(f"architecture {dims} topology={args.topology}")

    print("\ntraining digital reference")
    digital = OpticalNetwork(dims, np.random.default_rng(args.seed), parameterization="dense")
    train(digital, dataset, epochs=args.epochs, lr=args.lr, seed=args.seed, eval_every=20)
    digital_accuracy = digital.evaluate(dataset.x_test, dataset.y_test)

    print("\nmapping weights onto the mesh")
    transferred = OpticalNetwork(
        dims, np.random.default_rng(args.seed), parameterization="mesh", topology=args.topology
    )
    transfer_dense_to_mesh(digital, transferred)
    transferred_accuracy = transferred.evaluate(dataset.x_test, dataset.y_test)
    mismatch = max(
        float(np.abs(a.matrix() - b.matrix()).max())
        for a, b in zip(digital.layers, transferred.layers)
    )
    print(f"decomposition mismatch {mismatch:.2e}")
    print(f"digital {digital_accuracy:.4f} -> photonic {transferred_accuracy:.4f}")

    print("\ntraining directly on mesh phases")
    native = OpticalNetwork(
        dims, np.random.default_rng(args.seed + 1), parameterization="mesh", topology=args.topology
    )
    train(native, dataset, epochs=args.epochs, lr=args.lr, seed=args.seed, eval_every=20)
    native_accuracy = native.evaluate(dataset.x_test, dataset.y_test)

    save_network(transferred, os.path.join(args.outdir, "transferred.npz"))
    save_network(native, os.path.join(args.outdir, "native.npz"))

    summary = {
        "dataset": dataset.name,
        "dims": dims,
        "topology": args.topology,
        "n_mzis": transferred.n_mzis,
        "optical_depth": transferred.optical_depth,
        "digital_accuracy": digital_accuracy,
        "transferred_accuracy": transferred_accuracy,
        "native_accuracy": native_accuracy,
        "decomposition_mismatch": mismatch,
    }
    with open(os.path.join(args.outdir, "baseline.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    print(f"\nMZIs {transferred.n_mzis}  optical depth {transferred.optical_depth} columns")
    print(f"native mesh training {native_accuracy:.4f}")


if __name__ == "__main__":
    main()
