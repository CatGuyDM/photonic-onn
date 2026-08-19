import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from photonic import (
    Imperfections,
    Mesh,
    OpticalNetwork,
    clements,
    clements_topology,
    haar_unitary,
    reck,
    reck_topology,
    reconstruct,
    transfer_dense_to_mesh,
)
from photonic.mzi import mzi_matrix

TOLERANCE = 1e-10
FAILURES = []


def check(name, value, limit=TOLERANCE):
    ok = value < limit
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name:52s} {value:.3e}")
    if not ok:
        FAILURES.append(name)


def test_mzi_unitarity():
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        theta, phi = rng.uniform(0, 2 * np.pi, 2)
        m = mzi_matrix(theta, phi)
        worst = max(worst, np.abs(m.conj().T @ m - np.eye(2)).max())
    check("mzi block is unitary", worst)


def test_decomposition_exactness():
    rng = np.random.default_rng(4)
    for name, fn in [("clements", clements), ("reck", reck)]:
        worst = 0.0
        for n in [2, 3, 5, 8, 12]:
            u = haar_unitary(n, rng)
            worst = max(worst, np.abs(reconstruct(fn(u)) - u).max())
        check(f"{name} reconstructs random unitaries", worst, 1e-11)


def test_decomposition_edge_cases():
    worst = 0.0
    for n in [4, 6]:
        for u in [np.eye(n, dtype=complex), np.roll(np.eye(n, dtype=complex), 1, axis=0)]:
            worst = max(worst, np.abs(reconstruct(clements(u)) - u).max())
            worst = max(worst, np.abs(reconstruct(reck(u)) - u).max())
    check("decompositions handle identity and permutation", worst, 1e-11)


def test_mesh_depth():
    errors = 0
    for n in [4, 8, 16, 21]:
        errors += abs(clements_topology(n).depth - n)
        errors += abs(reck_topology(n).depth - (2 * n - 3))
        errors += abs(clements_topology(n).n_mzis - n * (n - 1) // 2)
        errors += abs(reck_topology(n).n_mzis - n * (n - 1) // 2)
    check("mesh depth and MZI count match theory", float(errors))


def test_mesh_vjp():
    rng = np.random.default_rng(5)
    n = 6
    mesh = Mesh(clements(haar_unitary(n, rng)))
    target = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))

    def loss():
        return float(np.real(np.sum(np.conj(target) * mesh.matrix())))

    cache = {}
    mesh.matrix(cache=cache)
    grads = mesh.vjp(0.5 * target, cache)

    worst = 0.0
    eps = 1e-6
    for key, array in [
        ("theta", mesh.theta),
        ("phi", mesh.phi),
        ("output_phase", mesh.output_phase),
    ]:
        numeric = np.zeros_like(array)
        for i in range(len(array)):
            saved = array[i]
            array[i] = saved + eps
            up = loss()
            array[i] = saved - eps
            down = loss()
            array[i] = saved
            numeric[i] = (up - down) / (2 * eps)
        worst = max(worst, np.abs(numeric - grads[key]).max())
    check("mesh vjp matches finite differences", worst, 1e-6)


def _network_gradient_check(parameterization, activation, imperfect):
    rng = np.random.default_rng(7)
    net = OpticalNetwork(
        [5, 5, 4], rng, parameterization=parameterization, activation=activation
    )
    x = rng.normal(size=(6, 5))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = rng.integers(0, 4, 6)

    imperfections = None
    devices = None
    if imperfect:
        imperfections = Imperfections(
            phase_std=0.05, coupler_std=0.03, mzi_loss_db=0.2, bypass_loss_db=0.05,
            crosstalk=0.04
        )
        devices = net.sample_devices(imperfections, np.random.default_rng(11))

    def loss_only():
        logits, _ = net.forward(x, devices)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))

    net.loss_and_grad(x, y, devices)
    analytic = {k: np.array(v) for k, v in net.gradient_dict().items()}
    params = net.parameter_dict()

    worst = 0.0
    eps = 1e-6
    for key, array in params.items():
        flat = array.reshape(-1)
        numeric = np.zeros_like(flat)
        for i in range(len(flat)):
            saved = flat[i]
            flat[i] = saved + eps
            up = loss_only()
            flat[i] = saved - eps
            down = loss_only()
            flat[i] = saved
            numeric[i] = (up - down) / (2 * eps)
        worst = max(worst, np.abs(numeric - analytic[key].reshape(-1)).max())
    return worst


def test_network_gradients():
    for parameterization in ["dense", "mesh"]:
        for activation in ["modrelu", "saturable"]:
            worst = _network_gradient_check(parameterization, activation, False)
            check(f"gradients {parameterization}/{activation}", worst, 1e-6)
    worst = _network_gradient_check("mesh", "modrelu", True)
    check("gradients mesh/modrelu under imperfections", worst, 1e-6)


def test_error_laws():
    from photonic.theory import mesh_coupler_error, mesh_phase_error, phase_invariant_distance
    from photonic.mesh import sample_device

    rng = np.random.default_rng(21)
    worst = 0.0
    for n in [8, 16, 32]:
        mesh = Mesh(clements(haar_unitary(n, rng)))
        ideal = mesh.matrix()
        reference = np.linalg.norm(ideal)
        phase, coupler = [], []
        for _ in range(80):
            d = sample_device(mesh, Imperfections(phase_std=0.01), rng)
            phase.append(np.linalg.norm(mesh.matrix(d) - ideal) / reference)
            d = sample_device(mesh, Imperfections(coupler_std=0.01), rng)
            coupler.append(np.linalg.norm(mesh.matrix(d) - ideal) / reference)
        worst = max(worst, abs(np.mean(phase) / mesh_phase_error(n, 0.01) - 1.0))
        worst = max(worst, abs(np.mean(coupler) / mesh_coupler_error(n, 0.01) - 1.0))
    check("first order error laws match Monte Carlo", worst, 0.06)

    a = haar_unitary(6, rng)
    worst = phase_invariant_distance(a * np.exp(1j * 0.7), a)
    check("phase invariant distance ignores global phase", worst, 1e-10)


def test_transfer_equivalence():
    rng = np.random.default_rng(9)
    dense = OpticalNetwork([8, 8, 5], rng, parameterization="dense")
    mesh = OpticalNetwork([8, 8, 5], rng, parameterization="mesh")
    transfer_dense_to_mesh(dense, mesh)

    x = rng.normal(size=(12, 8))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    a, _ = dense.forward(x)
    b, _ = mesh.forward(x)
    check("dense to mesh transfer preserves logits", np.abs(a - b).max(), 1e-10)

    worst = 0.0
    for dl, ml in zip(dense.layers, mesh.layers):
        worst = max(worst, np.abs(dl.matrix() - ml.matrix()).max())
    check("transferred layer matrices agree", worst, 1e-10)


def test_loss_is_multiplicative():
    rng = np.random.default_rng(13)
    n = 8
    mesh = Mesh(clements(haar_unitary(n, rng)))
    imperfections = Imperfections(mzi_loss_db=0.5, bypass_loss_db=0.5)
    from photonic.mesh import sample_device

    device = sample_device(mesh, imperfections, rng)
    m = mesh.matrix(device)
    expected = 10 ** (-0.5 * mesh.depth / 20.0)
    ratio = np.linalg.norm(m, 2)
    check("uniform column loss scales the mesh", abs(ratio - expected), 1e-10)


if __name__ == "__main__":
    test_mzi_unitarity()
    test_decomposition_exactness()
    test_decomposition_edge_cases()
    test_mesh_depth()
    test_mesh_vjp()
    test_network_gradients()
    test_error_laws()
    test_transfer_equivalence()
    test_loss_is_multiplicative()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s): {FAILURES}")
        sys.exit(1)
    print("all checks passed")
