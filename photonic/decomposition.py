from dataclasses import dataclass
from typing import List

import numpy as np

from .mzi import embed, mzi_matrix


@dataclass
class MZISpec:
    mode: int
    theta: float
    phi: float
    column: int = -1


@dataclass
class MeshSpec:
    n_modes: int
    mzis: List[MZISpec]
    output_phase: np.ndarray

    @property
    def n_mzis(self):
        return len(self.mzis)

    @property
    def depth(self):
        return max((z.column for z in self.mzis), default=-1) + 1

    def thetas(self):
        return np.array([z.theta for z in self.mzis], dtype=float)

    def phis(self):
        return np.array([z.phi for z in self.mzis], dtype=float)

    def modes(self):
        return np.array([z.mode for z in self.mzis], dtype=int)

    def columns(self):
        return np.array([z.column for z in self.mzis], dtype=int)


def wrap_phase(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _null_angles(numerator, denominator):
    theta = 2.0 * np.arctan2(abs(numerator), abs(denominator))
    phi = np.angle(denominator) - np.angle(numerator)
    return float(theta), float(wrap_phase(phi))


def _schedule(n_modes, ordered, parity_aligned):
    ready = [0] * n_modes
    mzis = []
    for mode, theta, phi in ordered:
        column = max(ready[mode], ready[mode + 1])
        if parity_aligned:
            while column % 2 != mode % 2:
                column += 1
        ready[mode] = column + 1
        ready[mode + 1] = column + 1
        mzis.append(MZISpec(mode, theta, phi, column))
    return mzis


def clements(unitary, parity_aligned=True):
    n = unitary.shape[0]
    v = np.array(unitary, dtype=complex)
    left, right = [], []

    for i in range(1, n):
        if i % 2 == 1:
            for j in range(i):
                row = n - j - 1
                mode = i - j - 1
                theta, phi = _null_angles(-v[row, mode + 1], v[row, mode])
                v = v @ embed(n, mode, mzi_matrix(theta, phi).conj().T)
                right.append((mode, theta, phi))
        else:
            for j in range(1, i + 1):
                row = n + j - i - 1
                col = j - 1
                mode = row - 1
                theta, phi = _null_angles(v[mode, col], v[mode + 1, col])
                v = embed(n, mode, mzi_matrix(theta, phi)) @ v
                left.append((mode, theta, phi))

    diagonal = np.diag(v).copy()
    migrated = []
    for mode, theta, phi in reversed(left):
        d1, d2 = diagonal[mode], diagonal[mode + 1]
        new_phi = wrap_phase(np.angle(d1) - np.angle(d2))
        diagonal[mode] = -np.exp(-1j * theta) * np.exp(-1j * phi) * d2
        diagonal[mode + 1] = -np.exp(-1j * theta) * d2
        migrated.insert(0, (mode, theta, float(new_phi)))

    product_order = migrated + list(reversed(right))
    optical_order = list(reversed(product_order))
    return MeshSpec(n, _schedule(n, optical_order, parity_aligned), np.angle(diagonal))


def reck(unitary):
    n = unitary.shape[0]
    v = np.array(unitary, dtype=complex)
    ops = []

    for row in range(n - 1, 0, -1):
        for mode in range(row):
            theta, phi = _null_angles(-v[row, mode + 1], v[row, mode])
            v = v @ embed(n, mode, mzi_matrix(theta, phi).conj().T)
            ops.append((mode, theta, phi))

    diagonal = np.diag(v).copy()
    return MeshSpec(n, _schedule(n, ops, False), np.angle(diagonal))


def reconstruct(spec, kappa1=None, kappa2=None):
    n = spec.n_modes
    k1 = np.full(spec.n_mzis, np.pi / 4) if kappa1 is None else np.asarray(kappa1)
    k2 = np.full(spec.n_mzis, np.pi / 4) if kappa2 is None else np.asarray(kappa2)
    m = np.eye(n, dtype=complex)
    for index, z in enumerate(spec.mzis):
        m = embed(n, z.mode, mzi_matrix(z.theta, z.phi, k1[index], k2[index])) @ m
    return np.diag(np.exp(1j * spec.output_phase)) @ m


def clements_topology(n_modes):
    mzis = []
    for column in range(n_modes):
        for mode in range(column % 2, n_modes - 1, 2):
            mzis.append(MZISpec(mode, 0.0, 0.0, column))
    return MeshSpec(n_modes, mzis, np.zeros(n_modes))


def reck_topology(n_modes):
    ops = []
    for row in range(n_modes - 1, 0, -1):
        for mode in range(row):
            ops.append((mode, 0.0, 0.0))
    return MeshSpec(n_modes, _schedule(n_modes, ops, False), np.zeros(n_modes))


def haar_unitary(n, rng):
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))
