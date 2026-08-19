import numpy as np

from .decomposition import clements, clements_topology, haar_unitary, reck, reck_topology
from .mesh import Mesh, sample_device

DECOMPOSERS = {"clements": clements, "reck": reck}
TOPOLOGIES = {"clements": clements_topology, "reck": reck_topology}


class DenseLinear:
    def __init__(self, in_features, out_features, rng):
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.in_features = in_features
        self.out_features = out_features
        self.params = {"weight": rng.normal(0.0, scale, (out_features, in_features))}
        self.grads = {"weight": np.zeros_like(self.params["weight"])}

    def matrix(self, device=None, cache=None):
        return self.params["weight"].astype(complex)

    def sample_device(self, imperfections, rng):
        return None

    def vjp(self, grad_matrix, cache):
        self.grads["weight"] = 2.0 * np.real(grad_matrix)


class PhotonicLinear:
    def __init__(self, in_features, out_features, rng, topology="clements"):
        self.in_features = in_features
        self.out_features = out_features
        self.topology = topology
        self.rank = min(in_features, out_features)

        self.mesh_v = Mesh(DECOMPOSERS[topology](haar_unitary(in_features, rng)))
        self.mesh_u = Mesh(DECOMPOSERS[topology](haar_unitary(out_features, rng)))

        sigma = rng.uniform(0.3, 1.0, self.rank)
        target = np.sqrt(2.0 * in_features * out_features / (in_features + out_features))
        gain = target / max(np.linalg.norm(sigma), 1e-12)

        self.params = {
            "theta_v": self.mesh_v.theta,
            "phi_v": self.mesh_v.phi,
            "psi_v": self.mesh_v.output_phase,
            "theta_u": self.mesh_u.theta,
            "phi_u": self.mesh_u.phi,
            "psi_u": self.mesh_u.output_phase,
            "alpha": np.arcsin(np.clip(sigma, -1.0, 1.0)),
            "gain": np.array([gain]),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._bind()

    def _bind(self):
        self.mesh_v.theta = self.params["theta_v"]
        self.mesh_v.phi = self.params["phi_v"]
        self.mesh_v.output_phase = self.params["psi_v"]
        self.mesh_u.theta = self.params["theta_u"]
        self.mesh_u.phi = self.params["phi_u"]
        self.mesh_u.output_phase = self.params["psi_u"]

    @property
    def n_mzis(self):
        return self.mesh_v.n_mzis + self.mesh_u.n_mzis

    @property
    def optical_depth(self):
        return self.mesh_v.depth + self.mesh_u.depth

    def sigma(self):
        return np.sin(self.params["alpha"])

    def sample_device(self, imperfections, rng):
        return {
            "v": sample_device(self.mesh_v, imperfections, rng),
            "u": sample_device(self.mesh_u, imperfections, rng),
        }

    def load_weight(self, weight):
        u, s, vt = np.linalg.svd(weight, full_matrices=True)
        peak = max(s.max(), 1e-12)
        sigma = np.zeros(self.rank)
        sigma[: len(s)] = s / peak

        spec_v = DECOMPOSERS[self.topology](vt.astype(complex))
        spec_u = DECOMPOSERS[self.topology](u.astype(complex))
        self.mesh_v = Mesh(spec_v)
        self.mesh_u = Mesh(spec_u)

        self.params["theta_v"] = spec_v.thetas()
        self.params["phi_v"] = spec_v.phis()
        self.params["psi_v"] = np.array(spec_v.output_phase)
        self.params["theta_u"] = spec_u.thetas()
        self.params["phi_u"] = spec_u.phis()
        self.params["psi_u"] = np.array(spec_u.output_phase)
        self.params["alpha"] = np.arcsin(np.clip(sigma, -1.0, 1.0))
        self.params["gain"] = np.array([peak])
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._bind()

    def matrix(self, device=None, cache=None):
        self._bind()
        cache_v = {} if cache is not None else None
        cache_u = {} if cache is not None else None
        dv = None if device is None else device["v"]
        du = None if device is None else device["u"]

        mv = self.mesh_v.matrix(dv, cache_v)
        mu = self.mesh_u.matrix(du, cache_u)

        s = np.zeros((self.out_features, self.in_features), dtype=complex)
        idx = np.arange(self.rank)
        s[idx, idx] = self.sigma()

        core = mu @ s @ mv
        total = self.params["gain"][0] * core

        if cache is not None:
            cache["mv"] = mv
            cache["mu"] = mu
            cache["s"] = s
            cache["core"] = core
            cache["cache_v"] = cache_v
            cache["cache_u"] = cache_u
        return total

    def vjp(self, grad_matrix, cache):
        gain = self.params["gain"][0]
        mv, mu, s = cache["mv"], cache["mu"], cache["s"]
        idx = np.arange(self.rank)

        self.grads["gain"] = np.array(
            [2.0 * np.real(np.sum(grad_matrix * np.conj(cache["core"])))]
        )

        scaled = gain * grad_matrix
        grad_s = mu.conj().T @ scaled @ mv.conj().T
        grad_sigma = 2.0 * np.real(grad_s[idx, idx])
        self.grads["alpha"] = grad_sigma * np.cos(self.params["alpha"])

        grad_mu = scaled @ (s @ mv).conj().T
        grad_mv = (mu @ s).conj().T @ scaled

        gv = self.mesh_v.vjp(grad_mv, cache["cache_v"])
        gu = self.mesh_u.vjp(grad_mu, cache["cache_u"])
        self.grads["theta_v"] = gv["theta"]
        self.grads["phi_v"] = gv["phi"]
        self.grads["psi_v"] = gv["output_phase"]
        self.grads["theta_u"] = gu["theta"]
        self.grads["phi_u"] = gu["phi"]
        self.grads["psi_u"] = gu["output_phase"]


class ModReLU:
    def __init__(self, n_modes, bias):
        self.params = {"bias": np.full(n_modes, float(bias))}
        self.grads = {"bias": np.zeros(n_modes)}

    def modulus(self, r):
        return np.maximum(r - self.params["bias"], 0.0)

    def modulus_grad(self, r):
        return (r > self.params["bias"]).astype(float)

    def bias_grad(self, r):
        return -(r > self.params["bias"]).astype(float)


class SaturableAbsorber:
    def __init__(self, n_modes, depth=0.6, saturation=0.05):
        self.depth = depth
        self.saturation = saturation
        self.params = {}
        self.grads = {}

    def _transmission(self, r):
        return 1.0 - self.depth / (1.0 + r**2 / self.saturation)

    def modulus(self, r):
        return r * np.sqrt(np.maximum(self._transmission(r), 1e-12))

    def modulus_grad(self, r):
        t = np.maximum(self._transmission(r), 1e-12)
        dt = self.depth * (2.0 * r / self.saturation) / (1.0 + r**2 / self.saturation) ** 2
        return np.sqrt(t) + r * dt / (2.0 * np.sqrt(t))

    def bias_grad(self, r):
        return None


def apply_modulus_nonlinearity(activation, field):
    r = np.abs(field)
    safe = np.maximum(r, 1e-12)
    phase = field / safe
    return activation.modulus(safe) * phase


def modulus_nonlinearity_vjp(activation, field, grad_out):
    r = np.abs(field)
    safe = np.maximum(r, 1e-12)
    phase = field / safe
    u = grad_out * np.conj(phase)
    h = activation.modulus(safe)
    hp = activation.modulus_grad(safe)
    grad_in = phase * (np.real(u) * hp + 1j * np.imag(u) * h / safe)

    if "bias" in activation.params:
        activation.grads["bias"] = np.sum(2.0 * np.real(u) * activation.bias_grad(safe), axis=0)
    return grad_in
