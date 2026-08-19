from dataclasses import dataclass

import numpy as np

from .layers import (
    DenseLinear,
    ModReLU,
    PhotonicLinear,
    SaturableAbsorber,
    apply_modulus_nonlinearity,
    modulus_nonlinearity_vjp,
)

EPS = 1e-12


@dataclass
class Imperfections:
    phase_std: float = 0.0
    coupler_std: float = 0.0
    mzi_loss_db: float = 0.0
    bypass_loss_db: float = 0.0
    detector_photons: float = 0.0
    thermal_std: float = 0.0
    crosstalk: float = 0.0
    dac_bits: int = 0

    @property
    def is_ideal(self):
        return (
            self.phase_std == 0.0
            and self.coupler_std == 0.0
            and self.mzi_loss_db == 0.0
            and self.bypass_loss_db == 0.0
            and self.crosstalk == 0.0
            and self.dac_bits == 0
        )


class OpticalNetwork:
    def __init__(self, dims, rng, parameterization="mesh", topology="clements",
                 activation="modrelu", activation_bias=None):
        self.dims = list(dims)
        self.parameterization = parameterization
        self.topology = topology
        self.layers = []
        for a, b in zip(self.dims[:-1], self.dims[1:]):
            if parameterization == "mesh":
                self.layers.append(PhotonicLinear(a, b, rng, topology))
            else:
                self.layers.append(DenseLinear(a, b, rng))

        self.activations = []
        for width in self.dims[1:-1]:
            if activation == "modrelu":
                bias = 0.5 / np.sqrt(width) if activation_bias is None else activation_bias
                self.activations.append(ModReLU(width, bias))
            else:
                self.activations.append(SaturableAbsorber(width))

        self.readout = {
            "scale": np.array([float(self.dims[-1])]),
            "bias": np.zeros(self.dims[-1]),
        }
        self.readout_grads = {k: np.zeros_like(v) for k, v in self.readout.items()}

    @property
    def n_mzis(self):
        return sum(getattr(layer, "n_mzis", 0) for layer in self.layers)

    @property
    def optical_depth(self):
        return sum(getattr(layer, "optical_depth", 0) for layer in self.layers)

    def parameter_dict(self):
        out = {}
        for i, layer in enumerate(self.layers):
            for key, value in layer.params.items():
                out[f"layer{i}.{key}"] = value
        for i, act in enumerate(self.activations):
            for key, value in act.params.items():
                out[f"act{i}.{key}"] = value
        for key, value in self.readout.items():
            out[f"readout.{key}"] = value
        return out

    def gradient_dict(self):
        out = {}
        for i, layer in enumerate(self.layers):
            for key, value in layer.grads.items():
                out[f"layer{i}.{key}"] = value
        for i, act in enumerate(self.activations):
            for key, value in act.grads.items():
                out[f"act{i}.{key}"] = value
        for key, value in self.readout_grads.items():
            out[f"readout.{key}"] = value
        return out

    def assign(self, name, value):
        head, key = name.split(".", 1)
        if head == "readout":
            self.readout[key] = value
        elif head.startswith("layer"):
            self.layers[int(head[5:])].params[key] = value
        else:
            self.activations[int(head[3:])].params[key] = value

    def sample_devices(self, imperfections, rng):
        if imperfections is None or imperfections.is_ideal:
            return [None] * len(self.layers)
        return [layer.sample_device(imperfections, rng) for layer in self.layers]

    def matrices(self, devices=None, caches=None, calibrate=False):
        devices = [None] * len(self.layers) if devices is None else devices
        out = []
        for i, layer in enumerate(self.layers):
            cache = None if caches is None else caches[i]
            m = layer.matrix(devices[i], cache)
            if calibrate and devices[i] is not None:
                reference = np.linalg.norm(layer.matrix(None, None))
                m = m * (reference / max(np.linalg.norm(m), EPS))
            out.append(m)
        return out

    def forward(self, x, devices=None, caches=None, imperfections=None, rng=None,
                calibrate=False):
        field = x.astype(complex)
        mats = self.matrices(devices, caches, calibrate)
        fields = [field]
        pre = []

        for i, m in enumerate(mats):
            field = field @ m.T
            pre.append(field)
            if i < len(self.activations):
                field = apply_modulus_nonlinearity(self.activations[i], field)
                fields.append(field)

        intensity = np.abs(field) ** 2
        total = intensity.sum(axis=1, keepdims=True) + EPS
        prob = intensity / total

        detected = prob
        if imperfections is not None and rng is not None:
            if imperfections.detector_photons > 0:
                counts = rng.poisson(np.clip(prob, 0, None) * imperfections.detector_photons)
                detected = counts / imperfections.detector_photons
            if imperfections.thermal_std > 0:
                detected = detected + rng.normal(0.0, imperfections.thermal_std, detected.shape)
            detected = np.clip(detected, 0.0, None)
            detected = detected / (detected.sum(axis=1, keepdims=True) + EPS)

        logits = self.readout["scale"][0] * detected + self.readout["bias"]

        state = {
            "mats": mats,
            "fields": fields,
            "pre": pre,
            "intensity": intensity,
            "total": total,
            "prob": prob,
            "detected": detected,
            "input": x.astype(complex),
        }
        return logits, state

    def backward(self, state, grad_logits):
        self.readout_grads["scale"] = np.array(
            [float(np.sum(grad_logits * state["detected"]))]
        )
        self.readout_grads["bias"] = grad_logits.sum(axis=0)

        grad_prob = grad_logits * self.readout["scale"][0]
        total = state["total"]
        weighted = np.sum(grad_prob * state["intensity"], axis=1, keepdims=True)
        grad_intensity = grad_prob / total - weighted / total**2

        grad_field = grad_intensity * state["pre"][-1]

        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            inp = state["fields"][i]
            grad_matrix = grad_field.T @ np.conj(inp)
            layer.vjp(grad_matrix, self._caches[i])
            grad_field = grad_field @ np.conj(state["mats"][i])
            if i > 0:
                grad_field = modulus_nonlinearity_vjp(
                    self.activations[i - 1], state["pre"][i - 1], grad_field
                )
        return grad_field

    def loss_and_grad(self, x, y, devices=None, imperfections=None, rng=None):
        self._caches = [{} for _ in self.layers]
        logits, state = self.forward(x, devices, self._caches, imperfections, rng)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        n = len(y)
        loss = -np.mean(np.log(probs[np.arange(n), y] + EPS))
        grad_logits = probs.copy()
        grad_logits[np.arange(n), y] -= 1.0
        grad_logits /= n
        self.backward(state, grad_logits)
        accuracy = float(np.mean(np.argmax(logits, axis=1) == y))
        return loss, accuracy

    def predict(self, x, devices=None, imperfections=None, rng=None, calibrate=False):
        logits, _ = self.forward(x, devices, None, imperfections, rng, calibrate)
        return np.argmax(logits, axis=1)

    def evaluate(self, x, y, devices=None, imperfections=None, rng=None, calibrate=False):
        return float(np.mean(self.predict(x, devices, imperfections, rng, calibrate) == y))

    def copy_into(self, other):
        for name, value in self.parameter_dict().items():
            other.assign(name, np.array(value))
        return other


def transfer_dense_to_mesh(dense_net, mesh_net):
    for dense_layer, mesh_layer in zip(dense_net.layers, mesh_net.layers):
        mesh_layer.load_weight(dense_layer.params["weight"])
    for a, b in zip(dense_net.activations, mesh_net.activations):
        for key in a.params:
            b.params[key] = np.array(a.params[key])
    for key in dense_net.readout:
        mesh_net.readout[key] = np.array(dense_net.readout[key])
    return mesh_net
