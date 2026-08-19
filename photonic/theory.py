import numpy as np


def mzi_count(n_modes):
    return n_modes * (n_modes - 1) // 2


def phase_shifter_count(n_modes, n_mzis=None):
    m = mzi_count(n_modes) if n_mzis is None else n_mzis
    return 2 * m + n_modes


def mesh_phase_error(n_modes, sigma=1.0, n_mzis=None):
    m = mzi_count(n_modes) if n_mzis is None else n_mzis
    return sigma * np.sqrt((2.0 * m + n_modes) / n_modes)


def mesh_coupler_error(n_modes, sigma=1.0, n_mzis=None):
    m = mzi_count(n_modes) if n_mzis is None else n_mzis
    return sigma * np.sqrt(4.0 * m / n_modes)


def layer_phase_error(in_features, out_features, sigma=1.0):
    return sigma * np.sqrt(
        mesh_phase_error(in_features) ** 2 + mesh_phase_error(out_features) ** 2
    )


def network_phase_error(network, sigma=1.0):
    weights = []
    predictions = []
    for layer in network.layers:
        matrix = layer.matrix()
        weights.append(np.linalg.norm(matrix) ** 2)
        predictions.append(
            mesh_phase_error(layer.in_features) ** 2
            + mesh_phase_error(layer.out_features) ** 2
        )
    weights = np.array(weights) / sum(weights)
    return sigma * np.sqrt(float(np.dot(weights, predictions)))


def network_coupler_error(network, sigma=1.0):
    weights = []
    predictions = []
    for layer in network.layers:
        matrix = layer.matrix()
        weights.append(np.linalg.norm(matrix) ** 2)
        predictions.append(
            mesh_coupler_error(layer.in_features) ** 2
            + mesh_coupler_error(layer.out_features) ** 2
        )
    weights = np.array(weights) / sum(weights)
    return sigma * np.sqrt(float(np.dot(weights, predictions)))


def phase_invariant_distance(a, b):
    overlap = abs(np.vdot(a, b))
    value = np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2 - 2.0 * overlap
    return float(np.sqrt(max(value, 0.0)))


def relative_matrix_error(realized, ideal, phase_invariant=True):
    num = 0.0
    den = 0.0
    for r, i in zip(realized, ideal):
        num += (phase_invariant_distance(r, i) ** 2 if phase_invariant
                else np.linalg.norm(r - i) ** 2)
        den += np.linalg.norm(i) ** 2
    return float(np.sqrt(num / den))
