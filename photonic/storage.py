import numpy as np

from .network import OpticalNetwork


def save_network(network, path):
    payload = {f"param::{k}": np.asarray(v) for k, v in network.parameter_dict().items()}
    payload["meta::dims"] = np.array(network.dims)
    payload["meta::parameterization"] = np.array(network.parameterization)
    payload["meta::topology"] = np.array(network.topology)
    np.savez(path, **payload)


def load_network(path, activation="modrelu"):
    archive = np.load(path, allow_pickle=False)
    dims = [int(v) for v in archive["meta::dims"]]
    parameterization = str(archive["meta::parameterization"])
    topology = str(archive["meta::topology"])
    network = OpticalNetwork(
        dims,
        np.random.default_rng(0),
        parameterization=parameterization,
        topology=topology,
        activation=activation,
    )
    for key in archive.files:
        if key.startswith("param::"):
            network.assign(key[len("param::") :], np.array(archive[key]))
    return network
