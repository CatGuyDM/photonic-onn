import numpy as np

from .mzi import NOMINAL_KAPPA, db_to_amplitude, mzi_block, mzi_block_grad


class Mesh:
    def __init__(self, spec, crosstalk_length=1.5):
        self.n_modes = spec.n_modes
        self.modes = spec.modes()
        self.theta = spec.thetas()
        self.phi = spec.phis()
        self.output_phase = np.array(spec.output_phase, dtype=float)
        self.depth = spec.depth
        self.crosstalk_length = crosstalk_length

        columns = spec.columns()
        self.positions = np.stack([columns, self.modes], axis=1).astype(float)
        self._kernel = None

        self.column_index = []
        self.column_bypass = []
        for c in range(self.depth):
            index = np.where(columns == c)[0]
            occupied = np.concatenate([self.modes[index], self.modes[index] + 1])
            free = np.setdiff1d(np.arange(self.n_modes), occupied)
            self.column_index.append(index)
            self.column_bypass.append(free)

    @property
    def n_mzis(self):
        return len(self.modes)

    @property
    def n_phase_shifters(self):
        return 2 * self.n_mzis + self.n_modes

    def kernel(self):
        if self._kernel is None:
            delta = self.positions[:, None, :] - self.positions[None, :, :]
            distance = (delta**2).sum(axis=2)
            k = np.exp(-distance / (2.0 * self.crosstalk_length**2))
            np.fill_diagonal(k, 0.0)
            k = k / np.maximum(k.sum(axis=1, keepdims=True), 1e-12)
            self._kernel = k
        return self._kernel

    def effective_params(self, device):
        if device is None:
            return (
                self.theta,
                self.phi,
                np.full(self.n_mzis, NOMINAL_KAPPA),
                np.full(self.n_mzis, NOMINAL_KAPPA),
                1.0,
                1.0,
                self.output_phase,
                0.0,
            )

        gamma = device.get("crosstalk", 0.0)
        bits = device.get("dac_bits", 0)
        commanded_theta = self.theta
        commanded_phi = self.phi
        if bits:
            step = 2.0 * np.pi / (2**bits)
            commanded_theta = np.round(self.theta / step) * step
            commanded_phi = np.round(self.phi / step) * step

        theta = commanded_theta + device["dtheta"]
        phi = commanded_phi + device["dphi"]
        if gamma:
            leak = gamma * (self.kernel() @ (commanded_theta + commanded_phi))
            theta = theta + leak
            phi = phi + leak

        return (
            theta,
            phi,
            device["kappa1"],
            device["kappa2"],
            device["mzi_amp"],
            device["bypass_amp"],
            self.output_phase + device["dpsi"],
            gamma,
        )

    def matrix(self, device=None, cache=None):
        theta, phi, k1, k2, mzi_amp, bypass_amp, psi, gamma = self.effective_params(device)
        a, b, c, d = mzi_block(theta, phi, k1, k2)
        a, b, c, d = a * mzi_amp, b * mzi_amp, c * mzi_amp, d * mzi_amp

        n = self.n_modes
        blocks = []
        running = np.eye(n, dtype=complex)
        prefixes = [running]

        for column in range(self.depth):
            index = self.column_index[column]
            bypass = self.column_bypass[column]
            m = self.modes[index]
            block = np.zeros((n, n), dtype=complex)
            block[bypass, bypass] = bypass_amp
            block[m, m] = a[index]
            block[m, m + 1] = b[index]
            block[m + 1, m] = c[index]
            block[m + 1, m + 1] = d[index]
            blocks.append(block)
            running = block @ running
            prefixes.append(running)

        total = np.diag(np.exp(1j * psi)) @ running

        if cache is not None:
            cache["blocks"] = blocks
            cache["prefixes"] = prefixes
            cache["theta"] = theta
            cache["phi"] = phi
            cache["kappa1"] = k1
            cache["kappa2"] = k2
            cache["mzi_amp"] = mzi_amp
            cache["psi"] = psi
            cache["crosstalk"] = gamma
        return total

    def vjp(self, grad_matrix, cache):
        blocks = cache["blocks"]
        prefixes = cache["prefixes"]
        mzi_amp = cache["mzi_amp"]

        (da, db, dc, dd), (ea, eb, ec, ed) = mzi_block_grad(
            cache["theta"], cache["phi"], cache["kappa1"], cache["kappa2"]
        )
        da, db, dc, dd = da * mzi_amp, db * mzi_amp, dc * mzi_amp, dd * mzi_amp
        ea, eb, ec, ed = ea * mzi_amp, eb * mzi_amp, ec * mzi_amp, ed * mzi_amp

        diagonal = np.exp(1j * cache["psi"])
        grad_diag = grad_matrix @ prefixes[-1].conj().T
        grad_output_phase = 2.0 * np.real(np.diag(grad_diag) * np.conj(1j * diagonal))

        grad_theta = np.zeros(self.n_mzis)
        grad_phi = np.zeros(self.n_mzis)

        suffix = np.diag(diagonal)
        for column in range(self.depth - 1, -1, -1):
            grad_block = suffix.conj().T @ grad_matrix @ prefixes[column].conj().T
            index = self.column_index[column]
            if len(index):
                m = self.modes[index]
                ga = grad_block[m, m]
                gb = grad_block[m, m + 1]
                gc = grad_block[m + 1, m]
                gd = grad_block[m + 1, m + 1]
                grad_theta[index] = 2.0 * np.real(
                    ga * np.conj(da[index])
                    + gb * np.conj(db[index])
                    + gc * np.conj(dc[index])
                    + gd * np.conj(dd[index])
                )
                grad_phi[index] = 2.0 * np.real(
                    ga * np.conj(ea[index])
                    + gb * np.conj(eb[index])
                    + gc * np.conj(ec[index])
                    + gd * np.conj(ed[index])
                )
            suffix = suffix @ blocks[column]

        gamma = cache.get("crosstalk", 0.0)
        if gamma:
            leaked = gamma * (self.kernel().T @ (grad_theta + grad_phi))
            grad_theta = grad_theta + leaked
            grad_phi = grad_phi + leaked

        return {
            "theta": grad_theta,
            "phi": grad_phi,
            "output_phase": grad_output_phase,
        }


def sample_device(mesh, imperfections, rng):
    n = mesh.n_mzis
    return {
        "dtheta": rng.normal(0.0, imperfections.phase_std, n),
        "dphi": rng.normal(0.0, imperfections.phase_std, n),
        "dpsi": rng.normal(0.0, imperfections.phase_std, mesh.n_modes),
        "kappa1": NOMINAL_KAPPA + rng.normal(0.0, imperfections.coupler_std, n),
        "kappa2": NOMINAL_KAPPA + rng.normal(0.0, imperfections.coupler_std, n),
        "mzi_amp": db_to_amplitude(imperfections.mzi_loss_db),
        "bypass_amp": db_to_amplitude(imperfections.bypass_loss_db),
        "crosstalk": imperfections.crosstalk,
        "dac_bits": imperfections.dac_bits,
    }
