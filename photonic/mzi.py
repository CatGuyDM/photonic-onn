import numpy as np

NOMINAL_KAPPA = np.pi / 4


def coupler(kappa):
    c, s = np.cos(kappa), np.sin(kappa)
    return np.array([[c, 1j * s], [1j * s, c]], dtype=complex)


def mzi_block(theta, phi, kappa1=NOMINAL_KAPPA, kappa2=NOMINAL_KAPPA):
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    kappa1 = np.broadcast_to(np.asarray(kappa1, dtype=float), theta.shape)
    kappa2 = np.broadcast_to(np.asarray(kappa2, dtype=float), theta.shape)

    c1, s1 = np.cos(kappa1), np.sin(kappa1)
    c2, s2 = np.cos(kappa2), np.sin(kappa2)
    e = np.exp(1j * theta)
    p = np.exp(1j * phi)

    a = (c1 * c2 * e - s1 * s2) * p
    b = 1j * (c2 * s1 * e + s2 * c1)
    c = 1j * (s2 * c1 * e + c2 * s1) * p
    d = c1 * c2 - s1 * s2 * e
    return a, b, c, d


def mzi_block_grad(theta, phi, kappa1=NOMINAL_KAPPA, kappa2=NOMINAL_KAPPA):
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    kappa1 = np.broadcast_to(np.asarray(kappa1, dtype=float), theta.shape)
    kappa2 = np.broadcast_to(np.asarray(kappa2, dtype=float), theta.shape)

    c1, s1 = np.cos(kappa1), np.sin(kappa1)
    c2, s2 = np.cos(kappa2), np.sin(kappa2)
    e = np.exp(1j * theta)
    p = np.exp(1j * phi)

    da = 1j * c1 * c2 * e * p
    db = -c2 * s1 * e
    dc = -s2 * c1 * e * p
    dd = -1j * s1 * s2 * e

    a, b, c, d = mzi_block(theta, phi, kappa1, kappa2)
    ea = 1j * a
    eb = np.zeros_like(b)
    ec = 1j * c
    ed = np.zeros_like(d)
    return (da, db, dc, dd), (ea, eb, ec, ed)


def mzi_matrix(theta, phi, kappa1=NOMINAL_KAPPA, kappa2=NOMINAL_KAPPA):
    a, b, c, d = mzi_block(theta, phi, kappa1, kappa2)
    return np.array([[a, b], [c, d]], dtype=complex)


def embed(n_modes, mode, block):
    m = np.eye(n_modes, dtype=complex)
    m[mode, mode] = block[0, 0]
    m[mode, mode + 1] = block[0, 1]
    m[mode + 1, mode] = block[1, 0]
    m[mode + 1, mode + 1] = block[1, 1]
    return m


def db_to_amplitude(loss_db):
    return 10.0 ** (-abs(loss_db) / 20.0)
