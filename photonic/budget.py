import numpy as np

PLANCK = 6.62607015e-34
LIGHT = 2.99792458e8


def photon_energy(wavelength_nm=1550.0):
    return PLANCK * LIGHT / (wavelength_nm * 1e-9)


def photons_launched(launch_power_mw=1.0, rate_ghz=10.0, wavelength_nm=1550.0):
    energy_per_symbol = (launch_power_mw * 1e-3) / (rate_ghz * 1e9)
    return energy_per_symbol / photon_energy(wavelength_nm)


def link_loss_db(mzi_loss_db, depth, fixed_db=0.0):
    return mzi_loss_db * depth + fixed_db


def transmission(loss_db):
    return 10.0 ** (-loss_db / 10.0)


def detected_photons(mzi_loss_db, depth, launch_power_mw=1.0, rate_ghz=10.0,
                     fixed_db=6.0, wavelength_nm=1550.0):
    total = link_loss_db(mzi_loss_db, depth, fixed_db)
    return photons_launched(launch_power_mw, rate_ghz, wavelength_nm) * transmission(total)


def energy_per_inference_pj(launch_power_mw=1.0, rate_ghz=10.0):
    return (launch_power_mw * 1e-3) / (rate_ghz * 1e9) * 1e12
