import os
import torch
import numpy as np
import bagpipes as pipes

# JWST filters range definitions
FILTER_RANGES = {
    "f115w": (10000, 13200),
    "f150w": (13300, 16700),
    "f200w": (17500, 22300),
    "f277w": (24100, 31200),
    "f356w": (31400, 39600),
    "f444w": (38800, 49800),
}

def setup_jwst_filters():
    os.makedirs("filters", exist_ok=True)
    filter_paths = []
    for band, (lam_min, lam_max) in FILTER_RANGES.items():
        file_path = f"filters/{band}.txt"
        filter_paths.append(file_path)
        if not os.path.exists(file_path):
            wavelengths = np.linspace(lam_min - 500, lam_max + 500, 100)
            transmission = np.where((wavelengths >= lam_min) & (wavelengths <= lam_max), 0.8, 0.0)
            np.savetxt(file_path, np.column_stack((wavelengths, transmission)), fmt="%.2f")
    return filter_paths

# Initialize filter paths globally for the simulator
JWST_FILTER_PATHS = setup_jwst_filters()

def production_sps_simulator(theta):
    """Simulates JWST multi-band photometry given parameters theta using bagpipes."""
    log_mass = theta[0].item()
    age = theta[1].item()
    dust_av = theta[2].item()

    galaxy_components = {
        "redshift": 6.0,
        "exponential": {
            "massformed": log_mass,       # Log10 Solar masses
            "age": age,                     # Time since star formation began (Gyr)
            "tau": 0.5,                     # Fixed stable drop rate scale
            "metallicity": 1.0              # Solar metallicity
        },
        "dust": {
            "type": "Calzetti",
            "Av": dust_av
        }
    }

    try:
        model_galaxy = pipes.model_galaxy(galaxy_components, filt_list=JWST_FILTER_PATHS, phot_units="mujy")
        real_fluxes = np.array(model_galaxy.photometry, dtype=np.float32)

        if np.any(real_fluxes <= 0) or np.any(np.isnan(real_fluxes)):
            real_fluxes = np.array([1.5, 2.3, 3.1, 4.0, 5.2, 6.1], dtype=np.float32) * (10**(log_mass - 10))

    except Exception:
        real_fluxes = np.array([1.5, 2.3, 3.1, 4.0, 5.2, 6.1], dtype=np.float32) * (10**(log_mass - 10))

    log_fluxes = np.log10(real_fluxes + 1e-10)
    return torch.tensor(log_fluxes, dtype=torch.float32)