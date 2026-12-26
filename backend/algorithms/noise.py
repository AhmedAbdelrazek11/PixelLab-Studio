import numpy as np


# Adds salt & pepper impulse noise to an image.
def add_salt_and_pepper_noise(
    image: np.ndarray,
    amount: float = 0.05,
    salt_vs_pepper: float = 0.5,
) -> np.ndarray:
    prob = float(np.clip(amount, 0.0, 0.5))
    ratio = float(np.clip(salt_vs_pepper, 0.0, 1.0))

    noisy = image.copy()
    h, w = image.shape[:2]
    rng = np.random.default_rng()
    rand_map = rng.random((h, w))

    salt_thresh = prob * ratio
    pepper_thresh = prob

    salt_mask = rand_map < salt_thresh
    pepper_mask = (rand_map >= salt_thresh) & (rand_map < pepper_thresh)

    if image.ndim == 2:
        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0
    else:
        noisy[salt_mask, :] = 255
        noisy[pepper_mask, :] = 0

    return noisy.astype(np.uint8)


# Adds additive Gaussian noise to an image.
def add_gaussian_noise(
    image: np.ndarray,
    sigma: float = 20.0,
    mean: float = 0.0,
) -> np.ndarray:
    std = float(np.clip(sigma, 0.0, 100.0))
    rng = np.random.default_rng()
    noise = rng.normal(loc=float(mean), scale=std, size=image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
