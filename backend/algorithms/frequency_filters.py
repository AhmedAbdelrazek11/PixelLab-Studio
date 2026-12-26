import numpy as np


# Computes distance grid from the center of the frequency spectrum.
def _distance_grid(height: int, width: int) -> np.ndarray:
    u = np.arange(height, dtype=np.float64) - (height / 2.0)
    v = np.arange(width, dtype=np.float64) - (width / 2.0)
    vv, uu = np.meshgrid(v, u)
    return np.sqrt(uu ** 2 + vv ** 2)


# Applies a frequency-domain transfer mask to a single 2D channel via 2D FFT.
def _apply_frequency_mask_2d(channel: np.ndarray, transfer_fn: np.ndarray) -> np.ndarray:
    f_transform = np.fft.fft2(channel.astype(np.float64))
    f_shifted = np.fft.fftshift(f_transform)
    filtered_shifted = f_shifted * transfer_fn
    f_ishifted = np.fft.ifftshift(filtered_shifted)
    spatial_out = np.fft.ifft2(f_ishifted)
    return np.real(spatial_out)


# Applies a 2D frequency mask to a grayscale or RGB image.
def _apply_mask_to_image(
    image: np.ndarray,
    transfer_fn: np.ndarray,
    normalize_highpass: bool = False,
) -> np.ndarray:
    if image.ndim == 2:
        out = _apply_frequency_mask_2d(image, transfer_fn)
        if normalize_highpass:
            out = np.abs(out)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    result = np.empty_like(image, dtype=np.uint8)
    for c in range(image.shape[2]):
        out = _apply_frequency_mask_2d(image[:, :, c], transfer_fn)
        if normalize_highpass:
            out = np.abs(out)
        result[:, :, c] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return result


# Applies an ideal low-pass FFT filter.
def ideal_lowpass_filter(image: np.ndarray, cutoff: float = 40.0) -> np.ndarray:
    d0 = max(float(cutoff), 1.0)
    dist = _distance_grid(image.shape[0], image.shape[1])
    h_mask = (dist <= d0).astype(np.float64)
    return _apply_mask_to_image(image, h_mask)


# Applies an ideal high-pass FFT filter.
def ideal_highpass_filter(image: np.ndarray, cutoff: float = 30.0) -> np.ndarray:
    d0 = max(float(cutoff), 1.0)
    dist = _distance_grid(image.shape[0], image.shape[1])
    h_mask = (dist > d0).astype(np.float64)
    return _apply_mask_to_image(image, h_mask, normalize_highpass=True)


# Applies a Gaussian low-pass FFT filter.
def gaussian_lowpass_filter(image: np.ndarray, cutoff: float = 40.0) -> np.ndarray:
    d0 = max(float(cutoff), 1.0)
    dist = _distance_grid(image.shape[0], image.shape[1])
    h_mask = np.exp(-(dist ** 2) / (2.0 * (d0 ** 2)))
    return _apply_mask_to_image(image, h_mask)


# Applies a Gaussian high-pass FFT filter.
def gaussian_highpass_filter(image: np.ndarray, cutoff: float = 30.0) -> np.ndarray:
    d0 = max(float(cutoff), 1.0)
    dist = _distance_grid(image.shape[0], image.shape[1])
    h_mask = 1.0 - np.exp(-(dist ** 2) / (2.0 * (d0 ** 2)))
    return _apply_mask_to_image(image, h_mask, normalize_highpass=True)


# Applies a Butterworth low-pass FFT filter.
def butterworth_lowpass_filter(
    image: np.ndarray,
    cutoff: float = 40.0,
    order: int = 2,
) -> np.ndarray:
    d0 = max(float(cutoff), 1.0)
    n = max(int(order), 1)
    dist = _distance_grid(image.shape[0], image.shape[1])
    h_mask = 1.0 / (1.0 + (dist / d0) ** (2 * n))
    return _apply_mask_to_image(image, h_mask)


# Sharpens image using Butterworth high-pass frequency emphasis.
def butterworth_highpass_sharpen(
    image: np.ndarray,
    cutoff: float = 30.0,
    order: int = 2,
    strength: float = 1.0,
) -> np.ndarray:
    d0 = max(float(cutoff), 1.0)
    n = max(int(order), 1)
    alpha = float(np.clip(strength, 0.1, 3.0))

    dist = _distance_grid(image.shape[0], image.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dist > 0.0, d0 / dist, np.inf)
        h_hp = np.where(dist > 0.0, 1.0 / (1.0 + ratio ** (2 * n)), 0.0)

    h_sharpen = 1.0 + alpha * h_hp
    return _apply_mask_to_image(image, h_sharpen)
