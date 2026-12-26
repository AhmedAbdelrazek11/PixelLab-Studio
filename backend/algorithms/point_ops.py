import numpy as np


# Ensures the image is 2D grayscale uint8.
def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] >= 3:
        return rgb_to_grayscale(image[:, :, :3])
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


# Converts RGB image to grayscale.
def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8, copy=True)

    img_f = image[:, :, :3].astype(np.float64)
    gray = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


# Applies binary thresholding (0 or 255).
def binary_threshold(image: np.ndarray, threshold: int = 128) -> np.ndarray:
    t = int(np.clip(threshold, 0, 255))
    gray = ensure_grayscale(image)
    output = np.where(gray >= t, 255, 0).astype(np.uint8)
    return output


# Adjusts brightness by adding a constant bias.
def adjust_brightness(image: np.ndarray, bias: float = 0.0) -> np.ndarray:
    shifted = image.astype(np.float64) + float(bias)
    return np.clip(np.round(shifted), 0, 255).astype(np.uint8)


# Stretches a single 2D channel linearly to [0, 255].
def _stretch_channel(channel: np.ndarray) -> np.ndarray:
    ch_f = channel.astype(np.float64)
    min_val = float(np.min(ch_f))
    max_val = float(np.max(ch_f))

    if max_val - min_val < 1e-6:
        return channel.astype(np.uint8, copy=True)

    stretched = (ch_f - min_val) * (255.0 / (max_val - min_val))
    return np.clip(np.round(stretched), 0, 255).astype(np.uint8)


# Applies min-max contrast stretching.
def contrast_stretching(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return _stretch_channel(image)

    result = np.empty_like(image, dtype=np.uint8)
    for c in range(image.shape[2]):
        result[:, :, c] = _stretch_channel(image[:, :, c])
    return result


# Equalizes histogram of a single 2D channel using CDF lookup table.
def _equalize_channel(channel: np.ndarray) -> np.ndarray:
    ch_u8 = channel.astype(np.uint8, copy=False)
    total_pixels = ch_u8.size

    hist = np.bincount(ch_u8.ravel(), minlength=256).astype(np.float64)
    pdf = hist / float(total_pixels)

    cdf = np.zeros(256, dtype=np.float64)
    running_sum = 0.0
    for i in range(256):
        running_sum += pdf[i]
        cdf[i] = running_sum

    lut = np.clip(np.round(cdf * 255.0), 0, 255).astype(np.uint8)
    return lut[ch_u8]


# Applies histogram equalization to grayscale or RGB luminance.
def histogram_equalization(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return _equalize_channel(image)

    y_channel = rgb_to_grayscale(image)
    y_eq = _equalize_channel(y_channel)

    y_f = y_channel.astype(np.float64)
    y_eq_f = y_eq.astype(np.float64)

    scale = np.where(y_f > 0.0, y_eq_f / np.maximum(y_f, 1.0), 0.0)
    rgb_f = image[:, :, :3].astype(np.float64)

    result = np.empty_like(rgb_f)
    for c in range(3):
        result[:, :, c] = np.where(y_f > 0.0, rgb_f[:, :, c] * scale, y_eq_f)

    return np.clip(np.round(result), 0, 255).astype(np.uint8)


# Applies power-law gamma correction via lookup table.
def gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    g = float(np.clip(gamma, 0.05, 5.0))
    lut = np.zeros(256, dtype=np.uint8)
    for intensity in range(256):
        normalized = intensity / 255.0
        corrected = (normalized ** g) * 255.0
        lut[intensity] = int(np.clip(np.round(corrected), 0, 255))

    return lut[image.astype(np.uint8, copy=False)]
