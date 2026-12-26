import numpy as np


# Pads a 2D array by replicating border pixels.
def _pad_edge_2d(channel: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return channel
    h, w = channel.shape
    padded = np.empty((h + 2 * pad, w + 2 * pad), dtype=channel.dtype)

    padded[pad:pad + h, pad:pad + w] = channel
    padded[:pad, pad:pad + w] = channel[0:1, :]
    padded[pad + h:, pad:pad + w] = channel[h - 1:h, :]
    padded[:, :pad] = padded[:, pad:pad + 1]
    padded[:, pad + w:] = padded[:, pad + w - 1:pad + w]
    return padded


# Performs 2D spatial convolution with an odd-sized kernel.
def convolve_2d(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    h, w = channel.shape
    ch_f = channel.astype(np.float64)

    padded = _pad_edge_2d(ch_f, max(pad_h, pad_w))
    if pad_h != pad_w:
        diff = abs(pad_h - pad_w)
        if pad_h < pad_w:
            padded = padded[diff:diff + h + 2 * pad_h, :]
        else:
            padded = padded[:, diff:diff + w + 2 * pad_w]

    output = np.zeros((h, w), dtype=np.float64)
    for dy in range(kh):
        for dx in range(kw):
            weight = float(kernel[dy, dx])
            if weight != 0.0:
                output += weight * padded[dy:dy + h, dx:dx + w]

    return output


# Applies average (box) smoothing filter.
def average_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = int(kernel_size)
    if k < 1:
        k = 3
    if k % 2 == 0:
        k += 1

    kernel = np.ones((k, k), dtype=np.float64) / float(k * k)

    if image.ndim == 2:
        filtered = convolve_2d(image, kernel)
        return np.clip(np.round(filtered), 0, 255).astype(np.uint8)

    result = np.empty_like(image, dtype=np.uint8)
    for c in range(image.shape[2]):
        filtered = convolve_2d(image[:, :, c], kernel)
        result[:, :, c] = np.clip(np.round(filtered), 0, 255).astype(np.uint8)
    return result


# Computes k x k neighborhood median for a single 2D channel.
def _median_channel(channel: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    h, w = channel.shape
    padded = _pad_edge_2d(channel.astype(np.uint8, copy=False), pad)

    neighbors = np.empty((k * k, h, w), dtype=np.uint8)
    idx = 0
    for dy in range(k):
        for dx in range(k):
            neighbors[idx] = padded[dy:dy + h, dx:dx + w]
            idx += 1

    mid = (k * k) // 2
    partitioned = np.partition(neighbors, mid, axis=0)
    return partitioned[mid]


# Applies median filter to remove salt & pepper noise.
def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = int(kernel_size)
    if k < 1:
        k = 3
    if k % 2 == 0:
        k += 1

    if image.ndim == 2:
        return _median_channel(image, k)

    result = np.empty_like(image, dtype=np.uint8)
    for c in range(image.shape[2]):
        result[:, :, c] = _median_channel(image[:, :, c], k)
    return result
