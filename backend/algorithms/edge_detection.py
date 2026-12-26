import numpy as np

from .point_ops import ensure_grayscale
from .spatial_filters import convolve_2d


# Detects edges using Sobel horizontal and vertical gradient magnitude.
def sobel_edge_detection(image: np.ndarray) -> np.ndarray:
    gray = ensure_grayscale(image)

    sobel_x = np.array(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    sobel_y = np.array(
        [[-1.0, -2.0, -1.0],
         [0.0,   0.0,  0.0],
         [1.0,   2.0,  1.0]],
        dtype=np.float64,
    )

    gx = convolve_2d(gray, sobel_x)
    gy = convolve_2d(gray, sobel_y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    max_mag = float(np.max(magnitude))
    if max_mag > 1e-6:
        magnitude = (magnitude / max_mag) * 255.0

    return np.clip(np.round(magnitude), 0, 255).astype(np.uint8)


# Detects edges using a 4- or 8-connected Laplacian kernel.
def laplacian_edge_detection(image: np.ndarray, connectivity: int = 8) -> np.ndarray:
    gray = ensure_grayscale(image)

    if int(connectivity) == 4:
        kernel = np.array(
            [[0.0,  1.0, 0.0],
             [1.0, -4.0, 1.0],
             [0.0,  1.0, 0.0]],
            dtype=np.float64,
        )
    else:
        kernel = np.array(
            [[1.0,  1.0, 1.0],
             [1.0, -8.0, 1.0],
             [1.0,  1.0, 1.0]],
            dtype=np.float64,
        )

    response = np.abs(convolve_2d(gray, kernel))
    max_val = float(np.max(response))
    if max_val > 1e-6:
        response = (response / max_val) * 255.0

    return np.clip(np.round(response), 0, 255).astype(np.uint8)
