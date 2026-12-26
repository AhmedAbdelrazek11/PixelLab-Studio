# From-scratch NumPy image processing algorithms.

from .point_ops import (
    adjust_brightness,
    binary_threshold,
    contrast_stretching,
    ensure_grayscale,
    gamma_correction,
    histogram_equalization,
    rgb_to_grayscale,
)
from .spatial_filters import average_filter, convolve_2d, median_filter
from .frequency_filters import (
    butterworth_highpass_sharpen,
    butterworth_lowpass_filter,
    gaussian_highpass_filter,
    gaussian_lowpass_filter,
    ideal_highpass_filter,
    ideal_lowpass_filter,
)
from .edge_detection import laplacian_edge_detection, sobel_edge_detection
from .segmentation import edge_based_segmentation, knn_color_segmentation
from .noise import add_gaussian_noise, add_salt_and_pepper_noise

__all__ = [
    "ensure_grayscale",
    "rgb_to_grayscale",
    "binary_threshold",
    "adjust_brightness",
    "contrast_stretching",
    "histogram_equalization",
    "gamma_correction",
    "convolve_2d",
    "average_filter",
    "median_filter",
    "ideal_lowpass_filter",
    "ideal_highpass_filter",
    "gaussian_lowpass_filter",
    "gaussian_highpass_filter",
    "butterworth_lowpass_filter",
    "butterworth_highpass_sharpen",
    "sobel_edge_detection",
    "laplacian_edge_detection",
    "edge_based_segmentation",
    "knn_color_segmentation",
    "add_salt_and_pepper_noise",
    "add_gaussian_noise",
]
