from collections import deque
import numpy as np

from .edge_detection import sobel_edge_detection
from .spatial_filters import _pad_edge_2d


# Applies 3x3 binary morphological dilation.
def _binary_dilate_3x3(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = _pad_edge_2d(mask.astype(np.uint8), 1)
    dilated = np.zeros((h, w), dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            dilated = np.maximum(dilated, padded[dy:dy + h, dx:dx + w])
    return dilated.astype(bool)


# Fills enclosed holes in a binary mask using border BFS flood-fill.
def _fill_holes_bfs(binary_mask: np.ndarray) -> np.ndarray:
    h, w = binary_mask.shape
    exterior = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(w):
        if not binary_mask[0, x] and not exterior[0, x]:
            exterior[0, x] = True
            queue.append((0, x))
        if not binary_mask[h - 1, x] and not exterior[h - 1, x]:
            exterior[h - 1, x] = True
            queue.append((h - 1, x))

    for y in range(h):
        if not binary_mask[y, 0] and not exterior[y, 0]:
            exterior[y, 0] = True
            queue.append((y, 0))
        if not binary_mask[y, w - 1] and not exterior[y, w - 1]:
            exterior[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        if cy > 0 and not binary_mask[cy - 1, cx] and not exterior[cy - 1, cx]:
            exterior[cy - 1, cx] = True
            queue.append((cy - 1, cx))
        if cy + 1 < h and not binary_mask[cy + 1, cx] and not exterior[cy + 1, cx]:
            exterior[cy + 1, cx] = True
            queue.append((cy + 1, cx))
        if cx > 0 and not binary_mask[cy, cx - 1] and not exterior[cy, cx - 1]:
            exterior[cy, cx - 1] = True
            queue.append((cy, cx - 1))
        if cx + 1 < w and not binary_mask[cy, cx + 1] and not exterior[cy, cx + 1]:
            exterior[cy, cx + 1] = True
            queue.append((cy, cx + 1))

    return ~exterior


# Segments objects using Sobel edges, dilation, and BFS hole filling.
def edge_based_segmentation(
    image: np.ndarray,
    edge_threshold: int = 45,
) -> np.ndarray:
    t = int(np.clip(edge_threshold, 5, 250))
    edges = sobel_edge_detection(image)
    binary_edges = edges >= t
    closed_edges = _binary_dilate_3x3(binary_edges)
    filled = _fill_holes_bfs(closed_edges)
    return (filled.astype(np.uint8)) * 255


# Segments image into K color clusters using nearest-prototype iteration.
def knn_color_segmentation(
    image: np.ndarray,
    k: int = 4,
    max_iters: int = 12,
) -> np.ndarray:
    num_clusters = int(np.clip(k, 2, 16))
    is_gray = image.ndim == 2

    if is_gray:
        h, w = image.shape
        pixels = image.reshape(-1, 1).astype(np.float64)
        luminance = pixels[:, 0]
    else:
        h, w, c = image.shape
        pixels = image[:, :, :3].reshape(-1, 3).astype(np.float64)
        luminance = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]

    n_pixels = pixels.shape[0]
    if n_pixels == 0:
        return image.copy()

    order = np.argsort(luminance)
    quantile_indices = np.linspace(0, n_pixels - 1, num_clusters + 2, dtype=np.int64)[1:-1]
    centroids = pixels[order[quantile_indices]].copy()

    labels = np.zeros(n_pixels, dtype=np.int64)

    for _ in range(max_iters):
        distances = np.empty((n_pixels, num_clusters), dtype=np.float64)
        for cluster_idx in range(num_clusters):
            diff = pixels - centroids[cluster_idx]
            distances[:, cluster_idx] = np.sum(diff * diff, axis=1)

        new_labels = np.argmin(distances, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for cluster_idx in range(num_clusters):
            members = pixels[labels == cluster_idx]
            if members.shape[0] > 0:
                centroids[cluster_idx] = np.mean(members, axis=0)

    segmented = centroids[labels]
    segmented_u8 = np.clip(np.round(segmented), 0, 255).astype(np.uint8)

    if is_gray:
        return segmented_u8.reshape(h, w)
    return segmented_u8.reshape(h, w, 3)
