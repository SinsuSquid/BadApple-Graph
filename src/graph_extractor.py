"""Dynamic contour-based graph extraction for Bad Apple!! frames."""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial import Delaunay


@dataclass
class FrameGraph:
    """Extracted graph representation for a single video frame."""

    points: np.ndarray  # (N, 2) float32 array of (x, y) coordinates
    contour_edges: np.ndarray  # (E1, 2) int32 array of contour edge index pairs
    mesh_edges: np.ndarray  # (E2, 2) int32 array of proximity/Delaunay edge pairs
    degrees: np.ndarray  # (N,) int32 array of total node degrees


def _resample_contour(contour: np.ndarray, num_points: int) -> np.ndarray:
    """Uniformly resample a closed contour to `num_points` vertices by arc length."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) <= num_points:
        return pts

    # Close the loop for arc-length parameterization
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_len[-1]
    if total_len < 1e-6:
        return pts[:1]

    sample_dists = np.linspace(0.0, total_len, num_points, endpoint=False)
    xs = np.interp(sample_dists, cum_len, closed[:, 0])
    ys = np.interp(sample_dists, cum_len, closed[:, 1])
    return np.column_stack([xs, ys]).astype(np.float32)


def _is_border_contour(pts: np.ndarray, width: int, height: int, margin: float = 2.0) -> bool:
    """Return True if a contour merely traces the outer frame border."""
    xs, ys = pts[:, 0], pts[:, 1]
    touches_x = (xs.min() <= margin) and (xs.max() >= width - 1 - margin)
    touches_y = (ys.min() <= margin) and (ys.max() >= height - 1 - margin)
    return bool(touches_x and touches_y and len(pts) > 10)


def extract_frame_graph(
    gray_frame: np.ndarray,
    base_spacing: float = 13.0,
    min_contour_len: float = 24.0,
    min_nodes_per_contour: int = 4,
    max_nodes: int = 420,
    mesh_dist_factor: float = 2.5,
) -> FrameGraph:
    """Extract a dynamic node-and-edge graph from a grayscale video frame.

    Node density adapts dynamically to total contour perimeter, scaling up for
    complex multi-character scenes and staying sparse for simple silhouettes.
    """
    height, width = gray_frame.shape[:2]
    _, binary = cv2.threshold(gray_frame, 127, 255, cv2.THRESH_BINARY)

    # Pad with a 1px border of the dominant corner color so edge-touching
    # silhouettes close cleanly without tracing the entire image frame.
    corners = [binary[0, 0], binary[0, -1], binary[-1, 0], binary[-1, -1]]
    bg_val = 255 if sum(int(c) for c in corners) >= 510 else 0
    if bg_val == 255:
        binary = 255 - binary

    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    valid_contours: list[tuple[np.ndarray, float]] = []
    total_perimeter = 0.0
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if _is_border_contour(pts, width, height):
            continue
        perim = float(cv2.arcLength(cnt, closed=True))
        if perim >= min_contour_len:
            valid_contours.append((cnt, perim))
            total_perimeter += perim

    if not valid_contours:
        return FrameGraph(
            points=np.zeros((0, 2), dtype=np.float32),
            contour_edges=np.zeros((0, 2), dtype=np.int32),
            mesh_edges=np.zeros((0, 2), dtype=np.int32),
            degrees=np.zeros((0,), dtype=np.int32),
        )

    # Dynamically adapt spacing if total nodes would exceed max_nodes
    estimated_nodes = total_perimeter / base_spacing
    effective_spacing = base_spacing
    if estimated_nodes > max_nodes:
        effective_spacing = total_perimeter / max_nodes

    all_points: list[np.ndarray] = []
    contour_edge_list: list[tuple[int, int]] = []
    offset = 0

    for cnt, perim in valid_contours:
        n_pts = max(min_nodes_per_contour, int(round(perim / effective_spacing)))
        sampled = _resample_contour(cnt, n_pts)
        k = len(sampled)
        if k < 2:
            continue
        all_points.append(sampled)
        for i in range(k):
            u = offset + i
            v = offset + ((i + 1) % k)
            if u != v:
                contour_edge_list.append((u, v))
        offset += k

    if not all_points:
        return FrameGraph(
            points=np.zeros((0, 2), dtype=np.float32),
            contour_edges=np.zeros((0, 2), dtype=np.int32),
            mesh_edges=np.zeros((0, 2), dtype=np.int32),
            degrees=np.zeros((0,), dtype=np.int32),
        )

    points = np.vstack(all_points).astype(np.float32)
    n_total = len(points)

    contour_edge_set: set[tuple[int, int]] = set()
    for u, v in contour_edge_list:
        a, b = (u, v) if u < v else (v, u)
        contour_edge_set.add((a, b))

    # Build proximity/Delaunay edges to create rich graph topology & degree variation
    mesh_edge_set: set[tuple[int, int]] = set()
    max_mesh_dist = effective_spacing * mesh_dist_factor
    if n_total >= 4:
        try:
            tri = Delaunay(points)
            for simplex in tri.simplices:
                for i in range(3):
                    u = int(simplex[i])
                    v = int(simplex[(i + 1) % 3])
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) in contour_edge_set or (a, b) in mesh_edge_set:
                        continue
                    dist = float(np.linalg.norm(points[a] - points[b]))
                    if dist <= max_mesh_dist:
                        mesh_edge_set.add((a, b))
        except Exception:
            # Degenerate collinear point configurations can raise QhullError
            pass

    contour_edges = (
        np.array(sorted(contour_edge_set), dtype=np.int32)
        if contour_edge_set
        else np.zeros((0, 2), dtype=np.int32)
    )
    mesh_edges = (
        np.array(sorted(mesh_edge_set), dtype=np.int32)
        if mesh_edge_set
        else np.zeros((0, 2), dtype=np.int32)
    )

    degrees = np.zeros((n_total,), dtype=np.int32)
    for edges in (contour_edges, mesh_edges):
        if len(edges) > 0:
            np.add.at(degrees, edges[:, 0], 1)
            np.add.at(degrees, edges[:, 1], 1)

    return FrameGraph(
        points=points,
        contour_edges=contour_edges,
        mesh_edges=mesh_edges,
        degrees=degrees,
    )
