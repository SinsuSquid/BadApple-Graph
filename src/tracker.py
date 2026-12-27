"""Temporal node tracking and smooth interpolation across frames."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from graph_extractor import FrameGraph


@dataclass
class TrackedFrame:
    """Temporally smoothed graph ready for rendering."""

    points: np.ndarray  # (M, 2) float32
    degrees: np.ndarray  # (M,) float32
    opacities: np.ndarray  # (M,) float32
    contour_edges: np.ndarray  # (E1, 2) int32
    mesh_edges: np.ndarray  # (E2, 2) int32


class TemporalGraphTracker:
    """Matches and smoothly interpolates graph nodes across consecutive frames."""

    def __init__(
        self,
        max_match_dist: float = 28.0,
        pos_alpha: float = 0.70,
        deg_alpha: float = 0.50,
        fade_in_step: float = 0.40,
        fade_out_step: float = 0.45,
    ) -> None:
        self.max_match_dist = max_match_dist
        self.pos_alpha = pos_alpha
        self.deg_alpha = deg_alpha
        self.fade_in_step = fade_in_step
        self.fade_out_step = fade_out_step

        self._prev_points = np.zeros((0, 2), dtype=np.float32)
        self._prev_degrees = np.zeros((0,), dtype=np.float32)
        self._prev_opacities = np.zeros((0,), dtype=np.float32)

    def reset(self) -> None:
        """Clear tracking state (e.g. for a new video)."""
        self._prev_points = np.zeros((0, 2), dtype=np.float32)
        self._prev_degrees = np.zeros((0,), dtype=np.float32)
        self._prev_opacities = np.zeros((0,), dtype=np.float32)

    def update(self, graph: FrameGraph) -> TrackedFrame:
        """Match `graph` against the previous frame and return smoothed output."""
        curr_pts = graph.points
        curr_degs = graph.degrees.astype(np.float32)
        n_curr = len(curr_pts)
        n_prev = len(self._prev_points)

        if n_prev == 0:
            opacities = np.ones((n_curr,), dtype=np.float32)
            self._prev_points = curr_pts.copy()
            self._prev_degrees = curr_degs.copy()
            self._prev_opacities = opacities.copy()
            return TrackedFrame(
                points=curr_pts,
                degrees=curr_degs,
                opacities=opacities,
                contour_edges=graph.contour_edges,
                mesh_edges=graph.mesh_edges,
            )

        if n_curr == 0:
            # Fade out remaining previous nodes
            keep_mask = self._prev_opacities > self.fade_out_step
            pts = self._prev_points[keep_mask]
            degs = self._prev_degrees[keep_mask]
            ops = np.clip(self._prev_opacities[keep_mask] - self.fade_out_step, 0.0, 1.0)
            self._prev_points = pts
            self._prev_degrees = degs
            self._prev_opacities = ops
            return TrackedFrame(
                points=pts,
                degrees=degs,
                opacities=ops,
                contour_edges=np.zeros((0, 2), dtype=np.int32),
                mesh_edges=np.zeros((0, 2), dtype=np.int32),
            )

        dist_matrix = cdist(self._prev_points, curr_pts, metric="euclidean")
        row_ind, col_ind = linear_sum_assignment(dist_matrix)

        matched_prev: set[int] = set()
        matched_curr: set[int] = set()

        out_pts = curr_pts.copy()
        out_degs = curr_degs.copy()
        out_ops = np.full((n_curr,), self.fade_in_step, dtype=np.float32)

        for r, c in zip(row_ind, col_ind):
            if dist_matrix[r, c] <= self.max_match_dist:
                matched_prev.add(int(r))
                matched_curr.add(int(c))
                out_pts[c] = self._prev_points[r] + self.pos_alpha * (
                    curr_pts[c] - self._prev_points[r]
                )
                out_degs[c] = self._prev_degrees[r] + self.deg_alpha * (
                    curr_degs[c] - self._prev_degrees[r]
                )
                out_ops[c] = min(1.0, float(self._prev_opacities[r]) + self.fade_in_step)

        # Keep unmatched previous nodes briefly as they fade out
        fading_pts: list[np.ndarray] = []
        fading_degs: list[float] = []
        fading_ops: list[float] = []
        for r in range(n_prev):
            if r not in matched_prev:
                new_op = float(self._prev_opacities[r]) - self.fade_out_step
                if new_op > 0.05:
                    fading_pts.append(self._prev_points[r])
                    fading_degs.append(float(self._prev_degrees[r]))
                    fading_ops.append(new_op)

        # Current frame's active nodes stay at indices 0..n_curr-1 so edges remain valid
        self._prev_points = out_pts.copy()
        self._prev_degrees = out_degs.copy()
        self._prev_opacities = out_ops.copy()

        if fading_pts:
            render_pts = np.vstack([out_pts, np.array(fading_pts, dtype=np.float32)])
            render_degs = np.concatenate([out_degs, np.array(fading_degs, dtype=np.float32)])
            render_ops = np.concatenate([out_ops, np.array(fading_ops, dtype=np.float32)])
        else:
            render_pts = out_pts
            render_degs = out_degs
            render_ops = out_ops

        return TrackedFrame(
            points=render_pts,
            degrees=render_degs,
            opacities=render_ops,
            contour_edges=graph.contour_edges,
            mesh_edges=graph.mesh_edges,
        )
