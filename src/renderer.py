"""High-contrast monochrome renderer for Bad Apple!! Graph."""

import cv2
import numpy as np

from tracker import TrackedFrame


class MonochromeGraphRenderer:
    """Renders tracked node-and-edge graphs with degree-based node sizing and glow."""

    def __init__(
        self,
        src_width: int = 480,
        src_height: int = 360,
        scale: int = 3,
        bg_color: tuple[int, int, int] = (10, 10, 14),
        base_node_radius: float = 2.2,
        degree_radius_scale: float = 2.6,
        glow_strength: float = 0.45,
    ) -> None:
        self.src_width = src_width
        self.src_height = src_height
        self.scale = scale
        self.width = src_width * scale
        self.height = src_height * scale
        self.bg_color = bg_color
        self.base_node_radius = base_node_radius
        self.degree_radius_scale = degree_radius_scale
        self.glow_strength = glow_strength

    def render(self, frame: TrackedFrame) -> np.ndarray:
        """Render a TrackedFrame into a BGR uint8 image."""
        canvas = np.empty((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = self.bg_color

        n_pts = len(frame.points)
        if n_pts == 0:
            return canvas

        glow_layer = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        pts_scaled = np.round(frame.points * self.scale).astype(np.int32)
        opacities = frame.opacities
        degrees = frame.degrees

        # 1. Draw internal proximity/Delaunay edges (softer silver)
        mesh_thick = max(1, int(round(0.45 * self.scale)))
        for u, v in frame.mesh_edges:
            op = float(min(opacities[u], opacities[v]))
            if op <= 0.05:
                continue
            val = int(155 * op)
            p1 = (int(pts_scaled[u, 0]), int(pts_scaled[u, 1]))
            p2 = (int(pts_scaled[v, 0]), int(pts_scaled[v, 1]))
            cv2.line(canvas, p1, p2, (val, val, int(val * 1.03)), mesh_thick, cv2.LINE_AA)

        # 2. Draw primary silhouette contour edges (bright crisp white)
        contour_thick = max(1, int(round(0.65 * self.scale)))
        for u, v in frame.contour_edges:
            op = float(min(opacities[u], opacities[v]))
            if op <= 0.05:
                continue
            val = int(240 * op)
            p1 = (int(pts_scaled[u, 0]), int(pts_scaled[u, 1]))
            p2 = (int(pts_scaled[v, 0]), int(pts_scaled[v, 1]))
            color = (val, val, min(255, int(val * 1.02)))
            cv2.line(canvas, p1, p2, color, contour_thick, cv2.LINE_AA)
            cv2.line(glow_layer, p1, p2, color, contour_thick + 1, cv2.LINE_AA)

        # 3. Draw nodes sized by graph degree
        for i in range(n_pts):
            op = float(opacities[i])
            if op <= 0.05:
                continue
            deg = float(degrees[i])
            radius = self.base_node_radius + self.degree_radius_scale * np.sqrt(
                max(0.0, deg - 1.0)
            )
            r_px = max(2, int(round(radius)))
            cx, cy = int(pts_scaled[i, 0]), int(pts_scaled[i, 1])

            # High-degree hubs glow brighter pure white; low-degree nodes are crisp light gray
            brightness = min(255, int((205 + min(50, deg * 8)) * op))
            node_color = (brightness, brightness, brightness)
            cv2.circle(canvas, (cx, cy), r_px, node_color, -1, cv2.LINE_AA)
            cv2.circle(glow_layer, (cx, cy), r_px + 1, node_color, -1, cv2.LINE_AA)

        # 4. Composite subtle monochrome bloom
        if self.glow_strength > 0.0:
            blurred = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=4.0, sigmaY=4.0)
            canvas = cv2.addWeighted(canvas, 1.0, blurred, self.glow_strength, 0)

        return canvas
