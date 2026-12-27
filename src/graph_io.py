"""Packed CSR time-domain graph export/import in compressed NumPy (.npz) format."""

from pathlib import Path
import numpy as np

from tracker import TrackedFrame


class TemporalGraphWriter:
    """Accumulates TrackedFrame objects and writes a packed CSR .npz archive."""

    def __init__(self, fps: float, width: int, height: int) -> None:
        self.fps = float(fps)
        self.width = int(width)
        self.height = int(height)

        self._node_ptr: list[int] = [0]
        self._edge_ptr: list[int] = [0]
        self._xy_chunks: list[np.ndarray] = []
        self._id_chunks: list[np.ndarray] = []
        self._deg_chunks: list[np.ndarray] = []
        self._op_chunks: list[np.ndarray] = []
        self._edge_chunks: list[np.ndarray] = []
        self._edge_type_chunks: list[np.ndarray] = []

    def append(self, frame: TrackedFrame) -> None:
        """Append a single frame's graph to the archive buffer."""
        n_nodes = len(frame.points)
        self._node_ptr.append(self._node_ptr[-1] + n_nodes)
        if n_nodes > 0:
            self._xy_chunks.append(frame.points.astype(np.float16))
            self._id_chunks.append(frame.node_ids.astype(np.int32))
            self._deg_chunks.append(frame.degrees.astype(np.float16))
            self._op_chunks.append(np.round(frame.opacities * 255.0).astype(np.uint8))

        n_c = len(frame.contour_edges)
        n_m = len(frame.mesh_edges)
        self._edge_ptr.append(self._edge_ptr[-1] + n_c + n_m)
        if n_c > 0:
            self._edge_chunks.append(frame.contour_edges.astype(np.uint16))
            self._edge_type_chunks.append(np.zeros((n_c,), dtype=np.uint8))
        if n_m > 0:
            self._edge_chunks.append(frame.mesh_edges.astype(np.uint16))
            self._edge_type_chunks.append(np.ones((n_m,), dtype=np.uint8))

    def save(self, path: str | Path) -> Path:
        """Write the compressed CSR .npz archive to `path`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        xy = np.vstack(self._xy_chunks) if self._xy_chunks else np.zeros((0, 2), dtype=np.float16)
        node_id = (
            np.concatenate(self._id_chunks) if self._id_chunks else np.zeros((0,), dtype=np.int32)
        )
        degrees = (
            np.concatenate(self._deg_chunks) if self._deg_chunks else np.zeros((0,), dtype=np.float16)
        )
        opacities = (
            np.concatenate(self._op_chunks) if self._op_chunks else np.zeros((0,), dtype=np.uint8)
        )
        edges = (
            np.vstack(self._edge_chunks)
            if self._edge_chunks
            else np.zeros((0, 2), dtype=np.uint16)
        )
        edge_type = (
            np.concatenate(self._edge_type_chunks)
            if self._edge_type_chunks
            else np.zeros((0,), dtype=np.uint8)
        )

        np.savez_compressed(
            out_path,
            fps=np.array(self.fps, dtype=np.float32),
            width=np.array(self.width, dtype=np.int32),
            height=np.array(self.height, dtype=np.int32),
            num_frames=np.array(len(self._node_ptr) - 1, dtype=np.int32),
            node_ptr=np.array(self._node_ptr, dtype=np.int32),
            xy=xy,
            node_id=node_id,
            degrees=degrees,
            opacities=opacities,
            edge_ptr=np.array(self._edge_ptr, dtype=np.int32),
            edges=edges,
            edge_type=edge_type,
        )
        return out_path
