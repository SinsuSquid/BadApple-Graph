# Bad Apple!! Graph

![Bad Apple!! Graph Preview](bad_apple_5sec.gif)

**[Watch the full video on YouTube](https://youtu.be/f9sr_kHf0A0)**

An algorithmic visualization of **Bad Apple!!** rendered as a dynamically evolving, temporally tracked **node-and-edge graph** in high-contrast monochrome (`1440×1080` at `30 fps`, muxed with the original audio).

---

## Pipeline Overview

Each `480×360` input frame is processed through three stages:

1. **Dynamic Contour & Mesh Extraction** (`src/graph_extractor.py`) — Converts binary silhouettes into a planar-like node-and-edge graph $G_t = (V_t, E_t)$ with adaptive node density.
2. **Temporal Node Tracking** (`src/tracker.py`) — Solves optimal bipartite matching between consecutive frames to smooth motion, preserve node identity, and fade births/deaths.
3. **Monochrome Degree-Scaled Rendering** (`src/renderer.py`) — Upsizes coordinates `3×` to `1440×1080`, scales node radii by smoothed graph degree, and composites a Gaussian bloom pass into `ffmpeg` (`libopenh264` + AAC audio copy).

---

## Mathematical Details

### 1. Polarity Normalization & Contour Extraction

Given a grayscale frame $I_t(x, y) \in [0, 255]$ of size $W \times H = 480 \times 360$:

```math
B_t(x, y) = \begin{cases} 255 & \text{if } I_t(x, y) > 127 \\ 0 & \text{otherwise} \end{cases}
```

Because *Bad Apple!!* frequently inverts foreground/background polarity, we sample the four corner pixels $\lbrace B_t(0,0), B_t(W-1,0), B_t(0,H-1), B_t(W-1,H-1)\rbrace$. If their sum is $\ge 510$ (majority white background), we invert $B_t \leftarrow 255 - B_t$ so contours always enclose the foreground silhouettes consistently.

Closed contours $\lbrace C_1, C_2, \dots, C_m\rbrace$ are extracted via `cv2.findContours`, discarding tiny noise contours with arc length $L(C_k) < L_{\min} = 24.0\text{ px}$ and outer-frame border artifacts.

---

### 2. Dynamic Arc-Length Resampling

Let the total valid contour perimeter in frame $t$ be:

```math
P_t = \sum_{k} L(C_k)
```

To keep sparse scenes minimalist while preventing dense multi-character scenes from cluttering, the effective node spacing $s_{\text{eff}}$ adapts dynamically to a node budget $N_{\max} = 420$ (with base spacing $s_0 = 13.0\text{ px}$):

```math
s_{\text{eff}} = \begin{cases} s_0 & \text{if } \dfrac{P_t}{s_0} \le N_{\max} \\[6pt] \dfrac{P_t}{N_{\max}} & \text{otherwise} \end{cases}
```

Each contour $C_k$ receives $n_k = \max(4, \operatorname{round}(L(C_k) / s_{\text{eff}}))$ vertices. Parameterizing $C_k$ by cumulative Euclidean arc length $\ell_j = \sum_{r=1}^{j} \lVert \mathbf{c}_r - \mathbf{c}_{r-1} \rVert_2$, vertices are sampled uniformly at distances:

```math
d_i = \frac{i}{n_k} L(C_k), \quad i = 0, 1, \dots, n_k - 1
```

---

### 3. Graph Topology: Contour + Filtered Delaunay Mesh

The edge set $E_t = E_{\text{contour}} \cup E_{\text{mesh}}$ combines two complementary structures:

1. **Contour Cycle Edges** ($E_{\text{contour}}$) connect adjacent vertices along each closed contour loop:

```math
(v_i, v_{(i+1) \bmod n_k}) \in E_{\text{contour}}
```

2. **Proximity Mesh Edges** ($E_{\text{mesh}}$): For $\lvert V_t \rvert \ge 4$, we compute the Delaunay triangulation $\operatorname{DT}(V_t)$ and retain any non-contour triangle edge whose Euclidean length satisfies:

```math
\lVert \mathbf{p}_u - \mathbf{p}_v \rVert_2 \le \gamma \cdot s_{\text{eff}}, \quad \gamma = 2.5
```

This bridges narrow silhouette features (limbs, wings, hair, joints) without stretching edges across empty background space. The instantaneous degree of vertex $v \in V_t$ is:

```math
\deg_t(v) = \bigl\lvert \lbrace e \in E_t : v \in e \rbrace \bigr\rvert
```

---

### 4. Temporal Node Tracking & Smoothing

To eliminate per-frame jitter while handling hard scene cuts cleanly, frame $t-1$'s tracked nodes $\lbrace \mathbf{p}^{(t-1)}_i \rbrace_{i=1}^{M}$ are matched to frame $t$'s extracted nodes $\lbrace \mathbf{q}^{(t)}_j \rbrace_{j=1}^{N}$ using the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) on the pairwise Euclidean distance matrix $D_{i,j} = \lVert \mathbf{p}^{(t-1)}_i - \mathbf{q}^{(t)}_j \rVert_2$:

```math
\pi^* = \arg\min_{\pi} \sum_{(i,j) \in \pi} D_{i,j}
```

A pair $(i, j) \in \pi^*$ is accepted as a temporal match if and only if $D_{i,j} \le d_{\max} = 28.0\text{ px}$. Matched nodes are smoothed via Exponential Moving Average (EMA):

```math
\begin{aligned}
\mathbf{p}^{(t)}_j &= \mathbf{p}^{(t-1)}_i + \alpha_p \left(\mathbf{q}^{(t)}_j - \mathbf{p}^{(t-1)}_i\right), & \alpha_p &= 0.70 \\
\tilde{d}^{(t)}_j &= \tilde{d}^{(t-1)}_i + \alpha_d \left(\deg_t(q_j) - \tilde{d}^{(t-1)}_i\right), & \alpha_d &= 0.50 \\
o^{(t)}_j &= \min\!\left(1,\, o^{(t-1)}_i + 0.40\right) & &
\end{aligned}
```

- **Unmatched new nodes** (appearing details or hard scene cuts): Spawn at $o = 0.40$ and fade in over 2–3 frames.
- **Unmatched previous nodes**: Decay by $\Delta o = -0.45$ per frame and are pruned once $o \le 0.05$.

---

### 5. Degree-Scaled Rendering & Monochrome Bloom

Coordinates are upscaled by $S = 3$ ($1440 \times 1080$). For each node $v$ with smoothed degree $\tilde{d}(v)$ and opacity $o(v)$, its rendered radius in pixels is:

```math
r(v) = \max\!\left(2,\, \operatorname{round}\!\left(r_0 + k_r \sqrt{\max\!\left(0,\, \tilde{d}(v) - 1\right)}\right)\right)
```

with $r_0 = 2.2\text{ px}$ and $k_r = 2.6\text{ px}$. Edge opacity is $\min(o_u, o_v)$, with contour edges rendered brighter (`240`) than internal mesh edges (`155`). A Gaussian bloom layer ($\sigma = 4.0$) is additively composited with weight $w_{\text{glow}} = 0.45$.

---

## Usage

```bash
# Setup environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python opencv-python-headless numpy scipy pillow

# Render full video
.venv/bin/python src/main.py --input BadApple.mp4 --output output/BadApple_Graph.mp4

# Export time-domain graph (packed CSR .npz, ~5.5 MB)
.venv/bin/python src/main.py --input BadApple.mp4 --export-npz BadApple_Graph.npz --no-video

# Render a 10s sample with preview PNGs
.venv/bin/python src/main.py --start-sec 30 --duration 10 --output output/sample.mp4 --preview-dir output/previews
```

---

## Time-Domain Graph Dataset (`BadApple_Graph.npz`)

The full 6,572-frame temporal graph is included in [`BadApple_Graph.npz`](BadApple_Graph.npz) using a **packed CSR (Compressed Sparse Row)** layout:

- `fps`, `width`, `height`, `num_frames` — video metadata (`30.0`, `480`, `360`, `6572`)
- `node_ptr` (`int32[T + 1]`) — frame `t` owns nodes `node_ptr[t] : node_ptr[t + 1]`
- `xy` (`float16[N_total, 2]`) — `(x, y)` coordinates in source pixel space
- `node_id` (`int32[N_total]`) — persistent node IDs across matched frames
- `degrees` (`float16[N_total]`) — temporally smoothed node degrees
- `opacities` (`uint8[N_total]`) — node opacity quantized to `0..255`
- `edge_ptr` (`int32[T + 1]`) — frame `t` owns edges `edge_ptr[t] : edge_ptr[t + 1]`
- `edges` (`uint16[E_total, 2]`) — local `(u, v)` node index pairs within frame `t`
- `edge_type` (`uint8[E_total]`) — `0` = contour edge, `1` = Delaunay mesh edge

```python
import numpy as np

data = np.load("BadApple_Graph.npz")
t = 900  # frame index
n0, n1 = data["node_ptr"][t], data["node_ptr"][t + 1]
e0, e1 = data["edge_ptr"][t], data["edge_ptr"][t + 1]

xy = data["xy"][n0:n1]           # (N_t, 2)
ids = data["node_id"][n0:n1]     # (N_t,)
edges = data["edges"][e0:e1]     # (E_t, 2)
```
