"""CLI entry point for rendering Bad Apple!! as a dynamic node-and-edge graph video."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
import cv2

from graph_extractor import extract_frame_graph
from renderer import MonochromeGraphRenderer
from tracker import TemporalGraphTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Bad Apple!! as a node-and-edge graph.")
    parser.add_argument("--input", default="BadApple.mp4", help="Input video path")
    parser.add_argument("--output", default="output/BadApple_Graph.mp4", help="Output MP4 path")
    parser.add_argument("--scale", type=int, default=3, help="Upscale factor (default: 3 -> 1440x1080)")
    parser.add_argument("--base-spacing", type=float, default=13.0, help="Base contour node spacing")
    parser.add_argument("--max-nodes", type=int, default=420, help="Max nodes per frame")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration in seconds (0 = full)")
    parser.add_argument(
        "--preview-dir",
        default="",
        help="Optional directory to save sample preview PNG frames",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"Error: Could not open {input_path}", file=sys.stderr)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(round(args.start_sec * fps))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    if args.duration > 0:
        frames_to_process = min(total_frames - start_frame, int(round(args.duration * fps)))
    else:
        frames_to_process = total_frames - start_frame

    renderer = MonochromeGraphRenderer(src_width=src_w, src_height=src_h, scale=args.scale)
    tracker = TemporalGraphTracker()

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{renderer.width}x{renderer.height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if args.start_sec > 0:
        ffmpeg_cmd += ["-ss", f"{args.start_sec:.3f}"]
    if args.duration > 0:
        ffmpeg_cmd += ["-t", f"{args.duration:.3f}"]
    ffmpeg_cmd += [
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libopenh264",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "4500k",
        "-c:a",
        "copy",
        "-shortest",
        str(output_path),
    ]

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    preview_indices = (
        {
            0,
            frames_to_process // 4,
            frames_to_process // 2,
            (3 * frames_to_process) // 4,
        }
        if preview_dir
        else set()
    )

    t0 = time.time()
    processed = 0
    try:
        for idx in range(frames_to_process):
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            graph = extract_frame_graph(
                gray,
                base_spacing=args.base_spacing,
                max_nodes=args.max_nodes,
            )
            tracked = tracker.update(graph)
            rendered = renderer.render(tracked)

            if idx in preview_indices and preview_dir is not None:
                cv2.imwrite(str(preview_dir / f"preview_{idx:05d}.png"), rendered)

            proc.stdin.write(rendered.tobytes())
            processed += 1

            if processed % 300 == 0 or processed == frames_to_process:
                elapsed = time.time() - t0
                rate = processed / max(elapsed, 1e-6)
                eta = (frames_to_process - processed) / max(rate, 1e-6)
                print(
                    f"[{processed}/{frames_to_process}] "
                    f"{rate:.1f} fps | ETA {eta:.1f}s | "
                    f"nodes={len(tracked.points)} edges={len(tracked.contour_edges) + len(tracked.mesh_edges)}",
                    flush=True,
                )
    finally:
        cap.release()
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            print(f"FFmpeg exited with code {ret}:\n{stderr_out}", file=sys.stderr)
            sys.exit(ret)

    print(f"Done! Rendered {processed} frames to {output_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
