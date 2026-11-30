"""Optional annotated video writer and frame renderer for visualization."""
from pathlib import Path

import cv2


def render_annotated_frame(frame, t, tracks, unique_count, inside_count, recent_events):
    """Return a copy of `frame` with face boxes, landmarks, visitor IDs, HUD counts, and event banners."""
    vis = frame.copy()

    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr.det.bbox]
        if tr.face_id is not None:
            color = (0, 220, 0)
            label = f"Visitor #{tr.face_id}"
        else:
            color = (0, 165, 255)
            label = f"Track #{tr.track_id} (checking)"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        for kx, ky in tr.det.kps:
            cv2.circle(vis, (int(round(kx)), int(round(ky))), 2, (255, 255, 0), -1)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(vis, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    overlay = vis.copy()
    cv2.rectangle(overlay, (12, 12), (310, 108), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)
    cv2.putText(vis, f"Unique Visitors: {unique_count}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2)
    cv2.putText(vis, f"Inside Now:      {inside_count}", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(vis, f"Video Time:      {t:.2f}s", (24, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    y_off = 138
    for ev_t, ev_type, fid in recent_events[-3:]:
        b_color = (0, 200, 0) if ev_type == "entry" else (0, 70, 240)
        msg = f"{ev_type.upper()}: Visitor #{fid} at {ev_t:.2f}s"
        cv2.putText(vis, msg, (24, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.7, b_color, 2)
        y_off += 30

    return vis


class Visualizer:
    """Draws overlays onto frames and saves an MP4 (and/or forwards JPEG frames to a live callback)."""

    def __init__(self, out_path=None, fps=25.0, on_frame=None):
        self.out_path = Path(out_path) if out_path else None
        if self.out_path is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.on_frame = on_frame
        self.writer = None

    def draw(self, frame, t, tracks, unique_count, inside_count, recent_events):
        vis = render_annotated_frame(frame, t, tracks, unique_count, inside_count, recent_events)
        if self.out_path is not None:
            if self.writer is None:
                h, w = vis.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (w, h))
            self.writer.write(vis)
        if self.on_frame is not None:
            self.on_frame(vis)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
