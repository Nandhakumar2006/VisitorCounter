"""IoU tracker run on detection cycles. Track lifetime is in seconds of video time."""
from dataclasses import dataclass
from itertools import count

import numpy as np


def iou(a, b):
    """IoU matrix between box arrays a (N, 4) and b (M, 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass(eq=False)
class Track:
    track_id: int
    det: object  # latest Detection
    first_t: float
    last_t: float
    first_bbox: np.ndarray
    face_id: int = None
    first_crop: np.ndarray = None
    velocity: np.ndarray = None  # [vx, vy] in pixels/sec for motion-predicted IoU
    det_count: int = 1

    def predicted_bbox(self, t):
        if self.velocity is None or t <= self.last_t:
            return self.det.bbox
        dt = min(t - self.last_t, 0.5)
        shift = np.array([self.velocity[0] * dt, self.velocity[1] * dt, self.velocity[0] * dt, self.velocity[1] * dt])
        return self.det.bbox + shift


class Tracker:
    def __init__(self, max_age_s, iou_threshold=0.3):
        self.max_age_s = max_age_s
        self.iou_threshold = iou_threshold
        self.tracks = []
        self._ids = count(1)

    def update(self, dets, t):
        """Associate detections with tracks using motion-predicted IoU + center-distance fallback."""
        matched, used = [], set()
        if self.tracks and dets:
            pred_boxes = np.array([tr.predicted_bbox(t) for tr in self.tracks], dtype=float)
            det_boxes = np.array([d.bbox for d in dets], dtype=float)
            m = iou(pred_boxes, det_boxes)
            for ti, di in sorted(np.argwhere(m >= self.iou_threshold), key=lambda p: -m[p[0], p[1]]):
                tr = self.tracks[ti]
                if di in used or tr in matched:
                    continue
                self._assign(tr, dets[di], t)
                matched.append(tr)
                used.add(di)

            # Center-distance fallback for fast-moving small faces where IoU drops to 0 between skipped frames.
            unmatched_t = [ti for ti, tr in enumerate(self.tracks) if tr not in matched]
            unmatched_d = [di for di in range(len(dets)) if di not in used]
            if unmatched_t and unmatched_d:
                pc = (pred_boxes[unmatched_t, :2] + pred_boxes[unmatched_t, 2:]) * 0.5
                dc = (det_boxes[unmatched_d, :2] + det_boxes[unmatched_d, 2:]) * 0.5
                psize = np.maximum(pred_boxes[unmatched_t, 2] - pred_boxes[unmatched_t, 0],
                                   pred_boxes[unmatched_t, 3] - pred_boxes[unmatched_t, 1])
                dsize = np.maximum(det_boxes[unmatched_d, 2] - det_boxes[unmatched_d, 0],
                                   det_boxes[unmatched_d, 3] - det_boxes[unmatched_d, 1])
                dist = np.linalg.norm(pc[:, None, :] - dc[None, :, :], axis=2)
                max_dist = 1.5 * np.maximum(psize[:, None], dsize[None, :])
                pairs = np.argwhere(dist <= max_dist)
                for pi, pj in sorted(pairs, key=lambda p: dist[p[0], p[1]]):
                    ti, di = unmatched_t[pi], unmatched_d[pj]
                    tr = self.tracks[ti]
                    if di in used or tr in matched:
                        continue
                    self._assign(tr, dets[di], t)
                    matched.append(tr)
                    used.add(di)

        new = [Track(next(self._ids), d, t, t, d.bbox.copy()) for i, d in enumerate(dets) if i not in used]
        removed = [tr for tr in self.tracks if tr not in matched and t - tr.last_t > self.max_age_s]
        self.tracks = [tr for tr in self.tracks if tr not in removed] + new
        return matched, new, removed

    @staticmethod
    def _assign(tr, det, t):
        dt = t - tr.last_t
        if dt > 1e-4:
            old_c = (tr.det.bbox[:2] + tr.det.bbox[2:]) * 0.5
            new_c = (det.bbox[:2] + det.bbox[2:]) * 0.5
            v = (new_c - old_c) / dt
            tr.velocity = v if tr.velocity is None else 0.6 * v + 0.4 * tr.velocity
        tr.det, tr.last_t = det, t
        tr.det_count += 1
