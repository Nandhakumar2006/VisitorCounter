"""Unit and crash-recovery tests for the visitor counter pipeline."""
import json
import sqlite3

import numpy as np

from vcount.detector import Detection
from vcount.recognition import Gallery
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.visits import Visits


def _det(x1, y1, x2, y2, score=0.9):
    kps = np.zeros((5, 2), dtype=np.float32)
    return Detection(np.array([x1, y1, x2, y2], dtype=np.float32), score, kps)


def test_tracker_motion_prediction_and_expiry():
    tr_mgr = Tracker(max_age_s=1.0, iou_threshold=0.3)
    matched, new, removed = tr_mgr.update([_det(100, 100, 160, 160)], t=0.0)
    assert len(new) == 1 and not matched and not removed
    tid = new[0].track_id

    # Move box slightly and verify track stays matched
    matched, new, removed = tr_mgr.update([_det(115, 100, 175, 160)], t=0.1)
    assert len(matched) == 1 and matched[0].track_id == tid
    assert matched[0].det_count == 2

    # Disappear beyond max_age_s -> removed
    matched, new, removed = tr_mgr.update([], t=1.5)
    assert len(removed) == 1 and removed[0].track_id == tid


def test_visits_entry_exit_and_close_all():
    visits = Visits(exit_grace_s=2.0)
    bbox = np.array([10, 10, 50, 50], dtype=np.float32)
    crop = np.zeros((40, 40, 3), dtype=np.uint8)

    ev1 = visits.seen(1, 1.0, bbox, crop, 0.5, bbox, crop)
    assert ev1 is not None and ev1.event == "entry" and ev1.video_time_s == 0.5

    # Still within grace period -> no duplicate entry, no exit
    assert visits.seen(1, 2.0, bbox, crop, 0.5, bbox, crop) is None
    assert visits.expire(3.5) == []

    # Past grace period -> exit stamped at last sighting (2.0)
    exits = visits.expire(4.5)
    assert len(exits) == 1 and exits[0].event == "exit" and exits[0].video_time_s == 2.0

    # Open visit closed at end of file
    visits.seen(2, 5.0, bbox, crop, 5.0, bbox, crop)
    closed = visits.close_all()
    assert len(closed) == 1 and closed[0].face_id == 2 and closed[0].event == "exit"


def test_gallery_matching_and_cap():
    g = Gallery(threshold=0.4, max_per_id=2)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    g.add(1, e1)
    g.add(1, e1)
    g.add(1, e1)
    assert len(g.embs[1]) == 2  # capped at max_per_id

    fid, sim = g.match(e1)
    assert fid == 1 and sim > 0.99
    fid_none, _ = g.match(e2)
    assert fid_none is None


def test_store_crash_reconciliation(tmp_path):
    store = Store(tmp_path, source_name="my_cam_video")
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512)
    fid = store.add_face(emb, 1.0)
    from vcount.visits import Event
    crop = np.full((32, 32, 3), 128, dtype=np.uint8)
    ev = Event(fid, "entry", 1.25, np.array([10, 10, 42, 42]), crop)
    store.add_event(ev)
    store.flush()
    store.close()

    # Verify per-video entry crop was also saved
    by_vid = list((tmp_path / "logs" / "by_video" / "my_cam_video" / "entries").glob("*.jpg"))
    assert len(by_vid) == 1

    # Simulate a torn last line in events.jsonl after a crash
    jsonl = tmp_path / "events.jsonl"
    jsonl.write_text(jsonl.read_text(encoding="utf-8") + '{"face_id": 1, "torn', encoding="utf-8")

    # Re-opening Store reconciles the torn line cleanly
    store2 = Store(tmp_path)
    store2.close()
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["face_id"] == fid

    db = sqlite3.connect(tmp_path / "visitors.db")
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    db.close()
