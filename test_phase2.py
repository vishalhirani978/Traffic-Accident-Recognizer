import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from alerts import TelegramAlertSender
from confirm import AccidentConfirmer
from outputs import EventOutputManager
from train_accident_model import validate_yolo_dataset


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return list(self._data)


class _FakeBoxes:
    def __init__(self, classes, confs):
        self.cls = _FakeTensor(classes)
        self.conf = _FakeTensor(confs)

    def __len__(self):
        return len(self.cls._data)


class _FakeResult:
    def __init__(self, classes, confs):
        self.boxes = _FakeBoxes(classes, confs) if classes else None


class _FakeConfirmModel:
    def __init__(self, sequence):
        self.names = {0: "accident", 1: "normal"}
        self._sequence = list(sequence)
        self._idx = 0

    def predict(self, frame, **kwargs):
        item = self._sequence[min(self._idx, len(self._sequence) - 1)]
        self._idx += 1
        return [_FakeResult(item[0], item[1])]


def _make_jpeg_bytes():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_confirmation_model():
    jpeg = _make_jpeg_bytes()
    frames = [(i * 0.1, i, jpeg) for i in range(9)]

    # 3 sampled frames (stride 3 -> indices 0, 3, 6): 2 hits -> confirmed
    model_hit = _FakeConfirmModel([([0], [0.82]), ([1], [0.90]), ([0], [0.76])])
    confirmer = AccidentConfirmer(model=model_hit)
    res = confirmer.confirm_event(frames)
    assert res["confirmed"] is True and res["hits"] == 2
    assert abs(res["score"] - 0.82) < 1e-6
    print("PASS Phase 2 confirmation positive test")

    # Only 1 hit -> below CONFIRM_MIN_HITS (2) -> unconfirmed
    model_miss = _FakeConfirmModel([([0], [0.70]), ([1], [0.90]), ([1], [0.85])])
    confirmer_miss = AccidentConfirmer(model=model_miss)
    res_miss = confirmer_miss.confirm_event(frames)
    assert res_miss["confirmed"] is False and res_miss["hits"] == 1
    print("PASS Phase 2 confirmation negative test")


def test_dataset_validator():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split in ("train", "val"):
            (root / split / "images").mkdir(parents=True)
            (root / split / "labels").mkdir(parents=True)
            cv2.imwrite(str(root / split / "images" / "sample.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
            (root / split / "labels" / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        yaml_path = root / "data.yaml"
        yaml_path.write_text(
            "train: train/images\nval: val/images\nnc: 2\nnames: ['accident', 'rickshaw']\n",
            encoding="utf-8",
        )

        valid, errors = validate_yolo_dataset(yaml_path)
        assert valid and not errors, f"Expected valid dataset, got {errors}"

        # Corrupt label (out-of-range class ID 5)
        (root / "val" / "labels" / "sample.txt").write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        valid_bad, errors_bad = validate_yolo_dataset(yaml_path)
        assert not valid_bad and errors_bad
        print("PASS Phase 2 YOLO dataset validator tests")


def test_telegram_alerts():
    # Ensure missing env vars fail clearly
    old_tok = os.environ.pop("TEST_TG_TOKEN", None)
    old_cid = os.environ.pop("TEST_TG_CHAT", None)
    try:
        try:
            TelegramAlertSender(token_env="TEST_TG_TOKEN", chat_id_env="TEST_TG_CHAT")
            raise AssertionError("Expected RuntimeError when env vars are missing")
        except RuntimeError:
            pass

        os.environ["TEST_TG_TOKEN"] = "123:fake"
        os.environ["TEST_TG_CHAT"] = "999999"

        captured = {}

        class _FakeResp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): return False

        def fake_opener(req, timeout=10.0):
            captured["url"] = req.full_url
            captured["data"] = req.data
            captured["headers"] = dict(req.header_items())
            return _FakeResp()

        sender = TelegramAlertSender(
            token_env="TEST_TG_TOKEN",
            chat_id_env="TEST_TG_CHAT",
            opener=fake_opener,
        )
        caption = sender.format_caption(
            {"type": "collision", "timestamp": 4.2, "score": 0.81},
            "14,22",
            "car",
            "lane_2",
            confirmed=True,
            confirm_score=0.88,
        )
        ok = sender.send_alert_sync(caption, snapshot_bytes=_make_jpeg_bytes())
        assert ok
        assert captured["url"].endswith("/bot123:fake/sendPhoto")
        assert b"CONFIRMED (0.88)" in captured["data"]
        assert b"event_snapshot.jpg" in captured["data"]
        print("PASS Phase 2 Telegram alert payload & env-var test")
    finally:
        os.environ.pop("TEST_TG_TOKEN", None)
        os.environ.pop("TEST_TG_CHAT", None)
        if old_tok is not None:
            os.environ["TEST_TG_TOKEN"] = old_tok
        if old_cid is not None:
            os.environ["TEST_TG_CHAT"] = old_cid


def test_output_manager_with_phase2():
    with tempfile.TemporaryDirectory() as tmp:
        import outputs as out_mod
        orig_out = out_mod.OUTPUT_DIR
        out_mod.OUTPUT_DIR = tmp
        try:
            # Re-bind OUTPUT_DIR in EventOutputManager module globals
            jpeg = _make_jpeg_bytes()
            model_hit = _FakeConfirmModel([([0], [0.85]), ([0], [0.91])])
            confirmer = AccidentConfirmer(model=model_hit)

            sent_alerts = []

            class _FakeSender:
                def send_alert_async(self, event, track_ids, classes, region, **kwargs):
                    sent_alerts.append((event["type"], track_ids, kwargs.get("confirmed")))

                def wait_pending(self):
                    pass

            mgr = EventOutputManager(25.0, {"lane_1": [(0, 0), (100, 0), (100, 100), (0, 100)]}, confirmer=confirmer, alert_sender=_FakeSender())
            mgr.clips_dir = os.path.join(tmp, "clips")
            mgr.logs_dir = os.path.join(tmp, "logs")
            os.makedirs(mgr.clips_dir, exist_ok=True)
            os.makedirs(mgr.logs_dir, exist_ok=True)
            mgr.csv_path = os.path.join(mgr.logs_dir, "events.csv")

            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            for i in range(6):
                mgr.add_frame(frame, i * 0.1, i + 1)
            event = {"type": "collision", "track_ids": [1, 2], "score": 0.75, "bbox": [10, 10, 50, 50], "timestamp": 0.5}
            vehicles = [{"track_id": 1, "class_name": "car", "center": (30, 30)}, {"track_id": 2, "class_name": "car", "center": (35, 35)}]
            mgr.register_events([event], vehicles, 6)
            mgr.finish()

            assert len(sent_alerts) == 1
            assert sent_alerts[0] == ("collision", "1,2", True)
            print("PASS Phase 2 EventOutputManager integration test")
        finally:
            out_mod.OUTPUT_DIR = orig_out


def main():
    test_confirmation_model()
    test_dataset_validator()
    test_telegram_alerts()
    test_output_manager_with_phase2()
    print("\nAll Phase 2 tests passed.")


if __name__ == "__main__":
    main()
