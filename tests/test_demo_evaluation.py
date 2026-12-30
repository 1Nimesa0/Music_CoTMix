import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import evaluate_demo as demo
from scripts.demo_metrics import metrics, paired


def result(track, pred):
    return dict(genre="rock", track=track, pred=pred, ms=10, status="FALLBACK",
                top3=[{"genre": "Pop"}, {"genre": "Rock"}])


class DemoEvaluationTests(unittest.TestCase):
    def test_include_uncertain_exclude_errors(self):
        rows = [result("1", "rock"), result("2", "pop"), {"error": "silent"}]
        m = metrics(rows, ["rock", "pop"])
        self.assertEqual((m["valid"], m["errors"], m["top1"], m["top3"]), (2, 1, .5, 1))
        self.assertEqual(m["confusion"]["rock"]["pop"], 1)
        self.assertAlmostEqual(m["macro_f1"], 2 / 3)
        self.assertEqual(metrics([rows[-1]], ["rock"]), {"errors": 1, "valid": 0})

    def test_pair_same_track_only(self):
        a = [result("1", "rock"), result("2", "pop"), result("3", "rock")]
        b = [result("2", "rock"), result("1", "pop")]
        self.assertEqual(paired(a, b), dict(pairs=2, lost=1, gained=1, changed=2))
        with self.assertRaises(ValueError):
            paired(a, b + b)

    def test_real_folders_reject_duplicates_and_unknown_labels(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(demo, "REAL", Path(tmp)):
            for name, data in [("files/rock/song.wav", b"original"),
                               ("mic/rock/song.wav", b"recording"),
                               ("mic/rock/copy.mp3", b"original"),
                               ("files/other/new.wav", b"other")]:
                p = Path(tmp) / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            issues = []
            inputs = list(demo.jobs(["rock"], "real", issues))
            self.assertEqual([j[:3] for j in inputs], [("files", "rock", "song"),
                                                      ("mic", "rock", "song")])
            self.assertEqual(len(issues), 2)

    def test_remote_preset_never_uploads(self):
        from unittest.mock import Mock
        session = Mock()
        session.post.return_value.status_code = 200
        session.post.return_value.json.return_value = {"error": "missing audio"}
        row = demo.collect(session, demo.RENDER, ("render_preset", "jazz", "jazz", None, ""), ["jazz"])
        self.assertNotIn("files", session.post.call_args.kwargs)
        self.assertEqual(row["error"], "missing audio")
