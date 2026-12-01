"""Uploads, admin selection and browser callbacks must not mix up runs."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (ROOT, os.path.join(ROOT, "backend"), os.path.join(ROOT, "cricket_ball_speed")):
    if path not in sys.path:
        sys.path.insert(0, path)

from backend.video_service import VideoService  # noqa: E402
from backend import app_admin  # noqa: E402


class Upload:
    def __init__(self, name, data, barrier=None):
        self.filename, self.file = name, io.BytesIO(data)
        if barrier:
            read = self.file.read

            def waiting_read(n):
                if self.file.tell() == 0:
                    barrier.wait(timeout=10)   # both requests are mid-upload together
                return read(n)

            self.file.read = waiting_read


def content(path):
    with open(path, "rb") as f:
        return f.read()


class TestUploadIsolation(unittest.TestCase):
    def service(self, tmp):
        service = VideoService(upload_dir=os.path.join(tmp, "uploads"))
        service.get_video_metadata = lambda path: {}
        return service

    def test_every_upload_gets_its_own_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = self.service(tmp)
            first = service.save_uploaded_file_stream(Upload("clip.mp4", b"a" * 100))
            same = service.save_uploaded_file_stream(Upload("clip.mp4", b"a" * 100))
            other = service.save_uploaded_video("clip.mp4", b"b" * 100)
            paths = {r["file_path"] for r in (first, same, other)}
            self.assertEqual(len(paths), 3)
            self.assertEqual({r["original_file_name"] for r in (first, same, other)}, {"clip.mp4"})
            self.assertEqual(content(first["file_path"]), b"a" * 100)

    def test_concurrent_same_name_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, barrier, results = self.service(tmp), threading.Barrier(2), {}

            def send(data):
                results[data] = service.save_uploaded_file_stream(Upload("clip.mp4", data, barrier))

            threads = [threading.Thread(target=send, args=(d,)) for d in (b"a" * 5000, b"b" * 5000)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            self.assertEqual(len(os.listdir(service.upload_dir)), 2)
            for data, result in results.items():
                self.assertEqual(content(result["file_path"]), data)


class TestAdminRunSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.results, self.tasks = os.path.join(self.tmp, "results"), os.path.join(self.tmp, "tasks")
        os.makedirs(self.tasks)
        patches = [mock.patch.object(app_admin, "RESULTS_DIR", self.results),
                   mock.patch.object(app_admin, "TASKS_DIR", self.tasks)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_folder(self, run_id, status, files, age):
        folder = os.path.join(self.results, "runs", run_id)
        os.makedirs(folder)
        for name in files:
            path = os.path.join(folder, name)
            open(path, "w").close()
            os.utime(path, (age, age))
        with open(os.path.join(self.tasks, f"{run_id}.json"), "w") as f:
            json.dump({"status": status}, f)

    def test_incomplete_newer_run_is_ignored(self):
        self.run_folder("old", "completed", ["s_report.json", "s_final.mp4"], 1000)
        self.run_folder("new", "processing", ["s_report.json"], 2000)
        run = app_admin._selected_run("s")
        self.assertEqual(run["run_id"], "old")
        self.assertIn(os.path.join("old", "s_report.json"), run["report"])
        self.assertIn(os.path.join("old", "s_final.mp4"), run["video"])

    def test_video_is_never_borrowed_from_another_run(self):
        self.run_folder("old", "completed", ["s_report.json", "s_final.mp4"], 1000)
        self.run_folder("new", "completed", ["s_report.json"], 2000)
        run = app_admin._selected_run("s")
        self.assertEqual((run["run_id"], run["video"]), ("new", None))
        self.assertIn(os.path.join("old", "s_final.mp4"), app_admin._selected_run("s", "old")["video"])


class TestStaleBrowserResponses(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js not available")
    def test_old_task_cannot_overwrite_newer_selection(self):
        done = subprocess.run(["node", os.path.join(ROOT, "tests", "frontend_stale_responses.js")],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
