"""Negative controls against real archived inputs. No training or network required."""

import io
import shlex
import tempfile
import unittest
import zipfile
from pathlib import Path

from audit import ROOT, export, inspect_run, validate_command


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.z = zipfile.ZipFile(ROOT / "evidence.zip")
        self.addCleanup(self.z.close)
        self.endpoint = next(
            n for n in self.z.namelist() if n.endswith("/endpoint.json")
        )
        self.prefix = self.endpoint.removesuffix("endpoint.json")

    def test_duplicate_flag(self):
        r, _, _ = inspect_run(self.z, self.endpoint)
        flags = shlex.split(self.z.read(self.prefix + "command.txt").decode())
        with self.assertRaisesRegex(ValueError, "unexpected flags"):
            validate_command(
                flags + ["--seed", "777"], r["dataset"], r["seed"], r["arm"]
            )

    def test_missing_epoch(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as copy:
            for name in self.z.namelist():
                if name.startswith(self.prefix):
                    data = self.z.read(name)
                    if name.endswith("train.log"):
                        data = data.replace(b"INFO:root:Epoch 100\n", b"")
                    copy.writestr(name, data)
        with (
            zipfile.ZipFile(buf) as z,
            self.assertRaisesRegex(ValueError, "epoch order"),
        ):
            inspect_run(z, self.endpoint)

    def test_partial_panel(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as copy:
            for name in self.z.namelist():
                if name.startswith(self.prefix):
                    copy.writestr(name, self.z.read(name))
        with (
            tempfile.TemporaryDirectory() as d,
            self.assertRaisesRegex(ValueError, "coverage"),
        ):
            export(buf, Path(d))

    def test_modified_metrics(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as copy:
            for name in self.z.namelist():
                if name.startswith(self.prefix):
                    copy.writestr(
                        name,
                        self.z.read(name)
                        + (b" " if name.endswith("_metrics.json") else b""),
                    )
        with (
            zipfile.ZipFile(buf) as z,
            self.assertRaisesRegex(ValueError, "metrics hash"),
        ):
            inspect_run(z, self.endpoint)


if __name__ == "__main__":
    unittest.main()
