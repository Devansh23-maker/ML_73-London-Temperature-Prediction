"""Offline orchestration tests; no live time, weather, or storage calls."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import v42_clock as clock


def fake_command(ntp, ready=None, sources=None, tracking=None):
    def invoke(*args):
        return {"timedatectl": ntp, "waitsync": ready, "sources": sources,
                "tracking": tracking}[args[0] if args[0] == "timedatectl" else args[2]]
    return invoke


TRACK = "Reference ID : 12345678 (192.0.2.1)\nStratum : 2\nLeap status : Normal"


class ClockTests(unittest.TestCase):
    def test_kernel_success(self):
        self.assertTrue(clock.synchronized(fake_command("yes")))

    def test_external_chrony_fallback(self):
        for ntp in ("no", None, "unexpected"):
            with self.subTest(ntp=ntp):
                self.assertTrue(clock.synchronized(fake_command(ntp, "ok", "^* 192.0.2.1", TRACK)))

    def test_fail_closed(self):
        for sources, tracking, ready in [
            ("^? 192.0.2.1", TRACK, "ok"),
            ("#* LOCAL", TRACK, "ok"),
            ("^* 192.0.2.1", TRACK.replace("12345678", "7F7F0101"), "ok"),
            ("^* 192.0.2.1", TRACK.replace("Normal", "Not synchronised"), "ok"),
            ("^* 192.0.2.1", TRACK.replace("Stratum : 2", "Stratum : 16"), "ok"),
            ("^* 192.0.2.1", TRACK, None),
            (None, None, "ok"),
        ]:
            with self.subTest(sources=sources, tracking=tracking, ready=ready):
                self.assertFalse(clock.synchronized(fake_command("no", ready, sources, tracking)))

    def test_bounded_wait(self):
        values = iter([False, False, True])
        sleeps = []
        clock.verify_clock(lambda: next(values), sleeps.append, attempts=3)
        self.assertEqual(sleeps, [5, 5])
        with self.assertRaisesRegex(SystemExit, "collection blocked"):
            clock.verify_clock(lambda: False, sleeps.append, attempts=2)

    def test_window(self):
        for created, now, expected in [
            ("2026-12-20T12:15:00Z", "2026-12-20T12:59:59Z", True),
            ("2026-12-20T17:21:00Z", "2026-12-20T17:21:01Z", False),
            ("2026-12-20T12:15:00Z", "2026-12-20T13:00:00Z", False),
            ("2026-12-20T12:15:00Z", "2026-12-21T12:30:00Z", False),
            ("2026-12-20T12:15:00Z", "2026-12-20T12:14:59Z", False),
        ]:
            with self.subTest(created=created, now=now):
                self.assertIs(clock.eligible(clock.created_time(created), clock.created_time(now)), expected)

    def test_reject_non_utc(self):
        for stamp in ("2026-12-20T12:15:00", "2026-12-20T12:15:00+05:30"):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                clock.created_time(stamp)

    def test_dispatch_gate_without_clock_probe(self):
        for stamp, attempt, expected in [
            ("2026-12-20T17:21:00Z", "1", "false"),
            ("2026-12-20T12:15:00Z", "2", "false"),
            ("2026-12-20T12:15:00Z", "1", "true"),
            ("2026-12-20T12:31:00Z", "1", "true"),
            ("2026-12-20T12:47:00Z", "1", "true"),
            ("2026-12-20T13:00:00Z", "1", "false"),
        ]:
            with self.subTest(stamp=stamp, attempt=attempt), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "output"
                with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output), "RUN_CREATED_UTC": stamp,
                                             "GITHUB_RUN_ATTEMPT": attempt}), patch("sys.argv", ["v42_clock", "created"]), patch.object(clock, "verify_clock", side_effect=AssertionError("Unexpected clock probe")):
                    clock.main()
                self.assertEqual(output.read_text(), f"eligible={expected}\n")

    def test_ready_rejects_late_and_unverified_clock(self):
        for now, verified, expected in [
            ("2026-12-20T12:30:00Z", True, "true"),
            ("2026-12-20T13:01:00Z", True, "false"),
            ("2026-12-20T12:30:00Z", False, None),
        ]:
            with self.subTest(now=now, verified=verified), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "output"
                with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output), "RUN_CREATED_UTC": "2026-12-20T12:15:00Z"}), patch("sys.argv", ["v42_clock", "ready"]), patch.object(clock, "datetime", wraps=clock.datetime) as dt, patch.object(clock, "verify_clock", side_effect=None if verified else SystemExit("clock blocked")):
                    dt.now.return_value = clock.created_time(now)
                    if verified:
                        clock.main()
                    else:
                        with self.assertRaises(SystemExit):
                            clock.main()
                if verified:
                    self.assertEqual(output.read_text(), f"eligible={expected}\n")
                else:
                    self.assertFalse(output.exists())

    def test_workflow_keeps_secrets_behind_both_checks(self):
        workflow = Path(".github/workflows/public-v4.yml").read_text()
        self.assertEqual(
            [line.strip() for line in workflow.splitlines() if line.strip().startswith("- cron:")],
            ["- cron: '15 12 * * *'", "- cron: '31 12 * * *'", "- cron: '47 12 * * *'"],
        )
        self.assertIn("group: thermocast-v4-single-writer", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        self.assertIn("timeout-minutes: 15", workflow)
        self.assertNotIn("workflow_dispatch", workflow)
        writer = workflow.split("      - name: Verify both protected public branches")[1]
        self.assertIn("if: steps.final_window.outputs.eligible == 'true'", writer)
        self.assertIn("scripts.public_v4 scheduled", writer)
        earlier = workflow.split("      - name: Verify both protected public branches")[0]
        self.assertNotIn("secrets.", earlier)
        self.assertIn("if: steps.dispatch.outputs.eligible == 'true'", earlier)
        self.assertIn("if: steps.window.outputs.eligible == 'true'", earlier)
