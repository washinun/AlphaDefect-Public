"""Run from game-v0.114.0: PYTHONPATH=python python -m unittest discover -s tests."""
import os
import unittest
from unittest.mock import Mock, patch

from sts2env.env import Sts2Env
from sts2rl.checkpoint_obs import checkpoint_reset_options, resolve_obs_format


EMA = ("ema.pt", {"obs_format": 28})
RAW = ("raw.pt", {"obs_format": 28})
NEW = ("new.pt", {"obs_format": 29})
OLD = ("legacy.pt", {})


class CheckpointFormatTests(unittest.TestCase):
    def test_metadata_beats_character_default(self):
        self.assertEqual(resolve_obs_format("IRONCLAD", [EMA]), 28)

    def test_explicit_and_json_preserve_other_options(self):
        opts = {"obs_format": 28, "loop_cut": True}
        for explicit, extra in [(28, {}), (None, opts), (28, opts)]:
            with self.subTest(explicit=explicit, extra=extra):
                self.assertEqual(checkpoint_reset_options("IRONCLAD", [EMA], explicit, extra),
                                 {**extra, "obs_format": 28})
        self.assertEqual(opts, {"obs_format": 28, "loop_cut": True})

    def test_legacy_defaults_and_explicit_format(self):
        self.assertEqual(checkpoint_reset_options("IRONCLAD", [OLD], None, {"loop_cut": True}),
                         {"loop_cut": True})
        self.assertEqual(resolve_obs_format("IRONCLAD", [OLD], 28), 28)

    def test_conflicting_explicit_options_fail(self):
        with self.assertRaisesRegex(ValueError, "conflicts with obs_format in --req-extra"):
            checkpoint_reset_options("IRONCLAD", [EMA], 28, {"obs_format": 29})
        with self.assertRaisesRegex(ValueError, r"29 conflicts.*ema.pt.*28"):
            resolve_obs_format("IRONCLAD", [EMA], 29)

    def test_ensemble(self):
        self.assertEqual(resolve_obs_format("IRONCLAD", [EMA, RAW]), 28)
        with self.assertRaisesRegex(ValueError, r"ema.pt=28, new.pt=29"):
            resolve_obs_format("IRONCLAD", [EMA, NEW], 28)

    def test_legacy_ensemble_member_is_not_silently_reinterpreted(self):
        self.assertEqual(resolve_obs_format("IRONCLAD", [OLD, NEW]), 29)
        self.assertEqual(resolve_obs_format("IRONCLAD", [OLD, EMA], 28), 28)
        with self.assertRaisesRegex(ValueError, r"legacy.pt.*--obs-format 28"):
            resolve_obs_format("IRONCLAD", [OLD, EMA])

    def test_invalid_format_is_not_coerced(self):
        for value in (True, "28", 28.0, 30):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_obs_format("IRONCLAD", [("bad.pt", {"obs_format": value})])
        with self.assertRaises(ValueError):
            checkpoint_reset_options("IRONCLAD", [EMA], 28, {"obs_format": 28.0})
        with self.assertRaises(ValueError):
            checkpoint_reset_options("IRONCLAD", [EMA], None, [])


class ResetTests(unittest.TestCase):
    def test_override_goes_on_wire_but_is_omitted_by_default(self):
        fake = Mock()
        spec = {"character": "IRONCLAD"}
        with patch("sts2env.env._Process", return_value=fake), patch("sts2env.env.parse"):
            env = Sts2Env(labels=True)
            env.reset_run("IRONCLAD", 10, "ISSUE1", True, obs_format=28)
            fake.send.assert_called_once_with({"op": "reset", "mode": "run", "labels": True,
                                              "character": "IRONCLAD", "ascension": 10,
                                              "seed": "ISSUE1", "snapshots": True, "obs_format": 28})
            fake.reset_mock()
            env.reset_combat(spec, obs_format=28)
            fake.send.assert_called_once_with({"op": "reset", "mode": "combat", "labels": True,
                                              "spec": spec, "obs_format": 28})
            for reset, args in [(env.reset_run, ("IRONCLAD", 10, "ISSUE1")), (env.reset_combat, (spec,))]:
                reset(*args)
                self.assertNotIn("obs_format", fake.send.call_args.args[0])
        self.assertEqual(spec, {"character": "IRONCLAD"})

    @unittest.skipUnless(os.environ.get("STS2_TEST_REAL_ENGINE") == "1", "requires the built v0.114.0 engine")
    def test_real_engine_reset_format_and_default(self):
        spec = {"character": "IRONCLAD", "ascension": 10, "seed": "ISSUE10000", "encounter": "weak"}
        with Sts2Env(engine="csharp") as env:
            self.addCleanup(env._proc.p.stdin.close)
            self.addCleanup(env._proc.p.stdout.close)
            for reset, args in [(env.reset_run, ("IRONCLAD", 10, "ISSUE10000")), (env.reset_combat, (spec,))]:
                self.assertEqual(int(reset(*args, obs_format=28).header[0]), 28)
                self.assertEqual(int(env.step(0).header[0]), 28)
                self.assertEqual(int(reset(*args).header[0]), 29)
