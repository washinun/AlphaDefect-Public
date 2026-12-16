from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_search_keep_top import ARGV, RS, SimpleNamespace
import run_provenance as prov


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seeds = self.root / "seeds.json"
        self.seeds.write_text('{"seeds":["S1","S2"]}')
        self.ckpt = self.root / "weights.pt"
        self.ckpt.write_bytes(b"weights")
        game = self.root / "game"
        game.mkdir()
        (game / "sts2.dll").write_bytes(b"game")
        self.dll = self.root / "engine.dll"
        self.dll.write_bytes(b"engine")
        self.dll.with_suffix(".runtimeconfig.json").write_text(json.dumps(
            {"runtimeOptions": {"configProperties": {"Sts2GameDir": str(game)}}}))
        self.out = self.root / "results"
        self.replays = self.root / "replays"
        # No .NET runtime is needed to exercise provenance semantics.
        dotnet = self.root / ".dotnet"
        dotnet.mkdir()
        (dotnet / "dotnet").write_bytes(b"dotnet")
        home = patch.object(Path, "home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)
        env = patch.dict("os.environ", {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def args(self, *extra):
        return RS.parse(["--seeds", str(self.seeds), "--ckpt", str(self.ckpt), "--out", str(self.out),
                         "--dll", str(self.dll), "--replays", str(self.replays), *extra])

    def test_identical_resume_and_changed_flags_inputs_shards_rejected(self):
        class Fixture:
            def __init__(self, _): self.lab = None
            def play_run(self, seed): return {"seed": seed}
            def close(self): pass

        def run(*extra):
            with patch.object(RS, "RunTreeRunner", Fixture):
                RS.run(self.args(*extra))

        run("--shard", "0/2")
        run("--shard", "1/2")
        run("--shard", "0/2")
        result = self.out / "runs_s0.jsonl"
        manifest = json.loads((self.out / "experiment.json").read_text())
        self.assertEqual(json.loads(result.read_text())["experiment_id"], manifest["experiment_id"])
        for extra in (("--keep-top",), ("--no-reseed-rewards",), ("--shard", "0/1"),
                      ("--labels",), ("--req-extra", '{"obs_format":28}')):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "manifest mismatch"):
                run("--shard", "0/2", *extra)
        self.ckpt.write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            run("--shard", "0/2")

    def test_legacy_partial_or_forged_records_fail_closed(self):
        self.out.mkdir()
        path = self.out / "runs_s0.jsonl"
        path.write_text('{"seed":"S1"}\n')
        with self.assertRaisesRegex(ValueError, "legacy experiment"):
            RS.run(self.args())
        path.unlink()
        RS.run(self.args("--runs", "0"))
        path.write_text('{"seed":"S1","experiment_id":"wrong"}\n')
        with self.assertRaisesRegex(ValueError, "incompatible"):
            RS.run(self.args("--runs", "0"))
        path.unlink()
        manifest = json.loads((self.out / "experiment.json").read_text())
        (self.out / "labels_s0.jsonl").write_text(json.dumps({"seed": "S1", "experiment_id": manifest["experiment_id"]}))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            RS.run(self.args("--runs", "0"))

    def test_separate_replay_arms_and_identity(self):
        a = self.args("--runs", "0")
        RS.run(a)
        self.out = self.root / "results_keep"
        b = self.args("--runs", "0", "--keep-top")
        RS.run(b)
        for args in (a, b):
            RS.save_replay(args.replay_dir, 1, "S1", {"win": 0, "floor": 1, "act": 0, "combats": []}, [],
                           "Boss:32", args.experiment_id)
            with gzip.open(args.replay_dir / "v1_S1.jsonl.gz", "rt") as f:
                self.assertEqual(json.loads(f.readline())["experiment_id"], args.experiment_id)
        self.assertNotEqual(a.replay_dir, b.replay_dir)

    def test_no_rewards_explicit_in_world_request(self):
        runner = RS.RunTreeRunner.__new__(RS.RunTreeRunner)
        runner.a = RS.parse(ARGV + ["--no-reseed-rewards"])
        runner.P = SimpleNamespace(leaf=0)
        runner.wroot, runner.cur_key, runner.stat = [None], ("run", "S1"), {"sync": 0}
        reqs = runner._world_reqs(0, {"seed": 9, "cand": 1}, {"op": "reset"}, [0, 1])
        self.assertNotIn("rewards", reqs[0])
        self.assertIs(reqs[-1]["rewards"], False)

    def test_catalog_changes_and_environment_allowlist(self):
        game = self.root / "game"
        aliases = game / "aliases.txt"
        vocab = game / "vocab.txt"
        vocab.write_text("example")
        aliases.write_text("alias first")
        self.dll.with_suffix(".runtimeconfig.json").write_text(json.dumps(
            {"runtimeOptions": {"configProperties": {"Sts2GameDir": str(game), "Sts2Vocab": str(vocab)}}}))
        with patch.dict("os.environ", {"STS2_ACCESS_TOKEN": "dont_store", "TORCH_TEST_SECRET": "dont_store",
                                       "STS2_NO_MOVES": "1"}):
            a = self.args("--runs", "0")
            RS.run(a)
            manifest = json.loads((self.out / "experiment.json").read_text())
            self.assertEqual(manifest["environment"], {"STS2_NO_MOVES": "1"})
            self.assertNotIn("dont_store", json.dumps(manifest))
            self.assertEqual(manifest["engine_catalog_sha256"]["aliases"], prov.sha256(aliases))
            self.assertIn("engine/catalog/vocab.txt", manifest["python_catalog_sha256"])
            self.assertIn("python/sts2rl/enchant_effects.json", manifest["python_catalog_sha256"])
            aliases.write_text("alias second")
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                RS.run(self.args("--runs", "0"))

    def test_duplicate_shard_writer_rejected(self):
        with prov.shard_lock(self.root, 0), self.assertRaisesRegex(RuntimeError, "locked"):
            with prov.shard_lock(self.root, 0):
                self.fail("duplicate shard lock granted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
