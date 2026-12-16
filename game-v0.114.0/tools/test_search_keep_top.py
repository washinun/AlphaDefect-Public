"""run_search --keep-top (2026-11-30): off by default (the published search rows), on when asked, and the reseed request of
every world follows it. Post-combat rewards stay on unless --no-reseed-rewards. No game or GPU.

    .venv/bin/python -I tools/test_search_keep_top.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'python'), str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent / 'future')]
import torch
torch.set_num_threads(1)
import run_search as RS

ARGV = ["--seeds", "-", "--ckpt", "x.pt", "--out", "/tmp/x"]


class KeepTopTest(unittest.TestCase):
    def test_flags(self):
        a = RS.parse(ARGV)
        self.assertFalse(a.keep_top)
        self.assertTrue(a.reseed_rewards)
        self.assertTrue(RS.parse(ARGV + ["--keep-top"]).keep_top)

    def test_world_reqs(self):
        for argv, top in ((ARGV, False), (ARGV + ["--keep-top"], True)):
            r = RS.RunTreeRunner.__new__(RS.RunTreeRunner)     # only what _world_reqs reads (no rollout engines, no network)
            r.a, r.P = RS.parse(argv), SimpleNamespace(leaf=0)
            r.wroot, r.cur_key, r.stat = [None], ("run", "S1"), {"sync": 0}
            base = {"op": "reset", "mode": "run", "seed": "S1", "snapshots": True}
            for hist in ([0, 1], [0, 1, 2]):       # first call, then restore + the new step only
                rs = [q for q in r._world_reqs(0, {"seed": 9, "cand": 1}, base, hist) if "reseed" in q]
                self.assertEqual(len(rs), 1)
                self.assertEqual(rs[0].get("keep_top", False), top)
                self.assertIs(rs[0].get("rewards"), True)


if __name__ == '__main__': unittest.main(verbosity=2)
