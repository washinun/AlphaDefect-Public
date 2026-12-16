"""Live search reseed requests (2026-11-30): tree_live and the headless PIMC worlds state "rewards" and "keep_top" explicitly,
so the result does not depend on a reseed_rewards.on file next to the engine DLL (Server.ReseedRewardsOn). No game or GPU.

    .venv/bin/python -I tools/test_live_reseed.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'python'), str(Path(__file__).resolve().parent)]
import torch
torch.set_num_threads(1)
from sts2env.env import EngineError
from sts2rl import headless_search as H
from sts2rl.tree_live import TreeSearchAdvisor

RUN = {"op": "reset", "mode": "run", "character": "DEFECT", "ascension": 10, "seed": "S1"}


class _Worker:
    def __init__(self):
        self.sent = []

    def send(self, req):
        self.sent.append(req)

    def recv(self):
        return EngineError("stub")      # ends the world at once


class LiveReseedTest(unittest.TestCase):
    def test_invalid_setting(self):
        for key in ("reseed_rewards", "keep_top"):
            for value in ("false", 0, None):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    H.HeadlessSearchConfig.from_dict({key: value})

    def test_tree_live_world_reqs(self):
        for settings in ({}, {"keep_top": True}, {"reseed_rewards": False},
                         {"reseed_rewards": False, "keep_top": True}):
            with self.subTest(settings=settings):
                self.check_tree_live_world_reqs(settings)

    def check_tree_live_world_reqs(self, settings):
        t = TreeSearchAdvisor.__new__(TreeSearchAdvisor)
        t.config = H.HeadlessSearchConfig.from_dict(settings)
        t._run, t.mirror_extra, t._run_no, t.wroot = dict(RUN), {}, 1, [None]
        for hist in ([0, 1], [0, 1, 2]):        # first call (reset + replay + snapshot), then restore + new step only
            t._hist = hist
            rs = [r for r in t._world_reqs(0, {"seed": 9, "cand": 1}) if "reseed" in r]
            self.assertEqual(len(rs), 1)
            self.assertIs(rs[0]["rewards"], settings.get("reseed_rewards", True))
            self.assertIs(rs[0]["keep_top"], settings.get("keep_top", False))

    def test_headless_pimc_worlds(self):
        for settings in ({}, {"keep_top": True}, {"reseed_rewards": False},
                         {"reseed_rewards": False, "keep_top": True}):
            with self.subTest(settings=settings):
                self.check_headless_pimc_worlds(settings)

    def check_headless_pimc_worlds(self, settings):
        a = H.HeadlessSearchAdvisor.__new__(H.HeadlessSearchAdvisor)
        a.config = H.HeadlessSearchConfig.from_dict(settings)
        a._workers, a._run, a._hist, a._clock = [_Worker(), _Worker()], dict(RUN), [0, 1, 2], lambda: 0.0
        a.P = SimpleNamespace(leaf=0)
        a._pimc = {"enemy_left": lambda f: 1}
        root = SimpleNamespace(header=[0] * 32)
        worlds = [H._World(cand=c, seed=s) for c in (0, 1) for s in (5, 6)]
        a._run_worlds(worlds, None, root, deadline=1.0)
        sent = [r for w in a._workers for r in w.sent]
        self.assertEqual(len(sent), 4)
        for r in sent:
            self.assertIs(r["rewards"], settings.get("reseed_rewards", True))
            self.assertIs(r["keep_top"], settings.get("keep_top", False))
            self.assertEqual(r["replay"], [0, 1, 2])
        self.assertTrue(all(w.error for w in worlds))


if __name__ == '__main__': unittest.main(verbosity=2)
