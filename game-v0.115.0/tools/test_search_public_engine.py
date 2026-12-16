"""Opt-in real-game PR #4 regression (matching engine DLL + trusted released Fool v24181).

    python -I tools/test_search_public_engine.py --dll /path/Sts2Headless.dll \
        --ckpt /path/fool_ema_v24181.pt

Use the release paired with this engine; the fixed test seed searches its first fight.
"""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from test_search_public import X, RS, runner
from sts2env.protocol import DecisionKind


@unittest.skipUnless(__name__ == "__main__", "requires explicit --dll and --ckpt; run this file directly")
class SearchPublicEngineTest(unittest.TestCase):
    def test_postfight_search_world_from_training_request(self):
        with tempfile.TemporaryDirectory() as out:
            a = RS.parse(["--seeds", "-", "--ckpt", str(ARGS.ckpt), "--out", out,
                          "--character", "FOOL", "--device", "cpu", "--procs", "1",
                          "--rooms", "Monster", "--sims", "8", "--dll", str(ARGS.dll)])
            a.k_shard, a.warm = 0, False
            real = RS.RunTreeRunner(a)
            self.addCleanup(real.close)
            self.assertEqual(real.version, 24181, "use the released Fool v24181 checkpoint")

            def call(proc, req):
                proc.send(req)
                frame, _, err = real.recv(proc)
                self.assertFalse(err, (req, err))
                return frame

            base = dict(op="reset", mode="run", character="FOOL", ascension=10,
                        seed="ISSUE10000", snapshots=True, route_summary=True,
                        obs_format=27, **RS.EXTRA)
            train = dict(base, privileged=True, future_content=True, oracle=True)
            hist = []
            frame = call(real.real, base)
            for _ in range(64):
                self.assertFalse(frame.done or frame.stuck)
                combat = frame.in_combat
                action = int(real.ev.policy(frame, RS.MODE_RUN).argmax())
                frame = call(real.real, dict(op="step", action=action))
                if combat and frame.decision == DecisionKind.REWARDS:
                    break
                hist.append(action)
            else:
                self.fail("fixture did not reach a combat-to-rewards transition")

            # Positive control: same real run replayed with training inputs must
            # produce the actual records, not just flags in a Python dictionary.
            private = call(real.real, dict(train, replay=hist + [action]))
            self.assertEqual(private.decision, DecisionKind.REWARDS)
            self.assertIn(17, private.tok_ints[:, 0])
            with self.assertRaises(AssertionError):
                real.ev.forward([private], [RS.MODE_RUN])

            # Cold clone, cached clone and replay all start one action before the
            # rewards. No rewards reseed is needed to exercise this PR's invariant.
            outputs = []
            proc = real.workers[0]
            for worlds, cached in (("clone", False), ("clone", True), ("replay", False)):
                with self.subTest(worlds=worlds, cached=cached):
                    sim = runner(RS.RunTreeRunner, worlds)
                    sim.a.reseed_rewards = False
                    world = {"seed": 7, "cand": action}
                    if cached:
                        # Advance an existing snapshot by one real history action.
                        req0 = sim._world_reqs(0, world, train, hist[:-1])[0]
                        self.assertEqual(req0["op"], "reset")
                        call(proc, req0)
                    reqs = sim._world_reqs(0, world, train, hist)
                    self.assertEqual(reqs[0]["op"], "restore" if cached else "reset")
                    for req in reqs:
                        leaf = call(proc, req)
                    self.assertEqual(leaf.decision, DecisionKind.REWARDS)
                    X.assert_public(leaf.tok_ints)
                    _, values = real.ev.forward([leaf], [RS.MODE_RUN])
                    self.assertTrue(torch.isfinite(values).all())
                    outputs.append(leaf)
            for leaf in outputs[1:]:
                np.testing.assert_array_equal(outputs[0].tok_ints, leaf.tok_ints)
                np.testing.assert_array_equal(outputs[0].cand_ints, leaf.cand_ints)
            self.assertTrue(train["privileged"] and train["future_content"] and train["oracle"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    ARGS = parser.parse_args()
    unittest.main(argv=[__file__], verbosity=2)
