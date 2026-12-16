"""Real v0.115.0 engine regressions: STS2_TEST_REAL_ENGINE=1 PYTHONPATH=python python -m unittest discover -s tests."""
import json
import os
import unittest

from sts2env.env import Sts2Env
from sts2env.protocol import ActionKind, DecisionKind


@unittest.skipUnless(os.environ.get("STS2_TEST_REAL_ENGINE") == "1", "requires the v0.115.0 game engine")
class V115FoolTests(unittest.TestCase):
    def setUp(self):
        self.env = Sts2Env()
        self.addCleanup(self.env.close)
        self.vocab = self.env.vocab()

    def candidates(self, frame, card):
        return [i for i, row in enumerate(frame.cand_ints)
                if row[0] == ActionKind.PLAY_CARD and self.vocab[frame.tok_ints[row[1], 1]] == "CARD." + card]

    def card(self, frame, name):
        actions = self.candidates(frame, name)
        self.assertTrue(actions, name)
        return actions[0]

    def state(self):
        self.env._proc.send({"op": "state"})
        return json.loads(self.env._proc.recv())

    def fixture(self, fmt, cards, required, tag):
        deck = [dict(id=name, upgrades=n) for name, n in cards]
        deck += [dict(id="DEFEND_FOOL", upgrades=0)] * 8
        for i in range(120):
            frame = self.env.reset_combat(dict(character="FOOL", seed=f"UPDATE115{tag}{i}",
                                               encounter="weak", deck=deck, hp=200, max_hp=200),
                                          obs_format=fmt)
            self.assertEqual(frame.decision, DecisionKind.COMBAT)
            hand = [c["id"] for c in self.state()["hand"]]
            if all(hand.count(name) >= need for name, need in required.items()):
                return frame
        self.fail(f"Opening hand never contained {required}")

    def test_upgraded_optimism_draws_twice_per_sadness(self):
        for fmt in (27, 29):
            with self.subTest(format=fmt):
                frame = self.fixture(fmt, [("OPTIMISM", 1), ("SADNESS", 0), ("SADNESS", 0)],
                                     {"OPTIMISM": 1, "SADNESS": 2}, "OPT")
                before = len(self.state()["hand"])
                play = self.card(frame, "OPTIMISM")
                self.assertEqual(frame.cand_feats[play, 13], 4)
                after = self.env.step(play)
                self.assertEqual(after.decision, DecisionKind.COMBAT)
                self.assertEqual(len(self.state()["hand"]), before - 1 - 2 + 4)

    def test_harmonic_shield_uses_held_melodies_and_cadence_clears_them(self):
        for fmt in (27, 29):
            with self.subTest(format=fmt):
                frame = self.fixture(fmt, [("WAH_HAMMER", 0), ("HARMONIC_SHIELD", 0), ("STEADY_CADENCE", 0)],
                                     {"WAH_HAMMER": 1, "HARMONIC_SHIELD": 1, "STEADY_CADENCE": 1}, "MELODY")
                self.assertEqual(frame.cand_feats[self.card(frame, "HARMONIC_SHIELD"), 8], 5)
                frame = self.env.step(self.card(frame, "WAH_HAMMER"))
                self.assertEqual(frame.cand_feats[self.card(frame, "HARMONIC_SHIELD"), 8], 10)
                before = len(self.state()["hand"])
                play = self.card(frame, "STEADY_CADENCE")
                self.assertEqual(frame.cand_feats[play, 13], 1)
                frame = self.env.step(play)
                self.assertEqual(len(self.state()["hand"]), before)
                self.assertEqual(frame.cand_feats[self.card(frame, "HARMONIC_SHIELD"), 8], 5)
