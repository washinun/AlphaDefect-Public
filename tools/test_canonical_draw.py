"""Regression test for the reset flag "canonical_draw" (Engine/Obs/DrawTies.cs).

The unknown part of the draw pile is written sorted by card ID and upgrade level with a stable sort, so two copies that tie on
both keep their hidden pile order in the frame. When they differ in anything public (here: one copy is enchanted), a reseed that
reshuffles the pile changes the frame. With "canonical_draw": true the frame must not depend on that hidden order.

Two copies of the same card at the same upgrade level, one enchanted, both in the unknown draw pile; many reseeds give many hidden
orders. Flag off: the two copies show up in both orders and the frames differ. Flag on: every frame is the same, and holds the same
records as the frame without the flag. Needs the built engine and the game files; no GPU.

    .venv/bin/python -I tools/test_canonical_draw.py            # engine: STS2_DLL, else engine/Sts2Headless/bin/Release/net9.0
"""
import json
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
import numpy as np
from sts2env.env import DEFAULT_DLL, Sts2Env
from sts2env.protocol import Zone, parse

DLL = Path(os.environ.get("STS2_DLL", DEFAULT_DLL))
CARD, ENCHANT = "CONVERGENCE", {"id": "ENCHANTMENT.GLAM", "amount": 1}
SPEC = {"character": "REGENT", "ascension": 10, "act": 0, "encounter": "weak", "hp": 999, "max_hp": 999,
        "deck": [{"id": CARD, "upgrades": 0}] * 2 + [{"id": "DEFEND_REGENT", "upgrades": 0}] * 30}
RESEEDS = range(1, 41)


def cards(node):
    """Every serialized card (a dict whose "id" starts with CARD.) in a player snapshot, in document order."""
    if isinstance(node, dict):
        if str(node.get("id", "")).startswith("CARD."):
            yield node
        for v in node.values():
            yield from cards(v)
    elif isinstance(node, list):
        for v in node:
            yield from cards(v)


def records(o, privileged=False):
    """Compare full records, resolving sub-token ownership independently of row order."""
    ints = [tuple(row) for row in o.tok_ints.tolist()]
    features = [row.tobytes() for row in o.tok_feats]
    priv = [row.tobytes() if privileged else b"" for row in o.tok_priv]
    return sorted(
        (row[:3] + row[4:],
         (ints[row[3]][:3] + ints[row[3]][4:], features[row[3]], priv[row[3]])
         if row[0] != 4 and 0 <= row[3] < len(ints) else ((row[3],), b"", b""),
         features[i], priv[i])
        for i, row in enumerate(ints)
    )

def public(o):
    """A frame without its privileged block (all zeros without "privileged", left out to be safe)."""
    return b"".join(np.ascontiguousarray(a).tobytes() for a in (o.header, o.tok_ints, o.tok_feats, o.cand_ints, o.cand_feats))


class Engine:
    def __init__(self):
        self.env = Sts2Env(dll=DLL)
        self.vocab = {k: i for i, k in enumerate(self.env.vocab())}

    def req(self, r):
        self.env._proc.send(r)
        return self.env._proc.recv()

    def snapshot(self, seed):
        """The deck above with the first copy of CARD enchanted, as a player snapshot."""
        self.req({"op": "reset", "mode": "combat", "spec": dict(SPEC, seed=seed)})
        sp = json.loads(json.loads(self.req({"op": "player"}).decode("utf-8"))["snapshot"])
        copies = [c for c in cards(sp) if c["id"] == "CARD." + CARD]
        assert len(copies) == 2, copies
        copies[0]["enchantment"] = dict(ENCHANT)
        return json.dumps(sp)

    def tied(self, o):
        """Enchantment IDs (aux) of the two copies among the unknown draw pile's records, in frame order."""
        cid = self.vocab["CARD." + CARD]
        return tuple(int(t[4]) for t in o.tok_ints if t[1] == cid and t[2] == Zone.DRAW)

    def frames(self, seed, snap, flag, privileged=False):
        spec = dict(SPEC, seed=seed, player_snapshot=snap)
        r = {"op": "reset", "mode": "combat", "spec": spec, "privileged": privileged}
        if flag is not None:
            r["canonical_draw"] = flag
        first = parse(self.req(r))
        out = [first]
        for s in RESEEDS:
            out.append(parse(self.req({"op": "reseed", "seed": s})))
        return out

    def close(self):
        self.env.close()


@unittest.skipUnless(DLL.exists(), f"engine not built: {DLL}")
class CanonicalDrawTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Engine()
        # a start where both copies are in the unknown draw pile (not in the opening hand)
        for i in range(20):
            seed = f"CANON{i}"
            snap = cls.e.snapshot(seed)
            if len(cls.e.tied(cls.e.frames(seed, snap, None)[0])) == 2:
                cls.seed, cls.snap = seed, snap
                break
        else:
            raise AssertionError("no start with both copies in the draw pile")

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def test_enchanted_copy_is_public(self):
        o = self.e.frames(self.seed, self.snap, None)[0]
        self.assertEqual(sorted(self.e.tied(o)), sorted([0, self.e.vocab[ENCHANT["id"]]]))

    def test_flag_off_shows_hidden_order(self):
        for flag in (None, False):          # no key and an explicit false behave the same
            fs = self.e.frames(self.seed, self.snap, flag)
            self.assertEqual(len({self.e.tied(o) for o in fs}), 2, flag)
            self.assertGreater(len({public(o) for o in fs}), 1, flag)

    def test_flag_on_hides_hidden_order(self):
        on = self.e.frames(self.seed, self.snap, True)
        self.assertEqual(len({self.e.tied(o) for o in on}), 1)
        self.assertEqual(len({public(o) for o in on}), 1)
        # same records as without the flag, only reordered within the tie (a sub-token's owner index follows its card)
        off = self.e.frames(self.seed, self.snap, None)
        for a, b in zip(on, off):
            self.assertEqual(records(a), records(b))
            self.assertEqual(a.tok_ints.shape, b.tok_ints.shape)
            self.assertTrue(np.array_equal(a.cand_ints[:, 0], b.cand_ints[:, 0]))


    def test_flag_retains_privileged_positions_and_ownership(self):
        off = self.e.frames(self.seed, self.snap, False, privileged=True)
        on = self.e.frames(self.seed, self.snap, True, privileged=True)
        self.assertTrue(any(np.any(o.tok_priv) for o in off))
        self.assertEqual(len({public(o) for o in self.e.frames(self.seed, self.snap, True)}), 1)
        for a, b in zip(off, on):
            self.assertEqual(records(a, privileged=True), records(b, privileged=True))

    def test_false_and_unset_are_identical_after_true_reset(self):
        unset = self.e.frames(self.seed, self.snap, None)
        self.e.frames(self.seed, self.snap, True)
        explicit_false = self.e.frames(self.seed, self.snap, False)
        self.assertEqual(list(map(public, unset)), list(map(public, explicit_false)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
