from __future__ import annotations

import io
import importlib.util
import struct
import subprocess
import sys
import textwrap
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

V115 = Path(__file__).resolve().parents[1]
if str(V115 / "python") not in sys.path:
    sys.path.insert(0, str(V115 / "python"))

from sts2env import protocol
from sts2env.env import EngineError, _Process

_JA_SPEC = importlib.util.spec_from_file_location("ja_advisor_mod", str(V115 / "tools" / "ja_advisor.py"))
assert _JA_SPEC and _JA_SPEC.loader
ja = importlib.util.module_from_spec(_JA_SPEC)
_JA_SPEC.loader.exec_module(ja)


class TestAdvisorAndEnv(unittest.TestCase):
    def test_ja_advisor_helpers_and_enemy_numbering(self) -> None:
        self.assertEqual(ja.fmt_upgrade(0), "")
        self.assertEqual(ja.fmt_upgrade(1), "+")
        self.assertEqual(ja.fmt_upgrade(4), "+4")
        self.assertEqual(ja.run_file_stem("FOOL", 3, "../a:b*c?", "standard"), "FOOL_A3_a_b_c")
        self.assertEqual(ja.run_file_stem("FOOL", 3, "SEED1", "dread"), "FOOL_A3_dread_SEED1")

        class _DummyLoc:
            vocab = ["<pad>", "<unk>", "MONSTER.SLIME", "CARD.STAR_X", "CARD.ENERGY_X"]

            def name(self, vid: int) -> str:
                return {2: "スライム", 3: "スターX", 4: "エナジーX"}.get(vid, f"#{vid}")

        loc = _DummyLoc()
        tok_ints = np.array(
            [
                [protocol.TokenKind.GLOBAL, 0, protocol.Zone.NONE, -1, 0],
                [protocol.TokenKind.CREATURE, 0, protocol.Zone.ALLY, -1, 0],
                [protocol.TokenKind.CREATURE, 0, protocol.Zone.ALLY, -1, 1],
                [protocol.TokenKind.CREATURE, 2, protocol.Zone.ENEMY, -1, 2],
                [protocol.TokenKind.CREATURE, 2, protocol.Zone.ENEMY, -1, 3],
                [protocol.TokenKind.CARD, 3, protocol.Zone.HAND, -1, 0],
                [protocol.TokenKind.CARD, 4, protocol.Zone.HAND, -1, 0],
            ],
            dtype=np.int32,
        )
        tok_feats = np.zeros((7, protocol.TOK_FEATS), dtype=np.float32)
        tok_feats[1, 5] = 1.0
        tok_feats[3, [0, 1, 3]] = [30, 30, 1]
        tok_feats[4, [0, 1, 3]] = [25, 30, 1]
        tok_feats[5, [0, 1]] = [1, 2]
        tok_feats[6, [0, 1]] = [0, 1]
        obs = protocol.Obs(
            header=np.zeros(protocol.HEADER_INTS, np.int32),
            tok_ints=tok_ints,
            tok_feats=tok_feats,
            tok_priv=np.zeros((7, protocol.TOK_PRIV), np.float32),
            cand_ints=np.zeros((0, protocol.CAND_INTS), np.int32),
            cand_feats=np.zeros((0, protocol.CAND_FEATS), np.float32),
        )
        st = ja.extract_state_summary(obs, loc)
        self.assertEqual([o for _, o, *_ in st["enemies"]], [1, 2])
        self.assertEqual(ja.format_token(obs, 3, loc, st["enemy_counts"], st["enemy_ordinals"]), "スライム#1(HP30)")
        self.assertEqual(ja.format_token(obs, 4, loc, st["enemy_counts"], st["enemy_ordinals"]), "スライム#2(HP25)")
        self.assertEqual(st["hand"], ["スターX(1)", "エナジーX(X)"])

        oob = protocol.Obs(
            header=np.zeros(protocol.HEADER_INTS, np.int32),
            tok_ints=np.array([[protocol.TokenKind.OPTION, 9999, protocol.Zone.NONE, -1, 0]], np.int32),
            tok_feats=np.zeros((1, protocol.TOK_FEATS), np.float32),
            tok_priv=np.zeros((1, protocol.TOK_PRIV), np.float32),
            cand_ints=np.zeros((0, protocol.CAND_INTS), np.int32),
            cand_feats=np.zeros((0, protocol.CAND_FEATS), np.float32),
        )
        self.assertEqual(ja.format_token(oob, 0, loc, Counter()), "#9999")

    def test_run_result_and_stuck_reporting(self) -> None:
        def _make_obs(*, done: bool = False, victory: bool = False, stuck: bool = False, act: int = 2, floor: int = 44, n_act: int = 0) -> protocol.Obs:
            h = np.zeros(protocol.HEADER_INTS, np.int32)
            h[1] = protocol.DecisionKind.STUCK if stuck else (protocol.DecisionKind.GAME_OVER if done else protocol.DecisionKind.COMBAT)
            h[3] = n_act
            h[4] = int(done)
            h[5] = int(victory)
            h[6] = act
            h[7] = floor
            h[15] = int(stuck)
            return protocol.Obs(
                header=h,
                tok_ints=np.zeros((0, protocol.TOK_INTS), np.int32),
                tok_feats=np.zeros((0, protocol.TOK_FEATS), np.float32),
                tok_priv=np.zeros((0, protocol.TOK_PRIV), np.float32),
                cand_ints=np.zeros((n_act, protocol.CAND_INTS), np.int32),
                cand_feats=np.zeros((n_act, protocol.CAND_FEATS), np.float32),
            )

        self.assertEqual(ja.format_run_result(_make_obs(done=True, victory=True)), "クリア！")
        self.assertEqual(ja.format_run_result(_make_obs(done=True, victory=False, act=2, floor=44)), "Act 3・第 44 層で敗北")
        self.assertEqual(
            ja.format_run_result(_make_obs(done=False, stuck=True, act=2, floor=44)),
            "進行停止（エンジンエラー / Act 3・第 44 層）",
        )
        self.assertEqual(
            ja.format_run_result(_make_obs(done=False, stuck=False, n_act=1, act=1, floor=20), steps=6000, max_steps=6000),
            "最大ステップ数 (6000) 到達で打切り（Act 2・第 20 層）",
        )
        self.assertEqual(
            ja.format_run_result(_make_obs(done=False, stuck=False, n_act=0, act=0, floor=5)),
            "進行停止（選択肢なし / Act 1・第 5 層）",
        )

        buf = io.BytesIO(b"[serve] ready\n[stuck] NullReferenceException in GetOwner\n[stuck-detail] {...}\n")
        self.assertEqual(ja.extract_stuck_detail(buf), "NullReferenceException in GetOwner")

        class _DummyLoc:
            vocab: list[str] = []

            def name(self, vid: int) -> str:
                return f"#{vid}"

        md = ja.format_guide_markdown(
            "FOOL",
            5,
            "TESTSEED",
            "standard",
            {"version": 1, "obs_format": 27},
            [],
            _make_obs(done=False, stuck=True, act=2, floor=44),
            _DummyLoc(),
            1.2,
            stuck_detail="NullReferenceException in GetOwner",
        )
        self.assertIn("進行停止（エンジンエラー / Act 3・第 44 層）", md)
        self.assertIn("**警告**: 敗北ではなく", md)
        self.assertIn("NullReferenceException in GetOwner", md)

    def test_process_rejects_negative_frame_length_and_closes_cleanly(self) -> None:
        mock_code = textwrap.dedent(
            """
            import json, struct, sys
            for line in sys.stdin.buffer:
                req = json.loads(line)
                op = req.get("op")
                if op == "close":
                    break
                if op == "bad_neg":
                    sys.stdout.buffer.write(struct.pack("<i", -5))
                    sys.stdout.buffer.flush()
                elif op == "err":
                    msg = b"boom"
                    sys.stdout.buffer.write(struct.pack("<ii", 4 + len(msg), -1) + msg)
                    sys.stdout.buffer.flush()
                else:
                    payload = b"ok"
                    sys.stdout.buffer.write(struct.pack("<i", len(payload)) + payload)
                    sys.stdout.buffer.flush()
            """
        )
        proc = _Process.__new__(_Process)
        proc.p = subprocess.Popen(
            [sys.executable, "-u", "-c", mock_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        try:
            proc.send({"op": "ping"})
            self.assertEqual(proc.recv(), b"ok")
            proc.send({"op": "err"})
            with self.assertRaisesRegex(EngineError, "boom"):
                proc.recv()
            proc.send({"op": "bad_neg"})
            with self.assertRaisesRegex(EngineError, "非法的帧长度"):
                proc.recv()
        finally:
            proc.close()
        self.assertIsNotNone(proc.p.poll())


if __name__ == "__main__":
    unittest.main()
