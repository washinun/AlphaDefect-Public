"""搜索只用公开信息的回归测试：采集端搜索（sts2rl/actor_search.py）把训练采集的 reset 请求（privileged、future_content、oracle）当推演的 base，
推演世界的 reset 不得带这几个键；strip_priv 的估值见到类型 17（整局预生成内容）、20（预知记录）的记录要报错。无需游戏或 GPU。

    .venv/bin/python -I tools/test_search_public.py
"""
import socket
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'python'), str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent / 'future')]
import numpy as np
import torch
torch.set_num_threads(1)
from sts2env.protocol import Obs, TokenKind
from sts2rl.features import Ragged, collate_ragged
from sts2rl import infer
import boss_pimc
import sim_pimc as X
import run_search as RS

PRIVATE = ("privileged", "future_content", "oracle")
TRAIN_REQ = {"op": "reset", "mode": "run", "snapshots": True, "route_summary": True, "privileged": True, "future_content": True,
             "oracle": True, "character": "DEFECT", "ascension": 10, "seed": "R0_1", "loop_cut": True, "stall_turns": 20}


def observation(extra_kind=None):
    """局外（地图）帧：全局、角色、两张牌组里的牌；extra_kind 给出时再加一条该类型的记录（特权记录只出现在局外帧）。"""
    kinds = [1, 2, 4, 4] + ([int(extra_kind)] if extra_kind is not None else [])
    n = len(kinds)
    h = np.zeros(34, np.int32); h[0] = 29; h[1] = 3; h[2] = n; h[3] = 2
    ti = np.zeros((n, 5), np.int32); ti[:, 3] = -1; ti[:, 0] = kinds; ti[:, 1] = np.arange(1, n + 1); ti[:4, 2] = [0, 1, 7, 7]
    tf = np.zeros((n, 30), np.float32); tf[0, [1, 3, 4, 5]] = [1, 100, 60, 75]; tf[1, [0, 1, 5]] = [60, 75, 1]
    tp = np.zeros((n, 2), np.float32); tp[0] = [3, 4]
    ci = np.array([[7, 2, -1, 3, 0], [8, -1, -1, 0, 0]], np.int32)
    return Obs(h, ti, tf, tp, ci, np.zeros((2, 20), np.float32))


def runner(cls, worlds):
    """只设 _world_reqs 用到的属性（不起推演进程、不载网络）。"""
    r = cls.__new__(cls)
    r.a = SimpleNamespace(keep_top=False, reseed_rewards=True, auto_single=False, worlds=worlds, oracle=False)
    r.wroot, r.cur_key, r.stat, r.P = [None], ("run", "R0_1"), {"sync": 0}, SimpleNamespace(leaf=0)
    return r


class SearchPublicTest(unittest.TestCase):
    def test_world_reqs_drop_private_keys(self):
        for worlds in ("clone", "replay"):
            reqs = []
            for cls in (boss_pimc.Runner, RS.RunTreeRunner):     # RunTreeRunner 是采集端搜索用的（经 tree_search.TreeRunner）
                reqs += runner(cls, worlds)._world_reqs(0, {"seed": 7, "cand": 1}, TRAIN_REQ, [0, 2])
            self.assertTrue(any(r["op"] == "reset" for r in reqs))
            for r in reqs:
                self.assertFalse(set(PRIVATE) & set(r), (worlds, r))
            reset = next(r for r in reqs if r["op"] == "reset")
            self.assertEqual({k: v for k, v in TRAIN_REQ.items() if k not in PRIVATE}, {k: reset[k] for k in TRAIN_REQ if k in reset})
        self.assertTrue(TRAIN_REQ["privileged"] and TRAIN_REQ["future_content"] and TRAIN_REQ["oracle"])     # 原请求不动

    def test_actor_search_passes_public_base(self):
        from sts2rl.actor_search import ActorSearch
        seen = []

        class R:
            cur_key = ctx = None; acc = {}
            X = SimpleNamespace(cand_keys=lambda o: [("a", 0), ("b", 0)])
            gated = staticmethod(lambda p: True)
            def search(self, base, hist, o, p, dec):
                seen.append(base)
                return {"best": 0}

        s = ActorSearch.__new__(ActorSearch)
        s.R, s.version, s.public_req = R(), 1, boss_pimc.public_req
        s.stat = {"searches": 0, "changed": 0, "det": 0, "ms": 0.0}
        t = SimpleNamespace(spec={"seed": "R0_1"}, srch_ctx=None, actions=[0, 1], req=dict(TRAIN_REQ))
        s.decide(t, SimpleNamespace(floor=3), np.array([0.5, 0.5]), 1)
        self.assertEqual(len(seen), 1)
        self.assertFalse(set(PRIVATE) & set(seen[0]))
        self.assertTrue(t.req["future_content"])

    def test_private_tokens_reach_value_net_without_guard(self):
        # 清 tok_priv 去不掉类型 17：组批后照样进 fut_tok（价值头的输入）——这就是要拦的漏口
        r = Ragged.from_obs([observation(TokenKind.FUTURE_CONTENT)], np.array([1]))
        r.tok_priv[:] = 0
        self.assertEqual(len(collate_ragged(r).fut_tok), 1)

    def test_evaluator_rejects_private_tokens(self):
        ev = X.ModelEvaluator(None, strip_priv=True)
        r = ev._ragged([observation(), observation()], [1, 1])
        self.assertFalse(r.tok_priv.any())
        for k in (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE):
            with self.assertRaises(AssertionError):
                ev._ragged([observation(), observation(k)], [1, 1])
        ok = X.ModelEvaluator(None, strip_priv=False)._ragged([observation(TokenKind.FUTURE_CONTENT)], [1])     # 不清特权的估值照旧
        self.assertEqual(int((ok.tok_ints[:, 0] == TokenKind.FUTURE_CONTENT).sum()), 1)


    def test_remote_evaluator_public_wire(self):
        for strip in (True, False):
            with self.subTest(strip_priv=strip):
                client, peer = socket.socketpair()
                with client, peer:
                    client.settimeout(1)
                    peer.settimeout(1)
                    # Replace only socket creation; use the actual InferClient and
                    # wire codec. Pre-send the tiny fake server response.
                    class ConnectedSocket:
                        def connect(self, path):
                            pass

                        def __getattr__(self, attr):
                            return getattr(client, attr)

                    with patch.object(infer.socket, "socket", return_value=ConnectedSocket()):
                        ev = X.RemoteEvaluator("unused", strip_priv=strip)
                    if strip:
                        for k in (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE):
                            with self.assertRaises(AssertionError):
                                ev.forward([observation(), observation(k)], [1, 1])
                        self.assertEqual(ev.client.n_req, 0)
                    o = observation(None if strip else TokenKind.ORACLE)
                    infer._send(peer, infer.T_INFER, [infer._RESP.pack(1, 2), bytes(12)])
                    ev.forward([o], [1])
                    kind, body = infer._recv_msg(peer)
                    self.assertEqual(kind, infer.T_INFER)
                    self.assertEqual(infer._REQ.unpack_from(body)[3], int(not strip))
                    decoded = infer.decode_ragged(body)
                    np.testing.assert_array_equal(decoded.tok_ints, o.tok_ints)
                    np.testing.assert_array_equal(decoded.tok_feats, o.tok_feats)
                    np.testing.assert_array_equal(decoded.tok_priv, np.zeros_like(o.tok_priv) if strip else o.tok_priv)


if __name__ == '__main__': unittest.main(verbosity=2)
