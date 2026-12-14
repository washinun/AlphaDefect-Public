from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

V115_PY = Path(__file__).resolve().parents[1] / "python"
if str(V115_PY) not in sys.path:
    sys.path.insert(0, str(V115_PY))

from sts2env import protocol
from sts2rl.features import Ragged
from sts2rl.infer import decode_ragged, encode_ragged
from sts2rl.model import ModelConfig


def _build_frame(
    ver: int,
    n_tok: int = 3,
    n_cand: int = 2,
    labels: list[str] | None = None,
    extra: dict | None = None,
) -> bytes:
    nh = protocol.HEADER_INTS
    header = np.zeros(nh, dtype=np.int32)
    header[0] = ver
    header[1] = int(protocol.DecisionKind.COMBAT)
    header[2] = n_tok
    header[3] = n_cand
    tok_ints = np.zeros((n_tok, protocol.TOK_INTS), dtype=np.int32)
    tok_ints[0, 0] = int(protocol.TokenKind.GLOBAL)
    ntf = protocol.tok_feats_n(ver)
    tok_feats = np.arange(n_tok * ntf, dtype=np.float32).reshape(n_tok, ntf)
    tok_priv = np.zeros((n_tok, protocol.TOK_PRIV), dtype=np.float32)
    cand_ints = np.zeros((n_cand, protocol.CAND_INTS), dtype=np.int32)
    ncf = (
        protocol.CAND_FEATS
        if ver >= 29
        else protocol.CAND_FEATS_V28
        if ver >= 26
        else protocol.CAND_FEATS_V25
        if ver >= 19
        else protocol.CAND_FEATS_V18
    )
    cand_feats = np.arange(n_cand * ncf, dtype=np.float32).reshape(n_cand, ncf)
    lbl_b = json.dumps(labels).encode("utf-8") if labels else b""
    chunks = [
        header.tobytes(),
        tok_ints.tobytes(),
        tok_feats.tobytes(),
        tok_priv.tobytes(),
        cand_ints.tobytes(),
        cand_feats.tobytes(),
        struct.pack("<i", len(lbl_b)),
        lbl_b,
    ]
    if extra is not None:
        ext_b = json.dumps(extra).encode("utf-8")
        chunks.extend([struct.pack("<i", len(ext_b)), ext_b])
    return b"".join(chunks)


class TestProtocolAndInfer(unittest.TestCase):
    def tearDown(self) -> None:
        protocol.set_pad_widths(protocol.TOK_FEATS, protocol.CAND_FEATS)

    def test_parse_formats_19_27_29(self) -> None:
        for ver in (19, 27, 29):
            buf = _build_frame(ver, n_tok=4, n_cand=3, labels=["a", "b", "c"], extra={"auto_steps": 2})
            obs = protocol.parse(buf)
            self.assertEqual(int(obs.header[0]), ver)
            self.assertEqual(obs.tok_ints.shape, (4, protocol.TOK_INTS))
            self.assertEqual(obs.tok_feats.shape, (4, protocol.TOK_FEATS))
            self.assertEqual(obs.cand_feats.shape, (3, protocol.CAND_FEATS))
            self.assertEqual(obs.labels, ["a", "b", "c"])
            self.assertEqual(obs.extra, {"auto_steps": 2})

    def test_parse_explicit_pad_widths(self) -> None:
        buf = _build_frame(27, n_tok=2, n_cand=2)
        obs = protocol.parse(buf, pad_tok_feats=22, pad_cand_feats=14)
        self.assertEqual(obs.tok_feats.shape, (2, 22))
        self.assertEqual(obs.cand_feats.shape, (2, 14))

    def test_set_pad_widths_for_model(self) -> None:
        protocol.set_pad_widths_for_model(ModelConfig(obs_v29=False, obs_v27=True, obs_v26=True))
        self.assertEqual(protocol.PAD_TOK_FEATS, protocol.TOK_FEATS_V28)
        self.assertEqual(protocol.PAD_CAND_FEATS, protocol.CAND_FEATS_V28)
        protocol.set_pad_widths_for_model(ModelConfig(obs_v29=True))
        self.assertEqual(protocol.PAD_TOK_FEATS, protocol.TOK_FEATS)
        self.assertEqual(protocol.PAD_CAND_FEATS, protocol.CAND_FEATS)

    def test_infer_encode_decode_roundtrip_narrow_and_full(self) -> None:
        for tf_cols, cf_cols, with_priv in ((22, 14, False), (30, 20, True)):
            N, ST, SC = 2, 5, 4
            r = Ragged(
                header=np.zeros((N, protocol.HEADER_INTS), np.int32),
                tok_ints=np.zeros((ST, protocol.TOK_INTS), np.int32),
                tok_feats=np.arange(ST * tf_cols, dtype=np.float32).reshape(ST, tf_cols),
                tok_priv=np.ones((ST, protocol.TOK_PRIV), np.float32),
                tok_off=np.array([0, 2, 5], np.int64),
                cand_ints=np.zeros((SC, protocol.CAND_INTS), np.int32),
                cand_feats=np.arange(SC * cf_cols, dtype=np.float32).reshape(SC, cf_cols),
                cand_off=np.array([0, 2, 4], np.int64),
                mode=np.array([0, 1], np.int64),
            )
            parts = encode_ragged(r, with_priv=with_priv)
            wire = b"".join(p if isinstance(p, (bytes, bytearray)) else np.ascontiguousarray(p).tobytes() for p in parts)
            dec = decode_ragged(wire)
            self.assertEqual(dec.tok_feats.shape, (ST, protocol.TOK_FEATS))
            self.assertEqual(dec.cand_feats.shape, (SC, protocol.CAND_FEATS))
            np.testing.assert_allclose(dec.tok_feats[:, :tf_cols], r.tok_feats)
            np.testing.assert_allclose(dec.cand_feats[:, :cf_cols], r.cand_feats)
            if tf_cols < protocol.TOK_FEATS:
                self.assertTrue(np.all(dec.tok_feats[:, tf_cols:] == 0))
            if with_priv:
                np.testing.assert_allclose(dec.tok_priv, r.tok_priv)


if __name__ == "__main__":
    unittest.main()
