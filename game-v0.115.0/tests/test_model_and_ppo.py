from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

V115_PY = Path(__file__).resolve().parents[1] / "python"
if str(V115_PY) not in sys.path:
    sys.path.insert(0, str(V115_PY))

from sts2env import protocol
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.train import guarded_step, minibatches


def _dummy_ragged(n: int = 4) -> Ragged:
    tok_ints = np.zeros((n, protocol.TOK_INTS), np.int32)
    tok_ints[:, 0] = int(protocol.TokenKind.GLOBAL)
    cand_ints = np.zeros((n, protocol.CAND_INTS), np.int32)
    cand_ints[:, 0] = int(protocol.ActionKind.END_TURN)
    cand_ints[:, 1] = -1
    cand_ints[:, 2] = -1
    return Ragged(
        header=np.zeros((n, protocol.HEADER_INTS), np.int32),
        tok_ints=tok_ints,
        tok_feats=np.zeros((n, protocol.TOK_FEATS), np.float32),
        tok_priv=np.zeros((n, protocol.TOK_PRIV), np.float32),
        tok_off=np.arange(n + 1, dtype=np.int64),
        cand_ints=cand_ints,
        cand_feats=np.zeros((n, protocol.CAND_FEATS), np.float32),
        cand_off=np.arange(n + 1, dtype=np.int64),
        mode=np.zeros(n, np.int64),
    )


class TestModelAndPPO(unittest.TestCase):
    def tearDown(self) -> None:
        protocol.set_pad_widths(protocol.TOK_FEATS, protocol.CAND_FEATS)

    def test_model_init_does_not_shrink_protocol_pad_widths(self) -> None:
        protocol.set_pad_widths(protocol.TOK_FEATS, protocol.CAND_FEATS)
        _ = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, obs_v29=True, obs_v27=True, obs_v26=True, macro_attend=True))
        _ = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, obs_v29=False, obs_v27=True, obs_v26=True, macro_attend=False))
        self.assertEqual(protocol.PAD_TOK_FEATS, protocol.TOK_FEATS)
        self.assertEqual(protocol.PAD_CAND_FEATS, protocol.CAND_FEATS)

    def test_explicit_attend_isolates_models(self) -> None:
        net_on = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, macro_attend=True)).eval()
        net_off = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, macro_attend=False)).eval()
        r = _dummy_ragged(2)
        with torch.no_grad():
            lg_on, v_on = net_on(collate_ragged(r, attend=net_on.cfg.macro_attend).to("cpu"))
            lg_off, v_off = net_off(collate_ragged(r, attend=net_off.cfg.macro_attend).to("cpu"))
        self.assertEqual(lg_on.shape[0], 2)
        self.assertEqual(lg_off.shape[0], 2)
        self.assertTrue(torch.isfinite(v_on).all() and torch.isfinite(v_off).all())

    def test_guarded_step_skips_nan_even_with_fused_defaults_mismatch(self) -> None:
        lin = torch.nn.Linear(4, 2)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
        opt.defaults["fused"] = True
        opt.param_groups[0]["fused"] = False
        w0 = lin.weight.detach().clone()
        lin.weight.grad = torch.full_like(lin.weight, float("nan"))
        lin.bias.grad = torch.zeros_like(lin.bias)
        bad = guarded_step(lin, opt, max_norm=1.0)
        self.assertEqual(bad.item(), 1.0)
        self.assertTrue(torch.equal(lin.weight.detach(), w0))
        self.assertFalse(hasattr(opt, "found_inf"))

    def test_zero_weight_ppo_loss_is_finite(self) -> None:
        ratio = torch.tensor([1.0, 1.1, 0.9], requires_grad=True)
        A = torch.tensor([0.5, -0.2, 0.3])
        W = torch.zeros(3)
        w_sum = W.sum()
        l_pi = torch.where(
            w_sum > 0,
            -(W * torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A)).sum() / w_sum.clamp(min=1e-8),
            w_sum.new_zeros(()),
        )
        self.assertTrue(torch.isfinite(l_pi))
        self.assertEqual(l_pi.item(), 0.0)
        l_pi.backward()
        self.assertTrue(torch.isfinite(ratio.grad).all())
        self.assertTrue((ratio.grad == 0).all())

    def test_minibatches_early_exit_cleans_up_workers(self) -> None:
        r = _dummy_ragged(16)
        before = threading.active_count()
        gen = minibatches(r, np.arange(16), size=2, device=torch.device("cpu"), workers=2, attend=False)
        next(gen)
        gen.close()
        time.sleep(0.3)
        self.assertLessEqual(threading.active_count(), before)

    def test_train_config_from_args_types_and_validation(self) -> None:
        cfg = TrainConfig.from_args([
            "--learner-fast", "false",
            "--muon-lr", "1e-4",
            "--explore-probs", '{"event": 0.2}',
            "--model-macro-attend", "true",
        ])
        self.assertFalse(cfg.learner_fast)
        self.assertEqual(cfg.muon_lr, 1e-4)
        self.assertEqual(cfg.explore_probs, {"event": 0.2})
        self.assertTrue(cfg.model.macro_attend)
        self.assertIsNone(TrainConfig.from_args(["--muon-lr", "none"]).muon_lr)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump({"bad_field_typo": 1}, fh)
            tmp_path = fh.name
        try:
            with self.assertRaises(ValueError):
                TrainConfig.from_args(["--config", tmp_path])
        finally:
            os.unlink(tmp_path)


if __name__ == "__main__":
    unittest.main()
