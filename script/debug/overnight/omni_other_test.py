"""用原 fork 的 mHC 和 omni-ops 的 C++ schema 核对合成诊断。"""

import os
import unittest
from pathlib import Path

import omni_other_conv as conv
import omni_other_mhc as mhc
import torch


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.inference_mode()
    @unittest.skipUnless(os.environ.get("VLLM_SRC"), "set VLLM_SRC for upstream reference")
    def test_mixer(self):
        for middle in (False, True):
            report = mhc.run(middle)
            self.assertEqual(report["controls"][0], report["controls"][-1])
            for item in report["controls"]:
                self.assertGreater(item["raw_score_row_error"], 0.2)
                self.assertEqual(item["complete"]["streams"]["changed"], 0)
                self.assertLess(max(v["relative_l2"] for v in item["complete"].values()), 0.001)

    @unittest.skipUnless(os.environ.get("VLLM_SRC"), "set VLLM_SRC for upstream reference")
    def test_sinkhorn(self):
        score = mhc.inputs(10)[-1] * 5
        result = mhc.sinkhorn(score)
        self.assertGreater((score.sum(-1) - 1).abs().max(), 1)
        from omni_reference import cpu_mixer

        self.assertTrue(torch.equal(result, cpu_mixer(20)._sinkhorn(score)))
        self.assertLess((result.sum(-1) - 1).abs().max(), (score.sum(-1) - 1).abs().max())
        self.assertLess((result.sum(-2) - 1).abs().max(), 1e-4)

    @torch.inference_mode()
    def test_history(self):
        for dim in (1024, 512, 1536):
            report = conv.trial(dim)["steps"]
            for rows in report.values():
                self.assertFalse(any(v["state_changed"] or v["reserved_nonzero"] for v in rows))
            self.assertFalse(any(v["output_changed"] for v in report["separate"]))
            self.assertTrue(all(v["output_changed"] for v in report["fused"]))

    def test_rollback(self):
        c = conv.counterexample()
        self.assertEqual(c["linear5"], c["ring_required"])
        self.assertNotEqual(c["ring_required"], c["first_five_aliased"])
        self.assertNotEqual(*c["first_filter"])
        d, steps = conv.prepare(512, "cpu")
        checked = set()
        for row in steps:
            conv.load(d, row)
            checked.update(row[1].tolist())
            obs = conv.simulation(d, "separate")
            self.assertEqual(conv.changes(obs, conv.oracle(row[-1], d.weight, False)), 0)
        self.assertEqual(checked, {1, 2, 3, 4})

    @torch.inference_mode()
    @unittest.skipUnless(os.environ.get("OMNI_SRC"), "set OMNI_SRC for upstream reference")
    def test_schemas(self):
        path = (
            Path(os.environ["OMNI_SRC"])
            / "inference/ascendc/torch_ops_extension/omni_custom_ops/csrc_base/ops_def_registration.cpp"
        )
        src = path.read_text()
        lib = torch.library.Library("custom", "FRAGMENT")
        for op in ("npu_ai_infra_mega_mhc", "npu_ai_infra_fused_causal_conv1d"):
            statement = src[src.index('m.def("' + op + "(") :].split(";", 1)[0]
            schema = "".join(statement.split('"')[1::2])
            lib.define(schema)

        def cpu_mega(y, x, p, m, phi, a, b, g1, g0, g2=None, **kw):
            return mhc.formula(y, x, p, m, phi, a, b, g1, g0, g2)

        def cpu_conv(x, w, state, **kw):
            self.assertEqual(kw["max_query_len"], 4)
            self.assertEqual(kw["cache_indices"].tolist(), conv.SLOTS.tolist())
            self.assertEqual(state.shape[1], 5)
            return x.clone()

        lib.impl("npu_ai_infra_mega_mhc", cpu_mega, "CPU")
        lib.impl("npu_ai_infra_fused_causal_conv1d", cpu_conv, "CPU")
        d, steps = conv.prepare(512, "cpu")
        conv.load(d, steps[0])
        for mode in ("fused", "separate"):
            self.assertEqual(conv.make(d, mode, True)().shape, d.x.shape)
        y, x, p, m = mhc.inputs(56)
        for middle in (None, torch.ones(10240)):
            result = torch.ops.custom.npu_ai_infra_mega_mhc(
                y,
                x,
                p,
                m,
                torch.zeros(24, 10240),
                torch.ones(3),
                torch.zeros(24),
                torch.ones(2560),
                torch.ones(2560),
                middle,
                norm_eps=1e-5,
                mhc_pre_norm_eps=1e-6,
                hc_eps=1e-6,
                compute_mode=0,
            )
            self.assertEqual([t.shape for t in result], [y.shape, p.shape, m.shape, x.shape])


if __name__ == "__main__":
    unittest.main()
