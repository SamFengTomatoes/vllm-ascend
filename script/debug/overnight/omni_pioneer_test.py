"""CPU-only contract tests for the isolated Pioneer comparison."""

from types import SimpleNamespace
from unittest import TestCase, main, mock

import omni_pioneer as p
import torch


class Pioneer(TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        cls.s, cls.cases = p.generate(12)

    def test_page_and_row_guards(self):
        c, alt = self.cases
        self.assertFalse(c["table"].equal(alt["table"]))
        self.assertFalse(c["idx"].equal(alt["idx"]))
        for name, i, val, message in (
            ("table", (0, 0), c["table"][1, 2], "page IDs"),
            ("idx", (0, 0, 9), c["idx"][0, 0, 10], "causal top-k"),
            ("idx", (0, 0, 9), c["lens"][0] - 3, "causal top-k"),
            ("idx", (0, 0, 9), -1, "causal top-k"),
            ("packed_q", (0, 0, -1), 1000, "Q packing"),
        ):
            t = c[name].clone()
            t[i] = val
            with (
                self.subTest(name=name, value=val),
                self.assertRaisesRegex(ValueError, message),
            ):
                p.validate(self.s, {**c, name: t}, 12)
        ks = self.s["ks"].clone()
        ks[0, 0, -1] = 1000
        with self.assertRaisesRegex(ValueError, "sink representation"):
            p.validate({**self.s, "ks": ks}, c, 12)

    def test_original(self):
        c = self.cases[0]
        fake = mock.Mock(return_value=("context", "max", "sum"))
        fused = mock.Mock(return_value="result")
        with mock.patch.object(torch.ops, "_C_ascend", SimpleNamespace(npu_sparse_flash_attention=fake)):
            result = p.call("base", self.s, c, fused, None, None, 12)
        self.assertEqual(result, "result")
        kw = fake.call_args.kwargs
        self.assertIs(kw["key"], self.s["kv"])
        self.assertIs(kw["value"], kw["key"])
        self.assertIs(kw["key_rope"], self.s["rope"])
        self.assertIs(kw["query_rope"], c["qr"])
        self.assertTrue(kw["return_softmax_lse"])
        self.assertEqual(fused.call_args.args[5:8], ("context", "max", "sum"))
        self.assertIs(fused.call_args.args[8], self.s["wv"])

    def test_api(self):
        s = self.s
        for h in (12, 16):
            c = self.cases[0].copy()
            c["packed_q"] = p.pack(c["q"], c["qr"], h)
            p.validate(s, c, h)
            self.assertFalse(c["packed_q"][:, 12:].any())

            def candidate(q, k, v, idx, scale, c=c, **kwargs):
                self.assertTrue(q.equal(c["packed_q"]))
                self.assertIs(k, s["packed"])
                self.assertIs(v, s["kv"])
                self.assertIs(idx, c["idx"])
                self.assertEqual(scale, 192**-0.5)
                self.assertIs(kwargs["key_sink"], s["ks"])
                self.assertIs(kwargs["value_sink"], s["vs"])
                self.assertIs(kwargs["actual_seq_lengths_query"], s["ends"])
                self.assertIs(kwargs["actual_seq_lengths_kv"], c["lens"])
                self.assertIs(kwargs["block_table"], c["table"])
                self.assertFalse(kwargs["return_softmax_lse"])
                self.assertEqual(kwargs["layout_kv"], "PA_BSND")
                self.assertEqual(kwargs["layout_query"], "TND")
                self.assertEqual(kwargs["sparse_mode"], 3)
                self.assertEqual(kwargs["attention_mode"], 2)
                return q[:, :, :512].contiguous(), None, None

            def project(x, w, c=c, **kwargs):
                self.assertTrue(x.equal(c["q"]) and x.is_contiguous())
                self.assertIs(w, s["vt"])
                self.assertEqual(
                    kwargs,
                    {"perm_x1": (1, 0, 2), "perm_x2": (0, 1, 2), "perm_y": (1, 0, 2)},
                )
                return x[:, :, :128]

            for mode in ("pioneer", "ready"):
                y = p.call(mode, s, c, None, candidate, project, h)
                self.assertTrue(y.equal(c["q"][:, :, :128].reshape(32, 1536)))

    def test_joint_formula_and_rounding(self):
        for c in self.cases:
            checks, ref = p.oracle(self.s, c)
            self.assertEqual(ref.shape, (32, 1536))
            self.assertLess(checks["fp64_max_abs"], 1e-10)
            self.assertGreater(checks["rounding_only"]["changed"], 0)
            padded = {**c, "packed_q": p.pack(c["q"], c["qr"], 16)}
            _, other = p.oracle(self.s, padded)
            self.assertTrue(ref.equal(other))


if __name__ == "__main__":
    main()
