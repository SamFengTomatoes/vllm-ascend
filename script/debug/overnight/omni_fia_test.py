"""CPU 对照测试。Mock 仅检查调用契约，设备算子须另测。"""

import unittest
from unittest.mock import Mock

import omni_fia as bench
import torch


class TestFIA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.s, cls.cases = bench.prepare()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_oracle(self):
        for c in self.cases:
            checks, ref = bench.cpu(self.s, c)
            self.assertEqual(ref.shape, (32, 1536))
            self.assertLess(checks["fp64_context_max_abs"], 1e-11)

    def test_bad_position(self):
        c = self.cases[1].copy()
        c["positions"] = c["positions"].roll(1)
        with self.assertRaisesRegex(ValueError, "band"):
            bench.cpu(self.s, c)

    def test_pa_contract(self):
        ops = Mock()
        marker = object()
        ops.npu_fused_infer_attention_sink.return_value = (marker, None)
        for c in self.cases:
            ends, lens = self.s["ends"].long(), c["lens"].long()
            self.assertIs(bench.fia(ops, self.s, c, ends, lens, (20, 40)), marker)
            meta = ops._npu_fused_infer_attention_sink_metadata
            args, kw = meta.call_args
            self.assertEqual(args, (12, 1, 512, 512))
            self.assertEqual(kw["input_layout_kv"], "BnBsH")
            self.assertEqual(kw["k_sink_num"], 128)
            self.assertEqual(kw["rope_head_dim"], 64)
            self.assertEqual(kw["batch_size"], 8)
            self.assertIs(kw["actual_seq_lengths"], ends)
            self.assertIs(kw["actual_seq_lengths_kv"], lens)
            (q, k, v), params = ops.npu_fused_infer_attention_sink.call_args
            self.assertIs(q, c["q"])
            self.assertIs(k, v)
            self.assertEqual(k.shape, (530, 128, 512))
            self.assertEqual(k.data_ptr(), self.s["kv"].data_ptr())
            self.assertEqual(params["key_rope"].shape, (530, 128, 64))
            self.assertIs(params["block_table"], c["table"])
            self.assertIs(params["meta_data"], meta.return_value)
            self.assertIs(params["actual_seq_qlen"], ends)
            self.assertIs(params["actual_seq_kvlen"], lens)
            self.assertIs(params["key_sink"], params["value_sink"])
            self.assertEqual(params["key_sink"].shape, (128, 1, 512))
            self.assertEqual(params["key_rope_sink"].shape, (128, 1, 64))
            for each in (kw, params):
                self.assertEqual(each["input_layout"], "TND")
                self.assertEqual(each["pre_tokens"], 511)
                self.assertEqual(each["next_tokens"], 0)
                self.assertEqual(each["sparse_mode"], 4)
                self.assertEqual(each["block_size"], 128)
            self.assertNotIn("sink_number", params)
        self.assertEqual(meta.call_count, 2)


if __name__ == "__main__":
    unittest.main()
