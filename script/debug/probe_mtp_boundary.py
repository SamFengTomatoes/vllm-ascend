# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""仅用于单个 rank 的一次 eager 草稿前向。直接运行只做 CPU 自检。"""

import torch
import torch.nn.functional as F


def projection_input(out, pad, mode="pad"):
    """仅在 pad 为零时允许旁路或显式复制。"""
    if mode not in ("pad", "direct", "clone"):
        raise ValueError(f"Unknown mode: {mode}")
    if pad != 0 or mode == "pad":
        return F.pad(out, (0, 0, 0, pad))
    return out if mode == "direct" else out.clone()


class BoundaryProbe:
    """在目标步之前分配。四个快照按当前流的排队顺序取样。"""

    def __init__(self, device, max_rows, channels):
        self.buffers = torch.empty((4, max_rows, channels), device=device, dtype=torch.bfloat16)
        self.info = {}
        self.refs = []

    def _take(self, name, x):
        assert x.ndim == 2 and x.dtype == self.buffers.dtype
        assert x.device == self.buffers.device and x.shape[1] == self.buffers.shape[2]
        assert len(x) <= self.buffers.shape[1]
        self.buffers[len(self.refs), : len(x)].copy_(x.detach())
        self.refs.append(x)
        self.info[name] = {
            "data": x.data_ptr(),
            "storage": x.untyped_storage().data_ptr(),
            "offset": x.storage_offset(),
            "shape": list(x.shape),
            "stride": list(x.stride()),
        }

    def start(self, out, pad):
        assert not self.refs
        self.pad = pad
        self._take("conv", out)

    def after_pad(self, out, padded):
        assert len(self.refs) == 1 and out is self.refs[0]
        assert len(padded) == len(out) + self.pad
        self._take("source_after_pad", out)
        self._take("pad_result", padded)

    def before_proj(self, module, args):
        # 仅给目标层注册一次 pre-hook。也可在 forward 第一行直接调用。
        assert len(self.refs) == 3
        self._take("proj_input", args[0])

    def project(self, o_proj, out, pad, mode="pad"):
        """原样返回投影结果，在四处取样，异常时也移除临时 hook。"""
        self.start(out, pad)
        padded = projection_input(out, pad, mode)
        self.after_pad(out, padded)
        handle = o_proj.register_forward_pre_hook(self.before_proj)
        try:
            return o_proj(padded)
        finally:
            handle.remove()

    def report(self, sample_rows=()):
        """在同一流的前向结束后调用。sample_rows 是本批有效采样行的 CPU 整数。"""
        assert len(self.refs) == 4
        sample_rows = tuple(sample_rows)
        if not all(isinstance(r, int) for r in sample_rows):
            raise TypeError("Pass CPU row indices as Python integers")
        rows = min(map(len, self.refs))
        result = {"pad": self.pad, "common_rows": rows, "points": {}}
        prev = None
        for i, (name, meta) in enumerate(self.info.items()):
            bits = self.buffers[i, : len(self.refs[i])].cpu().view(torch.int16)
            # BF16 指数全 1，直接在 CPU 查原始位，覆盖 NaN 和正负 Inf。
            bad = (bits & 0x7F80) == 0x7F80
            point = dict(meta)
            point["nonfinite_common"] = int(bad[:rows].sum())
            point["nonfinite_tail"] = int(bad[rows:].sum())
            point["bad_sample_rows"] = [r for r in sample_rows if 0 <= r < len(bits) and bad[r].any()]
            if bad.any():
                r, c = divmod(int(bad.flatten().byte().argmax()), bits.shape[1])
                point["first_bad"] = [r, c, hex(int(bits[r, c]) & 0xFFFF)]
            if prev is not None:
                changed = prev[:rows] != bits[:rows]
                point["changed_common"] = int(changed.sum())
                if point["changed_common"]:
                    r, c = divmod(int(changed.flatten().byte().argmax()), bits.shape[1])
                    point["first_change"] = [r, c, hex(int(prev[r, c]) & 0xFFFF), hex(int(bits[r, c]) & 0xFFFF)]
            if i == 3:
                point["changed_since_pad"] = int((prev != bits).sum()) if prev.shape == bits.shape else None
            prev = bits
            result["points"][name] = point
        return result


def self_test():
    for pad, fault in [(0, "clean"), (2, "tail"), (0, "source"), (0, "input"), (-1, "crop")]:
        probe = BoundaryProbe("cpu", 10, 128)
        x = torch.ones(8, 128, dtype=torch.bfloat16)
        probe.start(x, pad)
        y = F.pad(x, (0, 0, 0, pad))
        if fault == "tail":
            y[9, 3] = float("inf")
        if fault == "source":
            x[2, 4] = float("nan")
        probe.after_pad(x, y)
        if fault == "input":
            y[2, 4] = float("nan")
        hook = torch.nn.Identity()
        hook.register_forward_pre_hook(probe.before_proj)
        hook(y)
        p = probe.report([2])["points"]
        assert p["conv"]["nonfinite_common"] == 0
        assert p["source_after_pad"]["changed_common"] == int(fault == "source")
        assert p["pad_result"]["nonfinite_tail"] == int(fault == "tail")
        assert p["proj_input"]["changed_since_pad"] == int(fault == "input")
        assert ("first_change" in p["proj_input"]) == (fault == "input")
        assert p["proj_input"]["bad_sample_rows"] == ([2] if fault == "input" else [])
        print(torch.__version__, pad, fault, "alias", x.data_ptr() == y.data_ptr(), "OK")


if __name__ == "__main__":
    self_test()
