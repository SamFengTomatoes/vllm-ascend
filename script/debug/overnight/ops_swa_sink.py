"""SWA decode only. No serving, model or live KV. CPU oracle or isolated NPU replay."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import torch

B, WIDTH, H, D, R, V, P, W = 8, 4, 12, 512, 64, 128, 128, 512
T = B * WIDTH
SCALE = 192**-0.5
BF = torch.bfloat16
PAGE_COUNT = 2 + B * 66
SINK_HASH = "9603a05056ca668ee0b4d200db7f5a582e473e7464e6ac0a4d7acc0b44db21eb"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def build(table, selected, column, sink_ids):
    # Row 0 in the shadow table references a dedicated read-only sink page.
    return torch.cat((column, table[:, 1:]), 1), torch.cat((sink_ids, selected), -1)


def validate(case, static):
    lens, table, idx = (case[k] for k in ("lens", "table", "idx"))
    check(
        lens.shape == (B,) and table.shape == (B, 1024) and idx.shape == (T, 1, W),
        "layout",
    )
    check(
        all(x.dtype == torch.int32 for x in (table, lens, idx, static["ends"], static["column"], static["ids"])),
        "dtype",
    )
    check(
        torch.equal(static["ends"], torch.arange(WIDTH, T + 1, WIDTH)),
        "wrong query ends",
    )
    check(
        bool(((lens >= W + P + WIDTH - 1) & (lens <= 66 * P)).all()),
        "outside scratch or logical page 0 still visible",
    )
    check(
        torch.equal(static["column"], torch.ones(B, 1, dtype=torch.int32)),
        "sink page not reserved",
    )
    check(
        torch.equal(static["ids"], torch.arange(P).view(1, 1, P).expand(T, 1, P)),
        "sink IDs",
    )
    check(
        bool(((table[:, :66] >= 2) & (table[:, :66] < PAGE_COUNT)).all()) and table[:, :66].unique().numel() == B * 66,
        "page range/alias",
    )
    check(bool((table[:, 66:] == 0).all()), "nonempty tail")
    last = lens[:, None] - WIDTH + torch.arange(WIDTH)
    valid = last.reshape(T, 1, 1) - W + 1 + torch.arange(W)
    check(torch.equal(idx, valid), "window mismatch")
    new_table, new_ids = build(table, idx, static["column"], static["ids"])
    check(
        torch.equal(new_ids[:, :, P:], idx) and torch.equal(new_table[:, 1:], table[:, 1:]),
        "logical positions changed",
    )
    check(
        torch.equal(static["kv"][1, :, 0].float(), static["sink"])
        and torch.equal(static["rope"][1, :, 0].float(), static["pe"]),
        "sink representation loss",
    )
    return new_table, new_ids


def generate():
    gen = torch.Generator().manual_seed(20261229)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(BF)

    kv = rnd(PAGE_COUNT, P, 1, D)
    rope = rnd(PAGE_COUNT, P, 1, R)
    kv[0].zero_()
    rope[0].zero_()
    wv = rnd(H, V, D, scale=D**-0.5)
    static = {
        "kv": kv,
        "rope": rope,
        "sink": kv[1, :, 0].float(),
        "pe": rope[1, :, 0].float(),
        "wv": wv.float(),
        "vt": wv.transpose(1, 2).contiguous(),
        "ends": torch.arange(WIDTH, T + 1, WIDTH, dtype=torch.int32),
        "column": torch.ones(B, 1, dtype=torch.int32),
        "ids": torch.arange(P, dtype=torch.int32).repeat(T, 1, 1),
    }
    cases = []
    for lengths in (
        [8192, 8193, 8194, 8195, 8196, 8319, 8320, 8321],
        [643, 644, 767, 768, 769, 8190, 8191, 8192],
    ):
        lens = torch.tensor(lengths, dtype=torch.int32)
        table = torch.zeros(B, 1024, dtype=torch.int32)
        table[:, :66] = 2 + torch.randperm(B * 66, generator=gen, dtype=torch.int32).view(B, 66)
        pos = lens[:, None] - WIDTH + torch.arange(WIDTH, dtype=torch.int32)
        idx = pos.reshape(T, 1, 1) - W + 1 + torch.arange(W, dtype=torch.int32)
        case = {
            "lens": lens,
            "table": table,
            "idx": idx,
            "q": rnd(T, H, D),
            "qr": rnd(T, H, R),
        }
        if cases:
            case["q"][0].zero_()
            case["qr"][0].zero_()
            case["q"][1, 0] = static["sink"][0].to(BF)
        case["shadow"], case["joint"] = validate(case, static)
        cases.append(case)
    return static, cases


def delta(ref, x):
    check(
        ref.shape == x.shape and ref.dtype == x.dtype and torch.isfinite(ref).all() and torch.isfinite(x).all(),
        "shape/dtype/nonfinite",
    )
    a, b = ref.float(), x.float()
    bits = {BF: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}[x.dtype]
    diff = (b - a).abs()
    return {
        "total": a.numel(),
        "changed": int((ref.view(bits) != x.view(bits)).sum()),
        "max_abs": diff.max().item(),
        "relative_l2": float(diff.norm() / a.norm().clamp_min(1e-20)),
    }


def gather(plane, table, ids):
    ids = ids[:, 0].long()
    batch = torch.arange(T)[:, None] // WIDTH
    return plane[table[batch, ids // P].long(), ids % P, 0]


def project(x, s):
    return torch.bmm(x.transpose(0, 1), s["wv"].to(x.dtype).transpose(1, 2)).transpose(0, 1).reshape(T, H * V)


def oracle(s, c):
    table, ids = validate(c, s)
    q, qr = c["q"].double(), c["qr"].double()
    k = gather(s["kv"], c["table"], c["idx"]).double()
    r = gather(s["rope"], c["table"], c["idx"]).double()
    sink, pe = s["sink"].double(), s["pe"].double()
    all_k = gather(s["kv"], table, ids).double()
    all_r = gather(s["rope"], table, ids).double()
    for a, b, prefix in ((all_k, k, sink), (all_r, r, pe)):
        check(
            torch.equal(a[:, :P], prefix.expand(T, -1, -1)) and torch.equal(a[:, P:], b),
            "physical gather",
        )

    def scores(k, r):
        return (q @ k.transpose(-1, -2) + qr @ r.transpose(-1, -2)) * SCALE

    window = scores(k, r)
    learn = scores(sink, pe)
    joint = scores(all_k, all_r)
    ctx = joint.softmax(-1) @ all_k
    regular = window.softmax(-1) @ k
    m = window.amax(-1, keepdim=True)
    shift = torch.maximum(m, learn.amax(-1, keepdim=True))
    mass = (window - shift).exp().sum(-1, keepdim=True)
    weights = (learn - shift).exp()

    def merge(real):
        return (mass * real + weights @ sink) / (mass + weights.sum(-1, keepdim=True))

    merged = merge(regular)
    err = (merged - ctx).abs().max().item()
    check(err < 1e-11, "joint softmax mismatch")
    reference = project(ctx, s).to(BF)
    base = project(merge(regular.to(BF).double()), s).to(BF)
    candidate = project(ctx.to(BF).double(), s).to(BF)
    return {
        "fp64_context_max_abs": err,
        "base_vs_joint_rounding": delta(base, candidate),
        "base_vs_oracle": delta(reference, base),
        "candidate_vs_oracle": delta(reference, candidate),
    }, reference


def source_fn(path):
    if path is None:
        import vllm_ascend

        path = Path(vllm_ascend.__file__).parent / "ops/triton/openpangu_sink.py"
    check(
        hashlib.sha256(path.read_bytes()).hexdigest() == SINK_HASH,
        "expected pinned openpangu_sink.py",
    )
    spec = importlib.util.spec_from_file_location("ops_swa_sink_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.fused_sink_merge


def timed(g, n):
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(n):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / n
