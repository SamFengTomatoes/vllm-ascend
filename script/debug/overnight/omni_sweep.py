"""Compare interleaved graph lengths to measure sensitivity to replay overhead."""

import statistics as st

import torch


def sweep(fns, stream, short=8, long=40):
    graphs = {}
    for key, fn in fns.items():
        for n in (short, long):
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                for i in range(n):
                    fn(i)
            graphs[key, n] = g
            for _ in range(4):
                g.replay()
    torch.npu.synchronize()

    def time(g):
        a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(12):
            g.replay()
        b.record()
        torch.npu.synchronize()
        return 1000 * a.elapsed_time(b) / 12

    rows = []
    for i in range(16):
        order = list(fns)
        if i % 2:
            order.reverse()
        order = order[i // 4 :] + order[: i // 4]
        ns = (short, long) if i % 4 < 2 else (long, short)
        rows.append({k: {n: time(graphs[k, n]) for n in ns} for k in order})
    slopes = [{k: (v[long] - v[short]) / (long - short) for k, v in row.items()} for row in rows]
    base = next(iter(fns))
    paired = {}
    for k in fns:
        delta = [r[base] - r[k] for r in slopes]
        paired[k] = {
            "saving_us": st.median(delta),
            "wins": sum(d > 0 for d in delta),
            "us": st.median(r[k] for r in slopes),
            "long_graph_us": st.median(r[k][long] for r in rows),
            "short_graph_us": st.median(r[k][short] for r in rows),
        }
    return {"calls": [short, long], "paired": paired, "total_us": rows}
