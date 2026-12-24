"""Parse a profile_bs8.py log in the container. Default to rank zero."""

import argparse
from pathlib import Path

from summarize_profile import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    root = Path("/project/logs/npu-profile").resolve()
    traces = [
        Path(line.removeprefix("trace ")).resolve()
        for line in args.log.read_text().splitlines()
        if line.startswith("trace ") and f"_rank{args.rank}_" in line
    ]
    if not traces:
        parser.error("no trace for this rank")
    for trace in traces:
        if trace.parent != root or not trace.name.endswith("_ascend_pt") or not trace.is_dir():
            parser.error(f"unexpected trace directory {trace}")
        csv = trace / "ASCEND_PROFILER_OUTPUT/kernel_details.csv"
        if not csv.is_file():
            from torch_npu.profiler.profiler import analyse

            analyse(str(trace))
        read(csv)


if __name__ == "__main__":
    main()
