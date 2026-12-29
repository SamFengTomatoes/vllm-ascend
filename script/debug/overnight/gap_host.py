"""Shared binary record and nearest-rank summary."""

import math
import statistics
import struct

RECORD = struct.Struct("<QQq40s")


def stat(values):
    vals = sorted(values)
    return [
        len(vals),
        *[
            round(n, 5)
            for n in [
                statistics.fmean(vals),
                statistics.median(vals),
                vals[math.ceil(len(vals) * 0.95) - 1],
                max(vals),
            ]
        ],
    ]
