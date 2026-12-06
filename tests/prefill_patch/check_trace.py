"""Check patch membership in a prompt-only STRATA_NEMO_ROUTE_TRACE file."""

import argparse
from pathlib import Path
import struct


def check(path: Path, patch_size: int, top_k: int = 22) -> tuple[int, int]:
    if patch_size < 1:
        raise ValueError("patch size must be positive")
    data = path.read_bytes()
    offset = records = checked_rows = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("truncated trace header")
        layer, rows = struct.unpack_from("<ii", data, offset)
        offset += 8
        if layer < 0 or rows <= 0:
            raise ValueError("invalid trace header")
        end = offset + rows * top_k * 4
        if end > len(data):
            raise ValueError("truncated trace record")
        values = struct.unpack_from(f"<{rows * top_k}i", data, offset)
        offset = end
        if rows == 1:
            continue
        records += 1
        for row in range(rows):
            anchor = row - row % patch_size
            current = values[row * top_k : (row + 1) * top_k]
            first = values[anchor * top_k : (anchor + 1) * top_k]
            if current != first:
                raise AssertionError(
                    f"layer {layer}, row {row}: expert IDs differ from patch anchor {anchor}"
                )
            checked_rows += 1
    if not records:
        raise AssertionError("no multi-row prompt records found")
    return records, checked_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--patch-size", type=int, required=True)
    args = parser.parse_args()
    count, rows = check(args.trace, args.patch_size)
    print(f"checked {count} multi-row records and {rows} token-layer rows")
