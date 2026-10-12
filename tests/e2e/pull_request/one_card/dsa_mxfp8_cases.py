# SPDX-License-Identifier: Apache-2.0
"""CPU-only, deterministic manifest for the packed DSA operator test matrix."""

from dataclasses import asdict, dataclass
from itertools import product

LONG_CONTEXTS = (65536, 131072)
BATCH_SIZES = (1, 2, 3, 4, 7, 8, 11, 16)
# Q2 tests two query rows; Q3 also covers two speculative tokens + the main token.
DECODE_QUERY_COUNTS = (1, 2, 3)
RATIOS = (1, 4, 128)
RAGGED_PREFILL = (2335, 4091, 4558, 1039, 1001, 78)


@dataclass(frozen=True)
class Case:
    name: str
    mode: str
    ratio: int
    lengths: tuple[int, ...]
    query_lengths: tuple[int, ...]
    hif8: bool
    seed: int = 20261009

    def to_dict(self):
        # Keep the in-memory manifest equal to its JSON round-trip for --resume.
        return asdict(self) | {"lengths": list(self.lengths), "query_lengths": list(self.query_lengths)}


def cases():
    result = []

    def add(name, mode, lengths, query_lengths):
        for ratio, enabled in product(RATIOS, (False, True)):
            result.append(
                Case(
                    f"{name}-c{ratio}-hif8{int(enabled)}",
                    mode,
                    ratio,
                    tuple(lengths),
                    tuple(query_lengths),
                    enabled,
                )
            )

    for length, batch, queries in product(LONG_CONTEXTS, BATCH_SIZES, DECODE_QUERY_COUNTS):
        add(f"decode-l{length}-b{batch}-q{queries}", "decode", [length] * batch, [queries] * batch)
    for batch in BATCH_SIZES:
        add(f"prefill-4096-b{batch}", "prefill", [4096] * batch, [4096] * batch)
    add("prefill-ragged", "prefill", RAGGED_PREFILL, RAGGED_PREFILL)
    add("prefill-ragged-reversed", "prefill", RAGGED_PREFILL[::-1], RAGGED_PREFILL[::-1])
    # Chunked prefill has a distinct prefix for every request.
    prefixes = (65536, 127, 128, 4096, 0, 131072 - 78)
    lengths = tuple(q + prefix for q, prefix in zip(RAGGED_PREFILL, prefixes))
    add("prefill-ragged-prefix", "prefill", lengths, RAGGED_PREFILL)
    for batch, queries in product((3, 7), (1, 3)):
        lengths = tuple(131072 - offset for offset in (0, 1, 127, 128, 129, 511, 4096)[:batch])
        add(f"decode-ragged-b{batch}-q{queries}", "decode", lengths, [queries] * batch)
    # Compression/page/window boundaries, including requests with no compressed rows.
    for length in (1, 2, 3, 4, 127, 128, 129, 511, 512, 513):
        queries = min(length, 3)
        add(f"boundary-l{length}", "decode", [length] * 3, [queries] * 3)
    return tuple(result)
