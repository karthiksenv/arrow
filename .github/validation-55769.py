import math
import platform
import sys

import pyarrow as pa
import pyarrow.compute as pc


def check(actual, expected):
    actual = actual.to_pylist()
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        if want is not None and math.isnan(want):
            assert math.isnan(got), (actual, expected)
        else:
            assert got == want, (actual, expected)


mode = sys.argv[1]
print(platform.platform(), sys.version, pa.__version__, pa.cpp_version, flush=True)
assert sys.version_info[:2] == (3, 12)
assert platform.system() == "Darwin" and platform.machine() == "arm64"
if mode != "fixed":
    assert mode == pa.__version__
else:
    assert pa.cpp_version.startswith("27.")
nan = float("nan")
for ty in (pa.float32(), pa.float64()):
    for func, first, last in ((pc.cumulative_max, -math.inf, 2),
                              (pc.cumulative_min, math.inf, 1)):
        if mode == "25.0.1":
            lo = 2**(-126 if ty == pa.float32() else -1022)
            hi = (2 - 2**(-23 if ty == pa.float32() else -52)) / lo * 2
            first = lo if func is pc.cumulative_max else hi
        elif mode == "fixed":
            first = nan
        for values, expected in (
            ([nan, 1, 2], [first, 1, last]),
            ([nan], [first]),
            ([nan, nan, 1], [first, first, 1]),
            ([1, nan, 2], [1, 1, last]),
        ):
            result = func(pa.array(values, ty))
            print(ty, func.__name__, values, result.to_pylist())
            check(result, expected)
        if mode == "fixed":
            chunks = pa.chunked_array([[None, nan], [], [nan], [1, nan, 2]], ty)
            check(func(chunks, skip_nulls=True), [None, nan, nan, 1, 1, last])
            check(func(chunks, skip_nulls=False), [None] * 6)
            seed = -math.inf if func is pc.cumulative_max else math.inf
            check(func(pa.array([nan, nan, 1], ty), start=seed), [seed, seed, 1])
            check(func(pa.array([nan, nan, 1], ty), start=nan), [nan, nan, 1])
print("All checks passed")
