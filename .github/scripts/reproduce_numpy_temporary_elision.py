"""Report whether ndarray addition returns and rewrites an input array."""

import sys
import sysconfig

import numpy as np


def probe(size: int, *, ufunc: bool) -> tuple[float, float, bool]:
    """Evaluate the same arithmetic with an operator or an explicit ufunc."""
    g = np.full(size, 6.0)
    e = np.full(size, 2.0)
    total = np.add(g, e) if ufunc else g + e
    return float(g[0]), float(total[0]), total is g


def main() -> None:
    """Compare array sizes on either side of NumPy 1.26's 256 KiB cutoff."""
    print(f"{sys.version=}; {np.__version__=}; {np.__file__=}")
    print(f"Py_TAIL_CALL_INTERP={sysconfig.get_config_var('Py_TAIL_CALL_INTERP')}")
    for size in (32_767, 32_768):
        print(
            f"{size}: operator={probe(size, ufunc=False)}, ufunc={probe(size, ufunc=True)}"
        )


if __name__ == "__main__":
    main()
