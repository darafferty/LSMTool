"""Compare, time and profile the Python and native makesourcedb readers.

Both readers must produce identical astropy tables, so the timings compare
the same work. Usage::

    python profile_skymodel_reader.py SKYMODEL [--repeat N] [--prof-dir DIR]
"""

import argparse
import cProfile
import pstats
from pathlib import Path
from statistics import median
from timeit import repeat

import numpy as np

from lsmtool import tableio

READERS = {
    "python": tableio._read_skymodel_python,
    "native": tableio._read_skymodel_native,
}


def assert_tables_equal(expected, actual):
    """Fail with a clear message if two sky model tables differ."""
    assert expected.colnames == actual.colnames, (
        f"column names differ: {expected.colnames} != {actual.colnames}"
    )
    assert len(expected) == len(actual), (
        f"row counts differ: {len(expected)} != {len(actual)}"
    )
    for name in expected.colnames:
        exp, act = expected[name], actual[name]
        where = f"column {name!r}"
        assert exp.dtype == act.dtype, (
            f"{where}: dtype {exp.dtype} != {act.dtype}"
        )
        assert exp.unit == act.unit, f"{where}: unit {exp.unit} != {act.unit}"
        assert exp.shape == act.shape, (
            f"{where}: shape {exp.shape} != {act.shape}"
        )
        exp_mask = np.ma.getmaskarray(exp)
        act_mask = np.ma.getmaskarray(act)
        np.testing.assert_array_equal(
            exp_mask, act_mask, err_msg=f"{where}: mask"
        )
        exp_fill = getattr(exp, "fill_value", None)
        act_fill = getattr(act, "fill_value", None)
        assert np.all(exp_fill == act_fill), (
            f"{where}: fill value {exp_fill!r} != {act_fill!r}"
        )
        exp_data = np.asarray(np.ma.getdata(exp))[~exp_mask]
        act_data = np.asarray(np.ma.getdata(act))[~act_mask]
        if exp.dtype.kind == "f":
            np.testing.assert_allclose(
                act_data, exp_data, rtol=1e-12, atol=0, err_msg=where
            )
        else:
            np.testing.assert_array_equal(act_data, exp_data, err_msg=where)

    assert expected.meta.keys() == actual.meta.keys(), "meta keys differ"
    for key, exp in expected.meta.items():
        act = actual.meta[key]
        if not (isinstance(exp, list) and exp and hasattr(exp[0], "deg")):
            assert exp == act, f"meta {key!r}: {exp!r} != {act!r}"
        else:
            # Patch positions: [Angle(ra), Angle(dec)]
            assert len(exp) == len(act) and all(
                type(e) is type(a)
                and e.__dict__ == a.__dict__
                and e.shape == a.shape
                and e.dtype == a.dtype
                for e, a in zip(exp, act, strict=True)
            ), f"meta {key!r}: types, attributes or shapes differ"
            np.testing.assert_allclose(
                [a.deg for a in act],
                [e.deg for e in exp],
                rtol=1e-12,
                atol=0,
                err_msg=f"meta {key!r}",
            )


def profile(name, reader, path, prof_dir, top):
    profiler = cProfile.Profile()
    profiler.runcall(reader, path)
    out = prof_dir / f"{name}_reader.prof"
    profiler.dump_stats(out)
    print(f"\n===== {name} reader profile ({out}) =====")
    stats = pstats.Stats(profiler).strip_dirs()
    for key in ("cumulative", "tottime"):
        print(f"--- sorted by {key} ---")
        stats.sort_stats(key).print_stats(top)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("skymodel", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--prof-dir", type=Path, default=Path("."))
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    if tableio._skymodel is None:
        raise SystemExit("Install LSMTool with the native sky model reader.")

    # Warm-up read (filesystem cache) and equivalence check.
    tables = {name: reader(args.skymodel) for name, reader in READERS.items()}
    assert_tables_equal(tables["python"], tables["native"])
    table = tables["python"]
    n_patches = sum(
        1
        for v in table.meta.values()
        if isinstance(v, list) and v and hasattr(v[0], "deg")
    )
    print(
        f"Tables identical: {len(table)} sources,"
        f" {len(table.colnames)} columns, {n_patches} patch positions"
    )

    print(f"\n{'Reader':<8} {'min (ms)':>10} {'median (ms)':>12}")
    results = {}
    for name, reader in READERS.items():
        samples = repeat(
            lambda r=reader: r(args.skymodel), number=1, repeat=args.repeat
        )
        results[name] = min(samples)
        print(
            f"{name:<8} {min(samples) * 1e3:>10.1f}"
            f" {median(samples) * 1e3:>12.1f}"
        )
    print(f"Speedup (min): {results['python'] / results['native']:.1f}x")

    args.prof_dir.mkdir(parents=True, exist_ok=True)
    for name, reader in READERS.items():
        profile(name, reader, args.skymodel, args.prof_dir, args.top)


if __name__ == "__main__":
    main()
