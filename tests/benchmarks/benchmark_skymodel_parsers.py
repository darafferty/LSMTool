"""Time both makesourcedb readers with the same generated input files."""

from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from timeit import repeat

import numpy as np

from lsmtool import tableio
from lsmtool.testing import SkyModelGenerator


def main():
    if tableio._skymodel is None:
        raise SystemExit("Install LSMTool with the native sky model reader.")

    readers = (tableio._read_skymodel_python, tableio._read_skymodel_native)
    generator = SkyModelGenerator()
    print(
        f"{'Sources':>9} {'Python (ms)':>12} {'Native (ms)':>12} {'Speedup':>9}"
    )
    with TemporaryDirectory() as directory:
        for size in (10_000, 50_000, 100_000):
            path = Path(directory) / f"model-{size}.sky"
            generator.to_file(
                path, size, (10, 10), np.random.default_rng(881726)
            )
            samples = []
            for reader in readers:
                # Warm the filesystem cache and validate the generated input.
                if len(reader(path)) != size:
                    raise ValueError(
                        f"Unexpected source count from {reader.__name__}"
                    )
                samples.append(
                    median(repeat(partial(reader, path), number=1, repeat=7))
                )
            old, new = samples
            print(
                f"{size:>9,} {old * 1e3:>12.2f} {new * 1e3:>12.2f}"
                f" {old / new:>8.1f}x"
            )


if __name__ == "__main__":
    main()
