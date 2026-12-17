# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Use one local backend or name two to divide a vector."""
import argparse
import os

from hyperl.vectors import Vectors, kernel


@kernel
def score(x, w, bias):
    return (x * w + bias).relu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="*", default=["cpu"])
    args = parser.parse_args()
    runtime = Vectors(os.environ["HYPERL_TEST_CPU"], devices=args.devices)
    print(runtime.placement(5))
    result = runtime.run(score, x=[-1, 2, 3, 4, 5], w=[2, 3, 4, 5, 6], bias=[1] * 5)
    if list(result) != [0, 7, 13, 21, 31]:
        raise RuntimeError("Unexpected output")
    print(list(result))


if __name__ == "__main__":
    main()
