# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Compute on a temporary, disposable database. No user database is opened."""
import argparse
import os
from pathlib import Path
import sqlite3
import tempfile

from hyperl.database import Database
from hyperl.vectors import Vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("sqlite", "duckdb"))
    args = parser.parse_args()
    connect = sqlite3.connect
    if args.engine == "duckdb":
        from duckdb import connect
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "samples.db"
        db = connect(str(path))
        try:
            db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY, x DOUBLE, y DOUBLE)")
            db.execute("INSERT INTO samples VALUES (1,2,3),(2,4,5),(3,6,7)")
            db.commit()
        finally:
            db.close()
        source = Database(path)
        cpu = Vectors(os.environ["HYPERL_TEST_CPU"])
        total = 0
        for batch in source.batches("samples", {"x": "x", "y": "y"}, batch_size=2):
            total += sum(cpu.run("add", **batch))
        if total != 27:
            raise RuntimeError("Unexpected total")
        print(source.engine, total)


if __name__ == "__main__":
    main()
