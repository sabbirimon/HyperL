# SQLite and DuckDB with HyperL

The Python adapter opens an existing, trusted, unencrypted regular file that you choose. Keep the database on local storage. Use SQLite for small records and frequent interactive updates. Use DuckDB for scans and analytical transformations. A database can exceed RAM, but query state, conversions and individual values still require memory. There is no automatic conversion, replication or background indexing.

## Read a bounded sample

Follow [the build instructions](PROGRAMMING_AND_DIAGNOSTICS.md) first. SQLite uses the Python standard library and requires SQLite 3.37 or newer for table discovery. DuckDB is optional.

```sh
python -m pip install --only-binary=:all: duckdb==2.0.1
python examples/database_batches.py sqlite
python examples/database_batches.py duckdb
```

Each example creates a disposable three-row file. The result is `27.0` for both engines. No user database is opened. In your application pass a path from a trusted file picker.

```python
from contextlib import closing
from threading import Event
from hyperl.database import Database
from hyperl.vectors import Vectors

def compute(path, library, report, stop: Event):
    source = Database(path, schema="main")
    cpu = Vectors(library)
    batches = source.batches("samples", {"x":"x", "y":"y"},
                             batch_size=512, limit=10000, cancelled=stop.is_set)
    with closing(batches):
        for batch in batches:
            result = cpu.run("add", cancelled=stop.is_set, **batch)
            report(result)
```

Map the graph input on the left to a numeric column on the right. Supply 1–8 columns and 1–4,096 rows per batch. Handle each result, then let it go. `limit` caps the total rows, `offset` skips a prefix. Large offsets may still scan the prefix. Scan order is unsuitable for permanent identities. A scan can hold a transaction until iteration ends. Close the iterator before writing.

Use finite numeric data. Nulls, nonnumeric SQLite cells and values outside f32 range fail the batch. Integer and decimal conversion to f32 can lose precision. Keep keys, money and exact accounting in their original types. Cancellation is cooperative between fetches. For interactive tools put long scans in a separate supervised worker. DuckDB uses one thread, a 128 MB engine setting and no temporary spill. This setting does not cap the whole process. Files of 1 TB have not been qualified.

## Confirm one change

Open a backup or disposable copy first. Use a private review surface. Never put review data into model prompts, logs or analytics. This terminal example displays the change to the operator.

```python
import json
from hyperl.database import Database

def review(change):
    print(json.dumps(change, indent=2, ensure_ascii=True))
    return input("Type APPLY to commit this single change > ") == "APPLY"

def edit_sample(path):
    source = Database(path)
    return source.change("samples", "edit", 1, {"x": 20}, confirm=review)
```

For an insert, supply the new primary key separately and all other columns in the field dictionary. For a delete use `source.change("samples", "delete", 1, confirm=review)`. Only the boolean `True` authorizes a write. Implement the callback in trusted application code and never let a model provide it. The adapter releases the read transaction for review, reopens the file, checks its identity, supported metadata and selected row again, verifies one affected row and compares stored values before commit. If values changed, review from scratch. Do not retry a write automatically after a crash. First read back its key.

Writes require one primary key and a simple scalar table with up to 40 columns. Supported types include INTEGER, BIGINT, SMALLINT, INT, DOUBLE, REAL, TEXT and VARCHAR. Keep the review under 3,000 serialized characters and individual strings under 1,001 characters. Keys use text or integer values. Key changes, foreign keys, SQLite triggers, DuckDB defaults and views are excluded. SQLite writes override schema conflict policies with `OR ABORT` so a uniqueness collision cannot silently remove another row. This API does not expose arbitrary SQL.

## Application integration and next steps

| Stage | Behavior | Acceptance check |
| --- | --- | --- |
| Current | SDK numeric batches and reviewed single-row changes. Desktop integrations can use separate adapters. | SQLite and DuckDB fixtures, rejection of stale reviews, cancellation and unique conflicts. |
| Next | Schema browser, exact type labels, key-based paging, query cancellation and a per-file writer queue. | Two windows editing the same key must show a conflict or lock. Closing a view frees the read transaction. |
| Recovery | Consistent snapshots using engine-supported backup or a closed file, integrity checks, space estimates and opt-in encrypted backup. | Restore to a new path and compare record counts and sampled hashes. Never copy a live SQLite main file alone while its WAL is active. |
| Large analytics | Key ranges, partitioned Parquet export, staged result tables and resumable imports with checksums. | Kill during a chunk, resume without duplicates and measure peak RAM, disk and time on increasingly large fixtures. |
| Cross-app use | Version the operations and review payload. Keep user data in place. Use redacted, read-only diagnostics by default. | Verify that separate apps cannot silently inherit a write approval or unlock private records. |

There is no cross-engine atomic commit or automatic cloud synchronization. Keep the original file until a separately verified copy can be restored.
