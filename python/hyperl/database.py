# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Local, explicit SQLite/DuckDB data sources for HyperL. No auto-connect or raw SQL."""
from contextlib import contextmanager
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sqlite3

from .contract import IDENTIFIER_PATTERN, MAX_INPUTS
from .native import f32


def _quote(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 256 or '\0' in name:
        raise ValueError("Invalid identifier")
    return '"' + name.replace('"', '""') + '"'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identify(path):
    _require(path.is_file() and not path.is_symlink(), "Choose an existing regular file")
    with path.open("rb") as f:
        header = f.read(16)
    if header == b"SQLite format 3\0":
        return "SQLite"
    if header[8:12] == b"DUCK":
        return "DuckDB"
    raise ValueError("Expected SQLite or DuckDB")


class Database:
    """A user-selected local file, opened only for the duration of each operation."""
    def __init__(self, path, *, schema="main"):
        self.path = Path(path).absolute()
        self.engine = _identify(self.path)
        self.schema = schema
        self._duck = self.engine == "DuckDB"
        _quote(schema)
        _require(self._duck or schema == "main", "SQLite only supports main")

    @contextmanager
    def _open(self, write=False):
        _require(_identify(self.path) == self.engine, "Database format changed")
        if self._duck:
            try:
                import duckdb
            except ImportError as exc:
                raise ImportError("Install the duckdb optional dependency for HyperL") from exc
            db = duckdb.connect(str(self.path), read_only=not write, config={
                "enable_external_access": "false", "autoinstall_known_extensions": "false",
                "autoload_known_extensions": "false", "threads": "1",
                "memory_limit": "128MB", "max_temp_directory_size": "0B"})
        else:
            uri = self.path.as_uri() + ("?mode=rw" if write else "?mode=ro")
            db = sqlite3.connect(uri, uri=True, timeout=2, isolation_level=None)
        try:
            if self._duck:
                db.execute("SET lock_configuration=true")
            else:
                db.executescript("PRAGMA trusted_schema=OFF; PRAGMA cache_size=-2048; PRAGMA foreign_keys=ON;")
                if not write:
                    db.execute("PRAGMA query_only=ON")
                if hasattr(db, "setlimit"):
                    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1024 * 1024)
            db.execute("BEGIN IMMEDIATE" if write and not self._duck else "BEGIN")
            yield db
            if write:
                db.execute("COMMIT")
        finally:
            db.close()  # Rolls back on any error, including a stale review.

    def _metadata(self, db, table):
        ref = _quote(self.schema) + "." + _quote(table)
        if self._duck:
            args = [self.schema, table]
            exists = db.execute("SELECT 1 FROM duckdb_tables() WHERE database_name=current_database() "
                                "AND NOT internal AND NOT temporary AND schema_name=? AND table_name=?", args)
            _require(exists.fetchone(), "Select a base table")
            rows = db.execute("SELECT column_name, data_type FROM duckdb_columns() WHERE "
                              "database_name=current_database() AND schema_name=? AND table_name=? "
                              "ORDER BY column_index LIMIT 513", args).fetchall()
        else:
            exists = db.execute("SELECT 1 FROM pragma_table_list WHERE schema='main' "
                                "AND type='table' AND name=? AND name NOT LIKE 'sqlite_%'", [table])
            _require(exists.fetchone(), "Select a base table")
            rows = db.execute("SELECT name, type FROM pragma_table_xinfo(?, 'main') WHERE hidden=0 "
                              "LIMIT 513", [table]).fetchall()
        _require(0 < len(rows) <= 512, "Unsupported column count")
        return ref, {k: v.upper() for k, v in rows}

    def batches(self, table, columns, *, batch_size=1024, limit=None, offset=0, cancelled=None):
        """Map HyperL input names to columns, streaming finite f32 batches in scan order."""
        _require(type(batch_size) is int and 1 <= batch_size <= 4096, "Use 1..4096 rows per batch")
        _require(type(offset) is int and 0 <= offset < 2**63, "Invalid offset")
        _require(limit is None or (type(limit) is int and 1 <= limit < 2**63), "Invalid limit")
        _require(isinstance(columns, dict) and 1 <= len(columns) <= MAX_INPUTS and
                 all(re.fullmatch(IDENTIFIER_PATTERN, k) for k in columns), "Invalid input mapping")
        mapping = tuple(columns.items())
        with self._open() as db:
            ref, types = self._metadata(db, table)
            fields = []
            for _, col in mapping:
                _require(col in types and re.fullmatch(
                    r"(?:U?(?:TINY|SMALL|BIG|HUGE)?INT(?:EGER)?|REAL|DOUBLE|FLOAT|NUMERIC|DECIMAL)(?:\([0-9, ]+\))?",
                    types[col]), "Choose numeric columns")
                c = _quote(col)
                # SQLite permits arbitrary storage classes even in a numeric column.
                fields.append(c if self._duck else
                              f"CASE WHEN typeof({c}) IN ('integer','real') THEN {c} END")
            if cancelled and cancelled():
                raise InterruptedError("Cancelled")
            query = "SELECT " + ",".join(fields) + " FROM " + ref
            if limit is not None:
                query += f" LIMIT {limit}"
            elif offset and not self._duck:
                query += " LIMIT -1"
            if offset:
                query += f" OFFSET {offset}"
            cursor = db.execute(query)
            while True:
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled")
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                if any(not isinstance(v, (int, float, Decimal)) for row in rows for v in row):
                    raise ValueError("Null or nonnumeric input")
                yield {key: f32([row[i] for row in rows]) for i, (key, _) in enumerate(mapping)}

    def _key(self, db, table, types):
        simple = "Use a simple scalar table with one primary key and no triggers or foreign keys"
        _require(len(types) <= 40 and all(t in ("INT", "INTEGER", "SMALLINT", "BIGINT", "DOUBLE",
                "REAL", "VARCHAR", "TEXT") for t in types.values()), simple)
        if self._duck:
            keys = db.execute("SELECT unnest(constraint_column_names) FROM duckdb_constraints() "
                              "WHERE database_name=current_database() AND schema_name=? AND table_name=? "
                              "AND constraint_type='PRIMARY KEY'", [self.schema, table]).fetchall()
            _require(not db.execute("SELECT 1 FROM duckdb_constraints() WHERE constraint_type='FOREIGN KEY' "
                                    "AND (table_name=? OR referenced_table=?) LIMIT 1", [table, table]).fetchone(), simple)
            _require(not db.execute("SELECT 1 FROM duckdb_columns() WHERE schema_name=? AND table_name=? "
                                    "AND column_default IS NOT NULL LIMIT 1", [self.schema, table]).fetchone(), simple)
        else:
            meta = db.execute("SELECT name, pk, hidden FROM pragma_table_xinfo(?, 'main')", [table]).fetchall()
            keys = [row for row in meta if row[1]]
            _require(not any(row[2] for row in meta), simple)
            _require(not db.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=?",
                                    [table]).fetchone(), simple)
            _require(not db.execute("SELECT 1 FROM sqlite_schema s, pragma_foreign_key_list(s.name) f "
                                    "WHERE s.type='table' AND (s.name=? OR f.[table]=? COLLATE NOCASE) LIMIT 1",
                                    [table, table]).fetchone(), simple)
        _require(len(keys) == 1, simple)
        return keys[0][0]

    def change(self, table, operation, key, values=None, *, confirm):
        """Call confirm(review) outside the transaction. Only an explicit True permits a commit."""
        _require(operation in ("insert", "edit", "delete") and callable(confirm), "Review required")
        _require(type(key) in (str, int) and (values is None or type(values) is dict), "Invalid key or fields")
        fields = dict(values or {})
        def review(db):
            ref, types = self._metadata(db, table)
            pk = self._key(db, table, types)
            _require(fields.keys() <= types.keys() - {pk}, "Unknown column or key change")
            _require((operation == "insert" and len(fields) == len(types)-1) or
                     (operation == "edit" and fields) or (operation == "delete" and not fields),
                     "Wrong fields for operation")
            where = " WHERE " + _quote(pk) + "=?"
            # Bound text before passing it to Python, including oversized DuckDB values.
            projections = [f"substr({ _quote(k) }, 1, 1001)" if self._duck and t == "VARCHAR"
                           else _quote(k) for k, t in types.items()]
            def select():
                row = db.execute("SELECT " + ",".join(projections) + " FROM " + ref +
                                 where + " LIMIT 1", [key]).fetchone()
                return None if row is None else dict(zip(types, row))
            before = select()
            _require((before is None) == (operation == "insert"), "Missing row or duplicate key")
            after = None if operation == "delete" else {**(before or {pk:key}), **fields}
            for k, v in [(pk, key), *(before or {}).items(), *(after or {}).items()]:
                if v is None:
                    continue
                if types[k] in ("TEXT", "VARCHAR"):
                    valid = type(v) is str and len(v) <= 1000 and "\0" not in v
                elif "INT" in types[k]:
                    valid = type(v) is int and abs(v) < 2**53
                else:
                    valid = type(v) in (float, int) and math.isfinite(v) and abs(v) < 2**53
                _require(valid, "Unsupported value or type")
            stat = self.path.stat()
            details = dict(database=str(self.path), engine=self.engine, schema=self.schema,
                           table=table, operation=operation, primary_key=pk, key=key, before=before, after=after)
            _require(len(json.dumps(details)) <= 3000, "Review too large")
            return (stat.st_dev, stat.st_ino, types, details), ref, where, select
        with self._open() as db:
            original = review(db)[0]
        if confirm(json.loads(json.dumps(original[-1]))) is not True:
            return False
        with self._open(write=True) as db:
            current, ref, where, select = review(db)
            _require(current == original, "Row or schema changed. Review again.")
            after = current[-1]["after"]
            if operation == "insert":
                sql = ("INSERT INTO " if self._duck else "INSERT OR ABORT INTO ") + ref + " (" + ",".join(map(_quote, after)) + ") VALUES (" + ",".join("?" for _ in after) + ")"
                args = list(after.values())
            elif operation == "edit":
                sql = ("UPDATE " if self._duck else "UPDATE OR ABORT ") + ref + " SET " + ",".join(_quote(k) + "=?" for k in fields) + where
                args = [*fields.values(), key]
            else:
                sql, args = "DELETE FROM " + ref + where, [key]
            _require(db.execute(sql + " RETURNING 1", args).fetchall() == [(1,)] and select() == after,
                     "Unexpected database result. Change rolled back.")
        return True
