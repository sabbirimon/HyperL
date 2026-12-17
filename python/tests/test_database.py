import importlib.util
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from hyperl import NativeCpu, recipe_program
from hyperl.database import Database


class SQLiteTest(unittest.TestCase):
    engine = "SQLite"

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "space & test.db"
        if self.engine == "SQLite":
            db = sqlite3.connect(self.path)
        else:
            import duckdb
            db = duckdb.connect(str(self.path))
        try:
            db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY, x DOUBLE, y DOUBLE, label VARCHAR)")
            db.execute("INSERT INTO samples VALUES (1,2,3,'first'), (2,4,5,'second'), (3,6,7,'third')")
            db.execute("CREATE VIEW v AS SELECT * FROM samples")
            db.execute("CREATE TABLE unkeyed(value VARCHAR)")
            db.commit()
        finally:
            db.close()
        self.source = Database(self.path)

    def test_batches(self):
        self.assertEqual(self.source.engine, self.engine)
        pages = list(self.source.batches('samples', {'x': 'x', 'y': 'y'}, batch_size=2))
        self.assertEqual([list(p['x']) for p in pages], [[2,4],[6]])
        page = next(self.source.batches('samples', {'x':'y'}, offset=1, limit=1))
        self.assertEqual(list(page['x']), [5])
        for table, col in [('v','x'), ('samples','x; DROP TABLE samples'), ('samples','label')]:
            with self.assertRaises(ValueError):
                next(self.source.batches(table, {'x':col}))
        with self.assertRaises(InterruptedError):
            next(self.source.batches('samples', {'x':'x'}, cancelled=lambda:True))

    @unittest.skipUnless(os.environ.get('HYPERL_TEST_CPU'), 'set HYPERL_TEST_CPU to the reviewed library')
    def test_cpu(self):
        backend = NativeCpu(os.environ['HYPERL_TEST_CPU'])
        result = []
        for x in self.source.batches('samples', {'x':'x','y':'y'}, batch_size=2):
            result.extend(backend.execute(recipe_program('add'), x))
        self.assertEqual(result, [5,9,13])

    def test_confirm_and_rollback(self):
        db = self.source
        def cancel(review):
            self.assertEqual(review['before']['x'], 2)
            self.assertEqual(review['after']['x'], 20)
            return False
        self.assertFalse(db.change('samples','edit',1,{'x':20}, confirm=cancel))
        def update_during_review(review):
            db.change('samples','edit',1,{'x':11},confirm=lambda _:True)
            return True
        with self.assertRaisesRegex(ValueError, "changed"):
            db.change('samples','edit',1,{'x':20},confirm=update_during_review)
        with self.assertRaises(ValueError):
            db.change('samples','edit',1,{'id':8},confirm=lambda _:True)
        with self.assertRaises(ValueError):
            db.change('unkeyed','delete',1,confirm=lambda _:True)
        db.change('samples','insert',4,{'x':10,'y':1,'label':'added'},confirm=lambda _:True)
        db.change('samples','delete',2,confirm=lambda _:True)
        result = next(db.batches('samples', {'v':'x'}))
        self.assertEqual(sorted(result['v']), [6,10,11])
        db.change('samples','edit',1,{'x':None},confirm=lambda _:True)
        with self.assertRaises(ValueError):
            list(db.batches('samples', {'v':'x'}))


@unittest.skipUnless(importlib.util.find_spec('duckdb'), 'install the optional DuckDB package')
class DuckDBTest(SQLiteTest):
    engine = 'DuckDB'


class ConflictTest(unittest.TestCase):
    def test_never_replace_an_unreviewed_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unique.db"
            db = sqlite3.connect(path)
            try:
                db.executescript("CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT UNIQUE ON CONFLICT REPLACE);"
                                 "INSERT INTO items VALUES(1, 'a'),(2, 'b');")
                source = Database(path)
                for operation, key in (("edit", 1), ("insert", 3)):
                    with self.assertRaises(sqlite3.IntegrityError):
                        source.change("items", operation, key, {"name": "b"}, confirm=lambda _: True)
                self.assertEqual(db.execute("SELECT * FROM items ORDER BY id").fetchall(), [(1, "a"), (2, "b")])
            finally:
                db.close()
