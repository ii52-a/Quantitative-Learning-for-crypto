"""Reverse indexes and immutable named factor releases in the mapping store."""

import json
import sqlite3
from hashlib import sha256

from quantlab.domain.mapping import expression_spec, merkle
from quantlab.domain.search import digest

from .mapping import MappingStore, binary
from .mapping_schema import read_strategy, read_tree, store_tree


class Registry(MappingStore):
    def register(self, definition):
        expr = expression_spec(definition.expression)
        self.prepare()
        with self.session() as db, db:
            db.execute("BEGIN IMMEDIATE")
            root = store_tree(db, expr)
            args = (definition.name, definition.version)
            existing = db.execute(
                "SELECT root_id FROM factor_versions WHERE name=? AND version=?", args
            ).fetchone()
            if existing and existing[0] != root:
                raise ValueError("Factor version is immutable; choose a new version")
            if not existing:
                db.execute(
                    "INSERT INTO factor_versions VALUES(?,?,?,?)",
                    (*args, root, definition.expression.history()),
                )
        return {**self.factor(*args), "created": not existing}

    def factors(self, limit, offset):
        if not self.path.exists():
            return []
        with self.read() as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute(
                    """
                SELECT name,version,lower(hex(hash)) factor_id,history
                FROM factor_versions v JOIN factor_nodes n ON n.id=v.root_id
                ORDER BY name,version DESC LIMIT ? OFFSET ?""",
                    (limit, offset),
                )
            ]

    def factor(self, name, version):
        with self.read() as db:
            row = db.execute(
                "SELECT root_id,history FROM factor_versions WHERE name=? AND version=?",
                (name, version),
            ).fetchone()
            if not row:
                raise LookupError(f"Unknown factor {name} version {version}")
            expr = read_tree(db, row[0])
            root, _ = merkle(expr)
            return dict(name=name, version=version, factor_id=root, history=row[1], expression=expr)

    def identity_status(self, strategy_id, family):
        if not self.path.exists():
            return dict(known=False, family_size=0)
        with self.read() as db:
            known = db.execute(
                "SELECT 1 FROM strategies WHERE hash=?", (binary(strategy_id),)
            ).fetchone()
            size = db.execute(
                "SELECT count(*) FROM strategies WHERE family=?", (binary(family),)
            ).fetchone()[0]
            return dict(known=bool(known), family_size=size)

    def strategy(self, key):
        with self.read() as db:
            binary(key)
            try:
                return read_strategy(db, key)
            except LookupError:
                # F01 stored aliases by evaluation ID only. Recover the exact
                # original rule tree for old strategy IDs without rewriting v2.
                for old_hash, rules in db.execute(
                    "SELECT old_hash,rules FROM aliases WHERE rules IS NOT NULL"
                ):
                    if digest(json.loads(rules)) == key:
                        return self.lookup(old_hash.hex())
                raise

    def members(self, family, limit, offset):
        with self.read() as db:
            rows = db.execute(
                """
                SELECT hash,(SELECT count(*) FROM evaluations WHERE strategy_id=s.id)
                FROM strategies s WHERE family=? ORDER BY id LIMIT ? OFFSET ?""",
                (binary(family), limit, offset),
            )
            return [dict(**read_strategy(db, key.hex()), evaluations=n) for key, n in rows]

    def strategies_using(self, indicator, instance, limit, offset):
        if (indicator is None) == (instance is None):
            raise ValueError("Provide --indicator or --instance")
        field = "i.hash" if instance else "i.kind"
        with self.read() as db:
            rows = db.execute(
                f"""
                SELECT DISTINCT s.hash,s.family FROM indicators i
                JOIN strategy_indicators si ON si.indicator_id=i.id
                JOIN strategies s ON s.id=si.strategy_id WHERE {field}=?
                ORDER BY s.hash LIMIT ? OFFSET ?""",
                (binary(instance) if instance else indicator, limit, offset),
            )
            return [dict(strategy_id=k.hex(), family_id=f.hex()) for k, f in rows]

    def signals(self, evaluation, limit):
        def checked(bits, checksum):
            if sha256(bits).digest() != checksum:
                raise ValueError("Damaged signal signature")
            return int.from_bytes(bits)

        with self.read() as db:
            base = db.execute(
                """
                SELECT e.window_id,e.execution_id,e.id,s.bits,s.checksum FROM evaluations e
                JOIN signals s ON e.id=s.evaluation_id WHERE e.hash=?""",
                (binary(evaluation),),
            ).fetchone()
            if base is None:
                raise LookupError("No development signals for this evaluation")
            window, execution, eid, bits, checksum = base
            yield evaluation, None, checked(bits, checksum)
            for key, sid, other, check in db.execute(
                """
                SELECT e.hash,t.hash,s.bits,s.checksum FROM evaluations e
                JOIN signals s ON s.evaluation_id=e.id JOIN strategies t ON t.id=e.strategy_id
                WHERE e.window_id=? AND e.execution_id=? AND e.id<>?
                ORDER BY e.strategy_id LIMIT ?""",
                (window, execution, eid, limit),
            ):
                yield key.hex(), sid.hex(), checked(other, check)
