"""Installation-local catalog and user overrides, with an atomic TOML export."""

import json
import os
import tempfile
from pathlib import Path

from .errors import AppError
from .journal import utcnow

DDL = """
CREATE TABLE IF NOT EXISTS inventory (
    identity TEXT PRIMARY KEY, entity_id TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory_override (
    identity TEXT PRIMARY KEY, label TEXT NOT NULL, area TEXT NOT NULL,
    note TEXT NOT NULL, updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS discovery_profile (
    id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL
);
"""


class Inventory:
    def __init__(self, store):
        self.store = store
        self.export_path = store.path.parent / "inventory.toml"
        with store.connect() as db:
            db.executescript(DDL)
            if "camera_power" not in {
                row[1] for row in db.execute("PRAGMA table_info(inventory_override)")
            }:
                db.execute(
                    "ALTER TABLE inventory_override ADD COLUMN camera_power "
                    "TEXT NOT NULL DEFAULT ''"
                )
        self.export_current = False
        self.export()

    def update(self, entities: list[dict], profile=None) -> None:
        rows = [
            (
                item["identity"],
                item["entity_id"],
                json.dumps(item, sort_keys=True, ensure_ascii=False),
            )
            for item in entities
        ]
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = dict(db.execute("SELECT identity, payload FROM inventory"))
            current = {identity: payload for identity, _, payload in rows}
            if previous != current:
                db.execute("DELETE FROM inventory")
                db.executemany("INSERT INTO inventory VALUES (?,?,?)", rows)
                self.export_current = False
            if profile is not None:
                db.execute(
                    """INSERT INTO discovery_profile VALUES (1, ?)
                    ON CONFLICT(id) DO UPDATE SET payload=excluded.payload
                    WHERE payload != excluded.payload""",
                    (json.dumps(profile, ensure_ascii=False),),
                )
        if not self.export_current or not self.export_path.exists():
            self.export()

    def view(self) -> dict:
        with self.store.connect() as db:
            rows = db.execute("SELECT payload FROM inventory ORDER BY entity_id").fetchall()
            overrides = [
                dict(row)
                for row in db.execute("SELECT * FROM inventory_override ORDER BY identity")
            ]
            profile = db.execute("SELECT payload FROM discovery_profile WHERE id=1").fetchone()
        entities = [json.loads(row["payload"]) for row in rows]
        return {
            "discovered": entities,
            "overrides": overrides,
            "profile": json.loads(profile["payload"]) if profile else [],
        }

    def set_override(self, identity: str, values: dict):
        if not isinstance(identity, str) or len(identity) > 150:
            raise AppError("Choose an inventory entry.")
        fields = [values.get(key, "") for key in ("label", "area", "note")]
        if any(
            not isinstance(value, str) or len(value) > limit
            for value, limit in zip(fields, (120, 80, 1000), strict=True)
        ):
            raise AppError("Use a short label, area and note.")
        with self.store.connect() as db:
            if values.get("reset") is True:
                db.execute("DELETE FROM inventory_override WHERE identity=?", (identity,))
            else:
                entry = db.execute(
                    "SELECT payload FROM inventory WHERE identity=?", (identity,)
                ).fetchone()
                if not entry:
                    raise AppError("Choose a discovered entity.", 404)
                previous = db.execute(
                    "SELECT camera_power FROM inventory_override WHERE identity=?", (identity,)
                ).fetchone()
                power = values.get("camera_power", previous[0] if previous else "")
                if not isinstance(power, str) or len(power) > 150 or power == identity:
                    raise AppError("Choose an individual camera power switch.")
                if power:
                    target = db.execute(
                        "SELECT payload FROM inventory WHERE identity=?", (power,)
                    ).fetchone()
                    source = json.loads(entry[0])
                    switch = json.loads(target[0]) if target else {}
                    if (
                        not source["entity_id"].startswith("camera.")
                        or not switch.get("entity_id", "").startswith("switch.")
                        or not switch.get("enabled")
                        or switch.get("hidden")
                    ):
                        raise AppError("Bind a discovered camera to an enabled switch.")
                db.execute(
                    """INSERT OR REPLACE INTO inventory_override
                    (identity,label,area,note,updated,camera_power) VALUES (?,?,?,?,?,?)""",
                    (identity, *[value.strip() for value in fields], utcnow(), power),
                )
        self.export_current = False
        self.export()

    def overrides(self):
        with self.store.connect() as db:
            return {
                row["identity"]: dict(row) for row in db.execute("SELECT * FROM inventory_override")
            }

    def export(self):
        snapshot = self.view()
        lines = [
            "# Generated Bratan AI inventory. Keep this file private.",
            "version = 1",
            f"discovered_count = {len(snapshot['discovered'])}",
        ]
        for table in ("discovered", "overrides"):
            for row in snapshot[table]:
                lines.extend(("", f"[[{table}]]"))
                lines.extend(
                    f"{key} = {json.dumps(value, ensure_ascii=False)}"
                    for key, value in row.items()
                    if value is not None
                )
        atomic_text(self.export_path, "\n".join(lines) + "\n")
        self.export_current = True


def atomic_text(path: Path, content: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
