"""Transactionally store detections and their two images on this computer."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import sqlite3

from image_io import Result, encode_image

METADATA = "id, detected_at, source, filename, verdict, score, threshold, elapsed_ms, run_id, model"

def metric_text(value, digits=6, missing="—"):
    return missing if value is None else format(value, f".{digits}g")


class History:
    def __init__(self, target: Path):
        self.path = target
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            schema = """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    verdict TEXT NOT NULL CHECK (verdict IN ('OK', 'NG')),
                    score REAL,
                    threshold REAL,
                    elapsed_ms REAL NOT NULL,
                    run_id TEXT NOT NULL,
                    image BLOB NOT NULL,
                    heatmap BLOB NOT NULL,
                    model TEXT NOT NULL DEFAULT ''
                )
            """
            db.execute(schema)
            columns = {row["name"]: row for row in db.execute("PRAGMA table_info(detections)")}
            if "model" not in columns:
                db.execute("ALTER TABLE detections ADD COLUMN model TEXT NOT NULL DEFAULT ''")
            if columns["score"]["notnull"] or columns["threshold"]["notnull"]:
                # SQLite changes nullability by copying the table in one transaction.
                db.execute("ALTER TABLE detections RENAME TO detections_v1")
                db.execute(schema)
                fields = METADATA + ", image, heatmap"
                db.execute(f"INSERT INTO detections ({fields}) SELECT {fields} FROM detections_v1")
                db.execute("DROP TABLE detections_v1")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, source, name, image, result: Result, run_id: str, model: str):
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        original = encode_image(image)
        heat = encode_image(result.heatmap) if result.heatmap is not None else b""
        with self._connect() as db:
            cursor = db.execute(
                """INSERT INTO detections (
                        detected_at, source, filename, verdict, score, threshold,
                        elapsed_ms, run_id, image, heatmap, model
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (timestamp, source, name, result.verdict, result.score, result.threshold,
                 result.elapsed_ms, run_id, original, heat, model),
            )
            return cursor.lastrowid, timestamp

    def listing(self, verdict: str = "", limit: int | None = None):
        filters, args = (" WHERE verdict = ?", [verdict]) if verdict else ("", [])
        count_filters = filters
        count_args = list(args)
        sql = f"SELECT {METADATA} FROM detections{filters} ORDER BY id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        with self._connect() as db:
            db.execute("BEGIN")
            rows = db.execute(sql, args).fetchall()
            total = db.execute(f"SELECT COUNT(*) FROM detections{count_filters}", count_args).fetchone()[0]
        return rows, total

    def detail(self, record_id: int):
        with self._connect() as db:
            return db.execute(
                f"SELECT {METADATA}, image, heatmap FROM detections WHERE id = ?", (record_id,)
            ).fetchone()

    def batch(self, run_id: str):
        with self._connect() as db:
            return db.execute(
                "SELECT id, verdict FROM detections WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()

    def export(self, path: Path, verdict: str = "") -> int:
        rows, _ = self.listing(verdict)
        def csv_text(value):
            if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
                return "'" + value
            return value

        with NamedTemporaryFile(
            dir=path.parent, suffix=".csv", mode="w", encoding="utf-8-sig", newline="", delete=False,
        ) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["编号", "检测时间", "输入来源", "图像名称", "判定", "异常分数",
                                 "阈值", "推理耗时（ms）", "批次编号", "模型版本"])
                for row in reversed(rows):
                    writer.writerow([
                        row["id"], row["detected_at"], row["source"], csv_text(row["filename"]),
                        row["verdict"], metric_text(row["score"], 9, ""), metric_text(row["threshold"], 9, ""),
                        f'{row["elapsed_ms"]:.1f}', row["run_id"], csv_text(row["model"]),
                    ])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return len(rows)
