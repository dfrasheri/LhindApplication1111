"""Point the MLflow store at this folder after copying or unzipping the project elsewhere.

MLflow records absolute artifact paths (file:///.../mlruns/...) in mlflow.db. After the project is
moved, run metrics and parameters still show, but plots and models cannot be opened. This script
rewrites every stored path so it points to the mlruns/ folder next to this file. It only changes
the part before "/mlruns", is safe to run more than once, and keeps a backup (mlflow.db.bak).

usage:  python relocate_mlflow.py
"""
import shutil
import sqlite3
from pathlib import Path
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parent
DB = ROOT / "mlflow.db"
NEW = (ROOT / "mlruns").as_uri()          # e.g. file:///D:/work/project/mlruns

COLUMNS = [("experiments", "artifact_location"), ("runs", "artifact_uri"),
           ("logged_models", "artifact_location"), ("model_versions", "storage_location"),
           ("model_versions", "source")]


def relocate(value: str) -> str:
    if not value or not value.startswith("file:"):
        return value
    path = unquote(value)
    i = path.find("/mlruns")
    if i < 0:
        return value
    rest = path[i + len("/mlruns"):]                      # e.g. /hybrid/models/m-.../artifacts
    return NEW + quote(rest)


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"no {DB.name} next to this script")
    shutil.copy2(DB, DB.with_suffix(".db.bak"))
    con = sqlite3.connect(DB)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    changed = 0
    for table, col in COLUMNS:
        if table not in tables or col not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
            continue
        for rowid, value in con.execute(f"SELECT rowid, {col} FROM {table}").fetchall():
            new = relocate(value)
            if new != value:
                con.execute(f"UPDATE {table} SET {col} = ? WHERE rowid = ?", (new, rowid))
                changed += 1
    con.commit()
    con.close()
    print(f"updated {changed} paths to {NEW} (backup: {DB.name}.bak)")


if __name__ == "__main__":
    main()
