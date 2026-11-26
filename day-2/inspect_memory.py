"""
Memory Inspector - View what your CrewAI agent has stored
==========================================================

Updated for CrewAI v1.15+ unified memory storage format.
"""

import shutil
import sqlite3
import sys
from pathlib import Path


def get_storage_dir() -> Path:
    """Resolve the CrewAI storage directory without deprecation warnings."""
    try:
        from crewai_core.paths import db_storage_path
        return Path(db_storage_path())
    except ImportError:
        try:
            from crewai.utilities.paths import db_storage_path
            return Path(db_storage_path())
        except Exception:
            return Path("db")


def inspect_sqlite_db(db_path: Path):
    """Print summary of tables and row counts inside a SQLite database."""
    size_kb = db_path.stat().st_size / 1024
    print(f"  File: {db_path.name} ({size_kb:.2f} KB)")
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) FROM '{table}';")
            count = cursor.fetchone()[0]
            print(f"    - Table '{table}': {count} record(s)")
            if count > 0:
                cursor.execute(f"SELECT * FROM '{table}' LIMIT 3;")
                for row in cursor.fetchall():
                    preview = str(row)[:110] + ("..." if len(str(row)) > 110 else "")
                    print(f"      * {preview}")
        conn.close()
    except Exception as e:
        print(f"    - Could not read tables: {e}")


def inspect_memory():
    """Display contents of CrewAI v1.15+ memory storage."""
    memory_dir = get_storage_dir()

    if not memory_dir.exists():
        print("\nNo memory storage found yet.")
        print("Run main.py and have a conversation first!\n")
        return

    print("\n" + "=" * 70)
    print("CrewAI Memory Storage Inspector (v1.15+ Format)")
    print("=" * 70 + "\n")
    print(f"Storage Location: {memory_dir}\n")

    # 1. Scan all SQLite databases (Unified Memory, Long-Term Memory, Task Outputs)
    db_files = sorted(memory_dir.rglob("*.db")) + sorted(memory_dir.rglob("*.sqlite*"))
    print("SQLite Databases:")
    if db_files:
        for db_file in db_files:
            inspect_sqlite_db(db_file)
    else:
        print("  No SQLite databases found yet.")

    # 2. Scan vector/Qdrant storage directories & files
    subdirs = [d for d in memory_dir.iterdir() if d.is_dir()]
    print("\nVector & Sub-Storage Directories:")
    if subdirs:
        for subdir in sorted(subdirs):
            files = [f for f in subdir.rglob("*") if f.is_file()]
            total_kb = sum(f.stat().st_size for f in files) / 1024
            print(f"  Directory: {subdir.name}/ ({len(files)} files, {total_kb:.2f} KB)")
    else:
        print("  No vector subdirectories created yet.")

    # 3. Check if unified memory has actually been populated
    has_memory = any(
        f.name not in ("latest_kickoff_task_outputs.db",)
        for f in memory_dir.rglob("*")
        if f.is_file()
    )

    print("\n" + "=" * 70)
    if has_memory:
        print("Status: ACTIVE — Unified memory storage detected!")
    else:
        print("Status: EMPTY — Only task output logs exist so far.")
        print("Make sure main.py completes a full run without errors.")
    print("=" * 70 + "\n")


def clear_memory():
    """Clear all stored memory (use with caution!)."""
    memory_dir = get_storage_dir()

    if not memory_dir.exists():
        print("\nNo memory to clear.\n")
        return

    response = input(f"\nAre you sure you want to clear all memory in {memory_dir}? (yes/no): ")

    if response.lower() == "yes":
        shutil.rmtree(memory_dir)
        print("\nMemory cleared! Agent will start fresh next time.\n")
    else:
        print("\nCancelled.\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "clear":
        clear_memory()
    else:
        inspect_memory()
        print("Tip: Run 'python inspect_memory.py clear' to reset all memory\n")
