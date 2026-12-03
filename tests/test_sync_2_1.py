"""Catsync 2.1 reliability & anti-resurrection regression tests (offline)."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from catsyncd.config import Config
from catsyncd.drive import DriveFileNotFound
from catsyncd.engine import SyncEngine
from catsyncd.executor import execute_plan
from catsyncd.kernel import (
    KernelEvent,
    coalesce_actions,
    plan_bound_objects,
    plan_local_events,
    plan_new_remote_ids,
    plan_remote_changes,
)
from catsyncd.models import DeleteTombstone, LocalEntry, PlanAction, RemoteEntry, SyncRecord
from catsyncd.planner import _plan_record, path_in_deleted_set, records_from_executed
from catsyncd.state import State
from catsyncd.watch import FsEvent, InotifyWatcher


class FakeSyncDrive:
    """In-memory Drive stub that can simulate eventual consistency and 404s."""

    def __init__(self) -> None:
        self.files: dict[str, dict] = {}
        self.content: dict[str, bytes] = {}
        self.changes_queue: list[list[dict]] = []
        self.trashed: list[str] = []
        self.downloads: list[str] = []
        self.uploads: list[tuple[str, str]] = []
        self.updates: list[str] = []
        self.moves: list[tuple[str, str, str]] = []
        self.not_found_ids: set[str] = set()
        self.token_counter = 100
        self.next_id = 1

    def get_root_id(self) -> str:
        return "root-id"

    def get_start_page_token(self) -> str:
        return str(self.token_counter)

    def iter_files(self):
        for item in self.files.values():
            if not item.get("trashed"):
                yield dict(item)

    def iter_children(self, folder_id: str):
        for item in self.files.values():
            if not item.get("trashed") and folder_id in (item.get("parents") or ()):
                yield dict(item)

    def get_file(self, file_id: str) -> dict:
        if file_id in self.not_found_ids or file_id not in self.files:
            raise DriveFileNotFound(f"404 {file_id}")
        return dict(self.files[file_id])

    def iter_changes(self, page_token: str):
        self.token_counter += 1
        batch = self.changes_queue.pop(0) if self.changes_queue else []
        for change in batch:
            yield change
        yield {"newStartPageToken": str(self.token_counter)}

    def trash_file(self, file_id: str) -> dict:
        self.trashed.append(file_id)
        if file_id in self.not_found_ids:
            raise DriveFileNotFound(f"404 {file_id}")
        if file_id in self.files:
            self.files[file_id]["trashed"] = True
        return {"id": file_id, "trashed": True}

    def download_to_file(self, file_id: str, dest: Path) -> str:
        self.downloads.append(file_id)
        if file_id in self.not_found_ids or file_id not in self.content:
            raise DriveFileNotFound(f"404 {file_id}")
        data = self.content[file_id]
        dest.write_bytes(data)
        return hashlib.md5(data).hexdigest()

    def upload_file(self, path: Path, name: str, parent_id: str = "root") -> dict:
        data = path.read_bytes()
        fid = f"new-{self.next_id}"
        self.next_id += 1
        md5 = hashlib.md5(data).hexdigest()
        item = {
            "id": fid,
            "name": name,
            "mimeType": "application/octet-stream",
            "parents": [parent_id],
            "trashed": False,
            "modifiedTime": "2026-12-03T10:00:00.000Z",
            "md5Checksum": md5,
            "size": str(len(data)),
        }
        self.files[fid] = item
        self.content[fid] = data
        self.uploads.append((name, parent_id))
        return dict(item)

    def update_file_content(self, file_id: str, path: Path) -> dict:
        if file_id in self.not_found_ids:
            raise DriveFileNotFound(f"404 {file_id}")
        data = path.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        self.updates.append(file_id)
        self.content[file_id] = data
        item = self.files.setdefault(file_id, {"id": file_id, "name": path.name, "mimeType": "application/octet-stream", "parents": ["root"]})
        item["md5Checksum"] = md5
        item["size"] = str(len(data))
        item["modifiedTime"] = "2026-12-03T12:00:00.000Z"
        return dict(item)

    def create_folder(self, name: str, parent_id: str = "root") -> dict:
        fid = f"dir-{self.next_id}"
        self.next_id += 1
        item = {
            "id": fid,
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
            "trashed": False,
            "modifiedTime": "2026-12-03T10:00:00.000Z",
        }
        self.files[fid] = item
        return dict(item)

    def move_file(self, file_id: str, name: str, add_parent: str, remove_parents: list[str]) -> dict:
        if file_id in self.not_found_ids:
            raise DriveFileNotFound(f"404 {file_id}")
        self.moves.append((file_id, name, add_parent))
        item = self.files.setdefault(file_id, {"id": file_id, "mimeType": "application/octet-stream"})
        item["name"] = name
        item["parents"] = [add_parent]
        item["modifiedTime"] = "2026-12-03T12:30:00.000Z"
        return dict(item)


def _cfg(tmp_path: Path) -> Config:
    root = tmp_path / "drive"
    root.mkdir(parents=True, exist_ok=True)
    return Config(
        sync_root=root,
        client_secret_path=tmp_path / "secret.json",
        token_path=tmp_path / "token.json",
        db_path=tmp_path / "state.db",
        allow_writes=True,
        allow_deletes=True,
        dry_run=False,
        ignore_patterns=("*.log", "*.tmp"),
        excluded_sync_paths=("AI/.gemini",),
    )


def _remote(
    path: str,
    rid: str,
    *,
    kind: str = "file",
    md5: str | None = "m1",
    size: int | None = 5,
    modified: str = "2026-12-01T00:00:00.000Z",
    parents: tuple[str, ...] = ("root",),
) -> RemoteEntry:
    mime = "application/vnd.google-apps.folder" if kind == "folder" else "application/octet-stream"
    return RemoteEntry(rid, path, path.rsplit("/", 1)[-1], kind, mime, parents, False, modified, md5, size, None)


def _local(path: str, *, kind: str = "file", md5: str | None = "m1", size: int | None = 5, mtime: int = 1000) -> LocalEntry:
    return LocalEntry(path, kind, size, mtime, md5, None)


def _record(path: str, rid: str, *, kind: str = "file", md5: str | None = "m1", size: int | None = 5) -> SyncRecord:
    return SyncRecord(path, rid, path, kind, md5, md5, size, size, 1000, "2026-12-01T00:00:00.000Z")


def test_local_delete_does_not_resurrect_on_eventual_consistency(tmp_path: Path) -> None:
    """After remote_trash, lagging Drive Changes must never re-download the deleted file."""
    cfg = _cfg(tmp_path)
    drive = FakeSyncDrive()
    f = cfg.sync_root / "doc.pdf"
    f.write_bytes(b"hello")
    md5 = hashlib.md5(b"hello").hexdigest()
    drive.files["rid1"] = {
        "id": "rid1", "name": "doc.pdf", "mimeType": "application/pdf",
        "parents": ["root"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
        "md5Checksum": md5, "size": "5",
    }
    drive.content["rid1"] = b"hello"

    engine = SyncEngine(cfg)
    engine.drive = drive
    engine.paired = True
    engine.changes_token = "100"
    engine.local_by_path = {"doc.pdf": _local("doc.pdf", md5=md5, size=5)}
    engine.remote_entries = [_remote("doc.pdf", "rid1", md5=md5, size=5)]
    engine.records = [_record("doc.pdf", "rid1", md5=md5, size=5)]

    # User deletes file locally
    f.unlink()
    engine._apply_events([FsEvent("deleted", "doc.pdf", is_dir=False)])

    # Tick 1: trashes remote; Changes feed returns empty (eventual consistency lag)
    engine._plan_and_apply(lambda *a, **k: None)
    assert drive.trashed == ["rid1"]
    assert not f.exists()
    assert engine.records == []
    assert all(r.id != "rid1" for r in engine.remote_entries)

    # Verify DB has zero zombie sync_records after persist
    st = State(cfg.db_path)
    try:
        assert st.get_sync_records() == []
    finally:
        st.close()

    # Tick 2: even if a stale change arrives for rid1 before trashed=true propagates,
    # tombstone blocks resurrection!
    engine.remote_entries = [_remote("doc.pdf", "rid1", md5=md5, size=5)]
    engine.changed_remote_ids = {"rid1"}
    engine._plan_and_apply(lambda *a, **k: None)
    assert not f.exists()
    assert drive.downloads == []


def test_folder_delete_does_not_redownload_children(tmp_path: Path) -> None:
    """Deleting a folder locally must trash the folder and never re-download its children."""
    cfg = _cfg(tmp_path)
    drive = FakeSyncDrive()
    folder = cfg.sync_root / "Proj"
    folder.mkdir()
    child = folder / "a.pdf"
    child.write_bytes(b"pdfdata")
    md5 = hashlib.md5(b"pdfdata").hexdigest()
    drive.files["dir1"] = {
        "id": "dir1", "name": "Proj", "mimeType": "application/vnd.google-apps.folder",
        "parents": ["root"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
    }
    drive.files["c1"] = {
        "id": "c1", "name": "a.pdf", "mimeType": "application/pdf",
        "parents": ["dir1"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
        "md5Checksum": md5, "size": "7",
    }
    drive.content["c1"] = b"pdfdata"

    engine = SyncEngine(cfg)
    engine.drive = drive
    engine.paired = True
    engine.changes_token = "100"
    engine.local_by_path = {
        "Proj": _local("Proj", kind="folder", md5=None, size=None),
        "Proj/a.pdf": _local("Proj/a.pdf", md5=md5, size=7),
    }
    engine.remote_entries = [
        _remote("Proj", "dir1", kind="folder", md5=None, size=None),
        _remote("Proj/a.pdf", "c1", md5=md5, size=7, parents=("dir1",)),
    ]
    engine.records = [
        _record("Proj", "dir1", kind="folder", md5=None, size=None),
        _record("Proj/a.pdf", "c1", md5=md5, size=7),
    ]

    # User moves folder to GUI Trash -> single deleted event for folder only
    child.unlink()
    folder.rmdir()
    engine._apply_events([FsEvent("deleted", "Proj", is_dir=True)])

    engine._plan_and_apply(lambda *a, **k: None)
    assert "dir1" in drive.trashed
    assert drive.downloads == []
    assert not folder.exists()
    assert not child.exists()
    assert engine.records == []
    assert engine.remote_entries == []


def test_duplicate_remote_ids_all_trashed_on_single_delete() -> None:
    """Deleting a path with 2 Drive IDs must trash BOTH in one pass (no double delete)."""
    rec1 = _record("dup.txt", "id-A")
    rec2 = _record("dup.txt", "id-B")
    rem1 = _remote("dup.txt", "id-A")
    rem2 = _remote("dup.txt", "id-B")
    rem3 = _remote("dup.txt", "id-C-unbound")

    actions = plan_local_events(
        [KernelEvent("deleted", "dup.txt")],
        {},
        [rem1, rem2, rem3],
        [rec1, rec2],
    )
    trashed = {a.remote_id for a in actions if a.action == "remote_trash"}
    assert trashed == {"id-A", "id-B", "id-C-unbound"}


def test_remote_folder_delete_guarded_against_surviving_local_children() -> None:
    """plan_remote_changes must never wipe a local folder that has surviving/uploading files."""
    folder_local = _local("Downloads/Finance", kind="folder", md5=None, size=None)
    pdf_local = _local("Downloads/Finance/statement.pdf", md5="m9", size=100)
    local_by_path = {
        "Downloads/Finance": folder_local,
        "Downloads/Finance/statement.pdf": pdf_local,
    }
    records = [_record("Downloads/Finance", "fin-dir", kind="folder", md5=None, size=None)]

    remote_actions = plan_remote_changes(
        removed_ids={"fin-dir"},
        changed_ids=set(),
        remote_entries=[],
        local_by_path=local_by_path,
        records=records,
    )
    local_actions = [PlanAction("upload_create", "Downloads/Finance/statement.pdf", "inotify create", local=pdf_local)]
    merged = coalesce_actions(remote_actions, local_actions, records=records, local_by_path=local_by_path)

    assert not any(a.action == "local_delete" and a.path == "Downloads/Finance" for a in merged)
    assert any(a.action == "index_remove" and a.path == "Downloads/Finance" for a in merged)
    assert any(a.action == "upload_create" and a.path == "Downloads/Finance/statement.pdf" for a in merged)


def test_folder_move_rewrites_descendant_records_and_suppresses_redownload(tmp_path: Path) -> None:
    """Moving a bound folder locally must rewrite child records and not re-download at old path."""
    cfg = _cfg(tmp_path)
    drive = FakeSyncDrive()
    dst_parent = cfg.sync_root / "Archive"
    dst_parent.mkdir()
    moved_dir = dst_parent / "Sub"
    moved_dir.mkdir()
    moved_file = moved_dir / "item.pdf"
    moved_file.write_bytes(b"content")
    md5 = hashlib.md5(b"content").hexdigest()

    drive.files["arch-id"] = {
        "id": "arch-id", "name": "Archive", "mimeType": "application/vnd.google-apps.folder",
        "parents": ["root"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
    }
    drive.files["sub-id"] = {
        "id": "sub-id", "name": "Sub", "mimeType": "application/vnd.google-apps.folder",
        "parents": ["root"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
    }
    drive.files["item-id"] = {
        "id": "item-id", "name": "item.pdf", "mimeType": "application/pdf",
        "parents": ["sub-id"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
        "md5Checksum": md5, "size": "7",
    }
    drive.content["item-id"] = b"content"

    engine = SyncEngine(cfg)
    engine.drive = drive
    engine.paired = True
    engine.changes_token = "100"
    engine.local_by_path = {
        "Archive": _local("Archive", kind="folder", md5=None, size=None),
        "Sub": _local("Sub", kind="folder", md5=None, size=None),
        "Sub/item.pdf": _local("Sub/item.pdf", md5=md5, size=7),
    }
    engine.remote_entries = [
        _remote("Archive", "arch-id", kind="folder", md5=None, size=None),
        _remote("Sub", "sub-id", kind="folder", md5=None, size=None),
        _remote("Sub/item.pdf", "item-id", md5=md5, size=7, parents=("sub-id",)),
    ]
    engine.records = [
        _record("Archive", "arch-id", kind="folder", md5=None, size=None),
        _record("Sub", "sub-id", kind="folder", md5=None, size=None),
        _record("Sub/item.pdf", "item-id", md5=md5, size=7),
    ]

    engine._apply_events([FsEvent("moved", "Archive/Sub", src_path="Sub", is_dir=True)])
    engine._plan_and_apply(lambda *a, **k: None)

    assert drive.downloads == []
    assert not (cfg.sync_root / "Sub").exists()
    rec_by_id = {r.remote_id: r for r in engine.records}
    assert rec_by_id["sub-id"].local_path == "Archive/Sub"
    assert rec_by_id["item-id"].local_path == "Archive/Sub/item.pdf"
    assert rec_by_id["item-id"].remote_path == "Archive/Sub/item.pdf"


def test_upload_update_prevents_download_ping_pong(tmp_path: Path) -> None:
    """upload_update must store Drive's new md5/modifiedTime and never trigger download_update."""
    cfg = _cfg(tmp_path)
    drive = FakeSyncDrive()
    f = cfg.sync_root / "note.txt"
    f.write_bytes(b"v2-content")
    v2_md5 = hashlib.md5(b"v2-content").hexdigest()
    drive.files["rid1"] = {
        "id": "rid1", "name": "note.txt", "mimeType": "text/plain",
        "parents": ["root"], "trashed": False, "modifiedTime": "2026-12-01T00:00:00.000Z",
        "md5Checksum": "old-md5", "size": "2",
    }

    engine = SyncEngine(cfg)
    engine.drive = drive
    engine.paired = True
    engine.changes_token = "100"
    engine.local_by_path = {"note.txt": _local("note.txt", md5=v2_md5, size=10)}
    engine.remote_entries = [_remote("note.txt", "rid1", md5="old-md5", size=2)]
    engine.records = [_record("note.txt", "rid1", md5="old-md5", size=2)]

    engine._plan_and_apply(lambda *a, **k: None)
    assert drive.updates == ["rid1"]
    rec = {r.remote_id: r for r in engine.records}["rid1"]
    assert rec.remote_md5 == v2_md5
    assert rec.remote_modified_time == "2026-12-03T12:00:00.000Z"

    # Even if a stale record had old remote_md5 while local/remote MD5 already match,
    # _plan_record emits index_update rather than download_update.
    stale = _record("note.txt", "rid1", md5="old-md5", size=2)
    same_local = _local("note.txt", md5=v2_md5, size=10)
    same_remote = _remote("note.txt", "rid1", md5=v2_md5, size=10, modified="2026-12-03T12:00:00.000Z")
    acts = _plan_record(stale, same_local, same_remote)
    assert [a.action for a in acts] == ["index_update"]


def test_download_404_cleans_up_dead_remote_instead_of_looping(tmp_path: Path) -> None:
    """HTTP 404 on download_create must drop the dead remote ID instead of looping errors forever."""
    cfg = _cfg(tmp_path)
    drive = FakeSyncDrive()
    drive.not_found_ids.add("dead-id")

    engine = SyncEngine(cfg)
    engine.drive = drive
    engine.paired = True
    engine.changes_token = "100"
    engine.local_by_path = {}
    engine.remote_entries = [_remote("gone.pdf", "dead-id")]
    engine.records = [_record("gone.pdf", "dead-id")]

    engine._plan_and_apply(lambda *a, **k: None)
    assert engine.records == []
    assert engine.remote_entries == []

    # Second tick produces zero actions and zero downloads
    drive.downloads.clear()
    summary = engine._plan_and_apply(lambda *a, **k: None)
    assert summary == {}
    assert drive.downloads == []


def test_upload_create_missing_local_file_skips_cleanly(tmp_path: Path) -> None:
    """Missing local file during upload_create records missing_local_paths with zero errors."""
    drive = FakeSyncDrive()
    entry = _local("vanished.pdf")
    result = execute_plan(
        tmp_path,
        drive,
        [PlanAction("upload_create", "vanished.pdf", "inotify create", local=entry)],
        [entry],
        [],
    )
    assert result.errors == []
    assert "vanished.pdf" in result.missing_local_paths


def test_recent_local_deletes_ignores_logs_and_keeps_newest_by_time(tmp_path: Path) -> None:
    """Ignored .log deletes must not enter recent_local_deletes; A-paths must not be evicted alphabetically."""
    cfg = _cfg(tmp_path)
    engine = SyncEngine(cfg)
    engine._apply_events([
        FsEvent("deleted", "Actual/important.pdf", is_dir=False),
        FsEvent("deleted", "AI/.gemini/cli.log", is_dir=False),
        FsEvent("deleted", "foo/debug.log", is_dir=False),
    ])
    assert "Actual/important.pdf" in engine.recent_local_deletes
    assert "AI/.gemini/cli.log" not in engine.recent_local_deletes
    assert "foo/debug.log" not in engine.recent_local_deletes

    # Prefix matching works for deleted folders
    assert path_in_deleted_set("Actual/Sub/file.pdf", {"Actual/Sub"})
    assert not path_in_deleted_set("Actual/Sub2/file.pdf", {"Actual/Sub"})


def test_pending_move_prevents_gui_trash_resurrection(tmp_path: Path) -> None:
    """A path currently in watcher._pending_moves must not be marked missing/restored during the window."""
    cfg = _cfg(tmp_path)
    watcher = InotifyWatcher(cfg.sync_root, cfg.ignore_patterns, cfg.selective_sync_paths, cfg.excluded_sync_paths)
    try:
        # Simulate an in-flight MOVED_FROM (file already moved out of sync_root to desktop Trash)
        missing_path = cfg.sync_root / "moving.pdf"
        with watcher._pending_lock:
            watcher._pending_moves[42] = (missing_path, False, time.monotonic())

        assert "moving.pdf" in watcher.pending_move_paths()

        engine = SyncEngine(cfg)
        engine.watcher = watcher
        engine.records = [_record("moving.pdf", "rid1")]
        engine.local_by_path = {"moving.pdf": _local("moving.pdf")}
        gone = engine._confirm_bound_local_paths()
        assert gone == set()
        # Crucially, local_by_path was NOT wiped while move is still pending
        assert "moving.pdf" in engine.local_by_path

        # Symlink _rel does not follow target outside sync_root
        outside = tmp_path / "outside.txt"
        outside.write_text("x")
        link = cfg.sync_root / "my-link.txt"
        link.symlink_to(outside)
        assert watcher._rel(link) == "my-link.txt"
    finally:
        watcher.close()
