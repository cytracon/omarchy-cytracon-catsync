from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .auth import AuthError, refresh_access_token, valid_access_token
from .config import Config
from .drive import ChangesTokenExpired, DriveClient, DriveError, DriveFileNotFound
from .executor import execute_plan
from .inventory import (
    apply_local_fs_event,
    apply_remote_changes,
    child_item_to_entry,
    drop_local_tree,
    drop_remote_ids,
    drop_remote_tree,
    local_entry_from_path,
    remote_from_api_item,
    rewrite_remote_tree_paths,
    scan_local,
    sync_path_allowed,
    upsert_remote_entries,
    upsert_remote_entry,
)
from .kernel import (
    DISCOVER_CURSOR_META,
    DISCOVER_LISTED_EMPTY_META,
    PAIRED_META_KEY,
    KernelEvent,
    choose_discover_folders,
    coalesce_actions,
    is_paired,
    overflow_creates,
    pair_once,
    plan_bound_objects,
    plan_local_events,
    plan_new_remote_ids,
    plan_remote_changes,
)
from .models import DeleteTombstone, LocalEntry, RemoteEntry, SyncRecord
from .planner import (
    checkpoint_local_entries,
    path_in_deleted_set,
    record_from_pair,
    records_from_executed,
    summarize,
    tombstones_from_actions,
)
from .state import State
from .watch import FsEvent, InotifyWatcher


class StopRequested(RuntimeError):
    pass


RECONCILE_SECONDS = 1800
GET_MISSING_LIMIT = 40
DISCOVER_FOLDER_LIMIT = 80
RECENT_DELETE_TTL_SECONDS = 7 * 86400
RECENT_DELETE_MAX_ENTRIES = 5000
SELF_WRITE_SUPPRESS_SECONDS = 2.0
INTERNAL_DELETE_SUPPRESS_SECONDS = 5.0


class SyncEngine:
    def __init__(self, config: Config, should_stop: Callable[[], bool] | None = None):
        self.config = config
        self.should_stop = should_stop
        self.local_by_path: dict[str, LocalEntry] = {}
        self.remote_entries: list[RemoteEntry] = []
        self.records: list[SyncRecord] = []
        self.tombstones: list[DeleteTombstone] = []
        self.changes_token: str | None = None
        self.root_ids: tuple[str, ...] = ("root",)
        self.watcher: InotifyWatcher | None = None
        self.next_remote_poll = 0.0
        self.next_reconcile = 0.0
        self.recent_activity: list[dict] = []
        self.busy_paths: set[str] = set()
        self._busy_until: dict[str, float] = {}
        self._internal_deletes: dict[str, float] = {}
        self.recent_local_creates: set[str] = set()
        self.recent_local_deletes: dict[str, float] = {}
        self.removed_remote_ids: set[str] = set()
        self.changed_remote_ids: set[str] = set()
        self.confirmed_missing_ids: set[str] = set()
        self.authoritative_remote = False
        self.paired = False
        self.pending_events: list[KernelEvent] = []
        self.drive: DriveClient | None = None
        self.discover_cursor = 0
        self.listed_empty_ids: set[str] = set()

    def run_forever(self, write_status: Callable) -> None:
        write_status({}, phase="starting", detail={"mode": "watch-first"})
        watches = self.start_watcher()
        write_status({}, phase="starting", detail={"watches": watches})
        try:
            self.bootstrap(write_status)
            write_status({}, phase="idle", detail={"watches": watches, "mode": "event" if self.paired else "pairing"})
            while not self._stopped():
                self._wait_for_work()
                if self._stopped():
                    break
                self.sync_tick(write_status)
        finally:
            if self.watcher is not None:
                self.watcher.close()
                self.watcher = None

    def bootstrap(self, write_status: Callable) -> None:
        write_status({}, phase="starting")
        self._raise_if_stop()
        state = State(self.config.db_path)
        try:
            previous_local = state.get_local_entries()
            previous_remote = [item for item in state.get_remote_entries() if not item.trashed]
            self.remote_entries = list(previous_remote)
            self.records = state.get_sync_records()
            self.tombstones = state.get_delete_tombstones()
            self.changes_token = state.get_meta("changes_page_token")
            self.paired = is_paired(state.get_meta(PAIRED_META_KEY), self.records)
            self.recent_local_deletes = self._load_recent_local_deletes(state.get_meta("recent_local_deletes"))
            try:
                self.discover_cursor = int(state.get_meta(DISCOVER_CURSOR_META) or "0")
            except ValueError:
                self.discover_cursor = 0
            try:
                listed = json.loads(state.get_meta(DISCOVER_LISTED_EMPTY_META) or "[]")
                self.listed_empty_ids = {str(item) for item in listed}
            except (TypeError, json.JSONDecodeError):
                self.listed_empty_ids = set()
        finally:
            state.close()
        write_status({}, phase="scan_local")
        locals_ = scan_local(
            self.config.sync_root,
            self.config.hash_limit_bytes,
            self.config.ignore_patterns,
            self.config.selective_sync_paths,
            self.config.excluded_sync_paths,
            self.config.sync_symlinks,
            previous_local,
        )
        self.local_by_path = {item.path: item for item in locals_}
        if self.watcher is not None:
            events = self.watcher.drain()
            if events and not any(event.overflow for event in events):
                self._apply_events(events)
        self.drive = _drive_client(self.config)
        self.root_ids = ("root", self.drive.get_root_id())
        if not self.remote_entries:
            write_status({}, phase="scan_remote", detail={"local_entries": len(self.local_by_path), "mode": "full"})
            self.changes_token = self.drive.get_start_page_token()
            from .inventory import build_remote_inventory

            self.remote_entries = build_remote_inventory(
                self.drive.iter_files(),
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
                root_ids=self.root_ids,
            )
            self.authoritative_remote = True
            self._pull_remote_changes()
        else:
            write_status({}, phase="scan_remote", detail={"local_entries": len(self.local_by_path), "mode": "changes"})
            self._pull_remote_changes()
        if self.paired:
            write_status({}, phase="confirm_ids", detail={"records": len(self.records)})
            self._confirm_missing_bound_ids()
            self._discover_bound_folder_children()
        self._raise_if_stop()
        self.sync_tick(write_status, force=True)
        now = time.time()
        self.next_remote_poll = now + self.config.poll_interval
        self.next_reconcile = now + RECONCILE_SECONDS

    def start_watcher(self) -> int:
        self.watcher = InotifyWatcher(
            self.config.sync_root,
            self.config.ignore_patterns,
            self.config.selective_sync_paths,
            self.config.excluded_sync_paths,
        )
        return self.watcher.start()

    def sync_tick(self, write_status: Callable, force: bool = False, previous_local=None, previous_remote=None) -> dict[str, int]:
        del previous_local, previous_remote
        overflow = False
        local_dirty = bool(self.pending_events)
        if self.watcher is not None:
            events = self.watcher.drain()
            overflow = any(event.overflow for event in events)
            if events and not overflow:
                local_dirty = self._apply_events(events) or local_dirty
        now = time.time()
        remote_due = force or now >= self.next_remote_poll
        reconcile_due = force or overflow or now >= self.next_reconcile
        if overflow:
            write_status({}, phase="scan_local", detail={"reason": "inotify_overflow"})
            locals_ = scan_local(
                self.config.sync_root,
                self.config.hash_limit_bytes,
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
                self.config.sync_symlinks,
                list(self.local_by_path.values()),
            )
            self.local_by_path = {item.path: item for item in locals_}
            self.pending_events.extend(
                overflow_creates(self.local_by_path, self.records, self.remote_entries, self.tombstones)
            )
            local_dirty = True
        elif reconcile_due and self.paired:
            write_status({}, phase="scan_local", detail={"reason": "bound_reconcile"})
            locals_ = scan_local(
                self.config.sync_root,
                self.config.hash_limit_bytes,
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
                self.config.sync_symlinks,
                list(self.local_by_path.values()),
            )
            self.local_by_path = {item.path: item for item in locals_}
            self.pending_events.extend(
                overflow_creates(self.local_by_path, self.records, self.remote_entries, self.tombstones)
            )
            self._confirm_missing_bound_ids()
            self._discover_bound_folder_children()
            self.next_reconcile = time.time() + RECONCILE_SECONDS
            local_dirty = True
        if remote_due:
            write_status({}, phase="scan_remote", detail={"mode": "changes", "local_entries": len(self.local_by_path)})
            self._pull_remote_changes()
            self.next_remote_poll = time.time() + self.config.poll_interval
        if not force and not local_dirty and not remote_due and not reconcile_due:
            return {}
        if overflow or reconcile_due:
            self.next_reconcile = time.time() + RECONCILE_SECONDS
        self._raise_if_stop()
        return self._plan_and_apply(write_status)

    def _load_recent_local_deletes(self, raw_value: str | None) -> dict[str, float]:
        now = time.time()
        cutoff = now - RECENT_DELETE_TTL_SECONDS
        out: dict[str, float] = {}
        if not raw_value:
            return out
        try:
            parsed = json.loads(raw_value)
        except (TypeError, json.JSONDecodeError):
            return out
        if isinstance(parsed, dict):
            items = parsed.items()
        elif isinstance(parsed, list):
            items = ((str(path), now) for path in parsed)
        else:
            return out
        for path, ts in items:
            rel = str(path).strip("/")
            if not rel:
                continue
            if not sync_path_allowed(
                rel,
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
            ):
                continue
            try:
                stamp = float(ts)
            except (TypeError, ValueError):
                stamp = now
            if stamp >= cutoff:
                out[rel] = stamp
        return out

    def _prune_recent_local_deletes(self) -> None:
        cutoff = time.time() - RECENT_DELETE_TTL_SECONDS
        for path, ts in list(self.recent_local_deletes.items()):
            if ts < cutoff:
                self.recent_local_deletes.pop(path, None)
        if len(self.recent_local_deletes) > RECENT_DELETE_MAX_ENTRIES:
            newest = sorted(self.recent_local_deletes.items(), key=lambda kv: kv[1])[-RECENT_DELETE_MAX_ENTRIES:]
            self.recent_local_deletes = dict(newest)

    def _apply_events(self, events: list[FsEvent]) -> bool:
        dirty = False
        mono_now = time.monotonic()
        self._busy_until = {p: exp for p, exp in self._busy_until.items() if exp > mono_now}
        self._internal_deletes = {p: exp for p, exp in self._internal_deletes.items() if exp > mono_now}
        for event in events:
            if event.overflow:
                continue
            rel = (event.path or "").strip("/")
            src = (event.src_path or "").strip("/") or None
            if event.kind == "deleted" and rel:
                # Ignore inotify deletes caused by our own local_delete -> .catsync/trash moves.
                if rel in self._internal_deletes or path_in_deleted_set(rel, self._internal_deletes):
                    continue
                if not sync_path_allowed(
                    rel,
                    self.config.ignore_patterns,
                    self.config.selective_sync_paths,
                    self.config.excluded_sync_paths,
                ):
                    continue
            elif event.kind != "deleted":
                # Suppress echo events caused by our own downloads/local_moves unless
                # the file actually changed on disk since we wrote it.
                if rel in self.busy_paths or (src or "") in self.busy_paths:
                    continue
                if rel in self._busy_until:
                    prev = self.local_by_path.get(rel)
                    current = local_entry_from_path(
                        self.config.sync_root,
                        rel,
                        self.config.hash_limit_bytes,
                        self.local_by_path,
                        self.config.sync_symlinks,
                    )
                    if prev is not None and current is not None and prev.size == current.size and prev.mtime_ns == current.mtime_ns:
                        continue
                    self._busy_until.pop(rel, None)
            apply_local_fs_event(
                self.config.sync_root,
                event.kind,
                rel,
                self.local_by_path,
                self.config.hash_limit_bytes,
                self.config.sync_symlinks,
                src,
                ignore_patterns=self.config.ignore_patterns,
                selective_sync_paths=self.config.selective_sync_paths,
                excluded_sync_paths=self.config.excluded_sync_paths,
            )
            self.pending_events.append(
                KernelEvent(event.kind, rel, src_path=src, is_dir=event.is_dir)
            )
            if event.kind in {"created", "moved"} and rel:
                self.recent_local_creates.add(rel)
                self.recent_local_deletes.pop(rel, None)
            if event.kind == "deleted" and rel:
                self.recent_local_creates.discard(rel)
                self.recent_local_deletes[rel] = time.time()
            dirty = True
        return dirty

    def _pull_remote_changes(self) -> None:
        assert self.drive is not None
        if not self.changes_token:
            self.changes_token = self.drive.get_start_page_token()
            return
        try:
            changes = list(self.drive.iter_changes(self.changes_token))
        except ChangesTokenExpired:
            from .inventory import build_remote_inventory

            self.changes_token = self.drive.get_start_page_token()
            self.remote_entries = build_remote_inventory(
                self.drive.iter_files(),
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
                root_ids=self.root_ids,
            )
            self.authoritative_remote = True
            live_ids = {item.id for item in self.remote_entries if not item.trashed}
            self.removed_remote_ids.update(record.remote_id for record in self.records if record.remote_id not in live_ids)
            self.changed_remote_ids.update(live_ids)
            return
        changed_ids = set()
        for change in changes:
            if change.get("newStartPageToken"):
                continue
            file_id = change.get("fileId") or (change.get("file") or {}).get("id")
            if file_id:
                changed_ids.add(str(file_id))
        self.remote_entries, new_token, removed_ids = apply_remote_changes(
            self.remote_entries,
            changes,
            self.config.ignore_patterns,
            self.config.selective_sync_paths,
            self.config.excluded_sync_paths,
            root_ids=self.root_ids,
        )
        self.removed_remote_ids.update(removed_ids)
        self.changed_remote_ids.update(changed_ids - removed_ids)
        if new_token:
            self.changes_token = new_token

    def _confirm_missing_bound_ids(self) -> None:
        assert self.drive is not None
        remote_by_id = {item.id: item for item in self.remote_entries if not item.trashed}
        missing = [record for record in self.records if record.remote_id not in remote_by_id]
        missing.sort(key=lambda record: 0 if record.local_path in self.local_by_path else 1)
        found: list[RemoteEntry] = []
        for record in missing[:GET_MISSING_LIMIT]:
            if self._stopped():
                break
            try:
                item = self.drive.get_file(record.remote_id)
            except DriveFileNotFound:
                self.confirmed_missing_ids.add(record.remote_id)
                self.removed_remote_ids.add(record.remote_id)
                continue
            except DriveError:
                continue
            if item.get("trashed"):
                self.confirmed_missing_ids.add(record.remote_id)
                self.removed_remote_ids.add(record.remote_id)
                continue
            found.append(remote_from_api_item(item, record.remote_path))
        if found:
            self.remote_entries = upsert_remote_entries(self.remote_entries, found)
        if self.confirmed_missing_ids:
            self.remote_entries = drop_remote_ids(self.remote_entries, self.confirmed_missing_ids)

    def _confirm_bound_local_paths(self) -> set[str]:
        """Gebundene Pfade, die auf der Platte fehlen.

        Nur Pfade mit einem echten vorherigen inotify-DELETE (oder geloeschtem
        Elternordner) gelten als geloescht (remote_trash). Pfade, die gerade in
        inotify._pending_moves liegen (z.B. GUI-Papierkorb), werden kurz
        uebersprungen, damit keine 0.35s-Race-Wiederherstellung passiert.
        """
        root = self.config.sync_root.expanduser().resolve()
        pending_moves = self.watcher.pending_move_paths() if self.watcher is not None else set()
        missing: list[str] = []
        for record in self.records:
            if pending_moves and path_in_deleted_set(record.local_path, pending_moves):
                continue
            target = root / record.local_path
            try:
                target.lstat()
            except FileNotFoundError:
                self.local_by_path.pop(record.local_path, None)
                missing.append(record.local_path)
                continue
            except OSError:
                continue
            if record.local_path not in self.local_by_path:
                entry = local_entry_from_path(
                    root,
                    record.local_path,
                    self.config.hash_limit_bytes,
                    self.local_by_path,
                    self.config.sync_symlinks,
                )
                if entry is not None:
                    self.local_by_path[record.local_path] = entry
        return {path for path in missing if path_in_deleted_set(path, self.recent_local_deletes)}

    def _discover_bound_folder_children(self) -> None:
        """Find new Drive IDs under already-bound folders.

        Listing is discovery only. Children missing from the listing are
        never treated as deletes; that authority is Changes/GET on the ID.
        """
        assert self.drive is not None
        remote_by_id = {item.id: item for item in self.remote_entries if not item.trashed}
        folders = [record for record in self.records if record.kind == "folder"]
        remote_paths = [item.path for item in self.remote_entries if not item.trashed]
        chosen, self.discover_cursor = choose_discover_folders(
            folders,
            remote_paths,
            limit=DISCOVER_FOLDER_LIMIT,
            cursor=self.discover_cursor,
            listed_empty_ids=self.listed_empty_ids,
        )
        discovered: list[RemoteEntry] = []
        for record in chosen:
            if self._stopped():
                break
            folder = remote_by_id.get(record.remote_id)
            if folder is None:
                folder = remote_from_api_item(
                    {
                        "id": record.remote_id,
                        "name": record.remote_path.rsplit("/", 1)[-1],
                        "mimeType": "application/vnd.google-apps.folder",
                        "parents": (),
                        "trashed": False,
                    },
                    record.remote_path,
                )
            try:
                children = list(self.drive.iter_children(record.remote_id))
            except (DriveError, DriveFileNotFound):
                continue
            if children:
                self.listed_empty_ids.discard(record.remote_id)
            else:
                self.listed_empty_ids.add(record.remote_id)
            for item in children:
                if not item.get("id"):
                    continue
                entry = child_item_to_entry(folder, item)
                if not sync_path_allowed(
                    entry.path,
                    self.config.ignore_patterns,
                    self.config.selective_sync_paths,
                    self.config.excluded_sync_paths,
                ):
                    continue
                if entry.id not in remote_by_id:
                    self.changed_remote_ids.add(entry.id)
                discovered.append(entry)
                remote_by_id[entry.id] = entry
        if discovered:
            self.remote_entries = upsert_remote_entries(self.remote_entries, discovered)

    def _plan_and_apply(self, write_status: Callable) -> dict[str, int]:
        assert self.drive is not None
        self._prune_recent_local_deletes()
        self.records = [
            record
            for record in self.records
            if sync_path_allowed(
                record.local_path,
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
            )
            and sync_path_allowed(
                record.remote_path,
                self.config.ignore_patterns,
                self.config.selective_sync_paths,
                self.config.excluded_sync_paths,
            )
        ]
        gone = self._confirm_bound_local_paths()
        if gone:
            now = time.time()
            for path in sorted(gone):
                self.recent_local_deletes.setdefault(path, now)
                self.pending_events.append(KernelEvent("deleted", path))
        local_entries = list(self.local_by_path.values())
        events = list(self.pending_events)
        self.pending_events = []
        recent_delete_paths = set(self.recent_local_deletes)
        if not self.paired:
            self.records, actions = pair_once(
                local_entries,
                self.remote_entries,
                self.records,
                self.config.conflict_policy,
            )
        else:
            new_ids = set(self.changed_remote_ids)
            known = {record.remote_id for record in self.records}
            bound_folders = {record.local_path for record in self.records if record.kind == "folder"}
            if self.authoritative_remote:
                new_ids.update(item.id for item in self.remote_entries if not item.trashed and item.id not in known)
            else:
                for item in self.remote_entries:
                    if item.trashed or item.id in known:
                        continue
                    parent = item.path.rsplit("/", 1)[0] if "/" in item.path else ""
                    if parent in bound_folders:
                        new_ids.add(item.id)
            actions = coalesce_actions(
                plan_local_events(
                    events,
                    self.local_by_path,
                    self.remote_entries,
                    self.records,
                    self.config.conflict_policy,
                ),
                plan_remote_changes(
                    removed_ids=self.removed_remote_ids,
                    changed_ids=self.changed_remote_ids,
                    remote_entries=self.remote_entries,
                    local_by_path=self.local_by_path,
                    records=self.records,
                    conflict_policy=self.config.conflict_policy,
                    recent_local_deletes=recent_delete_paths,
                    tombstones=self.tombstones,
                ),
                plan_new_remote_ids(
                    self.remote_entries,
                    self.records,
                    self.local_by_path,
                    new_ids=new_ids,
                    conflict_policy=self.config.conflict_policy,
                    recent_local_deletes=recent_delete_paths,
                    tombstones=self.tombstones,
                ),
                plan_bound_objects(
                    self.records,
                    local_entries,
                    self.remote_entries,
                    removed_ids=self.removed_remote_ids,
                    confirmed_missing_ids=self.confirmed_missing_ids,
                    recent_local_deletes=recent_delete_paths,
                    tombstones=self.tombstones,
                    conflict_policy=self.config.conflict_policy,
                ),
                records=self.records,
                local_by_path=self.local_by_path,
            )
        write_status(
            summarize(actions),
            phase="planning",
            detail={
                "local_entries": len(local_entries),
                "remote_entries": len(self.remote_entries),
                "mode": "pairing" if not self.paired else "event",
                "paired": self.paired,
            },
        )
        if self.config.allow_writes and not self.config.dry_run:
            max_actions = self.config.daemon_max_actions or None
            write_status(summarize(actions), phase="applying", detail={"max_actions": max_actions})

            def progress(result, executed_count, total_executable, action, stage) -> None:
                current = _operation_payload(action, stage, executed_count, total_executable)
                if stage in {"executed", "skipped", "failed"}:
                    if stage == "failed" and result.errors:
                        current["error"] = result.errors[-1]
                    self.recent_activity.insert(0, current)
                    del self.recent_activity[25:]
                write_status(
                    summarize(actions),
                    phase="applying",
                    detail={
                        "executed": len(result.executed),
                        "errors": len(result.errors),
                        "skipped": len(result.skipped),
                        "executed_count": executed_count,
                        "max_actions": max_actions,
                        "total_executable": total_executable,
                        "current_action": action.action,
                        "current_path": action.path,
                        "current_stage": stage,
                        "mode": "pairing" if not self.paired else "event",
                    },
                    current_operation=current if stage == "started" else None,
                    recent_operations=self.recent_activity,
                )

            self.busy_paths = {action.path for action in actions if action.path}
            try:
                result = execute_plan(
                    self.config.sync_root,
                    self.drive,
                    actions,
                    local_entries,
                    self.remote_entries,
                    allow_deletes=self.config.allow_deletes,
                    max_actions=max_actions,
                    should_stop=self.should_stop,
                    progress_callback=progress,
                    google_docs_mode=self.config.google_docs_mode,
                )
            finally:
                self.busy_paths = set()

            mono_now = time.monotonic()
            for marker in result.executed:
                if marker.startswith(("download_create:", "download_update:")):
                    self._busy_until[marker.split(":", 1)[1]] = mono_now + SELF_WRITE_SUPPRESS_SECONDS
                elif marker.startswith("local_move:"):
                    parts = marker.split(":", 1)[1].split("->", 1)
                    if len(parts) == 2:
                        self._busy_until[parts[1]] = mono_now + SELF_WRITE_SUPPRESS_SECONDS
                        self._internal_deletes[parts[0]] = mono_now + INTERNAL_DELETE_SUPPRESS_SECONDS
                elif marker.startswith("local_delete:"):
                    self._internal_deletes[marker.split(":", 1)[1]] = mono_now + INTERNAL_DELETE_SUPPRESS_SECONDS

            self._bind_created(result.created)

            updated_remote: dict[str, RemoteEntry] = {}
            for path, item in result.updated.items():
                if item.get("id"):
                    updated_remote[path] = remote_from_api_item(item, path)
            if updated_remote:
                self.remote_entries = upsert_remote_entries(self.remote_entries, updated_remote.values())

            moved_remote: dict[str, RemoteEntry] = {}
            executed_set = set(result.executed)
            for action in actions:
                if action.action in {"remote_move", "local_move"} and action.source_path and action.target_path:
                    marker = f"{action.action}:{action.source_path}->{action.target_path}"
                    if marker not in executed_set:
                        continue
                    self.remote_entries = rewrite_remote_tree_paths(
                        self.remote_entries, action.source_path, action.target_path
                    )
                    if action.action == "local_move":
                        drop_local_tree(self.local_by_path, action.source_path)
                        apply_local_fs_event(
                            self.config.sync_root,
                            "created",
                            action.target_path,
                            self.local_by_path,
                            self.config.hash_limit_bytes,
                            self.config.sync_symlinks,
                            ignore_patterns=self.config.ignore_patterns,
                            selective_sync_paths=self.config.selective_sync_paths,
                            excluded_sync_paths=self.config.excluded_sync_paths,
                        )
            for path, item in result.moved.items():
                if item.get("id"):
                    moved_remote[path] = remote_from_api_item(item, path)
            if moved_remote:
                self.remote_entries = upsert_remote_entries(self.remote_entries, moved_remote.values())

            local_after = self._stat_executed_local_paths(result.executed)
            self.local_by_path.update(local_after)

            # Record child tombstones for trashed folders BEFORE records_from_executed removes them
            extra_child_tombstones: list[DeleteTombstone] = []
            stamp = int(time.time())
            for action in actions:
                if action.action == "remote_trash" and f"remote_trash:{action.path}" in executed_set and action.path:
                    is_folder = (
                        (action.remote is not None and action.remote.kind == "folder")
                        or (action.local is not None and action.local.kind == "folder")
                    )
                    if is_folder:
                        prefix = f"{action.path.strip('/')}/"
                        for rec in self.records:
                            if rec.local_path.startswith(prefix) or rec.remote_path.startswith(prefix):
                                extra_child_tombstones.append(
                                    DeleteTombstone(
                                        path=rec.local_path,
                                        remote_id=rec.remote_id,
                                        remote_md5=rec.remote_md5 or rec.local_md5,
                                        remote_size=rec.remote_size or rec.local_size,
                                        remote_modified_time=rec.remote_modified_time,
                                        deleted_at=stamp,
                                    )
                                )

            self.records = records_from_executed(
                self.records,
                actions,
                result.executed,
                local_after=local_after,
                updated_remote=updated_remote,
                moved_remote=moved_remote,
            )

            # Immediately drop trashed, locally deleted, and 404-confirmed remote IDs
            # from remote_entries & records so stale cache cannot resurrect them next tick.
            all_dead_remote_ids = result.trashed_ids | result.deleted_remote_ids | result.missing_remote_ids
            if all_dead_remote_ids:
                self.remote_entries = drop_remote_ids(self.remote_entries, all_dead_remote_ids)
            for action in actions:
                if action.action == "remote_trash" and f"remote_trash:{action.path}" in executed_set:
                    is_folder = (
                        (action.remote is not None and action.remote.kind == "folder")
                        or (action.local is not None and action.local.kind == "folder")
                    )
                    if is_folder and action.path:
                        self.remote_entries = drop_remote_tree(self.remote_entries, action.path)
            if result.missing_remote_ids:
                self.confirmed_missing_ids.update(result.missing_remote_ids)
                self.removed_remote_ids.update(result.missing_remote_ids)
                self.records = [
                    record
                    for record in self.records
                    if record.remote_id not in result.missing_remote_ids or record.local_path in self.local_by_path
                ]
            for missing_local in result.missing_local_paths:
                self.local_by_path.pop(missing_local, None)

            still_local = {record.remote_id for record in self.records if record.local_path in self.local_by_path}
            self.removed_remote_ids &= still_local
            self.confirmed_missing_ids &= still_local
            removed = {action.remote_id for action in actions if action.action == "index_remove" and action.remote_id}
            if removed:
                self.records = [record for record in self.records if record.remote_id not in removed]
            self.tombstones = tombstones_from_actions(self.tombstones, actions, result.executed)
            if extra_child_tombstones:
                tb_by_path = {item.path: item for item in self.tombstones}
                for item in extra_child_tombstones:
                    tb_by_path[item.path] = item
                self.tombstones = list(tb_by_path.values())
            executed_local = checkpoint_local_entries(local_entries, actions, result.executed)
            for item in executed_local:
                if item.path not in self.local_by_path and item.path not in result.missing_local_paths:
                    self.local_by_path[item.path] = item
            for marker in result.executed:
                if marker.startswith("local_delete:"):
                    path = marker.split(":", 1)[1]
                    drop_local_tree(self.local_by_path, path)
            uploaded = {marker.split(":", 1)[1] for marker in result.executed if marker.startswith("upload_create:")}
            self.recent_local_creates -= uploaded
            trashed_paths = {marker.split(":", 1)[1] for marker in result.executed if marker.startswith("remote_trash:")}
            for trashed_path in trashed_paths:
                self.recent_local_deletes.pop(trashed_path, None)
                prefix = f"{trashed_path.strip('/')}/"
                for del_path in [p for p in self.recent_local_deletes if p.startswith(prefix)]:
                    self.recent_local_deletes.pop(del_path, None)
            # Wegen max_actions zurueckgestellte Creates nicht verwerfen:
            # sonst warten ungebundene Dateien bis zum naechsten 30-min-Reconcile.
            for marker in result.skipped:
                if not marker.startswith("max_actions_deferred:"):
                    continue
                parts = marker.split(":", 2)
                if len(parts) != 3:
                    continue
                deferred_action, deferred_path = parts[1], parts[2]
                if deferred_action == "upload_create" and deferred_path in self.local_by_path:
                    self.pending_events.append(KernelEvent("created", deferred_path))
                elif deferred_action == "download_create":
                    for action in actions:
                        if action.action == "download_create" and action.path == deferred_path and action.remote_id:
                            self.changed_remote_ids.add(action.remote_id)
            if any(
                marker.startswith(("upload_create:", "upload_update:", "download_create:", "remote_trash:", "remote_move:"))
                for marker in result.executed
            ):
                self._pull_remote_changes()
            if not self.paired:
                self.paired = True
            self.authoritative_remote = False
            self.changed_remote_ids = set()
        elif not self.paired:
            self.paired = True
        self._persist(actions)
        summary = summarize(actions)
        write_status(
            summary,
            phase="idle",
            detail={
                "local_entries": len(self.local_by_path),
                "remote_entries": len(self.remote_entries),
                "mode": "event" if self.paired else "pairing",
            },
        )
        return summary

    def _stat_executed_local_paths(self, executed: list[str]) -> dict[str, LocalEntry]:
        """Fresh on-disk state for paths we just wrote or moved.

        Records must reflect the actual file after a download/upload/move, otherwise
        the next tick detects a phantom local change and re-uploads (ping-pong).
        """
        paths: set[str] = set()
        for marker in executed:
            if marker.startswith(("download_create:", "download_update:", "upload_create:", "upload_update:")):
                paths.add(marker.split(":", 1)[1])
            elif marker.startswith(("local_move:", "remote_move:")):
                parts = marker.split(":", 1)[1].split("->", 1)
                if len(parts) == 2 and parts[1]:
                    paths.add(parts[1])
        out: dict[str, LocalEntry] = {}
        for path in paths:
            entry = local_entry_from_path(
                self.config.sync_root,
                path,
                self.config.hash_limit_bytes,
                {},
                self.config.sync_symlinks,
            )
            if entry is not None:
                out[path] = entry
        return out

    def _bind_created(self, created: dict[str, dict]) -> None:
        new_entries: list[RemoteEntry] = []
        for path, item in created.items():
            if not item.get("id"):
                continue
            entry = remote_from_api_item(item, path)
            new_entries.append(entry)
            local = self.local_by_path.get(path)
            if local is None:
                continue
            self.records = [
                record for record in self.records if record.remote_id != entry.id and record.local_path != path
            ]
            self.records.append(record_from_pair(local, entry))
            if entry.kind == "folder":
                # New local folder uploaded: immediately enqueue its children.
                # They were scanned on the create event but had no events of
                # their own; without this they wait for the 30-min reconcile.
                prefix = f"{path}/"
                for child_path in sorted(self.local_by_path):
                    if child_path.startswith(prefix):
                        child = self.local_by_path[child_path]
                        self.pending_events.append(
                            KernelEvent("created", child_path, is_dir=child.kind == "folder")
                        )
        if new_entries:
            self.remote_entries = upsert_remote_entries(self.remote_entries, new_entries)

    def _persist(self, actions) -> None:
        self._prune_recent_local_deletes()
        meta: dict[str, str] = {
            "last_scan": str(int(time.time())),
            DISCOVER_CURSOR_META: str(self.discover_cursor),
            DISCOVER_LISTED_EMPTY_META: json.dumps(sorted(self.listed_empty_ids)),
            "recent_local_deletes": json.dumps(self.recent_local_deletes, sort_keys=True),
        }
        if self.changes_token:
            meta["changes_page_token"] = self.changes_token
        if self.paired:
            meta[PAIRED_META_KEY] = "1"
        for key, value in summarize(actions).items():
            meta[f"last_plan_{key}"] = str(value)
        state = State(self.config.db_path)
        try:
            state.persist_snapshot(
                local_entries=list(self.local_by_path.values()),
                remote_entries=self.remote_entries,
                actions=actions,
                records=self.records,
                tombstones=self.tombstones,
                meta=meta,
            )
        finally:
            state.close()

    def _wait_for_work(self) -> None:
        while not self._stopped():
            if self.watcher is not None and self.watcher.has_events():
                time.sleep(0.25)
                return
            if time.time() >= min(self.next_remote_poll, self.next_reconcile):
                return
            time.sleep(0.2)

    def _stopped(self) -> bool:
        return bool(self.should_stop and self.should_stop())

    def _raise_if_stop(self) -> None:
        if self._stopped():
            raise StopRequested()


def _operation_payload(action, stage: str, executed_count: int, total_executable: int) -> dict:
    return {
        "updated_at": int(time.time()),
        "stage": stage,
        "action": action.action,
        "label": action.action.replace("_", " "),
        "path": action.path,
        "source_path": action.source_path,
        "target_path": action.target_path,
        "remote_id": action.remote_id,
        "kind": (action.local.kind if action.local else action.remote.kind if action.remote else None),
        "size": (action.local.size if action.local else action.remote.size if action.remote else None),
        "executed_count": executed_count,
        "total_executable": total_executable,
    }


def _drive_client(config: Config) -> DriveClient:
    token = valid_access_token(config.client_secret_path, config.token_path)

    def refresh() -> str:
        fresh = refresh_access_token(config.client_secret_path, config.token_path)
        token_value = fresh.get("access_token")
        if not token_value:
            raise AuthError("Token refresh did not return an access_token")
        return str(token_value)

    return DriveClient(
        token,
        include_shared_drives=config.include_shared_drives,
        refresh_access_token=refresh,
        upload_limit_kbps=config.upload_limit_kbps,
        download_limit_kbps=config.download_limit_kbps,
        proxy_mode=config.proxy_mode,
        proxy_host=config.proxy_host,
        proxy_port=config.proxy_port,
    )
