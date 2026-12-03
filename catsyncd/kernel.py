"""Insync-style event kernel.

A synced file is a Drive ID bound to a local path. After the folder is
paired once, CatSync may only invent work from:

* local inotify (create / close-write / move / delete) on that binding
* the Drive Changes feed (or an authoritative GET of that same ID)

A tree snapshot is never a delete or upload signal. Incomplete folder
listings never shrink the object index. No event ⇒ no leftover action.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .models import DeleteTombstone, LocalEntry, PlanAction, RemoteEntry, SyncRecord
from .planner import (
    _local_changed,
    _plan_record,
    _plan_untracked_pair,
    _remote_changed,
    path_in_deleted_set,
    record_from_pair,
    tombstone_blocks_download,
)


PAIRED_META_KEY = "paired"
_DELETE_ACTIONS = frozenset({"remote_trash", "local_delete", "index_remove"})
_CONTENT_ACTIONS = frozenset(
    {
        "download_create",
        "download_update",
        "upload_create",
        "upload_update",
        "conflict_copy_local",
    }
)


@dataclass(frozen=True)
class KernelEvent:
    kind: str
    path: str
    src_path: str | None = None
    is_dir: bool = False


def is_paired(meta_value: str | None, records: Iterable[SyncRecord]) -> bool:
    """Existing installs with an object index are already paired."""
    if meta_value and meta_value.strip().lower() in {"1", "true", "yes", "paired"}:
        return True
    return any(True for _ in records)


def pair_once(
    local_entries: Iterable[LocalEntry],
    remote_entries: Iterable[RemoteEntry],
    existing_records: Iterable[SyncRecord] = (),
    conflict_policy: str = "keep_both",
) -> tuple[list[SyncRecord], list[PlanAction]]:
    """First pairing only: path-match, then upload/download the remainder.

    After this returns, the caller must persist ``paired`` and never run
    this leftover pass again.
    """
    local_by_path = {item.path: item for item in local_entries}
    remote_by_path = {item.path: item for item in remote_entries if not item.trashed}
    records = {item.remote_id: item for item in existing_records}
    bound_local = {item.local_path for item in records.values()}
    bound_remote = {item.remote_id for item in records.values()}
    actions: list[PlanAction] = []

    for path in sorted(set(local_by_path) | set(remote_by_path)):
        local = local_by_path.get(path)
        remote = remote_by_path.get(path)
        if local and local.path in bound_local:
            continue
        if remote and remote.id in bound_remote:
            continue
        if local and remote:
            pair_actions = _plan_untracked_pair(path, local, remote, conflict_policy)
            actions.extend(pair_actions)
            if any(item.action == "index_update" for item in pair_actions):
                records[remote.id] = record_from_pair(local, remote)
                bound_local.add(local.path)
                bound_remote.add(remote.id)
            continue
        if remote:
            actions.append(
                PlanAction(
                    "download_create",
                    remote.path,
                    "first pairing: remote only",
                    remote=remote,
                    remote_id=remote.id,
                )
            )
            continue
        if local:
            actions.append(PlanAction("upload_create", local.path, "first pairing: local only", local=local))

    return list(records.values()), _drop_noop_index(actions)


def plan_local_events(
    events: Iterable[KernelEvent],
    local_by_path: dict[str, LocalEntry],
    remote_entries: Iterable[RemoteEntry],
    records: Iterable[SyncRecord],
    conflict_policy: str = "keep_both",
) -> list[PlanAction]:
    """inotify → actions. Unbound leftover paths with no create are ignored."""
    remote_list = [item for item in remote_entries if not item.trashed]
    remote_by_id = {item.id: item for item in remote_list}
    remotes_by_path: dict[str, list[RemoteEntry]] = defaultdict(list)
    for item in remote_list:
        remotes_by_path[item.path].append(item)
    records_by_local: dict[str, list[SyncRecord]] = defaultdict(list)
    record_by_id: dict[str, SyncRecord] = {}
    for item in records:
        records_by_local[item.local_path].append(item)
        record_by_id[item.remote_id] = item
    actions: list[PlanAction] = []
    seen: set[tuple[str, str]] = set()

    for event in events:
        path = (event.path or "").strip("/")
        src = (event.src_path or "").strip("/") or None
        if not path and event.kind != "moved":
            continue
        key = (event.kind, path)
        if key in seen:
            continue
        seen.add(key)

        if event.kind == "deleted" and path:
            trashed_ids: set[str] = set()
            matched_records = records_by_local.get(path, [])
            for record in matched_records:
                if record.remote_id in trashed_ids:
                    continue
                trashed_ids.add(record.remote_id)
                remote = remote_by_id.get(record.remote_id) or (remotes_by_path.get(record.remote_path) or [None])[0]
                actions.append(
                    PlanAction(
                        "remote_trash",
                        record.remote_path,
                        "inotify delete on bound path",
                        local_by_path.get(path),
                        remote,
                        remote_id=record.remote_id,
                    )
                )
            # Also trash duplicate remote copies claiming the exact same path,
            # otherwise deleting once leaves the 2nd Drive ID alive and resurrects it.
            for remote in remotes_by_path.get(path, []):
                if remote.id in trashed_ids:
                    continue
                trashed_ids.add(remote.id)
                actions.append(
                    PlanAction(
                        "remote_trash",
                        remote.path,
                        "inotify delete on duplicate remote path",
                        local_by_path.get(path),
                        remote,
                        remote_id=remote.id,
                    )
                )
            # If a deleted directory had no remote folder binding of its own,
            # trash any bound children under that prefix so they don't resurrect.
            if event.is_dir and not trashed_ids:
                prefix = f"{path}/"
                for child_path, child_records in records_by_local.items():
                    if not child_path.startswith(prefix):
                        continue
                    for child_rec in child_records:
                        if child_rec.remote_id in trashed_ids:
                            continue
                        trashed_ids.add(child_rec.remote_id)
                        remote = remote_by_id.get(child_rec.remote_id)
                        actions.append(
                            PlanAction(
                                "remote_trash",
                                child_rec.remote_path,
                                "inotify delete on parent folder",
                                None,
                                remote,
                                remote_id=child_rec.remote_id,
                            )
                        )
            continue

        if event.kind == "moved" and src:
            src_records = records_by_local.get(src, [])
            if src_records:
                record = src_records[0]
                remote = remote_by_id.get(record.remote_id)
                local = local_by_path.get(path)
                actions.append(
                    PlanAction(
                        "remote_move",
                        path,
                        "inotify move on bound path",
                        local,
                        remote,
                        src,
                        path,
                        record.remote_id,
                    )
                )
                continue
            if path:
                event = KernelEvent("created", path, is_dir=event.is_dir)
            else:
                continue

        if event.kind in {"created", "moved"} and path:
            local = local_by_path.get(path)
            if local is None:
                continue
            path_records = records_by_local.get(path, [])
            if path_records:
                record = path_records[0]
                remote = remote_by_id.get(record.remote_id)
                if remote is None:
                    actions.append(PlanAction("upload_create", path, "inotify recreate; bound id gone", local=local))
                    continue
                if local.kind == "file" and _local_changed(record, local):
                    if _remote_changed(record, remote):
                        # Concurrent edit on Drive: never blind-overwrite.
                        actions.extend(_plan_record(record, local, remote, conflict_policy))
                    else:
                        actions.append(
                            PlanAction(
                                "upload_update",
                                path,
                                "inotify create/replace on bound file",
                                local,
                                remote,
                                remote_id=remote.id,
                            )
                        )
                continue
            remote_candidates = [r for r in remotes_by_path.get(path, []) if r.id not in record_by_id]
            if remote_candidates:
                actions.extend(_plan_untracked_pair(path, local, remote_candidates[0], conflict_policy))
                continue
            actions.append(PlanAction("upload_create", path, "inotify create", local=local))
            continue

        if event.kind == "modified" and path:
            local = local_by_path.get(path)
            if local is None:
                continue
            path_records = records_by_local.get(path, [])
            if not path_records:
                remote_candidates = [r for r in remotes_by_path.get(path, []) if r.id not in record_by_id]
                if remote_candidates:
                    actions.extend(_plan_untracked_pair(path, local, remote_candidates[0], conflict_policy))
                else:
                    actions.append(PlanAction("upload_create", path, "inotify close-write new file", local=local))
                continue
            record = path_records[0]
            remote = remote_by_id.get(record.remote_id)
            if remote is None or local.kind != "file":
                continue
            if _local_changed(record, local):
                if _remote_changed(record, remote):
                    # Concurrent edit on Drive: never blind-overwrite.
                    actions.extend(_plan_record(record, local, remote, conflict_policy))
                else:
                    actions.append(
                        PlanAction(
                            "upload_update",
                            path,
                            "inotify close-write on bound file",
                            local,
                            remote,
                            remote_id=remote.id,
                        )
                    )

    return _drop_noop_index(actions)


def plan_remote_changes(
    *,
    removed_ids: Iterable[str],
    changed_ids: Iterable[str],
    remote_entries: Iterable[RemoteEntry],
    local_by_path: dict[str, LocalEntry],
    records: Iterable[SyncRecord],
    conflict_policy: str = "keep_both",
    recent_local_deletes: Iterable[str] = (),
    tombstones: Iterable[DeleteTombstone] = (),
) -> list[PlanAction]:
    """Changes API → actions for those IDs only."""
    removed = {item for item in removed_ids if item}
    changed = {item for item in changed_ids if item}
    remote_by_id = {item.id: item for item in remote_entries if not item.trashed}
    record_by_id = {item.remote_id: item for item in records}
    recent_deletes = {path.strip("/") for path in recent_local_deletes if path and path.strip("/")}
    tombstones_by_id = {item.remote_id: item for item in tombstones if item.remote_id}
    tombstones_by_path = {item.path: item for item in tombstones if item.path}
    actions: list[PlanAction] = []

    for file_id in sorted(removed):
        record = record_by_id.get(file_id)
        if record is None:
            continue
        local = local_by_path.get(record.local_path)
        if local is None:
            actions.append(PlanAction("index_remove", record.local_path, "changes: id gone, local already gone", remote_id=file_id))
            continue
        actions.append(
            PlanAction(
                "local_delete",
                record.local_path,
                "changes: id trashed or removed",
                local,
                None,
                remote_id=file_id,
            )
        )

    new_ids = changed - set(record_by_id)
    actions.extend(
        plan_new_remote_ids(
            remote_entries,
            records,
            local_by_path,
            new_ids=new_ids,
            conflict_policy=conflict_policy,
            recent_local_deletes=recent_deletes,
            tombstones=tombstones,
        )
    )

    for file_id in sorted(changed - removed):
        record = record_by_id.get(file_id)
        remote = remote_by_id.get(file_id)
        if record is None or remote is None:
            continue
        local = local_by_path.get(record.local_path)
        if local is None:
            if path_in_deleted_set(remote.path, recent_deletes) or path_in_deleted_set(record.local_path, recent_deletes):
                actions.append(
                    PlanAction(
                        "remote_trash",
                        remote.path,
                        "local deleted; trash remote despite change event",
                        None,
                        remote,
                        remote_id=remote.id,
                    )
                )
                continue
            if tombstone_blocks_download(remote, tombstones_by_id, tombstones_by_path):
                actions.append(
                    PlanAction(
                        "index_remove",
                        record.local_path,
                        "tombstone blocks resurrection of deleted file",
                        remote_id=remote.id,
                    )
                )
                continue
            actions.append(
                PlanAction(
                    "download_create",
                    remote.path,
                    "changes: bound id still live, local missing",
                    None,
                    remote,
                    remote_id=remote.id,
                )
            )
            continue
        if _remote_changed(record, remote) or remote.path != record.remote_path:
            actions.extend(
                _plan_record(
                    record,
                    local,
                    remote,
                    conflict_policy,
                    removed_remote_ids=removed,
                    recent_local_deletes=recent_deletes,
                )
            )

    return _drop_noop_index(actions)


def plan_new_remote_ids(
    remote_entries: Iterable[RemoteEntry],
    records: Iterable[SyncRecord],
    local_by_path: dict[str, LocalEntry],
    new_ids: Iterable[str],
    conflict_policy: str = "keep_both",
    recent_local_deletes: Iterable[str] = (),
    tombstones: Iterable[DeleteTombstone] = (),
) -> list[PlanAction]:
    """Download (or bind) IDs that the change feed / full list just introduced."""
    wanted = {item for item in new_ids if item}
    if not wanted:
        return []
    known = {item.remote_id for item in records}
    recent_deletes = {path.strip("/") for path in recent_local_deletes if path and path.strip("/")}
    tombstones_by_id = {item.remote_id: item for item in tombstones if item.remote_id}
    tombstones_by_path = {item.path: item for item in tombstones if item.path}
    actions: list[PlanAction] = []
    for remote in remote_entries:
        if remote.trashed or remote.id in known or remote.id not in wanted:
            continue
        local = local_by_path.get(remote.path)
        if local is None:
            if path_in_deleted_set(remote.path, recent_deletes):
                continue
            if tombstone_blocks_download(remote, tombstones_by_id, tombstones_by_path):
                continue
            actions.append(
                PlanAction(
                    "download_create",
                    remote.path,
                    "new remote id",
                    remote=remote,
                    remote_id=remote.id,
                )
            )
            continue
        actions.extend(_plan_untracked_pair(remote.path, local, remote, conflict_policy))
    return _drop_noop_index(actions)


def plan_bound_objects(
    records: Iterable[SyncRecord],
    local_entries: Iterable[LocalEntry],
    remote_entries: Iterable[RemoteEntry],
    *,
    removed_ids: Iterable[str] = (),
    confirmed_missing_ids: Iterable[str] = (),
    recent_local_deletes: Iterable[str] = (),
    tombstones: Iterable[DeleteTombstone] = (),
    conflict_policy: str = "keep_both",
) -> list[PlanAction]:
    """Bound IDs only. Unknown (not in cache, not GET-confirmed gone) is a no-op."""
    local_by_path = {item.path: item for item in local_entries}
    remote_by_id = {item.id: item for item in remote_entries if not item.trashed}
    gone = {item for item in removed_ids if item} | {item for item in confirmed_missing_ids if item}
    recent_deletes = {path.strip("/") for path in recent_local_deletes if path and path.strip("/")}
    tombstones_by_id = {item.remote_id: item for item in tombstones if item.remote_id}
    tombstones_by_path = {item.path: item for item in tombstones if item.path}
    actions: list[PlanAction] = []

    for record in records:
        local = local_by_path.get(record.local_path)
        remote = remote_by_id.get(record.remote_id)
        if remote is None and record.remote_id not in gone:
            continue
        if local is None and remote is not None:
            if path_in_deleted_set(remote.path, recent_deletes) or path_in_deleted_set(record.local_path, recent_deletes):
                continue
            if tombstone_blocks_download(remote, tombstones_by_id, tombstones_by_path):
                actions.append(
                    PlanAction(
                        "index_remove",
                        record.local_path,
                        "tombstone blocks resurrection of deleted file",
                        remote_id=record.remote_id,
                    )
                )
                continue
        planned = _plan_record(
            record,
            local,
            remote,
            conflict_policy,
            removed_remote_ids=gone,
            recent_local_deletes=recent_deletes,
        )
        for action in planned:
            if action.action == "index_update" and action.reason in {
                "unchanged",
                "both sides moved to same path",
            }:
                continue
            actions.append(action)

    # Ordner mit gebundenen Kindern duerfen nicht als Ganzes in den Trash
    # wandern (Kaskade: ein toter Folder-Record wuerde frische Kinder mitziehen).
    # Stattdessen nur die Ordner-Bindung loesen; die Kinder bleiben gebunden.
    bound_paths = {record.local_path for record in records}
    guarded: list[PlanAction] = []
    for action in actions:
        if (
            action.action == "local_delete"
            and action.local is not None
            and action.local.kind == "folder"
            and any(child.startswith(f"{action.path}/") for child in bound_paths)
        ):
            guarded.append(
                PlanAction(
                    "index_remove",
                    action.path,
                    "folder id gone but has bound children; unbind only",
                    remote_id=action.remote_id,
                )
            )
            continue
        guarded.append(action)
    return guarded


def overflow_creates(
    local_by_path: dict[str, LocalEntry],
    records: Iterable[SyncRecord],
    remote_entries: Iterable[RemoteEntry],
    tombstones: Iterable = (),
) -> list[KernelEvent]:
    """Recover CREATE events lost to overflow, downtime, or bootstrap.

    Unbound locals in an already-bound parent folder are new objects.
    Never synthesize deletes. Tombstoned paths are not re-uploaded.
    """
    bound_local = {item.local_path for item in records}
    bound_folders = {item.local_path for item in records if item.kind == "folder"}
    remote_paths = {item.path for item in remote_entries if not item.trashed}
    tombstoned = {item.path for item in tombstones if getattr(item, "path", None)}
    events: list[KernelEvent] = []
    for path, entry in sorted(local_by_path.items()):
        if path in bound_local or path in remote_paths or path in tombstoned:
            continue
        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        if parent and parent not in bound_folders:
            continue
        events.append(KernelEvent("created", path, is_dir=entry.kind == "folder"))
    return events


DISCOVER_CURSOR_META = "discover_folder_cursor"
DISCOVER_LISTED_EMPTY_META = "discover_listed_empty"


def folder_child_names(folder_path: str, paths: Iterable[str]) -> set[str]:
    prefix = f"{folder_path.rstrip('/')}/"
    names: set[str] = set()
    for path in paths:
        if path.startswith(prefix):
            names.add(path[len(prefix) :].split("/", 1)[0])
    return names


def choose_discover_folders(
    folders: Iterable[SyncRecord],
    remote_paths: Iterable[str],
    *,
    limit: int,
    cursor: int = 0,
    listed_empty_ids: Iterable[str] = (),
) -> tuple[list[SyncRecord], int]:
    """Pick bound folders that still need a Drive children listing.

    A bound folder with zero remote children in the event cache is unlisted,
    not "in sync with an empty local folder". Those are listed first.
    Remaining folders rotate so depth-2 albums are not starved forever by
    the same 80 shallow parents. A listing never implies a delete.
    """
    folder_list = [item for item in folders if getattr(item, "kind", None) == "folder"]
    if limit <= 0 or not folder_list:
        return [], cursor
    remote_paths = list(remote_paths)
    listed_empty = {item for item in listed_empty_ids if item}
    unlisted: list[SyncRecord] = []
    rest: list[SyncRecord] = []
    for record in folder_list:
        kids = folder_child_names(record.remote_path, remote_paths)
        if not kids and record.remote_id not in listed_empty:
            unlisted.append(record)
        else:
            rest.append(record)
    chosen: list[SyncRecord] = []
    seen: set[str] = set()

    def take(record: SyncRecord) -> None:
        if record.remote_id in seen:
            return
        seen.add(record.remote_id)
        chosen.append(record)

    for record in unlisted:
        take(record)
        if len(chosen) >= limit:
            return chosen, cursor

    if rest and len(chosen) < limit:
        start = cursor % len(rest)
        offset = 0
        while len(chosen) < limit and offset < len(rest):
            take(rest[(start + offset) % len(rest)])
            offset += 1
        cursor = (start + offset) % len(rest)
    return chosen, cursor


def coalesce_actions(
    *groups: Iterable[PlanAction],
    records: Iterable[SyncRecord] = (),
    local_by_path: dict[str, LocalEntry] | None = None,
) -> list[PlanAction]:
    """Deletes win (including descendants of deleted folders).

    Folder cascade guard: never locally delete a folder that still has
    surviving local or bound children (or pending uploads inside it);
    unbind the stale folder ID via index_remove instead.
    """
    raw_actions = [item for group in groups for item in group]

    # Guard local_delete on folders BEFORE delete-wins suppression, so a stale
    # remote folder deletion from plan_remote_changes cannot wipe a folder that
    # has surviving/new local files inside it.
    bound_paths = {record.local_path for record in records}
    local_paths = set(local_by_path) if local_by_path else set()
    all_child_paths = bound_paths | local_paths
    deleting_local_paths = {
        item.path for item in raw_actions if item.action in {"local_delete", "index_remove"}
    }
    uploading_paths = {
        item.path for item in raw_actions if item.action in {"upload_create", "upload_update", "remote_move"}
    }

    actions: list[PlanAction] = []
    for action in raw_actions:
        if (
            action.action == "local_delete"
            and action.local is not None
            and action.local.kind == "folder"
            and action.path
        ):
            prefix = f"{action.path.strip('/')}/"
            has_surviving_child = any(
                child.startswith(prefix) and child not in deleting_local_paths
                for child in all_child_paths
            )
            has_pending_upload = any(
                up == action.path or up.startswith(prefix) for up in uploading_paths
            )
            if has_surviving_child or has_pending_upload:
                actions.append(
                    PlanAction(
                        "index_remove",
                        action.path,
                        "folder id gone but has surviving children; unbind only",
                        remote_id=action.remote_id,
                    )
                )
                continue
        actions.append(action)

    delete_ids = {item.remote_id for item in actions if item.action in _DELETE_ACTIONS and item.remote_id}
    delete_paths = {item.path for item in actions if item.action in _DELETE_ACTIONS and item.path}
    trashed_folder_paths = {
        item.path
        for item in actions
        if item.action in {"remote_trash", "local_delete"}
        and item.path
        and (
            (item.remote is not None and item.remote.kind == "folder")
            or (item.local is not None and item.local.kind == "folder")
        )
    }
    moved_folder_paths = set()
    for item in actions:
        if item.action in {"remote_move", "local_move"} and (
            (item.remote is not None and item.remote.kind == "folder")
            or (item.local is not None and item.local.kind == "folder")
        ):
            if item.source_path:
                moved_folder_paths.add(item.source_path.strip("/"))
            if item.target_path:
                moved_folder_paths.add(item.target_path.strip("/"))

    kept: list[PlanAction] = []
    seen: set[tuple[str, str, str | None]] = set()
    for action in actions:
        key = (action.action, action.path, action.remote_id)
        if key in seen:
            continue
        if action.action in _CONTENT_ACTIONS and (
            (action.remote_id and action.remote_id in delete_ids)
            or action.path in delete_paths
            or (trashed_folder_paths and path_in_deleted_set(action.path, trashed_folder_paths))
            or (moved_folder_paths and path_in_deleted_set(action.path, moved_folder_paths))
        ):
            continue
        seen.add(key)
        kept.append(action)

    # A real duplicate is two DIFFERENT Drive files claiming the same path.
    # Two actions for the same remote_id (e.g. keep-both conflict_copy +
    # upload_update) are the same object and must not trigger conflict_review.
    seen_remote_paths: dict[str, str] = {}
    for item in kept:
        if item.remote and item.action != "conflict_review":
            remote_id = item.remote.id
            if item.path in seen_remote_paths and seen_remote_paths[item.path] != remote_id:
                kept.append(PlanAction("conflict_review", item.path, "duplicate remote path"))
            else:
                seen_remote_paths[item.path] = remote_id
    return kept


def _drop_noop_index(actions: Iterable[PlanAction]) -> list[PlanAction]:
    return [
        action
        for action in actions
        if action.action != "index_update"
        or action.reason not in {"unchanged", "both sides moved to same path"}
    ]
