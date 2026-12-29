"""Auto-rollback checkpoint manager backing up workspace files before every write."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class CheckpointManager:
    """Creates file snapshots prior to writes and supports one-command /rollback."""

    def __init__(self, workspace_dir: Path, checkpoint_root: Path) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.checkpoint_root = checkpoint_root.resolve()
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)

    def _session_dir(self, session_id: str) -> Path:
        safe_sid = "".join(c for c in session_id if c.isalnum() or c in ("_", "-")) or "default"
        d = self.checkpoint_root / safe_sid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def create_checkpoint(
        self, session_id: str, targets: List[Path], label: str = "write"
    ) -> Dict[str, Any]:
        """Snapshot every target path before mutation so /rollback can restore exact prior state."""
        cid = f"cp_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')}_{uuid.uuid4().hex[:6]}"
        cp_dir = self._session_dir(session_id) / cid
        files_dir = cp_dir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)

        entries: List[Dict[str, Any]] = []
        for idx, raw_target in enumerate(targets):
            target = raw_target.resolve(strict=False)
            if target != self.workspace_dir and self.workspace_dir not in target.parents:
                continue
            rel = str(target.relative_to(self.workspace_dir))
            if target.exists() and target.is_file():
                backup_name = f"f_{idx}.bak"
                shutil.copy2(str(target), str(files_dir / backup_name))
                entries.append({"rel_path": rel, "existed": True, "backup_file": backup_name})
            else:
                entries.append({"rel_path": rel, "existed": False, "backup_file": None})

        manifest = {
            "id": cid,
            "session_id": session_id,
            "label": label,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "rolled_back": False,
            "entries": entries,
        }
        (cp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def list_checkpoints(self, session_id: str) -> List[Dict[str, Any]]:
        sdir = self._session_dir(session_id)
        manifests: List[Dict[str, Any]] = []
        for child in sorted(sdir.iterdir(), reverse=True):
            mf = child / "manifest.json"
            if mf.exists():
                try:
                    manifests.append(json.loads(mf.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue
        return manifests

    def rollback_last(self, session_id: str) -> Dict[str, Any]:
        """Restore the most recent non-rolled-back checkpoint for a session."""
        sdir = self._session_dir(session_id)
        for child in sorted(sdir.iterdir(), reverse=True):
            mf = child / "manifest.json"
            if not mf.exists():
                continue
            manifest = json.loads(mf.read_text(encoding="utf-8"))
            if manifest.get("rolled_back"):
                continue

            restored: List[str] = []
            removed: List[str] = []
            for entry in manifest.get("entries", []):
                rel = entry["rel_path"]
                dest = (self.workspace_dir / rel).resolve(strict=False)
                if dest != self.workspace_dir and self.workspace_dir not in dest.parents:
                    continue
                if entry.get("existed") and entry.get("backup_file"):
                    backup = child / "files" / entry["backup_file"]
                    if backup.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(backup), str(dest))
                        restored.append(rel)
                else:
                    if dest.exists() and dest.is_file():
                        dest.unlink()
                        removed.append(rel)

            manifest["rolled_back"] = True
            manifest["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
            mf.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return {
                "ok": True,
                "checkpoint_id": manifest["id"],
                "label": manifest.get("label", ""),
                "restored_files": restored,
                "removed_files": removed,
                "summary": (
                    f"Rolled back checkpoint '{manifest['id']}' ({manifest.get('label', 'write')}): "
                    f"restored {len(restored)} file(s), removed {len(removed)} new file(s)."
                ),
            }

        return {
            "ok": False,
            "error": "No available checkpoint to roll back in this session.",
        }
