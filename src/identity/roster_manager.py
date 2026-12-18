"""Match-scoped team and player roster architecture backed by LocalStorageService."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)

ROSTER_SCHEMA_VERSION = "1.0.0"


class TeamRecord(BaseModel):
    schema_version: str = ROSTER_SCHEMA_VERSION
    team_id: str
    match_id: str
    team_name: str
    side: Optional[str] = None  # "team_a", "team_b", or None
    kit_info: Optional[str] = None
    reference_asset_ids: List[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class PlayerRecord(BaseModel):
    schema_version: str = ROSTER_SCHEMA_VERSION
    player_id: str
    match_id: str
    team_id: str
    player_name: str
    jersey_number: Optional[str] = None
    position: Optional[str] = None
    reference_asset_ids: List[str] = Field(default_factory=list)
    notes: Optional[str] = None
    status: str = "active"  # "active" | "archived"
    created_at: str
    updated_at: str


class JerseyConflict(BaseModel):
    team_id: str
    team_name: str
    jersey_number: str
    player_ids: List[str]
    player_names: List[str]
    severity: str = "warning"
    message: str


class RosterManifest(BaseModel):
    schema_version: str = ROSTER_SCHEMA_VERSION
    match_id: str
    updated_at: str
    teams: List[TeamRecord] = Field(default_factory=list)
    players: List[PlayerRecord] = Field(default_factory=list)
    jersey_conflicts: List[JerseyConflict] = Field(default_factory=list)


def _slug(val: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", val.strip().lower()).strip("_")
    return cleaned[:24] or "item"


class RosterManager:
    """Manages persistent teams & players inside matches/<MATCH_ID>/roster/."""

    def __init__(self, store: Optional[LocalStorageService] = None) -> None:
        self.store = store or get_local_store()

    def _roster_dir(self, match_id: str) -> Path:
        self.store.get_match(match_id)
        d = self.store.safe_resolve(Path("matches") / self.store.validate_identifier(match_id, "match_id") / "roster")
        (d / "teams").mkdir(parents=True, exist_ok=True)
        (d / "players").mkdir(parents=True, exist_ok=True)
        return d

    def _atomic_write(self, path: Path, model: BaseModel) -> None:
        self.store._atomic_write_model(path, model)

    def _read_model(self, path: Path, cls: type[BaseModel]) -> Any:
        return self.store._read_model(path, cls)

    def _validate_asset_ids(self, match_id: str, asset_ids: List[str]) -> List[str]:
        if not asset_ids:
            return []
        refs = {r["image_id"] for r in self.store.list_reference_images(match_id)}
        cleaned: List[str] = []
        seen: set[str] = set()
        for aid in asset_ids:
            if aid not in refs:
                raise StorageNotFoundError(
                    f"Reference asset '{aid}' does not exist in match '{match_id}'."
                )
            if aid not in seen:
                seen.add(aid)
                cleaned.append(aid)
        return cleaned

    def _compute_jersey_conflicts(
        self, teams: List[TeamRecord], players: List[PlayerRecord]
    ) -> List[JerseyConflict]:
        team_names = {t.team_id: t.team_name for t in teams}
        buckets: Dict[tuple[str, str], List[PlayerRecord]] = {}
        for p in players:
            if p.status != "active":
                continue
            jn = (p.jersey_number or "").strip()
            if not jn:
                continue
            buckets.setdefault((p.team_id, jn), []).append(p)

        conflicts: List[JerseyConflict] = []
        for (tid, jn), plist in sorted(buckets.items()):
            if len(plist) > 1:
                tname = team_names.get(tid, tid)
                conflicts.append(
                    JerseyConflict(
                        team_id=tid,
                        team_name=tname,
                        jersey_number=jn,
                        player_ids=[p.player_id for p in plist],
                        player_names=[p.player_name for p in plist],
                        message=(
                            f"Duplicate jersey #{jn} on {tname}: assigned to "
                            + ", ".join(f"{p.player_name} ({p.player_id})" for p in plist)
                            + ". Flagged for operator review (not auto-resolved)."
                        ),
                    )
                )
        return conflicts

    def _sync_manifest_and_knowledge(self, match_id: str) -> RosterManifest:
        r_dir = self._roster_dir(match_id)
        teams = [self._read_model(p, TeamRecord) for p in sorted((r_dir / "teams").glob("*.json"))]
        players = [self._read_model(p, PlayerRecord) for p in sorted((r_dir / "players").glob("*.json"))]
        conflicts = self._compute_jersey_conflicts(teams, players)
        manifest = RosterManifest(
            match_id=match_id,
            updated_at=_utc_now(),
            teams=teams,
            players=players,
            jersey_conflicts=conflicts,
        )
        self._atomic_write(r_dir / "roster.json", manifest)

        # Backward-compatible sync with operator_knowledge.json
        active_players = [
            {
                "player_id": p.player_id,
                "team_id": p.team_id,
                "name": p.player_name,
                "jersey_number": p.jersey_number,
                "position": p.position,
                "reference_asset_ids": list(p.reference_asset_ids),
                "status": p.status,
            }
            for p in players
            if p.status == "active"
        ]
        try:
            self.store.save_operator_knowledge(match_id, roster=active_players if active_players else [])
        except Exception:
            pass
        return manifest

    def ensure_default_teams(self, match_id: str) -> RosterManifest:
        """Create default Team A / Team B records from match.json only if roster has no teams yet."""
        r_dir = self._roster_dir(match_id)
        existing_teams = list((r_dir / "teams").glob("*.json"))
        if not existing_teams:
            m = self.store.get_match(match_id)
            now = _utc_now()
            ta = TeamRecord(
                team_id=f"team_a_{_slug(m.team_a)}",
                match_id=match_id,
                team_name=m.team_a,
                side="team_a",
                created_at=now,
                updated_at=now,
            )
            tb = TeamRecord(
                team_id=f"team_b_{_slug(m.team_b)}",
                match_id=match_id,
                team_name=m.team_b,
                side="team_b",
                created_at=now,
                updated_at=now,
            )
            self._atomic_write(r_dir / "teams" / f"{ta.team_id}.json", ta)
            self._atomic_write(r_dir / "teams" / f"{tb.team_id}.json", tb)
        return self._sync_manifest_and_knowledge(match_id)

    def get_roster(self, match_id: str, *, auto_init_teams: bool = True) -> RosterManifest:
        """Authorised roster entry point: may initialise default teams and re-sync roster.json/knowledge.

        Identity read paths must use :meth:`read_roster`, which never writes.
        """
        if auto_init_teams:
            return self.ensure_default_teams(match_id)
        return self._sync_manifest_and_knowledge(match_id)

    def read_roster(self, match_id: str) -> RosterManifest:
        """Side-effect-free roster view for read paths.

        Never creates directories, team records, roster.json or operator knowledge, and never marks
        preprocessing stale. When no team records exist yet, the default Team A / Team B records that
        :meth:`ensure_default_teams` would create are returned in memory only (same deterministic IDs).
        """
        match = self.store.get_match(match_id)
        clean = self.store.validate_identifier(match_id, "match_id")
        r_dir = self.store.safe_resolve(Path("matches") / clean / "roster")

        def _records(sub: str, cls: type[BaseModel]) -> List[Any]:
            root = r_dir / sub
            if not root.is_dir():
                return []
            return [
                self._read_model(path, cls)
                for path in sorted(root.glob("*.json"))
                if path.resolve().is_relative_to(root.resolve())
            ]

        teams: List[TeamRecord] = _records("teams", TeamRecord)
        players: List[PlayerRecord] = _records("players", PlayerRecord)
        if not teams:
            created = match.created_at
            teams = [
                TeamRecord(team_id=f"team_a_{_slug(match.team_a)}", match_id=match_id, team_name=match.team_a,
                           side="team_a", created_at=created, updated_at=created),
                TeamRecord(team_id=f"team_b_{_slug(match.team_b)}", match_id=match_id, team_name=match.team_b,
                           side="team_b", created_at=created, updated_at=created),
            ]
        updated_at = max([r.updated_at for r in (*teams, *players)] or [_utc_now()])
        return RosterManifest(
            match_id=match_id,
            updated_at=updated_at,
            teams=teams,
            players=players,
            jersey_conflicts=self._compute_jersey_conflicts(teams, players),
        )

    def list_teams(self, match_id: str) -> List[TeamRecord]:
        return self.get_roster(match_id).teams

    def get_team(self, match_id: str, team_id: str) -> TeamRecord:
        clean_t = self.store.validate_identifier(team_id, "team_id")
        r_dir = self._roster_dir(match_id)
        p = r_dir / "teams" / f"{clean_t}.json"
        if not p.is_file():
            raise StorageNotFoundError(f"Team '{clean_t}' not found in match '{match_id}'.")
        return self._read_model(p, TeamRecord)

    def create_team(
        self,
        match_id: str,
        *,
        team_name: str,
        side: Optional[str] = None,
        kit_info: Optional[str] = None,
        reference_asset_ids: Optional[List[str]] = None,
        team_id: Optional[str] = None,
    ) -> TeamRecord:
        if not team_name or not team_name.strip():
            raise StorageValidationError("team_name cannot be empty.")
        if side is not None and side not in {"team_a", "team_b", ""}:
            raise StorageValidationError("side must be 'team_a', 'team_b', or omitted.")
        r_dir = self._roster_dir(match_id)
        t_id = self.store.validate_identifier(
            team_id or f"team_{_slug(team_name)}_{uuid.uuid4().hex[:6]}", "team_id"
        )
        t_path = r_dir / "teams" / f"{t_id}.json"
        if t_path.exists():
            raise StorageConflictError(f"Team '{t_id}' already exists in match '{match_id}'.")
        valid_refs = self._validate_asset_ids(match_id, list(reference_asset_ids or []))
        now = _utc_now()
        rec = TeamRecord(
            team_id=t_id,
            match_id=match_id,
            team_name=team_name.strip(),
            side=side or None,
            kit_info=kit_info.strip() if kit_info else None,
            reference_asset_ids=valid_refs,
            created_at=now,
            updated_at=now,
        )
        self._atomic_write(t_path, rec)
        self._sync_manifest_and_knowledge(match_id)
        return rec

    def update_team(
        self,
        match_id: str,
        team_id: str,
        *,
        team_name: Optional[str] = None,
        side: Optional[str] = None,
        kit_info: Optional[str] = None,
        reference_asset_ids: Optional[List[str]] = None,
    ) -> TeamRecord:
        # Authorised write (Phase 9A, D18 follow-up): read-only GETs return the default Team A / Team B in memory
        # until something persists them, so a write that edits one of them initialises the roster first.
        self.ensure_default_teams(match_id)
        rec = self.get_team(match_id, team_id)
        if team_name is not None:
            if not team_name.strip():
                raise StorageValidationError("team_name cannot be empty.")
            rec.team_name = team_name.strip()
        if side is not None:
            if side not in {"team_a", "team_b", ""}:
                raise StorageValidationError("side must be 'team_a', 'team_b', or empty.")
            rec.side = side or None
        if kit_info is not None:
            rec.kit_info = kit_info.strip() or None
        if reference_asset_ids is not None:
            rec.reference_asset_ids = self._validate_asset_ids(match_id, reference_asset_ids)
        rec.updated_at = _utc_now()
        r_dir = self._roster_dir(match_id)
        self._atomic_write(r_dir / "teams" / f"{rec.team_id}.json", rec)
        self._sync_manifest_and_knowledge(match_id)
        return rec

    def list_players(
        self,
        match_id: str,
        *,
        team_id: Optional[str] = None,
        include_archived: bool = False,
    ) -> List[PlayerRecord]:
        manifest = self.get_roster(match_id)
        items = manifest.players
        if team_id:
            items = [p for p in items if p.team_id == team_id]
        if not include_archived:
            items = [p for p in items if p.status == "active"]
        return items

    def get_player(self, match_id: str, player_id: str) -> PlayerRecord:
        clean_p = self.store.validate_identifier(player_id, "player_id")
        r_dir = self._roster_dir(match_id)
        p_path = r_dir / "players" / f"{clean_p}.json"
        if not p_path.is_file():
            raise StorageNotFoundError(f"Player '{clean_p}' not found in match '{match_id}'.")
        return self._read_model(p_path, PlayerRecord)

    def read_active_players(self, match_id: str) -> List[PlayerRecord]:
        """Read roster records without initializing teams or rewriting operator knowledge."""
        clean = self.store.validate_identifier(match_id, "match_id")
        root = self.store.safe_resolve(Path("matches") / clean / "roster" / "players")
        players = [self._read_model(path, PlayerRecord) for path in sorted(root.glob("*.json"))
                   if path.resolve().is_relative_to(root)]
        return [player for player in players if player.match_id == match_id and player.status == "active"]

    def create_player(
        self,
        match_id: str,
        *,
        team_id: str,
        player_name: str,
        jersey_number: Optional[str] = None,
        position: Optional[str] = None,
        reference_asset_ids: Optional[List[str]] = None,
        notes: Optional[str] = None,
        player_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_default_teams(match_id)
        self.get_team(match_id, team_id)  # validates team exists
        if not player_name or not player_name.strip():
            raise StorageValidationError("player_name cannot be empty.")
        r_dir = self._roster_dir(match_id)
        p_id = self.store.validate_identifier(
            player_id or f"plr_{_slug(player_name)}_{uuid.uuid4().hex[:6]}", "player_id"
        )
        p_path = r_dir / "players" / f"{p_id}.json"
        if p_path.exists():
            raise StorageConflictError(f"Player ID '{p_id}' already exists in match '{match_id}'.")
        valid_refs = self._validate_asset_ids(match_id, list(reference_asset_ids or []))
        now = _utc_now()
        rec = PlayerRecord(
            player_id=p_id,
            match_id=match_id,
            team_id=team_id,
            player_name=player_name.strip(),
            jersey_number=str(jersey_number).strip() if jersey_number is not None and str(jersey_number).strip() else None,
            position=position.strip() if position and position.strip() else None,
            reference_asset_ids=valid_refs,
            notes=notes.strip() if notes and notes.strip() else None,
            status="active",
            created_at=now,
            updated_at=now,
        )
        self._atomic_write(p_path, rec)
        manifest = self._sync_manifest_and_knowledge(match_id)
        conflicts = [c.model_dump(mode="json") for c in manifest.jersey_conflicts if p_id in c.player_ids]
        return {"player": rec.model_dump(mode="json"), "jersey_conflicts": conflicts}

    def update_player(
        self,
        match_id: str,
        player_id: str,
        *,
        team_id: Optional[str] = None,
        player_name: Optional[str] = None,
        jersey_number: Optional[str] = None,
        position: Optional[str] = None,
        reference_asset_ids: Optional[List[str]] = None,
        notes: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec = self.get_player(match_id, player_id)
        if team_id is not None:
            self.ensure_default_teams(match_id)   # authorised write: persist in-memory default teams (D18)
            self.get_team(match_id, team_id)
            rec.team_id = team_id
        if player_name is not None:
            if not player_name.strip():
                raise StorageValidationError("player_name cannot be empty.")
            rec.player_name = player_name.strip()
        if jersey_number is not None:
            rec.jersey_number = str(jersey_number).strip() or None
        if position is not None:
            rec.position = position.strip() or None
        if reference_asset_ids is not None:
            rec.reference_asset_ids = self._validate_asset_ids(match_id, reference_asset_ids)
        if notes is not None:
            rec.notes = notes.strip() or None
        if status is not None:
            if status not in {"active", "archived"}:
                raise StorageValidationError("status must be 'active' or 'archived'.")
            rec.status = status
        rec.updated_at = _utc_now()
        r_dir = self._roster_dir(match_id)
        self._atomic_write(r_dir / "players" / f"{rec.player_id}.json", rec)
        manifest = self._sync_manifest_and_knowledge(match_id)
        conflicts = [c.model_dump(mode="json") for c in manifest.jersey_conflicts if rec.player_id in c.player_ids]
        return {"player": rec.model_dump(mode="json"), "jersey_conflicts": conflicts}

    def associate_reference(self, match_id: str, player_id: str, asset_id: str) -> Dict[str, Any]:
        rec = self.get_player(match_id, player_id)
        self._validate_asset_ids(match_id, [asset_id])
        refs = list(rec.reference_asset_ids)
        if asset_id not in refs:
            refs.append(asset_id)
        return self.update_player(match_id, player_id, reference_asset_ids=refs)

    def archive_player(self, match_id: str, player_id: str) -> Dict[str, Any]:
        """Archive player without destroying review history."""
        return self.update_player(match_id, player_id, status="archived")
