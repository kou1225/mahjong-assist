"""麻雀ゲームごとの設定（牌画像・鳴きボタン・読み取り範囲）を管理するモジュール。"""

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Optional

DEFAULT_PROFILE_ID = "default"
DEFAULT_PROFILE_NAME = "デフォルト"


@dataclass(frozen=True)
class GameProfile:
    """1つの練習用麻雀ゲームに対応する保存先情報。"""

    id: str
    name: str
    templates_dir: Path
    scan_region_path: Path


class GameProfileStore:
    """複数の麻雀ゲームのプロファイルを読み書きするクラス。"""

    def __init__(
        self,
        data_dir: Path,
        default_templates_dir: Optional[Path] = None,
        default_region_path: Optional[Path] = None,
    ) -> None:
        self.data_dir = data_dir
        self.games_dir = data_dir / "games"
        self.meta_path = data_dir / "games.json"
        self._default_templates_dir = (
            default_templates_dir if default_templates_dir is not None else data_dir / "templates"
        )
        self._default_region_path = (
            default_region_path if default_region_path is not None else data_dir / "scan_region.json"
        )
        self._profiles: list[GameProfile] = []
        self._current_id: str = DEFAULT_PROFILE_ID
        self._load()

    def _make_profile(self, profile_id: str, name: str) -> GameProfile:
        if profile_id == DEFAULT_PROFILE_ID:
            return GameProfile(
                id=DEFAULT_PROFILE_ID,
                name=name,
                templates_dir=self._default_templates_dir,
                scan_region_path=self._default_region_path,
            )
        base = self.games_dir / profile_id
        return GameProfile(
            id=profile_id,
            name=name,
            templates_dir=base / "templates",
            scan_region_path=base / "scan_region.json",
        )

    def _load(self) -> None:
        default_name = DEFAULT_PROFILE_NAME
        profiles: list[GameProfile] = []
        current_id = DEFAULT_PROFILE_ID

        if self.meta_path.is_file():
            try:
                raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    saved_default = str(raw.get("default_name", "")).strip()
                    if saved_default:
                        default_name = saved_default
                    profiles = [self._make_profile(DEFAULT_PROFILE_ID, default_name)]
                    items = raw.get("profiles", [])
                    if isinstance(items, list):
                        seen_ids = {DEFAULT_PROFILE_ID}
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            pid = str(item.get("id", "")).strip()
                            pname = str(item.get("name", "")).strip()
                            if not pid or not pname or pid in seen_ids:
                                continue
                            if not pid.replace("_", "").isalnum():
                                continue
                            profiles.append(self._make_profile(pid, pname))
                            seen_ids.add(pid)
                    cand_current = str(raw.get("current", DEFAULT_PROFILE_ID)).strip()
                    if any(p.id == cand_current for p in profiles):
                        current_id = cand_current
            except Exception:
                # 壊れた games.json があっても安全にデフォルトのみで起動する
                profiles = [self._make_profile(DEFAULT_PROFILE_ID, DEFAULT_PROFILE_NAME)]
                current_id = DEFAULT_PROFILE_ID

        if not profiles:
            profiles = [self._make_profile(DEFAULT_PROFILE_ID, default_name)]

        self._profiles = profiles
        self._current_id = current_id

    def _save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        default_profile = next((p for p in self._profiles if p.id == DEFAULT_PROFILE_ID), None)
        payload = {
            "current": self._current_id,
            "default_name": default_profile.name if default_profile is not None else DEFAULT_PROFILE_NAME,
            "profiles": [
                {"id": p.id, "name": p.name}
                for p in self._profiles
                if p.id != DEFAULT_PROFILE_ID
            ],
        }
        self.meta_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_profiles(self) -> list[GameProfile]:
        return list(self._profiles)

    def get_current(self) -> GameProfile:
        for p in self._profiles:
            if p.id == self._current_id:
                return p
        return self._profiles[0]

    def select_profile(self, profile_id: str) -> GameProfile:
        for p in self._profiles:
            if p.id == profile_id:
                self._current_id = p.id
                self._save()
                return p
        raise ValueError("選んだゲームが見つかりません。")

    def _next_profile_id(self) -> str:
        existing = {p.id for p in self._profiles}
        n = 1
        while f"game_{n}" in existing:
            n += 1
        return f"game_{n}"

    def add_profile(self, name: str) -> GameProfile:
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("ゲーム名を入力してください。")
        if any(p.name == cleaned for p in self._profiles):
            raise ValueError(f"「{cleaned}」はすでに登録されています。")

        pid = self._next_profile_id()
        profile = self._make_profile(pid, cleaned)
        profile.templates_dir.mkdir(parents=True, exist_ok=True)
        self._profiles.append(profile)
        self._current_id = pid
        self._save()
        return profile

    def rename_profile(self, profile_id: str, new_name: str) -> GameProfile:
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("ゲーム名を入力してください。")
        if any(p.name == cleaned and p.id != profile_id for p in self._profiles):
            raise ValueError(f"「{cleaned}」はすでに使われています。")

        for idx, p in enumerate(self._profiles):
            if p.id == profile_id:
                updated = self._make_profile(p.id, cleaned)
                self._profiles[idx] = updated
                self._save()
                return updated
        raise ValueError("名前を変えるゲームが見つかりません。")

    def delete_profile(self, profile_id: str) -> GameProfile:
        if profile_id == DEFAULT_PROFILE_ID:
            raise ValueError(f"「{DEFAULT_PROFILE_NAME}」は消せません。")

        target = next((p for p in self._profiles if p.id == profile_id), None)
        if target is None:
            raise ValueError("消すゲームが見つかりません。")

        folder = self.games_dir / target.id
        if folder.exists():
            shutil.rmtree(folder)

        self._profiles = [p for p in self._profiles if p.id != profile_id]
        if self._current_id == profile_id:
            self._current_id = DEFAULT_PROFILE_ID
        self._save()
        return self.get_current()
