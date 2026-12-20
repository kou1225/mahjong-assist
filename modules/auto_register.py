"""牌画像の自動登録ロジック（AI一括登録・プレイ中自動保存の共通処理）。

すでに登録済みの牌画像は原則として上書きせず、未登録の牌だけを追加保存します。
Windowsの日本語を含むフォルダ名でも確実に保存できるよう、
cv2.imwrite ではなく cv2.imencode + Path.write_bytes を使います。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from modules.tile_recognizer import DetectedTile
from tiles import TILE_BY_CODE

# プレイ中の自動登録で使う確信度の下限（実スクショで誤読 6m->3m が 0.741 だったため少し高めに設定）
AUTO_REGISTER_MIN_SCORE = 0.78
MIN_TILE_SIDE = 8


@dataclass
class AutoTileCandidate:
    """一括登録ダイアログに表示する1枚分の候補情報。"""

    code: str
    rect: tuple[int, int, int, int]  # 画像内座標 (x, y, width, height)
    score: float
    crop_bgr: np.ndarray
    already_registered: bool
    default_checked: bool
    status_note: str


def save_tile_template(
    templates_dir: Path,
    code: str,
    crop_bgr: np.ndarray,
    overwrite: bool = False,
) -> bool:
    """牌画像を templates_dir/{code}.png として保存する。

    Returns:
        実際に保存できたら True（すでに存在して overwrite=False の場合や不正画像は False）。
    """
    if code not in TILE_BY_CODE:
        return False
    if crop_bgr is None or crop_bgr.size == 0:
        return False
    h, w = crop_bgr.shape[:2]
    if h < MIN_TILE_SIDE or w < MIN_TILE_SIDE:
        return False

    save_path = templates_dir / f"{code}.png"
    if not overwrite and save_path.exists():
        return False

    ok, encoded = cv2.imencode(".png", crop_bgr)
    if not ok:
        return False

    templates_dir.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(encoded.tobytes())
    return True


def crop_tile_from_image(
    image_bgr: np.ndarray,
    rect: tuple[int, int, int, int],
    offset_x: int = 0,
    offset_y: int = 0,
    target_height_range: Optional[tuple[float, float]] = None,
) -> Optional[np.ndarray]:
    """画面画像から指定の牌枠を切り抜く。

    target_height_range が指定されている場合は、縦方向のブレだけ中央基準で
    [min_h, max_h] の範囲に収めます（横幅は隣の牌を巻き込まないよう変更しません）。
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    img_h, img_w = image_bgr.shape[:2]
    rx, ry, rw, rh = rect
    lx = float(rx - offset_x)
    ly = float(ry - offset_y)
    w = float(rw)
    h = float(rh)

    if target_height_range is not None:
        min_h, max_h = target_height_range
        if min_h > 0 and max_h >= min_h:
            if h < min_h:
                cy = ly + h / 2.0
                h = min_h
                ly = cy - h / 2.0
            elif h > max_h:
                cy = ly + h / 2.0
                h = max_h
                ly = cy - h / 2.0

    x1 = max(0, min(img_w, int(round(lx))))
    y1 = max(0, min(img_h, int(round(ly))))
    x2 = max(0, min(img_w, int(round(lx + w))))
    y2 = max(0, min(img_h, int(round(ly + h))))

    if (x2 - x1) < MIN_TILE_SIDE or (y2 - y1) < MIN_TILE_SIDE:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def _hand_height_range(tiles: list[DetectedTile]) -> Optional[tuple[float, float]]:
    if len(tiles) < 3:
        return None
    median_h = float(np.median([t.height for t in tiles]))
    if median_h <= 0:
        return None
    return (median_h * 0.92, median_h * 1.08)


def build_batch_candidates(
    image_bgr: np.ndarray,
    tiles: list[DetectedTile],
    templates_dir: Path,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[AutoTileCandidate]:
    """AI検出結果から、一括登録ダイアログ用の候補一覧を左から順に作成する。"""
    height_range = _hand_height_range(tiles)
    valid_items: list[tuple[DetectedTile, tuple[int, int, int, int], np.ndarray]] = []
    for tile in sorted(tiles, key=lambda t: t.x):
        if tile.code not in TILE_BY_CODE:
            continue
        crop = crop_tile_from_image(
            image_bgr,
            (tile.x, tile.y, tile.width, tile.height),
            offset_x=offset_x,
            offset_y=offset_y,
            target_height_range=height_range,
        )
        if crop is None:
            continue
        local_rect = (tile.x - offset_x, tile.y - offset_y, tile.width, tile.height)
        valid_items.append((tile, local_rect, crop))

    best_idx_by_code: dict[str, int] = {}
    for idx, (tile, _rect, _crop) in enumerate(valid_items):
        prev_idx = best_idx_by_code.get(tile.code)
        if prev_idx is None or tile.score > valid_items[prev_idx][0].score:
            best_idx_by_code[tile.code] = idx

    candidates: list[AutoTileCandidate] = []
    for idx, (tile, local_rect, crop) in enumerate(valid_items):
        already_registered = (templates_dir / f"{tile.code}.png").is_file()
        if already_registered:
            default_checked = False
            status_note = "登録済み"
        elif best_idx_by_code.get(tile.code) == idx:
            default_checked = True
            status_note = "未登録"
        else:
            default_checked = False
            status_note = "同じ牌あり"
        candidates.append(
            AutoTileCandidate(
                code=tile.code,
                rect=local_rect,
                score=tile.score,
                crop_bgr=crop,
                already_registered=already_registered,
                default_checked=default_checked,
                status_note=status_note,
            )
        )
    return candidates


def auto_register_from_tiles(
    image_bgr: np.ndarray,
    tiles: list[DetectedTile],
    templates_dir: Path,
    offset_x: int = 0,
    offset_y: int = 0,
    min_score: float = AUTO_REGISTER_MIN_SCORE,
) -> list[str]:
    """確信度が高い未登録の牌だけを自動保存する（登録済みは上書きしない）。"""
    height_range = _hand_height_range(tiles)
    candidates = [t for t in tiles if t.code in TILE_BY_CODE and t.score >= min_score]
    candidates.sort(key=lambda t: t.score, reverse=True)

    saved_codes: list[str] = []
    seen_codes: set[str] = set()
    for tile in candidates:
        if tile.code in seen_codes:
            continue
        if (templates_dir / f"{tile.code}.png").exists():
            continue
        crop = crop_tile_from_image(
            image_bgr,
            (tile.x, tile.y, tile.width, tile.height),
            offset_x=offset_x,
            offset_y=offset_y,
            target_height_range=height_range,
        )
        if crop is None:
            continue
        if save_tile_template(templates_dir, tile.code, crop, overwrite=False):
            saved_codes.append(tile.code)
            seen_codes.add(tile.code)
    return saved_codes


def auto_register_verified_slots(
    image_bgr: np.ndarray,
    verified_items: list[tuple[str, tuple[int, int, int, int]]],
    templates_dir: Path,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[str]:
    """ユーザーが手で直した未登録の牌を自動保存する（登録済みは上書きしない）。"""
    saved_codes: list[str] = []
    seen_codes: set[str] = set()
    for code, rect in verified_items:
        if code not in TILE_BY_CODE or code in seen_codes:
            continue
        if (templates_dir / f"{code}.png").exists():
            continue
        crop = crop_tile_from_image(
            image_bgr,
            rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if crop is None:
            continue
        if save_tile_template(templates_dir, code, crop, overwrite=False):
            saved_codes.append(code)
            seen_codes.add(code)
    return saved_codes
