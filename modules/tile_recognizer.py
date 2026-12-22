"""③ 牌の読み取りモジュール（OpenCVのテンプレートマッチングを使用）。

画面全体から登録済みの牌を探したあと、
「同じ高さ・同じ大きさで横に並んだ牌の列」を手牌として選びます。
これで捨て牌（河）や、似た模様への誤反応を手牌に混ぜないようにしています。
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
from typing import Optional

import cv2
import numpy as np

from modules.screen_capture import CapturedScreen
from tiles import TILE_BY_CODE

# 牌を登録したときと画面の大きさが違う場合に試す倍率（1.0を最初に試す）
FALLBACK_SCALES = (0.9, 1.1, 0.8, 1.25, 0.7, 1.4, 0.6, 1.6, 0.5)
# 倍率1.0の手牌の列がこの枚数より少ないときだけ、ほかの倍率も試す
MIN_ROW_FOR_SCALE_1 = 8
# 粗い探索で使う縮小率と、候補を残す一致度の下げ幅
COARSE_FACTOR = 0.5
COARSE_MIN_SIDE = 16
COARSE_MARGIN = 0.15
REFINE_RADIUS = 3
# 2枚の重なりがこれ以上なら、一致度の低い方を消す
OVERLAP_LIMIT = 0.3
# 手牌の枚数が足りないとき、段階的に少しだけゆるめて再確認するしきい値
LOOSE_THRESHOLDS = (0.78, 0.72)
_VALID_HAND_COUNTS = (2, 4, 5, 7, 8, 10, 11, 13, 14)

# 前回うまく読めた倍率（ソフトを閉じるまで覚えておき、次は最初に試す）
_last_good_scale = 1.0

_DirSignature = tuple[tuple[str, int, int], ...]
_ScaledEntry = dict[str, tuple[np.ndarray, Optional[np.ndarray]]]
_MAX_SCALED_CACHE_ENTRIES = 24

_cache_lock = threading.Lock()
_template_cache: dict[Path, tuple[_DirSignature, dict[str, np.ndarray]]] = {}
_scaled_cache: dict[tuple[Path, _DirSignature, float], _ScaledEntry] = {}
_last_hand_band: dict[tuple[Path, int, int], tuple[int, int]] = {}
_match_pool: Optional[ThreadPoolExecutor] = None


def _get_match_pool() -> ThreadPoolExecutor:
    """テンプレート照合用の再利用スレッドプールを返す。"""
    global _match_pool
    with _cache_lock:
        if _match_pool is None:
            _match_pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        return _match_pool


def clear_template_caches() -> None:
    """登録画像・倍率・手牌位置のキャッシュを初期化する。"""
    global _last_good_scale
    with _cache_lock:
        _template_cache.clear()
        _scaled_cache.clear()
        _last_hand_band.clear()
        _last_good_scale = 1.0


def _compute_dir_signature(templates_dir: Path) -> _DirSignature:
    entries: list[tuple[str, int, int]] = []
    for path in templates_dir.glob("*.png"):
        if path.stem not in TILE_BY_CODE:
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        entries.append((path.name, st.st_mtime_ns, st.st_size))
    entries.sort()
    return tuple(entries)


def _load_templates_with_sig(templates_dir: Path) -> tuple[Path, _DirSignature, dict[str, np.ndarray]]:
    resolved = templates_dir.resolve()
    if not resolved.exists():
        return resolved, (), {}

    signature = _compute_dir_signature(resolved)
    with _cache_lock:
        cached = _template_cache.get(resolved)
        if cached is not None and cached[0] == signature:
            return resolved, signature, cached[1]

    templates: dict[str, np.ndarray] = {}
    for name, _mtime, _size in signature:
        path = resolved / name
        code = path.stem
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        if not raw_bytes:
            continue
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is not None:
            templates[code] = image

    with _cache_lock:
        _template_cache[resolved] = (signature, templates)
        # 更新があったフォルダの古い縮小キャッシュは捨てる
        stale = [k for k in _scaled_cache if k[0] == resolved and k[1] != signature]
        for k in stale:
            _scaled_cache.pop(k, None)
    return resolved, signature, templates


def _make_small_template(template_bgr: np.ndarray) -> Optional[np.ndarray]:
    tpl_h, tpl_w = template_bgr.shape[:2]
    if tpl_h == 0 or tpl_w == 0 or min(tpl_h, tpl_w) * COARSE_FACTOR < COARSE_MIN_SIDE:
        return None
    return cv2.resize(
        template_bgr,
        (max(1, int(round(tpl_w * COARSE_FACTOR))), max(1, int(round(tpl_h * COARSE_FACTOR)))),
        interpolation=cv2.INTER_AREA,
    )


def _get_scaled_templates(
    resolved_dir: Path,
    signature: _DirSignature,
    templates: dict[str, np.ndarray],
    scale: float,
) -> _ScaledEntry:
    key = (resolved_dir, signature, scale)
    with _cache_lock:
        cached = _scaled_cache.get(key)
        if cached is not None:
            return cached

    entry: _ScaledEntry = {}
    for code, template in templates.items():
        if scale != 1.0:
            h, w = template.shape[:2]
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            scaled_tpl = cv2.resize(template, new_size, interpolation=interp)
        else:
            scaled_tpl = template
        entry[code] = (scaled_tpl, _make_small_template(scaled_tpl))

    with _cache_lock:
        while len(_scaled_cache) >= _MAX_SCALED_CACHE_ENTRIES:
            oldest_key = next(iter(_scaled_cache))
            _scaled_cache.pop(oldest_key, None)
        _scaled_cache[key] = entry
    return entry


@dataclass
class DetectedTile:
    """画面から見つけた1枚の牌の情報。"""

    code: str    # 牌コード（例: "1m", "0p"）
    x: int       # 画面上の左上X座標（モニターのオフセット加算済み）
    y: int       # 画面上の左上Y座標（モニターのオフセット加算済み）
    width: int   # 牌の幅（ピクセル）
    height: int  # 牌の高さ（ピクセル）
    score: float # 一致度（0.0〜1.0、高いほど似ている）


@dataclass
class HandReading:
    """手牌の読み取り結果。"""

    tiles: list[DetectedTile]
    scale: float = 1.0       # 登録した牌に対する画面の大きさの倍率
    side_tiles: int = 0      # 手牌の右に離れて並んでいた牌（鳴いた牌とみなして外した）の枚数
    other_tiles: int = 0     # 手牌の列以外で見つかった牌（河など）の枚数
    all_found: list[DetectedTile] = field(default_factory=list)


def load_templates(templates_dir: Path) -> dict[str, np.ndarray]:
    """保存済みの牌画像（BGRカラー）を読み込む（更新時のみ再読み込みするキャッシュ付き）。

    Windowsの日本語を含むフォルダ名でも確実に読めるよう、
    cv2.imread ではなく bytes 読み込み + cv2.imdecode を使う。
    また、赤ドラと通常の5を見分けるためグレースケールにはしない。
    """
    _resolved, _sig, templates = _load_templates_with_sig(templates_dir)
    return dict(templates)


def _overlap_ratio(a: DetectedTile, b: DetectedTile) -> float:
    """2枚の重なった面積を、小さい方の面積で割った値（0〜1）。"""
    ix = max(0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
    iy = max(0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
    inter = ix * iy
    if inter == 0:
        return 0.0
    smaller = min(a.width * a.height, b.width * b.height)
    return inter / smaller if smaller > 0 else 0.0


def _apply_nms(
    candidates: list[DetectedTile],
    overlap_threshold: float = OVERLAP_LIMIT,
    limit: Optional[int] = None,
) -> list[DetectedTile]:
    """一致度が高い順に並べて、重なった候補を除外する。

    2枚の牌にまたがる位置の誤検出（例: 1萬と2萬の間に2索が出る）も消せるよう、
    「小さい方の面積に対する重なり」で判定する。
    """
    ordered = sorted(candidates, key=lambda t: t.score, reverse=True)
    selected: list[DetectedTile] = []
    for cand in ordered:
        if any(_overlap_ratio(cand, kept) >= overlap_threshold for kept in selected):
            continue
        selected.append(cand)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def _local_peaks(
    result: np.ndarray,
    threshold: float,
    limit: int,
    tpl_w: int,
    tpl_h: int,
) -> list[tuple[int, int, float]]:
    """一致度の地図から、しきい値以上の山の頂上だけを取り出す。"""
    if result.size == 0:
        return []
    kernel_w = max(3, (tpl_w // 2) | 1)
    kernel_h = max(3, (tpl_h // 2) | 1)
    dilated = cv2.dilate(result, np.ones((kernel_h, kernel_w), np.uint8))
    mask = (result >= threshold) & (result >= dilated)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []
    scores = result[ys, xs]
    if scores.size > limit:
        top = np.argpartition(scores, -limit)[-limit:]
        ys, xs, scores = ys[top], xs[top], scores[top]
    return [
        (int(x), int(y), float(s))
        for x, y, s in zip(xs.tolist(), ys.tolist(), scores.tolist())
    ]


def _find_one_template(
    screen_bgr: np.ndarray,
    screen_coarse: np.ndarray,
    template_bgr: np.ndarray,
    code: str,
    threshold: float,
    max_candidates: int,
    small_tpl: Optional[np.ndarray] = None,
) -> list[DetectedTile]:
    """1種類の牌を画面から探す（縮小画像で候補を出し、元の大きさで確かめる）。"""
    tpl_h, tpl_w = template_bgr.shape[:2]
    scr_h, scr_w = screen_bgr.shape[:2]
    if tpl_h == 0 or tpl_w == 0 or tpl_h > scr_h or tpl_w > scr_w:
        return []

    found: list[DetectedTile] = []

    if min(tpl_h, tpl_w) * COARSE_FACTOR < COARSE_MIN_SIDE:
        # 牌が小さいときは縮小せずにそのまま探す
        result = cv2.matchTemplate(screen_bgr, template_bgr, cv2.TM_CCOEFF_NORMED)
        for x, y, score in _local_peaks(result, threshold, max_candidates, tpl_w, tpl_h):
            found.append(DetectedTile(code, x, y, tpl_w, tpl_h, score))
        return found

    if small_tpl is None:
        small_tpl = cv2.resize(
            template_bgr,
            (max(1, int(round(tpl_w * COARSE_FACTOR))), max(1, int(round(tpl_h * COARSE_FACTOR)))),
            interpolation=cv2.INTER_AREA,
        )
    if small_tpl.shape[0] > screen_coarse.shape[0] or small_tpl.shape[1] > screen_coarse.shape[1]:
        return []
    coarse = cv2.matchTemplate(screen_coarse, small_tpl, cv2.TM_CCOEFF_NORMED)
    coarse_points = _local_peaks(
        coarse,
        threshold - COARSE_MARGIN,
        max_candidates,
        small_tpl.shape[1],
        small_tpl.shape[0],
    )

    for cx, cy, _score in coarse_points:
        # 元の大きさの画面で、候補のまわり数ピクセルを細かく調べ直す
        fx = int(round(cx / COARSE_FACTOR))
        fy = int(round(cy / COARSE_FACTOR))
        x0 = max(0, fx - REFINE_RADIUS)
        y0 = max(0, fy - REFINE_RADIUS)
        x1 = min(scr_w, fx + tpl_w + REFINE_RADIUS)
        y1 = min(scr_h, fy + tpl_h + REFINE_RADIUS)
        if x1 - x0 < tpl_w or y1 - y0 < tpl_h:
            continue
        region = screen_bgr[y0:y1, x0:x1]
        fine = cv2.matchTemplate(region, template_bgr, cv2.TM_CCOEFF_NORMED)
        _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(fine)
        if max_v >= threshold:
            found.append(
                DetectedTile(code, x0 + max_l[0], y0 + max_l[1], tpl_w, tpl_h, float(max_v))
            )
    return found


def _find_all(
    target_bgr: np.ndarray,
    templates: dict[str, np.ndarray],
    scale: float,
    threshold: float,
    max_per_template: int,
    pre_scaled: Optional[_ScaledEntry] = None,
) -> list[DetectedTile]:
    """全種類の牌を探して、重なりを除いた一覧を返す（座標は target_bgr 基準）。"""
    coarse = cv2.resize(
        target_bgr,
        None,
        fx=COARSE_FACTOR,
        fy=COARSE_FACTOR,
        interpolation=cv2.INTER_AREA,
    )

    items: list[tuple[str, np.ndarray, Optional[np.ndarray]]] = []
    if pre_scaled is not None:
        for code, (scaled_tpl, small_tpl) in pre_scaled.items():
            items.append((code, scaled_tpl, small_tpl))
    else:
        for code, template in templates.items():
            if scale != 1.0:
                h, w = template.shape[:2]
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                template = cv2.resize(template, new_size, interpolation=interp)
            items.append((code, template, _make_small_template(template)))

    def _match_one(item: tuple[str, np.ndarray, Optional[np.ndarray]]) -> list[DetectedTile]:
        code, scaled_tpl, small_tpl = item
        found = _find_one_template(
            target_bgr,
            coarse,
            scaled_tpl,
            code,
            threshold,
            max_candidates=max_per_template * 4,
            small_tpl=small_tpl,
        )
        return _apply_nms(found, limit=max_per_template)

    candidates: list[DetectedTile] = []
    if len(items) >= 4:
        for sub in _get_match_pool().map(_match_one, items):
            candidates.extend(sub)
    else:
        for item in items:
            candidates.extend(_match_one(item))
    return _apply_nms(candidates)


def _group_rows(tiles: list[DetectedTile]) -> list[list[DetectedTile]]:
    """同じ高さ・同じ大きさで並んだ牌ごとの列に分ける。"""
    rows: list[list[DetectedTile]] = []
    for tile in sorted(tiles, key=lambda t: t.y + t.height / 2):
        center = tile.y + tile.height / 2
        for row in rows:
            ref = row[0]
            row_center = sum(t.y + t.height / 2 for t in row) / len(row)
            same_line = abs(center - row_center) <= ref.height * 0.35
            same_size = 0.85 <= tile.height / max(1, ref.height) <= 1.18
            if same_line and same_size:
                row.append(tile)
                break
        else:
            rows.append([tile])
    for row in rows:
        row.sort(key=lambda t: t.x)
    return rows


def _counts_fit_melds(left_len: int, right_len: int) -> bool:
    """左の手牌の枚数と右の牌の枚数が、鳴いた組（1組3〜4枚）の数に合うか。

    横向きの牌を読み落とすことがあるので、1組につき2枚残っていれば合うとみなす。
    右に引いてきた牌（ツモ牌）が1枚まじっていても合うように、1枚多い場合も見る。
    """
    for extra in (0, 1):
        r = right_len - extra
        if r < 1:
            continue
        for full in (13, 14 - extra):
            melds, rest = divmod(full - left_len, 3)
            if rest != 0 or melds < 1 or r > 4 * melds:
                continue
            if r >= 2 * melds:
                return True
    return False


def _single_is_tsumo(left_len: int, rest_len: int) -> bool:
    """手牌のすぐ右に1枚だけ離れた牌が、引いてきた牌（ツモ牌）かどうかを枚数から決める。

    鳴いた組の横向きの1枚を読み落とすと、残りの1枚がツモ牌に見えることがある。
    - 手牌が 11・8・5・2 枚なら、もう自分の番の枚数なので、離れた牌は鳴いた牌。
    - 手牌が 10・7・4・1 枚なら、さらに右の牌が鳴いた組の数に合うとき（1組につき2〜4枚）だけツモ牌。
    """
    if left_len in (11, 8, 5, 2):
        return False
    if left_len in (10, 7, 4, 1):
        melds = (13 - left_len) // 3
        return 2 * melds <= rest_len <= 4 * melds
    return True


def _split_hand_and_side(row: list[DetectedTile]) -> tuple[list[DetectedTile], int]:
    """列を、くっついて並んだかたまりに分け、手牌（＋離れたツモ牌1枚）を選ぶ。

    手牌は列のいちばん左のかたまり。すぐ右に1枚だけ離れた牌は引いてきた牌（ツモ牌）。
    それより右に離れて並ぶ牌（鳴いた牌など）は手牌に入れず、その枚数を返す。
    """
    gaps = [tile.x - (prev.x + prev.width) for prev, tile in zip(row, row[1:])]
    usual_gap = float(np.median(gaps)) if gaps else 0.0
    groups: list[list[DetectedTile]] = [[row[0]]]
    for prev, tile, gap in zip(row, row[1:], gaps):
        if gap > max(0.0, usual_gap) + prev.width * 0.15:
            groups.append([tile])
        else:
            groups[-1].append(tile)

    # 手牌の途中の牌を読み落としてできたすき間で、手牌を2つに切らないようにする。
    # 右の牌が鳴いた組の数に合わないうちは、右のかたまりも手牌につなげる。
    first = 1
    while first < len(groups):
        left_len = sum(len(g) for g in groups[:first])
        right_len = sum(len(g) for g in groups[first:])
        if left_len >= 13 or _counts_fit_melds(left_len, right_len):
            break
        first += 1
    groups = [[t for g in groups[:first] for t in g]] + groups[first:]

    hand = list(groups[0])
    used = 1
    if len(groups) > 1 and len(groups[1]) == 1:
        last = hand[-1]
        gap = groups[1][0].x - (last.x + last.width)
        rest = sum(len(g) for g in groups[2:])
        if gap <= last.width * 1.2 and _single_is_tsumo(len(hand), rest):
            hand.extend(groups[1])
            used = 2

    side = sum(len(g) for g in groups[used:])
    return hand, side


def absorb_lifted_tiles(
    hand: list[DetectedTile],
    all_tiles: list[DetectedTile],
) -> list[DetectedTile]:
    """手牌の列から上へ少し浮き上がった牌（選択・ホバー中の牌）を補う。

    河（捨て牌）や鳴いた牌を混ぜないよう、以下の条件をすべて満たす候補だけを取り込む。
    1. 高さが手牌中央値の 0.80〜1.25 倍、幅が 0.70〜1.30 倍
    2. 上端が手牌中央値より上、かつ高さの 0.60 倍以内の浮き上がり
    3. 左右位置が手牌の端から牌幅の 1.2 倍以内
    4. 既存の手牌どの牌とも横の中心距離が牌幅の 0.70 倍以上離れている
    """
    if not hand or not all_tiles:
        return hand

    row_h = float(np.median([t.height for t in hand]))
    row_w = float(np.median([t.width for t in hand]))
    row_y = float(np.median([t.y for t in hand]))
    if row_h <= 0 or row_w <= 0:
        return hand

    min_x = min(t.x for t in hand)
    max_x = max(t.x for t in hand)

    result = list(hand)
    existing_ids = {id(t) for t in hand}
    existing_boxes = {(t.x, t.y, t.width, t.height) for t in hand}

    for cand in sorted(all_tiles, key=lambda t: t.score, reverse=True):
        if id(cand) in existing_ids:
            continue
        box = (cand.x, cand.y, cand.width, cand.height)
        if box in existing_boxes:
            continue
        if not (0.80 <= cand.height / row_h <= 1.25 and 0.70 <= cand.width / row_w <= 1.30):
            continue
        lift = row_y - cand.y
        if not (0 < lift <= row_h * 0.60):
            continue
        if not (min_x - row_w * 1.2 <= cand.x <= max_x + row_w * 1.2):
            continue
        cand_cx = cand.x + cand.width / 2.0
        if any(abs(cand_cx - (t.x + t.width / 2.0)) < row_w * 0.70 for t in result):
            continue
        result.append(cand)
        existing_ids.add(id(cand))
        existing_boxes.add(box)

    result.sort(key=lambda t: t.x)
    return result


def _pick_hand_row(tiles: list[DetectedTile]) -> tuple[list[DetectedTile], int, int]:
    """見つけた牌から手牌の列を選ぶ。（手牌, 外した横の牌の数, 列以外の牌の数）

    手牌はふつう、画面でいちばん大きく、いちばん下に並んでいる。
    そこで、2枚以上並んだ列のうち大きい牌の列を選び、その中でいちばん下の列を手牌とする。
    """
    if not tiles:
        return [], 0, 0
    rows = _group_rows(tiles)
    rows_2 = [r for r in rows if len(r) >= 2] or rows
    biggest = max(r[0].height for r in rows_2)
    big_rows = [r for r in rows_2 if r[0].height >= biggest * 0.9]
    best_row = max(big_rows, key=lambda r: r[0].y)
    best_row = absorb_lifted_tiles(best_row, tiles)
    hand, side = _split_hand_and_side(best_row)
    others = max(0, len(tiles) - len(best_row))
    return hand, side, others


def _offset(tiles: list[DetectedTile], dx: int, dy: int) -> list[DetectedTile]:
    return [
        DetectedTile(t.code, t.x + dx, t.y + dy, t.width, t.height, t.score)
        for t in tiles
    ]


def _compute_hand_band(
    tiles: list[DetectedTile],
    base_y: int,
    img_h: int,
) -> tuple[int, int]:
    min_y = min(t.y - base_y for t in tiles)
    max_y = max(t.y - base_y + t.height for t in tiles)
    mh = float(np.median([t.height for t in tiles]))
    strip_y0 = max(0, int(min_y - mh * 1.8))
    strip_y1 = min(img_h, int(max_y + mh * 1.5))
    return strip_y0, strip_y1


def recognize_hand(
    captured: CapturedScreen,
    templates_dir: Path,
    threshold: float = 0.85,
    search_region: Optional[tuple[int, int, int, int]] = None,
    max_per_template: int = 8,
    use_band_hint: bool = False,
) -> HandReading:
    """取り込んだ画面から手牌を読み取る。

    まず登録したときと同じ大きさで探し、手牌の列が見つからないときは
    画面の大きさが変わった可能性があるので、いくつかの倍率で探し直す。
    use_band_hint=True のときは、前回手牌を見つけた高さの帯を先に高速スキャンする。
    """
    resolved_dir, signature, templates = _load_templates_with_sig(templates_dir)
    if not templates:
        return HandReading(tiles=[])

    image = captured.image_bgr
    base_x, base_y = captured.offset_x, captured.offset_y
    if search_region is not None:
        rx, ry, rw, rh = search_region
        rx, ry = max(0, rx), max(0, ry)
        x_end = min(image.shape[1], rx + rw)
        y_end = min(image.shape[0], ry + rh)
        if x_end <= rx or y_end <= ry:
            return HandReading(tiles=[])
        image = image[ry:y_end, rx:x_end]
        base_x += rx
        base_y += ry

    img_h, img_w = image.shape[:2]
    if img_h == 0 or img_w == 0:
        return HandReading(tiles=[])

    def _run_loose_retries(
        current: HandReading,
        target_img: np.ndarray,
        target_base_y: int,
        pre_scaled: _ScaledEntry,
        preserve_other: bool,
    ) -> HandReading:
        loose_limit = max(max_per_template, 24)
        for loose_th in LOOSE_THRESHOLDS:
            if loose_th >= threshold:
                continue
            loose_found = _find_all(
                target_img,
                templates,
                current.scale,
                loose_th,
                loose_limit,
                pre_scaled=pre_scaled,
            )
            loose_hand, loose_side, loose_others = _pick_hand_row(loose_found)
            if len(current.tiles) < len(loose_hand) <= 14:
                current = HandReading(
                    tiles=_offset(loose_hand, base_x, target_base_y),
                    scale=current.scale,
                    side_tiles=loose_side,
                    other_tiles=max(current.other_tiles, loose_others) if preserve_other else loose_others,
                    all_found=_offset(loose_found, base_x, target_base_y),
                )
                if len(current.tiles) in _VALID_HAND_COUNTS:
                    break
        return current

    global _last_good_scale
    band_key = (resolved_dir, img_w, img_h)

    # 高速パス：前回の手牌の高さ帯だけを先に調べる（外れたらそのまま全体スキャンへ戻る）
    if use_band_hint and search_region is None:
        with _cache_lock:
            band = _last_hand_band.get(band_key)
        if band is not None:
            by0, by1 = max(0, band[0]), min(img_h, band[1])
            if by1 > by0:
                band_img = image[by0:by1, :]
                band_base_y = base_y + by0
                pre_scaled = _get_scaled_templates(resolved_dir, signature, templates, _last_good_scale)
                found_b = _find_all(band_img, templates, _last_good_scale, threshold, max_per_template, pre_scaled=pre_scaled)
                hand_b, side_b, others_b = _pick_hand_row(found_b)
                band_reading = HandReading(
                    tiles=_offset(hand_b, base_x, band_base_y),
                    scale=_last_good_scale,
                    side_tiles=side_b,
                    other_tiles=others_b,
                    all_found=_offset(found_b, base_x, band_base_y),
                )
                if len(band_reading.tiles) >= 4 and len(band_reading.tiles) not in _VALID_HAND_COUNTS:
                    band_reading = _run_loose_retries(
                        band_reading,
                        band_img,
                        band_base_y,
                        pre_scaled,
                        preserve_other=False,
                    )
                if (
                    len(band_reading.tiles) >= MIN_ROW_FOR_SCALE_1
                    and len(band_reading.tiles) in _VALID_HAND_COUNTS
                ):
                    with _cache_lock:
                        _last_hand_band[band_key] = _compute_hand_band(band_reading.tiles, base_y, img_h)
                    return band_reading

    def read_at(scale: float) -> HandReading:
        pre_scaled = _get_scaled_templates(resolved_dir, signature, templates, scale)
        found = _find_all(image, templates, scale, threshold, max_per_template, pre_scaled=pre_scaled)
        hand, side, others = _pick_hand_row(found)
        return HandReading(
            tiles=_offset(hand, base_x, base_y),
            scale=scale,
            side_tiles=side,
            other_tiles=others,
            all_found=_offset(found, base_x, base_y),
        )

    order = [_last_good_scale] + [s for s in (1.0,) + FALLBACK_SCALES if s != _last_good_scale]

    best = read_at(order[0])
    # 見つかった牌が一番多い倍率を、画面の大きさとみなす
    for scale in order[1:]:
        if len(best.tiles) >= MIN_ROW_FOR_SCALE_1:
            break
        reading = read_at(scale)
        if len(reading.all_found) > len(best.all_found):
            best = reading

    if best.tiles:
        _last_good_scale = best.scale

    # 手牌の枚数が足りない（光沢やホバーで抜けた等）場合だけ、段階的に少しゆるめて補う
    if (
        len(best.tiles) not in _VALID_HAND_COUNTS
        and (len(best.tiles) >= 4 or (search_region is not None and len(best.tiles) >= 1))
    ):
        pre_scaled = _get_scaled_templates(resolved_dir, signature, templates, best.scale)
        if search_region is None and len(best.tiles) >= 4:
            strip_y0, strip_y1 = _compute_hand_band(best.tiles, base_y, img_h)
            retry_img = image[strip_y0:strip_y1, :]
            best = _run_loose_retries(
                best,
                retry_img,
                base_y + strip_y0,
                pre_scaled,
                preserve_other=True,
            )
        else:
            best = _run_loose_retries(
                best,
                image,
                base_y,
                pre_scaled,
                preserve_other=False,
            )

    if search_region is None and len(best.tiles) >= 4:
        with _cache_lock:
            _last_hand_band[band_key] = _compute_hand_band(best.tiles, base_y, img_h)

    return best


def recognize_tiles(
    captured: CapturedScreen,
    templates_dir: Path,
    threshold: float = 0.85,
    search_region: Optional[tuple[int, int, int, int]] = None,
) -> list[DetectedTile]:
    """取り込んだ画面から手牌の牌を左から順に返す（recognize_hand の簡易版）。"""
    return recognize_hand(captured, templates_dir, threshold, search_region).tiles
