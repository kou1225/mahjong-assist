"""③-B AIによる牌の読み取りモジュール（ONNX Runtime・CPU専用・完全ローカル）。

nikmomo/Mahjong-YOLO（Ultralytics YOLOv11n ベース・AGPL-3.0）の ONNX モデルを使い、
牌の画像を登録しなくても画面から手牌を検出します。
"""

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from modules.screen_capture import CapturedScreen
from modules.tile_recognizer import (
    DetectedTile,
    HandReading,
    _apply_nms,
    _offset,
    absorb_lifted_tiles,
    load_templates,
    recognize_hand,
)

DEFAULT_MODEL_NAME = "mahjong-yolon-best.onnx"
# 範囲指定時に手牌の枚数が足りないとき、少しだけゆるめて再確認するしきい値
REGION_FALLBACK_CONF = 0.14
HYBRID_TEMPLATE_THRESHOLD = 0.85
HYBRID_FAST_ACCEPT = 0.96
HYBRID_LOW_AI_CONF = 0.60
HYBRID_LOW_AI_TEMPLATE_THRESHOLD = 0.78
HYBRID_GAP_MIN_THRESHOLD = 0.80
_RED_FIVE_PAIRS = {
    "0m": "5m",
    "5m": "0m",
    "0p": "5p",
    "5p": "0p",
    "0s": "5s",
    "5s": "0s",
}
_VALID_HAND_COUNTS = (2, 4, 5, 7, 8, 10, 11, 13, 14)

# 初回だけ読み込んで使い回すキャッシュ・並列プール
_session_cache: dict[Path, tuple[ort.InferenceSession, list[str], int]] = {}
_hybrid_pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
_hybrid_tpl_cache_lock = threading.Lock()
_hybrid_tpl_cache: dict[
    tuple[Path, tuple[tuple[str, int, int], ...], tuple[float, ...]],
    list[dict[str, np.ndarray]],
] = {}
_last_hand_band_lock = threading.Lock()
_last_hand_band: Optional[tuple[int, int, tuple[int, int, int, int]]] = None


@dataclass
class _TileMemo:
    """前回の読み取りで、1枚ごとに出した登録画像の照合結果（スマホ版 v15 と同じ考え方）。"""

    x: int
    y: int
    width: int
    height: int
    signature: np.ndarray
    accepted: bool
    code: str
    score: float


_tile_memo_lock = threading.Lock()
_tile_memo: list[_TileMemo] = []
_tile_memo_key: object = None
_cache_generation = 0

# 読み取りにかかった時間の内訳（秒）。画面に出す用
last_timing: dict[str, float] = {}


def clear_ai_band_hint() -> None:
    """前回見つけた手牌の位置ヒントをクリアする（ゲーム切り替え・範囲変更時）。"""
    global _last_hand_band
    with _last_hand_band_lock:
        _last_hand_band = None


def clear_ai_caches() -> None:
    """手牌の位置ヒントとハイブリッド用テンプレートキャッシュを初期化する（モデルは保持）。"""
    global _tile_memo, _tile_memo_key, _cache_generation
    clear_ai_band_hint()
    with _hybrid_tpl_cache_lock:
        _hybrid_tpl_cache.clear()
    with _tile_memo_lock:
        _tile_memo = []
        _tile_memo_key = None
        _cache_generation += 1


def _tile_signature(image: np.ndarray, x: int, y: int, w: int, h: int) -> Optional[np.ndarray]:
    """牌の見た目の「指紋」（16×16 に縮めた色）。同じ見た目なら、ほぼ同じ値になる。"""
    img_h, img_w = image.shape[:2]
    x = max(0, min(img_w - 1, int(x)))
    y = max(0, min(img_h - 1, int(y)))
    w = min(int(w), img_w - x)
    h = min(int(h), img_h - y)
    if w < 4 or h < 4:
        return None
    small = cv2.resize(image[y:y + h, x:x + w], (16, 16), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).reshape(-1)


def _find_tile_memo(memo: list[_TileMemo], x: int, y: int, w: int, h: int, sig: np.ndarray) -> Optional[_TileMemo]:
    """同じ場所・同じ大きさで、見た目もほとんど同じ牌が前回あれば、その結果を返す。"""
    cx, cy = x + w / 2.0, y + h / 2.0
    for m in memo:
        if abs((m.x + m.width / 2.0) - cx) > w * 0.25 or abs((m.y + m.height / 2.0) - cy) > h * 0.25:
            continue
        if abs(m.width - w) > w * 0.15 or abs(m.height - h) > h * 0.15:
            continue
        if m.signature.shape != sig.shape:
            continue
        if float(np.mean(np.abs(m.signature - sig))) < 6.0:
            return m
    return None

# メタデータからクラス名が読めないときの保険（models/nano/mahjong-yolon-best.onnx と同じ順）
FALLBACK_CLASS_NAMES: list[str] = [
    "1m", "1p", "1s", "1z", "2m", "2p", "2s", "2z",
    "3m", "3p", "3s", "3z", "4m", "4p", "4s", "4z",
    "5m", "5p", "5s", "5z", "6m", "6p", "6s", "6z",
    "7m", "7p", "7s", "7z", "8m", "8p", "8s",
    "9m", "9p", "9s", "0m", "0p", "0s",
]

# 初回だけ読み込んで使い回すキャッシュ
def resolve_model_path(base_dir: Path, model_name: str = DEFAULT_MODEL_NAME) -> Optional[Path]:
    """ONNXモデルの場所を探す（PyInstallerのexe実行にも対応）。"""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "models" / model_name)
    candidates.append(base_dir / "models" / model_name)
    candidates.append(Path(__file__).resolve().parent.parent / "models" / model_name)

    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_session(model_path: Path) -> tuple[ort.InferenceSession, list[str], int]:
    resolved = model_path.resolve()
    cached = _session_cache.get(resolved)
    if cached is not None:
        return cached

    # CPUだけで動かす（GPU環境や外部通信は一切使わない）
    # 日本語を含むパスでも安定するよう bytes で読み込む
    model_bytes = resolved.read_bytes()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
    session = ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])

    meta = session.get_modelmeta().custom_metadata_map or {}
    class_names = list(FALLBACK_CLASS_NAMES)
    names_raw = meta.get("names")
    if names_raw:
        try:
            parsed = ast.literal_eval(names_raw)
            if isinstance(parsed, dict) and parsed:
                class_names = [str(parsed[i]) for i in range(len(parsed))]
            elif isinstance(parsed, list) and parsed:
                class_names = [str(x) for x in parsed]
        except Exception:
            pass

    inp_shape = session.get_inputs()[0].shape
    imgsz = 640
    if len(inp_shape) >= 4 and isinstance(inp_shape[2], int) and inp_shape[2] > 0:
        imgsz = int(inp_shape[2])

    entry = (session, class_names, imgsz)
    _session_cache[resolved] = entry
    return entry


def _letterbox(
    image_rgb: np.ndarray, size: int, scale_override: Optional[float] = None
) -> tuple[np.ndarray, float, int, int]:
    """縦横比を保ったまま指定サイズに収め、余白をグレーで埋める。

    scale_override を渡すと、その倍率まで小さく縮める（枠からはみ出さないよう縮める向きだけ）。
    """
    h, w = image_rgb.shape[:2]
    scale = min(size / w, size / h)
    if scale_override is not None:
        scale = min(scale, float(scale_override))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (size - new_w) / 2.0
    pad_h = (size - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


def _detect_on_crop(
    session: ort.InferenceSession,
    class_names: list[str],
    imgsz: int,
    crop_bgr: np.ndarray,
    conf_threshold: float,
    scale_override: Optional[float] = None,
) -> list[DetectedTile]:
    """切り出した画像に対してYOLOv11 ONNX推論を実行し、重なりを除いて返す。"""
    h, w = crop_bgr.shape[:2]
    if h == 0 or w == 0:
        return []

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    inp, scale, pad_x, pad_y = _letterbox(rgb, imgsz, scale_override)
    blob = np.transpose(inp.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: blob})[0]
    preds = output[0].T  # (8400, 4 + クラス数)

    boxes = preds[:, :4]
    scores_all = preds[:, 4:]
    cls_ids = np.argmax(scores_all, axis=1)
    confs = scores_all[np.arange(scores_all.shape[0]), cls_ids]
    keep = confs >= conf_threshold
    if not np.any(keep):
        return []

    candidates: list[DetectedTile] = []
    for (cx, cy, bw, bh), cid, sc in zip(boxes[keep], cls_ids[keep], confs[keep]):
        idx = int(cid)
        if not (0 <= idx < len(class_names)):
            continue
        x1 = (float(cx) - float(bw) / 2.0 - pad_x) / scale
        y1 = (float(cy) - float(bh) / 2.0 - pad_y) / scale
        x2 = (float(cx) + float(bw) / 2.0 - pad_x) / scale
        y2 = (float(cy) + float(bh) / 2.0 - pad_y) / scale

        x1 = max(0.0, min(float(w), x1))
        y1 = max(0.0, min(float(h), y1))
        x2 = max(0.0, min(float(w), x2))
        y2 = max(0.0, min(float(h), y2))

        box_w = x2 - x1
        box_h = y2 - y1
        # 極端に小さい／画面全体を覆う異常な枠は外す
        if box_w < 8 or box_h < 8:
            continue
        if box_w > w * 0.6 and box_h > h * 0.9:
            continue

        candidates.append(
            DetectedTile(
                code=class_names[idx],
                x=int(round(x1)),
                y=int(round(y1)),
                width=int(round(box_w)),
                height=int(round(box_h)),
                score=float(sc),
            )
        )

    return _apply_nms(candidates, overlap_threshold=0.25)


# 大きな画面を、AIが読みやすい大きさの窓に分けて読むときの設定
TILE_WINDOW = 640
TILE_STRIDE = 480


def _detect_windows(
    session: ort.InferenceSession,
    class_names: list[str],
    imgsz: int,
    crop_bgr: np.ndarray,
    conf_threshold: float,
    window: int = TILE_WINDOW,
    stride: Optional[int] = None,
) -> list[DetectedTile]:
    """画像を重なりのある窓に分けて読む（窓の切れ目にかかった牌は使わない）。"""
    h, w = crop_bgr.shape[:2]
    if stride is None:
        stride = max(1, int(window * 0.75))

    def starts(length: int) -> list[int]:
        if length <= window:
            return [0]
        points = list(range(0, length - window, stride))
        points.append(length - window)
        return sorted(set(points))

    found: list[DetectedTile] = []
    edge = 3
    for y0 in starts(h):
        for x0 in starts(w):
            win = crop_bgr[y0:y0 + window, x0:x0 + window]
            win_h, win_w = win.shape[:2]
            for t in _detect_on_crop(session, class_names, imgsz, win, conf_threshold):
                # 窓の内側の切れ目にかかった（牌が途中で切れた）枠は使わない
                cut_left = x0 > 0 and t.x <= edge
                cut_top = y0 > 0 and t.y <= edge
                cut_right = x0 + win_w < w and t.x + t.width >= win_w - edge
                cut_bottom = y0 + win_h < h and t.y + t.height >= win_h - edge
                if cut_left or cut_top or cut_right or cut_bottom:
                    continue
                found.append(DetectedTile(t.code, t.x + x0, t.y + y0, t.width, t.height, t.score))
    return _apply_nms(found, overlap_threshold=0.35)


def _detect_tiled(
    session: ort.InferenceSession,
    class_names: list[str],
    imgsz: int,
    crop_bgr: np.ndarray,
    conf_threshold: float,
) -> list[DetectedTile]:
    """画像を重なりのある 640px の窓に分けて読み、牌を小さくしすぎずに検出する。"""
    h, w = crop_bgr.shape[:2]
    if max(h, w) <= int(TILE_WINDOW * 1.5):
        return _detect_on_crop(session, class_names, imgsz, crop_bgr, conf_threshold)
    return _detect_windows(session, class_names, imgsz, crop_bgr, conf_threshold, TILE_WINDOW, TILE_STRIDE)


# AIにとって読みやすい牌の幅（640px に縮めたあとの大きさ）。スマホ版 v13 と同じ値
GOOD_TILE_PX_MIN = 20.0
GOOD_TILE_PX_MAX = 48.0
GOOD_TILE_PX = 32.0


def _confident_count(tiles: list[DetectedTile]) -> int:
    """自信のある検出（0.5以上）の数。読み方をくらべるときに使う。"""
    return sum(1 for t in tiles if t.score >= 0.5)


def _detect_adaptive(
    session: ort.InferenceSession,
    class_names: list[str],
    imgsz: int,
    crop_bgr: np.ndarray,
    conf_threshold: float,
) -> list[DetectedTile]:
    """牌がAIにちょうどよい大きさになるように、縮め方を合わせて読む（スマホ版 v13 と同じ考え方）。

    1) まず全体を1回だけ読む（ふつうはこれで足りるので速い）
    2) 牌が大きすぎたら（範囲を狭く決めたときなど）、縮めて読み直す
    3) 牌が小さすぎたら、窓に分けて読み直す
    """
    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return []
    fit_scale = min(imgsz / w, imgsz / h)
    first = _detect_on_crop(session, class_names, imgsz, crop_bgr, conf_threshold)
    if not first:
        # 何も見つからないときだけ、640px の窓で読み直す（大きな画面で牌が小さすぎる場合）
        if max(w, h) > int(TILE_WINDOW * 1.5):
            return _detect_windows(session, class_names, imgsz, crop_bgr, conf_threshold, TILE_WINDOW)
        # 小さな範囲で牌が大きすぎる場合に備えて、縮めて読み直す
        return _detect_on_crop(session, class_names, imgsz, crop_bgr, conf_threshold, fit_scale * 0.35)
    tile_px = float(np.median([t.width for t in first]))
    if tile_px <= 0:
        return first
    in_model = tile_px * fit_scale
    if in_model > GOOD_TILE_PX_MAX:
        again = _detect_on_crop(session, class_names, imgsz, crop_bgr, conf_threshold, GOOD_TILE_PX / tile_px)
        return again if _confident_count(again) >= _confident_count(first) else first
    if in_model < GOOD_TILE_PX_MIN:
        window = int(round(imgsz * tile_px / GOOD_TILE_PX))
        window = max(160, min(window, max(w, h)))
        again = _detect_windows(session, class_names, imgsz, crop_bgr, conf_threshold, window)
        return again if _confident_count(again) >= _confident_count(first) else first
    return first


def _group_rows_ai(tiles: list[DetectedTile]) -> list[list[DetectedTile]]:
    """AI検出向けに、同じ高さ付近・近い大きさの牌を1つの列にまとめる。

    YOLOの検出枠は牌の絵柄（特に字牌の「發」など）によって高さが2割ほど揺れるため、
    テンプレート一致より少し広めに許容し、ホバーで少し浮いた牌も拾えるようにする。
    """
    rows: list[list[DetectedTile]] = []
    for tile in sorted(tiles, key=lambda t: t.y + t.height / 2.0):
        center = tile.y + tile.height / 2.0
        for row in rows:
            row_h = float(np.median([t.height for t in row]))
            row_center = float(np.median([t.y + t.height / 2.0 for t in row]))
            same_line = abs(center - row_center) <= max(1.0, row_h) * 0.45
            same_size = 0.72 <= tile.height / max(1.0, row_h) <= 1.38
            if same_line and same_size:
                row.append(tile)
                break
        else:
            rows.append([tile])
    for row in rows:
        row.sort(key=lambda t: t.x)
    return rows


def _is_plausible_meld_split(
    left_len: int,
    right_len: int,
    gap: float,
    ref_w: float,
) -> bool:
    """右側の塊が本物の「鳴いた牌」かどうかを枚数とすき間から慎重に判定する。

    YOLOの検出枠は牌本体より少し細いことがあり、途中の1〜2枚を読み落としただけで
    すき間が 1.35倍 を超えて手牌を真っ二つ（例: 4枚＋5枚）に切り落としてしまう事故を防ぐ。
    """
    if gap <= ref_w * 1.35:
        return False
    if left_len >= 13:
        return True
    # 鳴いた牌は1組3〜4枚。左の手牌の枚数から鳴いた組の数を出し、右の枚数がそれに合うときだけ外す
    # （例：相手の番で手牌10枚＋鳴いた牌3枚、自分の番で手牌11枚＋鳴いた牌3枚）
    # 横向きの牌を読み落とすことがあるので、1組につき2枚残っていれば鳴いた牌とみなす
    # （1枚だけ離れているときは、手牌の途中の読み落としとの見分けがつかないので外さない）
    for full in (13, 14):
        melds, rest = divmod(full - left_len, 3)
        if rest != 0 or melds < 1 or right_len > 4 * melds:
            continue
        if right_len >= 2 * melds:
            return True
    return False

def _pick_hand_row_ai(
    tiles: list[DetectedTile],
    prefer_bottom: bool,
) -> tuple[list[DetectedTile], int, int]:
    """AI検出結果から手牌の列を選び、2重検出と右側の鳴き牌を外す。

    1. 横幅が中央値の0.65倍未満の極端に細い誤検出を除外する
    2. 横の中心距離が牌幅の0.72倍未満の2枠は同じ1枚の2重検出とみなし、一致度が高い方を残す
    3. 枚数とすき間の両方が妥当なときだけ、右側に大きく離れた塊（鳴いた牌）を外す
    """
    if not tiles:
        return [], 0, 0
    rows = _group_rows_ai(tiles)
    rows_2 = [r for r in rows if len(r) >= 2] or rows
    biggest = max(r[0].height for r in rows_2)
    big_rows = [r for r in rows_2 if r[0].height >= biggest * 0.85]
    if prefer_bottom:
        best_row = max(big_rows, key=lambda r: (r[0].y, len(r)))
    else:
        best_row = max(big_rows, key=lambda r: (len(r), r[0].y))
    best_row.sort(key=lambda t: t.x)

    # 1. 極端に細い誤検出（1枚を2分割して検出した枠など）を外す
    widths = [t.width for t in best_row]
    median_w = float(np.median(widths)) if widths else 0.0
    filtered = [t for t in best_row if t.width >= median_w * 0.65] if median_w > 0 else list(best_row)
    if not filtered:
        filtered = list(best_row)

    # 2. 同一牌の2重検出（横の中心が近すぎる枠）を1枚にまとめる
    deduped: list[DetectedTile] = [filtered[0]]
    min_center_dist = median_w * 0.72
    for curr in filtered[1:]:
        prev = deduped[-1]
        cx_prev = prev.x + prev.width / 2.0
        cx_curr = curr.x + curr.width / 2.0
        if abs(cx_curr - cx_prev) < min_center_dist:
            if curr.score > prev.score:
                deduped[-1] = curr
            continue
        deduped.append(curr)

    # 2.5. 列から上へ少し浮き上がった牌を、鳴き牌分離の前に補う
    deduped = absorb_lifted_tiles(deduped, tiles)

    # 3. 右側に大きく離れた塊（鳴いた牌など）があれば手牌から外す
    hand: list[DetectedTile] = [deduped[0]]
    side_tiles = 0
    for idx in range(1, len(deduped)):
        prev = deduped[idx - 1]
        curr = deduped[idx]
        gap = curr.x - (prev.x + prev.width)
        if _is_plausible_meld_split(len(hand), len(deduped) - idx, gap, max(prev.width, median_w)):
            side_tiles = len(deduped) - idx
            break
        hand.append(curr)

    others = max(0, len(tiles) - len(deduped))
    return hand, side_tiles, others


def _has_internal_gap(tiles: list[DetectedTile]) -> bool:
    """手牌の列の途中に、牌1枚分近い抜け（すき間）があるか判定する。"""
    if len(tiles) < 2:
        return False
    ordered = sorted(tiles, key=lambda t: t.x)
    widths = [t.width for t in ordered if t.width > 0]
    if not widths:
        return False
    median_w = float(np.median(widths))
    for i in range(1, len(ordered)):
        prev = ordered[i - 1]
        curr = ordered[i]
        gap = curr.x - (prev.x + prev.width)
        if gap >= median_w * 0.65:
            return True
    return False


def _recognize_on_region(
    session: ort.InferenceSession,
    class_names: list[str],
    imgsz: int,
    image: np.ndarray,
    base_x: int,
    base_y: int,
    region: tuple[int, int, int, int],
    conf_threshold: float,
    prefer_bottom: bool = False,
) -> HandReading:
    """指定範囲を切り出してAI推論を行い、不足時だけしきい値を少しゆるめて再確認する。"""
    rx, ry, rw, rh = region
    rx, ry = max(0, int(rx)), max(0, int(ry))
    x_end = min(image.shape[1], rx + int(rw))
    y_end = min(image.shape[0], ry + int(rh))
    if x_end <= rx or y_end <= ry:
        return HandReading(tiles=[])
    crop = image[ry:y_end, rx:x_end]
    found = _detect_adaptive(session, class_names, imgsz, crop, conf_threshold)
    hand, side, others = _pick_hand_row_ai(found, prefer_bottom=prefer_bottom)
    best = HandReading(
        tiles=_offset(hand, base_x + rx, base_y + ry),
        scale=1.0,
        side_tiles=side,
        other_tiles=others,
        all_found=_offset(found, base_x + rx, base_y + ry),
    )
    # 範囲指定時や列の途中にすき間があるときは、少しゆるめて再確認する（14枚→13枚の取りこぼし対策）
    needs_retry = (
        len(best.tiles) not in _VALID_HAND_COUNTS
        or (len(best.tiles) < 14 and _has_internal_gap(best.tiles))
    )
    if needs_retry and conf_threshold > REGION_FALLBACK_CONF:
        loose_found = _detect_adaptive(session, class_names, imgsz, crop, REGION_FALLBACK_CONF)
        loose_hand, loose_side, loose_others = _pick_hand_row_ai(loose_found, prefer_bottom=prefer_bottom)
        if (
            len(best.tiles) < len(loose_hand) <= 14
            and (len(loose_hand) in _VALID_HAND_COUNTS or not _has_internal_gap(loose_hand))
        ):
            best = HandReading(
                tiles=_offset(loose_hand, base_x + rx, base_y + ry),
                scale=1.0,
                side_tiles=loose_side,
                other_tiles=loose_others,
                all_found=_offset(loose_found, base_x + rx, base_y + ry),
            )
    return best


def recognize_hand_ai(
    captured: CapturedScreen,
    model_path: Path,
    conf_threshold: float = 0.22,
    search_region: Optional[tuple[int, int, int, int]] = None,
    use_band_hint: bool = False,
) -> HandReading:
    """取り込んだ画面から、AI（ONNXモデル）で手牌を読み取る。

    Args:
        captured: 取り込んだ画面画像。
        model_path: ONNXモデルのファイルパス。
        conf_threshold: 検出スコアの下限（0.0〜1.0）。
        search_region: ユーザーが設定した読み取り範囲 (x, y, width, height)。
            省略時は画面全体を調べたあと、見つけた手牌の列を自動で拡大して読み直す。
        use_band_hint: True のときは前回見つけた手牌の帯を優先して1回で読み取る。
    """
    global _last_hand_band
    session, class_names, imgsz = _load_session(model_path)

    image = captured.image_bgr
    base_x, base_y = captured.offset_x, captured.offset_y
    img_h, img_w = image.shape[:2]
    if img_h == 0 or img_w == 0:
        return HandReading(tiles=[])

    if search_region is not None:
        return _recognize_on_region(
            session,
            class_names,
            imgsz,
            image,
            base_x,
            base_y,
            search_region,
            conf_threshold,
            prefer_bottom=False,
        )

    # 高速パス：前回の手牌帯で欠け・見切れなく読めたら1回の推論だけで返す
    if use_band_hint:
        with _last_hand_band_lock:
            cached_band = _last_hand_band
        if cached_band is not None and cached_band[0] == img_w and cached_band[1] == img_h:
            bx, by, bw, bh = cached_band[2]
            hint_res = _recognize_on_region(
                session,
                class_names,
                imgsz,
                image,
                base_x,
                base_y,
                (bx, by, bw, bh),
                conf_threshold,
                prefer_bottom=True,
            )
            if (
                10 <= len(hint_res.tiles) <= 14
                and hint_res.side_tiles == 0
                and len(hint_res.tiles) in _VALID_HAND_COUNTS
                and not _has_internal_gap(hint_res.tiles)
            ):
                mw_h = float(np.median([t.width for t in hint_res.tiles]))
                min_lx = min(t.x - base_x for t in hint_res.tiles)
                max_rx = max(t.x - base_x + t.width for t in hint_res.tiles)
                left_ok = bx == 0 or (min_lx - bx) >= mw_h * 0.8
                right_ok = (bx + bw) >= img_w or ((bx + bw) - max_rx) >= mw_h * 0.8
                if left_ok and right_ok:
                    return hint_res

    # 範囲未指定時：まず画面全体を読み、AI向けの列選択で捨て牌・2重検出・鳴き牌を外す
    found_full = _detect_adaptive(session, class_names, imgsz, image, conf_threshold)
    hand_full, side_full, others_full = _pick_hand_row_ai(found_full, prefer_bottom=True)
    best = HandReading(
        tiles=_offset(hand_full, base_x, base_y),
        scale=1.0,
        side_tiles=side_full,
        other_tiles=others_full,
        all_found=_offset(found_full, base_x, base_y),
    )

    # 画面全体だと牌が小さくて8枚未満しか拾えない場合は、下の半分を小さな窓に分けて
    # 牌を縮めすぎずに読み直す（手牌はふつう画面の下にある）
    if len(best.tiles) < 8 and img_h >= 200:
        split_y = int(img_h * 0.5)
        crop_bottom = image[split_y:, :]
        found_bot = _detect_adaptive(session, class_names, imgsz, crop_bottom, conf_threshold)
        hand_bot, side_bot, others_bot = _pick_hand_row_ai(found_bot, prefer_bottom=True)
        if len(hand_bot) > len(best.tiles):
            best = HandReading(
                tiles=_offset(hand_bot, base_x, base_y + split_y),
                scale=1.0,
                side_tiles=side_bot,
                other_tiles=others_bot,
                all_found=_offset(found_bot, base_x, base_y + split_y),
            )

    # 自動ズーム（Pass 2）：見つけた手牌の列まわりだけを切り出して拡大し、取りこぼしや誤読を減らす
    if len(best.tiles) >= 4:
        local_xs = [t.x - base_x for t in best.tiles]
        local_x2s = [t.x - base_x + t.width for t in best.tiles]
        local_ys = [t.y - base_y for t in best.tiles]
        local_y2s = [t.y - base_y + t.height for t in best.tiles]
        mw = float(np.median([t.width for t in best.tiles]))
        mh = float(np.median([t.height for t in best.tiles]))
        if mw > 0 and mh > 0:
            zx1 = max(0, int(min(local_xs) - mw * 3.0))
            zx2 = min(img_w, int(max(local_x2s) + mw * 3.0))
            zy1 = max(0, int(min(local_ys) - mh * 1.5))
            zy2 = min(img_h, int(max(local_y2s) + mh * 1.5))
            if (zx2 - zx1) < img_w * 0.88 or (zy2 - zy1) < img_h * 0.50:
                zoomed = _recognize_on_region(
                    session,
                    class_names,
                    imgsz,
                    image,
                    base_x,
                    base_y,
                    (zx1, zy1, zx2 - zx1, zy2 - zy1),
                    conf_threshold,
                    prefer_bottom=True,
                )
                if (
                    len(best.tiles) <= len(zoomed.tiles) <= 14
                    or (
                        len(zoomed.tiles) in _VALID_HAND_COUNTS
                        and len(best.tiles) not in _VALID_HAND_COUNTS
                    )
                ):
                    best = zoomed
            if len(best.tiles) >= 10 and best.side_tiles == 0 and not _has_internal_gap(best.tiles):
                _remember_hand_band(best.tiles, base_x, base_y, img_w, img_h)

    return best


def _remember_hand_band(
    tiles: list[DetectedTile], base_x: int, base_y: int, img_w: int, img_h: int
) -> None:
    """次の読み取りで先に読む「手牌の帯」を覚える（手牌の両側に牌3枚分の余白をとる）。"""
    global _last_hand_band
    if not tiles:
        return
    b_lx = [t.x - base_x for t in tiles]
    b_rx = [t.x - base_x + t.width for t in tiles]
    b_ly = [t.y - base_y for t in tiles]
    b_ry = [t.y - base_y + t.height for t in tiles]
    b_mw = float(np.median([t.width for t in tiles]))
    b_mh = float(np.median([t.height for t in tiles]))
    if b_mw <= 0 or b_mh <= 0:
        return
    cx = (min(b_lx) + max(b_rx)) / 2.0
    half_w = max((max(b_rx) - min(b_lx)) / 2.0 + b_mw * 3.0, b_mw * 8.5)
    bx1 = max(0, int(round(cx - half_w)))
    bx2 = min(img_w, int(round(cx + half_w)))
    by1 = max(0, int(min(b_ly) - b_mh * 1.5))
    by2 = min(img_h, int(max(b_ry) + b_mh * 1.5))
    with _last_hand_band_lock:
        _last_hand_band = (img_w, img_h, (bx1, by1, bx2 - bx1, by2 - by1))


def _resolve_red_five_tie(
    patch: np.ndarray,
    items_dict: dict[str, np.ndarray],
    best_code: str,
    best_score: float,
    best_loc: tuple[int, int],
    tile_cx: float,
    x1: int,
    max_cx_diff: float,
) -> tuple[str, float, tuple[int, int]]:
    """赤5と通常5のスコアが近いときは、色の近さ（BGR平均差）で見分ける。"""
    partner_code = _RED_FIVE_PAIRS.get(best_code)
    if partner_code is None or partner_code not in items_dict:
        return best_code, best_score, best_loc

    best_tpl = items_dict[best_code]
    partner_tpl = items_dict[partner_code]
    ph, pw = partner_tpl.shape[:2]
    if ph > patch.shape[0] or pw > patch.shape[1]:
        return best_code, best_score, best_loc

    res = cv2.matchTemplate(patch, partner_tpl, cv2.TM_CCOEFF_NORMED)
    _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
    p_score = float(max_v)
    match_cx = x1 + max_l[0] + pw / 2.0
    if abs(match_cx - tile_cx) > max_cx_diff:
        return best_code, best_score, best_loc
    if abs(p_score - best_score) > 0.04:
        if p_score > best_score:
            return partner_code, p_score, (int(max_l[0]), int(max_l[1]))
        return best_code, best_score, best_loc

    bx, by = best_loc
    bh, bw = best_tpl.shape[:2]
    crop_b = patch[by : by + bh, bx : bx + bw]
    px_m, py_m = int(max_l[0]), int(max_l[1])
    crop_p = patch[py_m : py_m + ph, px_m : px_m + pw]
    if crop_b.shape == best_tpl.shape and crop_p.shape == partner_tpl.shape:
        dist_b = float(np.mean(np.abs(crop_b.astype(np.int16) - best_tpl.astype(np.int16))))
        dist_p = float(np.mean(np.abs(crop_p.astype(np.int16) - partner_tpl.astype(np.int16))))
        if dist_p < dist_b:
            return partner_code, p_score, (px_m, py_m)
    return best_code, best_score, best_loc


def _template_files_signature(resolved_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """登録画像のファイル名・更新時刻・大きさの一覧（登録画像が変わったかの目印）。"""
    sig_items: list[tuple[str, int, int]] = []
    for p in sorted(resolved_dir.glob("*.png")):
        if p.stem.startswith("btn_"):
            continue
        try:
            st = p.stat()
            sig_items.append((p.stem, st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    return tuple(sig_items)


def _get_scaled_hybrid_templates(
    templates_dir: Path,
    scales_to_try: list[float],
) -> list[dict[str, np.ndarray]]:
    """有効な登録画像とリサイズ結果をフォルダ更新情報ベースでキャッシュする。"""
    if not templates_dir.exists():
        return []
    resolved = templates_dir.resolve()
    sig = _template_files_signature(resolved)
    if not sig:
        return []
    scale_key = tuple(round(s, 3) for s in scales_to_try)
    cache_key = (resolved, sig, scale_key)
    with _hybrid_tpl_cache_lock:
        cached = _hybrid_tpl_cache.get(cache_key)
        if cached is not None:
            return cached

    templates = load_templates(templates_dir)
    valid_templates = {
        code: tpl
        for code, tpl in templates.items()
        if tpl is not None
        and tpl.size > 0
        and tpl.shape[0] >= 8
        and tpl.shape[1] >= 8
        and float(np.std(tpl)) > 1.0
    }
    if not valid_templates:
        return []

    scaled_dicts: list[dict[str, np.ndarray]] = []
    for sc in scales_to_try:
        d: dict[str, np.ndarray] = {}
        for code, tpl in valid_templates.items():
            if abs(sc - 1.0) < 1e-6:
                resized = tpl
            else:
                th0, tw0 = tpl.shape[:2]
                new_size = (max(1, int(round(tw0 * sc))), max(1, int(round(th0 * sc))))
                interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                resized = cv2.resize(tpl, new_size, interpolation=interp)
            d[code] = resized
        scaled_dicts.append(d)

    with _hybrid_tpl_cache_lock:
        if len(_hybrid_tpl_cache) >= 16:
            _hybrid_tpl_cache.pop(next(iter(_hybrid_tpl_cache)))
        _hybrid_tpl_cache[cache_key] = scaled_dicts
    return scaled_dicts


def _match_template_in_strip(
    image: np.ndarray,
    scaled_dicts: list[dict[str, np.ndarray]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_cx: float,
    max_cx: float,
    existing_tiles: list[DetectedTile],
    row_mw: float,
    row_mh: float,
    row_bot: float,
    base_x: int,
    base_y: int,
    template_threshold: float,
) -> Optional[DetectedTile]:
    """指定帯の中で、横中心が [min_cx, max_cx] に収まる登録画像を1枚だけ探す。"""
    img_h, img_w = image.shape[:2]
    cx1 = max(0, min(img_w, int(x1)))
    cy1 = max(0, min(img_h, int(y1)))
    cx2 = max(0, min(img_w, int(x2)))
    cy2 = max(0, min(img_h, int(y2)))
    if cx2 <= cx1 or cy2 <= cy1 or max_cx < min_cx:
        return None
    strip = image[cy1:cy2, cx1:cx2]
    # 無地の卓背景（牌がない空白）は全テンプレート照合をスキップして高速化する
    if float(np.std(strip)) < 12.0:
        return None
    strip_h, strip_w = strip.shape[:2]

    best_code: Optional[str] = None
    best_score = -1.0
    best_box: Optional[tuple[int, int, int, int]] = None
    best_loc: tuple[int, int] = (0, 0)
    best_dict: Optional[dict[str, np.ndarray]] = None
    min_center_dist = row_mw * 0.72
    max_bot_diff = row_mh * 0.55

    for items_dict in scaled_dicts:
        for code, tpl in items_dict.items():
            tpl_h, tpl_w = tpl.shape[:2]
            if tpl_h > strip_h or tpl_w > strip_w:
                continue
            res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
            res_w = res.shape[1]
            # 隣の牌が帯に少しはみ出して最大スコアを奪わないよう、中心座標の範囲だけに絞る
            mx_lo = max(0, int(np.ceil(min_cx - cx1 - tpl_w / 2.0)))
            mx_hi = min(res_w - 1, int(np.floor(max_cx - cx1 - tpl_w / 2.0)))
            if mx_hi < mx_lo:
                continue
            sub_res = res[:, mx_lo : mx_hi + 1]
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(sub_res)
            score = float(max_v)
            if score < template_threshold or score <= best_score:
                continue

            mx = mx_lo + int(max_l[0])
            my = int(max_l[1])
            match_cx = cx1 + mx + tpl_w / 2.0
            match_bot = cy1 + my + tpl_h
            if abs(match_bot - row_bot) > max_bot_diff:
                continue
            if any(
                abs(match_cx - ((t.x - base_x) + t.width / 2.0)) < min_center_dist
                for t in existing_tiles
            ):
                continue

            best_score = score
            best_code = code
            best_loc = (mx, my)
            best_dict = items_dict
            best_box = (base_x + cx1 + mx, base_y + cy1 + my, tpl_w, tpl_h)
        # 似た牌で先に高い点が出ても、全部の登録画像とくらべてから決める
        if best_score >= HYBRID_FAST_ACCEPT:
            break

    if best_code is None or best_box is None or best_dict is None:
        return None
    if best_code in _RED_FIVE_PAIRS:
        b_cx = best_box[0] - base_x + best_box[2] / 2.0
        best_code, best_score, best_loc = _resolve_red_five_tie(
            strip,
            best_dict,
            best_code,
            best_score,
            best_loc,
            b_cx,
            cx1,
            row_mw * 0.40,
        )
        btpl = best_dict[best_code]
        best_box = (base_x + cx1 + best_loc[0], base_y + cy1 + best_loc[1], btpl.shape[1], btpl.shape[0])
    bx, by, bw, bh = best_box
    return DetectedTile(code=best_code, x=bx, y=by, width=bw, height=bh, score=best_score)


def _recover_missing_tiles_hybrid(
    image: np.ndarray,
    scaled_dicts: list[dict[str, np.ndarray]],
    tiles: list[DetectedTile],
    base_x: int,
    base_y: int,
    template_threshold: float,
    side_tiles: int,
) -> list[DetectedTile]:
    """AIが取りこぼした手牌のすき間・両端を、登録画像テンプレートで補完する。"""
    if not (2 <= len(tiles) < 14):
        return tiles

    result = sorted(tiles, key=lambda t: t.x)
    row_mw = float(np.median([t.width for t in result]))
    row_mh = float(np.median([t.height for t in result]))
    row_top = float(np.median([t.y - base_y for t in result]))
    row_bot = float(np.median([(t.y - base_y) + t.height for t in result]))
    if row_mw <= 0 or row_mh <= 0:
        return result

    py_top = max(12, int(row_mh * 0.75))
    py_bot = max(8, int(row_mh * 0.30))
    strip_y1 = int(round(row_top - py_top))
    strip_y2 = int(round(row_bot + py_bot))
    gap_threshold = min(template_threshold, HYBRID_GAP_MIN_THRESHOLD)

    # Pass A: 手牌の途中にできたすき間（最大6枚まで補完）
    for _ in range(6):
        if len(result) >= 14:
            break
        recovered_any = False
        for i in range(1, len(result)):
            prev = result[i - 1]
            curr = result[i]
            prev_local_x = prev.x - base_x
            curr_local_x = curr.x - base_x
            gap = curr_local_x - (prev_local_x + prev.width)
            if gap < row_mw * 0.65:
                continue
            prev_cx = prev_local_x + prev.width / 2.0
            curr_cx = curr_local_x + curr.width / 2.0
            hit = _match_template_in_strip(
                image=image,
                scaled_dicts=scaled_dicts,
                x1=int(round(prev_local_x + prev.width - row_mw * 0.25)),
                y1=strip_y1,
                x2=int(round(curr_local_x + row_mw * 0.25)),
                y2=strip_y2,
                min_cx=prev_cx + row_mw * 0.72,
                max_cx=curr_cx - row_mw * 0.72,
                existing_tiles=result,
                row_mw=row_mw,
                row_mh=row_mh,
                row_bot=row_bot,
                base_x=base_x,
                base_y=base_y,
                template_threshold=gap_threshold,
            )
            if hit is not None:
                result.append(hit)
                result.sort(key=lambda t: t.x)
                recovered_any = True
                break
        if not recovered_any:
            break

    # Pass B: 右端（ツモ牌など）の取りこぼし（鳴き牌が右にないときだけ）（続けて取りこぼした分も、3枚まで）
    for _ in range(3):
        if len(result) >= 14 or side_tiles != 0:
            break
        last = result[-1]
        last_local_x = last.x - base_x
        last_right = last_local_x + last.width
        last_cx = last_local_x + last.width / 2.0
        hit = _match_template_in_strip(
            image=image,
            scaled_dicts=scaled_dicts,
            x1=int(round(last_right - row_mw * 0.20)),
            y1=strip_y1,
            x2=int(round(last_right + row_mw * 1.85)),
            y2=strip_y2,
            min_cx=last_cx + row_mw * 0.78,
            max_cx=last_right + row_mw * 1.25,
            existing_tiles=result,
            row_mw=row_mw,
            row_mh=row_mh,
            row_bot=row_bot,
            base_x=base_x,
            base_y=base_y,
            template_threshold=template_threshold,
        )
        if hit is None:
            break
        result.append(hit)
        result.sort(key=lambda t: t.x)

    # Pass C: 左端の取りこぼし（続けて取りこぼした分も、3枚まで）
    for _ in range(3):
        if len(result) >= 14:
            break
        first = result[0]
        first_local_x = first.x - base_x
        first_cx = first_local_x + first.width / 2.0
        hit = _match_template_in_strip(
            image=image,
            scaled_dicts=scaled_dicts,
            x1=int(round(first_local_x - row_mw * 1.45)),
            y1=strip_y1,
            x2=int(round(first_local_x + row_mw * 0.20)),
            y2=strip_y2,
            min_cx=first_local_x - row_mw * 0.85,
            max_cx=first_cx - row_mw * 0.78,
            existing_tiles=result,
            row_mw=row_mw,
            row_mh=row_mh,
            row_bot=row_bot,
            base_x=base_x,
            base_y=base_y,
            template_threshold=template_threshold,
        )
        if hit is None:
            break
        result.append(hit)
        result.sort(key=lambda t: t.x)

    return result


def recognize_hand_hybrid(
    captured: CapturedScreen,
    model_path: Path,
    templates_dir: Path,
    conf_threshold: float = 0.22,
    template_threshold: float = HYBRID_TEMPLATE_THRESHOLD,
    search_region: Optional[tuple[int, int, int, int]] = None,
    use_band_hint: bool = False,
) -> HandReading:
    """ハイブリッド読み取り：AIで素早く牌の位置を見つけ、登録済み画像で1枚ずつ照合・補正する。

    - 登録していない牌はそのまま AI の判定を残すため、0〜36枚の一部登録でも動く
    - 黄色い背（上側）を含めて手動登録した画像にも対応するよう上側を広めに切り出す
    - 平坦なダミー画像や隣の牌への横ズレ誤反応を防ぐ
    - 赤5と通常5の判定が近いときは色差で見分ける
    """
    global _tile_memo, _tile_memo_key
    t_start = time.perf_counter()
    ai_reading = recognize_hand_ai(
        captured,
        model_path,
        conf_threshold=conf_threshold,
        search_region=search_region,
        use_band_hint=use_band_hint,
    )
    t_ai_done = time.perf_counter()
    last_timing.clear()
    last_timing["ai"] = t_ai_done - t_start
    if not ai_reading.tiles:
        return ai_reading

    # 先に幅の中央値だけ仮計算して、キャッシュされたスケール済みテンプレートを引く
    base_dicts = _get_scaled_hybrid_templates(templates_dir, [1.0])
    if not base_dicts or not base_dicts[0]:
        return ai_reading

    ai_mw = float(np.median([t.width for t in ai_reading.tiles]))
    tpl_mw = float(np.median([tp.shape[1] for tp in base_dicts[0].values()]))
    ratio = (ai_mw / tpl_mw) if tpl_mw > 0 else 1.0
    scales_to_try = [1.0] if 0.92 <= ratio <= 1.08 else [ratio, 1.0]
    scaled_dicts = base_dicts if scales_to_try == [1.0] else _get_scaled_hybrid_templates(templates_dir, scales_to_try)
    if not scaled_dicts:
        return ai_reading

    image = captured.image_bgr
    img_h, img_w = image.shape[:2]
    base_x, base_y = captured.offset_x, captured.offset_y

    row_mw = float(np.median([t.width for t in ai_reading.tiles]))

    # 登録画像・画面の大きさ・読み取り方が変わったら、前回の照合結果は使わない
    resolved_dir = templates_dir.resolve()
    memo_key = (
        str(resolved_dir),
        _template_files_signature(resolved_dir),
        tuple(round(sc, 3) for sc in scales_to_try),
        image.shape,
        round(float(template_threshold), 4),
        _cache_generation,
    )
    with _tile_memo_lock:
        old_memo = list(_tile_memo) if _tile_memo_key == memo_key else []
    reused = [0]

    def _refine_with_memo(tile: DetectedTile) -> tuple[DetectedTile, Optional[_TileMemo]]:
        """前回と同じ場所に同じ見た目の牌があれば、照合し直さずに前回の結果を使う。"""
        sig = _tile_signature(image, tile.x - base_x, tile.y - base_y, tile.width, tile.height)
        if sig is not None:
            m = _find_tile_memo(old_memo, tile.x, tile.y, tile.width, tile.height, sig)
            if m is not None:
                reused[0] += 1
                new_m = _TileMemo(tile.x, tile.y, tile.width, tile.height, m.signature, m.accepted, m.code, m.score)
                if m.accepted:
                    return DetectedTile(m.code, tile.x, tile.y, tile.width, tile.height, m.score), new_m
                return tile, new_m
        result = _refine_one(tile)
        if sig is None:
            return result, None
        accepted = result is not tile
        return result, _TileMemo(
            tile.x, tile.y, tile.width, tile.height, sig, accepted, result.code, float(result.score)
        )

    def _refine_one(tile: DetectedTile) -> DetectedTile:
        lx = tile.x - base_x
        ly = tile.y - base_y
        tw = tile.width
        th = tile.height
        # AIの枠が細すぎる（牌の一部しか囲めていない）ときは、列のふつうの幅で探す
        if tw < row_mw * 0.8:
            cx0 = lx + tw / 2.0
            tw = int(round(row_mw))
            lx = int(round(cx0 - tw / 2.0))

        px = max(6, int(tw * 0.22))
        py_top = max(12, int(th * 0.75))
        py_bot = max(8, int(th * 0.30))
        x1 = max(0, lx - px)
        x2 = min(img_w, lx + tw + px)
        y1 = max(0, ly - py_top)
        y2 = min(img_h, ly + th + py_bot)
        patch = image[y1:y2, x1:x2]
        patch_h, patch_w = patch.shape[:2]

        tile_cx = lx + tw / 2.0
        max_cx_diff = max(6.0, tw * 0.35)

        best_code: Optional[str] = None
        best_score = -1.0
        best_loc: tuple[int, int] = (0, 0)
        best_dict: Optional[dict[str, np.ndarray]] = None

        # 高速チェック：まず AI が判定した牌（と赤5/通常5の相方）だけ先に照合する
        priority_codes = [tile.code]
        partner = _RED_FIVE_PAIRS.get(tile.code)
        if partner is not None:
            priority_codes.append(partner)

        first_dict = scaled_dicts[0]
        for code in priority_codes:
            tpl = first_dict.get(code)
            if tpl is None:
                continue
            tpl_h, tpl_w = tpl.shape[:2]
            if tpl_h > patch_h or tpl_w > patch_w:
                continue
            res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
            score = float(max_v)
            if score <= best_score:
                continue
            match_cx = x1 + max_l[0] + tpl_w / 2.0
            if abs(match_cx - tile_cx) > max_cx_diff:
                continue
            best_score = score
            best_code = code
            best_loc = (int(max_l[0]), int(max_l[1]))
            best_dict = first_dict

        if best_code is not None and best_dict is not None and best_score >= HYBRID_FAST_ACCEPT:
            best_code, best_score, best_loc = _resolve_red_five_tie(
                patch, best_dict, best_code, best_score, best_loc, tile_cx, x1, max_cx_diff
            )
            return DetectedTile(
                code=best_code, x=tile.x, y=tile.y, width=tile.width, height=tile.height, score=best_score
            )

        checked_first = set(priority_codes)
        for s_idx, items_dict in enumerate(scaled_dicts):
            for code, tpl in items_dict.items():
                if s_idx == 0 and code in checked_first:
                    continue
                tpl_h, tpl_w = tpl.shape[:2]
                if tpl_h > patch_h or tpl_w > patch_w:
                    continue
                res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
                _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
                score = float(max_v)
                if score <= best_score:
                    continue
                match_cx = x1 + max_l[0] + tpl_w / 2.0
                if abs(match_cx - tile_cx) > max_cx_diff:
                    continue
                best_score = score
                best_code = code
                best_loc = (int(max_l[0]), int(max_l[1]))
                best_dict = items_dict
            # 似た牌（同じ色の3と5など）で先に高い点が出ても、全部の登録画像とくらべてから決める
            if best_score >= HYBRID_FAST_ACCEPT:
                break

        if best_code is not None and best_dict is not None and best_code in _RED_FIVE_PAIRS:
            best_code, best_score, best_loc = _resolve_red_five_tie(
                patch, best_dict, best_code, best_score, best_loc, tile_cx, x1, max_cx_diff
            )

        accept = best_score >= template_threshold or (
            tile.score < HYBRID_LOW_AI_CONF and best_score >= HYBRID_LOW_AI_TEMPLATE_THRESHOLD
        )
        if best_code is not None and accept:
            return DetectedTile(
                code=best_code,
                x=tile.x,
                y=tile.y,
                width=tile.width,
                height=tile.height,
                score=best_score,
            )
        return tile

    pairs = list(_hybrid_pool.map(_refine_with_memo, ai_reading.tiles))
    refined_tiles = [tile for tile, _m in pairs]
    with _tile_memo_lock:
        _tile_memo = [m for _t, m in pairs if m is not None]
        _tile_memo_key = memo_key
    last_timing["reused"] = float(reused[0])
    refined_tiles = _recover_missing_tiles_hybrid(
        image=image,
        scaled_dicts=scaled_dicts,
        tiles=refined_tiles,
        base_x=base_x,
        base_y=base_y,
        template_threshold=template_threshold,
        side_tiles=ai_reading.side_tiles,
    )

    # 大きく取りこぼしたときだけ、手牌の横帯に絞って登録画像テンプレートで読み直す
    needs_strip_fallback = (
        len(base_dicts[0]) >= 10
        and len(refined_tiles) >= 2
        and (
            len(refined_tiles) not in _VALID_HAND_COUNTS
            or _has_internal_gap(refined_tiles)
            or (len(refined_tiles) <= 8 and ai_reading.side_tiles < 4)
        )
    )
    if needs_strip_fallback:
        row_mh = float(np.median([t.height for t in refined_tiles]))
        row_top = min(t.y - base_y for t in refined_tiles)
        row_bot = max((t.y - base_y) + t.height for t in refined_tiles)
        if row_mh > 0:
            if search_region is not None:
                sx1 = max(0, int(search_region[0]))
                sx2 = min(img_w, int(search_region[0] + search_region[2]))
            else:
                sx1 = 0
                sx2 = img_w
            sy1 = max(0, int(round(row_top - row_mh * 1.1)))
            sy2 = min(img_h, int(round(row_bot + row_mh * 0.6)))
            if sx2 > sx1 and sy2 > sy1:
                tpl_reading = recognize_hand(
                    captured,
                    templates_dir,
                    threshold=0.82,
                    search_region=(sx1, sy1, sx2 - sx1, sy2 - sy1),
                    use_band_hint=False,
                )
                if len(refined_tiles) < len(tpl_reading.tiles) <= 14:
                    return tpl_reading

    # AIが手牌の端を読み落としていても、登録画像で補った手牌の列で次の読み取りの帯を決める
    if (
        search_region is None
        and len(refined_tiles) >= 10
        and ai_reading.side_tiles == 0
        and len(refined_tiles) in _VALID_HAND_COUNTS
        and not _has_internal_gap(refined_tiles)
    ):
        _remember_hand_band(refined_tiles, base_x, base_y, img_w, img_h)

    return HandReading(
        tiles=refined_tiles,
        scale=ai_reading.scale,
        side_tiles=ai_reading.side_tiles,
        other_tiles=ai_reading.other_tiles,
        all_found=ai_reading.all_found,
    )
