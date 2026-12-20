"""鳴き（ポン・チー）の目安を計算するモジュール。

相手の手番（手牌が 13・10・7・4 枚）のときに、
「どの牌なら鳴いてよいか／鳴かない方がよいか」と「鳴いたあとに切る牌」を返します。

注意:
    場風・自風・ドラ・他家の捨て牌・すでに晒した鳴き面子の役は画面からは分からないため、
    前提条件が必要な候補には「場風・自風のときだけ役あり」「タンヤオ（喰いタンありなら）」
    などの注記を付けて安全側に判定します。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from mahjong.shanten import Shanten

from modules.screen_capture import CapturedScreen
from tiles import codes_to_34_array, index_34_to_label

CALL_HAND_COUNTS = (4, 7, 10, 13)
DRAGON_INDICES = (31, 32, 33)  # 白・發・中
WIND_INDICES = (27, 28, 29, 30)  # 東・南・西・北

BUTTON_PON_CODE = "btn_pon"
BUTTON_CHI_CODE = "btn_chi"
CALL_BUTTON_ITEMS: list[tuple[str, str]] = [
    (BUTTON_PON_CODE, "【鳴きボタン】ポン"),
    (BUTTON_CHI_CODE, "【鳴きボタン】チー"),
]


@dataclass(frozen=True)
class CallButtonsDetected:
    """画面上で見つかった鳴きボタン。"""

    has_pon: bool = False
    has_chi: bool = False

    @property
    def any_detected(self) -> bool:
        return self.has_pon or self.has_chi


@dataclass
class CallOption:
    """1種類の鳴き（ポンまたはチー）の候補。"""

    call_type: str  # "pon" または "chi"
    target_index_34: int
    use_indices_34: tuple[int, int]
    discard_index_34: int
    shanten_after: int
    ukeire_count: int
    reason: str
    is_conditional: bool  # 場風・自風やルール・既鳴きの役確認が必要なら True


@dataclass
class CallAnalysis:
    """手牌全体に対する鳴きの分析結果。"""

    current_shanten: int
    is_closed: bool
    pon_options: list[CallOption]
    chi_options: list[CallOption]
    error_message: Optional[str] = None


def _is_all_tanyao(counts_34: list[int]) -> bool:
    """2〜8の数牌だけで構成されているか。"""
    for idx, qty in enumerate(counts_34):
        if qty <= 0:
            continue
        if idx >= 27:
            return False
        rank = idx % 9
        if rank == 0 or rank == 8:
            return False
    return True


def _is_flush(counts_34: list[int]) -> bool:
    """数牌が1種類だけ（ホンイツ／チンイツ）か。"""
    suits = {idx // 9 for idx, qty in enumerate(counts_34) if qty > 0 and idx < 27}
    return len(suits) == 1


def _find_dragon_triplet(after_34: list[int]) -> Optional[int]:
    """鳴いて切ったあとの手牌に三元牌の暗刻（3枚）が残っているか。"""
    for idx in DRAGON_INDICES:
        if after_34[idx] >= 3:
            return idx
    return None


def _short_tile_name(idx_34: int) -> str:
    label = index_34_to_label(idx_34)
    return label.split("（")[0]


def _classify_yaku_reason(
    call_type: str,
    target_idx: int,
    meld_indices: tuple[int, int, int],
    after_34: list[int],
    is_closed: bool,
    shanten_after: int,
) -> Optional[tuple[str, bool]]:
    """鳴いてよい役条件を満たすかを判定し、(理由文, 条件付きフラグ) を返す。"""
    combined = after_34.copy()
    for m_idx in meld_indices:
        combined[m_idx] += 1

    # 1. 三元牌（白・發・中）のポンは常に役確定
    if call_type == "pon" and target_idx in DRAGON_INDICES:
        if shanten_after <= 2:
            return (f"役牌（{_short_tile_name(target_idx)}）で役確定", False)
        return None

    # 以降の候補はテンパイ〜1向聴に進む場合だけおすすめする
    if shanten_after > 1:
        return None

    # 2. すでに手牌に三元牌の暗刻（3枚）がある
    dragon_idx = _find_dragon_triplet(after_34)
    if dragon_idx is not None:
        return (f"役牌（{_short_tile_name(dragon_idx)}）あり", False)

    # 3. 染め手（ホンイツ／チンイツ）
    if _is_flush(combined):
        return ("染め手（ホンイツ／チンイツ）", False)

    # 4. タンヤオ（喰いタン）
    if _is_all_tanyao(combined):
        return ("タンヤオ（喰いタンありなら役あり）", True)

    # 5. 風牌（東・南・西・北）のポン
    if call_type == "pon" and target_idx in WIND_INDICES:
        return ("場風・自風のときだけ役あり", True)

    # 6. すでに鳴いている手（10・7・4枚）は前提役があればテンパイ・1向聴へ進めてよい
    if not is_closed:
        return ("すでに役があるなら", True)

    return None


def _tie_break_priority_34(idx_34: int) -> int:
    """同じ向聴数・受け入れ枚数のときに、伸びにくい牌から先に切るための優先順位。"""
    if 27 <= idx_34 <= 30:
        return 0
    if 31 <= idx_34 <= 33:
        return 1
    rank = idx_34 % 9
    if rank in (0, 8):
        return 2
    if rank in (1, 7):
        return 3
    return 4


def _best_discard_after_call(
    shanten_calc: Shanten,
    after_call_34: list[int],
    used_for_remaining_34: list[int],
    forbidden_discards: set[int],
    current_shanten: int,
) -> Optional[tuple[int, int, int]]:
    """鳴いて2枚除いた手牌から最良の1枚切りを探す。

    Returns:
        (discard_idx, shanten_after, ukeire_count)。向聴数が進まない場合は None。
    """
    best: Optional[tuple[int, int, int, int, int]] = None  # (shanten, -ukeire, priority, discard_idx, ukeire)

    for d_idx in range(34):
        if after_call_34[d_idx] <= 0 or d_idx in forbidden_discards:
            continue
        rem_34 = after_call_34.copy()
        rem_34[d_idx] -= 1
        shanten_after = shanten_calc.calculate_shanten(
            rem_34.copy(),
            use_chiitoitsu=False,
            use_kokushi=False,
        )
        if shanten_after >= current_shanten:
            continue

        ukeire = 0
        for draw_idx in range(34):
            remaining = 4 - used_for_remaining_34[draw_idx]
            if remaining <= 0:
                continue
            rem_34[draw_idx] += 1
            shanten_draw = shanten_calc.calculate_shanten(
                rem_34.copy(),
                use_chiitoitsu=False,
                use_kokushi=False,
            )
            rem_34[draw_idx] -= 1
            if shanten_draw < shanten_after:
                ukeire += remaining

        score = (shanten_after, -ukeire, _tie_break_priority_34(d_idx), d_idx, ukeire)
        if best is None or score < best:
            best = score

    if best is None:
        return None
    return (best[3], best[0], best[4])


def _chi_patterns(target_idx: int) -> list[tuple[tuple[int, int], set[int]]]:
    """数牌 target_idx をチーする際の (手牌から出す2枚, 食い替え禁止の牌集合)。"""
    if target_idx >= 27:
        return []
    suit = target_idx // 9
    rank = target_idx % 9
    patterns: list[tuple[tuple[int, int], set[int]]] = []

    # (t-2, t-1) でチー：反対スジ t-3 も食い替え禁止
    if rank >= 2:
        u1, u2 = suit * 9 + (rank - 2), suit * 9 + (rank - 1)
        forbid = {target_idx}
        if rank >= 3:
            forbid.add(suit * 9 + (rank - 3))
        patterns.append(((u1, u2), forbid))

    # (t-1, t+1) でチー（カンチャン）：t のみ食い替え禁止
    if 1 <= rank <= 7:
        u1, u2 = suit * 9 + (rank - 1), suit * 9 + (rank + 1)
        patterns.append(((u1, u2), {target_idx}))

    # (t+1, t+2) でチー：反対スジ t+3 も食い替え禁止
    if rank <= 6:
        u1, u2 = suit * 9 + (rank + 1), suit * 9 + (rank + 2)
        forbid = {target_idx}
        if rank <= 5:
            forbid.add(suit * 9 + (rank + 3))
        patterns.append(((u1, u2), forbid))

    return patterns


def _sort_key(opt: CallOption) -> tuple[int, int, int, int]:
    return (
        1 if opt.is_conditional else 0,
        opt.shanten_after,
        -opt.ukeire_count,
        opt.target_index_34,
    )


def analyze_calls(hand_codes: list[str]) -> CallAnalysis:
    """手牌（13・10・7・4枚）から、鳴いてよいポン・チーの候補を計算する。"""
    count = len(hand_codes)
    if count not in CALL_HAND_COUNTS:
        return CallAnalysis(
            current_shanten=0,
            is_closed=count >= 13,
            pon_options=[],
            chi_options=[],
            error_message=(
                f"鳴きの目安は手牌が 13・10・7・4 枚のときに計算します（今は {count} 枚です）。"
            ),
        )

    try:
        original_34 = codes_to_34_array(hand_codes)
    except ValueError as exc:
        return CallAnalysis(
            current_shanten=0,
            is_closed=count == 13,
            pon_options=[],
            chi_options=[],
            error_message=f"手牌の内容に問題があります：{exc}",
        )

    for qty in original_34:
        if qty > 4:
            return CallAnalysis(
                current_shanten=0,
                is_closed=count == 13,
                pon_options=[],
                chi_options=[],
                error_message="同じ種類の牌が5枚以上になっています。読み取り結果を直してください。",
            )

    is_closed = count == 13
    shanten_calc = Shanten()
    current_shanten = shanten_calc.calculate_shanten(
        original_34.copy(),
        use_chiitoitsu=is_closed,
        use_kokushi=is_closed,
    )

    # すでにテンパイしているなら鳴かずに上がり待ちを勧める
    if current_shanten <= 0:
        return CallAnalysis(
            current_shanten=current_shanten,
            is_closed=is_closed,
            pon_options=[],
            chi_options=[],
        )

    pon_options: list[CallOption] = []
    chi_best_by_target: dict[int, CallOption] = {}

    # ポン候補
    for t_idx in range(34):
        if not (2 <= original_34[t_idx] <= 3):
            continue
        after_call_34 = original_34.copy()
        after_call_34[t_idx] -= 2
        used_34 = original_34.copy()
        used_34[t_idx] += 1  # 相手から鳴いた1枚も含めて残り枚数を数える

        best_d = _best_discard_after_call(
            shanten_calc,
            after_call_34,
            used_34,
            forbidden_discards={t_idx},
            current_shanten=current_shanten,
        )
        if best_d is None:
            continue

        d_idx, shanten_after, ukeire = best_d
        after_discard_34 = after_call_34.copy()
        after_discard_34[d_idx] -= 1
        yaku = _classify_yaku_reason(
            call_type="pon",
            target_idx=t_idx,
            meld_indices=(t_idx, t_idx, t_idx),
            after_34=after_discard_34,
            is_closed=is_closed,
            shanten_after=shanten_after,
        )
        if yaku is None:
            continue
        reason, is_cond = yaku
        pon_options.append(
            CallOption(
                call_type="pon",
                target_index_34=t_idx,
                use_indices_34=(t_idx, t_idx),
                discard_index_34=d_idx,
                shanten_after=shanten_after,
                ukeire_count=ukeire,
                reason=reason,
                is_conditional=is_cond,
            )
        )

    # チー候補
    for t_idx in range(27):
        if original_34[t_idx] >= 4:
            continue
        for (u1, u2), forbid in _chi_patterns(t_idx):
            if original_34[u1] <= 0 or original_34[u2] <= 0:
                continue
            after_call_34 = original_34.copy()
            after_call_34[u1] -= 1
            after_call_34[u2] -= 1
            used_34 = original_34.copy()
            used_34[t_idx] += 1

            best_d = _best_discard_after_call(
                shanten_calc,
                after_call_34,
                used_34,
                forbidden_discards=forbid,
                current_shanten=current_shanten,
            )
            if best_d is None:
                continue

            d_idx, shanten_after, ukeire = best_d
            after_discard_34 = after_call_34.copy()
            after_discard_34[d_idx] -= 1
            yaku = _classify_yaku_reason(
                call_type="chi",
                target_idx=t_idx,
                meld_indices=(t_idx, u1, u2),
                after_34=after_discard_34,
                is_closed=is_closed,
                shanten_after=shanten_after,
            )
            if yaku is None:
                continue
            reason, is_cond = yaku
            opt = CallOption(
                call_type="chi",
                target_index_34=t_idx,
                use_indices_34=(u1, u2),
                discard_index_34=d_idx,
                shanten_after=shanten_after,
                ukeire_count=ukeire,
                reason=reason,
                is_conditional=is_cond,
            )
            prev = chi_best_by_target.get(t_idx)
            if prev is None or _sort_key(opt) < _sort_key(prev):
                chi_best_by_target[t_idx] = opt

    pon_options.sort(key=_sort_key)
    chi_options = sorted(chi_best_by_target.values(), key=_sort_key)

    return CallAnalysis(
        current_shanten=current_shanten,
        is_closed=is_closed,
        pon_options=pon_options,
        chi_options=chi_options,
    )


def has_registered_call_buttons(templates_dir: Path) -> bool:
    """「ポン」または「チー」ボタンの画像が登録されているか返す。"""
    return any((templates_dir / f"{code}.png").is_file() for code, _label in CALL_BUTTON_ITEMS)


def _match_button_image(screen_bgr: np.ndarray, tpl_bgr: np.ndarray, threshold: float) -> bool:
    scr_h, scr_w = screen_bgr.shape[:2]
    tpl_h, tpl_w = tpl_bgr.shape[:2]
    if tpl_h == 0 or tpl_w == 0 or tpl_h > scr_h or tpl_w > scr_w:
        return False

    # 高速化のため、ボタン画像が十分大きいときは 0.5 倍に縮小して照合する
    if min(tpl_h, tpl_w) >= 32 and scr_h >= 64 and scr_w >= 64:
        small_scr = cv2.resize(screen_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        small_tpl = cv2.resize(
            tpl_bgr,
            (max(1, tpl_w // 2), max(1, tpl_h // 2)),
            interpolation=cv2.INTER_AREA,
        )
        if small_tpl.shape[0] <= small_scr.shape[0] and small_tpl.shape[1] <= small_scr.shape[1]:
            res = cv2.matchTemplate(small_scr, small_tpl, cv2.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_l, _max_l = cv2.minMaxLoc(res)
            if max_v >= threshold:
                return True
            if max_v < threshold - 0.12:
                return False

    res = cv2.matchTemplate(screen_bgr, tpl_bgr, cv2.TM_CCOEFF_NORMED)
    _min_v, max_v, _min_l, _max_l = cv2.minMaxLoc(res)
    return float(max_v) >= threshold


def detect_call_buttons(
    captured: CapturedScreen,
    templates_dir: Path,
    threshold: float = 0.80,
) -> CallButtonsDetected:
    """登録された「ポン」「チー」ボタン画像が画面に出ているか判定する。"""
    if not templates_dir.exists():
        return CallButtonsDetected()

    flags: dict[str, bool] = {BUTTON_PON_CODE: False, BUTTON_CHI_CODE: False}
    for code, _label in CALL_BUTTON_ITEMS:
        path = templates_dir / f"{code}.png"
        if not path.is_file():
            continue
        try:
            raw_bytes = path.read_bytes()
            if not raw_bytes:
                continue
            tpl = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            tpl = None
        if tpl is None:
            continue
        flags[code] = _match_button_image(captured.image_bgr, tpl, threshold)

    return CallButtonsDetected(has_pon=flags[BUTTON_PON_CODE], has_chi=flags[BUTTON_CHI_CODE])
