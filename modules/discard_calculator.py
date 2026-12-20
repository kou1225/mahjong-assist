"""④ 切る牌の計算モジュール（mahjongライブラリで向聴数・受け入れを計算）。"""

from dataclasses import dataclass, field
from typing import Optional

from mahjong.shanten import Shanten

from tiles import TILE_BY_CODE, codes_to_34_array

VALID_HAND_COUNTS = (2, 5, 8, 11, 14)


@dataclass
class DiscardCandidate:
    """「この牌を切った場合」の評価結果。"""

    hand_slot_index: int
    tile_code: str
    shanten_after: int
    ukeire_count: int
    useful_tile_indices: list[int] = field(default_factory=list)


@dataclass
class DiscardAnalysis:
    """手牌全体の分析結果。"""

    current_shanten: int
    is_agari: bool
    best_candidate: Optional[DiscardCandidate]
    candidates: list[DiscardCandidate]
    error_message: Optional[str] = None


def calculate_best_discard(hand_codes: list[str]) -> DiscardAnalysis:
    """手牌から、向聴数と受け入れ枚数に基づいておすすめの切る牌を計算する。

    注意:
        他家の河やドラ表示牌は考慮せず、手牌の中だけで計算するシンプルな骨組みです。
        同じ牌種（例: 赤5と通常5）を両方持っている場合は、通常5を優先して切ります。
    """
    count = len(hand_codes)
    if count not in VALID_HAND_COUNTS:
        if count + 1 in VALID_HAND_COUNTS:
            message = (
                f"今の手牌は {count} 枚です。牌を1枚引いて（ツモして）{count + 1} 枚になってから、"
                "もう一度「画面を読み取って計算する」を押してください。\n"
                "（読み取りもれの場合は「牌を1枚追加する」で足せます）"
            )
        else:
            message = (
                f"今の手牌は {count} 枚です。"
                "切る牌を計算するには、手牌が14枚"
                "（鳴いている場合は 11・8・5・2 枚）になるように手で直してください。"
            )
        return DiscardAnalysis(
            current_shanten=0,
            is_agari=False,
            best_candidate=None,
            candidates=[],
            error_message=message,
        )

    try:
        original_34 = codes_to_34_array(hand_codes)
    except ValueError as exc:
        return DiscardAnalysis(
            current_shanten=0,
            is_agari=False,
            best_candidate=None,
            candidates=[],
            error_message=f"手牌の内容に問題があります：{exc}",
        )

    for qty in original_34:
        if qty > 4:
            return DiscardAnalysis(
                current_shanten=0,
                is_agari=False,
                best_candidate=None,
                candidates=[],
                error_message="同じ種類の牌が5枚以上になっています。読み取り結果を直してください。",
            )

    # 14枚のときのみ七対子・国士無双も判定する（鳴き手は通常形のみ）
    is_closed = count == 14
    shanten_calc = Shanten()
    current_shanten = shanten_calc.calculate_shanten(
        original_34.copy(),
        use_chiitoitsu=is_closed,
        use_kokushi=is_closed,
    )

    if current_shanten == -1:
        return DiscardAnalysis(
            current_shanten=-1,
            is_agari=True,
            best_candidate=None,
            candidates=[],
        )

    # 34種類の牌種ごとに1枚切った結果をキャッシュして重複計算を防ぐ
    eval_cache: dict[int, tuple[int, int, list[int]]] = {}
    chosen_slot_by_index: dict[int, tuple[int, str, bool]] = {}

    for slot_idx, code in enumerate(hand_codes):
        tile = TILE_BY_CODE[code]
        idx_34 = tile.index_34
        prev = chosen_slot_by_index.get(idx_34)
        # 同じ牌種（例: 赤5と通常5）なら、赤ドラではない方を優先して切る候補にする
        if prev is None or (prev[2] and not tile.is_red):
            chosen_slot_by_index[idx_34] = (slot_idx, code, tile.is_red)

    candidates: list[DiscardCandidate] = []
    for idx_34, (slot_idx, code, _is_red) in chosen_slot_by_index.items():
        if idx_34 not in eval_cache:
            after_34 = original_34.copy()
            after_34[idx_34] -= 1
            shanten_after = shanten_calc.calculate_shanten(
                after_34.copy(),
                use_chiitoitsu=is_closed,
                use_kokushi=is_closed,
            )

            ukeire_count = 0
            useful_indices: list[int] = []
            for draw_idx in range(34):
                remaining = 4 - original_34[draw_idx]
                if remaining <= 0:
                    continue
                after_34[draw_idx] += 1
                shanten_draw = shanten_calc.calculate_shanten(
                    after_34.copy(),
                    use_chiitoitsu=is_closed,
                    use_kokushi=is_closed,
                )
                after_34[draw_idx] -= 1

                if shanten_draw < shanten_after:
                    ukeire_count += remaining
                    useful_indices.append(draw_idx)

            eval_cache[idx_34] = (shanten_after, ukeire_count, useful_indices)

        shanten_after, ukeire_count, useful_indices = eval_cache[idx_34]
        candidates.append(
            DiscardCandidate(
                hand_slot_index=slot_idx,
                tile_code=code,
                shanten_after=shanten_after,
                ukeire_count=ukeire_count,
                useful_tile_indices=useful_indices,
            )
        )

    candidates.sort(
        key=lambda c: (
            c.shanten_after,
            -c.ukeire_count,
            1 if TILE_BY_CODE[c.tile_code].is_red else 0,
            c.hand_slot_index,
        )
    )

    return DiscardAnalysis(
        current_shanten=current_shanten,
        is_agari=False,
        best_candidate=candidates[0] if candidates else None,
        candidates=candidates,
    )
