"""④ 切る牌の計算モジュール（mahjongライブラリで向聴数・受け入れを計算）。"""

from dataclasses import dataclass, field
from typing import Optional

from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.shanten import Shanten

from tiles import TILE_BY_CODE, codes_to_34_array

VALID_HAND_COUNTS = (2, 5, 8, 11, 14)
DRAGON_INDICES = (31, 32, 33)  # 白・發・中
_DRAGON_NAMES = {31: "白", 32: "發", 33: "中"}
_SUIT_NAMES = {0: "萬子（マンズ）", 1: "筒子（ピンズ）", 2: "索子（ソウズ）"}

TARGET_YAKU_AUTO = "auto"
TARGET_YAKU_RIICHI = "riichi"
TARGET_YAKU_TANYAO = "tanyao"
TARGET_YAKU_YAKUHAI = "yakuhai"
TARGET_YAKU_CHIITOI = "chiitoi"
TARGET_YAKU_HONITSU = "honitsu"
TARGET_YAKU_TOITOI = "toitoi"
TARGET_YAKU_KOKUSHI = "kokushi"

TARGET_YAKU_CHOICES: list[tuple[str, str]] = [
    (TARGET_YAKU_AUTO, "おまかせ（いちばん勝ちやすい手）"),
    (TARGET_YAKU_RIICHI, "リーチ（鳴かずに早く上がる）"),
    (TARGET_YAKU_TANYAO, "タンヤオ（2〜8の数字だけ）"),
    (TARGET_YAKU_YAKUHAI, "役牌（白・發・中）"),
    (TARGET_YAKU_CHIITOI, "チートイツ（同じ牌2枚を7組）"),
    (TARGET_YAKU_HONITSU, "ホンイツ・チンイツ（1色あつめ）"),
    (TARGET_YAKU_TOITOI, "トイトイ（同じ牌3枚を4組）"),
    (TARGET_YAKU_KOKUSHI, "国士無双（1・9・漢字を全種）"),
]
_VALID_TARGET_YAKU = {code for code, _ in TARGET_YAKU_CHOICES}
_TARGET_YAKU_LABELS = dict(TARGET_YAKU_CHOICES)

_YAKU_JA = {
    "Riichi": "リーチ",
    "Double Riichi": "ダブリー",
    "Ippatsu": "一発",
    "Menzen Tsumo": "ツモ",
    "Pinfu": "ピンフ",
    "Tanyao": "タンヤオ",
    "Iipeiko": "イーペーコー",
    "Ryanpeikou": "リャンペーコー",
    "Chiitoitsu": "チートイツ",
    "Toitoi": "トイトイ",
    "San Ankou": "三暗刻",
    "Honitsu": "ホンイツ",
    "Chinitsu": "チンイツ",
    "Sanshoku Doujun": "三色",
    "Sanshoku Doukou": "三色同刻",
    "Ittsu": "一気通貫",
    "Chanta": "チャンタ",
    "Junchan": "ジュンチャン",
    "Honroutou": "ホンロウ",
    "Shousangen": "小三元",
    "Yakuhai (haku)": "白",
    "Yakuhai (hatsu)": "發",
    "Yakuhai (chun)": "中",
    "Yakuhai (east)": "東",
    "Yakuhai (south)": "南",
    "Yakuhai (west)": "西",
    "Yakuhai (north)": "北",
    "Yakuhai (wind of place)": "場風",
    "Yakuhai (wind of round)": "自風",
    "Aka Dora": "赤ドラ",
    "Dora": "ドラ",
}

_HAND_CALCULATOR = HandCalculator()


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
    advice_headline: str = ""
    strategy_note: str = ""


def _tie_break_priority(tile_code: str) -> int:
    """向聴数と受け入れ枚数が同じときに、先に切りやすい牌ほど小さい数を返す。

    基本のセオリーとして、伸びにくい牌（風牌 → 三元牌 → 1・9 → 2・8 → 3〜7）
    の順に切るようにする。
    """
    num, suit = tile_code[0], tile_code[1]
    if suit == "z":
        return 0 if num in ("1", "2", "3", "4") else 1
    if num in ("1", "9"):
        return 2
    if num in ("2", "8"):
        return 3
    return 4


def _is_all_tanyao(counts_34: list[int]) -> bool:
    for idx, qty in enumerate(counts_34):
        if qty <= 0:
            continue
        if idx >= 27:
            return False
        rank = idx % 9
        if rank == 0 or rank == 8:
            return False
    return True


def _terminal_or_honor_count(counts_34: list[int]) -> int:
    total = 0
    for idx, qty in enumerate(counts_34):
        if qty <= 0:
            continue
        if idx >= 27 or (idx % 9) in (0, 8):
            total += qty
    return total


def _is_yaochuu_34(idx_34: int) -> bool:
    return idx_34 >= 27 or (idx_34 % 9) in (0, 8)


def _off_suit_count(counts_34: list[int], target_suit: Optional[int]) -> int:
    """指定した色（target_suit）以外の数牌の枚数を数える（字牌は含めない）。"""
    total = 0
    for idx, qty in enumerate(counts_34):
        if qty <= 0 or idx >= 27:
            continue
        if target_suit is None or (idx // 9) != target_suit:
            total += qty
    return total


def _toitoi_shanten(counts_34: list[int], total_hand_tiles: int) -> int:
    """トイトイ（刻子4組＋雀頭1組）だけの向聴数を計算する。"""
    completed_melds = max(0, (14 - total_hand_tiles) // 3)
    triplets = sum(1 for qty in counts_34 if qty >= 3)
    pairs = sum(1 for qty in counts_34 if qty == 2)
    total_triplets = min(4, triplets + completed_melds)
    return 8 - 2 * total_triplets - min(pairs, max(0, 5 - total_triplets))


def _dragon_tier(counts_34: list[int]) -> int:
    """三元牌（白・發・中）のそろい具合（小さいほど良い）。"""
    max_dragon = max(counts_34[d] for d in DRAGON_INDICES)
    if max_dragon >= 3:
        return 0
    if max_dragon == 2:
        return 1
    if max_dragon == 1:
        return 2
    return 3


def _calc_shanten_for_target(
    shanten_calc: Shanten,
    counts_34: list[int],
    total_tiles: int,
    is_closed: bool,
    effective_target: str,
) -> int:
    if effective_target == TARGET_YAKU_CHIITOI:
        return shanten_calc.calculate_shanten_for_chiitoitsu_hand(counts_34.copy())
    if effective_target == TARGET_YAKU_KOKUSHI:
        return shanten_calc.calculate_shanten_for_kokushi_hand(counts_34.copy())
    if effective_target == TARGET_YAKU_TOITOI:
        return _toitoi_shanten(counts_34, total_tiles)
    if effective_target == TARGET_YAKU_YAKUHAI:
        return shanten_calc.calculate_shanten(
            counts_34.copy(),
            use_chiitoitsu=False,
            use_kokushi=False,
        )
    if effective_target in (TARGET_YAKU_TANYAO, TARGET_YAKU_HONITSU):
        return shanten_calc.calculate_shanten(
            counts_34.copy(),
            use_chiitoitsu=is_closed,
            use_kokushi=False,
        )
    return shanten_calc.calculate_shanten(
        counts_34.copy(),
        use_chiitoitsu=is_closed,
        use_kokushi=is_closed,
    )


def _dominant_suit(counts_34: list[int]) -> tuple[Optional[int], int]:
    """いちばん多い数牌の組と、(その組＋字牌) の合計枚数を返す。"""
    suit_totals = [0, 0, 0]
    honors = 0
    for idx, qty in enumerate(counts_34):
        if qty <= 0:
            continue
        if idx >= 27:
            honors += qty
        else:
            suit_totals[idx // 9] += qty
    best_suit = max(range(3), key=lambda s: suit_totals[s])
    return (best_suit if suit_totals[best_suit] > 0 else None, suit_totals[best_suit] + honors)


def _open_yaku_names(counts_34: list[int]) -> list[str]:
    """鳴き手（11・8・5・2枚）で成立しやすい役を初心者向けの言葉で返す。"""
    names: list[str] = []
    for idx in DRAGON_INDICES:
        if counts_34[idx] >= 3:
            names.append(f"{_DRAGON_NAMES[idx]}の3枚組")
    if _is_all_tanyao(counts_34):
        names.append("タンヤオ（2〜8だけ）")
    suits = {idx // 9 for idx, qty in enumerate(counts_34) if qty > 0 and idx < 27}
    if len(suits) == 1:
        suit_idx = next(iter(suits))
        names.append(f"{_SUIT_NAMES[suit_idx]}あつめ（1色）")
    total = sum(counts_34)
    if total >= 5 and all(qty in (0, 2, 3, 4) for qty in counts_34):
        pairs = sum(1 for qty in counts_34 if qty == 2)
        if pairs <= 2:
            names.append("同じ牌を3枚ずつ（トイトイ）")
    return names


def _codes_to_136_with_draw(hand_codes_13: list[str], draw_idx_34: int) -> tuple[list[int], int, bool]:
    """13枚の手牌コードと上がり牌（34種）を、重複のない136枚IDへ変換する。"""
    red_indices = {4, 13, 22}  # 5m, 5p, 5s
    used: set[int] = set()
    tiles_136: list[int] = []
    has_aka_dora = True

    for code in hand_codes_13:
        tile = TILE_BY_CODE[code]
        idx_34 = tile.index_34
        base = idx_34 * 4
        if tile.is_red:
            chosen = base
        elif idx_34 in red_indices:
            chosen = next((base + o for o in (1, 2, 3) if base + o not in used), None)
            if chosen is None:
                chosen = base
                has_aka_dora = False
        else:
            chosen = next((base + o for o in range(4) if base + o not in used), base)
        used.add(chosen)
        tiles_136.append(chosen)

    draw_base = draw_idx_34 * 4
    if draw_idx_34 in red_indices:
        win_tile = next((draw_base + o for o in (1, 2, 3) if draw_base + o not in used), None)
        if win_tile is None:
            win_tile = draw_base
            has_aka_dora = False
    else:
        win_tile = next((draw_base + o for o in range(4) if draw_base + o not in used), draw_base)
    tiles_136.append(win_tile)
    return tiles_136, win_tile, has_aka_dora


def _translate_yaku_names(yaku_list: list[object]) -> list[str]:
    names: list[str] = []
    for yaku in yaku_list:
        raw = getattr(yaku, "name", "")
        if not raw:
            continue
        ja = _YAKU_JA.get(raw, raw)
        if ja not in names:
            names.append(ja)
    return names


def _evaluate_tenpai_candidate(
    after_codes_13: list[str],
    after_34: list[int],
    original_34: list[int],
    useful_indices: list[int],
    is_closed: bool,
) -> tuple[float, list[str], int]:
    """テンパイ候補の期待値（待ち枚数×点数・役）を評価する。

    Returns:
        (eval_score, best_yaku_ja, best_points)
    """
    if not useful_indices:
        return 0.0, [], 0

    if not is_closed:
        ev = 0.0
        best_yaku: list[str] = []
        for draw_idx in useful_indices:
            rem = 4 - original_34[draw_idx]
            if rem <= 0:
                continue
            test_34 = after_34.copy()
            test_34[draw_idx] += 1
            yaku_names = _open_yaku_names(test_34)
            if yaku_names:
                ev += rem * 1.6
                if len(yaku_names) > len(best_yaku):
                    best_yaku = yaku_names
            else:
                ev += rem * 0.6
        return ev, best_yaku, 0

    ev = 0.0
    best_yaku = []
    best_points = 0
    for draw_idx in useful_indices:
        rem = 4 - original_34[draw_idx]
        if rem <= 0:
            continue
        points = 1000
        yaku_ja: list[str] = []
        try:
            tiles_136, win_tile, has_aka = _codes_to_136_with_draw(after_codes_13, draw_idx)
            cfg = HandConfig(
                is_riichi=True,
                options=OptionalRules(has_open_tanyao=True, has_aka_dora=has_aka),
            )
            res = _HAND_CALCULATOR.estimate_hand_value(tiles_136, win_tile, config=cfg)
            if not res.error and res.cost and res.cost.get("total", 0) > 0:
                points = int(res.cost["total"])
                yaku_ja = _translate_yaku_names(res.yaku or [])
        except Exception:
            points = 1000
            yaku_ja = []

        ev += rem * (points ** 0.60)
        if points > best_points or (points == best_points and len(yaku_ja) > len(best_yaku)):
            best_points = points
            best_yaku = yaku_ja

    return ev, best_yaku, best_points


_YAOCHUU_INDICES = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def _candidate_wait_indices(counts_34: list[int], is_closed: bool) -> set[int]:
    """上がり待ちになり得る牌種だけを厳密に絞って返す（計算結果は全探索と完全一致）。"""
    waits: set[int] = set()
    yaochuu_kinds = 0
    for idx, qty in enumerate(counts_34):
        if qty <= 0:
            continue
        waits.add(idx)
        if idx < 27:
            rank = idx % 9
            if rank > 0:
                waits.add(idx - 1)
            if rank < 8:
                waits.add(idx + 1)
            if rank in (0, 8):
                yaochuu_kinds += 1
        else:
            yaochuu_kinds += 1
    if is_closed and yaochuu_kinds >= 11:
        waits.update(_YAOCHUU_INDICES)
    return waits


def _two_step_tenpai_quality(
    shanten_calc: Shanten,
    after_34: list[int],
    original_34: list[int],
    useful_indices: list[int],
    is_closed: bool,
) -> float:
    """1向聴から1枚引いてテンパイしたときの、平均の上がり待ち枚数を計算する。"""
    ukeire_total = 0
    weighted_waits = 0.0

    for draw_idx in useful_indices:
        rem = 4 - original_34[draw_idx]
        if rem <= 0:
            continue
        ukeire_total += rem
        temp_34 = after_34.copy()
        temp_34[draw_idx] += 1

        best_waits = 0
        for d_idx in range(34):
            if temp_34[d_idx] <= 0:
                continue
            temp_34[d_idx] -= 1
            if shanten_calc.calculate_shanten(
                temp_34.copy(),
                use_chiitoitsu=is_closed,
                use_kokushi=is_closed,
            ) == 0:
                waits = 0
                for w_idx in _candidate_wait_indices(temp_34, is_closed):
                    w_rem = 4 - temp_34[w_idx]
                    if w_rem <= 0:
                        continue
                    temp_34[w_idx] += 1
                    if shanten_calc.calculate_shanten(
                        temp_34.copy(),
                        use_chiitoitsu=is_closed,
                        use_kokushi=is_closed,
                    ) == -1:
                        waits += w_rem
                    temp_34[w_idx] -= 1
                if waits > best_waits:
                    best_waits = waits
            temp_34[d_idx] += 1

        weighted_waits += rem * best_waits

    return weighted_waits / max(1, ukeire_total)


def _hand_value_bonus(after_codes_13: list[str], after_34: list[int], is_closed: bool) -> float:
    """1向聴以上で「高い手・役ありの手」を残すための小さな加点。"""
    bonus = 0.0
    red_count = sum(1 for code in after_codes_13 if TILE_BY_CODE[code].is_red)
    bonus += 0.8 * red_count

    for idx in DRAGON_INDICES:
        if after_34[idx] >= 3:
            bonus += 0.7
        elif after_34[idx] == 2:
            bonus += 0.25

    if not is_closed:
        if _open_yaku_names(after_34):
            bonus += 2.5
        elif _terminal_or_honor_count(after_34) == 1:
            bonus += 0.4
    else:
        if _is_all_tanyao(after_34):
            bonus += 0.6
        _best_suit, suit_plus_honor = _dominant_suit(after_34)
        if suit_plus_honor >= 10:
            bonus += 0.5
    return bonus


def _build_beginner_guidance(
    best: DiscardCandidate,
    after_34: list[int],
    is_closed: bool,
    best_yaku_ja: list[str],
    shanten_calc: Shanten,
) -> tuple[str, str]:
    """初心者にもすぐ分かる1行の行動ヒントと狙いを返す。"""
    if best.shanten_after == 0:
        if is_closed:
            # 赤ドラ・ドラは役ではないので、役とは分けて書く
            yaku_only = [y for y in best_yaku_ja if y not in ("赤ドラ", "ドラ")]
            dora_txt = "＋赤ドラ" if "赤ドラ" in best_yaku_ja else ""
            if yaku_only:
                yaku_txt = "・".join(yaku_only[:4])
                return ("切ったらリーチ！", f"狙い：リーチ（予想の役：{yaku_txt}）{dora_txt}")
            if dora_txt:
                return ("切ったらリーチ！", f"狙い：リーチ{dora_txt}")
            return ("切ったらリーチ！", "狙い：リーチ（あと1枚で上がり！）")
        if best_yaku_ja:
            return ("あと1枚で上がり！", f"狙い：{'／'.join(best_yaku_ja[:2])}")
        return ("あと1枚で上がり！", "狙い：鳴いた役で上がり待ち（※鳴いた牌に役がないと上がれないので注意）")

    if not is_closed:
        open_names = _open_yaku_names(after_34)
        if open_names:
            return ("", f"狙い：{'／'.join(open_names[:2])}")
        return ("", "狙い：鳴いた役をいかして早く上がる")

    best_suit, suit_plus_honor = _dominant_suit(after_34)
    if best_suit is not None and suit_plus_honor >= 10:
        return ("", f"狙い：{_SUIT_NAMES[best_suit]}あつめ（1色）＋リーチ")
    if _is_all_tanyao(after_34):
        return ("", "狙い：2〜8の数字だけ（タンヤオ）＋リーチ")
    for idx in DRAGON_INDICES:
        if after_34[idx] >= 2:
            return ("", f"狙い：{_DRAGON_NAMES[idx]}を3枚そろえる＋リーチ")
    pairs = sum(1 for qty in after_34 if qty >= 2)
    if pairs >= 4:
        chiitoi_sh = shanten_calc.calculate_shanten_for_chiitoitsu_hand(after_34.copy())
        reg_sh = shanten_calc.calculate_shanten_for_regular_hand(after_34.copy())
        if chiitoi_sh <= reg_sh:
            return ("", "狙い：同じ牌2枚を7組（チートイツ）")
    return ("", "狙い：いちばん早くリーチ（ふつうの上がり）")


def calculate_best_discard(
    hand_codes: list[str],
    target_yaku: str = TARGET_YAKU_AUTO,
) -> DiscardAnalysis:
    """手牌から、向聴数と受け入れ枚数に基づいておすすめの切る牌を計算する。

    注意:
        他家の河やドラ表示牌は考慮せず、手牌の中だけで計算するシンプルな骨組みです。
        同じ牌種（例: 赤5と通常5）を両方持っている場合は、通常5を優先して切ります。
    """
    if target_yaku not in _VALID_TARGET_YAKU:
        target_yaku = TARGET_YAKU_AUTO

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
    effective_target = target_yaku
    fallback_note = ""
    if not is_closed and target_yaku in (TARGET_YAKU_RIICHI, TARGET_YAKU_CHIITOI, TARGET_YAKU_KOKUSHI):
        effective_target = TARGET_YAKU_AUTO
        fallback_note = "※鳴いているためこの役は作れません（おまかせで計算中）"

    shanten_calc = Shanten()
    current_shanten = _calc_shanten_for_target(
        shanten_calc,
        original_34,
        count,
        is_closed,
        effective_target,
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

    honitsu_suit: Optional[int] = None
    if effective_target == TARGET_YAKU_HONITSU:
        honitsu_suit, _ = _dominant_suit(original_34)

    candidates: list[DiscardCandidate] = []
    for idx_34, (slot_idx, code, _is_red) in chosen_slot_by_index.items():
        if idx_34 not in eval_cache:
            after_34 = original_34.copy()
            after_34[idx_34] -= 1
            shanten_after = _calc_shanten_for_target(
                shanten_calc,
                after_34,
                count - 1,
                is_closed,
                effective_target,
            )

            ukeire_count = 0
            useful_indices: list[int] = []
            for draw_idx in range(34):
                remaining = 4 - original_34[draw_idx]
                if remaining <= 0:
                    continue
                if effective_target == TARGET_YAKU_TANYAO and _is_yaochuu_34(draw_idx):
                    continue
                if (
                    effective_target == TARGET_YAKU_HONITSU
                    and draw_idx < 27
                    and honitsu_suit is not None
                    and (draw_idx // 9) != honitsu_suit
                ):
                    continue
                after_34[draw_idx] += 1
                shanten_draw = _calc_shanten_for_target(
                    shanten_calc,
                    after_34,
                    count,
                    is_closed,
                    effective_target,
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

    if not candidates:
        return DiscardAnalysis(
            current_shanten=current_shanten,
            is_agari=False,
            best_candidate=None,
            candidates=[],
        )

    min_shanten = min(c.shanten_after for c in candidates)
    after_34_by_slot: dict[int, list[int]] = {}
    for c in candidates:
        idx_34 = TILE_BY_CODE[c.tile_code].index_34
        after_34 = original_34.copy()
        after_34[idx_34] -= 1
        after_34_by_slot[c.hand_slot_index] = after_34

    if effective_target in (TARGET_YAKU_AUTO, TARGET_YAKU_RIICHI):
        eval_scores: dict[int, float] = {}
        tenpai_yaku_by_slot: dict[int, list[str]] = {}

        for c in candidates:
            after_34 = after_34_by_slot[c.hand_slot_index]
            after_codes_13 = [code for i, code in enumerate(hand_codes) if i != c.hand_slot_index]

            if c.shanten_after == min_shanten:
                if min_shanten == 0:
                    ev, yaku_ja, _pts = _evaluate_tenpai_candidate(
                        after_codes_13,
                        after_34,
                        original_34,
                        c.useful_tile_indices,
                        is_closed,
                    )
                    eval_scores[c.hand_slot_index] = ev
                    tenpai_yaku_by_slot[c.hand_slot_index] = yaku_ja
                elif min_shanten == 1:
                    avg_waits = _two_step_tenpai_quality(
                        shanten_calc,
                        after_34,
                        original_34,
                        c.useful_tile_indices,
                        is_closed,
                    )
                    yaku_bonus = _hand_value_bonus(after_codes_13, after_34, is_closed)
                    eval_scores[c.hand_slot_index] = (
                        c.ukeire_count * (1.0 + 0.12 * min(avg_waits, 12.0)) * (1.0 + 0.10 * yaku_bonus)
                    )
                else:
                    yaku_bonus = _hand_value_bonus(after_codes_13, after_34, is_closed)
                    eval_scores[c.hand_slot_index] = c.ukeire_count * (1.0 + 0.08 * yaku_bonus)
            else:
                eval_scores[c.hand_slot_index] = float(c.ukeire_count)

        candidates.sort(
            key=lambda c: (
                c.shanten_after,
                -round(eval_scores[c.hand_slot_index], 4),
                -c.ukeire_count,
                1 if TILE_BY_CODE[c.tile_code].is_red else 0,
                _tie_break_priority(c.tile_code),
                c.hand_slot_index,
            )
        )

        best = candidates[0]
        yaku_ja = tenpai_yaku_by_slot.get(best.hand_slot_index, [])
        advice_headline, strategy_note = _build_beginner_guidance(
            best,
            after_34_by_slot[best.hand_slot_index],
            is_closed,
            yaku_ja,
            shanten_calc,
        )
        if effective_target == TARGET_YAKU_RIICHI:
            if best.shanten_after == 0 and yaku_ja:
                strategy_note = f"狙い（指定中）：リーチ（予想の役：{'・'.join(yaku_ja[:4])}）"
            else:
                strategy_note = "狙い（指定中）：リーチ（鳴かずに早く上がる）"
        if fallback_note:
            strategy_note = f"{strategy_note}　{fallback_note}"
    else:
        has_any_dragon = any(original_34[d] > 0 for d in DRAGON_INDICES)

        def _target_sort_key(c: DiscardCandidate) -> tuple[int, ...]:
            after_34 = after_34_by_slot[c.hand_slot_index]
            tile = TILE_BY_CODE[c.tile_code]
            is_red = 1 if tile.is_red else 0
            tie = _tie_break_priority(c.tile_code)
            if effective_target == TARGET_YAKU_TANYAO:
                return (_terminal_or_honor_count(after_34), c.shanten_after, -c.ukeire_count, is_red, tie, c.hand_slot_index)
            if effective_target == TARGET_YAKU_HONITSU:
                return (_off_suit_count(after_34, honitsu_suit), c.shanten_after, -c.ukeire_count, is_red, tie, c.hand_slot_index)
            if effective_target == TARGET_YAKU_YAKUHAI and has_any_dragon:
                within = 0 if c.shanten_after <= min_shanten + 1 else 1
                return (within, _dragon_tier(after_34), c.shanten_after, -c.ukeire_count, is_red, tie, c.hand_slot_index)
            if effective_target == TARGET_YAKU_KOKUSHI:
                return (c.shanten_after, -c.ukeire_count, 0 if not _is_yaochuu_34(tile.index_34) else 1, is_red, tie, c.hand_slot_index)
            return (c.shanten_after, -c.ukeire_count, is_red, tie, c.hand_slot_index)

        candidates.sort(key=_target_sort_key)
        best = candidates[0]
        if best.shanten_after == 0:
            advice_headline = "切ったらリーチ！" if is_closed else "あと1枚で上がり！"
        else:
            advice_headline = ""

        if effective_target == TARGET_YAKU_HONITSU and honitsu_suit is not None:
            strategy_note = f"狙い（指定中）：{_SUIT_NAMES[honitsu_suit]}あつめ（ホンイツ・チンイツ）"
        elif effective_target == TARGET_YAKU_YAKUHAI and not has_any_dragon:
            strategy_note = "狙い（指定中）：役牌（白・發・中） ※手牌にまだないため通常効率で計算中"
        else:
            strategy_note = f"狙い（指定中）：{_TARGET_YAKU_LABELS[effective_target]}"

    return DiscardAnalysis(
        current_shanten=current_shanten,
        is_agari=False,
        best_candidate=best,
        candidates=candidates,
        advice_headline=advice_headline,
        strategy_note=strategy_note,
    )
