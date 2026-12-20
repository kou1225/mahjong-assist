"""麻雀牌（34種＋赤ドラ3種＝計37種）の定義と変換ヘルパー。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TileInfo:
    """1種類の麻雀牌を表す情報。"""

    code: str      # ファイル名や内部処理で使う短いコード（例: "1m", "0m", "1z"）
    label: str     # 画面に表示する初心者向けの日本語名
    index_34: int  # mahjongライブラリの34配列で使う番号（0〜33）
    is_red: bool   # 赤ドラかどうか


ALL_TILES: list[TileInfo] = [
    # 萬子（マンズ）
    TileInfo("1m", "一萬（1マン）", 0, False),
    TileInfo("2m", "二萬（2マン）", 1, False),
    TileInfo("3m", "三萬（3マン）", 2, False),
    TileInfo("4m", "四萬（4マン）", 3, False),
    TileInfo("5m", "五萬（5マン）", 4, False),
    TileInfo("0m", "赤五萬（赤5マン）", 4, True),
    TileInfo("6m", "六萬（6マン）", 5, False),
    TileInfo("7m", "七萬（7マン）", 6, False),
    TileInfo("8m", "八萬（8マン）", 7, False),
    TileInfo("9m", "九萬（9マン）", 8, False),
    # 筒子（ピンズ）
    TileInfo("1p", "一筒（1ピン）", 9, False),
    TileInfo("2p", "二筒（2ピン）", 10, False),
    TileInfo("3p", "三筒（3ピン）", 11, False),
    TileInfo("4p", "四筒（4ピン）", 12, False),
    TileInfo("5p", "五筒（5ピン）", 13, False),
    TileInfo("0p", "赤五筒（赤5ピン）", 13, True),
    TileInfo("6p", "六筒（6ピン）", 14, False),
    TileInfo("7p", "七筒（7ピン）", 15, False),
    TileInfo("8p", "八筒（8ピン）", 16, False),
    TileInfo("9p", "九筒（9ピン）", 17, False),
    # 索子（ソウズ）
    TileInfo("1s", "一索（1ソウ）", 18, False),
    TileInfo("2s", "二索（2ソウ）", 19, False),
    TileInfo("3s", "三索（3ソウ）", 20, False),
    TileInfo("4s", "四索（4ソウ）", 21, False),
    TileInfo("5s", "五索（5ソウ）", 22, False),
    TileInfo("0s", "赤五索（赤5ソウ）", 22, True),
    TileInfo("6s", "六索（6ソウ）", 23, False),
    TileInfo("7s", "七索（7ソウ）", 24, False),
    TileInfo("8s", "八索（8ソウ）", 25, False),
    TileInfo("9s", "九索（9ソウ）", 26, False),
    # 字牌（ジハイ）
    TileInfo("1z", "東（トン）", 27, False),
    TileInfo("2z", "南（ナン）", 28, False),
    TileInfo("3z", "西（シャー）", 29, False),
    TileInfo("4z", "北（ペー）", 30, False),
    TileInfo("5z", "白（ハク）", 31, False),
    TileInfo("6z", "發（ハツ）", 32, False),
    TileInfo("7z", "中（チュン）", 33, False),
]

TILE_BY_CODE: dict[str, TileInfo] = {tile.code: tile for tile in ALL_TILES}
TILE_BY_LABEL: dict[str, TileInfo] = {tile.label: tile for tile in ALL_TILES}

# 34配列の番号（0〜33）から通常牌（赤ドラではない牌）のコードへ変換する辞書
NON_RED_CODE_BY_INDEX_34: dict[int, str] = {
    tile.index_34: tile.code for tile in ALL_TILES if not tile.is_red
}


def code_to_label(code: str) -> str:
    """牌コード（例: "1m"）を日本語表示名に変換する。"""
    tile = TILE_BY_CODE.get(code)
    return tile.label if tile is not None else code


def index_34_to_label(index_34: int) -> str:
    """34配列の番号（0〜33）を日本語表示名に変換する。"""
    code = NON_RED_CODE_BY_INDEX_34.get(index_34)
    if code is None:
        return f"不明({index_34})"
    return TILE_BY_CODE[code].label


def codes_to_34_array(tile_codes: list[str]) -> list[int]:
    """牌コードのリストを、mahjongライブラリ用の長さ34の枚数配列に変換する。"""
    tiles_34 = [0] * 34
    for code in tile_codes:
        tile = TILE_BY_CODE.get(code)
        if tile is None:
            raise ValueError(f"未対応の牌コードが含まれています: {code}")
        tiles_34[tile.index_34] += 1
    return tiles_34
