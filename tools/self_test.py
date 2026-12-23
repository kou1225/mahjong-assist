"""自己テスト: 合成した麻雀画面（本物のゲーム画像は使わない）で、読み取りと計算を確かめる。

使い方: python tools/self_test.py   （失敗があると終了コード1）
"""
import pathlib
import sys
import tempfile

# Windowsの画面(コンソール)でも日本語を表示できるようにする
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import synth_screen as synth  # noqa: E402
from modules.discard_calculator import calculate_best_discard  # noqa: E402
from modules.screen_capture import CapturedScreen  # noqa: E402
from modules.tile_recognizer import recognize_hand  # noqa: E402
from tiles import ALL_TILES  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("OK  " if ok else "NG  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def make_templates(folder):
    codes = [t.code for t in ALL_TILES]
    for i in range(0, len(codes), 14):
        img, boxes = synth.screen(codes[i:i + 14], seed=99 + i)
        for code, x, y in boxes:
            m = 2
            crop = img[y - m:y + synth.TH + m, x - m:x + synth.TW + m]
            (folder / f"{code}.png").write_bytes(cv2.imencode(".png", crop)[1].tobytes())


def read(img, folder):
    cap = CapturedScreen(img, 0, 0, img.shape[1], img.shape[0])
    return recognize_hand(cap, folder)


def main():
    hand = "1m 2m 3m 0m 5m 4p 5p 6p 7s 8s 9s 5z 5z 2s".split()
    river = "1z 2z 9m 9p 5z 3s 7z 6z 1s 2s 8m 3p".split()
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        make_templates(folder)

        r = read(synth.screen(hand, seed=1)[0], folder)
        check("手牌だけ", [t.code for t in r.tiles] == hand, [t.code for t in r.tiles])
        r = read(synth.screen(hand, river, 1.0, seed=2)[0], folder)
        check("捨て牌を手牌に混ぜない", [t.code for t in r.tiles] == hand, [t.code for t in r.tiles])
        img = synth.screen(hand, river, 0.8, seed=4)[0]
        small = cv2.resize(img, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
        r = read(small, folder)
        check("画面が小さくなっても読める", [t.code for t in r.tiles] == hand, [t.code for t in r.tiles])
        big = cv2.resize(img, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_LINEAR)
        r = read(big, folder)
        check("画面が大きくなっても読める", [t.code for t in r.tiles] == hand, [t.code for t in r.tiles])
        m_hand = "1m 2m 3m 4p 5p 6p 7s 8s 5z 5z 2s".split()
        r = read(synth.screen(m_hand, river, 0.8, seed=6, melds="7z 7z 7z".split())[0], folder)
        check("鳴いた牌を手牌に混ぜない", [t.code for t in r.tiles] == m_hand and r.side_tiles == 3,
              ([t.code for t in r.tiles], r.side_tiles))
        blank = np.full((1080, 1920, 3), (40, 110, 50), np.uint8)
        r = read(blank, folder)
        check("牌がない画面では何も出さない", r.tiles == [], [t.code for t in r.tiles])

    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 1z 5z 5z 2s".split())
    check("テンパイを取る牌を選ぶ", a.best_candidate and a.best_candidate.tile_code == "2s"
          and a.best_candidate.ukeire_count == 4)
    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 1z 2s 3s 4s".split())
    check("上がりの形を見分ける", a.is_agari)
    a = calculate_best_discard("2m 3m 4m 5m 6m 7m 3p 4p 5p 6p 7s 8s 9s 9s".split())
    check("テンパイでは「切ったらリーチ！」と狙いを出す",
          a.advice_headline == "切ったらリーチ！" and a.strategy_note.startswith("狙い："),
          (a.advice_headline, a.strategy_note))
    import random
    import time
    rnd = random.Random(1)
    wall = [t.code for t in ALL_TILES if not t.is_red for _ in range(4)]
    worst = 0.0
    for _ in range(100):
        rnd.shuffle(wall)
        t0 = time.perf_counter()
        calculate_best_discard(wall[:14])
        worst = max(worst, time.perf_counter() - t0)
    check("切る牌の計算は1回1秒以内（ランダムな手100回）", worst < 1.0, f"{worst:.2f}秒")
    a = calculate_best_discard("0m 5m 1p 2p 3p 4p 5p 6p 7s 8s 9s 1z 1z 3m".split())
    check("赤ドラを残す", a.best_candidate and a.best_candidate.tile_code == "5m")
    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 5z 5z 9m".split())
    check("鳴いた手(11枚)も計算する", a.best_candidate and a.best_candidate.tile_code == "9m")
    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 1z 5z 5z".split())
    check("13枚なら引いてからと案内する", a.error_message is not None and "引いて" in a.error_message)

    check_ai()
    check_calls()
    check_v6()

    print("失敗:", len(failures))
    return 1 if failures else 0


def check_ai():
    """AIで読む仕組み（同梱モデルの読み込み・窓に分けた読み取り）を確かめる。"""
    from modules import ai_recognizer as ai
    from modules.tile_recognizer import DetectedTile

    model = ROOT / "models" / ai.DEFAULT_MODEL_NAME
    check("AIモデルが同梱されている", model.is_file())
    if not model.is_file():
        return
    _session, names, imgsz = ai._load_session(model)
    check("AIモデルの牌の種類が37種で、想定どおりの並び", names == ai.FALLBACK_CLASS_NAMES and imgsz == 640,
          (len(names), imgsz))
    blank = np.full((1080, 1920, 3), (40, 110, 50), np.uint8)
    r = ai.recognize_hand_ai(CapturedScreen(blank, 0, 0, 1920, 1080), model)
    check("AI: 牌がない画面では何も出さない", r.tiles == [], [t.code for t in r.tiles])

    # 画面を窓に分けて読んだ結果のつなぎ合わせを、決まった答えを返す偽のAIで確かめる
    hand = "1m 2m 3m 0m 5m 4p 5p 6p 7s 8s 9s 5z 5z 2s".split()
    img, boxes = synth.screen(hand, seed=3)
    base_ptr = img.__array_interface__["data"][0]

    def fake_detect(_s, _n, _i, crop, _c, scale_override=None):
        off = crop.__array_interface__["data"][0] - base_ptr
        oy, ox = divmod(off // 3, img.shape[1])
        h, w = crop.shape[:2]
        if w >= img.shape[1]:
            return []  # 全体を縮めると小さすぎて読めない状況をまねる
        out = []
        for code, x, y in boxes:
            x1, y1 = max(x, ox), max(y, oy)
            x2, y2 = min(x + synth.TW, ox + w), min(y + synth.TH, oy + h)
            if x2 - x1 > 8 and y2 - y1 > 8:
                whole = x1 == x and x2 == x + synth.TW
                out.append(DetectedTile(code, x1 - ox, y1 - oy, x2 - x1, y2 - y1, 0.9 if whole else 0.95))
        return out

    real_detect, real_load = ai._detect_on_crop, ai._load_session
    try:
        ai._detect_on_crop = fake_detect
        ai._load_session = lambda _p: (None, ai.FALLBACK_CLASS_NAMES, 640)
        r = ai.recognize_hand_ai(CapturedScreen(img, 0, 0, img.shape[1], img.shape[0]), model)
        ok = [t.code for t in r.tiles] == hand and all(t.width == synth.TW for t in r.tiles)
        check("AI: 小さい牌は画面を分けて読み、切れた牌を混ぜない", ok, [(t.code, t.width) for t in r.tiles])
    finally:
        ai._detect_on_crop, ai._load_session = real_detect, real_load


def check_calls():
    """鳴きの目安（ポン・チー）を確かめる。"""
    from modules.call_advisor import analyze_calls

    a = analyze_calls("1m 2m 3m 4p 5p 6p 7s 8s 9s 2z 5z 5z 9m".split())
    check("鳴き: 白の対子はポンしてよい", any(o.target_index_34 == 31 for o in a.pon_options),
          [o.target_index_34 for o in a.pon_options])
    a = analyze_calls("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 1z 5z 5z".split())
    check("鳴き: テンパイ中は鳴かない", a.current_shanten == 0 and not a.pon_options and not a.chi_options)
    a = analyze_calls("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 5z".split())
    check("鳴き: 枚数が合わないときは知らせる", a.error_message is not None)


def check_v6():
    """v6 で足した、狙う役・カン・ハイブリッド読み取りを確かめる。"""
    from modules import ai_recognizer as ai
    from modules.call_advisor import analyze_ankan
    from modules.discard_calculator import TARGET_YAKU_CHOICES
    from modules.tile_recognizer import DetectedTile

    hand = "1m 2m 3m 0m 5m 4p 5p 6p 7s 8s 9s 5z 5z 2s".split()
    ok = True
    for code, _label in TARGET_YAKU_CHOICES:
        a = calculate_best_discard(hand, target_yaku=code)
        ok = ok and a.best_candidate is not None
    check("狙う役: どの役を選んでも切る牌を出す", ok)
    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 5z 5z 9m".split(), target_yaku="chiitoi")
    check("狙う役: 鳴いた手で門前の役を選んだら、おまかせで計算する",
          a.best_candidate is not None and "おまかせ" in a.strategy_note, a.strategy_note)
    split = ai._is_plausible_meld_split
    w = 60.0
    check("AI: 相手の番の手牌10枚＋鳴いた牌3枚は、すき間が牌2枚分より狭くても分ける",
          split(10, 3, w * 1.5, w) and split(7, 6, w * 1.5, w))
    check("AI: 読み落としで空いた「4枚＋5枚」は鳴いた牌とみなさない",
          not split(4, 5, w * 2.0, w) and not split(9, 4, w * 2.0, w))

    # 鳴いた組の横向きの1枚を読み落としても、手牌の枚数がずれない
    from modules.tile_recognizer import _split_hand_and_side

    def make_row(spec):
        tiles, x = [], 100
        for n, gap in spec:
            x += int(gap * synth.TW)
            for _ in range(n):
                tiles.append(DetectedTile("1m", x, 900, synth.TW - 2, synth.TH, 0.9))
                x += synth.TW
        return tiles

    meld_cases = [
        ([(10, 0), (1, 1.6), (1, 1.0)], 10),  # 相手の番: 手牌10枚＋鳴いた組（横の1枚を読み落とし）
        ([(7, 0), (1, 1.6), (1, 1.0), (2, 0.5)], 7),  # 相手の番: 手牌7枚＋鳴いた2組（各1枚読み落とし）
        ([(11, 0), (2, 1.6)], 11),  # 自分の番: 手牌11枚＋鳴いた組の残り2枚
        ([(10, 0), (1, 0.5), (2, 1.5)], 11),  # 自分の番: 手牌10枚＋ツモ＋鳴いた組の残り2枚
        ([(13, 0), (1, 0.5)], 14),  # 自分の番: 鳴きなし、ツモ牌はふつうに入れる
    ]
    ok_tpl = all(len(_split_hand_and_side(make_row(sp))[0]) == n for sp, n in meld_cases)
    ok_ai = all(len(ai._pick_hand_row_ai(make_row(sp), prefer_bottom=True)[0]) == n for sp, n in meld_cases)
    check("鳴いた組の横の牌を読み落としても、手牌の枚数がずれない（登録画像・AIの両方）", ok_tpl and ok_ai)
    ok_close = len(_split_hand_and_side(make_row([(10, 0), (1, 1.0), (1, 1.0)]))[0]) == 10
    check("登録画像: 手牌のすぐ右の鳴いた牌の残り1枚を、ツモ牌とまちがえない", ok_close)
    ok_gap = len(_split_hand_and_side(make_row([(4, 0), (5, 2.0)]))[0]) == 9
    check("登録画像: 手牌の途中の読み落としで、手牌を2つに切らない", ok_gap)
    k = analyze_ankan("1m 1m 1m 1m 2p 3p 4p 5s 6s 7s 9s 9s 3z 4z".split())
    check("カン: 4枚そろって形が崩れないならカンをすすめる",
          len(k) == 1 and k[0].tile_index_34 == 0 and k[0].is_recommended, k)

    # ハイブリッド: 場所は合っていて種類を半分まちがえるAIを、登録画像で直せるか
    img, boxes = synth.screen(hand, seed=3)
    cap = CapturedScreen(img, 0, 0, img.shape[1], img.shape[0])

    def fake_ai(_cap, _model, conf_threshold=0.22, search_region=None, use_band_hint=False):
        tiles = [DetectedTile(c if i % 2 else "1z", x, y, synth.TW, synth.TH, 0.6)
                 for i, (c, x, y) in enumerate(boxes)]
        return ai.HandReading(tiles=tiles, scale=1.0, all_found=tiles)

    real = ai.recognize_hand_ai
    try:
        ai.recognize_hand_ai = fake_ai
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            r = ai.recognize_hand_hybrid(cap, pathlib.Path("x"), folder)
            check("ハイブリッド: 登録0枚なら AI の読みのまま", r.tiles[0].code == "1z")
            make_templates(folder)
            r = ai.recognize_hand_hybrid(cap, pathlib.Path("x"), folder)
            check("ハイブリッド: 登録画像がある牌は正しく読み直す", [t.code for t in r.tiles] == hand,
                  [t.code for t in r.tiles])

            # AIが途中・両端の牌を見落としても、登録画像で補う
            def fake_miss(_cap, _model, conf_threshold=0.22, search_region=None, use_band_hint=False):
                tiles = [DetectedTile(c, x, y, synth.TW, synth.TH, 0.6)
                         for i, (c, x, y) in enumerate(boxes) if i not in (0, 6, 13)]
                return ai.HandReading(tiles=tiles, scale=1.0, all_found=tiles)

            ai.recognize_hand_ai = fake_miss
            r = ai.recognize_hand_hybrid(cap, pathlib.Path("x"), folder)
            check("ハイブリッド: AIが見落とした牌を登録画像で補う", [t.code for t in r.tiles] == hand,
                  [t.code for t in r.tiles])
    finally:
        ai.recognize_hand_ai = real


if __name__ == "__main__":
    sys.exit(main())
