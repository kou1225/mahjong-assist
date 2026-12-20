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

    def fake_detect(_s, _n, _i, crop, _c):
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


if __name__ == "__main__":
    sys.exit(main())
