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
    a = calculate_best_discard("0m 5m 1p 2p 3p 4p 5p 6p 7s 8s 9s 1z 1z 3m".split())
    check("赤ドラを残す", a.best_candidate and a.best_candidate.tile_code == "5m")
    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 5z 5z 9m".split())
    check("鳴いた手(11枚)も計算する", a.best_candidate and a.best_candidate.tile_code == "9m")
    a = calculate_best_discard("1m 2m 3m 4p 5p 6p 7s 8s 9s 1z 1z 5z 5z".split())
    check("13枚なら引いてからと案内する", a.error_message is not None and "引いて" in a.error_message)

    print("失敗:", len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
