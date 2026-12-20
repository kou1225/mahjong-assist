"""合成のテスト画面を作る(本物のゲーム画像は使わない)。"""
import cv2, numpy as np, random
TW, TH = 60, 80
SUIT_COLOR = {"m": (30,30,30), "p": (160,60,20), "s": (30,120,30)}
HONOR = {"1":"E","2":"S","3":"W","4":"N","5":"","6":"G","7":"R"}
def tile_img(code, tw=TW, th=TH):
    img = np.full((th, tw, 3), (245,245,240), np.uint8)
    cv2.rectangle(img, (0,0), (tw-1,th-1), (90,90,90), 2)
    cv2.rectangle(img, (0,th-10), (tw-1,th-1), (40,140,200), -1)  # 牌の背の色
    n, s = code[0], code[1]
    if s == "z":
        if code == "5z":
            cv2.rectangle(img, (12,14), (tw-13, th-24), (200,140,60), 2)  # 白は青い枠だけ
        else:
            col = (0,140,0) if code=="6z" else (0,0,200) if code=="7z" else (20,20,20)
            cv2.putText(img, HONOR[n], (14,52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3)
    else:
        red = n == "0"
        num = "5" if red else n
        col = (0,0,220) if red else SUIT_COLOR[s]
        cv2.putText(img, num, (8,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
        mark = {"m":"M","p":"o","s":"|"}[s]
        cv2.putText(img, mark*1, (30,64), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    return img
def screen(hand, river=(), river_scale=1.0, size=(1920,1080), seed=0, melds=()):
    rnd = random.Random(seed)
    W, H = size
    img = np.full((H, W, 3), (40,110,50), np.uint8)
    noise = np.random.default_rng(seed).integers(0,12,(H,W,1),dtype=np.uint8)
    img = cv2.add(img, np.repeat(noise,3,axis=2))
    boxes = []
    x0, y0 = 400, H-120
    for i, c in enumerate(hand):
        x = x0 + i*(TW+1) + (16 if i == len(hand)-1 else 0)  # ツモ牌は少し離す
        img[y0:y0+TH, x:x+TW] = tile_img(c); boxes.append((c, x, y0))
    mx = x0 + len(hand)*(TW+1) + 80
    for k, c in enumerate(melds):
        x = mx + k*(TW+1) + (k//3)*20
        img[y0:y0+TH, x:x+TW] = tile_img(c)
    rw, rh = int(TW*river_scale), int(TH*river_scale)
    for j, c in enumerate(river):
        x = 760 + (j%6)*(rw+1); y = 600 + (j//6)*(rh+2)
        img[y:y+rh, x:x+rw] = cv2.resize(tile_img(c), (rw, rh), interpolation=cv2.INTER_AREA)
    return img, boxes
