"""VR版（窓撮影・VR案内板描画・共有UIフック・手動修正）の自己テスト。"""

import os
from pathlib import Path
import sys
import tempfile
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.discard_calculator import calculate_best_discard
from modules.region_selector_ui import RegionSelectorWindow
from modules.screen_capture import CapturedScreen, capture_window, list_capturable_windows
from modules.tile_register_ui import TileRegisterWindow
from modules.vr_board_renderer import BOARD_HEIGHT, BOARD_WIDTH, render_vr_board
from tiles import code_to_label
from tools import synth_screen as synth

PASSED = 0
FAILED = 0


def check(name: str, ok: bool, detail: object = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  [OK] {name}")
    else:
        FAILED += 1
        print(f"  [NG] {name}  詳細={detail}")


def test_vr_board_renderer(preview_path: Path | None = None) -> None:
    hand = "1m 2m 3m 4p 5p 6p 7s 8s 9s 5z 5z 1z 9m 2s".split()
    img_bgr, boxes = synth.screen(hand, seed=11)
    hand_rects = [(x, y, synth.TW, synth.TH) for _c, x, y in boxes]

    analysis = calculate_best_discard(hand)
    best = analysis.best_candidate
    check("VRボード: 切る牌を計算できる", best is not None)
    if best is None:
        return

    discard_rect = hand_rects[best.hand_slot_index]
    board = render_vr_board(
        headline=f"今切るべき牌：{code_to_label(best.tile_code)}",
        subtitle=f"今の状態：{analysis.current_shanten}向聴 → 切ったあと {best.shanten_after}向聴 ／ 受け入れ：{best.ukeire_count}枚",
        frame_bgr=img_bgr,
        hand_rects=hand_rects,
        discard_rects=[discard_rect],
        accent_color="#ff2424",
    )
    check(
        "VRボード: 指定サイズのRGBA画像を返す",
        isinstance(board, Image.Image) and board.mode == "RGBA" and board.size == (BOARD_WIDTH, BOARD_HEIGHT),
        board.size,
    )

    arr = np.array(board)
    red_pixels = int(np.count_nonzero((arr[:, :, 0] > 220) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)))
    check("VRボード: 赤い枠と強調色が描画されている", red_pixels > 1500, f"red_pixels={red_pixels}")

    # 手牌画像なしのプレースホルダ確認（手動追加時など）
    board_no_img = render_vr_board(
        headline="今切るべき牌：東（トン）",
        subtitle="手で追加した牌の例",
        frame_bgr=None,
        hand_rects=None,
        discard_rects=None,
        note_text="※手で追加した牌のため、画像上の赤枠はありません",
    )
    check("VRボード: 画像なしでもエラーなく描画できる", board_no_img.size == (BOARD_WIDTH, BOARD_HEIGHT))

    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        board.save(preview_path, format="PNG")
        print(f"  [INFO] プレビュー画像を保存: {preview_path}")


def test_window_capture_and_shared_hooks() -> None:
    if sys.platform != "win32":
        print("  [SKIP] Windows以外の環境のため窓キャプチャテストを省略")
        return

    hand = "1m 2m 3m 4p 5p 6p 7s 8s 9s 5z 5z 1z 9m 2s".split()
    img_bgr, _boxes = synth.screen(hand, seed=21)
    h, w = img_bgr.shape[:2]

    root = tk.Tk()
    root.title("MahjongVRTestWindow")
    # 画面内に確実に配置する
    root.geometry(f"{min(w, 960)}x{min(h, 540)}+40+40")
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_show = Image.fromarray(rgb).resize((min(w, 960), min(h, 540)), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(pil_show)
    lbl = tk.Label(root, image=photo)
    lbl.pack()
    root.update_idletasks()
    root.update()

    try:
        wins = list_capturable_windows()
        target = next((wi for wi in wins if "MahjongVRTestWindow" in wi.title), None)
        check("窓一覧: テストウィンドウが見つかる", target is not None, [wi.title for wi in wins[:10]])

        if target is not None:
            cap = capture_window(target.hwnd)
            check(
                "窓撮影: 画像を取得できる",
                cap.image_bgr.size > 0 and cap.width >= 100 and cap.height >= 100 and float(cap.image_bgr.mean()) > 5.0,
                (cap.width, cap.height, float(cap.image_bgr.mean())),
            )

        # RegionSelectorWindow / TileRegisterWindow に capture_fn を渡せるか確認
        called = {"count": 0}

        def fake_capture() -> CapturedScreen:
            called["count"] += 1
            return CapturedScreen(img_bgr, 0, 0, w, h)

        with tempfile.TemporaryDirectory() as tmp:
            reg_win = RegionSelectorWindow(root, capture_fn=fake_capture)
            reg_win.update_idletasks()
            reg_win._do_capture()
            check("共有UI: RegionSelectorWindow が capture_fn を使う", called["count"] == 1 and reg_win._captured_bgr is not None)
            reg_win.destroy()

            tile_win = TileRegisterWindow(root, Path(tmp), capture_fn=fake_capture)
            tile_win.update_idletasks()
            tile_win._do_capture()
            check("共有UI: TileRegisterWindow が capture_fn を使う", called["count"] == 2 and tile_win._captured_bgr is not None)
            tile_win.destroy()
    finally:
        root.destroy()


def test_app_smoke() -> None:
    import main as pc_main
    import main_vr as vr_main

    # PC版の起動・終了確認
    pc_root = tk.Tk()
    pc_app = pc_main.MahjongAssistApp(pc_root)
    pc_root.update_idletasks()
    pc_app._on_close()
    check("スモーク: PC版 main.py が起動・終了できる", True)

    # VR版の起動・手牌手動修正→VR板更新・終了確認
    vr_root = tk.Tk()
    vr_app = vr_main.MahjongAssistVRApp(vr_root)
    vr_app.vr_enabled_var.set(False)  # 自己テスト中はSteamVR未接続でもOK
    hand = "1m 2m 3m 4p 5p 6p 7s 8s 9s 5z 5z 1z 9m 2s".split()
    img_bgr, boxes = synth.screen(hand, seed=33)
    vr_app._last_frame_bgr = img_bgr
    vr_app.slots = [
        vr_main.HandSlot(var=tk.StringVar(value=code_to_label(c)), rect=(x, y, synth.TW, synth.TH))
        for c, x, y in boxes
    ]
    vr_app._render_slots()
    vr_app._recalculate_from_slots(keep_notes=False)
    first_board = vr_app._last_board_image
    # 1枚手で直して再計算 -> VR板画像が作り直される
    vr_app.slots[-1].var.set(code_to_label("5z"))
    vr_app._on_slot_manual_edit(vr_app.slots[-1])
    vr_app._recalculate_from_slots(keep_notes=False)
    second_board = vr_app._last_board_image
    check(
        "スモーク: VR版 main_vr.py が手動修正で VR板を更新できる",
        first_board is not None and second_board is not None and first_board is not second_board,
    )
    vr_app._on_close()
    check("スモーク: VR版 main_vr.py が安全に終了できる", True)


def main() -> int:
    print("VR版 自己テストを実行します...")
    preview = os.environ.get("VR_BOARD_PREVIEW_PATH")
    test_vr_board_renderer(Path(preview) if preview else None)
    test_window_capture_and_shared_hooks()
    test_app_smoke()
    print(f"\n結果: OK={PASSED} / NG={FAILED}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
