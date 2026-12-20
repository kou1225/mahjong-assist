"""⑤ 赤い枠の重ね表示モジュール（透明・最前面・クリック透過ウィンドウ）。"""

import ctypes
from ctypes import wintypes
import sys
import tkinter as tk

TRANSPARENT_COLOR = "#010203"
BORDER_COLOR = "#FF0000"
BORDER_WIDTH = 5
PADDING = 4

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020

HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020


class RedFrameOverlay:
    """ゲーム画面の上に赤い枠だけを重ねて表示する透明ウィンドウ。"""

    def __init__(self, parent: tk.Misc) -> None:
        self._window = tk.Toplevel(parent)
        self._window.withdraw()
        self._window.overrideredirect(True)
        self._window.attributes("-topmost", True)
        self._window.configure(bg=TRANSPARENT_COLOR)
        if sys.platform == "win32":
            self._window.attributes("-transparentcolor", TRANSPARENT_COLOR)

        self._canvas = tk.Canvas(
            self._window,
            bg=TRANSPARENT_COLOR,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill="both", expand=True)

    def _get_hwnd(self) -> int:
        """Windowsのウィンドウハンドル（HWND）を64bit安全な形で取得する。"""
        user32 = ctypes.windll.user32
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        raw_hwnd = self._window.winfo_id()
        parent_hwnd = user32.GetParent(raw_hwnd)
        return int(parent_hwnd) if parent_hwnd else int(raw_hwnd)

    def _apply_click_through(self) -> None:
        """Windowsで赤い枠のウィンドウがマウス操作を邪魔しないようにする。"""
        if sys.platform != "win32":
            return

        try:
            user32 = ctypes.windll.user32
            hwnd = self._get_hwnd()

            if hasattr(user32, "GetWindowLongPtrW") and hasattr(user32, "SetWindowLongPtrW"):
                get_long = user32.GetWindowLongPtrW
                set_long = user32.SetWindowLongPtrW
                get_long.argtypes = [wintypes.HWND, ctypes.c_int]
                get_long.restype = ctypes.c_ssize_t
                set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
                set_long.restype = ctypes.c_ssize_t
            else:
                get_long = user32.GetWindowLongW
                set_long = user32.SetWindowLongW
                get_long.argtypes = [wintypes.HWND, ctypes.c_int]
                get_long.restype = ctypes.c_long
                set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
                set_long.restype = ctypes.c_long

            style = get_long(hwnd, GWL_EXSTYLE)
            set_long(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)

            # 変更したスタイルをWindowsへ即時反映させる
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            user32.SetWindowPos(
                hwnd,
                wintypes.HWND(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
        except Exception:
            # クリック透過の適用に失敗しても、枠の表示自体は続ける
            pass

    def show_rect(self, x: int, y: int, width: int, height: int) -> None:
        """指定した画面座標のまわりに赤い枠を表示する。"""
        win_x = int(x) - PADDING
        win_y = int(y) - PADDING
        win_w = max(1, int(width) + PADDING * 2)
        win_h = max(1, int(height) + PADDING * 2)

        # マルチモニターの負座標にも対応できるよう +d / -d 形式を使う
        self._window.geometry(f"{win_w}x{win_h}{win_x:+d}{win_y:+d}")
        self._canvas.config(width=win_w, height=win_h)
        self._canvas.delete("all")

        inset = BORDER_WIDTH // 2
        self._canvas.create_rectangle(
            inset,
            inset,
            win_w - inset - 1,
            win_h - inset - 1,
            outline=BORDER_COLOR,
            width=BORDER_WIDTH,
        )

        self._window.deiconify()
        self._window.update_idletasks()
        self._apply_click_through()
        self._window.lift()

    def hide(self) -> None:
        """赤い枠を隠す。"""
        self._window.withdraw()

    def destroy(self) -> None:
        """透明ウィンドウを安全に閉じる。"""
        try:
            self._window.destroy()
        except tk.TclError:
            pass
