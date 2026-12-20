"""⑤ 赤い枠・鳴き案内の重ね表示モジュール（透明／半透明・最前面・クリック透過）。"""

import ctypes
from ctypes import wintypes
import sys
import tkinter as tk
from typing import Optional

TRANSPARENT_COLOR = "#010203"
BORDER_COLOR = "#FF0000"
PON_BORDER_COLOR = "#1c71d8"   # 青：ポン
CHI_BORDER_COLOR = "#26a269"   # 緑：チー
KAN_BORDER_COLOR = "#ff2e93"   # ピンク：カン
CALL_BORDER_COLOR = PON_BORDER_COLOR
BORDER_WIDTH = 5
PADDING = 4

BANNER_BG = "#1c2430"
BANNER_ALPHA = 0.88

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020

HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020


def _get_hwnd(window: tk.Misc) -> int:
    """Windowsのウィンドウハンドル（HWND）を64bit安全な形で取得する。"""
    user32 = ctypes.windll.user32
    user32.GetParent.argtypes = [wintypes.HWND]
    user32.GetParent.restype = wintypes.HWND
    raw_hwnd = window.winfo_id()
    parent_hwnd = user32.GetParent(raw_hwnd)
    return int(parent_hwnd) if parent_hwnd else int(raw_hwnd)


def _apply_click_through(window: tk.Misc) -> None:
    """Windowsで重ね表示ウィンドウがマウス操作を邪魔しないようにする。"""
    if sys.platform != "win32":
        return

    try:
        user32 = ctypes.windll.user32
        hwnd = _get_hwnd(window)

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
        # クリック透過の適用に失敗しても、表示自体は続ける
        pass


class RedFrameOverlay:
    """ゲーム画面の上に赤い枠（切る牌）や色分け枠（ポン=青／チー=緑／カン=ピンク）を重ねる透明ウィンドウ。"""

    def __init__(self, parent: tk.Misc, border_color: str = BORDER_COLOR) -> None:
        self._border_color = border_color
        self._shown_rects: list[tuple[int, int, int, int]] = []
        self._shown_colors: list[str] = []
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
        return _get_hwnd(self._window)

    def _apply_click_through(self) -> None:
        _apply_click_through(self._window)

    def is_visible(self) -> bool:
        try:
            return self._window.state() != "withdrawn"
        except tk.TclError:
            return False

    def show_colored_rects(
        self,
        items: list[tuple[tuple[int, int, int, int], str]],
    ) -> None:
        """指定した複数の画面座標のまわりに、それぞれ指定色の枠を表示する。"""
        if not items:
            self.hide()
            return

        rects = [rect for rect, _c in items]
        colors = [color for _r, color in items]
        win_x = min(int(r[0]) for r in rects) - PADDING
        win_y = min(int(r[1]) for r in rects) - PADDING
        win_x2 = max(int(r[0]) + int(r[2]) for r in rects) + PADDING
        win_y2 = max(int(r[1]) + int(r[3]) for r in rects) + PADDING
        win_w = max(1, win_x2 - win_x)
        win_h = max(1, win_y2 - win_y)

        # マルチモニターの負座標にも対応できるよう +d / -d 形式を使う
        self._window.geometry(f"{win_w}x{win_h}{win_x:+d}{win_y:+d}")
        self._canvas.config(width=win_w, height=win_h)
        self._canvas.delete("all")

        inset = BORDER_WIDTH // 2
        for (rx, ry, rw, rh), outline in zip(rects, colors):
            lx1 = int(rx) - PADDING - win_x + inset
            ly1 = int(ry) - PADDING - win_y + inset
            lx2 = int(rx) + int(rw) + PADDING - win_x - inset - 1
            ly2 = int(ry) + int(rh) + PADDING - win_y - inset - 1
            self._canvas.create_rectangle(
                lx1,
                ly1,
                lx2,
                ly2,
                outline=outline,
                width=BORDER_WIDTH,
            )

        self._shown_rects = list(rects)
        self._shown_colors = list(colors)
        self._window.deiconify()
        self._window.update_idletasks()
        self._apply_click_through()
        self._window.lift()

    def show_rects(
        self,
        rects: list[tuple[int, int, int, int]],
        color: Optional[str] = None,
    ) -> None:
        """指定した複数の画面座標のまわりに枠を表示する。"""
        outline = color or self._border_color
        self.show_colored_rects([(rect, outline) for rect in rects])

    def show_rect(self, x: int, y: int, width: int, height: int) -> None:
        """指定した画面座標のまわりに枠を1つ表示する。"""
        self.show_rects([(x, y, width, height)])

    def hide(self) -> None:
        """枠を隠す。"""
        self._shown_rects = []
        self._shown_colors = []
        self._window.withdraw()

    def destroy(self) -> None:
        """透明ウィンドウを安全に閉じる。"""
        try:
            self._window.destroy()
        except tk.TclError:
            pass


class CallBannerOverlay:
    """鳴きの目安を邪魔にならない場所へ半透明・クリック透過で重ね表示する小ラベル。"""

    def __init__(self, parent: tk.Misc) -> None:
        self._window = tk.Toplevel(parent)
        self._window.withdraw()
        self._window.overrideredirect(True)
        self._window.attributes("-topmost", True)
        self._window.configure(bg=BANNER_BG)
        if sys.platform == "win32":
            self._window.attributes("-alpha", BANNER_ALPHA)

        self._border = tk.Frame(self._window, bg="#3584e4", padx=2, pady=2)
        self._border.pack(fill="both", expand=True)

        self._inner = tk.Frame(self._border, bg=BANNER_BG, padx=10, pady=5)
        self._inner.pack(fill="both", expand=True)

        self._title_label = tk.Label(
            self._inner,
            text="",
            bg=BANNER_BG,
            fg="#ffffff",
            font=("Meiryo UI", 11, "bold"),
            anchor="w",
            justify="left",
        )
        self._title_label.pack(fill="x")

        self._title_row = tk.Frame(self._inner, bg=BANNER_BG)
        self._title_seg_labels: list[tk.Label] = []

        self._sub_label = tk.Label(
            self._inner,
            text="",
            bg=BANNER_BG,
            fg="#d8e2ee",
            font=("Meiryo UI", 9),
            anchor="w",
            justify="left",
        )
        self._last_rect: Optional[tuple[int, int, int, int]] = None

    def _get_hwnd(self) -> int:
        return _get_hwnd(self._window)

    def _apply_click_through(self) -> None:
        _apply_click_through(self._window)

    def is_visible(self) -> bool:
        try:
            return self._window.state() != "withdrawn"
        except tk.TclError:
            return False

    def show_message(
        self,
        title: str,
        subtitle: str,
        accent_color: str,
        anchor_x: int,
        anchor_y: int,
        place_above: bool = True,
        min_x: int = 8,
        min_y: int = 8,
        emphasized: bool = False,
        title_segments: Optional[list[tuple[str, str]]] = None,
    ) -> tuple[int, int, int, int]:
        """半透明の小ラベルを表示して、実際の表示位置 (x, y, width, height) を返す。"""
        title_font = ("Meiryo UI", 15, "bold") if emphasized else ("Meiryo UI", 11, "bold")
        if emphasized:
            self._border.configure(bg=accent_color, padx=4, pady=4)
            self._inner.configure(padx=14, pady=8)
            self._title_label.configure(font=title_font)
            self._sub_label.configure(font=("Meiryo UI", 10))
            if sys.platform == "win32":
                self._window.attributes("-alpha", 0.95)
        else:
            self._border.configure(bg=accent_color, padx=2, pady=2)
            self._inner.configure(padx=10, pady=5)
            self._title_label.configure(font=title_font)
            self._sub_label.configure(font=("Meiryo UI", 9))
            if sys.platform == "win32":
                self._window.attributes("-alpha", BANNER_ALPHA)

        self._title_label.configure(text=title)
        for seg_label in self._title_seg_labels:
            seg_label.destroy()
        self._title_seg_labels.clear()

        sub_packed = bool(self._sub_label.winfo_manager())
        if subtitle:
            self._sub_label.configure(text=subtitle)
            if not sub_packed:
                self._sub_label.pack(fill="x", pady=(2, 0))
                sub_packed = True
        else:
            if sub_packed:
                self._sub_label.pack_forget()
                sub_packed = False

        if title_segments:
            if self._title_label.winfo_manager():
                self._title_label.pack_forget()
            for seg_text, seg_color in title_segments:
                lbl = tk.Label(
                    self._title_row,
                    text=seg_text,
                    bg=BANNER_BG,
                    fg=seg_color,
                    font=title_font,
                    anchor="w",
                    justify="left",
                )
                lbl.pack(side="left")
                self._title_seg_labels.append(lbl)
            if not self._title_row.winfo_manager():
                if sub_packed:
                    self._title_row.pack(fill="x", before=self._sub_label)
                else:
                    self._title_row.pack(fill="x")
        else:
            if self._title_row.winfo_manager():
                self._title_row.pack_forget()
            self._title_label.configure(fg="#ffffff")
            if not self._title_label.winfo_manager():
                if sub_packed:
                    self._title_label.pack(fill="x", before=self._sub_label)
                else:
                    self._title_label.pack(fill="x")

        self._window.update_idletasks()
        win_w = max(1, self._window.winfo_reqwidth())
        win_h = max(1, self._window.winfo_reqheight())

        if place_above:
            win_x = int(anchor_x)
            win_y = int(anchor_y) - win_h - 14
            # 画面上端からはみ出すときは画面左上へ寄せる
            if win_y < min_y:
                win_x = min_x + 8
                win_y = min_y + 8
        else:
            win_x = int(anchor_x)
            win_y = int(anchor_y)

        self._window.geometry(f"{win_w}x{win_h}{win_x:+d}{win_y:+d}")
        self._window.deiconify()
        self._window.update_idletasks()
        self._apply_click_through()
        self._window.lift()

        self._last_rect = (win_x, win_y, win_w, win_h)
        return self._last_rect

    def hide(self) -> None:
        """案内ラベルを隠す。"""
        self._last_rect = None
        self._window.withdraw()

    def destroy(self) -> None:
        """案内ウィンドウを安全に閉じる。"""
        try:
            self._window.destroy()
        except tk.TclError:
            pass
