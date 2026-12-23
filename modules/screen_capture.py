"""① 画面の取り込みモジュール（mss＋Windowsウィンドウ撮影を使用）。"""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys
from typing import Optional

import mss
import numpy as np


@dataclass
class CapturedScreen:
    """取り込んだ画面画像と、画面全体に対する位置情報。"""

    image_bgr: np.ndarray
    offset_x: int
    offset_y: int
    width: int
    height: int


@dataclass(frozen=True)
class WindowInfo:
    """読み取り対象として選べるWindowsのウィンドウ情報。"""

    hwnd: int
    title: str
    width: int
    height: int


_PRIORITY_TITLE_KEYWORDS = (
    "vr view",
    "steamvr",
    "vrビュー",
    "ミラー",
    "麻雀",
    "mahjong",
)

_MIN_WINDOW_SIZE = 100
_DWMWA_CLOAKED = 14
_PW_CLIENTONLY = 0x00000001
_PW_RENDERFULLCONTENT = 0x00000002
_BI_RGB = 0
_DIB_RGB_COLORS = 0
_BLACK_MEAN_THRESHOLD = 1.5
_BLACK_MAX_THRESHOLD = 10


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


def _select_monitor(monitors: list[dict], monitor_index: Optional[int]) -> dict:
    """撮影対象のモニターを選ぶ。

    マルチモニター環境では monitors[1] がサブモニターの場合があるため、
    monitor_index が未指定のときは is_primary=True や原点 (0, 0) のモニターを優先する。
    """
    if monitor_index is not None and 0 <= monitor_index < len(monitors):
        return monitors[monitor_index]

    individual = monitors[1:] if len(monitors) > 1 else monitors
    for mon in individual:
        if mon.get("is_primary"):
            return mon
    for mon in individual:
        if mon.get("left") == 0 and mon.get("top") == 0:
            return mon
    return individual[0] if individual else monitors[0]


def capture_primary_screen(monitor_index: Optional[int] = None) -> CapturedScreen:
    """メインモニター（または指定モニター）の画面を取り込み、BGR画像として返す。

    Args:
        monitor_index: mssのモニター番号。省略時はメインモニターを自動判定する。
            0 を指定すると全モニターをまとめて取り込む。
    """
    mss_cls = getattr(mss, "MSS", mss.mss)
    with mss_cls() as sct:
        monitor = _select_monitor(sct.monitors, monitor_index)
        raw = sct.grab(monitor)
        # mssの画像はBGRA形式なので、アルファ値を除いてOpenCV用のBGR配列にする
        image_bgr = np.array(raw, dtype=np.uint8)[:, :, :3].copy()

        return CapturedScreen(
            image_bgr=image_bgr,
            offset_x=int(monitor["left"]),
            offset_y=int(monitor["top"]),
            width=int(monitor["width"]),
            height=int(monitor["height"]),
        )


def _is_window_cloaked(hwnd: int) -> bool:
    """UWPの非表示ウィンドウ（cloaked状態）かどうかを判定する。"""
    try:
        dwmapi = ctypes.windll.dwmapi
        cloaked = wintypes.DWORD(0)
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(_DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def _get_client_rect_screen(hwnd: int) -> tuple[int, int, int, int]:
    """ウィンドウの中身（枠を除いた範囲）の画面座標 (left, top, width, height) を返す。"""
    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        return (0, 0, 0, 0)
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width <= 0 or height <= 0:
        return (0, 0, 0, 0)
    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin)):
        return (0, 0, width, height)
    return (int(origin.x), int(origin.y), width, height)


def _window_priority_key(info: WindowInfo) -> tuple[int, str]:
    lowered = info.title.lower()
    for idx, keyword in enumerate(_PRIORITY_TITLE_KEYWORDS):
        if keyword in lowered:
            return (idx, lowered)
    return (len(_PRIORITY_TITLE_KEYWORDS), lowered)


def list_capturable_windows(exclude_hwnds: Optional[set[int]] = None) -> list[WindowInfo]:
    """表示中で撮影できるウィンドウの一覧を返す（SteamVRや麻雀関連を上に並べる）。"""
    if sys.platform != "win32":
        return []

    excluded = {int(h) for h in exclude_hwnds} if exclude_hwnds else set()
    user32 = ctypes.windll.user32
    results: list[WindowInfo] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _enum_callback(hwnd: int, _lparam: int) -> bool:
        hwnd_int = int(hwnd)
        if hwnd_int in excluded:
            return True
        if not user32.IsWindowVisible(wintypes.HWND(hwnd_int)):
            return True
        if user32.IsIconic(wintypes.HWND(hwnd_int)):
            return True
        if _is_window_cloaked(hwnd_int):
            return True

        length = int(user32.GetWindowTextLengthW(wintypes.HWND(hwnd_int)))
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(wintypes.HWND(hwnd_int), buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        _left, _top, width, height = _get_client_rect_screen(hwnd_int)
        if width < _MIN_WINDOW_SIZE or height < _MIN_WINDOW_SIZE:
            return True

        results.append(WindowInfo(hwnd=hwnd_int, title=title, width=width, height=height))
        return True

    callback = enum_proc_type(_enum_callback)
    user32.EnumWindows(callback, 0)
    results.sort(key=_window_priority_key)
    return results


def _capture_with_print_window(hwnd: int, width: int, height: int) -> Optional[np.ndarray]:
    """PrintWindow でウィンドウの中身だけを BGR 画像として取り込む（失敗時は None）。"""
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    wnd_dc = 0
    mem_dc = 0
    bitmap = 0
    old_obj = 0
    try:
        wnd_dc = user32.GetWindowDC(wintypes.HWND(hwnd))
        if not wnd_dc:
            return None
        mem_dc = gdi32.CreateCompatibleDC(wnd_dc)
        if not mem_dc:
            return None
        bitmap = gdi32.CreateCompatibleBitmap(wnd_dc, width, height)
        if not bitmap:
            return None
        old_obj = gdi32.SelectObject(mem_dc, bitmap)
        if not old_obj:
            return None

        # PW_CLIENTONLY | PW_RENDERFULLCONTENT（他の窓に少し隠れていても撮影しやすい）
        ok = user32.PrintWindow(
            wintypes.HWND(hwnd),
            mem_dc,
            wintypes.UINT(_PW_CLIENTONLY | _PW_RENDERFULLCONTENT),
        )
        if not ok:
            return None

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # 上から下の通常の並びにする
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        buf_size = width * height * 4
        pixel_buf = (ctypes.c_ubyte * buf_size)()
        lines = gdi32.GetDIBits(
            mem_dc,
            bitmap,
            0,
            height,
            pixel_buf,
            ctypes.byref(bmi),
            _DIB_RGB_COLORS,
        )
        if lines != height:
            return None

        bgra = np.frombuffer(pixel_buf, dtype=np.uint8).reshape((height, width, 4))
        return bgra[:, :, :3].copy()
    except Exception:
        return None
    finally:
        if old_obj and mem_dc:
            gdi32.SelectObject(mem_dc, old_obj)
        if bitmap:
            gdi32.DeleteObject(bitmap)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        if wnd_dc:
            user32.ReleaseDC(wintypes.HWND(hwnd), wnd_dc)


def _capture_client_area_with_mss(left: int, top: int, width: int, height: int) -> np.ndarray:
    """PrintWindow が真っ黒なとき（Vulkan/OpenGL 等）に mss で表示位置を切り取る。"""
    mss_cls = getattr(mss, "MSS", mss.mss)
    with mss_cls() as sct:
        virtual = sct.monitors[0]
        vx1 = int(virtual["left"])
        vy1 = int(virtual["top"])
        vx2 = vx1 + int(virtual["width"])
        vy2 = vy1 + int(virtual["height"])

        x1 = max(vx1, left)
        y1 = max(vy1, top)
        x2 = min(vx2, left + width)
        y2 = min(vy2, top + height)
        if x2 <= x1 or y2 <= y1:
            raise RuntimeError("選んだ窓が画面の外に出ています。画面内に戻してからやり直してください。")

        raw = sct.grab({"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1})
        return np.array(raw, dtype=np.uint8)[:, :, :3].copy()


def _is_nearly_black(image_bgr: np.ndarray) -> bool:
    if image_bgr.size == 0:
        return True
    return float(image_bgr.mean()) < _BLACK_MEAN_THRESHOLD and int(image_bgr.max()) < _BLACK_MAX_THRESHOLD


def capture_window(hwnd: int) -> CapturedScreen:
    """指定したウィンドウの中身（クライアント領域）を BGR 画像として取り込む。

    オフラインの SteamVR「VR View」などは GPU 描画で PrintWindow が真っ黒になることがあるため、
    その場合は自動的に画面上の同じ位置を mss で撮影する。
    """
    if sys.platform != "win32":
        raise RuntimeError("ウィンドウ指定の取り込みは Windows のみ対応しています。")

    user32 = ctypes.windll.user32
    hwnd_int = int(hwnd)
    if not hwnd_int or not user32.IsWindow(wintypes.HWND(hwnd_int)):
        raise RuntimeError("選んだ窓が見つかりません（閉じられた可能性があります）。「窓一覧を更新」を押してください。")
    if user32.IsIconic(wintypes.HWND(hwnd_int)):
        raise RuntimeError("選んだ窓が最小化されています。元の大きさに戻してからやり直してください。")

    left, top, width, height = _get_client_rect_screen(hwnd_int)
    if width <= 0 or height <= 0:
        raise RuntimeError("選んだ窓の大きさを取得できませんでした。表示されているか確かめてください。")

    image_bgr = _capture_with_print_window(hwnd_int, width, height)
    if image_bgr is None or _is_nearly_black(image_bgr):
        image_bgr = _capture_client_area_with_mss(left, top, width, height)

    h, w = image_bgr.shape[:2]
    return CapturedScreen(
        image_bgr=image_bgr,
        offset_x=0,
        offset_y=0,
        width=int(w),
        height=int(h),
    )
