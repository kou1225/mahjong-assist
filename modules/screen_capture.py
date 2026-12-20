"""① 画面の取り込みモジュール（mssを使用）。"""

from dataclasses import dataclass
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
