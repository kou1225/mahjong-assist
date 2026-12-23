"""SteamVRのオーバーレイ（VRの中に浮かべる板）を管理するモジュール。

pyopenvr（公式配布元: cmbruns/pyopenvr, BSD-3-Clause）を使用。
外部通信は一切行わず、このPCの SteamVR とだけやり取りする。
"""

import ctypes
import math
import os
from pathlib import Path
import tempfile
from typing import Optional

from PIL import Image

try:
    import openvr
except ImportError:  # pragma: no cover - 導入していない環境の安全処理
    openvr = None  # type: ignore[assignment]

OVERLAY_KEY = "mahjong_assist.vr.board"
OVERLAY_NAME = "麻雀アシスト VR"
DEFAULT_WIDTH_METERS = 0.56
DEFAULT_ALPHA = 0.96
# 視線の少し下・前方約0.95m に置き、目線の方へ少し上向きに傾ける
DEFAULT_OFFSET_X = 0.0
DEFAULT_OFFSET_Y = -0.24
DEFAULT_OFFSET_Z = -0.95
DEFAULT_TILT_DEG = -14.0


def _build_hmd_relative_transform(
    x: float = DEFAULT_OFFSET_X,
    y: float = DEFAULT_OFFSET_Y,
    z: float = DEFAULT_OFFSET_Z,
    pitch_deg: float = DEFAULT_TILT_DEG,
):
    """HMD（頭）に対する位置と傾きの HmdMatrix34_t を作る。"""
    mat = openvr.HmdMatrix34_t()
    rad = math.radians(pitch_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    mat[0][0] = 1.0
    mat[0][1] = 0.0
    mat[0][2] = 0.0
    mat[0][3] = float(x)

    mat[1][0] = 0.0
    mat[1][1] = cos_a
    mat[1][2] = -sin_a
    mat[1][3] = float(y)

    mat[2][0] = 0.0
    mat[2][1] = sin_a
    mat[2][2] = cos_a
    mat[2][3] = float(z)
    return mat


def _format_openvr_error(exc: Exception) -> str:
    """OpenVRのエラーを初心者にも分かる日本語へ言い換える。"""
    raw = str(exc)
    name = type(exc).__name__
    lower = f"{name} {raw}".lower()
    if "hmdnotfound" in lower or "hmdnotfoundpresencefailed" in lower:
        return "VRゴーグル（Quest 2 など）が SteamVR につながっていません。先に SteamVR で認識させてください。"
    if "noruntime" in lower or "installationnotfound" in lower or "pathregistrynotfound" in lower:
        return "SteamVR が見つかりません。SteamVR をインストールして起動してください。"
    if "ipc" in lower or "servernotfound" in lower or "steamvr" in lower and "exiting" in lower:
        return "SteamVR に接続できませんでした。SteamVR が起動しているか確かめてください。"
    if "keyinuse" in lower:
        return "VRの板がもう出ています。麻雀アシスト VR版を2つ起動していないか確かめてください。"
    if "driver" in lower:
        return f"SteamVR のドライバー側で問題が起きました（{name}: {raw}）。"
    return f"SteamVR の接続に失敗しました（{name}: {raw}）。"


class SteamVROverlay:
    """SteamVR 空間内に1枚の2D板（オーバーレイ）を表示するクラス。"""

    def __init__(
        self,
        overlay_key: str = OVERLAY_KEY,
        overlay_name: str = OVERLAY_NAME,
        width_meters: float = DEFAULT_WIDTH_METERS,
        alpha: float = DEFAULT_ALPHA,
    ) -> None:
        self.overlay_key = overlay_key
        self.overlay_name = overlay_name
        self.width_meters = float(width_meters)
        self.alpha = float(alpha)

        self._connected = False
        self._runtime_started = False
        self._overlay = None
        self._handle: Optional[int] = None
        self._temp_png_path: Optional[Path] = None

    def is_connected(self) -> bool:
        return self._connected and self._overlay is not None and self._handle is not None

    def is_visible(self) -> bool:
        if not self.is_connected():
            return False
        try:
            return bool(self._overlay.isOverlayVisible(self._handle))
        except Exception:
            return False

    def connect(self) -> tuple[bool, str]:
        """SteamVR に接続し、オーバーレイ（板）を作成する。"""
        if self.is_connected():
            return (True, "SteamVR に接続済みです。")
        if openvr is None:
            return (False, "pyopenvr（openvr パッケージ）が見つかりません。")

        try:
            openvr.init(openvr.VRApplication_Overlay)
            self._runtime_started = True
            overlay = openvr.VROverlay()
            handle = overlay.createOverlay(self.overlay_key, self.overlay_name)
            overlay.setOverlayWidthInMeters(handle, self.width_meters)
            overlay.setOverlayAlpha(handle, self.alpha)
            transform = _build_hmd_relative_transform()
            overlay.setOverlayTransformTrackedDeviceRelative(
                handle,
                openvr.k_unTrackedDeviceIndex_Hmd,
                transform,
            )
            self._overlay = overlay
            self._handle = handle
            self._connected = True
            return (True, "SteamVR に接続しました（VRの中に板を出せます）。")
        except Exception as exc:
            self.disconnect()
            return (False, _format_openvr_error(exc))

    def _upload_via_raw(self, image_rgba: Image.Image) -> None:
        width, height = image_rgba.size
        raw_bytes = image_rgba.tobytes("raw", "RGBA")
        # pyopenvr の setOverlayRaw は内部で byref(buffer) を呼ぶため ctypes 配列にする
        c_buf = (ctypes.c_ubyte * len(raw_bytes)).from_buffer_copy(raw_bytes)
        self._overlay.setOverlayRaw(self._handle, c_buf, width, height, 4)

    def _upload_via_file(self, image_rgba: Image.Image) -> None:
        if self._temp_png_path is None:
            fd, tmp_name = tempfile.mkstemp(prefix="mahjong_vr_board_", suffix=".png")
            os.close(fd)
            self._temp_png_path = Path(tmp_name)
        image_rgba.save(self._temp_png_path, format="PNG")
        self._overlay.setOverlayFromFile(self._handle, str(self._temp_png_path))

    def update_image(self, image_rgba: Image.Image) -> tuple[bool, str]:
        """板の画像を更新して VR 内に表示する。"""
        if not self.is_connected():
            ok, msg = self.connect()
            if not ok:
                return (False, msg)

        rgba = image_rgba.convert("RGBA") if image_rgba.mode != "RGBA" else image_rgba
        method_used = "raw"
        try:
            self._upload_via_raw(rgba)
        except Exception as raw_exc:
            try:
                self._upload_via_file(rgba)
                method_used = "file"
            except Exception as file_exc:
                return (
                    False,
                    f"VRの板に画像を送れませんでした（raw: {raw_exc} / file: {file_exc}）。",
                )

        try:
            self._overlay.showOverlay(self._handle)
        except Exception as exc:
            return (False, f"VRの板を表示できませんでした：{exc}")

        return (True, f"VRの板を更新しました（{method_used}）。")

    def hide(self) -> None:
        """VR内の板を隠す（接続は保つ）。"""
        if not self.is_connected():
            return
        try:
            self._overlay.hideOverlay(self._handle)
        except Exception:
            pass

    def read_back_image(self) -> Optional[Image.Image]:
        """確認用：SteamVR に載っている板の画像を読み戻す（失敗時は None）。"""
        if not self.is_connected():
            return None
        try:
            buf_size = 1024 * 1024 * 4
            buf = (ctypes.c_ubyte * buf_size)()
            width, height = self._overlay.getOverlayImageData(self._handle, buf, buf_size)
            if width <= 0 or height <= 0:
                return None
            needed = int(width) * int(height) * 4
            raw = bytes(buf[:needed])
            return Image.frombytes("RGBA", (int(width), int(height)), raw)
        except Exception:
            return None

    def disconnect(self) -> None:
        """板を消して SteamVR との接続を安全に閉じる。"""
        overlay = self._overlay
        handle = self._handle
        runtime_started = self._runtime_started

        self._overlay = None
        self._handle = None
        self._connected = False
        self._runtime_started = False

        if overlay is not None and handle is not None:
            try:
                overlay.hideOverlay(handle)
            except Exception:
                pass
            try:
                overlay.destroyOverlay(handle)
            except Exception:
                pass

        # 板を作る途中で失敗したときも、SteamVR との接続を必ず閉じる
        if runtime_started and openvr is not None:
            try:
                openvr.shutdown()
            except Exception:
                pass

        if self._temp_png_path is not None:
            try:
                if self._temp_png_path.exists():
                    self._temp_png_path.unlink()
            except Exception:
                pass
            self._temp_png_path = None
