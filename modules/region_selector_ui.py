"""読み取り範囲（手牌が並んでいる場所）をユーザーが設定する画面。"""

import json
from pathlib import Path
from typing import Callable, Optional
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from modules.screen_capture import CapturedScreen, capture_primary_screen

MAX_CANVAS_W = 860
MAX_CANVAS_H = 484
MIN_REGION_SIZE = 20


def load_scan_region(path: Path) -> Optional[tuple[int, int, int, int]]:
    """保存済みの読み取り範囲 (x, y, width, height) を読み込む。"""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            x = int(data["x"])
            y = int(data["y"])
            w = int(data["width"])
            h = int(data["height"])
            if w >= MIN_REGION_SIZE and h >= MIN_REGION_SIZE:
                return (max(0, x), max(0, y), w, h)
    except Exception:
        return None
    return None


def save_scan_region(path: Path, region: Optional[tuple[int, int, int, int]]) -> None:
    """読み取り範囲をJSONファイルに保存する（Noneなら解除として削除）。"""
    if region is None:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y, w, h = region
    payload = {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class RegionSelectorWindow(tk.Toplevel):
    """スクリーンショット上で読み取る範囲をマウスで四角く囲む画面。"""

    def __init__(
        self,
        parent: tk.Misc,
        current_region: Optional[tuple[int, int, int, int]] = None,
        on_region_changed: Optional[Callable[[Optional[tuple[int, int, int, int]]], None]] = None,
        on_before_capture: Optional[Callable[[], None]] = None,
        game_name: Optional[str] = None,
        capture_fn: Optional[Callable[[], CapturedScreen]] = None,
    ) -> None:
        super().__init__(parent)
        self.parent = parent
        self._current_region = current_region
        self.on_region_changed = on_region_changed
        self.on_before_capture = on_before_capture
        self.capture_fn = capture_fn

        title = f"読み取り範囲を設定する（{game_name}）" if game_name else "読み取り範囲を設定する"
        self.title(title)
        self.resizable(True, True)

        self._captured_bgr: Optional[np.ndarray] = None
        self._display_scale: float = 1.0
        self._canvas_photo: Optional[ImageTk.PhotoImage] = None

        self._drag_start: Optional[tuple[int, int]] = None
        self._selection_rect_id: Optional[int] = None
        self._selected_region: Optional[tuple[int, int, int, int]] = None

        # モニター解像度に合わせてキャンバス上限を自動調整（ボタンの見切れ防止）
        scr_w = self.winfo_screenwidth()
        scr_h = self.winfo_screenheight()
        self._max_canvas_w = min(MAX_CANVAS_W, max(480, int(scr_w * 0.72)))
        self._max_canvas_h = min(440, max(260, int(scr_h * 0.52)))

        self._build_ui()
        self._update_region_label()

    def _build_ui(self) -> None:
        guide = tk.Label(
            self,
            text=(
                "①「画面を取り込む」を押す → "
                "② 手牌が並んでいる範囲をマウスで四角く囲む → "
                "③「この範囲に決める」を押してください\n"
                "※ 右側の鳴いた牌や捨て牌は入れず、自分の手牌が並ぶ範囲だけを囲むと正確です。"
            ),
            anchor="w",
            justify="left",
            padx=10,
            pady=6,
        )
        guide.pack(fill="x")

        top_bar = tk.Frame(self, padx=10, pady=4)
        top_bar.pack(fill="x")

        self.capture_btn = tk.Button(
            top_bar,
            text="画面を取り込む（撮り直す）",
            command=self._start_capture,
            padx=10,
            pady=4,
        )
        self.capture_btn.pack(side="left", padx=(0, 8))

        self.region_label = tk.Label(top_bar, text="", anchor="w")
        self.region_label.pack(side="left")

        # 決定・解除・閉じるボタンも上部に置いて、小さい画面でも見切れないようにする
        btn_bar = tk.Frame(self, padx=10, pady=4)
        btn_bar.pack(fill="x")

        tk.Button(
            btn_bar,
            text="この範囲に決める",
            command=self._apply_region,
            padx=12,
            pady=4,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            btn_bar,
            text="範囲を解除（画面全体に戻す）",
            command=self._clear_region,
            padx=10,
            pady=4,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            btn_bar,
            text="閉じる",
            command=self.destroy,
            padx=12,
            pady=4,
        ).pack(side="right")

        canvas_frame = tk.LabelFrame(self, text="スクリーンショット（青い枠＝今の範囲 ／ 赤い枠＝新しく選んだ範囲）")
        canvas_frame.pack(padx=10, pady=4)

        self.canvas = tk.Canvas(
            canvas_frame,
            width=self._max_canvas_w,
            height=self._max_canvas_h,
            bg="#2b2b2b",
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.create_text(
            self._max_canvas_w // 2,
            self._max_canvas_h // 2,
            text="まだ画面を取り込んでいません。\n上の「画面を取り込む（撮り直す）」を押してください。",
            fill="#e0e0e0",
            justify="center",
        )

        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        self.status_label = tk.Label(self, text="", anchor="w", padx=10, pady=4, fg="#1a5fb4")
        self.status_label.pack(fill="x")

    def _update_region_label(self) -> None:
        if self._current_region is None:
            self.region_label.config(text="今の設定：画面全体")
        else:
            x, y, w, h = self._current_region
            self.region_label.config(text=f"今の設定：左上({x}, {y}) 幅{w}×高さ{h}")

    def _start_capture(self) -> None:
        if self.on_before_capture is not None:
            self.on_before_capture()
        self.capture_btn.config(state="disabled")
        self.status_label.config(text="画面を取り込んでいます…", fg="#1a5fb4")
        self.parent.withdraw()
        self.withdraw()
        self.after(300, self._do_capture)

    def _do_capture(self) -> None:
        if not self.winfo_exists():
            try:
                self.parent.deiconify()
            except tk.TclError:
                pass
            return

        error_text: Optional[str] = None
        captured_bgr: Optional[np.ndarray] = None
        try:
            captured = self.capture_fn() if self.capture_fn is not None else capture_primary_screen()
            captured_bgr = captured.image_bgr
        except Exception as exc:
            error_text = f"画面の取り込みに失敗しました：{exc}"
        finally:
            try:
                self.parent.deiconify()
            except tk.TclError:
                pass
            if self.winfo_exists():
                self.capture_btn.config(state="normal")
                self.deiconify()
                self.lift()
                self.focus_force()

        if not self.winfo_exists():
            return
        if error_text is not None or captured_bgr is None:
            self.status_label.config(text=error_text or "画面の取り込みに失敗しました。", fg="#c01c28")
            return

        self._captured_bgr = captured_bgr
        self._selected_region = None
        self._selection_rect_id = None
        self._show_captured_image(captured_bgr)
        self.status_label.config(
            text="手牌が並んでいる範囲（ツモ牌も入る広さ）をドラッグして囲んでください。",
            fg="#1a5fb4",
        )

    def _show_captured_image(self, image_bgr: np.ndarray) -> None:
        src_h, src_w = image_bgr.shape[:2]
        self._display_scale = min(self._max_canvas_w / src_w, self._max_canvas_h / src_h, 1.0)
        disp_w = max(1, int(round(src_w * self._display_scale)))
        disp_h = max(1, int(round(src_h * self._display_scale)))

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        if disp_w != src_w or disp_h != src_h:
            pil_img = pil_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

        self._canvas_photo = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.config(width=disp_w, height=disp_h)
        self.canvas.create_image(0, 0, anchor="nw", image=self._canvas_photo)

        # 現在の設定範囲を青い点線枠で表示する
        if self._current_region is not None:
            x, y, w, h = self._current_region
            dx1 = x * self._display_scale
            dy1 = y * self._display_scale
            dx2 = (x + w) * self._display_scale
            dy2 = (y + h) * self._display_scale
            self.canvas.create_rectangle(
                dx1, dy1, dx2, dy2,
                outline="#1c71d8",
                width=2,
                dash=(6, 4),
            )

    def _on_mouse_down(self, event: tk.Event) -> None:
        if self._captured_bgr is None:
            return
        self._drag_start = (int(event.x), int(event.y))
        if self._selection_rect_id is not None:
            self.canvas.delete(self._selection_rect_id)
        self._selection_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ff0000", width=2
        )

    def _on_mouse_drag(self, event: tk.Event) -> None:
        if self._drag_start is None or self._selection_rect_id is None:
            return
        sx, sy = self._drag_start
        self.canvas.coords(self._selection_rect_id, sx, sy, int(event.x), int(event.y))

    def _on_mouse_up(self, event: tk.Event) -> None:
        if self._captured_bgr is None or self._drag_start is None:
            return
        sx, sy = self._drag_start
        ex, ey = int(event.x), int(event.y)
        self._drag_start = None

        src_h, src_w = self._captured_bgr.shape[:2]
        x1 = max(0, min(src_w, int(round(min(sx, ex) / self._display_scale))))
        y1 = max(0, min(src_h, int(round(min(sy, ey) / self._display_scale))))
        x2 = max(0, min(src_w, int(round(max(sx, ex) / self._display_scale))))
        y2 = max(0, min(src_h, int(round(max(sy, ey) / self._display_scale))))

        if (x2 - x1) < MIN_REGION_SIZE or (y2 - y1) < MIN_REGION_SIZE:
            self._selected_region = None
            self.status_label.config(
                text="囲んだ範囲が小さすぎます。手牌全体が入るように大きく囲んでください。",
                fg="#c01c28",
            )
            return

        self._selected_region = (x1, y1, x2 - x1, y2 - y1)
        self.status_label.config(
            text=f"新しい範囲を選びました（幅 {x2 - x1}×高さ {y2 - y1}px）。「この範囲に決める」を押してください。",
            fg="#1a5fb4",
        )

    def _apply_region(self) -> None:
        if self._captured_bgr is None:
            messagebox.showwarning("まだ画面がありません", "先に「画面を取り込む（撮り直す）」を押してください。", parent=self)
            return
        if self._selected_region is None:
            messagebox.showwarning("まだ範囲を囲んでいません", "画像の上で手牌の範囲をドラッグして囲んでください。", parent=self)
            return

        self._current_region = self._selected_region
        self._update_region_label()
        if self.on_region_changed is not None:
            self.on_region_changed(self._current_region)
        self.status_label.config(
            text="読み取り範囲を保存しました！",
            fg="#26a269",
        )

    def _clear_region(self) -> None:
        self._current_region = None
        self._selected_region = None
        self._update_region_label()
        if self._captured_bgr is not None:
            self._show_captured_image(self._captured_bgr)
        if self.on_region_changed is not None:
            self.on_region_changed(None)
        self.status_label.config(
            text="範囲設定を解除しました（画面全体から読み取ります）。",
            fg="#1a5fb4",
        )
