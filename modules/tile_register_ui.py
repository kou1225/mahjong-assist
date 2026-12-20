"""② 牌の登録画面（スクショ上で牌を四角く囲み、37種類から選んで保存）。"""

from pathlib import Path
from typing import Callable, Optional
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from modules.call_advisor import CALL_BUTTON_ITEMS
from modules.screen_capture import capture_primary_screen
from tiles import ALL_TILES

REGISTER_ITEMS: list[tuple[str, str]] = [(tile.code, tile.label) for tile in ALL_TILES] + list(CALL_BUTTON_ITEMS)

MAX_CANVAS_W = 840
MAX_CANVAS_H = 472
PREVIEW_MAX_SIZE = 104
MIN_CROP_SIZE = 8


class TileRegisterWindow(tk.Toplevel):
    """牌の画像を切り抜いて保存するための画面。"""

    def __init__(
        self,
        parent: tk.Misc,
        templates_dir: Path,
        on_saved_callback: Optional[Callable[[], None]] = None,
        on_before_capture: Optional[Callable[[], None]] = None,
        game_name: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.parent = parent
        self.templates_dir = templates_dir
        self.on_saved_callback = on_saved_callback
        self.on_before_capture = on_before_capture

        title = f"牌の画像を登録する（{game_name}）" if game_name else "牌の画像を登録する"
        self.title(title)
        self.resizable(True, True)

        self._captured_bgr: Optional[np.ndarray] = None
        self._display_scale: float = 1.0
        self._canvas_photo: Optional[ImageTk.PhotoImage] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._registered_photo: Optional[ImageTk.PhotoImage] = None

        self._drag_start: Optional[tuple[int, int]] = None
        self._selection_rect_id: Optional[int] = None
        self._selected_crop_box: Optional[tuple[int, int, int, int]] = None

        self._build_ui()
        self._refresh_tile_list()

    def _build_ui(self) -> None:
        guide = tk.Label(
            self,
            text=(
                "①「画面を取り込む」を押す → "
                "② 画像の上で牌をマウスで四角く囲む → "
                "③ 右側で種類を選んで「この画像を保存する」を押してください\n"
                "※ 牌のふち（枠線）が少し入るように囲むと読み取りやすくなります。"
                "一覧の一番下でゲームの「ポン」「チー」ボタンも登録できます。"
            ),
            anchor="w",
            justify="left",
            padx=10,
            pady=8,
        )
        guide.pack(fill="x")

        top_bar = tk.Frame(self, padx=10, pady=4)
        top_bar.pack(fill="x")

        self.capture_btn = tk.Button(
            top_bar,
            text="画面を取り込む（撮り直す）",
            command=self._start_capture,
            padx=12,
            pady=4,
        )
        self.capture_btn.pack(side="left")

        self.count_label = tk.Label(top_bar, text="", padx=12)
        self.count_label.pack(side="left")

        body = tk.Frame(self, padx=10, pady=8)
        body.pack(fill="both", expand=True)

        # 左側：スクリーンショット表示＆マウス選択キャンバス
        canvas_frame = tk.LabelFrame(body, text="スクリーンショット（牌をドラッグして囲む）")
        canvas_frame.pack(side="left", padx=(0, 10))

        self.canvas = tk.Canvas(
            canvas_frame,
            width=MAX_CANVAS_W,
            height=MAX_CANVAS_H,
            bg="#2b2b2b",
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.create_text(
            MAX_CANVAS_W // 2,
            MAX_CANVAS_H // 2,
            text="まだ画面を取り込んでいません。\n上の「画面を取り込む（撮り直す）」を押してください。",
            fill="#e0e0e0",
            justify="center",
        )

        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        # 右側：プレビュー2枠（囲んだ牌／登録済みの写真）＆牌の種類一覧＆保存ボタン
        right_panel = tk.Frame(body, width=280)
        right_panel.pack(side="left", fill="y")

        previews_row = tk.Frame(right_panel)
        previews_row.pack(fill="x", pady=(0, 6))

        preview_frame = tk.LabelFrame(previews_row, text="囲んだ牌", width=132, height=138)
        preview_frame.pack(side="left", padx=(0, 6))
        preview_frame.pack_propagate(False)

        self.preview_label = tk.Label(preview_frame, text="未選択", justify="center")
        self.preview_label.pack(expand=True)

        reg_frame = tk.LabelFrame(previews_row, text="登録済みの写真", width=132, height=138)
        reg_frame.pack(side="left")
        reg_frame.pack_propagate(False)

        self.registered_preview_label = tk.Label(reg_frame, text="一覧で牌を\n選ぶと表示", justify="center")
        self.registered_preview_label.pack(expand=True)

        self.registered_info_label = tk.Label(right_panel, text="", anchor="w", fg="#5e5c64")
        self.registered_info_label.pack(fill="x", pady=(0, 4))

        list_frame = tk.LabelFrame(right_panel, text="種類を選ぶ（牌37種＋鳴きボタン2種）")
        list_frame.pack(fill="both", expand=True, pady=(0, 6))

        scrollbar = tk.Scrollbar(list_frame, orient="vertical")
        self.tile_listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            height=13,
            width=26,
            exportselection=False,
        )
        scrollbar.config(command=self.tile_listbox.yview)
        self.tile_listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tile_listbox.bind("<<ListboxSelect>>", self._on_tile_selected)

        btn_save = tk.Button(
            right_panel,
            text="この画像を保存する",
            command=self._save_selected_tile,
            pady=6,
        )
        btn_save.pack(fill="x", pady=(0, 4))

        btn_delete = tk.Button(
            right_panel,
            text="選んだ登録を消す",
            command=self._delete_selected_tile,
            pady=4,
        )
        btn_delete.pack(fill="x", pady=(0, 4))

        btn_close = tk.Button(
            right_panel,
            text="閉じる",
            command=self.destroy,
            pady=4,
        )
        btn_close.pack(fill="x")

        self.status_label = tk.Label(
            self,
            text="",
            anchor="w",
            justify="left",
            padx=10,
            pady=6,
            fg="#1a5fb4",
        )
        self.status_label.pack(fill="x")

    def _start_capture(self) -> None:
        """自分の画面や赤い枠が一瞬写り込まないように隠してからスクリーンショットを撮る。"""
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
            captured = capture_primary_screen()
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
        self._selected_crop_box = None
        self._selection_rect_id = None
        self._show_captured_image(captured_bgr)
        self.preview_label.config(image="", text="まだ囲んでいません")
        self._preview_photo = None
        self.status_label.config(
            text="画面を取り込みました。牌をマウスで四角く囲んでください。",
            fg="#1a5fb4",
        )

    def _show_captured_image(self, image_bgr: np.ndarray) -> None:
        src_h, src_w = image_bgr.shape[:2]
        scale_w = MAX_CANVAS_W / src_w
        scale_h = MAX_CANVAS_H / src_h
        self._display_scale = min(scale_w, scale_h, 1.0)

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

    def _on_mouse_down(self, event: tk.Event) -> None:
        if self._captured_bgr is None:
            return
        self._drag_start = (int(event.x), int(event.y))
        if self._selection_rect_id is not None:
            self.canvas.delete(self._selection_rect_id)
        self._selection_rect_id = self.canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#ff0000",
            width=2,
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
        x1 = int(round(min(sx, ex) / self._display_scale))
        y1 = int(round(min(sy, ey) / self._display_scale))
        x2 = int(round(max(sx, ex) / self._display_scale))
        y2 = int(round(max(sy, ey) / self._display_scale))

        x1 = max(0, min(src_w, x1))
        y1 = max(0, min(src_h, y1))
        x2 = max(0, min(src_w, x2))
        y2 = max(0, min(src_h, y2))

        if (x2 - x1) < MIN_CROP_SIZE or (y2 - y1) < MIN_CROP_SIZE:
            self._selected_crop_box = None
            self.preview_label.config(image="", text="まだ囲んでいません")
            self._preview_photo = None
            self.status_label.config(
                text="囲んだ範囲が小さすぎます。もう少し大きく牌を囲んでください。",
                fg="#c01c28",
            )
            return

        self._selected_crop_box = (x1, y1, x2, y2)
        self._update_preview(self._captured_bgr[y1:y2, x1:x2])
        self.status_label.config(
            text=(
                f"範囲を選びました（幅 {x2 - x1}px × 高さ {y2 - y1}px）。"
                "右側で牌の種類を選んで保存してください。"
            ),
            fg="#1a5fb4",
        )

    def _update_preview(self, cropped_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        crop_w, crop_h = pil_img.size
        scale = min(PREVIEW_MAX_SIZE / crop_w, PREVIEW_MAX_SIZE / crop_h)
        disp_w = max(1, int(round(crop_w * scale)))
        disp_h = max(1, int(round(crop_h * scale)))
        pil_img = pil_img.resize((disp_w, disp_h), Image.Resampling.NEAREST)

        self._preview_photo = ImageTk.PhotoImage(pil_img)
        self.preview_label.config(image=self._preview_photo, text="")

    def _on_tile_selected(self, _event: Optional[tk.Event] = None) -> None:
        selection = self.tile_listbox.curselection()
        if not selection:
            self._show_registered_preview(None)
            return
        self._show_registered_preview(int(selection[0]))

    def _show_registered_preview(self, list_index: Optional[int]) -> None:
        """一覧で選んだ牌／鳴きボタンの登録済み写真を読み込んで表示する。"""
        if list_index is None or not (0 <= list_index < len(REGISTER_ITEMS)):
            self._registered_photo = None
            self.registered_preview_label.config(image="", text="一覧で牌を\n選ぶと表示")
            self.registered_info_label.config(text="")
            return

        code, label = REGISTER_ITEMS[list_index]
        path = self.templates_dir / f"{code}.png"
        if not path.is_file():
            self._registered_photo = None
            self.registered_preview_label.config(image="", text="まだ登録\nされていません")
            self.registered_info_label.config(text=f"{label}：未登録")
            return

        try:
            raw_bytes = path.read_bytes()
            buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            img_bgr = None

        if img_bgr is None or img_bgr.size == 0:
            self._registered_photo = None
            self.registered_preview_label.config(image="", text="読み込めません\nでした")
            self.registered_info_label.config(text=f"{label}：読み込み失敗")
            return

        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        scale = min(PREVIEW_MAX_SIZE / w, PREVIEW_MAX_SIZE / h)
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))
        pil_img = pil_img.resize((disp_w, disp_h), Image.Resampling.NEAREST)

        self._registered_photo = ImageTk.PhotoImage(pil_img)
        self.registered_preview_label.config(image=self._registered_photo, text="")
        self.registered_info_label.config(text=f"登録済み：{label}（{w}×{h}px）")

    def _refresh_tile_list(self, keep_index: Optional[int] = None) -> None:
        self.tile_listbox.delete(0, tk.END)
        tile_saved = 0
        btn_saved = 0
        tile_codes = {t.code for t in ALL_TILES}
        for code, label in REGISTER_ITEMS:
            exists = (self.templates_dir / f"{code}.png").exists()
            if exists:
                if code in tile_codes:
                    tile_saved += 1
                else:
                    btn_saved += 1
                prefix = "✓ "
            else:
                prefix = "　 "
            self.tile_listbox.insert(tk.END, f"{prefix}{label}")

        self.count_label.config(
            text=f"登録済み：牌 {tile_saved} / {len(ALL_TILES)} 種 ／ 鳴きボタン {btn_saved} / {len(CALL_BUTTON_ITEMS)} 種"
        )

        if keep_index is not None and 0 <= keep_index < len(REGISTER_ITEMS):
            self.tile_listbox.selection_set(keep_index)
            self.tile_listbox.see(keep_index)

    def _save_selected_tile(self) -> None:
        if self._captured_bgr is None:
            messagebox.showwarning("まだ画面がありません", "先に「画面を取り込む（撮り直す）」を押してください。", parent=self)
            return
        if self._selected_crop_box is None:
            messagebox.showwarning("まだ範囲を囲んでいません", "画像の上で牌またはボタンをマウスで四角く囲んでください。", parent=self)
            return

        selection = self.tile_listbox.curselection()
        if not selection:
            messagebox.showwarning("種類が未選択です", "右側の一覧から種類を選んでください。", parent=self)
            return

        list_index = int(selection[0])
        code, label = REGISTER_ITEMS[list_index]
        x1, y1, x2, y2 = self._selected_crop_box
        cropped_bgr = self._captured_bgr[y1:y2, x1:x2]

        # Windowsの日本語を含むフォルダ名でも保存できるよう、imencode + write_bytes を使う
        ok, encoded = cv2.imencode(".png", cropped_bgr)
        if not ok:
            messagebox.showerror("保存エラー", "画像の変換に失敗しました。", parent=self)
            return

        try:
            self.templates_dir.mkdir(parents=True, exist_ok=True)
            save_path = self.templates_dir / f"{code}.png"
            save_path.write_bytes(encoded.tobytes())
        except OSError as exc:
            messagebox.showerror("保存エラー", f"画像の保存に失敗しました：\n{exc}", parent=self)
            return

        self._refresh_tile_list(keep_index=list_index)
        self._show_registered_preview(list_index)
        self.status_label.config(
            text=f"「{label}」を保存しました！ 続けて別の画像を囲んで登録できます。",
            fg="#26a269",
        )
        if self.on_saved_callback is not None:
            self.on_saved_callback()

    def _delete_selected_tile(self) -> None:
        selection = self.tile_listbox.curselection()
        if not selection:
            messagebox.showwarning("種類が未選択です", "右側の一覧から消したい種類を選んでください。", parent=self)
            return

        list_index = int(selection[0])
        code, label = REGISTER_ITEMS[list_index]
        target_path = self.templates_dir / f"{code}.png"
        if not target_path.exists():
            messagebox.showinfo("登録されていません", f"「{label}」はまだ登録されていません。", parent=self)
            return

        ok = messagebox.askyesno(
            "登録を消す確認",
            f"「{label}」の登録画像を消しますか？",
            parent=self,
        )
        if not ok:
            return

        try:
            target_path.unlink()
        except OSError as exc:
            messagebox.showerror("削除エラー", f"画像の削除に失敗しました：\n{exc}", parent=self)
            return

        self._refresh_tile_list(keep_index=list_index)
        self._show_registered_preview(list_index)
        self.status_label.config(
            text=f"「{label}」の登録画像を消しました。",
            fg="#1a5fb4",
        )
        if self.on_saved_callback is not None:
            self.on_saved_callback()
