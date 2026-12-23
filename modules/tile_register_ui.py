"""② 牌の登録画面（スクショ上で牌を四角く囲み、37種類から選んで保存）。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from modules.ai_recognizer import recognize_hand_ai
from modules.auto_register import (
    AutoTileCandidate,
    build_batch_candidates,
    save_tile_template,
)
from modules.call_advisor import CALL_BUTTON_ITEMS
from modules.screen_capture import CapturedScreen, capture_primary_screen
from tiles import ALL_TILES, TILE_BY_LABEL, code_to_label

REGISTER_ITEMS: list[tuple[str, str]] = [(tile.code, tile.label) for tile in ALL_TILES] + list(CALL_BUTTON_ITEMS)

MAX_CANVAS_W = 840
MAX_CANVAS_H = 472
PREVIEW_MAX_SIZE = 104
BATCH_THUMB_MAX_SIZE = 48
MIN_CROP_SIZE = 8


@dataclass
class _BatchRow:
    """一括登録ダイアログの1行分のウィジェットと状態。"""

    candidate: AutoTileCandidate
    check_var: tk.BooleanVar
    combo_var: tk.StringVar
    status_label: tk.Label


class BatchAutoRegisterDialog(tk.Toplevel):
    """AIが自動検出した牌を確認・修正してまとめて登録する画面。"""

    def __init__(
        self,
        parent: tk.Misc,
        candidates: list[AutoTileCandidate],
        templates_dir: Path,
        on_saved: Optional[Callable[[list[str]], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.title("AIで自動検出した牌をまとめて登録")
        self.templates_dir = templates_dir
        self.on_saved = on_saved
        self._candidates = list(candidates)
        self._rows: list[_BatchRow] = []
        self._thumb_photos: list[ImageTk.PhotoImage] = []
        self._tile_labels = [tile.label for tile in ALL_TILES]

        scr_h = self.winfo_screenheight()
        dialog_h = min(540, max(320, int(scr_h * 0.72)))
        self.geometry(f"560x{dialog_h}")
        self.minsize(460, 300)
        self.resizable(True, True)
        self.transient(parent)

        self._build_ui()

    def _build_ui(self) -> None:
        guide = tk.Label(
            self,
            text=(
                "AIが見つけた牌の一覧です。名前が違っていればドロップダウンで直してから登録できます。\n"
                "※ すでに登録済みの牌と、同じ種類が重なった牌は最初からチェックを外しています。"
            ),
            anchor="w",
            justify="left",
            padx=10,
            pady=8,
            wraplength=530,
        )
        guide.pack(fill="x")

        # 小さい画面でも操作ボタンが見切れないよう、一覧より上に配置する
        action_bar = tk.Frame(self, padx=10, pady=4)
        action_bar.pack(fill="x")

        self.save_btn = tk.Button(
            action_bar,
            text="チェックした牌をまとめて登録",
            command=self._save_checked,
            padx=10,
            pady=5,
        )
        self.save_btn.pack(side="left", padx=(0, 6))

        tk.Button(
            action_bar,
            text="閉じる",
            command=self.destroy,
            padx=10,
            pady=5,
        ).pack(side="left", padx=(0, 12))

        unregistered_count = sum(1 for c in self._candidates if not c.already_registered)
        self.summary_label = tk.Label(
            action_bar,
            text=f"検出：{len(self._candidates)}枚（未登録 {unregistered_count}枚）",
            fg="#4a4a4a",
        )
        self.summary_label.pack(side="left")

        list_outer = tk.LabelFrame(self, text="検出した牌（左から順）", padx=6, pady=6)
        list_outer.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        self._canvas = tk.Canvas(list_outer, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(list_outer, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self._inner = tk.Frame(self._canvas)
        self._inner_win_id = self._canvas.create_window((0, 0), window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", self._on_inner_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self.bind("<MouseWheel>", self._on_mousewheel)
        self._canvas.bind("<MouseWheel>", self._on_mousewheel)
        self._inner.bind("<MouseWheel>", self._on_mousewheel)

        for idx, cand in enumerate(self._candidates):
            row_frame = tk.Frame(self._inner, pady=3)
            row_frame.pack(fill="x", padx=2)
            row_frame.bind("<MouseWheel>", self._on_mousewheel)

            check_var = tk.BooleanVar(value=cand.default_checked)
            cb = tk.Checkbutton(row_frame, variable=check_var)
            cb.pack(side="left", padx=(2, 6))

            thumb_img = self._make_thumbnail(cand.crop_bgr)
            self._thumb_photos.append(thumb_img)
            thumb_label = tk.Label(row_frame, image=thumb_img, width=52, height=52, relief="groove", bd=1)
            thumb_label.pack(side="left", padx=(0, 8))
            thumb_label.bind("<MouseWheel>", self._on_mousewheel)

            combo_var = tk.StringVar(value=code_to_label(cand.code))
            combo = ttk.Combobox(
                row_frame,
                textvariable=combo_var,
                values=self._tile_labels,
                state="readonly",
                width=16,
            )
            combo.pack(side="left", padx=(0, 10))

            status_text = self._format_status_text(cand.score, cand.status_note)
            status_color = "#26a269" if cand.status_note == "未登録" else "#5e5c64"
            status_label = tk.Label(row_frame, text=status_text, fg=status_color, anchor="w")
            status_label.pack(side="left", fill="x", expand=True)
            status_label.bind("<MouseWheel>", self._on_mousewheel)

            row = _BatchRow(
                candidate=cand,
                check_var=check_var,
                combo_var=combo_var,
                status_label=status_label,
            )
            self._rows.append(row)
            combo.bind("<<ComboboxSelected>>", lambda _e, r=row: self._on_row_code_changed(r))

            if idx < len(self._candidates) - 1:
                sep = ttk.Separator(self._inner, orient="horizontal")
                sep.pack(fill="x", padx=2)

    @staticmethod
    def _make_thumbnail(crop_bgr: np.ndarray) -> ImageTk.PhotoImage:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        cw, ch = pil_img.size
        scale = min(BATCH_THUMB_MAX_SIZE / cw, BATCH_THUMB_MAX_SIZE / ch)
        disp_w = max(1, int(round(cw * scale)))
        disp_h = max(1, int(round(ch * scale)))
        pil_img = pil_img.resize((disp_w, disp_h), Image.Resampling.NEAREST)
        return ImageTk.PhotoImage(pil_img)

    @staticmethod
    def _format_status_text(score: float, note: str) -> str:
        pct = int(round(score * 100))
        return f"確信度 {pct}% ／ {note}"

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._inner_win_id, width=max(1, event.width))

    def _on_mousewheel(self, event: tk.Event) -> None:
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
            if widget is not None and isinstance(widget, ttk.Combobox):
                return
            delta = int(-1 * (event.delta / 120)) if event.delta else 0
            if delta != 0:
                self._canvas.yview_scroll(delta, "units")
        except tk.TclError:
            pass

    def _on_row_code_changed(self, row: _BatchRow) -> None:
        tile = TILE_BY_LABEL.get(row.combo_var.get())
        if tile is None:
            return
        exists = (self.templates_dir / f"{tile.code}.png").is_file()
        note = "登録済み" if exists else "未登録"
        color = "#5e5c64" if exists else "#26a269"
        row.status_label.config(text=self._format_status_text(row.candidate.score, note), fg=color)
        if not exists:
            row.check_var.set(True)

    def _save_checked(
        self,
        confirm_overwrite_callback: Optional[Callable[[list[str]], bool]] = None,
    ) -> list[str]:
        selected_by_code: dict[str, AutoTileCandidate] = {}
        for row in self._rows:
            if not row.check_var.get():
                continue
            tile = TILE_BY_LABEL.get(row.combo_var.get())
            if tile is None:
                continue
            prev = selected_by_code.get(tile.code)
            if prev is None or row.candidate.score > prev.score:
                selected_by_code[tile.code] = row.candidate

        if not selected_by_code:
            messagebox.showwarning(
                "選択がありません",
                "登録したい牌にチェックを入れてください。",
                parent=self,
            )
            return []

        existing_codes = [
            code for code in selected_by_code if (self.templates_dir / f"{code}.png").is_file()
        ]
        allow_overwrite = False
        if existing_codes:
            if confirm_overwrite_callback is not None:
                allow_overwrite = bool(confirm_overwrite_callback(existing_codes))
            else:
                names = "・".join(code_to_label(c).split("（")[0] for c in existing_codes[:8])
                suffix = " ほか" if len(existing_codes) > 8 else ""
                allow_overwrite = messagebox.askyesno(
                    "上書き確認",
                    f"すでに登録済みの牌（{names}{suffix}）がチェックされています。\n"
                    "上書きしてもよいですか？\n"
                    "（「いいえ」を選ぶと、未登録の牌だけ保存します）",
                    parent=self,
                )

        saved_codes: list[str] = []
        for code, cand in selected_by_code.items():
            if save_tile_template(self.templates_dir, code, cand.crop_bgr, overwrite=allow_overwrite):
                saved_codes.append(code)

        if saved_codes:
            if self.on_saved is not None:
                self.on_saved(saved_codes)
            self.destroy()
            return saved_codes

        messagebox.showinfo(
            "新しく保存した牌はありません",
            "チェックされた牌はすべて登録済みのため、保存しませんでした。",
            parent=self,
        )
        return []


class TileRegisterWindow(tk.Toplevel):
    """牌の画像を切り抜いて保存するための画面。"""

    def __init__(
        self,
        parent: tk.Misc,
        templates_dir: Path,
        on_saved_callback: Optional[Callable[[], None]] = None,
        on_before_capture: Optional[Callable[[], None]] = None,
        game_name: Optional[str] = None,
        model_path: Optional[Path] = None,
        scan_region: Optional[tuple[int, int, int, int]] = None,
        capture_fn: Optional[Callable[[], CapturedScreen]] = None,
    ) -> None:
        super().__init__(parent)
        self.parent = parent
        self.templates_dir = templates_dir
        self.on_saved_callback = on_saved_callback
        self.on_before_capture = on_before_capture
        self.model_path = model_path
        self.scan_region = scan_region
        self.capture_fn = capture_fn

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

        # モニター解像度に合わせてキャンバス上限を自動調整（ボタンの見切れ防止）
        scr_w = self.winfo_screenwidth()
        scr_h = self.winfo_screenheight()
        self._max_canvas_w = min(820, max(480, int(scr_w * 0.62)))
        self._max_canvas_h = min(440, max(260, int(scr_h * 0.52)))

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
                "一覧の一番下でゲームの「ポン」「チー」「カン」「リーチ」「ロン」ボタンも登録できます。\n"
                "※ 「AIで自動検出してまとめて登録」を押すと、画面の牌をまとめて切り抜いて確認・保存できます。"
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

        self.ai_batch_btn = tk.Button(
            top_bar,
            text="AIで自動検出してまとめて登録",
            command=self._open_ai_batch_register,
            padx=10,
            pady=4,
        )
        self.ai_batch_btn.pack(side="left", padx=(8, 0))

        self.count_label = tk.Label(top_bar, text="", padx=12)
        self.count_label.pack(side="left")

        body = tk.Frame(self, padx=10, pady=8)
        body.pack(fill="both", expand=True)

        # 左側：スクリーンショット表示＆マウス選択キャンバス
        canvas_frame = tk.LabelFrame(body, text="スクリーンショット（牌をドラッグして囲む）")
        canvas_frame.pack(side="left", padx=(0, 10))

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

        list_frame = tk.LabelFrame(
            right_panel,
            text=f"種類を選ぶ（牌{len(ALL_TILES)}種＋鳴きボタン{len(CALL_BUTTON_ITEMS)}種）",
        )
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
        scale_w = self._max_canvas_w / src_w
        scale_h = self._max_canvas_h / src_h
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

    def refresh_from_disk(self) -> None:
        """保存先フォルダの状態を読み直し、一覧と登録済みプレビューを更新する。"""
        if not self.winfo_exists():
            return
        selection = self.tile_listbox.curselection()
        keep_index = int(selection[0]) if selection else None
        self._refresh_tile_list(keep_index=keep_index)
        self._show_registered_preview(keep_index)

    def _open_ai_batch_register(self) -> Optional[BatchAutoRegisterDialog]:
        if self._captured_bgr is None:
            messagebox.showwarning(
                "まだ画面がありません",
                "先に「画面を取り込む（撮り直す）」を押してください。",
                parent=self,
            )
            return None
        if self.model_path is None or not self.model_path.is_file():
            messagebox.showwarning(
                "AIモデルが見つかりません",
                "AIモデルが見つからないため、自動検出できません。",
                parent=self,
            )
            return None

        h, w = self._captured_bgr.shape[:2]
        captured = CapturedScreen(
            image_bgr=self._captured_bgr,
            offset_x=0,
            offset_y=0,
            width=w,
            height=h,
        )
        try:
            reading = recognize_hand_ai(
                captured,
                self.model_path,
                search_region=self.scan_region,
            )
        except Exception as exc:
            messagebox.showerror(
                "自動検出エラー",
                f"AIによる牌の自動検出に失敗しました：\n{exc}",
                parent=self,
            )
            return None

        candidates = build_batch_candidates(
            self._captured_bgr,
            reading.tiles,
            self.templates_dir,
        )
        if not candidates:
            messagebox.showinfo(
                "牌が見つかりませんでした",
                "画面から手牌を見つけられませんでした。\n"
                "ゲーム画面を映した状態で撮り直すか、メイン画面で「読み取り範囲を設定」してから試してください。",
                parent=self,
            )
            return None

        return BatchAutoRegisterDialog(
            self,
            candidates=candidates,
            templates_dir=self.templates_dir,
            on_saved=self._on_batch_saved,
        )

    def _on_batch_saved(self, saved_codes: list[str]) -> None:
        self.refresh_from_disk()
        self.status_label.config(
            text=f"AIで {len(saved_codes)} 種の牌をまとめて登録しました！",
            fg="#26a269",
        )
        if self.on_saved_callback is not None:
            self.on_saved_callback()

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
