"""麻雀アシスト（オフライン練習専用）のメイン画面。"""

import ctypes
from dataclasses import dataclass, replace as dc_replace
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Optional

import numpy as np

from modules.ai_recognizer import (
    DEFAULT_MODEL_NAME,
    clear_ai_band_hint,
    last_timing as ai_last_timing,
    clear_ai_caches,
    recognize_hand_ai,
    recognize_hand_hybrid,
    resolve_model_path,
)
from modules.auto_register import auto_register_from_tiles, auto_register_verified_slots
from modules.call_advisor import (
    CALL_BUTTON_ITEMS,
    CALL_HAND_COUNTS,
    AnkanOption,
    CallAnalysis,
    CallButtonsDetected,
    CallOption,
    analyze_ankan,
    analyze_calls,
    detect_call_buttons,
    has_registered_call_buttons,
)
from modules.discard_calculator import (
    TARGET_YAKU_AUTO,
    TARGET_YAKU_CHIITOI,
    TARGET_YAKU_CHOICES,
    TARGET_YAKU_KOKUSHI,
    TARGET_YAKU_RIICHI,
    DiscardAnalysis,
    calculate_best_discard,
)
from modules.game_profiles import DEFAULT_PROFILE_ID, GameProfile, GameProfileStore
from modules.overlay_window import (
    BORDER_WIDTH as OVERLAY_BORDER_WIDTH,
    CALL_BORDER_COLOR,
    CHI_BORDER_COLOR,
    KAN_BORDER_COLOR,
    PADDING as OVERLAY_PADDING,
    PON_BORDER_COLOR,
    CallBannerOverlay,
    RedFrameOverlay,
)
from modules.region_selector_ui import (
    RegionSelectorWindow,
    load_scan_region,
    save_scan_region,
)
from modules.screen_capture import CapturedScreen, capture_primary_screen
from modules.tile_recognizer import HandReading, clear_template_caches, recognize_hand
from modules.tile_register_ui import TileRegisterWindow
from tiles import ALL_TILES, TILE_BY_LABEL, code_to_label, index_34_to_label

EXCLUDE_LABEL = "（除外する）"
MODE_HYBRID = "hybrid"
MODE_AI = "ai"
MODE_TEMPLATE = "template"

KAN_TEXT_COLOR = "#e61980"
BANNER_PON_TEXT = "#62a0ea"
BANNER_CHI_TEXT = "#57e389"
BANNER_KAN_TEXT = "#ff69b4"

AUTO_SCAN_INTERVAL_MS = 450
CALL_BUTTON_CHECK_INTERVAL_MS = 350
PIXEL_DIFF_THRESHOLD = 15
FRAME_CHANGE_RATIO_THRESHOLD = 0.002  # 0.2%以上のピクセルが変わったら再読み取りする

if getattr(sys, "frozen", False):
    # exeにしたときは、exeと同じ場所の data フォルダに牌の画像・範囲設定を保存する
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "data" / "templates"
SCAN_REGION_PATH = BASE_DIR / "data" / "scan_region.json"
APP_VERSION = "v12"
ICON_FILENAME = "app_icon.ico"


def resolve_icon_path() -> Optional[Path]:
    """アプリアイコン（.ico）の場所を探す（PyInstallerのexe実行にも対応）。"""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / ICON_FILENAME)
    candidates.append(BASE_DIR / "assets" / ICON_FILENAME)
    candidates.append(Path(__file__).resolve().parent / "assets" / ICON_FILENAME)
    for path in candidates:
        if path.is_file():
            return path
    return None


def enable_windows_dpi_awareness() -> None:
    """Windowsの表示拡大率（125%や150%など）による位置ズレを防ぐ。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass
class HandSlot:
    """画面上の1枚分の牌（手動修正用ドロップダウンと元の位置情報）。"""

    var: tk.StringVar
    rect: Optional[tuple[int, int, int, int]]  # (x, y, width, height)。手動追加時は None
    edited: bool = False


def _format_shanten(shanten: int) -> str:
    if shanten <= -1:
        return "上がり（和了）"
    if shanten == 0:
        return "テンパイ（あと1枚で上がり！）"
    return f"{shanten}向聴（テンパイまであと{shanten}枚）"


def _compute_region_diff(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    search_region: Optional[tuple[int, int, int, int]],
    mask_abs_rect: Optional[tuple[int, int, int, int]],
    offset_x: int,
    offset_y: int,
    extra_mask_rects: Optional[list[tuple[int, int, int, int]]] = None,
) -> float:
    """前回と今回で「大きく変わったピクセルの割合（0.0〜1.0、枠領域は除外）」を返す。

    手牌14枚のうち1枚だけ変わった場合でも平均輝度差は小さいため、
    変化したピクセルの割合で判定する。
    """
    if prev_bgr.shape != curr_bgr.shape:
        return 1.0

    h, w = curr_bgr.shape[:2]
    if search_region is not None:
        rx, ry, rw, rh = search_region
        x0, y0 = max(0, rx), max(0, ry)
        x1, y1 = min(w, rx + rw), min(h, ry + rh)
        if x1 <= x0 or y1 <= y0:
            return 1.0
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    # 計算量を減らすため間引きして比較する
    step = 4 if (x1 - x0) * (y1 - y0) > 200_000 else 2
    p = prev_bgr[y0:y1:step, x0:x1:step].astype(np.int16)
    c = curr_bgr[y0:y1:step, x0:x1:step].astype(np.int16)
    diff = np.abs(c - p).mean(axis=2)
    changed = diff >= PIXEL_DIFF_THRESHOLD

    keep = np.ones(diff.shape, dtype=bool)
    has_mask = False

    if mask_abs_rect is not None:
        mx, my, mw, mh = mask_abs_rect
        pad = OVERLAY_PADDING + 8
        lx0 = mx - offset_x - pad - x0
        ly0 = my - offset_y - pad - y0
        lx1 = mx - offset_x + mw + pad - x0
        ly1 = my - offset_y + mh + pad - y0
        sx0 = max(0, lx0 // step)
        sy0 = max(0, ly0 // step)
        sx1 = min(diff.shape[1], (lx1 + step - 1) // step)
        sy1 = min(diff.shape[0], (ly1 + step - 1) // step)
        if sx1 > sx0 and sy1 > sy0:
            keep[sy0:sy1, sx0:sx1] = False
            has_mask = True

    if extra_mask_rects:
        outer_pad = OVERLAY_PADDING + 8
        inner_shrink = OVERLAY_BORDER_WIDTH + 6
        for mx, my, mw, mh in extra_mask_rects:
            # 青枠の線まわりだけを除外し、牌の内側の変化は引き続き検知する
            ox0 = max(0, (mx - offset_x - outer_pad - x0) // step)
            oy0 = max(0, (my - offset_y - outer_pad - y0) // step)
            ox1 = min(diff.shape[1], (mx - offset_x + mw + outer_pad - x0 + step - 1) // step)
            oy1 = min(diff.shape[0], (my - offset_y + mh + outer_pad - y0 + step - 1) // step)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            ix0 = max(0, (mx - offset_x + inner_shrink - x0 + step - 1) // step)
            iy0 = max(0, (my - offset_y + inner_shrink - y0 + step - 1) // step)
            ix1 = min(diff.shape[1], (mx - offset_x + mw - inner_shrink - x0) // step)
            iy1 = min(diff.shape[0], (my - offset_y + mh - inner_shrink - y0) // step)
            keep[oy0:oy1, ox0:ox1] = False
            if ix1 > ix0 and iy1 > iy0:
                keep[iy0:iy1, ix0:ix1] = True
            has_mask = True

    if has_mask and np.any(keep):
        return float(changed[keep].mean())

    return float(changed.mean())


class MahjongAssistApp:
    """メインウィンドウと各処理モジュールをつなぐクラス。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"麻雀アシスト（オフライン練習用） {APP_VERSION}")
        self.root.geometry("760x540")
        self.root.minsize(460, 320)
        self.root.resizable(True, True)
        icon_path = resolve_icon_path()
        if icon_path is not None:
            try:
                self.root.iconbitmap(default=str(icon_path))
            except tk.TclError:
                pass

        self.overlay = RedFrameOverlay(root)
        self.call_overlay = RedFrameOverlay(root, border_color=CALL_BORDER_COLOR)
        self.call_banner = CallBannerOverlay(root)
        self.register_window: Optional[TileRegisterWindow] = None
        self.region_window: Optional[RegionSelectorWindow] = None
        self.slots: list[HandSlot] = []
        self._reading_notes: list[str] = []
        self._scan_started_at: Optional[float] = None
        self._capture_done_at: Optional[float] = None
        self._last_calc_sec = 0.0
        self._register_was_shown = False
        self._region_was_shown = False
        self._tile_choices = [EXCLUDE_LABEL] + [tile.label for tile in ALL_TILES]
        self._slot_columns = 7
        self._slot_width_px: Optional[int] = None

        self.profile_store = GameProfileStore(
            BASE_DIR / "data",
            default_templates_dir=TEMPLATES_DIR,
            default_region_path=SCAN_REGION_PATH,
        )
        self.current_profile: GameProfile = self.profile_store.get_current()
        self.templates_dir: Path = self.current_profile.templates_dir
        self.scan_region_path: Path = self.current_profile.scan_region_path

        self.mode_var = tk.StringVar(value=MODE_HYBRID)
        self.auto_scan_var = tk.BooleanVar(value=False)
        self.auto_register_var = tk.BooleanVar(value=False)
        self.game_var = tk.StringVar(value=self.current_profile.name)
        self._target_yaku_by_label = {label: code for code, label in TARGET_YAKU_CHOICES}
        self.target_yaku_var = tk.StringVar(value=TARGET_YAKU_CHOICES[0][1])
        self.call_assist_var = tk.BooleanVar(value=True)
        self.scan_region: Optional[tuple[int, int, int, int]] = load_scan_region(self.scan_region_path)
        self.model_path: Optional[Path] = resolve_model_path(BASE_DIR, DEFAULT_MODEL_NAME)

        self._is_reading = False
        self._reset_pending = False  # 読み取り中にリセットが押されたら、終わったあとに読み直す
        self._auto_job_id: Optional[str] = None
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._last_overlay_rect: Optional[tuple[int, int, int, int]] = None
        self._last_blue_rects: list[tuple[int, int, int, int]] = []
        self._last_screen_offset: tuple[int, int] = (0, 0)
        self._last_call_analysis: Optional[CallAnalysis] = None
        self._last_call_codes: list[str] = []
        self._last_call_rects: list[Optional[tuple[int, int, int, int]]] = []
        self._last_call_buttons: CallButtonsDetected = CallButtonsDetected()
        self._last_discard_analysis: Optional[DiscardAnalysis] = None
        self._last_discard_codes: list[str] = []
        self._last_discard_rects: list[Optional[tuple[int, int, int, int]]] = []

        self._build_ui()
        self._update_status_line()
        self._on_mode_changed(silent_if_has_result=True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        # 上部固定：注意書き＋「今切るべき牌」（小さい画面でも必ず見える位置）
        warning = tk.Label(
            self.root,
            text="※ オフライン・CPU対戦の練習専用です。オンライン対人戦では使わないでください。",
            fg="#c01c28",
            anchor="w",
            padx=10,
            pady=4,
            font=("Meiryo UI", 9),
        )
        warning.pack(fill="x")

        headline_frame = tk.LabelFrame(self.root, text="今のおすすめ", padx=10, pady=6)
        headline_frame.pack(fill="x", padx=10, pady=(0, 6))

        self._headline_slot = tk.Frame(headline_frame)
        self._headline_slot.pack(fill="x")

        self.headline_text = tk.StringVar(value="まだ読み取っていません")
        self.headline_label = tk.Label(
            self._headline_slot,
            textvariable=self.headline_text,
            fg="#1f2328",
            font=("Meiryo UI", 14, "bold"),
            anchor="w",
            justify="left",
        )
        self.headline_label.pack(fill="x")

        self._headline_multi_frame = tk.Frame(self._headline_slot)
        self._headline_seg_labels: list[tk.Label] = []

        self.summary_text = tk.StringVar(value="")
        self.summary_label = tk.Label(
            headline_frame,
            textvariable=self.summary_text,
            fg="#333333",
            font=("Meiryo UI", 9),
            anchor="w",
            justify="left",
            wraplength=700,
        )
        self.summary_label.pack(fill="x", pady=(2, 0))

        # 下部：縦スクロール対応エリア（小さい画面でも中身が切れない）
        scroll_outer = tk.Frame(self.root)
        scroll_outer.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        self._scroll_canvas = tk.Canvas(scroll_outer, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(scroll_outer, orient="vertical", command=self._scroll_canvas.yview)
        self._scroll_canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self._scroll_canvas.pack(side="left", fill="both", expand=True)

        self._content = tk.Frame(self._scroll_canvas)
        self._content_win_id = self._scroll_canvas.create_window((0, 0), window=self._content, anchor="nw")

        self._content.bind("<Configure>", self._on_content_configure)
        self._scroll_canvas.bind("<Configure>", self._on_canvas_configure)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)
        self.root.bind_class("TCombobox", "<MouseWheel>", self._on_combobox_mousewheel)

        # ゲームごとの切りかえ（牌画像・鳴きボタン・読み取り範囲をゲーム別に保存）
        game_frame = tk.Frame(self._content, pady=2)
        game_frame.pack(fill="x", pady=(0, 4))

        tk.Label(game_frame, text="ゲーム：", font=("Meiryo UI", 9)).pack(side="left")
        self.game_combo = ttk.Combobox(
            game_frame,
            textvariable=self.game_var,
            state="readonly",
            width=20,
        )
        self.game_combo.pack(side="left", padx=(0, 6))
        self.game_combo.bind("<<ComboboxSelected>>", self._on_game_selected)

        tk.Button(
            game_frame,
            text="追加",
            command=self._add_game_profile,
            padx=8,
            pady=2,
        ).pack(side="left", padx=(0, 4))

        tk.Button(
            game_frame,
            text="名前変更",
            command=self._rename_game_profile,
            padx=8,
            pady=2,
        ).pack(side="left", padx=(0, 4))

        tk.Button(
            game_frame,
            text="削除",
            command=self._delete_game_profile,
            padx=8,
            pady=2,
        ).pack(side="left")
        self._refresh_game_combo()

        # 狙う役の指定（おまかせ／特定役）
        yaku_frame = tk.Frame(self._content, pady=2)
        yaku_frame.pack(fill="x", pady=(0, 4))

        tk.Label(yaku_frame, text="狙う役：", font=("Meiryo UI", 9)).pack(side="left")
        self.target_yaku_combo = ttk.Combobox(
            yaku_frame,
            textvariable=self.target_yaku_var,
            values=[label for _code, label in TARGET_YAKU_CHOICES],
            state="readonly",
            width=31,
        )
        self.target_yaku_combo.pack(side="left")
        self.target_yaku_combo.bind("<<ComboboxSelected>>", self._on_target_yaku_changed)

        self.call_assist_check = tk.Checkbutton(
            yaku_frame,
            text="鳴きの補助（ポン・チー・カン）",
            variable=self.call_assist_var,
            command=self._on_toggle_call_assist,
        )
        self.call_assist_check.pack(side="left", padx=(8, 0))

        # 読み取り方切りかえ＋自動読み込み
        mode_frame = tk.LabelFrame(self._content, text="読み取り方", padx=8, pady=5)
        mode_frame.pack(fill="x", pady=(0, 6))

        mode_row = tk.Frame(mode_frame)
        mode_row.pack(fill="x")

        tk.Radiobutton(
            mode_row,
            text="ハイブリッド（AI＋登録画像）",
            variable=self.mode_var,
            value=MODE_HYBRID,
            command=self._on_mode_changed,
        ).pack(side="left", padx=(0, 10))

        tk.Radiobutton(
            mode_row,
            text="AIで読む（登録なし）",
            variable=self.mode_var,
            value=MODE_AI,
            command=self._on_mode_changed,
        ).pack(side="left", padx=(0, 10))

        tk.Radiobutton(
            mode_row,
            text="登録した画像で読む",
            variable=self.mode_var,
            value=MODE_TEMPLATE,
            command=self._on_mode_changed,
        ).pack(side="left")

        auto_row = tk.Frame(mode_frame)
        auto_row.pack(fill="x", pady=(2, 0))

        self.auto_check = tk.Checkbutton(
            auto_row,
            text="自動で読み込む（約0.5秒ごと）",
            variable=self.auto_scan_var,
            command=self._on_toggle_auto_scan,
        )
        self.auto_check.pack(side="left", padx=(0, 12))

        self.auto_register_check = tk.Checkbutton(
            auto_row,
            text="未登録の牌を自動登録（AI・ハイブリッド時／上書きなし）",
            variable=self.auto_register_var,
            command=self._on_toggle_auto_register,
        )
        self.auto_register_check.pack(side="left")

        self.status_info_label = tk.Label(self._content, text="", anchor="w", fg="#4a4a4a", font=("Meiryo UI", 9))
        self.status_info_label.pack(fill="x", pady=(0, 4))

        # 操作ボタン行
        btn_row = tk.Frame(self._content, pady=2)
        btn_row.pack(fill="x", pady=(0, 0))

        self.scan_btn = tk.Button(
            btn_row,
            text="画面を読み取って計算する",
            command=self._start_scan_and_calculate,
            padx=8,
            pady=5,
        )
        self.scan_btn.pack(side="left", padx=(0, 6), pady=2)

        tk.Button(
            btn_row,
            text="枠・案内を消す",
            command=self._hide_overlay,
            padx=8,
            pady=5,
        ).pack(side="left", padx=(0, 6), pady=2)

        self.reset_btn = tk.Button(
            btn_row,
            text="リセット（再起動）",
            command=self._reset_and_rescan,
            padx=8,
            pady=5,
        )
        self.reset_btn.pack(side="left", padx=(0, 6), pady=2)

        # 小さい画面でも右端のボタンが切れないよう、設定のボタンは2行目に並べる
        btn_row2 = tk.Frame(self._content, pady=0)
        btn_row2.pack(fill="x", pady=(0, 6))

        tk.Button(
            btn_row2,
            text="読み取り範囲を設定",
            command=self._open_region_window,
            padx=8,
            pady=5,
        ).pack(side="left", padx=(0, 6), pady=2)

        tk.Button(
            btn_row2,
            text="牌の画像を登録する",
            command=self._open_register_window,
            padx=8,
            pady=5,
        ).pack(side="left", pady=2)

        # 手動修正エリア
        hand_frame = tk.LabelFrame(
            self._content,
            text="読み取った手牌（間違っていたら一覧から直せます）",
            padx=6,
            pady=6,
        )
        hand_frame.pack(fill="x", pady=(0, 6))

        self.slots_container = tk.Frame(hand_frame)
        self.slots_container.pack(fill="x")
        self._render_slots()

        hand_btn_row = tk.Frame(hand_frame, pady=4)
        hand_btn_row.pack(fill="x")

        tk.Button(
            hand_btn_row,
            text="牌を1枚追加する",
            command=self._add_empty_slot,
            padx=8,
            pady=3,
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            hand_btn_row,
            text="直した手牌で再計算する",
            command=self._recalculate_from_slots,
            padx=8,
            pady=3,
        ).pack(side="left")

        # 詳細エリア（その他の候補・お知らせ）
        result_frame = tk.LabelFrame(self._content, text="計算結果の詳細（ほかの候補・お知らせ）", padx=8, pady=6)
        result_frame.pack(fill="both", expand=True, pady=(0, 4))

        self.detail_text = tk.StringVar(value="")
        self.detail_label = tk.Label(
            result_frame,
            textvariable=self.detail_text,
            justify="left",
            anchor="nw",
            wraplength=700,
            font=("Meiryo UI", 9),
        )
        self.detail_label.pack(fill="x")

    def _on_content_configure(self, _event: tk.Event) -> None:
        self._scroll_canvas.configure(scrollregion=self._scroll_canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        width = max(1, event.width)
        self._scroll_canvas.itemconfigure(self._content_win_id, width=width)
        wrap = max(280, width - 36)
        self.summary_label.config(wraplength=wrap)
        self.detail_label.config(wraplength=wrap)

        # 画面の幅に合わせて、手牌の一覧を何列で並べるか決め直す（右端が切れないように）
        columns = self._columns_for_width(width)
        if columns != self._slot_columns:
            self._slot_columns = columns
            self._render_slots()

    def _columns_for_width(self, width: int) -> int:
        if self._slot_width_px is None:
            probe = ttk.Combobox(self.slots_container, width=12)
            self._slot_width_px = probe.winfo_reqwidth() + 4
            probe.destroy()
        available = width - 40  # 枠線・余白・スクロールバーの分
        return max(2, min(7, available // max(1, self._slot_width_px)))

    def _on_combobox_mousewheel(self, event: tk.Event) -> str:
        """ドロップダウン上でホイールを回しても勝手に値が変わらないようにする。"""
        try:
            if event.widget.winfo_toplevel() is self.root:
                delta = int(-1 * (event.delta / 120)) if event.delta else 0
                if delta != 0:
                    self._scroll_canvas.yview_scroll(delta, "units")
        except tk.TclError:
            pass
        return "break"

    def _on_mousewheel(self, event: tk.Event) -> None:
        # 子ウィンドウやドロップダウン以外のときだけメイン画面をスクロールする
        try:
            widget = self.root.winfo_containing(event.x_root, event.y_root)
            if widget is None:
                return
            if widget.winfo_toplevel() is not self.root:
                return
            if isinstance(widget, ttk.Combobox):
                return
            delta = int(-1 * (event.delta / 120)) if event.delta else 0
            if delta != 0:
                self._scroll_canvas.yview_scroll(delta, "units")
        except tk.TclError:
            pass

    def _hide_overlay(self) -> None:
        self._last_overlay_rect = None
        self._last_blue_rects = []
        self.overlay.hide()
        self.call_overlay.hide()
        self.call_banner.hide()

    def _reset_and_rescan(self, rescan: bool = True) -> None:
        """位置やキャッシュを初期化して、最初から画面を読み直す。"""
        self._cancel_auto_scan()
        self._hide_overlay()
        clear_ai_caches()
        clear_template_caches()
        self._last_frame_bgr = None
        self._last_call_analysis = None
        self._last_call_codes = []
        self._last_call_rects = []
        self._last_call_buttons = CallButtonsDetected()
        self._last_discard_analysis = None
        self._last_discard_codes = []
        self._last_discard_rects = []
        self.slots = []
        self._reading_notes = []
        self._render_slots()
        self._update_status_line()
        self.detail_text.set("")

        if rescan and self._is_reading:
            # 読み取り中に押されたときは、今の読み取りの結果を捨てて、終わりしだい読み直す
            self._reset_pending = True
            self._set_headline("リセットして読み直しています…", fg="#1a5fb4")
            self.summary_text.set("位置やキャッシュを初期化して画面全体から読み直します。")
            return

        if rescan and not self._is_reading and self._check_ready_for_scan(show_dialog=False):
            self._set_headline("リセットして読み直しています…", fg="#1a5fb4")
            self.summary_text.set("位置やキャッシュを初期化して画面全体から読み直します。")
            self._start_scan_and_calculate()
        else:
            self._on_mode_changed(silent_if_has_result=False)
            if self.auto_scan_var.get():
                self._schedule_auto_scan(delay_ms=300)

    def _current_target_yaku(self) -> str:
        return self._target_yaku_by_label.get(self.target_yaku_var.get(), TARGET_YAKU_AUTO)

    def _on_target_yaku_changed(self, _event: Optional[tk.Event] = None) -> None:
        if self.slots:
            self._recalculate_from_slots(keep_notes=True, buttons=self._last_call_buttons)

    def _on_toggle_call_assist(self) -> None:
        if self.slots:
            self._recalculate_from_slots(keep_notes=True, buttons=self._last_call_buttons)
        elif not self.call_assist_var.get():
            self._hide_overlay()

    def _set_headline(
        self,
        text: str,
        fg: str = "#1f2328",
        segments: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        """メイン見出しを更新する（複数色指定時は色分けラベルで並べる）。"""
        self.headline_text.set(text)
        self.headline_label.config(fg=fg)
        for seg_label in self._headline_seg_labels:
            seg_label.destroy()
        self._headline_seg_labels.clear()

        if segments and len(segments) > 1:
            if self.headline_label.winfo_manager():
                self.headline_label.pack_forget()
            for seg_text, seg_fg in segments:
                lbl = tk.Label(
                    self._headline_multi_frame,
                    text=seg_text,
                    fg=seg_fg,
                    font=("Meiryo UI", 14, "bold"),
                    anchor="w",
                    justify="left",
                )
                lbl.pack(side="left")
                self._headline_seg_labels.append(lbl)
            if not self._headline_multi_frame.winfo_manager():
                self._headline_multi_frame.pack(fill="x")
        else:
            if self._headline_multi_frame.winfo_manager():
                self._headline_multi_frame.pack_forget()
            if not self.headline_label.winfo_manager():
                self.headline_label.pack(fill="x")

    def _show_call_assist_disabled(self, count: int) -> None:
        self._last_call_analysis = None
        self._last_call_codes = []
        self._last_call_rects = []
        self._last_call_buttons = CallButtonsDetected()
        self._last_discard_analysis = None
        self._last_discard_codes = []
        self._last_discard_rects = []
        self._set_headline("鳴きの補助はOFFです（ツモ待ち）", fg="#1f2328")
        self.summary_text.set(
            f"今の手牌は {count} 枚です。牌を1枚引いて {count + 1} 枚になると切る牌を計算します。\n"
            "（ポン・チー・カンの案内を出したいときは「鳴きの補助」にチェックを入れてください）"
        )
        self.detail_text.set("\n".join(self._reading_notes))

    def _refresh_game_combo(self) -> None:
        profiles = self.profile_store.list_profiles()
        self.game_combo.configure(values=[p.name for p in profiles])
        self.game_var.set(self.current_profile.name)

    def _close_sub_windows(self) -> None:
        for attr in ("register_window", "region_window"):
            win = getattr(self, attr, None)
            if win is not None:
                try:
                    if win.winfo_exists():
                        win.destroy()
                except tk.TclError:
                    pass
                setattr(self, attr, None)

    def _apply_profile(self, profile: GameProfile) -> None:
        self._hide_overlay()
        self._close_sub_windows()
        self.current_profile = profile
        self.templates_dir = profile.templates_dir
        self.scan_region_path = profile.scan_region_path
        self.scan_region = load_scan_region(self.scan_region_path)
        self._last_frame_bgr = None
        clear_ai_band_hint()
        self._last_call_analysis = None
        self._last_call_codes = []
        self._last_call_rects = []
        self._last_call_buttons = CallButtonsDetected()
        self._last_discard_analysis = None
        self._last_discard_codes = []
        self._last_discard_rects = []
        self._refresh_game_combo()
        self._update_status_line()
        self._on_mode_changed(silent_if_has_result=True)

    def _on_game_selected(self, _event: Optional[tk.Event] = None) -> None:
        idx = self.game_combo.current()
        profiles = self.profile_store.list_profiles()
        if not (0 <= idx < len(profiles)):
            return
        selected = profiles[idx]
        if selected.id == self.current_profile.id:
            return
        try:
            switched = self.profile_store.select_profile(selected.id)
        except Exception as exc:
            messagebox.showerror("切り替えエラー", f"ゲームの切り替えに失敗しました：\n{exc}", parent=self.root)
            self._refresh_game_combo()
            return
        self._apply_profile(switched)

    def _add_game_profile(self) -> None:
        name = simpledialog.askstring(
            "ゲームを追加する",
            "追加する練習用ゲームの名前を入力してください：",
            parent=self.root,
        )
        if name is None:
            return
        try:
            profile = self.profile_store.add_profile(name)
        except ValueError as exc:
            messagebox.showwarning("追加できません", str(exc), parent=self.root)
            return
        except OSError as exc:
            messagebox.showerror("保存エラー", f"ゲームの保存に失敗しました：\n{exc}", parent=self.root)
            return
        self._apply_profile(profile)

    def _rename_game_profile(self) -> None:
        name = simpledialog.askstring(
            "ゲーム名を変更する",
            "新しいゲーム名を入力してください：",
            initialvalue=self.current_profile.name,
            parent=self.root,
        )
        if name is None:
            return
        try:
            updated = self.profile_store.rename_profile(self.current_profile.id, name)
        except ValueError as exc:
            messagebox.showwarning("変更できません", str(exc), parent=self.root)
            return
        except OSError as exc:
            messagebox.showerror("保存エラー", f"名前の保存に失敗しました：\n{exc}", parent=self.root)
            return

        self.current_profile = updated
        self._refresh_game_combo()
        if self.register_window is not None:
            try:
                if self.register_window.winfo_exists():
                    self.register_window.title(f"牌の画像を登録する（{updated.name}）")
            except tk.TclError:
                pass
        if self.region_window is not None:
            try:
                if self.region_window.winfo_exists():
                    self.region_window.title(f"読み取り範囲を設定する（{updated.name}）")
            except tk.TclError:
                pass

    def _delete_game_profile(self) -> None:
        if self.current_profile.id == DEFAULT_PROFILE_ID:
            messagebox.showinfo(
                "削除できません",
                f"「{self.current_profile.name}」（最初の枠）は消せません。\n追加したゲームだけ削除できます。",
                parent=self.root,
            )
            return
        ok = messagebox.askyesno(
            "ゲームを削除する確認",
            f"「{self.current_profile.name}」の登録画像・鳴きボタン・読み取り範囲をすべて消しますか？",
            parent=self.root,
        )
        if not ok:
            return
        try:
            fallback = self.profile_store.delete_profile(self.current_profile.id)
        except (ValueError, OSError) as exc:
            messagebox.showerror("削除エラー", f"ゲームの削除に失敗しました：\n{exc}", parent=self.root)
            return
        self._apply_profile(fallback)

    def _has_tile_templates(self) -> bool:
        return self.templates_dir.exists() and any(
            (self.templates_dir / f"{tile.code}.png").is_file() for tile in ALL_TILES
        )

    def _update_status_line(self) -> None:
        count = 0
        btn_count = 0
        if self.templates_dir.exists():
            count = sum(1 for tile in ALL_TILES if (self.templates_dir / f"{tile.code}.png").exists())
            btn_count = sum(1 for code, _label in CALL_BUTTON_ITEMS if (self.templates_dir / f"{code}.png").exists())
        if self.scan_region is None:
            region_txt = "画面全体"
        else:
            _x, _y, w, h = self.scan_region
            region_txt = f"指定範囲（{w}×{h}px）"
        model_txt = "あり" if self.model_path is not None else "見つかりません"
        self.status_info_label.config(
            text=(
                f"AIモデル：{model_txt} ／ 登録牌：{count}/{len(ALL_TILES)} ／ "
                f"鳴きボタン：{btn_count}/{len(CALL_BUTTON_ITEMS)} ／ 範囲：{region_txt}"
            )
        )

    def _on_mode_changed(self, silent_if_has_result: bool = False) -> None:
        if silent_if_has_result and self.slots:
            return
        mode = self.mode_var.get()
        if mode == MODE_HYBRID:
            if self.model_path is None:
                self._set_headline("AIモデルが見つかりません", fg="#c01c28")
                self.summary_text.set("models フォルダに ONNX モデルを置くか、「登録した画像で読む」を選んでください。")
            else:
                self._set_headline("ハイブリッド（AI＋登録画像）を選んでいます", fg="#1f2328")
                self.summary_text.set(
                    "AIで素早く場所を見つけ、登録した画像がある牌は正確に判定します。"
                    "（登録0枚でもそのまま動きます）"
                )
        elif mode == MODE_AI:
            if self.model_path is None:
                self._set_headline("AIモデルが見つかりません", fg="#c01c28")
                self.summary_text.set("models フォルダに ONNX モデルを置くか、「登録した画像で読む」を選んでください。")
            else:
                self._set_headline("AIで読む（登録なし）を選んでいます", fg="#1f2328")
                self.summary_text.set(
                    "練習用ゲーム画面を開いて「画面を読み取って計算する」を押してください。"
                    "（手牌の範囲を設定すると精度が上がります）"
                )
        else:
            has_templates = self._has_tile_templates()
            self._set_headline("登録した画像で読むを選んでいます", fg="#1f2328")
            if has_templates:
                self.summary_text.set("練習用ゲーム画面を開いて「画面を読み取って計算する」を押してください。")
            else:
                self.summary_text.set("まだ牌の画像が登録されていません。「牌の画像を登録する」から登録してください。")

    def _on_toggle_auto_register(self) -> None:
        if self.auto_register_var.get() and self.mode_var.get() not in (MODE_HYBRID, MODE_AI):
            messagebox.showinfo(
                "お知らせ",
                "自動登録は「ハイブリッド（AI＋登録画像）」または「AIで読む（登録なし）」を選んでいるときに動きます。\n"
                "未登録の牌だけ自動で保存し、登録済みの牌は上書きしません。",
                parent=self.root,
            )

    def _on_toggle_auto_scan(self) -> None:
        if self.auto_scan_var.get():
            if not self._check_ready_for_scan(show_dialog=True):
                self.auto_scan_var.set(False)
                return
            self._last_frame_bgr = None
            self._schedule_auto_scan(delay_ms=300)
        else:
            self._cancel_auto_scan()

    def _schedule_auto_scan(self, delay_ms: int = AUTO_SCAN_INTERVAL_MS) -> None:
        self._cancel_auto_scan()
        if self.auto_scan_var.get() and self.root.winfo_exists():
            self._auto_job_id = self.root.after(delay_ms, self._auto_scan_tick)

    def _cancel_auto_scan(self) -> None:
        if self._auto_job_id is not None:
            try:
                self.root.after_cancel(self._auto_job_id)
            except tk.TclError:
                pass
            self._auto_job_id = None

    def _next_auto_interval_ms(self) -> int:
        if (
            self._last_call_analysis is not None
            or self._last_discard_analysis is not None
        ) and has_registered_call_buttons(self.templates_dir):
            return CALL_BUTTON_CHECK_INTERVAL_MS
        return AUTO_SCAN_INTERVAL_MS

    def _auto_scan_tick(self) -> None:
        self._auto_job_id = None
        if not self.auto_scan_var.get() or not self.root.winfo_exists():
            return
        # サブ画面を開いている間や読み取り実行中は休止して干渉しない
        if self._is_reading or self._sub_window_shown(self.register_window) or self._sub_window_shown(self.region_window):
            self._schedule_auto_scan(self._next_auto_interval_ms())
            return
        if not self._check_ready_for_scan(show_dialog=False):
            self.auto_scan_var.set(False)
            return

        try:
            peek = capture_primary_screen()
        except Exception:
            self._schedule_auto_scan(self._next_auto_interval_ms())
            return

        if self._last_frame_bgr is not None:
            diff = _compute_region_diff(
                self._last_frame_bgr,
                peek.image_bgr,
                self.scan_region,
                self._last_overlay_rect,
                peek.offset_x,
                peek.offset_y,
                extra_mask_rects=self._last_blue_rects,
            )
            if diff < FRAME_CHANGE_RATIO_THRESHOLD:
                # 手牌に変化がない間も、鳴き・リーチ・ロンボタンの出現／消滅だけはすぐ反映する
                if (
                    self._last_call_analysis is not None
                    or self._last_discard_analysis is not None
                ) and has_registered_call_buttons(self.templates_dir):
                    buttons = detect_call_buttons(peek, self.templates_dir)
                    if buttons != self._last_call_buttons:
                        self._last_call_buttons = buttons
                        if self._last_call_analysis is not None:
                            self._update_call_banner(
                                self._last_call_analysis,
                                self._last_call_codes,
                                self._last_call_rects,
                                buttons,
                            )
                        elif self._last_discard_analysis is not None:
                            self._update_discard_overlays(
                                self._last_discard_analysis,
                                self._last_discard_codes,
                                self._last_discard_rects,
                                buttons,
                            )
                self._schedule_auto_scan(self._next_auto_interval_ms())
                return

        # 画面に変化があったときだけ、重ね表示を一瞬消してクリーンに撮り直して読み取る
        self._scan_started_at = time.perf_counter()
        had_overlay = (
            self._last_overlay_rect is not None
            or self.call_overlay.is_visible()
            or self.call_banner.is_visible()
        )
        if had_overlay:
            self.overlay.hide()
            self.call_overlay.hide()
            self.call_banner.hide()
            self.root.after(60, self._run_auto_capture_and_read)
        else:
            self._capture_done_at = time.perf_counter()
            self._start_background_reading(peek)

    def _run_auto_capture_and_read(self) -> None:
        if not self.auto_scan_var.get() or not self.root.winfo_exists():
            return
        try:
            captured = capture_primary_screen()
        except Exception:
            self._schedule_auto_scan()
            return
        self._capture_done_at = time.perf_counter()
        self._start_background_reading(captured)

    def _check_ready_for_scan(self, show_dialog: bool) -> bool:
        if self.mode_var.get() in (MODE_HYBRID, MODE_AI):
            self.model_path = resolve_model_path(BASE_DIR, DEFAULT_MODEL_NAME)
            if self.model_path is None:
                if show_dialog:
                    messagebox.showwarning(
                        "AIモデルが見つかりません",
                        f"models\\{DEFAULT_MODEL_NAME} が見つかりませんでした。\n"
                        "モデルを置くか、「登録した画像で読む」に切り替えてください。",
                        parent=self.root,
                    )
                return False
            return True

        has_templates = self._has_tile_templates()
        if not has_templates:
            if show_dialog:
                messagebox.showwarning(
                    "牌の画像がまだありません",
                    "「登録した画像で読む」を使うには、先に「牌の画像を登録する」から牌の画像を登録してください。",
                    parent=self.root,
                )
            return False
        return True

    def _open_register_window(self) -> None:
        self._hide_overlay()
        if self.register_window is not None and self.register_window.winfo_exists():
            self.register_window.lift()
            self.register_window.focus_force()
            return
        self.register_window = TileRegisterWindow(
            self.root,
            self.templates_dir,
            on_saved_callback=self._update_status_line,
            on_before_capture=self._hide_overlay,
            game_name=self.current_profile.name,
            model_path=self.model_path,
            scan_region=self.scan_region,
        )

    def _open_region_window(self) -> None:
        self._hide_overlay()
        if self.region_window is not None and self.region_window.winfo_exists():
            self.region_window.lift()
            self.region_window.focus_force()
            return
        self.region_window = RegionSelectorWindow(
            self.root,
            current_region=self.scan_region,
            on_region_changed=self._on_region_changed,
            on_before_capture=self._hide_overlay,
            game_name=self.current_profile.name,
        )

    def _on_region_changed(self, region: Optional[tuple[int, int, int, int]]) -> None:
        self.scan_region = region
        self._last_frame_bgr = None
        clear_ai_band_hint()
        if self.register_window is not None:
            try:
                if self.register_window.winfo_exists():
                    self.register_window.scan_region = region
            except tk.TclError:
                pass
        try:
            save_scan_region(self.scan_region_path, region)
        except OSError as exc:
            messagebox.showerror("保存エラー", f"読み取り範囲の保存に失敗しました：\n{exc}", parent=self.root)
        self._update_status_line()

    def _start_scan_and_calculate(self) -> None:
        if self._is_reading:
            return
        if not self._check_ready_for_scan(show_dialog=True):
            return

        # 自分の画面・サブ画面・前の赤い枠が写り込まないように一時的に隠す
        self._scan_started_at = time.perf_counter()
        self.scan_btn.config(state="disabled")
        self._hide_overlay()
        self._register_was_shown = self._sub_window_shown(self.register_window)
        self._region_was_shown = self._sub_window_shown(self.region_window)
        if self._register_was_shown and self.register_window is not None:
            self.register_window.withdraw()
        if self._region_was_shown and self.region_window is not None:
            self.region_window.withdraw()
        self.root.withdraw()
        self.root.after(180, self._do_scan_and_calculate)

    @staticmethod
    def _sub_window_shown(win: Optional[tk.Toplevel]) -> bool:
        try:
            return win is not None and bool(win.winfo_exists()) and win.state() != "withdrawn"
        except tk.TclError:
            return False

    def _do_scan_and_calculate(self) -> None:
        error_text: Optional[str] = None
        captured = None
        try:
            captured = capture_primary_screen()
            self._capture_done_at = time.perf_counter()
        except Exception as exc:
            error_text = f"画面の取り込みに失敗しました：{exc}"
        finally:
            if self.root.winfo_exists():
                self.root.deiconify()
                if self._register_was_shown and self.register_window is not None:
                    try:
                        self.register_window.deiconify()
                    except tk.TclError:
                        pass
                if self._region_was_shown and self.region_window is not None:
                    try:
                        self.region_window.deiconify()
                    except tk.TclError:
                        pass
                self.root.lift()
                self.root.focus_force()

        if not self.root.winfo_exists():
            return

        if error_text is not None or captured is None:
            self.scan_btn.config(state="normal")
            self._set_headline("画面の取り込みに失敗しました", fg="#c01c28")
            self.summary_text.set(error_text or "")
            return

        self._start_background_reading(captured, show_progress_text=True)

    def _start_background_reading(
        self,
        captured: CapturedScreen,
        show_progress_text: bool = False,
    ) -> None:
        self._is_reading = True
        self.scan_btn.config(state="disabled")
        self._last_frame_bgr = captured.image_bgr.copy()
        self._last_screen_offset = (captured.offset_x, captured.offset_y)

        mode = self.mode_var.get()
        model_path = self.model_path
        region = self.scan_region
        templates_dir = self.templates_dir

        if show_progress_text:
            self._set_headline("読み取り中…", fg="#1a5fb4")
            if mode == MODE_HYBRID:
                self.summary_text.set("ハイブリッド（AI＋登録画像）で牌を読み取っています…")
            elif mode == MODE_AI:
                self.summary_text.set("AIで牌を読み取っています…")
            else:
                self.summary_text.set("登録した画像で牌を読み取っています…")

        result_box: dict[str, object] = {
            "mode": mode,
            "templates_dir": templates_dir,
        }

        def work() -> None:
            result_box["t_read_start"] = time.perf_counter()
            try:
                if mode == MODE_HYBRID:
                    if model_path is None:
                        raise RuntimeError("AIモデルが見つかりません。")
                    result_box["reading"] = recognize_hand_hybrid(
                        captured,
                        model_path,
                        templates_dir,
                        search_region=region,
                        use_band_hint=True,
                    )
                elif mode == MODE_AI:
                    if model_path is None:
                        raise RuntimeError("AIモデルが見つかりません。")
                    result_box["reading"] = recognize_hand_ai(
                        captured,
                        model_path,
                        search_region=region,
                        use_band_hint=True,
                    )
                else:
                    result_box["reading"] = recognize_hand(
                        captured,
                        templates_dir,
                        search_region=region,
                        use_band_hint=True,
                    )
                result_box["t_read_end"] = time.perf_counter()
                if mode == MODE_HYBRID:
                    result_box["ai_sec"] = float(ai_last_timing.get("ai", 0.0))
                if has_registered_call_buttons(templates_dir):
                    result_box["buttons"] = detect_call_buttons(captured, templates_dir)
                else:
                    result_box["buttons"] = CallButtonsDetected()
                result_box["t_buttons_end"] = time.perf_counter()
            except Exception as exc:
                result_box["error"] = exc

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        self._wait_for_reading(worker, result_box)

    def _wait_for_reading(self, worker: threading.Thread, result_box: dict[str, object]) -> None:
        if not self.root.winfo_exists():
            return
        if worker.is_alive():
            self.root.after(20, self._wait_for_reading, worker, result_box)
            return

        self._is_reading = False
        self.scan_btn.config(state="normal")
        if self._reset_pending:
            # リセット前に始まった読み取りの結果は使わない
            self._reset_pending = False
            self._reset_and_rescan(rescan=True)
            return
        if "error" in result_box:
            self._set_headline("画面の読み取りに失敗しました", fg="#c01c28")
            self.summary_text.set(str(result_box["error"]))
        else:
            reading = result_box.get("reading")
            buttons = result_box.get("buttons")
            if not isinstance(buttons, CallButtonsDetected):
                buttons = CallButtonsDetected()
            if isinstance(reading, HandReading):
                scan_mode = result_box.get("mode")
                scan_templates_dir = result_box.get("templates_dir")
                t_show_start = time.perf_counter()
                self._last_calc_sec = 0.0
                self._show_reading(
                    reading,
                    buttons=buttons,
                    scan_mode=scan_mode if isinstance(scan_mode, str) else None,
                    scan_templates_dir=scan_templates_dir if isinstance(scan_templates_dir, Path) else None,
                )
                try:
                    self.root.update_idletasks()
                except tk.TclError:
                    pass
                if reading.tiles:
                    self._append_timing_line(result_box, t_show_start, time.perf_counter())

        if self.auto_scan_var.get():
            self._schedule_auto_scan(self._next_auto_interval_ms())

    def _append_timing_line(self, result_box: dict[str, object], t_show_start: float, t_end: float) -> None:
        """読み取りから表示までにかかった時間と、その内訳を補足の最後に1行で出す。"""

        def num(key: str) -> Optional[float]:
            v = result_box.get(key)
            return float(v) if isinstance(v, (int, float)) else None

        read_start, read_end, btn_end = num("t_read_start"), num("t_read_end"), num("t_buttons_end")
        started = self._scan_started_at
        captured_at = self._capture_done_at
        if read_start is None or read_end is None or btn_end is None:
            return
        parts: list[str] = []
        if started is not None and captured_at is not None and captured_at - started >= 0.005:
            parts.append(f"隠して撮る {captured_at - started:.2f}")
        read_sec = read_end - read_start
        mode = result_box.get("mode")
        if mode == MODE_HYBRID:
            ai_sec = min(read_sec, num("ai_sec") or 0.0)
            parts.append(f"AI {ai_sec:.2f}")
            parts.append(f"登録画像 {read_sec - ai_sec:.2f}")
        elif mode == MODE_AI:
            parts.append(f"AI {read_sec:.2f}")
        else:
            parts.append(f"登録画像 {read_sec:.2f}")
        if btn_end - read_end >= 0.005:
            parts.append(f"ボタン {btn_end - read_end:.2f}")
        calc = min(self._last_calc_sec, t_end - t_show_start)
        parts.append(f"計算 {calc:.2f}")
        parts.append(f"表示 {max(0.0, t_end - t_show_start - calc) + max(0.0, t_show_start - btn_end):.2f}")
        begin = started if (started is not None and captured_at is not None and captured_at >= started) else read_start
        line = f"※読み取りから表示まで {t_end - begin:.2f}秒（{'・'.join(parts)}）"
        current = self.detail_text.get()
        self.detail_text.set(f"{current}\n{line}" if current else line)

    def _refresh_register_window_if_open(self) -> None:
        if self.register_window is not None:
            try:
                if self.register_window.winfo_exists():
                    self.register_window.refresh_from_disk()
            except tk.TclError:
                pass

    def _show_reading(
        self,
        reading: HandReading,
        buttons: Optional[CallButtonsDetected] = None,
        scan_mode: Optional[str] = None,
        scan_templates_dir: Optional[Path] = None,
    ) -> None:
        detected = reading.tiles
        self._reading_notes = self._make_reading_notes(reading)
        self.slots = [
            HandSlot(
                var=tk.StringVar(value=code_to_label(tile.code)),
                rect=(tile.x, tile.y, tile.width, tile.height),
            )
            for tile in detected
        ]
        if (
            detected
            and self.auto_register_var.get()
            and scan_mode in (MODE_HYBRID, MODE_AI)
            and scan_templates_dir == self.templates_dir
            and self._last_frame_bgr is not None
        ):
            saved = auto_register_from_tiles(
                self._last_frame_bgr,
                detected,
                self.templates_dir,
                offset_x=self._last_screen_offset[0],
                offset_y=self._last_screen_offset[1],
            )
            if saved:
                self._update_status_line()
                self._refresh_register_window_if_open()
                names = "・".join(code_to_label(c).split("（")[0] for c in saved[:6])
                suffix = " ほか" if len(saved) > 6 else ""
                self._reading_notes.append(
                    f"※未登録の牌を自動登録しました（{len(saved)}種：{names}{suffix}）"
                )
        self._render_slots()

        if not detected:
            self._hide_overlay()
            self._last_call_analysis = None
            self._last_call_codes = []
            self._last_call_rects = []
            self._last_call_buttons = CallButtonsDetected()
            self._last_discard_analysis = None
            self._last_discard_codes = []
            self._last_discard_rects = []
            self._reading_notes = []
            self._set_headline("牌が見つかりませんでした", fg="#c01c28")
            if self.mode_var.get() in (MODE_HYBRID, MODE_AI):
                self.summary_text.set(
                    "・ゲームの画面がメインのモニターに映っているか\n"
                    "・「読み取り範囲を設定」で手牌だけを囲むとうまく読めることがあります"
                )
            else:
                self.summary_text.set(
                    "・ゲームの画面がメインのモニターに映っているか\n"
                    "・手牌の牌を登録してあるか\n"
                    "を確かめてください。"
                )
            self.detail_text.set("")
            return

        self._recalculate_from_slots(keep_notes=True, buttons=buttons)

    @staticmethod
    def _make_reading_notes(reading: HandReading) -> list[str]:
        notes: list[str] = []
        if reading.side_tiles:
            notes.append(
                f"※手牌の右に離れて並んだ牌が {reading.side_tiles} 枚あったので、"
                "鳴いた牌とみなして外しました。"
            )
        expected_side = 3 * ((14 - len(reading.tiles)) // 3)
        if len(reading.tiles) in (2, 4, 5, 7, 8, 10, 11) and reading.side_tiles < expected_side:
            notes.append(
                f"※手牌が {len(reading.tiles)} 枚でしたが、鳴いた牌が足りないようです。"
                "鳴いていないなら読みもれなので、「牌を1枚追加する」で足してください。"
            )
        if reading.other_tiles:
            notes.append(
                f"※手牌の列のほかに {reading.other_tiles} 枚（捨て牌など）が見つかりましたが、"
                "計算には入れていません。"
            )
        if reading.tiles and abs(reading.scale - 1.0) > 1e-6:
            notes.append(
                f"※牌を登録したときと画面の大きさが違うようです（約 {reading.scale:g} 倍）。"
                "読み違いが多いときは、今の大きさで牌を登録し直してください。"
            )
        return notes

    def _on_slot_manual_edit(self, slot: Optional[HandSlot] = None) -> None:
        """ユーザーが手で牌を直したときに、自動読み込みによる上書きを防ぐ。"""
        if slot is not None:
            slot.edited = True
        if self.auto_scan_var.get():
            self.auto_scan_var.set(False)
            self._cancel_auto_scan()
            if "※手で直したため、自動読み込みをOFFにしました。" not in self._reading_notes:
                self._reading_notes.append("※手で直したため、自動読み込みをOFFにしました。")

    def _render_slots(self) -> None:
        for child in self.slots_container.winfo_children():
            child.destroy()

        if not self.slots:
            tk.Label(
                self.slots_container,
                text="まだ牌を読み取っていません。",
                fg="#5e5c64",
            ).grid(row=0, column=0, sticky="w", pady=2)
            return

        columns = self._slot_columns
        for idx, slot in enumerate(self.slots):
            row = (idx // columns) * 2
            col = idx % columns
            suffix = "" if slot.rect is not None else "(手追加)"
            tk.Label(
                self.slots_container,
                text=f"{idx + 1}枚目{suffix}",
                anchor="w",
                font=("Meiryo UI", 8),
            ).grid(row=row, column=col, sticky="w", padx=2, pady=(2, 0))

            combo = ttk.Combobox(
                self.slots_container,
                textvariable=slot.var,
                values=self._tile_choices,
                state="readonly",
                width=12,
            )
            combo.bind("<<ComboboxSelected>>", lambda _e, s=slot: self._on_slot_manual_edit(s))
            combo.grid(row=row + 1, column=col, padx=2, pady=(0, 3))

    def _add_empty_slot(self) -> None:
        self._on_slot_manual_edit()
        self.slots.append(HandSlot(var=tk.StringVar(value=ALL_TILES[0].label), rect=None))
        self._render_slots()

    def _recalculate_from_slots(
        self,
        keep_notes: bool = False,
        buttons: Optional[CallButtonsDetected] = None,
    ) -> None:
        self._hide_overlay()
        if not keep_notes:
            self._reading_notes = []
            if self.auto_register_var.get() and self._last_frame_bgr is not None:
                verified_items: list[tuple[str, tuple[int, int, int, int]]] = []
                edited_slots: list[HandSlot] = []
                for slot in self.slots:
                    if not slot.edited:
                        continue
                    edited_slots.append(slot)
                    if slot.rect is None:
                        continue
                    label = slot.var.get()
                    if label == EXCLUDE_LABEL:
                        continue
                    tile = TILE_BY_LABEL.get(label)
                    if tile is None:
                        continue
                    verified_items.append((tile.code, slot.rect))
                if verified_items:
                    saved = auto_register_verified_slots(
                        self._last_frame_bgr,
                        verified_items,
                        self.templates_dir,
                        offset_x=self._last_screen_offset[0],
                        offset_y=self._last_screen_offset[1],
                    )
                    if saved:
                        self._update_status_line()
                        self._refresh_register_window_if_open()
                        names = "・".join(code_to_label(c).split("（")[0] for c in saved[:6])
                        suffix = " ほか" if len(saved) > 6 else ""
                        self._reading_notes.append(
                            f"※手で直した未登録の牌を自動登録しました（{len(saved)}種：{names}{suffix}）"
                        )
                for slot in edited_slots:
                    slot.edited = False

        active_codes: list[str] = []
        active_rects: list[Optional[tuple[int, int, int, int]]] = []
        for slot in self.slots:
            label = slot.var.get()
            if label == EXCLUDE_LABEL:
                continue
            tile = TILE_BY_LABEL.get(label)
            if tile is None:
                continue
            active_codes.append(tile.code)
            active_rects.append(slot.rect)

        target_yaku = self._current_target_yaku()
        t_calc = time.perf_counter()
        if len(active_codes) in CALL_HAND_COUNTS:
            if self.call_assist_var.get():
                call_analysis = analyze_calls(active_codes, target_yaku=target_yaku)
                self._last_calc_sec = time.perf_counter() - t_calc
                self._show_call_analysis(
                    call_analysis,
                    active_codes,
                    active_rects,
                    buttons=buttons if buttons is not None else CallButtonsDetected(),
                )
            else:
                # 鳴きの補助OFFでも、テンパイ中は待ち牌とロンの案内だけは出す
                call_analysis = analyze_calls(active_codes, target_yaku=target_yaku)
                self._last_calc_sec = time.perf_counter() - t_calc
                if call_analysis.error_message is None and call_analysis.current_shanten <= 0:
                    self._show_call_analysis(
                        dc_replace(call_analysis, pon_options=[], chi_options=[]),
                        active_codes,
                        active_rects,
                        buttons=buttons if buttons is not None else CallButtonsDetected(),
                    )
                else:
                    self._show_call_assist_disabled(len(active_codes))
            return

        self._last_call_analysis = None
        self._last_call_codes = []
        self._last_call_rects = []
        self._last_call_buttons = CallButtonsDetected()
        analysis = calculate_best_discard(active_codes, target_yaku=target_yaku)
        self._last_calc_sec = time.perf_counter() - t_calc
        self._show_analysis(analysis, active_rects, active_codes=active_codes, buttons=buttons)

    def _pick_banner_anchor(
        self,
        active_rects: list[Optional[tuple[int, int, int, int]]],
    ) -> tuple[int, int, bool, int, int]:
        """鳴き案内バナーを邪魔にならない位置（手牌／読み取り範囲の少し上）へ置くための基準座標。"""
        off_x, off_y = self._last_screen_offset
        if self.scan_region is not None:
            rx, ry, _rw, _rh = self.scan_region
            return (off_x + rx, off_y + ry, True, off_x, off_y)
        valid = [r for r in active_rects if r is not None]
        if valid:
            min_left = min(r[0] for r in valid)
            min_top = min(r[1] for r in valid)
            return (min_left, min_top, True, off_x, off_y)
        return (off_x + 16, off_y + 16, False, off_x, off_y)

    @staticmethod
    def _format_call_line(opt: CallOption) -> str:
        target = index_34_to_label(opt.target_index_34)
        discard = index_34_to_label(opt.discard_index_34)
        after_txt = "テンパイ！" if opt.shanten_after == 0 else f"あと{opt.shanten_after}枚でテンパイ"
        if opt.call_type == "pon":
            return f"  ・相手が【{target}】を出したらポン → そのあと {discard} を切る（{after_txt}）"
        return f"  ・左の人が【{target}】を出したらチー → そのあと {discard} を切る（{after_txt}）"

    @staticmethod
    def _pick_call_highlight_rects(
        analysis: CallAnalysis,
        active_codes: list[str],
        active_rects: list[Optional[tuple[int, int, int, int]]],
        buttons: CallButtonsDetected,
    ) -> list[tuple[tuple[int, int, int, int], str]]:
        """鳴きに使える手牌と枠色を返す（ポン=青／チー=緑）。"""
        if buttons.has_ron or analysis.current_shanten <= 0:
            return []
        if buttons.any_detected:
            pon_opts = analysis.pon_options[:3] if buttons.has_pon else []
            chi_opts = analysis.chi_options[:3] if buttons.has_chi else []
        else:
            pon_opts = analysis.pon_options[:3]
            chi_opts = analysis.chi_options[:3]
        if not pon_opts and not chi_opts:
            return []

        slots_by_index: dict[int, list[int]] = {}
        for slot_idx, (code, rect) in enumerate(zip(active_codes, active_rects)):
            if rect is None:
                continue
            tile = TILE_BY_LABEL.get(code_to_label(code))
            if tile is None:
                continue
            slots_by_index.setdefault(tile.index_34, []).append(slot_idx)

        slot_colors: dict[int, str] = {}
        # チー（緑）を先に塗り、同じ牌がポンにも重なる場合はポン（青）を優先する
        for opt in chi_opts:
            u1, u2 = opt.use_indices_34
            for u in (u1, u2):
                candidates = slots_by_index.get(u, [])
                if candidates:
                    slot_colors[candidates[0]] = CHI_BORDER_COLOR
        for opt in pon_opts:
            u1, _u2 = opt.use_indices_34
            for slot_idx in slots_by_index.get(u1, [])[:2]:
                slot_colors[slot_idx] = PON_BORDER_COLOR

        return [
            (active_rects[i], slot_colors[i])
            for i in sorted(slot_colors)
            if active_rects[i] is not None
        ]

    def _update_call_banner(
        self,
        analysis: CallAnalysis,
        active_codes: list[str],
        active_rects: list[Optional[tuple[int, int, int, int]]],
        buttons: CallButtonsDetected,
    ) -> None:
        anchor_x, anchor_y, place_above, min_x, min_y = self._pick_banner_anchor(active_rects)

        # 最優先：ロンボタン検知時は他の鳴き枠を消して大きく知らせる
        if buttons.has_ron:
            self._last_blue_rects = []
            self.call_overlay.hide()
            self.call_banner.show_message(
                title="ロンしよう！（上がり！）",
                subtitle="ロンボタンを押して上がりましょう！",
                accent_color="#e66100",
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                place_above=place_above,
                min_x=min_x,
                min_y=min_y,
                emphasized=True,
            )
            return

        # 鳴きの補助OFFのときは、ポン・チー・カンの枠・案内は出さない（テンパイの待ち・ロンの案内だけ出す）
        if not self.call_assist_var.get():
            if analysis.current_shanten > 0:
                self._last_blue_rects = []
                self.call_overlay.hide()
                self.call_banner.hide()
                return
            buttons = CallButtonsDetected()

        colored_rects = self._pick_call_highlight_rects(analysis, active_codes, active_rects, buttons)
        if colored_rects:
            self._last_blue_rects = [rect for rect, _c in colored_rects]
            self.call_overlay.show_colored_rects(colored_rects)
        else:
            self._last_blue_rects = []
            self.call_overlay.hide()

        pon = analysis.pon_options
        chi = analysis.chi_options

        # ゲームの「ポン」「チー」「カン」ボタンが見えているときは大きく強調して知らせる
        if buttons.any_detected:
            pon_ok = pon if buttons.has_pon else []
            chi_ok = chi if buttons.has_chi else []
            if analysis.current_shanten <= 0 or (not pon_ok and not chi_ok):
                if (
                    analysis.current_shanten > 0
                    and analysis.is_closed
                    and self._current_target_yaku() == TARGET_YAKU_RIICHI
                ):
                    title = "今はスルー（リーチ狙い中）"
                    sub = "リーチ狙いのためポン・チー・カンはしません"
                elif buttons.has_kan and not buttons.has_pon and not buttons.has_chi:
                    title = "カンはしない（スルー）"
                    sub = "相手からのカンは損になりやすいためスルーがおすすめ"
                else:
                    title = "今はスルー（鳴かない）"
                    sub = "テンパイ中（鳴かず待ち）" if analysis.current_shanten <= 0 else "今は鳴かずに進めるのがおすすめ"
                self.call_banner.show_message(
                    title=title,
                    subtitle=sub,
                    accent_color="#e01b24",
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    place_above=place_above,
                    min_x=min_x,
                    min_y=min_y,
                    emphasized=True,
                )
                return

            pon_names = "・".join(index_34_to_label(o.target_index_34).split("（")[0] for o in pon_ok[:3])
            chi_names = "・".join(index_34_to_label(o.target_index_34).split("（")[0] for o in chi_ok[:3])
            if pon_ok and chi_ok:
                title = f"ポン：{pon_names} ／ チー：{chi_names} OK！（それ以外はスルー）"
                accent = PON_BORDER_COLOR
                title_segments = [
                    (f"ポン：{pon_names}", BANNER_PON_TEXT),
                    (" ／ ", "#cccccc"),
                    (f"チー：{chi_names}", BANNER_CHI_TEXT),
                    (" OK！（それ以外はスルー）", "#ffffff"),
                ]
            elif pon_ok:
                title = f"{pon_names}ならポンOK！（それ以外はスルー）"
                accent = PON_BORDER_COLOR
                title_segments = [(title, BANNER_PON_TEXT)]
            else:
                title = f"{chi_names}ならチーOK！（それ以外はスルー）"
                accent = CHI_BORDER_COLOR
                title_segments = [(title, BANNER_CHI_TEXT)]

            first_opt = pon_ok[0] if pon_ok else chi_ok[0]
            first_target = index_34_to_label(first_opt.target_index_34).split("（")[0]
            first_discard = index_34_to_label(first_opt.discard_index_34).split("（")[0]
            first_after = "テンパイ！" if first_opt.shanten_after == 0 else f"あと{first_opt.shanten_after}枚でテンパイ"
            if first_opt.call_type == "pon":
                sub = f"相手が【{first_target}】を出したらポン → {first_discard}を切る（{first_after}）"
            else:
                sub = f"左の人が【{first_target}】を出したらチー → {first_discard}を切る（{first_after}）"
            self.call_banner.show_message(
                title=title,
                subtitle=sub,
                accent_color=accent,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                place_above=place_above,
                min_x=min_x,
                min_y=min_y,
                emphasized=True,
                title_segments=title_segments,
            )
            return

        # ボタン未検出時は控えめに表示
        if analysis.current_shanten <= 0:
            if analysis.winning_tiles:
                waits = "・".join(index_34_to_label(w).split("（")[0] for w in analysis.winning_tiles[:4])
                wait_suffix = " など" if len(analysis.winning_tiles) > 4 else ""
                banner_title = f"テンパイ中（{waits}{wait_suffix}が出たらロン！）"
            else:
                banner_title = "テンパイ中（鳴かず待ち）"
            self.call_banner.show_message(
                title=banner_title,
                subtitle="",
                accent_color="#26a269",
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                place_above=place_above,
                min_x=min_x,
                min_y=min_y,
                emphasized=False,
            )
            return

        if not pon and not chi:
            # 鳴きボタンが出ておらず、鳴いてよい牌もないときはゲーム画面を邪魔しないよう隠す
            self.call_banner.hide()
            return

        pon_names = "・".join(index_34_to_label(o.target_index_34).split("（")[0] for o in pon[:3])
        chi_names = "・".join(index_34_to_label(o.target_index_34).split("（")[0] for o in chi[:3])
        if pon and chi:
            title = f"ポン：{pon_names} ／ チー：{chi_names}"
            accent = PON_BORDER_COLOR
            title_segments = [
                (f"ポン：{pon_names}", BANNER_PON_TEXT),
                (" ／ ", "#cccccc"),
                (f"チー：{chi_names}", BANNER_CHI_TEXT),
            ]
        elif pon:
            title = f"ポンしてよい牌：{pon_names}"
            accent = PON_BORDER_COLOR
            title_segments = [(title, BANNER_PON_TEXT)]
        else:
            title = f"チーしてよい牌（左から）：{chi_names}"
            accent = CHI_BORDER_COLOR
            title_segments = [(title, BANNER_CHI_TEXT)]

        first_opt = pon[0] if pon else chi[0]
        first_target = index_34_to_label(first_opt.target_index_34).split("（")[0]
        first_discard = index_34_to_label(first_opt.discard_index_34).split("（")[0]
        first_after = "テンパイ！" if first_opt.shanten_after == 0 else f"あと{first_opt.shanten_after}枚でテンパイ"
        if first_opt.call_type == "pon":
            sub = f"相手が【{first_target}】を出したらポン → {first_discard}を切る（{first_after}）"
        else:
            sub = f"左の人が【{first_target}】を出したらチー → {first_discard}を切る（{first_after}）"
        self.call_banner.show_message(
            title=title,
            subtitle=sub,
            accent_color=accent,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            place_above=place_above,
            min_x=min_x,
            min_y=min_y,
            emphasized=False,
            title_segments=title_segments,
        )

    def _show_call_analysis(
        self,
        analysis: CallAnalysis,
        active_codes: list[str],
        active_rects: list[Optional[tuple[int, int, int, int]]],
        buttons: Optional[CallButtonsDetected] = None,
    ) -> None:
        if analysis.error_message is not None:
            self._last_call_analysis = None
            self._last_call_codes = []
            self._last_call_rects = []
            self._last_call_buttons = CallButtonsDetected()
            self._set_headline("手牌を直してから再計算してください", fg="#c01c28")
            self.summary_text.set(analysis.error_message)
            self.detail_text.set("\n".join(self._reading_notes))
            return

        btns = buttons if buttons is not None else CallButtonsDetected()
        self._last_call_analysis = analysis
        self._last_call_codes = list(active_codes)
        self._last_call_rects = list(active_rects)
        self._last_call_buttons = btns
        self._last_discard_analysis = None
        self._last_discard_codes = []
        self._last_discard_rects = []

        if analysis.current_shanten <= 0:
            self._set_headline("テンパイ中（鳴かずに上がり待ちがおすすめ）", fg="#26a269")
            summary_lines = [f"今の状態：{_format_shanten(analysis.current_shanten)}"]
            if analysis.winning_tiles:
                waits = "・".join(index_34_to_label(w).split("（")[0] for w in analysis.winning_tiles[:6])
                wait_suffix = " など" if len(analysis.winning_tiles) > 6 else ""
                summary_lines.append(f"待ち：{waits}{wait_suffix} → 相手から出たらロン！")
            else:
                summary_lines.append("鳴いていないならリーチも検討できます。牌を引いたら切る牌を計算します。")
            self.summary_text.set("\n".join(summary_lines))
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_call_banner(analysis, active_codes, active_rects, btns)
            return

        pon = analysis.pon_options
        chi = analysis.chi_options
        if not pon and not chi:
            target_yaku = self._current_target_yaku()
            if analysis.is_closed and target_yaku == TARGET_YAKU_RIICHI:
                self._set_headline("リーチ狙い中（鳴かずにツモ待ち）", fg="#1f2328")
                self.summary_text.set(
                    f"今の状態：{_format_shanten(analysis.current_shanten)}\n"
                    "リーチ狙いのため、ポン・チー・カンはせず牌を引いて進めます。"
                    "（読み取りもれは「牌を1枚追加する」で足せます）"
                )
            elif analysis.is_closed and target_yaku in (TARGET_YAKU_CHIITOI, TARGET_YAKU_KOKUSHI):
                self._set_headline("鳴かずにツモ待ち（指定役狙い中）", fg="#1f2328")
                self.summary_text.set(
                    f"今の状態：{_format_shanten(analysis.current_shanten)}\n"
                    "この役は鳴くと作れないため、牌を引いて進めます。"
                    "（読み取りもれは「牌を1枚追加する」で足せます）"
                )
            else:
                self._set_headline("今は鳴かないのがおすすめ", fg="#1f2328")
                self.summary_text.set(
                    f"今の状態：{_format_shanten(analysis.current_shanten)}\n"
                    "鳴くと役なしになりやすいため、牌を引いて（ツモして）進めるのがおすすめです。"
                    "（読み取りもれは「牌を1枚追加する」で足せます）"
                )
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_call_banner(analysis, active_codes, active_rects, btns)
            return

        pon_names = "・".join(index_34_to_label(o.target_index_34).split("（")[0] for o in pon[:3])
        chi_names = "・".join(index_34_to_label(o.target_index_34).split("（")[0] for o in chi[:3])
        if pon and chi:
            headline = f"ポン：{pon_names} ／ チー：{chi_names}"
            headline_fg = PON_BORDER_COLOR
            headline_segments = [
                (f"ポン：{pon_names}", PON_BORDER_COLOR),
                (" ／ ", "#555555"),
                (f"チー：{chi_names}", CHI_BORDER_COLOR),
            ]
        elif pon:
            headline = f"ポンしてよい牌：{pon_names}"
            headline_fg = PON_BORDER_COLOR
            headline_segments = None
        else:
            headline = f"チーしてよい牌（左から）：{chi_names}"
            headline_fg = CHI_BORDER_COLOR
            headline_segments = None

        summary_lines = [f"今の状態：{_format_shanten(analysis.current_shanten)}（相手の番の目安）"]
        if pon and chi:
            summary_lines.append("枠の見かた：青枠＝ポンに使う自分の牌 ／ 緑枠＝チーに使う自分の牌")
        elif pon:
            summary_lines.append("枠の見かた：青枠＝ポンに使う自分の牌")
        else:
            summary_lines.append("枠の見かた：緑枠＝チーに使う自分の牌")
        if pon:
            summary_lines.append("【ポンしてよい牌】")
            summary_lines.extend(self._format_call_line(o) for o in pon[:2])
        if chi:
            summary_lines.append("【チーしてよい牌（左の人から）】")
            summary_lines.extend(self._format_call_line(o) for o in chi[:2])

        self._set_headline(headline, fg=headline_fg, segments=headline_segments)
        self.summary_text.set("\n".join(summary_lines))
        self._update_call_banner(analysis, active_codes, active_rects, btns)

        detail_lines: list[str] = []
        if len(pon) > 2:
            detail_lines.append("その他のポン候補：")
            detail_lines.extend(self._format_call_line(o) for o in pon[2:5])
        if len(chi) > 2:
            detail_lines.append("その他のチー候補（左の人から）：")
            detail_lines.extend(self._format_call_line(o) for o in chi[2:5])
        detail_lines.append("※牌を1枚引いて（ツモして）14枚になったら切る牌を計算します。")
        detail_lines.append("※場風・自風・ドラ・他家の捨て牌は見ていません。")
        if self._reading_notes:
            detail_lines.append("")
            detail_lines.extend(self._reading_notes)
        self.detail_text.set("\n".join(detail_lines))

    def _update_discard_overlays(
        self,
        analysis: DiscardAnalysis,
        active_codes: list[str],
        active_rects: list[Optional[tuple[int, int, int, int]]],
        buttons: CallButtonsDetected,
    ) -> list[str]:
        """自分の手番でのロン・カン（ピンク枠）・リーチ案内を表示し、追記する要約行を返す。"""
        extra_lines: list[str] = []
        best = analysis.best_candidate
        if best is None:
            self._last_blue_rects = []
            self.call_overlay.hide()
            self.call_banner.hide()
            return extra_lines

        anchor_x, anchor_y, place_above, min_x, min_y = self._pick_banner_anchor(active_rects)
        is_closed = len(active_codes) == 14

        # 優先1：ロンボタン検知
        if buttons.has_ron:
            self._last_blue_rects = []
            self.call_overlay.hide()
            self.call_banner.show_message(
                title="ロンしよう！（上がり！）",
                subtitle="ロンボタンを押して上がりましょう！",
                accent_color="#e66100",
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                place_above=place_above,
                min_x=min_x,
                min_y=min_y,
                emphasized=True,
            )
            return extra_lines

        # 優先2：暗カンOK（ピンク枠。鳴きの補助OFF時・門前限定の役／リーチを指定しているときは勧めない）
        if not self.call_assist_var.get() or self._current_target_yaku() in (
            TARGET_YAKU_RIICHI,
            TARGET_YAKU_CHIITOI,
            TARGET_YAKU_KOKUSHI,
        ):
            ankan_opts: list[AnkanOption] = []
        else:
            ankan_opts = analyze_ankan(active_codes) if active_codes else []
        ankan_ok = [o for o in ankan_opts if o.is_recommended]
        if ankan_ok and active_codes:
            names = "・".join(index_34_to_label(o.tile_index_34).split("（")[0] for o in ankan_ok[:2])
            extra_lines.append(f"カンOK：{names}（{ankan_ok[0].reason}）")
            ok_indices = {o.tile_index_34 for o in ankan_ok}
            kan_rects: list[tuple[int, int, int, int]] = []
            for code, rect in zip(active_codes, active_rects):
                if rect is None:
                    continue
                tile = TILE_BY_LABEL.get(code_to_label(code))
                if tile is not None and tile.index_34 in ok_indices:
                    kan_rects.append(rect)
            if kan_rects:
                self._last_blue_rects = kan_rects
                self.call_overlay.show_rects(kan_rects, color=KAN_BORDER_COLOR)
            else:
                self._last_blue_rects = []
                self.call_overlay.hide()
            kan_title = f"{names}はカンOK！" if buttons.has_kan else f"{names}はカンしてOK"
            self.call_banner.show_message(
                title=kan_title,
                subtitle=ankan_ok[0].reason,
                accent_color=KAN_BORDER_COLOR,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                place_above=place_above,
                min_x=min_x,
                min_y=min_y,
                emphasized=buttons.has_kan,
                title_segments=[(kan_title, BANNER_KAN_TEXT)],
            )
            return extra_lines

        # 優先3：形を崩す／遠いカンボタン検知
        if self.call_assist_var.get() and buttons.has_kan:
            self._last_blue_rects = []
            self.call_overlay.hide()
            if self._current_target_yaku() == TARGET_YAKU_RIICHI:
                kan_sub = "リーチ狙いのため鳴かずに赤い枠の牌を切る"
            else:
                kan_sub = ankan_opts[0].reason if ankan_opts else "今はカンせず、赤い枠の牌を切るのが安全"
            self.call_banner.show_message(
                title="カンはしない（そのまま切る）",
                subtitle=kan_sub,
                accent_color="#e01b24",
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                place_above=place_above,
                min_x=min_x,
                min_y=min_y,
                emphasized=True,
            )
            return extra_lines

        # 優先4：門前14枚テンパイ、またはリーチボタン検知
        if is_closed and (best.shanten_after == 0 or buttons.has_riichi):
            self._last_blue_rects = []
            self.call_overlay.hide()
            if buttons.has_riichi:
                self.call_banner.show_message(
                    title="リーチしよう！（赤い枠の牌を切る）",
                    subtitle=analysis.strategy_note,
                    accent_color="#e66100",
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    place_above=place_above,
                    min_x=min_x,
                    min_y=min_y,
                    emphasized=True,
                )
            else:
                self.call_banner.show_message(
                    title="リーチOK！（赤い枠の牌を切る）",
                    subtitle=analysis.strategy_note,
                    accent_color="#e66100",
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    place_above=place_above,
                    min_x=min_x,
                    min_y=min_y,
                    emphasized=False,
                )
            return extra_lines

        self._last_blue_rects = []
        self.call_overlay.hide()
        self.call_banner.hide()
        return extra_lines

    def _show_analysis(
        self,
        analysis: DiscardAnalysis,
        active_rects: list[Optional[tuple[int, int, int, int]]],
        active_codes: Optional[list[str]] = None,
        buttons: Optional[CallButtonsDetected] = None,
    ) -> None:
        if analysis.error_message is not None:
            self._last_discard_analysis = None
            self._last_discard_codes = []
            self._last_discard_rects = []
            self._set_headline("手牌を直してから再計算してください", fg="#c01c28")
            self.summary_text.set(analysis.error_message)
            self.detail_text.set("\n".join(self._reading_notes))
            return

        if analysis.is_agari:
            self._last_discard_analysis = None
            self._last_discard_codes = []
            self._last_discard_rects = []
            self._set_headline("すでに上がり（和了）の形です！", fg="#26a269")
            self.summary_text.set("今の状態：上がり（和了）")
            self.detail_text.set("\n".join(self._reading_notes))
            return

        best = analysis.best_candidate
        if best is None:
            self._last_discard_analysis = None
            self._last_discard_codes = []
            self._last_discard_rects = []
            self._set_headline("おすすめの切る牌が見つかりませんでした", fg="#1f2328")
            self.summary_text.set("")
            self.detail_text.set("\n".join(self._reading_notes))
            return

        btns = buttons if buttons is not None else CallButtonsDetected()
        codes = list(active_codes) if active_codes is not None else []
        self._last_discard_analysis = analysis
        self._last_discard_codes = codes
        self._last_discard_rects = list(active_rects)
        self._last_call_buttons = btns

        useful_labels = [index_34_to_label(i) for i in best.useful_tile_indices]
        if len(useful_labels) > 8:
            useful_text = "・".join(useful_labels[:8]) + f" ほか{len(useful_labels) - 8}種"
        elif useful_labels:
            useful_text = "・".join(useful_labels)
        else:
            useful_text = "なし"

        extra_lines = self._update_discard_overlays(analysis, codes, active_rects, btns)

        # 「今切るべき牌」は赤文字・太字で一番上の目立つ位置に表示する（カンOKがあるときはピンクで並記）
        advice_suffix = f"（{analysis.advice_headline}）" if analysis.advice_headline else ""
        discard_title = f"今切るべき牌：{code_to_label(best.tile_code)}{advice_suffix}"
        if extra_lines and extra_lines[0].startswith("カンOK："):
            kan_tag = extra_lines[0].split("（")[0]
            self._set_headline(
                f"{discard_title} ／ {kan_tag}",
                fg="#d00000",
                segments=[
                    (discard_title, "#d00000"),
                    (" ／ ", "#555555"),
                    (kan_tag, KAN_TEXT_COLOR),
                ],
            )
        else:
            self._set_headline(discard_title, fg="#d00000")

        summary_lines = [f"今の状態：{_format_shanten(analysis.current_shanten)}"]
        if analysis.strategy_note:
            summary_lines.append(analysis.strategy_note)
        summary_lines.append(
            f"切ったあと：{_format_shanten(best.shanten_after)} ／ "
            f"手が進む牌（受け入れ）：{best.ukeire_count}枚（{useful_text}）"
        )
        summary_lines.extend(extra_lines)
        self.summary_text.set("\n".join(summary_lines))

        detail_lines: list[str] = []
        if len(analysis.candidates) > 1:
            detail_lines.append("その他の候補（上位）：")
            for rank, cand in enumerate(analysis.candidates[1:4], start=2):
                detail_lines.append(
                    f"  {rank}. {code_to_label(cand.tile_code)}"
                    f"（切ったあと：{_format_shanten(cand.shanten_after)} ／ "
                    f"受け入れ：{cand.ukeire_count}枚）"
                )

        rect = active_rects[best.hand_slot_index]
        if rect is not None:
            x, y, w, h = rect
            self._last_overlay_rect = (x, y, w, h)
            self.overlay.show_rect(x, y, w, h)
        else:
            detail_lines.append("")
            detail_lines.append("※手で追加した牌のため、画面上の赤い枠は表示していません。")

        if self._reading_notes:
            if detail_lines:
                detail_lines.append("")
            detail_lines.extend(self._reading_notes)

        self.detail_text.set("\n".join(detail_lines))

    def _on_close(self) -> None:
        self._cancel_auto_scan()
        self.overlay.destroy()
        self.call_overlay.destroy()
        self.call_banner.destroy()
        self.root.destroy()


def main() -> None:
    enable_windows_dpi_awareness()
    root = tk.Tk()
    MahjongAssistApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
