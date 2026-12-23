"""麻雀アシスト VR版（オフライン練習専用・SteamVRオーバーレイ版）のメイン画面。"""

import ctypes
from dataclasses import dataclass, replace as dc_replace
from pathlib import Path
import sys
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Optional

import numpy as np
from PIL import Image

from modules.ai_recognizer import (
    DEFAULT_MODEL_NAME,
    clear_ai_band_hint,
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
from modules.region_selector_ui import (
    RegionSelectorWindow,
    load_scan_region,
    save_scan_region,
)
from modules.screen_capture import (
    CapturedScreen,
    WindowInfo,
    capture_primary_screen,
    capture_window,
    list_capturable_windows,
)
from modules.tile_recognizer import HandReading, clear_template_caches, recognize_hand
from modules.tile_register_ui import TileRegisterWindow
from modules.vr_board_renderer import DISCARD_RED, render_vr_board
from modules.vr_overlay import SteamVROverlay
from tiles import ALL_TILES, TILE_BY_CODE, TILE_BY_LABEL, code_to_label, index_34_to_label

EXCLUDE_LABEL = "（除外する）"
MODE_HYBRID = "hybrid"
MODE_AI = "ai"
MODE_TEMPLATE = "template"

FULL_SCREEN_CHOICE = "画面全体（メインモニター）"
PON_BORDER_COLOR = "#1c71d8"
CHI_BORDER_COLOR = "#26a269"
KAN_BORDER_COLOR = "#e61980"

AUTO_SCAN_INTERVAL_MS = 500
PIXEL_DIFF_THRESHOLD = 15
FRAME_CHANGE_RATIO_THRESHOLD = 0.002

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "data" / "templates"
SCAN_REGION_PATH = BASE_DIR / "data" / "scan_region.json"
APP_VERSION = "v13"
ICON_FILENAME = "app_icon.ico"

_VR_WINDOW_KEYWORDS = ("vr view", "steamvr", "vrビュー", "ミラー")


def resolve_icon_path() -> Optional[Path]:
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
    rect: Optional[tuple[int, int, int, int]]
    edited: bool = False


def _format_shanten(shanten: int) -> str:
    if shanten <= -1:
        return "上がり（和了）"
    if shanten == 0:
        return "テンパイ（あと1枚で上がり）"
    return f"{shanten}向聴（テンパイまであと{shanten}枚）"


def _compute_region_diff(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    scan_region: Optional[tuple[int, int, int, int]],
) -> float:
    if prev_bgr.shape != curr_bgr.shape:
        return 1.0
    h, w = prev_bgr.shape[:2]
    if scan_region is not None:
        rx, ry, rw, rh = scan_region
        x1 = max(0, min(w, int(rx)))
        y1 = max(0, min(h, int(ry)))
        x2 = max(0, min(w, int(rx + rw)))
        y2 = max(0, min(h, int(ry + rh)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return 1.0
        p_roi = prev_bgr[y1:y2, x1:x2]
        c_roi = curr_bgr[y1:y2, x1:x2]
    else:
        p_roi = prev_bgr
        c_roi = curr_bgr

    p_small = p_roi[::4, ::4].astype(np.int16)
    c_small = c_roi[::4, ::4].astype(np.int16)
    if p_small.size == 0:
        return 1.0
    diff = np.abs(c_small - p_small).max(axis=2)
    return float(np.count_nonzero(diff > PIXEL_DIFF_THRESHOLD)) / float(diff.size)


def _window_display_label(info: WindowInfo) -> str:
    title = info.title if len(info.title) <= 48 else info.title[:45] + "..."
    return f"{title}（{info.width}×{info.height}）"


class MahjongAssistVRApp:
    """オフライン練習用VR麻雀アシスト（SteamVRオーバーレイ版）。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"麻雀アシスト VR版（オフライン練習用） {APP_VERSION}")

        icon_path = resolve_icon_path()
        if icon_path is not None:
            try:
                self.root.iconbitmap(str(icon_path))
            except Exception:
                pass

        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        init_w = min(840, max(540, scr_w - 80))
        init_h = min(740, max(500, scr_h - 100))
        self.root.geometry(f"{init_w}x{init_h}")
        self.root.minsize(520, 440)

        self.vr_overlay = SteamVROverlay()
        self.register_window: Optional[TileRegisterWindow] = None
        self.region_window: Optional[RegionSelectorWindow] = None

        self.profile_store = GameProfileStore(
            BASE_DIR / "data",
            default_templates_dir=TEMPLATES_DIR,
            default_region_path=SCAN_REGION_PATH,
        )
        self.current_profile: GameProfile = self.profile_store.get_current()
        self.templates_dir: Path = self.current_profile.templates_dir
        self.scan_region_path: Path = self.current_profile.scan_region_path

        self.model_path: Optional[Path] = resolve_model_path(BASE_DIR)
        self.scan_region: Optional[tuple[int, int, int, int]] = load_scan_region(
            self.scan_region_path
        )

        self.vr_enabled_var = tk.BooleanVar(value=True)
        self.vr_status_var = tk.StringVar(value="VR接続：まだつないでいません")

        self.window_choices: list[tuple[str, Optional[int]]] = []
        self.window_var = tk.StringVar(value=FULL_SCREEN_CHOICE)
        self._selected_hwnd: Optional[int] = None

        self.game_var = tk.StringVar(value=self.current_profile.name)
        self._target_yaku_label_to_code = {label: code for code, label in TARGET_YAKU_CHOICES}
        self._target_yaku_code_to_label = {code: label for code, label in TARGET_YAKU_CHOICES}
        self.target_yaku_var = tk.StringVar(value=self._target_yaku_code_to_label[TARGET_YAKU_AUTO])
        self.call_assist_var = tk.BooleanVar(value=True)

        default_mode = MODE_HYBRID if self.model_path is not None else MODE_TEMPLATE
        self.mode_var = tk.StringVar(value=default_mode)
        self.auto_scan_var = tk.BooleanVar(value=False)
        self.auto_register_var = tk.BooleanVar(value=False)

        self.slots: list[HandSlot] = []
        self.tile_choices = [t.label for t in ALL_TILES] + [EXCLUDE_LABEL]
        self._slot_widgets: list[tk.Frame] = []
        self._current_cols = 6

        self._reading_notes: list[str] = []
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._last_board_image: Optional[Image.Image] = None
        self._last_auto_frame_bgr: Optional[np.ndarray] = None
        self._auto_scan_after_id: Optional[str] = None
        self._is_reading = False
        self._scan_generation = 0

        self.summary_text = tk.StringVar(
            value="① 読み取る窓（SteamVR の VR View など）を選び、"
            "②「窓を読み取って計算する」を押してください。"
        )
        self.detail_text = tk.StringVar(value="")
        self.status_text = tk.StringVar(value="")

        self._build_ui()
        self.refresh_window_list(auto_select=True)
        self._refresh_game_combo()
        self._update_status_line()
        self._on_mode_changed(silent_if_has_result=True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.root.bind_class("TCombobox", "<MouseWheel>", self._on_combobox_mousewheel)

        outer = tk.Frame(self.root)
        outer.pack(fill="both", expand=True)

        self._canvas = tk.Canvas(outer, highlightthickness=0, bd=0)
        v_scroll = tk.Scrollbar(outer, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=v_scroll.set)
        v_scroll.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self._content = tk.Frame(self._canvas, padx=10, pady=8)
        self._content_win = self._canvas.create_window((0, 0), window=self._content, anchor="nw")
        self._content.bind("<Configure>", self._on_content_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)

        container = self._content

        # 注意書き
        warning = tk.Label(
            container,
            text="※ オフライン・CPU対戦のVR麻雀ゲームの練習専用です。オンライン対人戦では使わないでください。",
            fg="#c01c28",
            anchor="w",
            justify="left",
        )
        warning.pack(fill="x", pady=(0, 6))

        # ① VR表示と読み取る窓
        vr_frame = tk.LabelFrame(container, text="VR表示と読み取る窓", padx=8, pady=6)
        vr_frame.pack(fill="x", pady=(0, 6))

        vr_row = tk.Frame(vr_frame)
        vr_row.pack(fill="x", pady=(0, 4))

        tk.Checkbutton(
            vr_row,
            text="VRの中に板を出す（SteamVRオーバーレイ）",
            variable=self.vr_enabled_var,
            command=self._on_toggle_vr_enabled,
        ).pack(side="left")

        tk.Label(
            vr_row,
            textvariable=self.vr_status_var,
            fg="#1a5fb4",
            anchor="w",
        ).pack(side="left", padx=(10, 0))

        win_row = tk.Frame(vr_frame)
        win_row.pack(fill="x")

        tk.Label(win_row, text="読み取る窓：").pack(side="left")
        self.window_combo = ttk.Combobox(
            win_row,
            textvariable=self.window_var,
            state="readonly",
            width=40,
        )
        self.window_combo.pack(side="left", fill="x", expand=True, padx=(2, 6))
        self.window_combo.bind("<<ComboboxSelected>>", self._on_window_selected)

        tk.Button(
            win_row,
            text="窓一覧を更新",
            command=lambda: self.refresh_window_list(auto_select=False),
            padx=8,
            pady=2,
        ).pack(side="left")

        # ② 今のおすすめ
        advice_frame = tk.LabelFrame(container, text="今のおすすめ", padx=10, pady=8)
        advice_frame.pack(fill="x", pady=(0, 6))

        self.headline_label = tk.Label(
            advice_frame,
            text="まだ読み取っていません",
            font=("Meiryo UI", 14, "bold"),
            fg="#1f2328",
            anchor="w",
            justify="left",
        )
        self.headline_label.pack(fill="x")

        self.summary_label = tk.Label(
            advice_frame,
            textvariable=self.summary_text,
            anchor="w",
            justify="left",
            wraplength=760,
        )
        self.summary_label.pack(fill="x", pady=(4, 0))

        # ③ ゲーム切り替え
        game_frame = tk.Frame(container)
        game_frame.pack(fill="x", pady=(0, 4))

        tk.Label(game_frame, text="ゲーム：").pack(side="left")
        self.game_combo = ttk.Combobox(
            game_frame,
            textvariable=self.game_var,
            state="readonly",
            width=22,
        )
        self.game_combo.pack(side="left", padx=(2, 6))
        self.game_combo.bind("<<ComboboxSelected>>", self._on_game_selected)

        tk.Button(game_frame, text="追加", command=self._add_game_profile, padx=8, pady=2).pack(side="left", padx=(0, 4))
        tk.Button(game_frame, text="名前変更", command=self._rename_game_profile, padx=8, pady=2).pack(side="left", padx=(0, 4))
        tk.Button(game_frame, text="削除", command=self._delete_game_profile, padx=8, pady=2).pack(side="left")

        # ④ 狙う役・鳴きの補助
        yaku_frame = tk.Frame(container)
        yaku_frame.pack(fill="x", pady=(0, 4))

        tk.Label(yaku_frame, text="狙う役：").pack(side="left")
        self.target_yaku_combo = ttk.Combobox(
            yaku_frame,
            textvariable=self.target_yaku_var,
            values=[label for _code, label in TARGET_YAKU_CHOICES],
            state="readonly",
            width=28,
        )
        self.target_yaku_combo.pack(side="left", padx=(2, 10))
        self.target_yaku_combo.bind("<<ComboboxSelected>>", self._on_target_yaku_changed)

        tk.Checkbutton(
            yaku_frame,
            text="鳴きの補助（ポン・チー・カン）",
            variable=self.call_assist_var,
            command=self._on_toggle_call_assist,
        ).pack(side="left")

        # ⑤ 読み取り方
        mode_frame = tk.LabelFrame(container, text="読み取り方", padx=8, pady=4)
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

        opt_row = tk.Frame(mode_frame)
        opt_row.pack(fill="x", pady=(3, 0))
        tk.Checkbutton(
            opt_row,
            text="自動で読み込む（約0.5秒ごと）",
            variable=self.auto_scan_var,
            command=self._on_toggle_auto_scan,
        ).pack(side="left", padx=(0, 12))
        tk.Checkbutton(
            opt_row,
            text="未登録の牌を自動登録（AI・ハイブリッド時／上書きなし）",
            variable=self.auto_register_var,
        ).pack(side="left")

        # ステータス行
        tk.Label(container, textvariable=self.status_text, anchor="w", fg="#3d3846").pack(fill="x", pady=(0, 6))

        # 操作ボタン
        btn_row = tk.Frame(container)
        btn_row.pack(fill="x", pady=(0, 8))

        self.scan_btn = tk.Button(
            btn_row,
            text="窓を読み取って計算する",
            command=self._start_scan_and_calculate,
            padx=10,
            pady=5,
        )
        self.scan_btn.pack(side="left", padx=(0, 6))

        tk.Button(
            btn_row,
            text="VRの板を消す",
            command=self._hide_vr_board,
            padx=10,
            pady=5,
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            btn_row,
            text="読み取り範囲を設定",
            command=self._open_region_window,
            padx=10,
            pady=5,
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            btn_row,
            text="牌の画像を登録する",
            command=self._open_register_window,
            padx=10,
            pady=5,
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            btn_row,
            text="リセット（再起動）",
            command=self._reset_and_rescan,
            padx=10,
            pady=5,
        ).pack(side="left")

        # 手牌一覧（手動修正）
        slots_frame = tk.LabelFrame(container, text="読み取った手牌（間違っていたら一覧から直せます）", padx=8, pady=6)
        slots_frame.pack(fill="x", pady=(0, 6))

        self.slots_container = tk.Frame(slots_frame)
        self.slots_container.pack(fill="x")

        slots_btn_row = tk.Frame(slots_frame)
        slots_btn_row.pack(fill="x", pady=(6, 0))

        tk.Button(
            slots_btn_row,
            text="牌を1枚追加する",
            command=self._add_empty_slot,
            padx=10,
            pady=3,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            slots_btn_row,
            text="直した手牌で再計算する",
            command=lambda: self._recalculate_from_slots(keep_notes=False),
            padx=10,
            pady=3,
        ).pack(side="left")

        # 詳細
        detail_frame = tk.LabelFrame(container, text="計算結果の詳細（ほかの候補・お知らせ）", padx=8, pady=6)
        detail_frame.pack(fill="x", pady=(0, 6))

        self.detail_label = tk.Label(
            detail_frame,
            textvariable=self.detail_text,
            anchor="w",
            justify="left",
            wraplength=760,
        )
        self.detail_label.pack(fill="x")

    # ---- レイアウト補助 ----
    def _on_content_configure(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        width = max(480, int(event.width))
        self._canvas.itemconfigure(self._content_win, width=width)
        wrap = max(420, width - 50)
        self.summary_label.configure(wraplength=wrap)
        self.detail_label.configure(wraplength=wrap)
        new_cols = 4 if width < 600 else (5 if width < 720 else 6)
        if new_cols != self._current_cols:
            self._current_cols = new_cols
            self._relayout_slot_widgets()

    def _on_combobox_mousewheel(self, _event: tk.Event) -> str:
        return "break"

    def _on_mousewheel(self, event: tk.Event) -> None:
        widget = event.widget
        if isinstance(widget, (tk.Listbox, ttk.Combobox)):
            return
        delta = int(-1 * (event.delta / 120)) if event.delta else 0
        if delta:
            self._canvas.yview_scroll(delta, "units")

    # ---- 窓選択・キャプチャ ----
    def _own_hwnds(self) -> set[int]:
        hwnds: set[int] = set()
        for win in (self.root, self.register_window, self.region_window):
            if win is None:
                continue
            try:
                if win.winfo_exists():
                    hwnds.add(int(win.winfo_id()))
                    parent = ctypes.windll.user32.GetParent(win.winfo_id())
                    if parent:
                        hwnds.add(int(parent))
            except Exception:
                pass
        return hwnds

    def refresh_window_list(self, auto_select: bool = False) -> None:
        windows = list_capturable_windows(exclude_hwnds=self._own_hwnds())
        choices: list[tuple[str, Optional[int]]] = []
        used_labels: set[str] = set()
        for info in windows:
            label = _window_display_label(info)
            if label in used_labels:
                label = f"{label} [{info.hwnd}]"
            used_labels.add(label)
            choices.append((label, info.hwnd))
        choices.append((FULL_SCREEN_CHOICE, None))

        self.window_choices = choices
        labels = [c[0] for c in choices]
        self.window_combo.configure(values=labels)

        if auto_select:
            picked: Optional[tuple[str, Optional[int]]] = None
            for label, hwnd in choices:
                if hwnd is None:
                    continue
                low = label.lower()
                if any(kw in low for kw in _VR_WINDOW_KEYWORDS):
                    picked = (label, hwnd)
                    break
            if picked is None:
                picked = choices[-1]
            self.window_var.set(picked[0])
            self._selected_hwnd = picked[1]
            return

        # 既存の選択ウィンドウが残っていれば維持する
        prev_hwnd = self._selected_hwnd
        for label, hwnd in choices:
            if hwnd == prev_hwnd:
                self.window_var.set(label)
                return
        self.window_var.set(FULL_SCREEN_CHOICE)
        self._selected_hwnd = None

    def _on_window_selected(self, _event: Optional[tk.Event] = None) -> None:
        chosen = self.window_var.get()
        self._selected_hwnd = None
        for label, hwnd in self.window_choices:
            if label == chosen:
                self._selected_hwnd = hwnd
                break
        self._last_auto_frame_bgr = None
        clear_ai_band_hint()

    def _capture_target(self) -> CapturedScreen:
        if self._selected_hwnd is not None:
            return capture_window(self._selected_hwnd)
        return capture_primary_screen()

    # ---- VR表示管理 ----
    def _on_toggle_vr_enabled(self) -> None:
        if not self.vr_enabled_var.get():
            self.vr_overlay.hide()
            self.vr_status_var.set("VR表示：OFF（PC画面のみ）")
            return
        if self._last_board_image is not None:
            self._push_vr_board(self._last_board_image)
        else:
            ok, msg = self.vr_overlay.connect()
            self.vr_status_var.set(f"VR接続：{msg}" if not ok else "VR接続：接続中（読み取り待ち）")

    def _hide_vr_board(self) -> None:
        self.vr_overlay.hide()
        if self.vr_overlay.is_connected():
            self.vr_status_var.set("VR接続：接続中（板は非表示）")

    def _push_vr_board(self, board_img: Image.Image) -> None:
        self._last_board_image = board_img
        if not self.vr_enabled_var.get():
            return
        ok, msg = self.vr_overlay.update_image(board_img)
        if ok:
            self.vr_status_var.set("VR接続：表示中（SteamVR）")
        else:
            self.vr_status_var.set(f"VR未接続：{msg}")

    def _update_vr_board(
        self,
        headline: str,
        subtitle: str = "",
        hand_rects: Optional[list[tuple[int, int, int, int]]] = None,
        discard_rects: Optional[list[tuple[int, int, int, int]]] = None,
        call_highlights: Optional[list[tuple[tuple[int, int, int, int], str, str]]] = None,
        accent_color: str = DISCARD_RED,
        note_text: str = "",
    ) -> Image.Image:
        board = render_vr_board(
            headline=headline,
            subtitle=subtitle,
            frame_bgr=self._last_frame_bgr,
            hand_rects=hand_rects,
            discard_rects=discard_rects,
            call_highlights=call_highlights,
            accent_color=accent_color,
            note_text=note_text,
        )
        self._push_vr_board(board)
        return board

    # ---- 表示補助 ----
    def _set_headline(self, text: str, fg: str = "#1f2328") -> None:
        self.headline_label.configure(text=text, fg=fg)

    def _current_target_yaku(self) -> str:
        return self._target_yaku_label_to_code.get(self.target_yaku_var.get(), TARGET_YAKU_AUTO)

    def _has_tile_templates(self) -> bool:
        if not self.templates_dir.is_dir():
            return False
        return any((self.templates_dir / f"{t.code}.png").is_file() for t in ALL_TILES)

    def _update_status_line(self) -> None:
        ai_text = "あり" if self.model_path is not None else "なし"
        tile_count = (
            sum(1 for t in ALL_TILES if (self.templates_dir / f"{t.code}.png").is_file())
            if self.templates_dir.is_dir()
            else 0
        )
        btn_count = (
            sum(1 for code, _ in CALL_BUTTON_ITEMS if (self.templates_dir / f"{code}.png").is_file())
            if self.templates_dir.is_dir()
            else 0
        )
        if self.scan_region is None:
            region_text = "窓全体"
        else:
            _x, _y, w, h = self.scan_region
            region_text = f"指定範囲（{w}×{h}）"
        self.status_text.set(
            f"AIモデル：{ai_text} ／ 登録牌：{tile_count}/{len(ALL_TILES)} ／ "
            f"鳴きボタン：{btn_count}/{len(CALL_BUTTON_ITEMS)} ／ 範囲：{region_text}"
        )

    # ---- ゲーム管理 ----
    def _refresh_game_combo(self) -> None:
        profiles = self.profile_store.list_profiles()
        self.game_combo.configure(values=[p.name for p in profiles])
        self.game_var.set(self.current_profile.name)

    def _close_sub_windows(self) -> None:
        for win in (self.register_window, self.region_window):
            if win is not None:
                try:
                    if win.winfo_exists():
                        win.destroy()
                except tk.TclError:
                    pass
        self.register_window = None
        self.region_window = None

    def _apply_profile(self, profile: GameProfile) -> None:
        self._scan_generation += 1
        self._hide_vr_board()
        self._close_sub_windows()
        clear_ai_band_hint()
        clear_template_caches()
        self._last_auto_frame_bgr = None
        self._last_frame_bgr = None

        self.current_profile = profile
        self.templates_dir = profile.templates_dir
        self.scan_region_path = profile.scan_region_path
        self.scan_region = load_scan_region(self.scan_region_path)
        self.slots.clear()
        self._render_slots()
        self._refresh_game_combo()
        self._update_status_line()
        self._set_headline(f"「{profile.name}」に切り替えました", fg="#1a5fb4")
        self.summary_text.set("このゲーム用の牌画像・読み取り範囲を使います。「窓を読み取って計算する」を押してください。")
        self.detail_text.set("")

    def _on_game_selected(self, _event: Optional[tk.Event] = None) -> None:
        chosen = self.game_var.get()
        for p in self.profile_store.list_profiles():
            if p.name == chosen:
                if p.id != self.current_profile.id:
                    self.profile_store.select_profile(p.id)
                    self._apply_profile(p)
                return

    def _add_game_profile(self) -> None:
        name = simpledialog.askstring("ゲームを追加", "新しいゲームの名前を入力してください：", parent=self.root)
        if not name:
            return
        try:
            profile = self.profile_store.add_profile(name)
        except ValueError as exc:
            messagebox.showwarning("追加できません", str(exc), parent=self.root)
            return
        self._apply_profile(profile)

    def _rename_game_profile(self) -> None:
        name = simpledialog.askstring(
            "名前を変更",
            "新しい名前を入力してください：",
            initialvalue=self.current_profile.name,
            parent=self.root,
        )
        if not name:
            return
        try:
            profile = self.profile_store.rename_profile(self.current_profile.id, name)
        except ValueError as exc:
            messagebox.showwarning("変更できません", str(exc), parent=self.root)
            return
        self.current_profile = profile
        self._refresh_game_combo()

    def _delete_game_profile(self) -> None:
        if self.current_profile.id == DEFAULT_PROFILE_ID:
            messagebox.showinfo("消せません", "最初の「デフォルト」は消せません。", parent=self.root)
            return
        if not messagebox.askyesno(
            "ゲームを削除",
            f"「{self.current_profile.name}」の牌画像・設定を削除しますか？",
            parent=self.root,
        ):
            return
        try:
            fallback = self.profile_store.delete_profile(self.current_profile.id)
        except ValueError as exc:
            messagebox.showwarning("削除できません", str(exc), parent=self.root)
            return
        self._apply_profile(fallback)

    # ---- 設定変更 ----
    def _on_target_yaku_changed(self, _event: Optional[tk.Event] = None) -> None:
        if self.slots:
            self._recalculate_from_slots(keep_notes=False)

    def _on_toggle_call_assist(self) -> None:
        if self.slots:
            self._recalculate_from_slots(keep_notes=False)

    def _on_mode_changed(self, silent_if_has_result: bool = False) -> None:
        mode = self.mode_var.get()
        if mode in (MODE_HYBRID, MODE_AI) and self.model_path is None:
            if not silent_if_has_result:
                messagebox.showwarning(
                    "AIモデルが見つかりません",
                    f"models/{DEFAULT_MODEL_NAME} が見つかりません。「登録した画像で読む」を使ってください。",
                    parent=self.root,
                )
            self.mode_var.set(MODE_TEMPLATE)
        self._update_status_line()

    def _reset_and_rescan(self) -> None:
        self._scan_generation += 1
        self._is_reading = False
        self._hide_vr_board()
        clear_ai_caches()
        clear_template_caches()
        self._last_auto_frame_bgr = None
        self._last_frame_bgr = None
        self._reading_notes = []
        self.slots.clear()
        self._render_slots()
        self.scan_btn.configure(state="normal")
        self._set_headline("リセットしました。もう一度読み取ります…", fg="#1a5fb4")
        self.summary_text.set("")
        self.detail_text.set("")
        if self._check_ready_for_scan(show_dialog=False):
            self._start_scan_and_calculate()

    # ---- サブウィンドウ（範囲設定・牌登録：PC版と共有） ----
    def _open_region_window(self) -> None:
        if self.region_window is not None and self.region_window.winfo_exists():
            self.region_window.lift()
            return
        self._hide_vr_board()
        self.region_window = RegionSelectorWindow(
            self.root,
            current_region=self.scan_region,
            on_region_changed=self._on_region_changed,
            on_before_capture=self._hide_vr_board,
            game_name=self.current_profile.name,
            capture_fn=self._capture_target,
        )

    def _on_region_changed(self, region: Optional[tuple[int, int, int, int]]) -> None:
        self.scan_region = region
        save_scan_region(self.scan_region_path, region)
        clear_ai_band_hint()
        self._last_auto_frame_bgr = None
        self._update_status_line()

    def _open_register_window(self) -> None:
        if self.register_window is not None and self.register_window.winfo_exists():
            self.register_window.lift()
            return
        self._hide_vr_board()
        self.register_window = TileRegisterWindow(
            self.root,
            templates_dir=self.templates_dir,
            on_saved_callback=self._on_templates_saved,
            on_before_capture=self._hide_vr_board,
            game_name=self.current_profile.name,
            model_path=self.model_path,
            scan_region=self.scan_region,
            capture_fn=self._capture_target,
        )

    def _on_templates_saved(self) -> None:
        clear_template_caches()
        self._update_status_line()

    # ---- 自動読み込み ----
    def _on_toggle_auto_scan(self) -> None:
        if self.auto_scan_var.get():
            if not self._check_ready_for_scan(show_dialog=True):
                self.auto_scan_var.set(False)
                return
            self._schedule_auto_scan(100)
        else:
            self._cancel_auto_scan()

    def _schedule_auto_scan(self, delay_ms: int = AUTO_SCAN_INTERVAL_MS) -> None:
        self._cancel_auto_scan()
        if not self.auto_scan_var.get():
            return
        self._auto_scan_after_id = self.root.after(delay_ms, self._auto_scan_tick)

    def _cancel_auto_scan(self) -> None:
        if self._auto_scan_after_id is not None:
            try:
                self.root.after_cancel(self._auto_scan_after_id)
            except tk.TclError:
                pass
            self._auto_scan_after_id = None

    def _sub_window_shown(self) -> bool:
        for win in (self.register_window, self.region_window):
            if win is not None:
                try:
                    if win.winfo_exists() and win.state() != "withdrawn":
                        return True
                except tk.TclError:
                    pass
        return False

    def _auto_scan_tick(self) -> None:
        self._auto_scan_after_id = None
        if not self.auto_scan_var.get():
            return
        if self._is_reading or self._sub_window_shown():
            self._schedule_auto_scan()
            return
        try:
            peek = self._capture_target()
        except Exception as exc:
            self._set_headline("窓を読み取れませんでした", fg="#c01c28")
            self.summary_text.set(str(exc))
            self._schedule_auto_scan(1000)
            return

        if self._last_auto_frame_bgr is not None:
            ratio = _compute_region_diff(self._last_auto_frame_bgr, peek.image_bgr, self.scan_region)
            if ratio < FRAME_CHANGE_RATIO_THRESHOLD:
                self._schedule_auto_scan()
                return

        self._last_auto_frame_bgr = peek.image_bgr.copy()
        self._start_background_reading(peek, show_progress_text=False)

    # ---- 手動読み取り ----
    def _check_ready_for_scan(self, show_dialog: bool) -> bool:
        mode = self.mode_var.get()
        if mode in (MODE_HYBRID, MODE_AI) and self.model_path is None:
            if show_dialog:
                messagebox.showwarning(
                    "AIモデルがありません",
                    f"models/{DEFAULT_MODEL_NAME} が見つかりません。「登録した画像で読む」を選んでください。",
                    parent=self.root,
                )
            return False
        if mode == MODE_TEMPLATE and not self._has_tile_templates():
            if show_dialog:
                messagebox.showinfo(
                    "まだ牌が登録されていません",
                    "「牌の画像を登録する」から牌を登録するか、「AIで読む」または「ハイブリッド」を選んでください。",
                    parent=self.root,
                )
            return False
        return True

    def _start_scan_and_calculate(self) -> None:
        if self._is_reading:
            return
        if not self._check_ready_for_scan(show_dialog=True):
            return
        self.scan_btn.configure(state="disabled")
        self._set_headline("窓を読み取っています…", fg="#1a5fb4")
        self.summary_text.set("")
        self.root.after(60, self._do_scan_and_calculate)

    def _do_scan_and_calculate(self) -> None:
        try:
            captured = self._capture_target()
        except Exception as exc:
            self.scan_btn.configure(state="normal")
            self._set_headline("窓の取り込みに失敗しました", fg="#c01c28")
            self.summary_text.set(str(exc))
            self._update_vr_board("窓の取り込みに失敗しました", str(exc), accent_color="#c01c28")
            return
        self._last_auto_frame_bgr = captured.image_bgr.copy()
        self._start_background_reading(captured, show_progress_text=True)

    def _start_background_reading(
        self,
        captured: CapturedScreen,
        show_progress_text: bool = False,
    ) -> None:
        self._is_reading = True
        self._scan_generation += 1
        my_gen = self._scan_generation
        self.scan_btn.configure(state="disabled")
        self._last_frame_bgr = captured.image_bgr.copy()

        mode = self.mode_var.get()
        model_path = self.model_path
        region = self.scan_region
        templates_dir = self.templates_dir

        if show_progress_text:
            self._set_headline("牌を読み取っています…", fg="#1a5fb4")

        result_box: dict[str, object] = {
            "gen": my_gen,
            "mode": mode,
            "templates_dir": templates_dir,
        }

        def work() -> None:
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
                if has_registered_call_buttons(templates_dir):
                    result_box["buttons"] = detect_call_buttons(captured, templates_dir)
                else:
                    result_box["buttons"] = CallButtonsDetected()
            except Exception as exc:
                result_box["error"] = exc

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        self._wait_for_reading(worker, result_box)

    def _wait_for_reading(self, worker: threading.Thread, result_box: dict[str, object]) -> None:
        if not self.root.winfo_exists():
            return
        if result_box.get("gen") != self._scan_generation:
            return
        if worker.is_alive():
            self.root.after(40, lambda: self._wait_for_reading(worker, result_box))
            return

        self._is_reading = False
        self.scan_btn.configure(state="normal")
        if "error" in result_box:
            err = str(result_box["error"])
            self._set_headline("読み取りに失敗しました", fg="#c01c28")
            self.summary_text.set(err)
            self._update_vr_board("読み取りに失敗しました", err, accent_color="#c01c28")
        else:
            reading = result_box["reading"]
            buttons = result_box["buttons"]
            if isinstance(reading, HandReading) and isinstance(buttons, CallButtonsDetected):
                self._show_reading(reading, buttons)

        if self.auto_scan_var.get():
            self._schedule_auto_scan()

    def _show_reading(self, reading: HandReading, buttons: CallButtonsDetected) -> None:
        detected = reading.tiles
        self.slots = [
            HandSlot(
                var=tk.StringVar(value=code_to_label(t.code)),
                rect=(int(t.x), int(t.y), int(t.width), int(t.height)),
            )
            for t in detected
        ]
        self._reading_notes = self._make_reading_notes(reading)

        if (
            self.auto_register_var.get()
            and self.mode_var.get() in (MODE_HYBRID, MODE_AI)
            and self._last_frame_bgr is not None
        ):
            saved = auto_register_from_tiles(
                self._last_frame_bgr,
                detected,
                self.templates_dir,
                offset_x=0,
                offset_y=0,
            )
            if saved:
                self._update_status_line()
                names = "・".join(code_to_label(c).split("（")[0] for c in saved[:6])
                suffix = " ほか" if len(saved) > 6 else ""
                self._reading_notes.append(f"※未登録の牌を自動登録しました（{len(saved)}種：{names}{suffix}）")

        self._render_slots()
        if not detected:
            self._set_headline("牌が見つかりませんでした", fg="#c01c28")
            msg = "「読み取る窓」が正しく選ばれているか、「読み取り範囲を設定」で手牌だけを囲んだか確かめてください。"
            self.summary_text.set(msg)
            self.detail_text.set("")
            self._update_vr_board("牌が見つかりませんでした", msg, accent_color="#c01c28")
            return

        self._recalculate_from_slots(keep_notes=True, buttons=buttons)

    @staticmethod
    def _make_reading_notes(reading: HandReading) -> list[str]:
        notes: list[str] = []
        if reading.side_tiles:
            notes.append(f"※手牌の右に離れて並んだ牌が {reading.side_tiles} 枚あったので、鳴いた牌とみなして外しました。")
        expected_side = 3 * ((14 - len(reading.tiles)) // 3)
        if len(reading.tiles) in (2, 4, 5, 7, 8, 10, 11) and reading.side_tiles < expected_side:
            notes.append(
                f"※手牌が {len(reading.tiles)} 枚でした。鳴いていないなら読みもれなので、「牌を1枚追加する」で足してください。"
            )
        if reading.other_tiles:
            notes.append(f"※手牌の列のほかに {reading.other_tiles} 枚（捨て牌など）がありましたが外しました。")
        return notes

    # ---- 手牌手動修正 ----
    def _on_slot_manual_edit(self, slot: Optional[HandSlot] = None) -> None:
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
        self._slot_widgets.clear()

        if not self.slots:
            tk.Label(self.slots_container, text="まだ牌を読み取っていません。", fg="#5e5c64").grid(
                row=0, column=0, sticky="w", pady=4
            )
            return

        for idx, slot in enumerate(self.slots):
            cell = tk.Frame(self.slots_container, padx=3, pady=3)
            tk.Label(cell, text=f"{idx + 1}枚目", anchor="w").pack(fill="x")
            cb = ttk.Combobox(
                cell,
                textvariable=slot.var,
                values=self.tile_choices,
                state="readonly",
                width=12,
            )
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>", lambda _e, s=slot: self._on_slot_manual_edit(s))
            self._slot_widgets.append(cell)

        self._relayout_slot_widgets()

    def _relayout_slot_widgets(self) -> None:
        if not self._slot_widgets:
            return
        cols = max(1, self._current_cols)
        for idx, cell in enumerate(self._slot_widgets):
            cell.grid(row=idx // cols, column=idx % cols, sticky="w")

    def _add_empty_slot(self) -> None:
        self._on_slot_manual_edit()
        self.slots.append(HandSlot(var=tk.StringVar(value=self.tile_choices[0]), rect=None, edited=True))
        self._render_slots()

    # ---- 計算＆結果表示＆VR板更新 ----
    def _recalculate_from_slots(
        self,
        keep_notes: bool = False,
        buttons: Optional[CallButtonsDetected] = None,
    ) -> None:
        if not keep_notes:
            self._reading_notes = []
            if self.auto_register_var.get() and self._last_frame_bgr is not None:
                verified: list[tuple[str, tuple[int, int, int, int]]] = []
                for slot in self.slots:
                    if not slot.edited:
                        continue
                    slot.edited = False
                    if slot.rect is None:
                        continue
                    tile = TILE_BY_LABEL.get(slot.var.get())
                    if tile is not None:
                        verified.append((tile.code, slot.rect))
                if verified:
                    auto_register_verified_slots(
                        self._last_frame_bgr,
                        verified,
                        self.templates_dir,
                        offset_x=0,
                        offset_y=0,
                    )
                    self._update_status_line()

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

        hand_rects = [r for r in active_rects if r is not None]
        target_yaku = self._current_target_yaku()
        btns = buttons if buttons is not None else CallButtonsDetected()

        if len(active_codes) in CALL_HAND_COUNTS:
            if not self.call_assist_var.get():
                call_analysis = analyze_calls(active_codes, target_yaku=target_yaku)
                if call_analysis.error_message is None and call_analysis.current_shanten <= 0:
                    self._show_call_analysis(
                        dc_replace(call_analysis, pon_options=[], chi_options=[]),
                        active_codes,
                        active_rects,
                        hand_rects,
                        btns,
                    )
                else:
                    headline = "鳴きの補助はOFFです（ツモ待ち）"
                    sub = f"今の手牌は {len(active_codes)} 枚です。牌を引くと切る牌を計算します。"
                    self._set_headline(headline, fg="#1f2328")
                    self.summary_text.set(sub)
                    self.detail_text.set("\n".join(self._reading_notes))
                    self._update_vr_board(headline, sub, hand_rects=hand_rects, accent_color="#6c757d")
                return

            call_analysis = analyze_calls(active_codes, target_yaku=target_yaku)
            self._show_call_analysis(call_analysis, active_codes, active_rects, hand_rects, btns)
            return

        analysis = calculate_best_discard(active_codes, target_yaku=target_yaku)
        self._show_discard_analysis(analysis, active_codes, active_rects, hand_rects, btns)

    def _show_call_analysis(
        self,
        analysis: CallAnalysis,
        active_codes: list[str],
        active_rects: list[Optional[tuple[int, int, int, int]]],
        hand_rects: list[tuple[int, int, int, int]],
        buttons: CallButtonsDetected,
    ) -> None:
        if analysis.error_message is not None:
            self._set_headline("手牌の枚数を直してください", fg="#c01c28")
            self.summary_text.set(analysis.error_message)
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board("手牌の枚数を直してください", analysis.error_message, hand_rects=hand_rects, accent_color="#c01c28")
            return

        short_code = lambda idx34: index_34_to_label(idx34).split("（")[0]
        target_yaku = self._current_target_yaku()

        if buttons.has_ron and analysis.current_shanten <= 0:
            headline = "ロンできます！"
            waits = "・".join(short_code(i) for i in analysis.winning_tiles[:8])
            sub = f"当たり牌：{waits}" if waits else "上がりの形です"
            self._set_headline(headline, fg="#26a269")
            self.summary_text.set(sub)
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board(headline, sub, hand_rects=hand_rects, accent_color="#26a269")
            return

        if analysis.current_shanten <= 0:
            waits = "・".join(short_code(i) for i in analysis.winning_tiles[:8])
            headline = "テンパイ中（鳴かないで待つ）"
            sub = f"待ち牌：{waits}" if waits else "あと1枚で上がりです"
            self._set_headline(headline, fg="#c64600")
            self.summary_text.set(sub)
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board(headline, sub, hand_rects=hand_rects, accent_color="#c64600")
            return

        if target_yaku == TARGET_YAKU_RIICHI and analysis.is_closed:
            headline = "リーチ狙い中（鳴かずにツモ待ち）"
            sub = f"今の状態：{_format_shanten(analysis.current_shanten)}"
            self._set_headline(headline, fg="#1a5fb4")
            self.summary_text.set(sub)
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board(headline, sub, hand_rects=hand_rects, accent_color="#1a5fb4")
            return

        pon_names = list(dict.fromkeys(short_code(o.target_index_34) for o in analysis.pon_options))
        chi_names = list(dict.fromkeys(short_code(o.target_index_34) for o in analysis.chi_options))

        parts: list[str] = []
        if pon_names:
            parts.append("ポン：" + "・".join(pon_names[:5]))
        if chi_names:
            parts.append("チー：" + "・".join(chi_names[:5]))

        highlights: list[tuple[tuple[int, int, int, int], str, str]] = []
        used_idx: set[int] = set()
        for opt in analysis.pon_options[:3]:
            for u in opt.use_indices_34:
                for i, code in enumerate(active_codes):
                    if i in used_idx or active_rects[i] is None:
                        continue
                    tile = TILE_BY_CODE.get(code)
                    if tile is not None and tile.index_34 == u:
                        highlights.append((active_rects[i], PON_BORDER_COLOR, "ポン"))  # type: ignore[arg-type]
                        used_idx.add(i)
                        break
        for opt in analysis.chi_options[:3]:
            for u in opt.use_indices_34:
                for i, code in enumerate(active_codes):
                    if i in used_idx or active_rects[i] is None:
                        continue
                    tile = TILE_BY_CODE.get(code)
                    if tile is not None and tile.index_34 == u:
                        highlights.append((active_rects[i], CHI_BORDER_COLOR, "チー"))  # type: ignore[arg-type]
                        used_idx.add(i)
                        break

        if parts:
            headline = " ／ ".join(parts)
            color = PON_BORDER_COLOR if pon_names else CHI_BORDER_COLOR
            sub = f"今の状態：{_format_shanten(analysis.current_shanten)}（相手の番の目安）"
        else:
            headline = "今は鳴かないのがおすすめ（スルー）"
            color = "#1f2328"
            sub = f"今の状態：{_format_shanten(analysis.current_shanten)}"

        self._set_headline(headline, fg=color)
        self.summary_text.set(sub)
        self.detail_text.set("\n".join(self._reading_notes))
        self._update_vr_board(
            headline,
            sub,
            hand_rects=hand_rects,
            call_highlights=highlights,
            accent_color=color,
        )

    def _show_discard_analysis(
        self,
        analysis: DiscardAnalysis,
        active_codes: list[str],
        active_rects: list[Optional[tuple[int, int, int, int]]],
        hand_rects: list[tuple[int, int, int, int]],
        buttons: CallButtonsDetected,
    ) -> None:
        if analysis.error_message is not None:
            self._set_headline("手牌を直してから再計算してください", fg="#c01c28")
            self.summary_text.set(analysis.error_message)
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board(
                "手牌を直してから再計算してください",
                analysis.error_message,
                hand_rects=hand_rects,
                accent_color="#c01c28",
            )
            return

        if analysis.is_agari:
            headline = "すでに上がり（和了）の形です！"
            self._set_headline(headline, fg="#26a269")
            self.summary_text.set("今の状態：上がり（和了）")
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board(headline, "今の状態：上がり（和了）", hand_rects=hand_rects, accent_color="#26a269")
            return

        best = analysis.best_candidate
        if best is None:
            headline = "おすすめの切る牌が見つかりませんでした"
            self._set_headline(headline, fg="#1f2328")
            self.summary_text.set("")
            self.detail_text.set("\n".join(self._reading_notes))
            self._update_vr_board(headline, "", hand_rects=hand_rects, accent_color="#6c757d")
            return

        advice_suffix = f"（{analysis.advice_headline}）" if analysis.advice_headline else ""
        headline = f"今切るべき牌：{code_to_label(best.tile_code)}{advice_suffix}"

        useful_labels = [index_34_to_label(i).split("（")[0] for i in best.useful_tile_indices]
        if len(useful_labels) > 6:
            useful_text = "・".join(useful_labels[:6]) + f" ほか{len(useful_labels) - 6}種"
        elif useful_labels:
            useful_text = "・".join(useful_labels)
        else:
            useful_text = "なし"

        summary_lines = [
            f"今の状態：{_format_shanten(analysis.current_shanten)}",
            f"切ったあと：{_format_shanten(best.shanten_after)} ／ 受け入れ：{best.ukeire_count}枚（{useful_text}）",
        ]
        if analysis.strategy_note:
            summary_lines.append(analysis.strategy_note)
        summary_text = "\n".join(summary_lines)

        discard_rects: list[tuple[int, int, int, int]] = []
        target_rect = (
            active_rects[best.hand_slot_index]
            if 0 <= best.hand_slot_index < len(active_rects)
            else None
        )
        if target_rect is not None:
            discard_rects.append(target_rect)

        call_highlights: list[tuple[tuple[int, int, int, int], str, str]] = []
        if self.call_assist_var.get() and buttons.has_kan:
            ankan_opts: list[AnkanOption] = analyze_ankan(active_codes)
            for opt in ankan_opts:
                if opt.is_recommended:
                    for i, code in enumerate(active_codes):
                        if active_rects[i] is None:
                            continue
                        tile = TILE_BY_CODE.get(code)
                        if tile is not None and tile.index_34 == opt.tile_index_34:
                            call_highlights.append((active_rects[i], KAN_BORDER_COLOR, "カン"))  # type: ignore[arg-type]

        detail_lines: list[str] = []
        if len(analysis.candidates) > 1:
            detail_lines.append("その他の候補（上位）：")
            for rank, cand in enumerate(analysis.candidates[1:4], start=2):
                detail_lines.append(
                    f"  {rank}. {code_to_label(cand.tile_code)}"
                    f"（切ったあと：{_format_shanten(cand.shanten_after)} ／ 受け入れ：{cand.ukeire_count}枚）"
                )
        detail_lines.extend(self._reading_notes)

        self._set_headline(headline, fg="#d00000")
        self.summary_text.set(summary_text)
        self.detail_text.set("\n".join(detail_lines))

        note_text = "" if target_rect is not None else "※切る牌は手で追加した牌のため、画像上の赤枠はありません"
        self._update_vr_board(
            headline=headline,
            subtitle=f"{_format_shanten(analysis.current_shanten)} → 切ったあと {_format_shanten(best.shanten_after)} ／ 受け入れ：{best.ukeire_count}枚",
            hand_rects=hand_rects,
            discard_rects=discard_rects,
            call_highlights=call_highlights,
            accent_color=DISCARD_RED,
            note_text=note_text,
        )

    def _on_close(self) -> None:
        self._cancel_auto_scan()
        self._close_sub_windows()
        self.vr_overlay.disconnect()
        self.root.destroy()


def main() -> None:
    enable_windows_dpi_awareness()
    root = tk.Tk()
    MahjongAssistVRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
