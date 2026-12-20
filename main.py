"""麻雀アシスト（オフライン練習専用）のメイン画面。"""

import ctypes
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

from modules.discard_calculator import DiscardAnalysis, calculate_best_discard
from modules.overlay_window import RedFrameOverlay
from modules.screen_capture import capture_primary_screen
from modules.tile_recognizer import HandReading, recognize_hand
from modules.tile_register_ui import TileRegisterWindow
from tiles import ALL_TILES, TILE_BY_LABEL, code_to_label, index_34_to_label

EXCLUDE_LABEL = "（除外する）"
if getattr(sys, "frozen", False):
    # exeにしたときは、exeと同じ場所の data フォルダに牌の画像を保存する
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "data" / "templates"
APP_VERSION = "v2"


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


def _format_shanten(shanten: int) -> str:
    if shanten <= -1:
        return "上がり（和了）"
    if shanten == 0:
        return "テンパイ（あと1枚で上がり！）"
    return f"{shanten}向聴（テンパイまであと{shanten}枚）"


class MahjongAssistApp:
    """メインウィンドウと5つの処理モジュールをつなぐクラス。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"麻雀アシスト（オフライン練習用） {APP_VERSION}")
        self.root.resizable(True, True)

        self.overlay = RedFrameOverlay(root)
        self.register_window: Optional[TileRegisterWindow] = None
        self.slots: list[HandSlot] = []
        self._reading_notes: list[str] = []
        self._register_was_shown = False
        self._tile_choices = [EXCLUDE_LABEL] + [tile.label for tile in ALL_TILES]

        self._build_ui()
        self._update_template_count()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        warning = tk.Label(
            self.root,
            text="※ オフライン・CPU対戦の練習専用です。オンライン対人戦では使わないでください。",
            fg="#c01c28",
            anchor="w",
            padx=12,
            pady=8,
        )
        warning.pack(fill="x")

        info_row = tk.Frame(self.root, padx=12, pady=2)
        info_row.pack(fill="x")
        self.template_count_label = tk.Label(info_row, text="", anchor="w")
        self.template_count_label.pack(side="left")

        btn_row = tk.Frame(self.root, padx=12, pady=8)
        btn_row.pack(fill="x")

        tk.Button(
            btn_row,
            text="牌の画像を登録する",
            command=self._open_register_window,
            padx=10,
            pady=6,
        ).pack(side="left", padx=(0, 8))

        self.scan_btn = tk.Button(
            btn_row,
            text="画面を読み取って計算する",
            command=self._start_scan_and_calculate,
            padx=10,
            pady=6,
        )
        self.scan_btn.pack(side="left", padx=(0, 8))

        tk.Button(
            btn_row,
            text="赤い枠を消す",
            command=self.overlay.hide,
            padx=10,
            pady=6,
        ).pack(side="left")

        # 手動修正エリア
        hand_frame = tk.LabelFrame(
            self.root,
            text="読み取った手牌（間違っていたら一覧から直せます）",
            padx=10,
            pady=8,
        )
        hand_frame.pack(fill="x", padx=12, pady=(0, 8))

        self.slots_container = tk.Frame(hand_frame)
        self.slots_container.pack(fill="x")
        self._render_slots()

        hand_btn_row = tk.Frame(hand_frame, pady=6)
        hand_btn_row.pack(fill="x")

        tk.Button(
            hand_btn_row,
            text="牌を1枚追加する",
            command=self._add_empty_slot,
            padx=10,
            pady=4,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            hand_btn_row,
            text="直した手牌で再計算する",
            command=self._recalculate_from_slots,
            padx=10,
            pady=4,
        ).pack(side="left")

        # 計算結果エリア
        result_frame = tk.LabelFrame(self.root, text="計算結果", padx=12, pady=10)
        result_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.result_text = tk.StringVar(
            value="① 先に「牌の画像を登録する」で牌を登録し、\n② 練習用ゲーム画面を開いた状態で「画面を読み取って計算する」を押してください。"
        )
        result_label = tk.Label(
            result_frame,
            textvariable=self.result_text,
            justify="left",
            anchor="nw",
            wraplength=760,
        )
        result_label.pack(fill="x")

    def _update_template_count(self) -> None:
        count = 0
        if TEMPLATES_DIR.exists():
            count = sum(1 for tile in ALL_TILES if (TEMPLATES_DIR / f"{tile.code}.png").exists())
        self.template_count_label.config(text=f"登録済みの牌：{count} / {len(ALL_TILES)} 種類")

    def _open_register_window(self) -> None:
        self.overlay.hide()
        if self.register_window is not None and self.register_window.winfo_exists():
            self.register_window.lift()
            self.register_window.focus_force()
            return
        self.register_window = TileRegisterWindow(
            self.root,
            TEMPLATES_DIR,
            on_saved_callback=self._update_template_count,
            on_before_capture=self.overlay.hide,
        )

    def _start_scan_and_calculate(self) -> None:
        if not TEMPLATES_DIR.exists() or not any(TEMPLATES_DIR.glob("*.png")):
            messagebox.showwarning(
                "牌の画像がまだありません",
                "先に「牌の画像を登録する」から、ゲームで使う牌の画像を登録してください。",
                parent=self.root,
            )
            return

        # 自分の画面・登録画面・前の赤い枠が写り込まないように一時的に隠す
        self.scan_btn.config(state="disabled")
        self.overlay.hide()
        self._register_was_shown = self._register_window_shown()
        if self._register_was_shown:
            self.register_window.withdraw()
        self.root.withdraw()
        self.root.after(300, self._do_scan_and_calculate)

    def _register_window_shown(self) -> bool:
        win = self.register_window
        try:
            return win is not None and bool(win.winfo_exists()) and win.state() != "withdrawn"
        except tk.TclError:
            return False

    def _do_scan_and_calculate(self) -> None:
        error_text: Optional[str] = None
        captured = None
        try:
            captured = capture_primary_screen()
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
                self.root.lift()
                self.root.focus_force()

        if not self.root.winfo_exists():
            return

        if error_text is not None or captured is None:
            self.scan_btn.config(state="normal")
            self.result_text.set(error_text or "画面の取り込みに失敗しました。")
            return

        # 読み取りは数秒かかることがあるので、画面が固まらないよう別の流れで行う
        self.result_text.set("画面から牌を読み取っています…（数秒かかることがあります）")
        result_box: dict[str, object] = {}

        def work() -> None:
            try:
                result_box["reading"] = recognize_hand(captured, TEMPLATES_DIR)
            except Exception as exc:  # 読み取り中の思わぬエラーも画面に出す
                result_box["error"] = exc

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        self._wait_for_reading(worker, result_box)

    def _wait_for_reading(self, worker: threading.Thread, result_box: dict) -> None:
        if not self.root.winfo_exists():
            return
        if worker.is_alive():
            self.root.after(100, self._wait_for_reading, worker, result_box)
            return
        self.scan_btn.config(state="normal")
        if "error" in result_box:
            self.result_text.set(f"画面の読み取りに失敗しました：{result_box['error']}")
            return
        reading = result_box.get("reading")
        if isinstance(reading, HandReading):
            self._show_reading(reading)

    def _show_reading(self, reading: HandReading) -> None:
        detected = reading.tiles
        self._reading_notes = self._make_reading_notes(reading)
        self.slots = [
            HandSlot(
                var=tk.StringVar(value=code_to_label(tile.code)),
                rect=(tile.x, tile.y, tile.width, tile.height),
            )
            for tile in detected
        ]
        self._render_slots()

        if not detected:
            self._reading_notes = []
            self.result_text.set(
                "画面から登録済みの牌が見つかりませんでした。\n"
                "・ゲームの画面がメインのモニターに映っているか\n"
                "・手牌の牌を登録してあるか\n"
                "を確かめてください。"
            )
            return

        self._recalculate_from_slots(keep_notes=True)

    @staticmethod
    def _make_reading_notes(reading: HandReading) -> list[str]:
        notes: list[str] = []
        if reading.side_tiles:
            notes.append(
                f"※手牌の右に離れて並んだ牌が {reading.side_tiles} 枚あったので、"
                "鳴いた牌とみなして外しました。"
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

    def _render_slots(self) -> None:
        for child in self.slots_container.winfo_children():
            child.destroy()

        if not self.slots:
            tk.Label(
                self.slots_container,
                text="まだ牌を読み取っていません。",
                fg="#5e5c64",
            ).grid(row=0, column=0, sticky="w", pady=4)
            return

        columns = 7
        for idx, slot in enumerate(self.slots):
            row = (idx // columns) * 2
            col = idx % columns
            suffix = "" if slot.rect is not None else "（手追加）"
            tk.Label(
                self.slots_container,
                text=f"{idx + 1}枚目{suffix}",
                anchor="w",
            ).grid(row=row, column=col, sticky="w", padx=3, pady=(4, 0))

            combo = ttk.Combobox(
                self.slots_container,
                textvariable=slot.var,
                values=self._tile_choices,
                state="readonly",
                width=14,
            )
            combo.grid(row=row + 1, column=col, padx=3, pady=(0, 4))

    def _add_empty_slot(self) -> None:
        self.slots.append(HandSlot(var=tk.StringVar(value=ALL_TILES[0].label), rect=None))
        self._render_slots()

    def _recalculate_from_slots(self, keep_notes: bool = False) -> None:
        self.overlay.hide()
        if not keep_notes:
            self._reading_notes = []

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

        analysis = calculate_best_discard(active_codes)
        self._show_analysis(analysis, active_rects)

    def _show_analysis(
        self,
        analysis: DiscardAnalysis,
        active_rects: list[Optional[tuple[int, int, int, int]]],
    ) -> None:
        if analysis.error_message is not None:
            self.result_text.set("\n".join([analysis.error_message, *self._reading_notes]))
            return

        if analysis.is_agari:
            self.result_text.set("今の状態：すでに上がり（和了）の形です！")
            return

        best = analysis.best_candidate
        if best is None:
            self.result_text.set("おすすめの切る牌が見つかりませんでした。")
            return

        useful_labels = [index_34_to_label(i) for i in best.useful_tile_indices]
        if len(useful_labels) > 8:
            useful_text = "・".join(useful_labels[:8]) + f" ほか{len(useful_labels) - 8}種"
        elif useful_labels:
            useful_text = "・".join(useful_labels)
        else:
            useful_text = "なし"

        lines = [
            f"今の状態：{_format_shanten(analysis.current_shanten)}",
            f"今切るべき牌：{code_to_label(best.tile_code)}",
            (
                f"切ったあと：{_format_shanten(best.shanten_after)} ／ "
                f"手が進む牌（受け入れ）：{best.ukeire_count}枚（{useful_text}）"
            ),
        ]

        if len(analysis.candidates) > 1:
            lines.append("")
            lines.append("その他の候補（上位）：")
            for rank, cand in enumerate(analysis.candidates[1:4], start=2):
                lines.append(
                    f"  {rank}. {code_to_label(cand.tile_code)}"
                    f"（切ったあと：{_format_shanten(cand.shanten_after)} ／ "
                    f"受け入れ：{cand.ukeire_count}枚）"
                )

        rect = active_rects[best.hand_slot_index]
        if rect is not None:
            x, y, w, h = rect
            self.overlay.show_rect(x, y, w, h)
        else:
            lines.append("")
            lines.append("※手で追加した牌のため、画面上の赤い枠は表示していません。")

        if self._reading_notes:
            lines.append("")
            lines.extend(self._reading_notes)

        self.result_text.set("\n".join(lines))

    def _on_close(self) -> None:
        self.overlay.destroy()
        self.root.destroy()


def main() -> None:
    enable_windows_dpi_awareness()
    root = tk.Tk()
    MahjongAssistApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
