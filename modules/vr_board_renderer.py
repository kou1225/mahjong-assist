"""VR内に浮かべる案内板（文字＋手牌画像＋赤い枠）を描画するモジュール。"""

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BOARD_WIDTH = 1024
BOARD_HEIGHT = 380

DEFAULT_BG_RGBA = (18, 22, 30, 238)
PANEL_BG_RGBA = (30, 36, 48, 235)
DISCARD_RED = "#ff2424"
TEXT_WHITE = "#f4f6fa"
TEXT_SUB = "#d2dbe8"

_FONT_CANDIDATES_BOLD = (
    "meiryob.ttc",
    "YuGothB.ttc",
    "msgothic.ttc",
    "meiryo.ttc",
)
_FONT_CANDIDATES_REGULAR = (
    "meiryo.ttc",
    "YuGothM.ttc",
    "YuGothR.ttc",
    "msgothic.ttc",
)

_FONT_PATH_CACHE: dict[bool, Optional[Path]] = {}


def _find_japanese_font_path(bold: bool) -> Optional[Path]:
    """Windows標準フォルダから日本語フォントを探す。"""
    if bold in _FONT_PATH_CACHE:
        return _FONT_PATH_CACHE[bold]

    windir = os.environ.get("WINDIR", "")
    fonts_dir = Path(windir) / "Fonts" if windir else Path("Fonts")
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR

    found: Optional[Path] = None
    if fonts_dir.is_dir():
        for name in candidates:
            cand = fonts_dir / name
            if cand.is_file():
                found = cand
                break
    _FONT_PATH_CACHE[bold] = found
    return found


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _find_japanese_font_path(bold=bold)
    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=max(10, int(size)))
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=max(10, int(size)))
    except TypeError:
        return ImageFont.load_default()


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            r = int(cleaned[0:2], 16)
            g = int(cleaned[2:4], 16)
            b = int(cleaned[4:6], 16)
            return (r, g, b, alpha)
        except ValueError:
            pass
    return (255, 64, 64, alpha)


def _brighten_for_dark_bg(hex_color: str) -> str:
    """暗いVRボード上で文字が沈まないように明るい色へ寄せる。"""
    low = hex_color.strip().lower()
    mapping = {
        "#d00000": "#ff5252",
        "#c01c28": "#ff5c67",
        "#1c71d8": "#6cb2ff",
        "#1a5fb4": "#6cb2ff",
        "#26a269": "#5ae39b",
        "#e61980": "#ff6eb8",
        "#c64600": "#ffaa5c",
        "#1f2328": "#f4f6fa",
    }
    return mapping.get(low, hex_color)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def _fit_single_line_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    start_size: int,
    min_size: int = 22,
    bold: bool = True,
) -> ImageFont.ImageFont:
    size = start_size
    while size >= min_size:
        font = _load_font(size, bold=bold)
        if _text_width(draw, text, font) <= max_width:
            return font
        size -= 2
    return _load_font(min_size, bold=bold)


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        cur = ""
        for ch in para:
            trial = cur + ch
            if cur and _text_width(draw, trial, font) > max_width:
                lines.append(cur)
                if len(lines) >= max_lines:
                    return lines
                cur = ch
            else:
                cur = trial
        if cur:
            lines.append(cur)
            if len(lines) >= max_lines:
                return lines
    return lines


def _crop_hand_box(
    frame_bgr: np.ndarray,
    hand_rects: list[tuple[int, int, int, int]],
) -> Optional[tuple[int, int, int, int]]:
    img_h, img_w = frame_bgr.shape[:2]
    valid: list[tuple[int, int, int, int]] = []
    for x, y, w, h in hand_rects:
        if w > 4 and h > 4:
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(img_w, int(x + w))
            y2 = min(img_h, int(y + h))
            if x2 > x1 and y2 > y1:
                valid.append((x1, y1, x2, y2))
    if not valid:
        return None

    min_x = min(r[0] for r in valid)
    min_y = min(r[1] for r in valid)
    max_x = max(r[2] for r in valid)
    max_y = max(r[3] for r in valid)

    avg_w = sum(r[2] - r[0] for r in valid) / len(valid)
    avg_h = sum(r[3] - r[1] for r in valid) / len(valid)
    pad_x = max(12, int(round(avg_w * 0.35)))
    pad_top = max(26, int(round(avg_h * 0.42)))  # 赤枠上の「切る」ラベル余白
    pad_bottom = max(12, int(round(avg_h * 0.22)))

    cx1 = max(0, min_x - pad_x)
    cy1 = max(0, min_y - pad_top)
    cx2 = min(img_w, max_x + pad_x)
    cy2 = min(img_h, max_y + pad_bottom)
    return (cx1, cy1, cx2, cy2)


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    bg_rgba: tuple[int, int, int, int],
    font: ImageFont.ImageFont,
    area_box: tuple[int, int, int, int],
) -> None:
    if not text:
        return
    ax1, ay1, ax2, ay2 = area_box
    tb = draw.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    pad_x = 8
    pad_y = 3
    bw = tw + pad_x * 2
    bh = th + pad_y * 2

    bx1 = max(ax1 + 2, min(ax2 - bw - 2, x))
    by1 = y - bh - 3
    if by1 < ay1 + 2:
        by1 = min(ay2 - bh - 2, y + 4)
    draw.rounded_rectangle(
        (bx1, by1, bx1 + bw, by1 + bh),
        radius=5,
        fill=bg_rgba,
    )
    draw.text((bx1 + pad_x - tb[0], by1 + pad_y - tb[1]), text, font=font, fill="#ffffff")


def render_vr_board(
    headline: str,
    subtitle: str = "",
    frame_bgr: Optional[np.ndarray] = None,
    hand_rects: Optional[list[tuple[int, int, int, int]]] = None,
    discard_rects: Optional[list[tuple[int, int, int, int]]] = None,
    call_highlights: Optional[list[tuple[tuple[int, int, int, int], str, str]]] = None,
    accent_color: str = DISCARD_RED,
    note_text: str = "",
    width: int = BOARD_WIDTH,
    height: int = BOARD_HEIGHT,
) -> Image.Image:
    """VRオーバーレイ用の案内板画像（RGBA）を生成する。

    Args:
        headline: 一番目立つ見出し（例：「今切るべき牌：九萬（9マン）」）
        subtitle: 2行目の短い説明（例：向聴数・受け入れ枚数など）
        frame_bgr: 元の画面キャプチャ（BGR）。手牌の切り抜きに使う。
        hand_rects: 手牌すべての矩形 (x, y, w, h)（frame_bgr 座標）。
        discard_rects: 赤枠で囲む切る牌の矩形 (x, y, w, h)（frame_bgr 座標）。
        call_highlights: 鳴き候補の強調リスト [(rect, hex_color, badge_text), ...]。
        accent_color: 板の枠線・見出しのアクセント色。
        note_text: 手牌画像がないときや手動追加時の補足メモ。
        width: 出力画像の幅（px）。
        height: 出力画像の高さ（px）。
    """
    board = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(board)

    border_rgba = _hex_to_rgba(accent_color, 255)
    headline_color = _brighten_for_dark_bg(accent_color)

    # 外枠・背景
    draw.rounded_rectangle(
        (2, 2, width - 3, height - 3),
        radius=18,
        fill=DEFAULT_BG_RGBA,
        outline=border_rgba,
        width=5,
    )

    margin_x = 28
    inner_w = width - margin_x * 2

    # 1. 見出し
    title_text = (headline or "待機中").strip()
    title_font = _fit_single_line_font(draw, title_text, inner_w, start_size=40, min_size=24, bold=True)
    title_bbox = draw.textbbox((0, 0), title_text, font=title_font)
    title_y = 18 - title_bbox[1]
    draw.text((margin_x, title_y), title_text, font=title_font, fill=headline_color)
    cur_y = 18 + (title_bbox[3] - title_bbox[1]) + 10

    # 2. サブ説明（最大2行）
    sub_font = _load_font(20, bold=False)
    if subtitle.strip():
        sub_lines = _wrap_text(draw, subtitle, sub_font, inner_w, max_lines=2)
        for line in sub_lines:
            sb = draw.textbbox((0, 0), line, font=sub_font)
            draw.text((margin_x, cur_y - sb[1]), line, font=sub_font, fill=TEXT_SUB)
            cur_y += (sb[3] - sb[1]) + 6
    else:
        cur_y += 6

    # 3. 手牌画像エリア
    area_x1 = margin_x
    area_y1 = max(cur_y + 6, 108)
    area_x2 = width - margin_x
    area_y2 = height - 22
    area_w = max(1, area_x2 - area_x1)
    area_h = max(1, area_y2 - area_y1)

    draw.rounded_rectangle(
        (area_x1, area_y1, area_x2, area_y2),
        radius=12,
        fill=PANEL_BG_RGBA,
        outline=(78, 92, 114, 220),
        width=2,
    )

    all_rects: list[tuple[int, int, int, int]] = list(hand_rects or [])
    if discard_rects:
        all_rects.extend(discard_rects)
    if call_highlights:
        all_rects.extend(item[0] for item in call_highlights)

    crop_box = _crop_hand_box(frame_bgr, all_rects) if (frame_bgr is not None and all_rects) else None

    if frame_bgr is not None and crop_box is not None:
        cx1, cy1, cx2, cy2 = crop_box
        crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb).convert("RGBA")

        src_w, src_h = crop_pil.size
        pad_in = 12
        avail_w = max(1, area_w - pad_in * 2)
        avail_h = max(1, area_h - pad_in * 2)
        scale = min(avail_w / src_w, avail_h / src_h)
        dst_w = max(1, int(round(src_w * scale)))
        dst_h = max(1, int(round(src_h * scale)))

        resized = crop_pil.resize((dst_w, dst_h), Image.Resampling.LANCZOS)
        paste_x = area_x1 + (area_w - dst_w) // 2
        paste_y = area_y1 + (area_h - dst_h) // 2
        board.alpha_composite(resized, dest=(paste_x, paste_y))

        draw = ImageDraw.Draw(board)
        badge_font = _load_font(18, bold=True)
        clip_box = (area_x1, area_y1, area_x2, area_y2)

        def _map_rect(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            rx, ry, rw, rh = rect
            mx1 = paste_x + int(round((rx - cx1) * scale))
            my1 = paste_y + int(round((ry - cy1) * scale))
            mx2 = paste_x + int(round((rx + rw - cx1) * scale))
            my2 = paste_y + int(round((ry + rh - cy1) * scale))
            return (mx1, my1, mx2, my2)

        # 鳴き候補の色枠（ポン＝青・チー＝緑・カン＝ピンク）
        if call_highlights:
            for rect, hex_color, badge_label in call_highlights:
                mx1, my1, mx2, my2 = _map_rect(rect)
                rgba = _hex_to_rgba(hex_color, 255)
                draw.rectangle((mx1 - 3, my1 - 3, mx2 + 3, my2 + 3), outline=rgba, width=5)
                if badge_label:
                    _draw_badge(draw, badge_label, mx1 - 3, my1 - 3, rgba, badge_font, clip_box)

        # 切る牌の赤い枠（いちばん目立つように最後に重ねる）
        if discard_rects:
            red_rgba = _hex_to_rgba(DISCARD_RED, 255)
            for rect in discard_rects:
                mx1, my1, mx2, my2 = _map_rect(rect)
                draw.rectangle((mx1 - 5, my1 - 5, mx2 + 5, my2 + 5), outline=(255, 255, 255, 235), width=2)
                draw.rectangle((mx1 - 3, my1 - 3, mx2 + 3, my2 + 3), outline=red_rgba, width=6)
                _draw_badge(draw, "切る", mx1 - 3, my1 - 3, red_rgba, badge_font, clip_box)

        if note_text.strip():
            note_font = _load_font(16, bold=False)
            nb = draw.textbbox((0, 0), note_text, font=note_font)
            nw = nb[2] - nb[0]
            nh = nb[3] - nb[1]
            draw.rounded_rectangle(
                (area_x2 - nw - 22, area_y2 - nh - 14, area_x2 - 8, area_y2 - 6),
                radius=6,
                fill=(18, 22, 30, 220),
            )
            draw.text(
                (area_x2 - nw - 15 - nb[0], area_y2 - nh - 10 - nb[1]),
                note_text,
                font=note_font,
                fill=TEXT_WHITE,
            )
    else:
        placeholder = note_text.strip() or "読み取った手牌の画像がここに表示されます（切る牌に赤い枠が付きます）"
        ph_font = _load_font(22, bold=False)
        ph_lines = _wrap_text(draw, placeholder, ph_font, area_w - 40, max_lines=3)
        line_heights = [draw.textbbox((0, 0), ln, font=ph_font) for ln in ph_lines]
        total_h = sum(b[3] - b[1] for b in line_heights) + max(0, len(ph_lines) - 1) * 10
        py = area_y1 + (area_h - total_h) // 2
        for line, bb in zip(ph_lines, line_heights):
            lw = bb[2] - bb[0]
            px = area_x1 + (area_w - lw) // 2 - bb[0]
            draw.text((px, py - bb[1]), line, font=ph_font, fill=TEXT_SUB)
            py += (bb[3] - bb[1]) + 10

    return board
