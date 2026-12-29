"""
===========================================================================
  VIRTUAL HAND STRING BUILDER - Buat, Tarik & Petik Senarmu Sendiri!
  Layar diawali kosong tanpa garis:
  1. BUAT SENAR : Cubit (Jempol + Telunjuk) di ruang kosong, tarik, lepas!
                  (Bisa juga cubit 2 tangan barengan lalu tarik menjauh!)
  2. PETIK SENAR: Sapukan jari melewati senar yang sudah kamu buat, ATAU
                  cubit tepat di senarnya, tarik melengkung, lalu lepas!
===========================================================================
Kontrol Keyboard (saat klik jendela kamera):
  [Z] Undo (Hapus senar terakhir yang dibuat)
  [C] atau [R] Clear / Reset semua senar (kembali kosong)
  [S] Ubah ukuran layar kamera (Kecil / Sedang / Besar - pas buat pamer kodingan)
  [T] Toggle Always-on-Top (Jendela kamera tetap melayang di atas VS Code)
  [Q] atau [ESC] Keluar aplikasi
"""

from __future__ import annotations
import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import math
import time
import traceback
import cv2
import mediapipe as mp
import numpy as np

from sound_engine import PluckSoundEngine
from string_physics import DraftString, ElasticString, ParticleSystem, PluckEvent

WINDOW_NAME = "Hand String Harp - Buat & Petik Senar"

WINDOW_SIZES: list[tuple[int, int]] = [
    (560, 385),  # Compact
    (680, 465),  # Medium (default)
    (860, 580),  # Large
]

NEON_PALETTE: list[tuple[int, int, int]] = [
    (255, 215, 70),   # Cyan Electric
    (210, 250, 110),  # Mint Neon
    (120, 240, 160),  # Emerald Glow
    (90, 215, 255),   # Golden Amber
    (110, 150, 255),  # Sunset Coral
    (235, 130, 255),  # Violet Pink
]

# Tangga nada pentatonik: senar panjang = nada bass rendah, senar pendek = nada harpa tinggi!
HARP_SCALE_LOW_TO_HIGH = [
    "C3", "D3", "E3", "G3", "A3",
    "C4", "D4", "E4", "G4", "A4",
    "C5", "D5", "E5", "G5",
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGERTIP_IDS = (4, 8, 12, 16, 20)


def length_to_note(length_px: float, win_w: float) -> str:
    """Menentukan nada senar otomatis dari panjang tarikan (panjang = bass, pendek = treble)."""
    min_len = 60.0
    max_len = max(180.0, win_w * 0.82)
    ratio = float(np.clip((length_px - min_len) / (max_len - min_len), 0.0, 1.0))
    # Balik rasio: ratio 1.0 (panjang) -> indeks 0 (C3), ratio 0.0 (pendek) -> indeks akhir (G5)
    pitch_idx = int(round((1.0 - ratio) * (len(HARP_SCALE_LOW_TO_HIGH) - 1)))
    pitch_idx = int(np.clip(pitch_idx, 0, len(HARP_SCALE_LOW_TO_HIGH) - 1))
    return HARP_SCALE_LOW_TO_HIGH[pitch_idx]


class HandTrackerSmoother:
    """Penghalus koordinat landmark tangan (EMA) & detektor awal cubitan (just_pinched)."""

    def __init__(self, alpha: float = 0.65) -> None:
        self.alpha = alpha
        self.smoothed: dict[int, np.ndarray] = {}
        self.pinch_state: dict[int, bool] = {}

    def process(
        self, results: object, width: int, height: int
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, tuple[bool, tuple[float, float]]],
        set[int],
        dict[tuple[int, int], tuple[float, float]],
    ]:
        active_hands: dict[int, np.ndarray] = {}
        pinches: dict[int, tuple[bool, tuple[float, float]]] = {}
        just_pinched: set[int] = set()
        fingertips: dict[tuple[int, int], tuple[float, float]] = {}

        multi_lms = getattr(results, "multi_hand_landmarks", None)
        multi_handed = getattr(results, "multi_handedness", None)

        if not multi_lms:
            self.smoothed.clear()
            self.pinch_state.clear()
            return active_hands, pinches, just_pinched, fingertips

        used_ids: set[int] = set()
        for idx, hand_lms in enumerate(multi_lms):
            hid = idx
            if multi_handed and idx < len(multi_handed):
                label = multi_handed[idx].classification[0].label
                preferred = 0 if label == "Left" else 1
                hid = preferred if preferred not in used_ids else (1 - preferred)
            used_ids.add(hid)

            raw_pts = np.array(
                [[lm.x * width, lm.y * height] for lm in hand_lms.landmark],
                dtype=np.float64,
            )

            if hid in self.smoothed:
                pts = self.alpha * raw_pts + (1.0 - self.alpha) * self.smoothed[hid]
            else:
                pts = raw_pts
            self.smoothed[hid] = pts
            active_hands[hid] = pts

            palm_size = float(np.hypot(pts[9, 0] - pts[0, 0], pts[9, 1] - pts[0, 1]))
            palm_size = float(np.clip(palm_size, 42.0, 185.0))

            thumb_pt = pts[4]
            index_pt = pts[8]
            pinch_dist = float(np.hypot(thumb_pt[0] - index_pt[0], thumb_pt[1] - index_pt[1]))
            was_pinching = self.pinch_state.get(hid, False)

            if was_pinching:
                is_pinching = pinch_dist < (0.60 * palm_size)
            else:
                is_pinching = pinch_dist < (0.43 * palm_size)

            if is_pinching and not was_pinching:
                just_pinched.add(hid)
            self.pinch_state[hid] = is_pinching

            mid_pt = (
                float(0.5 * (thumb_pt[0] + index_pt[0])),
                float(0.5 * (thumb_pt[1] + index_pt[1])),
            )
            pinches[hid] = (is_pinching, mid_pt)

            for tip_id in FINGERTIP_IDS:
                fingertips[(hid, tip_id)] = (float(pts[tip_id, 0]), float(pts[tip_id, 1]))

        for old_id in list(self.smoothed.keys()):
            if old_id not in active_hands:
                del self.smoothed[old_id]
                self.pinch_state.pop(old_id, None)

        return active_hands, pinches, just_pinched, fingertips


def get_action_buttons(width: int) -> dict[str, tuple[int, int, int, int]]:
    """Koordinat tombol virtual [UNDO] dan [RESET] di layar (bisa dicubit tanpa sentuh keyboard)."""
    return {
        "undo": (width - 178, 48, width - 98, 78),
        "clear": (width - 90, 48, width - 10, 78),
    }


def point_in_rect(pt: tuple[float, float], rect: tuple[int, int, int, int]) -> bool:
    x, y = pt
    x1, y1, x2, y2 = rect
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def draw_futuristic_hands(
    frame: np.ndarray,
    glow_canvas: np.ndarray,
    hands: dict[int, np.ndarray],
    pinches: dict[int, tuple[bool, tuple[float, float]]],
) -> None:
    """Menggambar kerangka tangan minimalis AR & indikator cubitan."""
    for hid, pts in hands.items():
        for i, j in HAND_CONNECTIONS:
            p1 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
            p2 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
            cv2.line(frame, p1, p2, (180, 160, 120), 1, cv2.LINE_AA)

        for idx in range(21):
            p = (int(round(pts[idx, 0])), int(round(pts[idx, 1])))
            if idx in FINGERTIP_IDS:
                cv2.circle(glow_canvas, p, 7, (255, 220, 100), -1, cv2.LINE_AA)
                cv2.circle(frame, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, p, 2, (220, 210, 190), -1, cv2.LINE_AA)

        is_pinching, mid_pt = pinches[hid]
        p_thumb = (int(round(pts[4, 0])), int(round(pts[4, 1])))
        p_index = (int(round(pts[8, 0])), int(round(pts[8, 1])))
        pmid = (int(round(mid_pt[0])), int(round(mid_pt[1])))

        if is_pinching:
            cv2.line(glow_canvas, p_thumb, p_index, (140, 255, 190), 5, cv2.LINE_AA)
            cv2.circle(glow_canvas, pmid, 13, (140, 255, 190), 3, cv2.LINE_AA)
            cv2.circle(frame, pmid, 5, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            dist = math.hypot(p_thumb[0] - p_index[0], p_thumb[1] - p_index[1])
            if dist < 95.0:
                cv2.line(frame, p_thumb, p_index, (200, 230, 255), 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    num_strings: int,
    has_drafts: bool,
    last_note: str,
    note_flash: float,
    fps: float,
    topmost: bool,
) -> None:
    """Menggambar panel informasi minimalis & tombol virtual [UNDO] / [RESET]."""
    h, w = frame.shape[:2]
    hud_overlay = frame.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, 40), (18, 18, 24), -1)
    cv2.rectangle(hud_overlay, (0, h - 28), (w, h), (18, 18, 24), -1)

    buttons = get_action_buttons(w)
    if num_strings > 0:
        for key, (x1, y1, x2, y2) in buttons.items():
            bg = (45, 55, 70) if key == "undo" else (45, 40, 80)
            cv2.rectangle(hud_overlay, (x1, y1), (x2, y2), bg, -1)

    cv2.addWeighted(hud_overlay, 0.68, frame, 0.32, 0, frame)

    cv2.putText(
        frame,
        f"CUSTOM STRING HARP ({num_strings} Senar)",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 230, 130),
        2,
        cv2.LINE_AA,
    )

    if last_note:
        badge_color = (
            int(130 + 125 * note_flash),
            int(210 + 45 * note_flash),
            255,
        )
        cv2.putText(
            frame,
            f"Nada: {last_note}",
            (w // 2 - 25, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            badge_color,
            2,
            cv2.LINE_AA,
        )

    pin_txt = "PIN:ON" if topmost else "PIN:OFF"
    cv2.putText(
        frame,
        f"{pin_txt} | {int(fps)} FPS",
        (w - 135, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (200, 215, 225),
        1,
        cv2.LINE_AA,
    )

    # Gambar border & teks tombol virtual [UNDO] dan [RESET] jika sudah ada senar
    if num_strings > 0:
        ux1, uy1, ux2, uy2 = buttons["undo"]
        cx1, cy1, cx2, cy2 = buttons["clear"]
        cv2.rectangle(frame, (ux1, uy1), (ux2, uy2), (170, 210, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, "UNDO [Z]", (ux1 + 10, uy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 245, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (150, 160, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "RESET [C]", (cx1 + 8, cy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 235, 255), 1, cv2.LINE_AA)

    if num_strings == 0 and not has_drafts:
        hint = "Layar kosong: CUBIT & TARIK di udara utk membuat senar sendiri! | [S] Size [Q] Quit"
    else:
        hint = "Cubit di ruang kosong = BUAT senar baru | Sapu jari / cubit senar = PETIK! | [Z] Undo [C] Reset"

    cv2.putText(
        frame,
        hint,
        (12, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (215, 225, 235),
        1,
        cv2.LINE_AA,
    )


def position_floating_window(win_w: int, win_h: int, topmost: bool = True) -> None:
    """Menempatkan jendela kamera melayang di pojok kanan bawah agar kodingan VS Code tetap terlihat."""
    pos_x, pos_y = 680, 250
    try:
        from screeninfo import get_monitors

        monitors = get_monitors()
        if monitors:
            m = monitors[0]
            pos_x = max(40, m.x + m.width - win_w - 36)
            pos_y = max(40, m.y + m.height - win_h - 78)
    except Exception:
        pass

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
    cv2.moveWindow(WINDOW_NAME, pos_x, pos_y)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1.0 if topmost else 0.0)
    except Exception:
        pass


def process_string_interactions(
    dt: float,
    win_w: int,
    strings: list[ElasticString],
    drafts: list[DraftString],
    ui_busy_hands: set[int],
    pinches: dict[int, tuple[bool, tuple[float, float]]],
    just_pinched: set[int],
    fingertips: dict[tuple[int, int], tuple[float, float]],
    next_string_id: int,
) -> tuple[list[PluckEvent], list[ElasticString], int]:
    """
    Mengelola pembuatan senar baru (saat cubit di ruang kosong),
    penarikan senar yang sudah ada, tombol virtual, dan petikan jari.
    """
    events: list[PluckEvent] = []
    newly_created: list[ElasticString] = []

    # Bersihkan tangan tombol UI jika sudah melepas cubitan
    for hid in list(ui_busy_hands):
        if hid not in pinches or not pinches[hid][0]:
            ui_busy_hands.discard(hid)

    buttons = get_action_buttons(win_w)

    # 1. Proses awal cubitan baru (just_pinched)
    for hid in sorted(just_pinched):
        _, pinch_pt = pinches[hid]

        # Cek klik cubit pada tombol virtual [UNDO] / [RESET] di layar
        if strings:
            if point_in_rect(pinch_pt, buttons["undo"]):
                removed = strings.pop()
                mx = 0.5 * float(removed.pt_a[0] + removed.pt_b[0])
                my = 0.5 * float(removed.pt_a[1] + removed.pt_b[1])
                events.append(PluckEvent(removed.note, 0.20, mx, my, removed.base_color))
                ui_busy_hands.add(hid)
                continue
            if point_in_rect(pinch_pt, buttons["clear"]):
                strings.clear()
                ui_busy_hands.add(hid)
                continue

        # Cek apakah cubitan mengenai senar yang SUDAH ADA -> Tarik senar tersebut!
        closest_str: ElasticString | None = None
        closest_dist = ElasticString.GRAB_RADIUS
        for s in strings:
            if s.grabbed_by_hand is not None:
                continue
            u, v, _ = s.project_point(pinch_pt)
            if 0.06 <= u <= 0.94 and abs(v) <= closest_dist:
                closest_dist = abs(v)
                closest_str = s

        if closest_str is not None:
            closest_str.start_grab(hid, pinch_pt)
            continue

        # Cubitan di RUANG KOSONG -> Buat / Tarik senar baru!
        # Jika tangan satunya sedang menarik senar baru, langsung hubungkan kedua tangan!
        joined_two_hand = False
        for d in drafts:
            if d.hand_a is None and d.hand_b is not None and d.hand_b != hid:
                d.hand_a = hid
                d.pt_a = np.array(pinch_pt, dtype=np.float64)
                joined_two_hand = True
                break

        if not joined_two_hand:
            color = NEON_PALETTE[next_string_id % len(NEON_PALETTE)]
            drafts.append(
                DraftString(
                    pt_a=np.array(pinch_pt, dtype=np.float64),
                    pt_b=np.array(pinch_pt, dtype=np.float64),
                    color=color,
                    hand_b=hid,
                )
            )

    # 2. Update senar baru yang sedang ditarik (DraftString)
    finished_drafts: list[tuple[DraftString, list[int]]] = []
    for d in drafts:
        released_hands: list[int] = []
        if d.hand_a is not None:
            if d.hand_a in pinches and pinches[d.hand_a][0]:
                d.pt_a = np.array(pinches[d.hand_a][1], dtype=np.float64)
            else:
                released_hands.append(d.hand_a)
                d.hand_a = None

        if d.hand_b is not None:
            if d.hand_b in pinches and pinches[d.hand_b][0]:
                d.pt_b = np.array(pinches[d.hand_b][1], dtype=np.float64)
            else:
                released_hands.append(d.hand_b)
                d.hand_b = None

        if d.hand_a is None and d.hand_b is None:
            finished_drafts.append((d, released_hands))

    for d, rel_hands in finished_drafts:
        drafts[:] = [x for x in drafts if x is not d]
        if d.is_valid():
            note = length_to_note(d.length(), float(win_w))
            new_str = ElasticString(
                string_id=next_string_id,
                note=note,
                pt_a=(float(d.pt_a[0]), float(d.pt_a[1])),
                pt_b=(float(d.pt_b[0]), float(d.pt_b[1])),
                color=d.color,
            )
            for rh in rel_hands:
                new_str.suppress_hand(rh, 0.25)
            next_string_id += 1
            strings.append(new_str)
            newly_created.append(new_str)

    # 3. Kumpulkan tangan yang sedang sibuk (menggambar senar / mencubit senar / klik tombol)
    busy_hands: set[int] = set(ui_busy_hands)
    for d in drafts:
        if d.hand_a is not None:
            busy_hands.add(d.hand_a)
        if d.hand_b is not None:
            busy_hands.add(d.hand_b)
    for s in strings:
        if s.grabbed_by_hand is not None:
            busy_hands.add(s.grabbed_by_hand)

    # 4. Update fisika & petikan semua senar yang sudah dipasang
    for s in strings:
        events.extend(s.update(dt, pinches, fingertips, busy_hands))

    return events, newly_created, next_string_id


def main() -> None:
    print("Menyiapkan Synthesizer Suara Petikan Senar...")
    sound = PluckSoundEngine()

    print("Membuka Kamera & MediaPipe Hand Tracking...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Kamera webcam tidak ditemukan atau sedang dipakai aplikasi lain!")
        sound.cleanup()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_hands = mp.solutions.hands
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    size_idx = 1
    win_w, win_h = WINDOW_SIZES[size_idx]
    topmost = True
    position_floating_window(win_w, win_h, topmost=topmost)

    # Layar diawali KOSONG tanpa senar - user yang membuat senarnya sendiri!
    strings: list[ElasticString] = []
    drafts: list[DraftString] = []
    ui_busy_hands: set[int] = set()
    next_string_id = 0

    tracker = HandTrackerSmoother(alpha=0.65)
    particles = ParticleSystem()

    last_note = ""
    note_flash = 0.0
    prev_time = time.perf_counter()
    fps = 60.0

    print("Siap! Layar kosong - Cubit & tarik di udara untuk membuat senarmu sendiri!")
    read_failures = 0

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                read_failures += 1
                if read_failures > 60:
                    print("[Warning] Stream kamera terputus, mencoba membuka ulang kamera...")
                    cap.release()
                    time.sleep(0.2)
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        print("[Error] Kamera tidak merespons.")
                        break
                    read_failures = 0
                cv2.waitKey(10)
                continue
            read_failures = 0

            try:
                now = time.perf_counter()
                dt = float(np.clip(now - prev_time, 0.001, 0.05))
                prev_time = now
                fps = 0.90 * fps + 0.10 * (1.0 / dt)

                frame = cv2.flip(raw_frame, 1)
                frame = cv2.resize(frame, (win_w, win_h), interpolation=cv2.INTER_LINEAR)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands_detector.process(rgb)

                frame = cv2.convertScaleAbs(frame, alpha=0.80, beta=-6)
                glow_canvas = np.zeros_like(frame)

                hands, pinches, just_pinched, fingertips = tracker.process(results, win_w, win_h)

                all_events, newly_created, next_string_id = process_string_interactions(
                    dt=dt,
                    win_w=win_w,
                    strings=strings,
                    drafts=drafts,
                    ui_busy_hands=ui_busy_hands,
                    pinches=pinches,
                    just_pinched=just_pinched,
                    fingertips=fingertips,
                    next_string_id=next_string_id,
                )

                # Efek suara lembut & percikan di kedua ujung saat senar baru dikunci di udara
                for ns in newly_created:
                    pan_x = float(0.5 * (ns.pt_a[0] + ns.pt_b[0])) / max(float(win_w), 1.0)
                    sound.play_pluck(ns.note, strength=0.30, pan_x=pan_x)
                    particles.emit_pluck(float(ns.pt_a[0]), float(ns.pt_a[1]), 0.45, ns.base_color)
                    particles.emit_pluck(float(ns.pt_b[0]), float(ns.pt_b[1]), 0.45, ns.base_color)
                    last_note = ns.note
                    note_flash = 0.8

                # Efek suara & partikel saat senar dipetik
                for ev in all_events:
                    pan_x = ev.x / max(float(win_w), 1.0)
                    sound.play_pluck(ev.note, strength=ev.strength, pan_x=pan_x)
                    particles.emit_pluck(ev.x, ev.y, ev.strength, ev.color)
                    last_note = ev.note
                    note_flash = 1.0

                note_flash = max(0.0, note_flash - 2.2 * dt)

                draw_futuristic_hands(frame, glow_canvas, hands, pinches)

                for d in drafts:
                    preview_note = length_to_note(d.length(), float(win_w))
                    d.draw(frame, glow_canvas, preview_note)

                for s in strings:
                    s.draw_glow(glow_canvas)
                particles.update_and_draw(dt, glow_canvas, frame)

                cv2.addWeighted(frame, 1.0, glow_canvas, 0.55, 0, frame)

                for s in strings:
                    s.draw_core(frame, show_labels=True)

                draw_hud(frame, len(strings), len(drafts) > 0, last_note, note_flash, fps, topmost)
                cv2.imshow(WINDOW_NAME, frame)
            except Exception:
                traceback.print_exc()

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("z"), ord("Z")):
                if strings:
                    strings.pop()
            elif key in (ord("c"), ord("C"), ord("r"), ord("R")):
                strings.clear()
                drafts.clear()
            elif key in (ord("s"), ord("S")):
                old_w, old_h = win_w, win_h
                size_idx = (size_idx + 1) % len(WINDOW_SIZES)
                win_w, win_h = WINDOW_SIZES[size_idx]
                sx, sy = win_w / float(old_w), win_h / float(old_h)
                for s in strings:
                    s.rescale(sx, sy)
                drafts.clear()
                position_floating_window(win_w, win_h, topmost=topmost)
            elif key in (ord("t"), ord("T")):
                topmost = not topmost
                try:
                    cv2.setWindowProperty(
                        WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1.0 if topmost else 0.0
                    )
                except Exception:
                    pass

            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        hands_detector.close()
        cap.release()
        cv2.destroyAllWindows()
        sound.cleanup()


if __name__ == "__main__":
    main()
