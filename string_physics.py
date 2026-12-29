"""
Engine Fisika Benang Elastis, Pembuatan Senar Manual (Pinch & Drag),
Interaksi Tarik/Petik (Pinch-Pull & Finger Strum), dan Efek Partikel.
"""

from __future__ import annotations
import math
import time
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(eq=False)
class SparkParticle:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    life: float = 1.0
    decay: float = 2.6
    size: float = 3.5

    def update(self, dt: float) -> bool:
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= 0.92
        self.vy = self.vy * 0.92 + 140.0 * dt
        self.life -= self.decay * dt
        return self.life > 0.0


@dataclass(eq=False)
class ShockwaveRing:
    x: float
    y: float
    color: tuple[int, int, int]
    radius: float = 6.0
    max_radius: float = 58.0
    life: float = 1.0

    def update(self, dt: float) -> bool:
        self.radius += 165.0 * dt
        self.life = max(0.0, 1.0 - (self.radius / self.max_radius))
        return self.radius < self.max_radius


@dataclass(eq=False)
class PluckEvent:
    note: str
    strength: float
    x: float
    y: float
    color: tuple[int, int, int]


@dataclass(eq=False)
class DraftString:
    """
    Benang baru yang sedang ditarik/dibuat oleh user di udara sebelum dikunci menjadi senar.
    Mendukung pembuatan 1 tangan (tarik dari titik cubit awal) maupun 2 tangan (tarik kiri-kanan).
    """

    pt_a: np.ndarray
    pt_b: np.ndarray
    color: tuple[int, int, int]
    hand_b: int | None          # Tangan penarik ujung B
    hand_a: int | None = None   # Opsional: tangan kedua yang memegang ujung A
    min_length: float = 60.0

    def length(self) -> float:
        return float(np.hypot(self.pt_b[0] - self.pt_a[0], self.pt_b[1] - self.pt_a[1]))

    def is_valid(self) -> bool:
        return self.length() >= self.min_length

    def draw(self, frame: np.ndarray, glow_canvas: np.ndarray, preview_note: str) -> None:
        ax, ay = int(round(self.pt_a[0])), int(round(self.pt_a[1]))
        bx, by = int(round(self.pt_b[0])), int(round(self.pt_b[1]))
        dist = self.length()
        valid = dist >= self.min_length

        if valid:
            # Garis benang baru menyala terang siap dipasang
            cv2.line(glow_canvas, (ax, ay), (bx, by), self.color, 8, cv2.LINE_AA)
            cv2.line(frame, (ax, ay), (bx, by), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(glow_canvas, (ax, ay), 10, self.color, -1, cv2.LINE_AA)
            cv2.circle(glow_canvas, (bx, by), 10, self.color, -1, cv2.LINE_AA)
            cv2.circle(frame, (ax, ay), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (bx, by), 5, (255, 255, 255), -1, cv2.LINE_AA)

            mx, my = (ax + bx) // 2, (ay + by) // 2
            cv2.putText(
                frame,
                f"+ Senar {preview_note} (lepas utk pasang)",
                (max(10, mx - 85), max(55, my - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 255, 235),
                1,
                cv2.LINE_AA,
            )
        else:
            # Garis tipis saat tarikan masih terlalu pendek
            cv2.line(frame, (ax, ay), (bx, by), (160, 175, 190), 1, cv2.LINE_AA)
            cv2.circle(frame, (ax, ay), 4, self.color, -1, cv2.LINE_AA)
            cv2.circle(frame, (bx, by), 4, (210, 210, 210), 1, cv2.LINE_AA)
            if dist > 14.0:
                cv2.putText(
                    frame,
                    "Tarik lebih panjang...",
                    (bx + 10, by - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (190, 205, 220),
                    1,
                    cv2.LINE_AA,
                )


class ElasticString:
    """Representasi satu utas senar elastis yang dibuat user dan bisa ditarik/dipetik."""

    MAX_PULL_DIST = 160.0      # Batas tarikan cubitan sebelum benang lepas & berbunyi
    GRAB_RADIUS = 28.0         # Radius tangkap cubitan ke senar yang sudah ada
    HOOK_SNAP_DIST = 28.0      # Jarak lengkung saat jari menyapu/memetik langsung tanpa cubit

    def __init__(
        self,
        string_id: int,
        note: str,
        pt_a: tuple[float, float],
        pt_b: tuple[float, float],
        color: tuple[int, int, int],
    ) -> None:
        self.string_id = string_id
        self.note = note
        self.pt_a = np.array(pt_a, dtype=np.float64)
        self.pt_b = np.array(pt_b, dtype=np.float64)
        self.base_color = color

        # Status interaksi cubit-tarik (Pinch & Pull)
        self.grabbed_by_hand: int | None = None
        self.pull_u: float = 0.5
        self.pull_v: float = 0.0

        # Status sangkutan ujung jari saat memetik langsung (Swipe / Finger Pluck)
        self.hooked_finger: tuple[int, int] | None = None

        # Memori posisi jari frame sebelumnya untuk deteksi perpotongan garis benang
        self._prev_proj: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._cooldowns: dict[tuple[int, int], float] = {}

        # Status getaran gelombang berdiri setelah benang dilepas/dipetik
        self.vib_amp: float = 0.0
        self.vib_u: float = 0.5
        self.vib_time: float = 0.0
        self.omega: float = 47.0 + 5.3 * (string_id % 8)
        self.flash: float = 1.0  # Kilat lembut saat senar pertama kali terbentuk

    def rescale(self, sx: float, sy: float) -> None:
        self.pt_a[0] *= sx
        self.pt_a[1] *= sy
        self.pt_b[0] *= sx
        self.pt_b[1] *= sy

    def _geometry(self) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        diff = self.pt_b - self.pt_a
        length = float(np.hypot(diff[0], diff[1]))
        if length < 20.0:
            return diff, length, np.array([1.0, 0.0]), np.array([0.0, 1.0])
        tangent = diff / length
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        return diff, length, tangent, normal

    def project_point(self, pt: tuple[float, float]) -> tuple[float, float, float]:
        """Mengubah titik layar (x, y) ke koordinat lokal benang (u [0..1], v_tegak_lurus, panjang)."""
        _, length, tangent, normal = self._geometry()
        if length < 20.0:
            return -1.0, 9999.0, length
        rel = np.array(pt, dtype=np.float64) - self.pt_a
        u = float(np.dot(rel, tangent) / length)
        v = float(np.dot(rel, normal))
        return u, v, length

    def local_to_screen(self, u: float, v: float) -> tuple[float, float]:
        diff, length, _, normal = self._geometry()
        if length < 20.0:
            return float(self.pt_a[0]), float(self.pt_a[1])
        pos = self.pt_a + u * diff + v * normal
        return float(pos[0]), float(pos[1])

    def start_grab(self, hand_id: int, pinch_pt: tuple[float, float]) -> None:
        """Mulai menarik senar ini dengan cubitan tangan."""
        u, v, _ = self.project_point(pinch_pt)
        self.grabbed_by_hand = hand_id
        self.hooked_finger = None
        self.pull_u = float(np.clip(u, 0.07, 0.93))
        self.pull_v = float(np.clip(v, -self.MAX_PULL_DIST, self.MAX_PULL_DIST))
        self.vib_amp = 0.0

    def trigger_pluck(self, u_pos: float, v_disp: float) -> PluckEvent | None:
        """Melepaskan tarikan benang menjadi getaran gelombang & event suara."""
        abs_disp = abs(v_disp)
        if abs_disp < 6.5:
            return None

        self.vib_u = float(np.clip(u_pos, 0.10, 0.90))
        self.vib_amp = float(np.clip(v_disp, -self.MAX_PULL_DIST, self.MAX_PULL_DIST))
        self.vib_time = 0.0
        self.flash = 1.0

        strength = float(np.clip((abs_disp - 6.0) / 105.0, 0.16, 1.0))
        sx, sy = self.local_to_screen(self.vib_u, 0.0)
        return PluckEvent(
            note=self.note,
            strength=strength,
            x=sx,
            y=sy,
            color=self.current_color(),
        )

    def current_color(self) -> tuple[int, int, int]:
        tension = self.tension_ratio()
        b, g, r = self.base_color
        hot_b, hot_g, hot_r = (140, 95, 255)
        tb = int(np.clip(b * (1.0 - 0.65 * tension) + hot_b * (0.65 * tension), 0, 255))
        tg = int(np.clip(g * (1.0 - 0.65 * tension) + hot_g * (0.65 * tension), 0, 255))
        tr = int(np.clip(r * (1.0 - 0.65 * tension) + hot_r * (0.65 * tension), 0, 255))
        return (tb, tg, tr)

    def tension_ratio(self) -> float:
        if self.grabbed_by_hand is not None or self.hooked_finger is not None:
            return float(np.clip(abs(self.pull_v) / self.MAX_PULL_DIST, 0.0, 1.0))
        return 0.0

    def suppress_hand(self, hand_id: int, duration: float = 0.22) -> None:
        """Mencegah jari langsung tak sengaja memetik senar di detik yang sama saat senar baru selesai dibuat."""
        until = time.perf_counter() + duration
        for tip_id in (4, 8, 12, 16, 20):
            self._cooldowns[(hand_id, tip_id)] = until

    def update(
        self,
        dt: float,
        pinches: dict[int, tuple[bool, tuple[float, float]]],
        fingertips: dict[tuple[int, int], tuple[float, float]],
        busy_hands: set[int],
    ) -> list[PluckEvent]:
        """
        Update getaran & interaksi senar:
        - busy_hands: himpunan hand_id yang sedang menarik senar atau sedang menggambar senar baru
        """
        events: list[PluckEvent] = []
        now = time.perf_counter()

        _, length, _, _ = self._geometry()
        if length < 28.0:
            self.grabbed_by_hand = None
            self.hooked_finger = None
            return events

        # Update getaran bebas & kilatan cahaya
        if abs(self.vib_amp) > 0.25:
            self.vib_time += dt
            if abs(self.vib_amp) * math.exp(-3.5 * self.vib_time) < 0.25 and self.vib_time > 1.8:
                self.vib_amp = 0.0
        self.flash = max(0.0, self.flash - 2.8 * dt)

        # ------------------------------------------------------------------
        # 1. UPDATE TARIKAN CUBITAN YANG SEDANG AKTIF PADA SENAR INI
        # ------------------------------------------------------------------
        if self.grabbed_by_hand is not None:
            hid = self.grabbed_by_hand
            if hid not in pinches:
                ev = self.trigger_pluck(self.pull_u, self.pull_v)
                if ev:
                    events.append(ev)
                self.grabbed_by_hand = None
                self.pull_v = 0.0
            else:
                is_pinching, pinch_pt = pinches[hid]
                u, v, _ = self.project_point(pinch_pt)
                if not is_pinching or abs(v) > self.MAX_PULL_DIST or u < -0.08 or u > 1.08:
                    ev = self.trigger_pluck(self.pull_u, self.pull_v)
                    if ev:
                        events.append(ev)
                    self.grabbed_by_hand = None
                    self.pull_v = 0.0
                    self.suppress_hand(hid, 0.18)
                else:
                    self.pull_u = float(np.clip(u, 0.07, 0.93))
                    self.pull_v = float(np.clip(v, -self.MAX_PULL_DIST, self.MAX_PULL_DIST))
                    self.vib_amp = 0.0

        # ------------------------------------------------------------------
        # 2. INTERAKSI PETIK LANGSUNG DENGAN UJUNG JARI (FINGER SWIPE/PLUCK)
        # ------------------------------------------------------------------
        active_keys = set(fingertips.keys())
        stale_keys = [k for k in self._prev_proj if k not in active_keys]
        for k in stale_keys:
            del self._prev_proj[k]
            if self.hooked_finger == k:
                ev = self.trigger_pluck(self.pull_u, self.pull_v)
                if ev:
                    events.append(ev)
                self.hooked_finger = None
                self.pull_v = 0.0

        for fkey, fpt in fingertips.items():
            hid, _ = fkey
            u, v, _ = self.project_point(fpt)
            prev = self._prev_proj.get(fkey)
            self._prev_proj[fkey] = (u, v, now)

            # Abaikan tangan yang sedang mencubit/menggambar senar baru
            if hid in busy_hands or self.grabbed_by_hand is not None:
                if self.hooked_finger == fkey:
                    self.hooked_finger = None
                    self.pull_v = 0.0
                continue

            # Jika jari sedang menyangkut di benang, ikuti lengkungannya sampai terlepas
            if self.hooked_finger == fkey:
                if abs(v) >= self.HOOK_SNAP_DIST or u < 0.05 or u > 0.95:
                    sign = 1.0 if (v if abs(v) > 1.0 else self.pull_v) >= 0.0 else -1.0
                    snap_disp = sign * min(max(abs(v), abs(self.pull_v)) * 1.45, 95.0)
                    ev = self.trigger_pluck(self.pull_u, float(snap_disp))
                    if ev:
                        events.append(ev)
                    self.hooked_finger = None
                    self.pull_v = 0.0
                    self._cooldowns[fkey] = now + 0.11
                else:
                    self.pull_u = float(np.clip(u, 0.07, 0.93))
                    self.pull_v = v
                continue

            # Deteksi jari memotong/menyentuh garis benang
            if prev is not None and self.hooked_finger is None:
                prev_u, prev_v, prev_t = prev
                if now - prev_t < 0.15 and now >= self._cooldowns.get(fkey, 0.0):
                    u_mid = 0.5 * (prev_u + u)
                    crossed = (prev_v * v <= 0.0) and (abs(prev_v) < 75.0) and (abs(v) < 75.0)
                    if crossed and (0.06 <= u_mid <= 0.94):
                        dv_speed = abs(v - prev_v)
                        if abs(v) >= self.HOOK_SNAP_DIST or dv_speed > 34.0:
                            direction = 1.0 if (v - prev_v) >= 0.0 else -1.0
                            amp = direction * float(np.clip(22.0 + dv_speed * 1.15, 24.0, 105.0))
                            ev = self.trigger_pluck(u_mid, amp)
                            if ev:
                                events.append(ev)
                            self._cooldowns[fkey] = now + 0.11
                        else:
                            self.hooked_finger = fkey
                            self.pull_u = float(np.clip(u, 0.07, 0.93))
                            self.pull_v = v
                            self.vib_amp = 0.0

        return events

    def _compute_curve_points(self, phase_scale: float = 1.0, num_pts: int = 36) -> np.ndarray:
        diff, _, _, normal = self._geometry()
        u_vals = np.linspace(0.0, 1.0, num_pts)

        if self.grabbed_by_hand is not None or self.hooked_finger is not None:
            u0 = self.pull_u
            v0 = self.pull_v * phase_scale
            disp = np.where(
                u_vals <= u0,
                v0 * (u_vals / max(u0, 1e-4)),
                v0 * ((1.0 - u_vals) / max(1.0 - u0, 1e-4)),
            )
            smooth_kernel = np.array([0.2, 0.6, 0.2])
            disp_pad = np.pad(disp, (1, 1), mode="edge")
            disp = np.convolve(disp_pad, smooth_kernel, mode="valid")
            disp[0] = 0.0
            disp[-1] = 0.0
        elif abs(self.vib_amp) > 0.35:
            env = math.exp(-3.5 * self.vib_time) * phase_scale
            u0 = self.vib_u
            disp = np.zeros_like(u_vals)
            norm_sum = 0.0
            for m in (1, 2, 3):
                weight = math.sin(m * math.pi * u0) / (m * m)
                norm_sum += abs(weight)
                spatial = np.sin(m * math.pi * u_vals)
                temporal = math.cos(m * self.omega * self.vib_time)
                disp += weight * spatial * temporal
            if norm_sum > 1e-5:
                disp = (disp / norm_sum) * self.vib_amp * env
        else:
            disp = np.zeros_like(u_vals)

        pts = self.pt_a[None, :] + u_vals[:, None] * diff[None, :] + disp[:, None] * normal[None, :]
        return np.round(pts).astype(np.int32).reshape((-1, 1, 2))

    def draw_glow(self, glow_canvas: np.ndarray) -> None:
        _, length, _, _ = self._geometry()
        if length < 28.0:
            return

        color = self.current_color()
        pts = self._compute_curve_points(phase_scale=1.0)
        glow_thick = 7 + int(5 * self.flash + 5 * self.tension_ratio())
        cv2.polylines(glow_canvas, [pts], False, color, glow_thick, cv2.LINE_AA)

        env_amp = abs(self.vib_amp) * math.exp(-3.5 * self.vib_time)
        if env_amp > 9.0 and self.grabbed_by_hand is None and self.hooked_finger is None:
            ghost_pts = self._compute_curve_points(phase_scale=-0.65)
            cv2.polylines(glow_canvas, [ghost_pts], False, color, 4, cv2.LINE_AA)

    def draw_core(self, frame: np.ndarray, show_labels: bool = True) -> None:
        _, length, _, _ = self._geometry()
        if length < 28.0:
            return

        color = self.current_color()
        pts = self._compute_curve_points(phase_scale=1.0)

        whiteness = min(1.0, 0.55 + 0.45 * self.flash + 0.35 * self.tension_ratio())
        core_color = (
            int(color[0] * (1.0 - whiteness) + 255 * whiteness),
            int(color[1] * (1.0 - whiteness) + 255 * whiteness),
            int(color[2] * (1.0 - whiteness) + 255 * whiteness),
        )
        cv2.polylines(frame, [pts], False, core_color, 2, cv2.LINE_AA)

        ax, ay = int(round(self.pt_a[0])), int(round(self.pt_a[1]))
        bx, by = int(round(self.pt_b[0])), int(round(self.pt_b[1]))
        cv2.circle(frame, (ax, ay), 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (ax, ay), 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)

        if show_labels:
            cv2.putText(
                frame,
                self.note,
                (ax + 8, ay - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )

        if self.grabbed_by_hand is not None:
            px, py = self.local_to_screen(self.pull_u, self.pull_v)
            ipx, ipy = int(round(px)), int(round(py))
            pct = int(round(self.tension_ratio() * 100))
            radius = 10 + int(8 * self.tension_ratio())
            cv2.circle(frame, (ipx, ipy), radius, color, 2, cv2.LINE_AA)
            cv2.circle(frame, (ipx, ipy), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{self.note} | {pct}%",
                (ipx + 14, ipy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


class ParticleSystem:
    """Efek percikan cahaya & gelombang kejut saat benang dipasang atau dipetik."""

    def __init__(self) -> None:
        self.sparks: list[SparkParticle] = []
        self.rings: list[ShockwaveRing] = []
        self._rng = np.random.default_rng()

    def emit_pluck(self, x: float, y: float, strength: float, color: tuple[int, int, int]) -> None:
        count = int(6 + 12 * strength)
        angles = self._rng.uniform(0.0, 2.0 * math.pi, count)
        speeds = self._rng.uniform(55.0, 190.0 * (0.5 + strength), count)

        for ang, spd in zip(angles, speeds):
            self.sparks.append(
                SparkParticle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * float(spd),
                    vy=math.sin(ang) * float(spd),
                    color=color,
                    decay=float(self._rng.uniform(2.0, 3.4)),
                    size=float(self._rng.uniform(2.0, 4.2)),
                )
            )
        self.rings.append(
            ShockwaveRing(
                x=x,
                y=y,
                color=color,
                max_radius=32.0 + 44.0 * strength,
            )
        )

    def update_and_draw(self, dt: float, glow_canvas: np.ndarray, frame: np.ndarray) -> None:
        self.rings = [r for r in self.rings if r.update(dt)]
        self.sparks = [s for s in self.sparks if s.update(dt)]

        for r in self.rings:
            pos = (int(round(r.x)), int(round(r.y)))
            rad = max(2, int(round(r.radius)))
            thick = max(1, int(round(2.5 * r.life)))
            cv2.circle(glow_canvas, pos, rad, r.color, thick + 2, cv2.LINE_AA)
            cv2.circle(frame, pos, rad, (240, 250, 255), 1, cv2.LINE_AA)

        for s in self.sparks:
            pos = (int(round(s.x)), int(round(s.y)))
            rad = max(1, int(round(s.size * s.life)))
            cv2.circle(glow_canvas, pos, rad + 2, s.color, -1, cv2.LINE_AA)
            cv2.circle(frame, pos, rad, (255, 255, 255), -1, cv2.LINE_AA)
