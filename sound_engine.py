"""
Synthesizer Suara Petikan Senar (Karplus-Strong Physical String Modeling)
Menghasilkan suara petikan gitar akustik / harpa secara real-time tanpa file MP3/WAV eksternal.
"""

from __future__ import annotations
import numpy as np
import pygame


# Frekuensi nada harmonis (Pentatonik & Akustik agar dipetik acak tetap terdengar merdu)
NOTE_FREQS: dict[str, float] = {
    "C3": 130.81,
    "D3": 146.83,
    "E3": 164.81,
    "G3": 196.00,
    "A3": 220.00,
    "B3": 246.94,
    "C4": 261.63,
    "D4": 293.66,
    "E4": 329.63,
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "C5": 523.25,
    "D5": 587.33,
    "E5": 659.25,
    "G5": 783.99,
}


class PluckSoundEngine:
    """Engine audio polifonik berbasis algoritma fisika senar Karplus-Strong."""

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate
        self.enabled = False
        self._cache: dict[tuple[str, str], pygame.mixer.Sound] = {}
        self._channel_idx = 0
        self._num_channels = 16

        try:
            pygame.mixer.pre_init(frequency=sample_rate, size=-16, channels=2, buffer=512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(self._num_channels)
            self.enabled = True
            self._prebuild_notes()
        except Exception as exc:
            print(f"[Audio Warning] Tidak dapat membuka output audio: {exc}")
            self.enabled = False

    def _synthesize_karplus_strong(
        self,
        freq: float,
        duration: float = 2.1,
        brightness: float = 0.65,
    ) -> np.ndarray:
        """
        Sintesis gelombang petikan senar menggunakan blok Karplus-Strong ter-vektorisasi.
        Menghasilkan array stereo int16 (N, 2).
        """
        sr = self.sample_rate
        n_samples = int(sr * duration)
        period = max(8, int(round(sr / freq)))
        n_blocks = (n_samples // period) + 2

        rng = np.random.default_rng(int(freq * 100) + int(brightness * 1000))

        # Eksitasi awal: kombinasi bentuk segitiga posisi petikan + tekstur noise senar
        t_exc = np.linspace(0.0, 1.0, period, endpoint=False)
        pluck_pos = 0.22
        tri = np.where(
            t_exc < pluck_pos,
            t_exc / pluck_pos,
            (1.0 - t_exc) / (1.0 - pluck_pos),
        ) - 0.5
        noise = rng.uniform(-1.0, 1.0, period)

        # Semakin tinggi brightness (tarikan kuat), semakin renyah harmonik awalnya
        block = (0.55 * tri + (0.30 + 0.45 * brightness) * noise).astype(np.float64)

        # Penghalusan awal untuk karakter senar nilon/harpa yang hangat
        smooth_passes = 1 if brightness > 0.72 else (2 if brightness > 0.42 else 3)
        for _ in range(smooth_passes):
            block = 0.5 * block + 0.5 * np.roll(block, 1)

        block -= np.mean(block)

        # Faktor redaman per periode agar durasi dengung konsisten di nada rendah & tinggi
        decay = 0.9965 ** (220.0 / max(freq, 80.0))
        decay = float(np.clip(decay, 0.988, 0.9992))
        blend = 0.45 + 0.10 * (1.0 - brightness)

        blocks_left = []
        cur = block.copy()
        for _ in range(n_blocks):
            blocks_left.append(cur)
            cur = decay * ((1.0 - blend) * cur + blend * np.roll(cur, 1))

        wave_l = np.concatenate(blocks_left)[:n_samples]

        # Attack envelope lembut (2 ms) & fade-out halus di ujung agar bebas bunyi 'klik'
        attack_len = max(1, int(0.002 * sr))
        fade_len = int(0.12 * sr)
        wave_l[:attack_len] *= np.linspace(0.0, 1.0, attack_len)
        wave_l[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

        # Efek ruang stereo halus (sedikit delay akustik antara telinga kiri & kanan)
        stereo_shift = max(1, int(0.00035 * sr))
        wave_r = np.pad(wave_l, (stereo_shift, 0))[:n_samples] * 0.97

        # Normalisasi ke 16-bit PCM stereo
        peak = max(float(np.max(np.abs(wave_l))), 1e-6)
        gain = 0.78 / peak
        stereo = np.column_stack((wave_l * gain, wave_r * gain))
        return np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

    def _prebuild_notes(self) -> None:
        """Pre-render 3 tingkat karakter petikan (soft, medium, snap) untuk setiap nada."""
        tiers = {
            "soft": 0.30,
            "med": 0.62,
            "snap": 0.92,
        }
        for note, freq in NOTE_FREQS.items():
            for tier_name, brightness in tiers.items():
                pcm = self._synthesize_karplus_strong(freq, brightness=brightness)
                self._cache[(note, tier_name)] = pygame.sndarray.make_sound(pcm)

    def play_pluck(self, note: str, strength: float = 0.7, pan_x: float = 0.5) -> None:
        """
        Memainkan suara petikan senar.
        - note: Nama nada (misal 'E3', 'A3', 'C4', 'G4')
        - strength: Kekuatan tarikan/petikan (0.0 s/d 1.0)
        - pan_x: Posisi horizontal di layar (0.0 kiri s/d 1.0 kanan) untuk efek stereo
        """
        if not self.enabled:
            return

        if note not in NOTE_FREQS:
            note = "C4"

        strength = float(np.clip(strength, 0.12, 1.0))
        if strength < 0.38:
            tier = "soft"
        elif strength < 0.75:
            tier = "med"
        else:
            tier = "snap"

        sound = self._cache.get((note, tier))
        if sound is None:
            return

        channel = pygame.mixer.Channel(self._channel_idx)
        self._channel_idx = (self._channel_idx + 1) % self._num_channels

        pan = float(np.clip(pan_x, 0.0, 1.0))
        vol = 0.25 + 0.75 * (strength ** 0.75)
        vol_l = vol * float(np.clip(1.15 - 0.55 * pan, 0.35, 1.0))
        vol_r = vol * float(np.clip(0.60 + 0.55 * pan, 0.35, 1.0))

        channel.set_volume(vol_l, vol_r)
        channel.play(sound)

    def cleanup(self) -> None:
        if self.enabled:
            pygame.mixer.quit()
