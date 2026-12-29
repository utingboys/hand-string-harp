# Virtual Hand String Harp (Buat, Tarik & Petik Senar Sendiri!)

Aplikasi **Hand Tracking** interaktif berbasis `MediaPipe`, `OpenCV`, dan synthesizer fisika senar **Karplus-Strong** (`Pygame` + `NumPy`).
Layar kamera diawali **kosong tanpa garis** — kamu sendiri yang menarik & memasang benang senarnya di udara, lalu memetiknya!

## Cara Bermain
1. **Buat Senar Sendiri (Dari Layar Kosong)**:
   - **Pakai 1 Tangan**: Cubit (**Jempol + Telunjuk**) di ruang kosong sebagai titik awal, tarik ke arah mana saja (lurus, miring, vertikal, panjang, pendek), lalu **lepaskan cubitan** — senar langsung terpasang melayang di udara!
   - **Pakai 2 Tangan**: Dekatkan kedua tangan, cubit kiri & kanan, lalu tarik kedua tangan menjauh seperti merentangkan benang, dan lepaskan cubitan untuk mengunci senar!
   - *Nada Otomatis*: Senar yang ditarik **panjang** otomatis menghasilkan nada **bass rendah** (`C3–G3`), sedangkan senar **pendek** menghasilkan nada **harpa tinggi** (`A4–G5`).
2. **Tarik & Petik Senar yang Sudah Dibuat**:
   - **Petik Langsung**: Sapukan ujung jari terbuka melewati senar yang sudah kamu pasang.
   - **Cubit & Tarik**: Cubit tepat di badan senar yang sudah ada, tarik melengkung elastis seperti tali busur, lalu lepaskan (*twang!*).
3. **Hapus / Undo Senar**:
   - Bisa langsung **cubit tombol virtual `UNDO [Z]` atau `RESET [C]`** di pojok kanan atas layar kamera (tanpa perlu menyentuh keyboard!), atau tekan `Z` / `C` di keyboard.

## Cara Menjalankan di VS Code
1. Buka folder `hand-string-harp` di **VS Code** dan tampilkan file `main.py`.
2. Tekan **`F5`** atau jalankan di Terminal VS Code:
   ```powershell
   python main.py
   ```

## Tombol Pintas (Klik Jendela Kamera)
| Tombol | Fungsi |
| :--- | :--- |
| `Z` | Undo (hapus senar terakhir yang dibuat) |
| `C` atau `R` | Reset / hapus semua senar (kembali kosong) |
| `S` | Ganti ukuran jendela kamera (Kecil / Sedang / Besar) |
| `T` | Nyalakan/matikan fitur *Always-on-Top* (melayang di atas VS Code) |
| `Q` atau `ESC` | Keluar dari program |
