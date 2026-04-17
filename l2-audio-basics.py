"""
I2 — Audio Basics (2 pkt)
Indywidualne | Termin: do 18.04 | Oddaj przez Gitea jako I2-audio-basics.py

Cel: opanowanie podstawowych operacji na sygnale audio.
Referencja: 03-dsp-intro.ipynb (sekcje 1–4)

Instrukcja:
  Uzupełnij wszystkie miejsca oznaczone # TODO.
  Uruchom skrypt — powinien zakończyć się bez błędów i zapisać 3 wykresy.
  Nie zmieniaj struktury pliku ani nazw funkcji.
"""

# !pip install librosa matplotlib numpy soundfile --quiet 

import librosa
import librosa.display  # noqa: F401 — używane w TODO (waveshow, specshow)
import matplotlib.pyplot as plt
import numpy as np  # noqa: F401 — używane w TODO
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Dane testowe — plik audio w katalogu ze skryptem (sample.wav)
# Przy oddawaniu skopiuj zarówno I2-audio-basics.py jak i sample.wav
# do swojego katalogu w wrzutnia/.
# ---------------------------------------------------------------------------
AUDIO_PATH = str(Path(__file__).parent / "sample.wav")

if not os.path.exists(AUDIO_PATH):
    # Fallback: wbudowany przykład librosa (pobiera z HF hub, cache lokalnie)
    AUDIO_PATH = librosa.example("trumpet")

TARGET_SR = 16_000  # Hz

# ---------------------------------------------------------------------------
# Zadanie 1 — Wczytywanie audio (0.5 pkt)
# ---------------------------------------------------------------------------
# TODO: wczytaj plik AUDIO_PATH za pomocą librosa.load()
#       użyj sr=None, żeby zachować oryginalną częstotliwość próbkowania
y, sr = librosa.load(AUDIO_PATH, sr=None)

# TODO: wydrukuj:
#   - czas trwania w sekundach (zaokrąglij do 2 miejsc)
#   - oryginalną częstotliwość próbkowania
#   - liczbę próbek
duration = len(y) / sr
print(f"Czas trwania: {duration:.2f} s")
print(f"Częstotliwość próbkowania: {sr} Hz")
print(f"Liczba próbek: {len(y)}")

# ---------------------------------------------------------------------------
# Zadanie 2 — Wizualizacja przebiegu czasowego (0.5 pkt)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

# TODO: narysuj przebieg czasowy (waveform) na axes[0]
#       użyj librosa.display.waveshow()
#       dodaj tytuł "Waveform" i etykietę osi Y "Amplitude"
librosa.display.waveshow(y, sr=sr, ax=axes[0])
axes[0].set_title("Waveform")
axes[0].set_ylabel("Amplitude")

# ---------------------------------------------------------------------------
# Zadanie 3 — Spektrogram STFT (0.5 pkt)
# ---------------------------------------------------------------------------
# TODO: oblicz STFT (librosa.stft) z n_fft=2048, hop_length=512
D = librosa.stft(y, n_fft=2048, hop_length=512)

# TODO: przekształć amplitudę na decybele (librosa.amplitude_to_db)
D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# TODO: narysuj spektrogram na axes[1] za pomocą librosa.display.specshow()
#       parametry: sr=sr, hop_length=512, x_axis='time', y_axis='hz'
#       dodaj tytuł "STFT Spectrogram" i colorbar z etykietą "dB"
img1 = librosa.display.specshow(D_db, sr=sr, hop_length=512, x_axis='time', y_axis='hz', ax=axes[1])
axes[1].set_title("STFT Spectrogram")
fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

# ---------------------------------------------------------------------------
# Zadanie 4 — Mel-spektrogram + resampling (0.5 pkt)
# ---------------------------------------------------------------------------
# TODO: przepróbkuj sygnał y z sr do TARGET_SR za pomocą librosa.resample()
y_16k = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

# TODO: oblicz mel-spektrogram (librosa.feature.melspectrogram)
#       parametry: sr=TARGET_SR, n_mels=80, hop_length=160
#       przekształć na dB i narysuj na axes[2]
#       dodaj tytuł f"Mel-Spectrogram ({TARGET_SR} Hz)" i colorbar "dB"
mel = librosa.feature.melspectrogram(y=y_16k, sr=TARGET_SR, n_mels=80, hop_length=160)
mel_db = librosa.power_to_db(mel, ref=np.max)

img2 = librosa.display.specshow(mel_db, sr=TARGET_SR, hop_length=160, x_axis='time', y_axis='mel', ax=axes[2])
axes[2].set_title(f"Mel-Spectrogram ({TARGET_SR} Hz)")
fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

# ---------------------------------------------------------------------------
# Zapis wykresu
# ---------------------------------------------------------------------------
plt.tight_layout()
plt.savefig("I2-wyniki.png", dpi=150)
print("Zapisano: I2-wyniki.png")

# ---------------------------------------------------------------------------
# Weryfikacja
# ---------------------------------------------------------------------------
assert y is not None, "Zadanie 1: y nie może być None"
assert sr is not None, "Zadanie 1: sr nie może być None"
assert D is not None, "Zadanie 3: D nie może być None"
assert y_16k is not None, "Zadanie 4: y_16k nie może być None"
expected_len = int(len(y) * TARGET_SR / sr)
assert abs(len(y_16k) - expected_len) <= 2, \
    f"Zadanie 4: oczekiwana długość ~{expected_len}, otrzymano {len(y_16k)}"
print("Wszystkie asercje przeszły — zadanie gotowe do oddania.")