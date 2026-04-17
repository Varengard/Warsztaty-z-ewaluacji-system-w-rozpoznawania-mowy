"""
I3 — Datasets Management (2 pkt)
Indywidualne | Termin: do 18.04 | Oddaj: I3-datasets-management.py (Gitea)

Cel: samodzielna praca ze zbiorami danych audio w formacie HuggingFace.
Referencja: 03-dsp-intro.ipynb (sekcja 5 — HF Datasets)

Instrukcja:
  Uzupełnij wszystkie miejsca oznaczone # TODO.
  Skrypt powinien zakończyć się bez błędów i wydrukować podsumowanie.
  Nie zmieniaj struktury pliku ani nazw zmiennych wynikowych.
"""

# !pip install datasets librosa soundfile --quiet 

from datasets import load_dataset, Audio  # noqa: F401
import librosa  # noqa: F401
import numpy as np  # noqa: F401
import matplotlib.pyplot as plt
import librosa.display

TARGET_SR = 16_000

# ---------------------------------------------------------------------------
# Zadanie 1 — Wczytanie zbioru danych (0.5 pkt)
# ---------------------------------------------------------------------------
# Używamy małego podzbioru MINDS-14 (rozpoznawanie intencji, wielojęzyczny)
# Dokumentacja: https://huggingface.co/datasets/PolyAI/minds14

# TODO: wczytaj split "train" zbioru "PolyAI/minds14", konfiguracja "en-US"
#       użyj: load_dataset("PolyAI/minds14", name="en-US", split="train")
dataset = load_dataset("PolyAI/minds14", name="en-US", split="train")

# TODO: wydrukuj:
#   - liczbę przykładów w zbiorze
#   - listę nazw kolumn (features)
#   - częstotliwość próbkowania audio (dataset[0]["audio"]["sampling_rate"])
print(f"Liczba przykładów: {len(dataset)}")
print(f"Kolumny: {dataset.column_names}")
print(f"Sampling rate: {dataset[0]['audio']['sampling_rate']} Hz")

# ---------------------------------------------------------------------------
# Zadanie 2 — Eksploracja i filtrowanie (0.5 pkt)
# ---------------------------------------------------------------------------
# TODO: sprawdź unikalne wartości kolumny "intent_class" i ich liczbę
#       użyj: dataset.unique("intent_class") lub set()
unique_intents = dataset.unique("intent_class")
print(f"Unikalne intent_class: {unique_intents}")
print(f"Liczba klas: {len(unique_intents)}")

# TODO: odfiltruj zbiór do pierwszych 3 klas intencji
#       (intent_class in {0, 1, 2}), użyj: dataset.filter(lambda x: ...)
dataset_small = dataset.filter(lambda x: x["intent_class"] in [0, 1, 2])

# TODO: wydrukuj liczbę przykładów po filtrowaniu
print(f"Liczba przykładów po filtrowaniu: {len(dataset_small)}")

# ---------------------------------------------------------------------------
# Zadanie 3 — Resampling przez dataset.cast_column (0.5 pkt)
# ---------------------------------------------------------------------------
# TODO: przepróbkuj audio w dataset_small do TARGET_SR
#       użyj: dataset_small.cast_column(
#           "audio", Audio(sampling_rate=TARGET_SR))
dataset_resampled = dataset_small.cast_column(
    "audio", Audio(sampling_rate=TARGET_SR)
)

# TODO: sprawdź, że częstotliwość próbkowania pierwszego przykładu == TARGET_SR
#       wydrukuj: dataset_resampled[0]["audio"]["sampling_rate"]
print(f"Nowy sampling rate: {dataset_resampled[0]['audio']['sampling_rate']} Hz")

# ---------------------------------------------------------------------------
# Zadanie 4 — Obliczenie statystyk (0.5 pkt)
# ---------------------------------------------------------------------------
# TODO: dla każdego przykładu w dataset_resampled oblicz czas trwania [s]
#       (len(example["audio"]["array"]) / TARGET_SR)
#       użyj dataset.map() lub list comprehension
durations = [
    len(example["audio"]["array"]) / TARGET_SR
    for example in dataset_resampled
]

# TODO: wydrukuj:
#   - łączny czas trwania (suma) w sekundach
#   - minimalny i maksymalny czas trwania
#   - średni czas trwania
total_duration = sum(durations)
min_duration = min(durations)
max_duration = max(durations)
mean_duration = np.mean(durations)

print(f"Łączny czas: {total_duration:.2f} s")
print(f"Min czas: {min_duration:.2f} s")
print(f"Max czas: {max_duration:.2f} s")
print(f"Średni czas: {mean_duration:.2f} s")

# ---------------------------------------------------------------------------
# Weryfikacja
# ---------------------------------------------------------------------------
assert dataset is not None, "Zadanie 1: dataset nie może być None"
assert dataset_small is not None, \
    "Zadanie 2: dataset_small nie może być None"
assert dataset_resampled is not None, \
    "Zadanie 3: dataset_resampled nie może być None"
assert len(durations) == len(dataset_resampled), (
    f"Zadanie 4: oczekiwano {len(dataset_resampled)} czasów, "
    f"otrzymano {len(durations)}"
)
assert dataset_resampled[0]["audio"]["sampling_rate"] == TARGET_SR, (
    f"Zadanie 3: oczekiwano {TARGET_SR} Hz, "
    f"otrzymano {dataset_resampled[0]['audio']['sampling_rate']}"
)
print("Wszystkie asercje przeszły — zadanie gotowe do oddania.")

# ---------------------------------------------------------------------------
# DODATKOWE — Wizualizacje PRO
# ---------------------------------------------------------------------------

# Histogram długości wszystkich nagrań
plt.figure(figsize=(8, 4))
plt.hist(durations, bins=30)
plt.title("Histogram długości nagrań")
plt.xlabel("Czas trwania (s)")
plt.ylabel("Liczba przykładów")
plt.tight_layout()
plt.savefig("I3-histogram.png", dpi=150)
plt.close()
print("Zapisano: I3-histogram.png")

# ---------------------------------------------------------------------------
# DODATKOWE — Wybór przykładów z 3 klas intencji
# ---------------------------------------------------------------------------
examples_by_class = {}

for example in dataset_resampled:
    intent = example["intent_class"]
    if intent in [0, 1, 2] and intent not in examples_by_class:
        examples_by_class[intent] = example
    if len(examples_by_class) == 3:
        break

# ---------------------------------------------------------------------------
# DODATKOWE — 3 waveformy naraz
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=False)

for i, intent in enumerate(sorted(examples_by_class.keys())):
    audio_array = examples_by_class[intent]["audio"]["array"]
    librosa.display.waveshow(audio_array, sr=TARGET_SR, ax=axes[i])
    axes[i].set_title(f"Waveform — intent_class = {intent}")
    axes[i].set_ylabel("Amplitude")

axes[-1].set_xlabel("Czas (s)")
plt.tight_layout()
plt.savefig("I3-waveforms-classes.png", dpi=150)
plt.close()
print("Zapisano: I3-waveforms-classes.png")

# ---------------------------------------------------------------------------
# DODATKOWE — 3 mel-spektrogramy naraz
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

for i, intent in enumerate(sorted(examples_by_class.keys())):
    audio_array = examples_by_class[intent]["audio"]["array"]
    mel = librosa.feature.melspectrogram(
        y=audio_array,
        sr=TARGET_SR,
        n_mels=80,
        hop_length=160
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    img = librosa.display.specshow(
        mel_db,
        sr=TARGET_SR,
        hop_length=160,
        x_axis="time",
        y_axis="mel",
        ax=axes[i]
    )
    axes[i].set_title(f"Mel-Spektrogram — intent_class = {intent}")
    fig.colorbar(img, ax=axes[i], format="%+2.0f dB")

plt.tight_layout()
plt.savefig("I3-melspectrograms-classes.png", dpi=150)
plt.close()
print("Zapisano: I3-melspectrograms-classes.png")

# ---------------------------------------------------------------------------
# DODATKOWE — Porównanie średniej długości nagrania dla każdej klasy
# ---------------------------------------------------------------------------
class_duration_stats = {}

for example in dataset_resampled:
    intent = example["intent_class"]
    duration = len(example["audio"]["array"]) / TARGET_SR

    if intent not in class_duration_stats:
        class_duration_stats[intent] = []
    class_duration_stats[intent].append(duration)

selected_classes = sorted([c for c in class_duration_stats.keys() if c in [0, 1, 2]])
avg_durations = [np.mean(class_duration_stats[c]) for c in selected_classes]

plt.figure(figsize=(8, 4))
plt.bar([str(c) for c in selected_classes], avg_durations)
plt.title("Średni czas trwania nagrań dla klas intencji")
plt.xlabel("intent_class")
plt.ylabel("Średni czas trwania (s)")
plt.tight_layout()
plt.savefig("I3-average-duration-by-class.png", dpi=150)
plt.close()
print("Zapisano: I3-average-duration-by-class.png")