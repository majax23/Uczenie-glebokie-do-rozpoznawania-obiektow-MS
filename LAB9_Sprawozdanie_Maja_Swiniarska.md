# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów

**Zajęcia nr / temat:** 9 — Klasyfikacja klatek własnego nagrania gotowymi modelami

**Autor / grupa:** Maja Świniarska GL.04

**Data:** 09.12.2026

## 1. Cel ćwiczenia

Klasyfikacja wszystkich klatek własnego nagrania dwoma pretrenowanymi modelami ImageNet-1K (ResNet-50, MobileNetV3-Large), ocena zgodności etykiety top-1 z adnotacją na osi czasu oraz pomiar przepustowości potoku dla inferencji co N = 1, 2, 4, 8 klatek.

## 2. Metoda i implementacja

**Narzędzia:** Google Colab, GPU Tesla T4, PyTorch 2.14.1, OpenCV 5.1.0, pandas, matplotlib.

**Notatnik:** [LAB9_Zadanie_Maja_Swiniarska.ipynb](https://github.com/majax23/Uczenie-glebokie-do-rozpoznawania-obiektow-MS/blob/main/LAB9_Zadanie_Maja_Swiniarska.ipynb)

**Modele** (bez douczania, wagi `IMAGENET1K_V2`):

| Model | Parametry | Preprocessing (`weights.transforms()`) |
|---|---|---|
| ResNet-50 | 25,6 M | resize 232 → center crop 224, normalizacja ImageNet |
| MobileNetV3-Large | 5,5 M | resize 232 → center crop 224, normalizacja ImageNet |

**Statystyki nagrania `film_zajecia9.mp4`:**

| Parametr | Wartość |
|---|---|
| Rozdzielczość | 720 × 1280 (pion) |
| Nominalny FPS | 30,000 |
| Klatki w metadanych | 585 |
| Klatki odczytane | 585 |
| Długość (585 / 30) | 19,500 s |

**Adnotacje odcinków** (przed inferencją, przedziały [początek, koniec)):

| Odc. | Czas [s] | Klatki | Typ | Klasy w kadrze |
|---|---|---|---|---|
| 1 | 0,0–4,0 | 0–119 | jeden | `computer keyboard` |
| 2 | 4,0–5,5 | 120–164 | przejście | keyboard → ballpoint |
| 3 | 5,5–9,0 | 165–269 | jeden | `ballpoint` |
| 4 | 9,0–11,0 | 270–329 | przejście | ballpoint → mouse |
| 5 | 11,0–14,5 | 330–434 | jeden | `mouse` |
| 6 | 14,5–16,0 | 435–479 | przejście | mouse → keyboard |
| 7 | 16,0–19,5 | 480–584 | kilka | keyboard + mouse + ballpoint |

**Potok:**

```python
def predict(entry, frame_bgr, k=3):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)              # BGR -> RGB
    x = entry["preprocess"](Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = entry["model"](x)[0].softmax(dim=0)
        scores, ids = probs.topk(k)
    return [(entry["categories"][i], s) for i, s in zip(ids.tolist(), scores.tolist())]

# w pętli odczytu (każda klatka czytana i zapisywana):
if i % N == 0:
    last = predict(e, frame)          # przy N > 1 między wywołaniami ostatnia predykcja
draw_label(frame, name, *last[0], i, i / fps, i % N == 0)
writer.write(frame)                   # VideoWriter mp4v, 720×1280, 30 FPS
```

- Modele w trybie `model.eval()`, rozgrzewka 10 przebiegów przed pomiarem.
- Pomiar czasu: od otwarcia pliku do `writer.release()` (dekodowanie, preprocessing, inferencja, napis, zapis).
- Każdy wariant (model × N) mierzony 3 razy; w tabeli mediana.
- Czas klatki liczony jako i / 30.

## 3. Wyniki

### 3.1 Trafność top-1 w odcinkach z jednym przedmiotem (N = 1)

| Odc. | Klasa docelowa | ResNet-50 | MobileNetV3-Large |
|---|---|---|---|
| 1 | computer keyboard | 120/120 (100,0%) | 120/120 (100,0%) |
| 3 | ballpoint | 105/105 (100,0%) | 105/105 (100,0%) |
| 5 | mouse | 105/105 (100,0%) | 105/105 (100,0%) |
| **Razem** | | **330/330 (100,0%)** | **330/330 (100,0%)** |

- Top-3 w odcinkach „jeden”: 100,0% dla obu modeli.
- W całym filmie ResNet-50 zmienia etykietę 34 razy (17 różnych etykiet), a MobileNetV3-Large 32 razy (19 różnych etykiet).
- Pewność na klatce 0 (klawiatura): ResNet-50 `computer keyboard` 26,2%, MobileNetV3-Large 49,1%.

![Oś etykiet N=1](wyniki_lab09/os_czasu_etykiet_N1.png)

**Filmy wynikowe** (720 × 1280, 30 FPS, 585 klatek, etykieta top-1 na każdej klatce):
- [ResNet-50](wyniki_lab09/film_resnet50_N1_h264.mp4)
https://github.com/user-attachments/assets/33ed817c-4d16-4ffa-a6be-014cc0695a35

- [MobileNetV3-Large](wyniki_lab09/film_mobilenet_v3_large_N1_h264.mp4)
https://github.com/user-attachments/assets/1b716b49-6d29-4e04-908a-83af566be15d

**Predykcje z pełnego przebiegu** (numer klatki, czas, top-1):
- [predykcje_resnet50_N1.csv](wyniki_lab09/predykcje_resnet50_N1.csv)
- [predykcje_mobilenet_v3_large_N1.csv](wyniki_lab09/predykcje_mobilenet_v3_large_N1.csv)

**Przykładowa zmiana ujęcia** (brak pomyłek w odcinkach z jednym przedmiotem, przejście długopis → mysz, klatki 267–333):

![Przejście długopis → mysz](wyniki_lab09/przejscie_dlugopis_mysz.png)

### 3.2 Odcinek z kilkoma przedmiotami (odc. 7, 105 klatek)

| Model | Etykieta | Klatki | Udział | Zmiany etykiety |
|---|---|---|---|---|
| ResNet-50 | computer keyboard | 104 | 99,0% | 2 |
| | space bar | 1 | 1,0% | |
| MobileNetV3-Large | computer keyboard | 100 | 95,2% | 3 |
| | space bar | 5 | 4,8% | |

![Odcinek z kilkoma przedmiotami](wyniki_lab09/odcinek_kilka.png)

### 3.3 Przepustowość potoku (GPU T4, mediana z 3 przebiegów, próg 30,0 kl./s)

| Model | N | Wywołania modelu | Czas [s] | kl./s (min–max) | Etykieta/s | ≥ 30 FPS |
|---|---|---|---|---|---|---|
| ResNet-50 | 1 | 585 | 50,37 | 11,61 (11,50–11,99) | 30,00 | nie |
| ResNet-50 | 2 | 293 | 43,51 | 13,45 (13,41–13,63) | 15,00 | nie |
| ResNet-50 | 4 | 147 | 40,66 | 14,39 (13,30–14,77) | 7,50 | nie |
| ResNet-50 | 8 | 74 | 37,34 | 15,67 (15,51–15,87) | 3,75 | nie |
| MobileNetV3-L | 1 | 585 | 49,18 | 11,90 (11,67–12,00) | 30,00 | nie |
| MobileNetV3-L | 2 | 293 | 42,35 | 13,81 (13,47–13,84) | 15,00 | nie |
| MobileNetV3-L | 4 | 147 | 38,65 | 15,14 (14,90–15,17) | 7,50 | nie |
| MobileNetV3-L | 8 | 74 | 37,34 | 15,67 (15,51–15,67) | 3,75 | nie |

Każdy przebieg odczytał i zapisał 585 klatek. **Żaden sprawdzony wariant (N = 1, 2, 4, 8) nie osiągnął 30 kl./s dla żadnego modelu.**

![Przepustowość](wyniki_lab09/przepustowosc.png)

### 3.4 Reakcja etykiety przy inferencji co N klatek

Opóźnienie pierwszej poprawnej etykiety względem N = 1, liczone od początku poprzedzającego przejścia:

| Odc. | Klasa | Model | N=2 | N=4 | N=8 |
|---|---|---|---|---|---|
| 3 | ballpoint | ResNet-50 | 0 ms | +67 ms (2 kl.) | +67 ms (2 kl.) |
| 3 | ballpoint | MobileNetV3-L | 0 ms | 0 ms | 0 ms |
| 5 | mouse | ResNet-50 | +33 ms (1 kl.) | +33 ms (1 kl.) | **+700 ms (21 kl.)** |
| 5 | mouse | MobileNetV3-L | 0 ms | 0 ms | **+400 ms (12 kl.)** |

![Oś etykiet dla N](wyniki_lab09/os_czasu_etykiet_N.png)

## 4. Analiza i interpretacja

**Odcinki z jednym przedmiotem:** brak pomyłek top-1 w 330 klatkach dla obu modeli. Warunki próby:
- widok z góry, jeden ciemny przedmiot na jasnym blacie,
- przedmiot w centrum kadru, czyli w obszarze centralnego wycinka 224 × 224,
- długopis pokazany w zbliżeniu,
- statyczne ujęcia bez zasłonięć.

**Przejścia:** wszystkie zmiany etykiety poza odcinkami docelowymi przypadają na przejścia.
- Odc. 4 (9,0–11,0 s): rozmyty blat bez obiektu daje losowe klasy, np. `hand blower`, `corkscrew`, `nail`, `switch`, `lens cap`, `komondor`, `clog`. Ten odcinek odpowiada za większość z 17/19 różnych etykiet.
  - `mouse` pojawia się w klatce 314 (10,47 s), gdy mysz jest jeszcze przycięta i rozmyta, czyli przed końcem przejścia.
- Odc. 2: między klawiaturą a długopisem pojawia się `space bar`, bo w kadrze został fragment klawiatury. `ballpoint` pojawia się ok. 5,0 s, czyli przed granicą 5,5 s.

**Kilka przedmiotów:** klawiatura zajmuje największą i centralną część kadru, więc oba modele wskazują `computer keyboard` (99,0% / 95,2%). Mysz i długopis są na brzegach kadru i nie pojawiają się jako top-1. Klasyfikator zwraca jedną etykietę dla całej klatki i nie pozwala wykazać obecności kilku obiektów. MobileNetV3-L częściej przechodzi na `space bar` (5 vs 1 klatka).

**Przepustowość:** potok jest ograniczony przez CPU, a nie przez model.
- Przy N = 8 oba modele mają identyczny czas 37,34 s (15,67 kl./s), mimo że ResNet-50 ma 4,6× więcej parametrów.
- Z różnicy czasów N = 1 i N = 8 (511 wywołań mniej) wynika koszt jednego wywołania:
  - ResNet-50: (50,37 − 37,34) / 511 ≈ **25,5 ms**,
  - MobileNetV3-L: (49,18 − 37,34) / 511 ≈ **23,2 ms**.

  Różnica między modelami to tylko 2,3 ms, więc większość kosztu wywołania to preprocessing na CPU (PIL: resize klatki 720 × 1280, crop, tensor). Sam forward na T4 to niewielka część.
- Koszt stały (dekodowanie H.264, `putText`, kodowanie mp4v 720 × 1280) ≈ (37,34 − 74 · 0,025) / 585 ≈ **61 ms/klatkę**. To daje sufit ok. 16,5 kl./s nawet bez inferencji, więc zwiększanie N nie może osiągnąć progu 30 kl./s.

**Rzadsza inferencja:**
- Przy N = 2 i N = 4 opóźnienie wynosi 0–67 ms (≤ 2 klatki), czyli niezauważalnie.
- Przy N = 8 etykieta `mouse` pojawia się o 700 ms (ResNet-50) i 400 ms (MobileNetV3-L) później. Próbkowanie co 8 klatek trafiało w klatki przejścia z błędnymi etykietami, a każda z nich zostaje wyświetlona przez 267 ms.
- Rzadsza inferencja wygładza też oś: przy N = 8 w przejściu jest mniej krótkich skoków etykiety.

## 5. Wnioski

1. Oba modele: **100% top-1** (330/330) w odcinkach z jednym przedmiotem. W tej próbie nie ma między nimi różnicy w trafności.
2. Wszystkie błędne etykiety występują w przejściach (rozmycie ruchem, pusty blat, przycięty obiekt). Na tych klatkach top-1 nie ma sensownej klasy referencyjnej.
3. W ujęciu z kilkoma przedmiotami etykieta odpowiada obiektowi dominującemu w centrum kadru (klawiatura 99,0% / 95,2%). Do wykrywania wielu obiektów potrzebna jest detekcja.
4. Na Colab T4 potok osiąga 11,6–11,9 kl./s przy N = 1 i maks. 15,67 kl./s przy N = 8. **Żaden wariant nie osiąga 30 FPS.** Wąskie gardło to dekodowanie, kodowanie i preprocessing na CPU (≈ 61 ms/klatkę), a nie model.
5. N = 4 daje 7,5 aktualizacji etykiety/s przy opóźnieniu ≤ 67 ms. N = 8 opóźnia reakcję nawet o 700 ms.
6. Kierunki poprawy:
   - preprocessing na GPU (`torchvision.transforms.v2` na tensorach),
   - zmniejszenie klatki przed przekazaniem do PIL,
   - kodowanie H.264 sprzętowo albo w osobnym wątku,
   - przetwarzanie klatek w paczkach (batch).


