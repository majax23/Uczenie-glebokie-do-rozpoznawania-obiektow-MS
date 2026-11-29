# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów

**Zajęcia nr / temat:** 7. Gotowe architektury CNN: przegląd i porównanie

**Autor / grupa:** Maja Świniarska GL.04

**Data:** 25.11.2026

## 1. Cel ćwiczenia

Benchmark 6 gotowych architektur z `torchvision.models` (wagi ImageNet-1K) na 17 własnych zdjęciach spoza ImageNet. Porównanie: liczba parametrów, top-1/3/5, czas inferencji, front Pareto, wybór modelu dla serwera i edge/wideo, analiza błędów.

## 2. Metoda i implementacja

**Środowisko:** Google Colab, Python 3.13, PyTorch 2.14.1+cu130, torchvision 0.29.1, GPU Tesla T4. 

**[Notatnik z kodem](https://github.com/majax23/Uczenie-glebokie-do-rozpoznawania-obiektow-MS/blob/main/LAB7_Zadanie_Maja_Swiniarska.ipynb)**

**Modele i wagi.** Preprocessing z `weights.transforms()` osobno dla każdego modelu (crop 224; resize 256, dla ResNet-50 V2: 232; EfficientNet-B0: interpolacja bicubic). Liczba parametrów z `weights.meta["num_params"]`.

| Model | Wagi | Parametry [mln] | ImageNet-1K top-1 [%] |
|---|---|---|---|
| AlexNet | IMAGENET1K_V1 | 61,1 | 56,5 |
| VGG-16 | IMAGENET1K_V1 | 138,4 | 71,6 |
| ResNet-18 | IMAGENET1K_V1 | 11,7 | 69,8 |
| ResNet-50 | IMAGENET1K_V2 | 25,6 | 80,9 |
| MobileNetV3-small | IMAGENET1K_V1 | 2,5 | 67,7 |
| EfficientNet-B0 | IMAGENET1K_V1 | 5,3 | 77,7 |

**Zbiór.** 17 zdjęć, 17 różnych klas, wszystkie z Wikimedia Commons (poza ImageNet). Klasa referencyjna przypisana przed uruchomieniem modeli. Zdjęcia wczytane z `exif_transpose`, PNG z przezroczystością składany na białym tle, następnie `.convert("RGB")`. Jedno zdjęcie = 5,9 p.p.

| # | Plik | Klasa referencyjna | Źródło |
|---|---|---|---|
| 1 | 01_golden.jpg | golden retriever | [Golden-retriever-dog-1362597631o6…](https://commons.wikimedia.org/wiki/File:Golden-retriever-dog-1362597631o6g.jpg) |
| 2 | 02_zebra.jpg | zebra | [Equus_quagga_burchellii_-_Etosha,…](https://commons.wikimedia.org/wiki/File:Equus_quagga_burchellii_-_Etosha,_2014.jpg) |
| 3 | 03_biedronka.jpg | ladybug | [Ladybird_on_leaf_(5860609545).jpg](https://commons.wikimedia.org/wiki/File:Ladybird_on_leaf_%285860609545%29.jpg) |
| 4 | 04_monarcha.jpg | monarch | [Monarch_In_May.jpg](https://commons.wikimedia.org/wiki/File:Monarch_In_May.jpg) |
| 5 | 05_pizza.jpg | pizza | [Pizza-napoletana.jpg](https://commons.wikimedia.org/wiki/File:Pizza-napoletana.jpg) |
| 6 | 06_banany.jpg | banana | [Bananas_on_black_background_02.jpg](https://commons.wikimedia.org/wiki/File:Bananas_on_black_background_02.jpg) |
| 7 | 07_gitara.jpg | acoustic guitar | [Fender_California_Series_Acoustic…](https://commons.wikimedia.org/wiki/File:Fender_California_Series_Acoustic_Guitar_%28serial_no._CSC10001615%29_%282018-04-26_13.21.46_Piqsels.com_id_olkmb%29.jpg) |
| 8 | 08_bocian.jpg | white stork | [White_stork_(Ciconia_ciconia)_Bia…](https://commons.wikimedia.org/wiki/File:White_stork_%28Ciconia_ciconia%29_Białowieza.jpg) |
| 9 | 09_lis.jpg | red fox | [Rød_ræv_(Vulpes_vulpes).jpg](https://commons.wikimedia.org/wiki/File:Rød_ræv_%28Vulpes_vulpes%29.jpg) |
| 10 | 10_autobus.jpg | school bus | [Superior_IHC_Loadstar_school_bus_…](https://commons.wikimedia.org/wiki/File:Superior_IHC_Loadstar_school_bus_in_Rodeberg_%28Be%29_%282%29.jpg) |
| 11 | 11_tramwaj.jpg | streetcar | [19_Tram_1220_Warszawa_Wschodnia_2…](https://commons.wikimedia.org/wiki/File:19_Tram_1220_Warszawa_Wschodnia_270915.jpg) |
| 12 | 12_espresso.jpg | espresso | [A_cup_of_espresso.jpg](https://commons.wikimedia.org/wiki/File:A_cup_of_espresso.jpg) |
| 13 | 13_husky.jpg | Siberian husky | [Siberian-husky-1291343_1920.jpg](https://commons.wikimedia.org/wiki/File:Siberian-husky-1291343_1920.jpg) |
| 14 | 14_kot.jpg | tabby | [Felis_catus-cat_on_snow.jpg](https://commons.wikimedia.org/wiki/File:Felis_catus-cat_on_snow.jpg) |
| 15 | 15_latarnia.jpg | beacon | [Kiipsaare_leaning_lighthouse.jpg](https://commons.wikimedia.org/wiki/File:Kiipsaare_leaning_lighthouse.jpg) |
| 16 | 16_laptop.jpg | laptop | [Laptop_der_Marke_exone_go_2024020…](https://commons.wikimedia.org/wiki/File:Laptop_der_Marke_exone_go_20240203_HOF06886_RAW-Export_000276.png) |
| 17 | 17_kubek.jpg | coffee mug | [Wikipedia_mug.jpg](https://commons.wikimedia.org/wiki/File:Wikipedia_mug.jpg) |


<img width="1589" height="1365" alt="image" src="https://github.com/user-attachments/assets/6c329ef0-0d21-4dcc-9d9c-bec08ee43eaa" />


**Metryki.** Ranking po softmaksie obejmuje wszystkie 1000 klas. Pozycja klasy referencyjnej = liczba klas z wyższym wynikiem + 1; top-k = odsetek zdjęć z pozycją ≤ k.

```python
def pozycja_w_rankingu(p, y):
    ref = p[torch.arange(len(y)), y].unsqueeze(1)
    return (p > ref).sum(dim=1) + 1
```

**Pomiar czasu.** Sam forward (bez wczytywania i preprocessingu), FP32, `inference_mode`, **batch = 1**, **CUDA (Tesla T4)**, 10 przebiegów rozgrzewkowych, 40 powtórzeń × 17 zdjęć (680 pomiarów na model), mediana, `torch.cuda.synchronize()` przed i po każdym forward. Te same warunki dla wszystkich modeli.

```python
if dev == "cuda": torch.cuda.synchronize()
t0 = time.perf_counter(); model(xb)
if dev == "cuda": torch.cuda.synchronize()
times.append((time.perf_counter() - t0) * 1000 / xb.size(0))
```

**Front Pareto:** A dominuje B, gdy ma ≤ parametrów i ≥ top-1, z co najmniej jedną ścisłą nierównością.

## 3. Wyniki

### 3.1 Tabela zbiorcza (własny zbiór, N = 17)

| Model | Param. [mln] | Top-1 [%] | Top-3 [%] | Top-5 [%] | Czas [ms/obraz] | ImageNet top-1 [%] |
|---|---|---|---|---|---|---|
| AlexNet | 61,1 | 82,4 | 94,1 | 94,1 | **1,60** | 56,5 |
| VGG-16 | 138,4 | **88,2** | **100,0** | **100,0** | 9,02 | 71,6 |
| ResNet-18 | 11,7 | 82,4 | 94,1 | **100,0** | 2,98 | 69,8 |
| ResNet-50 (V2) | 25,6 | 82,4 | 94,1 | **100,0** | 5,78 | 80,9 |
| MobileNetV3-small | **2,5** | 76,5 | **100,0** | **100,0** | 4,95 | 67,7 |
| EfficientNet-B0 | 5,3 | **88,2** | **100,0** | **100,0** | 8,02 | 77,7 |

Czas: CUDA T4, batch = 1, sam forward, mediana.

### 3.2 Front Pareto (top-1 vs parametry, oś log)

<img width="885" height="540" alt="image" src="https://github.com/user-attachments/assets/60e6d87e-6acc-4072-9e0f-9c1a6e954cfa" />



- **Front: MobileNetV3-small (2,5 mln; 76,5%) i EfficientNet-B0 (5,3 mln; 88,2%).**
- VGG-16 ma ten sam top-1 co EfficientNet-B0 przy 26× większej liczbie parametrów, więc jest zdominowany.
- Pomocniczo, front top-1 vs czas: **AlexNet (1,60 ms; 82,4%) i EfficientNet-B0 (8,02 ms; 88,2%)**.

<img width="889" height="540" alt="image" src="https://github.com/user-attachments/assets/3b7293b3-dd79-4ea2-8002-92d5d6caf29a" />



### 3.3 Pozycja klasy referencyjnej w rankingu 1000 klas


<img width="1023" height="904" alt="image" src="https://github.com/user-attachments/assets/d9310a11-bfe8-4eae-a290-93ad53176717" />


- 13 z 17 zdjęć: top-1 trafiony przez **wszystkie** 6 modeli.
- #3 ladybug: 5/6 (myli się MobileNetV3-small).
- #13 Siberian husky: 2/6 (VGG-16, EfficientNet-B0).
- #14 tabby i #16 laptop: **0/6**.

### 3.4 Wpływ rozmiaru paczki (zakres dodatkowy)

Czas [ms/obraz], CUDA T4, sam forward:

| Model | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 |
|---|---|---|---|---|---|---|
| AlexNet | 1,63 | 0,95 | 0,62 | 0,56 | 0,33 | 0,33 |
| VGG-16 | 9,21 | 7,73 | 6,99 | 8,22 | 5,05 | 4,77 |
| ResNet-18 | 2,56 | 1,47 | 1,21 | 1,18 | 0,90 | 0,86 |
| ResNet-50 | 6,71 | 3,68 | 3,30 | 3,27 | 2,87 | 2,84 |
| MobileNetV3-small | 5,28 | 2,85 | 1,64 | 0,70 | 0,32 | 0,22 |
| EfficientNet-B0 | 7,73 | 3,98 | 2,60 | 1,17 | 1,16 | 1,10 |

<img width="790" height="490" alt="image" src="https://github.com/user-attachments/assets/535dfe5a-0c0e-48e0-ba9d-e36326a27952" />


Pomiar paczek: 10 rozgrzewek, 40 powtórzeń (te same parametry co pomiar główny). Wartości dla b=1 różnią się od pomiaru głównego o 2–16% (np. ResNet-50: 6,71 vs 5,78 ms), to rozrzut między seriami na tym samym sprzęcie.

### 3.5 CPU vs GPU (zakres dodatkowy)

Czas [ms/obraz], sam forward, 3 rozgrzewki, 10 powtórzeń:

| Model | CPU b=1 | GPU b=1 | Przysp. b=1 | CPU b=16 | GPU b=16 | Przysp. b=16 |
|---|---|---|---|---|---|---|
| AlexNet | 36,05 | 2,27 | 15,9× | 19,39 | 0,35 | 54,9× |
| VGG-16 | 392,24 | 9,30 | 42,2× | 413,42 | 4,90 | 84,4× |
| ResNet-18 | 55,38 | 3,02 | 18,3× | 50,73 | 0,87 | 58,1× |
| ResNet-50 | 117,17 | 5,81 | 20,2× | 151,68 | 2,73 | 55,5× |
| MobileNetV3-small | 9,17 | 5,05 | 1,8× | 5,35 | 0,36 | 14,7× |
| EfficientNet-B0 | 37,72 | 7,85 | 4,8× | 48,21 | 1,18 | 40,8× |

<img width="889" height="440" alt="image" src="https://github.com/user-attachments/assets/3c138f8e-ff1c-44ea-a6c2-79a16f397ab6" />


## 4. Analiza i interpretacja

### 4.1 Ograniczenia wniosków

- N = 17, więc przy top-1 = 88,2% przedział ufności 95% wynosi około ±15 p.p. Różnica 88,2% vs 82,4% to **jedno zdjęcie** (15 vs 14 trafień) i nie jest istotna statystycznie.
- Własne top-1 (76,5–88,2%) jest wyższe niż opublikowane ImageNet (56,5–80,9%) dla wszystkich 6 modeli: zdjęcia z Commons są „łatwe” (wyraźny obiekt, dobry kadr). Kolejność na własnym zbiorze nie odtwarza kolejności ImageNet: ResNet-50 V2 (najlepszy opublikowany, 80,9%) ma tu 82,4%, czyli o jedno zdjęcie mniej niż EfficientNet-B0 i VGG-16.
- ResNet-50 V2 daje klasie referencyjnej tylko 27,0–65,7% nawet przy trafieniach (zebra: 36,7%, podczas gdy AlexNet, VGG-16, ResNet-18 i MobileNetV3-small dają ≈ 100%). Wagi V2 mają łagodniejszy rozkład softmaksu, więc niski softmax ≠ gorsza dokładność.
- Najniższa rozdzielczość: #17 coffee mug (240×240). Wszystkie modele trafiają top-1, ale z bardzo różną pewnością: AlexNet 9,6%, ResNet-18 32,9%, ResNet-50 29,9%, MobileNetV3-small 58,3%, VGG-16 63,9%, EfficientNet-B0 73,6%.

### 4.2 Analiza błędów (4 zdjęcia z ≥1 błędem top-1)

| # | Referencja | Top-1 modeli | Pozycja ref. (Alex / VGG / R18 / R50 / MobV3 / EffB0) |
|---|---|---|---|
| 3 | ladybug | MobileNetV3: leaf beetle (69,2%); reszta: ladybug | 1 / 1 / 1 / 1 / **2** / 1 |
| 13 | Siberian husky | Eskimo dog (Alex, R18, R50), collie (MobV3); trafiają VGG i EffB0 | 3 / 1 / 2 / 2 / 3 / 1 |
| 14 | tabby | tiger cat (VGG, R18, R50, MobV3, EffB0), lynx (Alex) | **7** / 2 / 4 / 2 / 3 / 2 |
| 16 | laptop | notebook (wszystkie) | 2 / 2 / 2 / **5** / 2 / 3 |

Poprawna klasa nigdy nie wypadła poza top-7; top-5 = 100% dla 5 modeli, AlexNet 94,1% (tabby, pozycja 7).

**#14 tabby (0/6).** „tiger cat” i „tabby” to sąsiednie klasy kotów pręgowanych o umownej granicy. 5 modeli stawia klasę referencyjną na pozycji 2–4; „tiger cat” prowadzi z wynikiem 20,6–52,8%. AlexNet (pozycja 7) odpowiada lynx (29,8%), coyote (15,4%), red fox (14,4%): wpływ śnieżnego tła i silnego kontrastu ogona. Błąd wynika z podobieństwa klas, nie z nierozpoznania obiektu.

<img width="1282" height="390" alt="image" src="https://github.com/user-attachments/assets/48f016de-b716-4d56-b9c5-0394722f61b4" />


**#16 laptop (0/6).** ImageNet ma dwie klasy opisujące ten sam obiekt: „laptop” i „notebook”. Wszystkie modele wybierają „notebook” (AlexNet 75,3%, VGG-16 84,7%, ResNet-18 71,8%, MobileNetV3-small 71,5%, EfficientNet-B0 52,3%, ResNet-50 26,1%), a „laptop” zajmuje pozycję 2–3. Wyjątek to ResNet-50 (pozycja 5; klasa „laptop” 2,4%): na 2. miejscu „space bar” (17,8%) i na 3. „modem” (6,5%). Zdjęcie to produkt na białym tle (wycięty PNG), a nie scena z kontekstem.

<img width="1365" height="380" alt="image" src="https://github.com/user-attachments/assets/5c1dba4a-ef4a-4b82-935d-4dde3947b234" />


**#13 Siberian husky (2/6).** Eskimo dog, malamute i husky są wizualnie bardzo podobne. Trafiają VGG-16 (51,5% vs 39,8% Eskimo dog) i EfficientNet-B0 (50,9% vs 36,1%). ResNet-18 (45,1% vs 41,4%) i ResNet-50 (35,5% vs 29,5%) przegrywają o 3,7 i 6,0 p.p. AlexNet daje Eskimo dog (30,9%), Leonberg (29,4%), husky na 3. miejscu (19,6%). MobileNetV3-small wskazuje collie (25,0%), a husky jest dopiero na 3. miejscu (15,3%).

<img width="1341" height="386" alt="image" src="https://github.com/user-attachments/assets/f9a469fe-0fd4-40a9-b2e6-9d8a141726d8" />


**#3 ladybug (5/6).** Tylko MobileNetV3-small wybiera „leaf beetle” (69,2% vs 30,6% dla ladybug). Owad zajmuje małą część kadru, a tło to duży liść; klasy są pokrewne. Pozostałe modele dają ladybug 29,2–84,3%.

<img width="1346" height="390" alt="image" src="https://github.com/user-attachments/assets/e76ea836-cc2a-42c4-8355-3f7a3e0c260b" />


**Wnioski z błędów:** 3 z 4 zdjęć z błędem to pary klas niemal synonimicznych (tabby/tiger cat, laptop/notebook, husky/Eskimo dog). Najgorszy top-3 mają AlexNet, ResNet-18 i ResNet-50 (94,1%); najgorszy top-1 — MobileNetV3-small (76,5%), jako jedyny pomylił się na wyraźnym, typowym obiekcie (#3).

### 4.3 Wybór modelu

**Serwer (maks. dokładność): EfficientNet-B0.** Top-1 88,2%, top-3/5 100%, 5,3 mln parametrów, 8,02 ms (b=1), 1,10 ms/obraz przy b=32. VGG-16 ma identyczne metryki, ale 138,4 mln parametrów i jest 4,3× wolniejszy przy b=32 (4,77 ms). Zastrzeżenie: przewaga nad ResNet-50 V2 (82,4%) to jedno zdjęcie, a opublikowane top-1 na ImageNet-1K ma ResNet-50 V2 wyższe (80,9% vs 77,7%). ResNet-50 V2 jest więc równorzędnym kandydatem (2,84 ms/obraz przy b=32).

**Edge / wideo (szybkość i mały rozmiar).** Budżet klatki przy 30 FPS = 33,3 ms; po rezerwie 15 ms na pozostałe etapy na forward zostaje **18,3 ms**.
- Na GPU T4 (b=1) mieszczą się wszystkie modele (1,60–9,02 ms), więc ten pomiar nie rozstrzyga.
- Na CPU (b=1) mieści się tylko **MobileNetV3-small: 9,17 ms**. Pozostałe przekraczają budżet: AlexNet 36,05 ms, EfficientNet-B0 37,72 ms (więcej niż cały odstęp między klatkami, 33,3 ms), ResNet-18 55,38 ms, ResNet-50 117,17 ms, VGG-16 392,24 ms.
- Rekomendacja: **MobileNetV3-small** (2,5 mln parametrów, top-1 76,5%, top-3/5 100%, 9,17 ms na CPU). Przy dostępnym GPU: **EfficientNet-B0** (8,02 ms, top-1 88,2%), czyli +11,8 p.p. (2 zdjęcia) wobec MobileNetV3-small.
- Pomiar CPU pochodzi z procesora środowiska Colab, a nie z urządzenia docelowego.

### 4.4 Obserwacje o czasie

- Czas nie jest proporcjonalny do liczby parametrów: AlexNet (61,1 mln) = 1,60 ms, MobileNetV3-small (2,5 mln) = 4,95 ms przy b=1 na GPU. Przy małej paczce dominuje narzut uruchamiania wielu małych kerneli.
- Wzrost paczki b=1 → b=32 skraca czas na obraz: MobileNetV3-small 24× (5,28 → 0,22 ms), EfficientNet-B0 7,0× (7,73 → 1,10 ms), AlexNet 4,9×, ResNet-18 3,0×, ResNet-50 2,4×, VGG-16 1,9×. Przy b=32 najszybszy jest MobileNetV3-small (0,22 ms), przy b=1 AlexNet (1,63 ms).
- Przyspieszenie GPU względem CPU: od 1,8× (MobileNetV3-small, b=1) do 42,2× (VGG-16, b=1); przy b=16 od 14,7× do 84,4×.
- Ograniczenia: pomiar bez preprocessingu; rozrzut między seriami dla b=1 sięga 16% (ResNet-50: 6,71 vs 5,78 ms), więc różnice poniżej ok. 15% między modelami nie są wiarygodne; pomiar CPU pochodzi z procesora Colaba, nie z urządzenia docelowego.

## 5. Wnioski

1. Na 17 zdjęciach najlepsze top-1 mają **EfficientNet-B0 i VGG-16 (88,2%)**, najsłabszy MobileNetV3-small (76,5%). Top-5 = 100% dla 5 z 6 modeli; różnice między modelami to 1–2 zdjęcia i nie są istotne statystycznie (±15 p.p.).
2. **EfficientNet-B0** łączy najwyższe top-1/top-3 z małym rozmiarem (5,3 mln) i czasem 8,02 ms; razem z MobileNetV3-small tworzy front Pareto (parametry).
3. Serwer: EfficientNet-B0 (ew. ResNet-50 V2 wg opublikowanego top-1 80,9%). Edge/wideo na CPU: **MobileNetV3-small** (jedyny w budżecie 18,3 ms: 9,17 ms); na GPU EfficientNet-B0.
4. Błędy wynikają głównie z niejednoznaczności klas ImageNet (tabby/tiger cat, laptop/notebook, husky/Eskimo dog); poprawna klasa zawsze mieściła się w top-7.
5. Zbiór jest mały i „łatwy” (13/17 zdjęć trafione przez wszystkie modele), więc nie rozróżnia dobrze modeli o zbliżonej jakości.

**Kierunki poprawy:** zbiór ≥ 100 zdjęć z trudnymi przypadkami (zasłonięcia, nietypowy kadr, słabe światło, małe obiekty); pomiar czasu na urządzeniu docelowym; pomiar pełnego potoku (z preprocessingiem) dla scenariusza wideo.
