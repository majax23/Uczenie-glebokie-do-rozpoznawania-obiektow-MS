# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów  
**Zajęcia nr / temat:** 10. Transfer learning: własny rozpoznawacz obiektów  
**Autor / grupa:** Maja Świniarska GL.04  
**Data:** 16.12.2026

## 1. Cel ćwiczenia

Porównanie dwóch strategii transfer learningu w klasyfikacji zdjęć 5 gatunków zwierząt: ekstrakcji cech (zamrożony backbone) i fine-tuningu (trening całej sieci). 

Zakres rozszerzony: druga architektura, krótki fine-tuning po wytrenowaniu głowicy oraz własna sieć uczona od zera.

## 2. Metoda i implementacja

**Narzędzia:** PyTorch 2.14.1, torchvision, Google Colab (GPU Tesla T4). 

**[Notatnik z kodem](https://github.com/majax23/Uczenie-glebokie-do-rozpoznawania-obiektow-MS/blob/main/LAB10_Zadanie_Maja_Swiniarska.ipynb)**

### 2.1. Dane

Źródło: [Animal Image Classification – 5 Species](https://www.kaggle.com/datasets/miadul/animal-image-classification-5-species) (Kaggle), 629 zdjęć. Klasa `deep` to jeleń: w nazwie katalogu autora zbioru jest literówka (powinno być *deer*).

- **Duplikaty.** Znaleziono 23 identyczne kopie (porównanie pikseli) i 1 parę niemal identyczną (skrót dHash, próg 24 z 256 bitów). Kopie usunięto, a podobną parę umieszczono w jednej części podziału. Zostało 606 zdjęć.
- **Własny podział.** W oryginalnym podziale 12 grup takich samych zdjęć występowało w więcej niż jednej części, co mogłoby zawyżyć wynik. Dane podzielono więc od nowa w proporcji 70/15/15, osobno w każdej klasie i przed augmentacją.

| Klasa | Trening | Walidacja | Test | Razem |
|:---|---:|---:|---:|---:|
| cat (kot) | 84 | 19 | 18 | 121 |
| cow (krowa) | 71 | 16 | 16 | 103 |
| deep (jeleń) | 81 | 18 | 18 | 117 |
| dog (pies) | 100 | 22 | 22 | 144 |
| lion (lew) | 84 | 19 | 18 | 121 |
| **Razem** | **420** | **94** | **92** | **606** |

### 2.2. Konfiguracja

| Wariant | Uczone warstwy | LR (Adam) | Epoki |
|:---|:---|---:|---:|
| Ekstrakcja cech | głowica | 1e-3 | 10 |
| Fine-tuning | cała sieć | 1e-4 | 10 |
| Głowica, potem fine-tuning | głowica, następnie cała sieć | 1e-3, następnie 1e-4 | 10 + 5 |
| Własna sieć od zera | cała sieć | 1e-3 | 40 |

- **Modele:** ResNet-18 (główny) i EfficientNet-B0, oba z wagami ImageNet i głowicą wymienioną na 5 wyjść.
- **Własna sieć:** 4 bloki Conv 3×3 – BatchNorm – ReLU – MaxPool (32, 64, 128, 256 kanałów), globalne uśrednianie, dropout 0,3, warstwa liniowa.
- **Augmentacja (tylko trening):** `RandomResizedCrop(224)`, `RandomHorizontalFlip`. Walidacja i test: `Resize(256)`, `CenterCrop(224)`. Normalizacja ImageNet.
- **Pozostałe:** partia 16, strata CrossEntropyLoss, ziarno 0.

### 2.3. Zasady porównania

- W obrębie architektury obie strategie startują z tych samych wag, łącznie z nową głowicą.
- Oceniane są wagi z pierwszej epoki o najwyższej trafności walidacyjnej. W wariancie etapowym wybór dotyczy epok dostrajania.
- Zbioru testowego użyto raz, po zakończeniu wszystkich treningów.
- Trafność treningową mierzono po epoce, bez augmentacji. Czas obejmuje same kroki uczenia, bez ewaluacji.
- W ekstrakcji cech backbone działa w trybie `eval()`, więc statystyki BatchNorm też się nie zmieniają.

Najważniejsze fragmenty kodu:

```python
# ekstrakcja cech: najpierw zamrożenie, potem nowa głowica
m.requires_grad_(False)
m.fc = nn.Linear(m.fc.in_features, n_classes)

# wspólny punkt startu obu strategii
ft.load_state_dict(fe.state_dict())

# do optymalizatora trafiają tylko uczone parametry
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=lr)
```

## 3. Wyniki

### 3.1. Zestawienie wariantów

| Wariant | Uczone parametry | Wybrana epoka | Val acc [%] | Test acc [%] | Błędy testowe | Czas [s] |
|:-----------------------|----------:|------:|------:|------:|------:|------:|
| **ResNet-18: ekstrakcja cech** | 2 565 | 10 | 100,00 | **98,91** | 1 / 92 | 9,4 |
| **ResNet-18: fine-tuning** | 11 179 077 | 4 | 97,87 | **97,83** | 2 / 92 | 17,4 |
| EfficientNet-B0: ekstrakcja cech | 6 405 | 10 | 100,00 | 100,00 | 0 / 92 | 12,2 |
| EfficientNet-B0: fine-tuning | 4 013 953 | 9 | 100,00 | 98,91 | 1 / 92 | 25,2 |
| ResNet-18: głowica, potem fine-tuning | 2 565 / 11 179 077 | 2* | 97,87 | 97,83 | 2 / 92 | 17,2 |
| Własna sieć od zera | 390 181 | 27 | 63,83 | 57,61 | 39 / 92 | 43,1 |

\* Wariant etapowy: epoka 2 dostrajania, parametry podano dla obu etapów, czas to suma 9,4 s (głowica) i 7,8 s (dostrajanie). Jedno zdjęcie testowe to 1,09 p.p. trafności.

### 3.2. Krzywe uczenia

![Rys. 1. ResNet-18: ekstrakcja cech i fine-tuning](wyniki_lab10/krzywe_resnet18.png)

![Rys. 2. EfficientNet-B0: ekstrakcja cech i fine-tuning](wyniki_lab10/krzywe_efficientnet.png)

![Rys. 3. Dostrajanie po wytrenowaniu głowicy (epoka 0 = stan przed dostrajaniem) i własna sieć](wyniki_lab10/krzywe_etapowy_wlasna.png)

### 3.3. Błędy i predykcje (ResNet-18)

![Rys. 4. Macierze pomyłek na zbiorze testowym](wyniki_lab10/macierze_pomylek.png)

![Rys. 5. Predykcje obu modeli na tych samych zdjęciach testowych; dwa pierwsze to wszystkie zdjęcia z błędem](wyniki_lab10/predykcje.png)

## 4. Analiza i interpretacja

**Ekstrakcja cech a fine-tuning.** Ekstrakcja cech dała o 1,09 p.p. wyższą trafność testową i trenowała się 1,85 raza krócej. W EfficientNet-B0 różnica trafności jest taka sama, a czas krótszy 2,07 raza. Różnica trafności to jednak tylko jedno zdjęcie, więc pewna jest przewaga w czasie, a nie w jakości.

**Skąd wysoki wynik samej głowicy.** ImageNet zawiera m.in. rasy psów i kotów oraz lwa, więc gotowe cechy dobrze pasują do tego zadania. Po fine-tuningu trafność treningowa ResNet-18 sięga 100% już w 4. epoce, a walidacyjna waha się dalej między 95,74% a 97,87%. Dalszy trening nie poprawiał więc generalizacji.

**Pomyłki.**

- *Cielę rozpoznane jako pies* – błąd obu modeli. Zwierzę leży, ma jednolitą jasnobrązową sierść i nie ma rogów ani łat, a tłem jest trawa, częsta też na zdjęciach psów.
- *Lew rozpoznany jako krowa* – błąd tylko fine-tuningu. Zdjęcie pokazuje całą sylwetkę z boku na białym tle, podobnie jak część zdjęć krów.

Są to prawdopodobne przyczyny. Ich potwierdzenie wymagałoby np. map Grad-CAM.

**Dwie architektury.** EfficientNet-B0 miał w obu strategiach o 1 błąd mniej niż ResNet-18, ale trenował się dłużej: 1,30 raza przy ekstrakcji cech i 1,45 raza przy fine-tuningu. Mniejsza liczba parametrów całej sieci nie oznaczała więc krótszego treningu.

**Fine-tuning po wytrenowaniu głowicy.** Dodatkowe 7,8 s treningu obniżyło trafność testową z 98,91% do 97,83% (−1,09 p.p.), a walidacyjną ze 100% do 97,87%. Głowica osiągnęła wcześniej 100% na treningu i walidacji, więc na tych zbiorach nie było już czego poprawiać.

**Własna sieć.** Trafność testowa 57,61% jest wyższa od losowej (20%), ale o 41,30 p.p. niższa niż w ekstrakcji cech ResNet-18, przy czasie 4,59 raza dłuższym. W wybranej epoce trafność treningowa (62,38%) i walidacyjna (63,83%) są podobnie niskie, co wskazuje na niedouczenie. 420 zdjęć i 40 epok nie wystarczyło do nauczenia cech od zera.

**Ograniczenia.**

- Zbiór testowy ma 92 zdjęcia, a każdy wariant trenowano raz. Wynik 100% oznacza brak błędów na tych zdjęciach, a nie model bezbłędny.
- Strategie różnią się zakresem uczonych warstw i LR, więc porównanie dotyczy całych konfiguracji.

## 5. Wnioski

1. Na tym zbiorze lepiej sprawdziła się **ekstrakcja cech**: 98,91% wobec 97,83%, 9,4 s wobec 17,4 s i 1 błąd wobec 2.
2. Najwyższą trafność testową (100%) uzyskał EfficientNet-B0 z ekstrakcją cech, w 12,2 s.
3. Fine-tuning, także po wytrenowaniu głowicy, nie poprawił wyniku.
4. Przy 420 zdjęciach treningowych transfer learning ma zdecydowaną przewagę nad treningiem od zera (97,83–100% wobec 57,61%).

**Kierunki poprawy:** powtórzenie treningów dla kilku ziaren lub walidacja krzyżowa, większy zbiór testowy, odmrożenie samego `layer4` zamiast całej sieci, dłuższy trening własnej sieci.
