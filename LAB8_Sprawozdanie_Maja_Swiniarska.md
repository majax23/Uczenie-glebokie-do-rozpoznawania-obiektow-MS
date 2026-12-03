# Sprawozdanie - Laboratorium 8

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów

**Zajęcia nr / temat:** 8 - ResNet: blok rezydualny i głębokie sieci

**Autor / grupa:** Maja Świniarska GL.04

**Data:** 02.12.2026

## 1. Cel ćwiczenia

Zbadanie wpływu głębokości i połączeń rezydualnych na trening i trafność klasyfikacji. Porównanie 4 modeli: (2,2,2) i (4,4,4), każdy w wersji plain i residual, na FashionMNIST. Zakres dodatkowy: głębokość (8,8,8), normy gradientów, CIFAR-10.

## 2. Metoda i implementacja

- **[Notatnik z kodem](https://github.com/majax23/Uczenie-glebokie-do-rozpoznawania-obiektow-MS/blob/main/LAB8_Zadanie_Maja_Swiniarska.ipynb)**
- **Narzędzia:** PyTorch 2.14.1 (CUDA), torchvision, matplotlib, Google Colab (GPU).
- **BasicBlock:** Conv3×3 → BN → ReLU → Conv3×3 → BN → (+ skrót) → ReLU. Skrót: identity przy zgodnych kształtach, projekcja 1×1 + BN przy zmianie liczby kanałów lub stride. Flaga `residual=False` usuwa skrót (plain).
- **ResNetSmall:** stem Conv3×3 (16 kanałów) → 3 etapy (16 / 32 / 64 kanały, stride 2 w pierwszym bloku etapów 2 i 3) → GAP → Linear(64 → 10).
- **Test kształtów bloku:**

| Wejście | Wyjście | Skrót |
|---|---|---|
| 16×28×28 | 16×28×28 | identity |
| 16×28×28 | 32×28×28 | projekcja 1×1, stride 1 |
| 16×28×28 | 32×14×14 | projekcja 1×1, stride 2 |

- **Dane:**
  - FashionMNIST: 54 000 train / 6 000 val / 10 000 test, wejście 1×28×28.
  - CIFAR-10: 45 000 / 5 000 / 10 000, wejście 3×32×32.
  - Normalizacja: średnia i odchylenie standardowe zbioru. Bez augmentacji.
- **Wspólny protokół dla wszystkich modeli:**
  - Adam, lr = 1e-3, batch 128, 8 epok, CrossEntropyLoss.
  - Ten sam podział danych (seed 0), ta sama kolejność batchy i ten sam seed inicjalizacji wag.
  - Walidacja co epokę, zbiór testowy użyty tylko raz, do końcowej oceny.

## 3. Wyniki

### 3.1. FashionMNIST — strata treningowa w kolejnych epokach

| Epoka | plain (2,2,2) | residual (2,2,2) | plain (4,4,4) | residual (4,4,4) |
|---|---|---|---|---|
| 1 | 0.5482 | 0.4929 | 0.6382 | 0.4635 |
| 2 | 0.3014 | 0.2997 | 0.3577 | 0.2875 |
| 3 | 0.2551 | 0.2497 | 0.2959 | 0.2428 |
| 4 | 0.2295 | 0.2210 | 0.2639 | 0.2193 |
| 5 | 0.2107 | 0.2001 | 0.2416 | 0.1954 |
| 6 | 0.1930 | 0.1840 | 0.2245 | 0.1769 |
| 7 | 0.1824 | 0.1695 | 0.2112 | 0.1672 |
| 8 | **0.1680** | **0.1559** | **0.2010** | **0.1522** |

<img width="889" height="490" alt="image" src="https://github.com/user-attachments/assets/7ad37f79-9f4f-4780-93ac-cfcbe6d82eb2" />


<img width="890" height="490" alt="image" src="https://github.com/user-attachments/assets/a865c8b0-ff0b-4890-905f-cabc529fc321" />


### 3.2. FashionMNIST — trafność testowa

| Model | Strata (ep. 8) | Test acc [%] | Czas [s] |
|---|---|---|---|
| plain (2,2,2) | 0.1680 | **91.45** | 152 |
| residual (2,2,2) | 0.1559 | 90.95 | 151 |
| plain (4,4,4) | 0.2010 | 91.30 | 167 |
| residual (4,4,4) | 0.1522 | 91.29 | 174 |

Różnica w trafności testowej (residual − plain): **−0.50 p.p.** dla (2,2,2) i **−0.01 p.p.** dla (4,4,4).

### 3.3. Porównanie architektur z torchvision ResNet-18

| Model | Parametry | Bloki | Wejście (C×H×W) |
|---|---|---|---|
| plain (2,2,2) | 172 218 | 6 | 1×28×28 |
| residual (2,2,2) | 174 970 | 6 | 1×28×28 |
| plain (4,4,4) | 366 650 | 12 | 1×28×28 |
| residual (4,4,4) | 369 402 | 12 | 1×28×28 |
| torchvision resnet18 | 11 689 512 | 8 | 3×224×224 |

Różnica między wariantem residual a plain wynosi 2 752 parametry. Pochodzą one z dwóch projekcji 1×1 wraz z ich BN (przejścia 16→32 i 32→64). ResNet-18 ma około 32–68 razy więcej parametrów niż modele małe.

### 3.4. Zakres dodatkowy — głębokość (8,8,8), FashionMNIST

| Układ | Strata plain | Strata residual | Test plain [%] | Test residual [%] | Różnica [p.p.] |
|---|---|---|---|---|---|
| (2,2,2) | 0.1680 | 0.1559 | 91.45 | 90.95 | −0.50 |
| (4,4,4) | 0.2010 | 0.1522 | 91.30 | 91.29 | −0.01 |
| (8,8,8) | 0.2829 | 0.1603 | 88.41 | 90.85 | **+2.44** |

Plain (8,8,8) w 1. epoce: strata 0.9989 i val acc 68.65%. Residual (8,8,8) w 1. epoce: strata 0.4908 i val acc 85.17%.

<img width="889" height="490" alt="image" src="https://github.com/user-attachments/assets/67b1da14-127f-40c5-ab2c-a13c11c34ef7" />


### 3.5. Zakres dodatkowy — normy gradientów (świeża inicjalizacja, średnia z 20 batchy)

| Model | stem.conv | blok1.conv1 | ostatni blok.conv2 |
|---|---|---|---|
| plain (2,2,2) | 0.328 | 0.913 | 0.335 |
| residual (2,2,2) | 0.285 | 0.908 | 0.510 |
| plain (4,4,4) | 2.518 | 6.204 | 0.382 |
| residual (4,4,4) | 0.701 | 1.966 | 0.601 |
| plain (8,8,8) | **91.823** | **237.645** | 0.706 |
| residual (8,8,8) | 2.489 | 5.743 | 0.732 |

<img width="790" height="440" alt="image" src="https://github.com/user-attachments/assets/08765232-c789-4d3e-b1ca-220e2580b6f1" />


### 3.6. Zakres dodatkowy — CIFAR-10

| Model | Strata (ep. 8) | Test acc [%] | Parametry | Wejście |
|---|---|---|---|---|
| plain (2,2,2) | 0.4526 | 77.64 | 172 506 | 3×32×32 |
| residual (2,2,2) | 0.4390 | 77.48 | 175 258 | 3×32×32 |
| plain (4,4,4) | 0.6525 | 73.37 | 366 938 | 3×32×32 |
| residual (4,4,4) | 0.3731 | **79.76** | 369 690 | 3×32×32 |
| torchvision resnet18 | — | — | 11 689 512 | 3×224×224 |

Różnica w trafności testowej (residual − plain): **−0.16 p.p.** dla (2,2,2) i **+6.39 p.p.** dla (4,4,4).

<img width="1389" height="490" alt="image" src="https://github.com/user-attachments/assets/a05832fa-8223-4199-bed4-ba4933dc8f0d" />


## 4. Analiza i interpretacja

- **Degradacja w sieci plain:**
  - FashionMNIST: końcowa strata treningowa rośnie z głębokością: 0.168 → 0.201 → 0.283 dla (2,2,2) → (4,4,4) → (8,8,8), czyli +68%.
  - CIFAR-10: strata rośnie z 0.453 do 0.653 (+44%), a trafność testowa spada z 77.64% do 73.37%.
  - Głębsza sieć gorzej dopasowuje się już do zbioru treningowego. To trudność optymalizacji, a nie przeuczenie.
- **Sieć residual nie degraduje:**
  - FashionMNIST: strata 0.156 → 0.152 → 0.160, czyli praktycznie stała.
  - CIFAR-10: strata spada z 0.439 do 0.373, a trafność rośnie z 77.48% do 79.76%.
- **Ta sama głębokość, plain vs residual:**
  - Residual ma niższą stratę treningową w każdej konfiguracji.
  - Różnica straty rośnie z głębokością: −0.012 dla (2,2,2), −0.049 dla (4,4,4), −0.123 dla (8,8,8).
  - Przy płytkich sieciach trafność testowa jest praktycznie równa (różnice ≤ 0.5 p.p., w granicach szumu).
  - Przewaga residual pojawia się przy większej głębokości: +2.44 p.p. dla FashionMNIST (8,8,8) i +6.39 p.p. dla CIFAR-10 (4,4,4).
- **Zbiór trudniejszy wcześniej ujawnia degradację:** na CIFAR-10 wystarczy (4,4,4), na FashionMNIST dopiero (8,8,8).
- **Gradienty:**
  - W sieci plain norma gradientu w stemie rośnie z głębokością: 0.33 → 2.52 → 91.8 (×280).
  - W sieci residual: 0.28 → 0.70 → 2.49 (×9).
  - Przy (8,8,8) gradient w pierwszych warstwach sieci plain jest około 37 razy większy niż w residual. Wskazuje to na niestabilny (eksplodujący), a nie zanikający gradient.
  - To zgodne z obserwacją He i in., że w sieciach plain z BN zanikanie gradientu nie jest głównym wyjaśnieniem degradacji.
  - Skrót tożsamościowy stabilizuje skalę gradientu.
- **Ograniczenia:**
  - Jeden przebieg na konfigurację (jeden seed), więc różnice poniżej około 0.5 p.p. są nieistotne.
  - Tylko 8 epok, bez augmentacji i bez harmonogramu lr.
  - Trafność walidacyjna waha się o 1–2 p.p. między epokami.

## 5. Wnioski

1. Zwiększenie głębokości sieci plain pogarsza trening. Na FashionMNIST strata rośnie z 0.168 do 0.283 (z (2,2,2) do (8,8,8)), a trafność spada z 91.45% do 88.41%. Na CIFAR-10 trafność spada z 77.64% do 73.37% (z (2,2,2) do (4,4,4)).
2. W sieciach residual głębokość nie pogarsza treningu. Na CIFAR-10 głębszy model jest lepszy: 79.76% wobec 77.48%.
3. Przy tej samej głębokości połączenia rezydualne zawsze obniżają stratę treningową. Przewaga w trafności testowej rośnie z głębokością: od około 0 p.p. przy (2,2,2), przez +2.44 p.p. przy FashionMNIST (8,8,8), do +6.39 p.p. przy CIFAR-10 (4,4,4).
4. Koszt skrótów jest pomijalny: +2 752 parametrów (+0.7–1.6%) i podobny czas treningu.
5. Kierunki poprawy: kilka seedów i średnia z odchyleniem, więcej epok z harmonogramem lr (np. cosine), augmentacja dla CIFAR-10, wstępnie wytrenowany ResNet-18 jako baseline.
