# Mapy głębi: sieci MDE, SGBM, korekcja, fuzja TSDF i ewaluacja

Projekt z przedmiotu **Przetwarzanie i analiza cyfrowych danych przestrzennych i budowlanych metodami
sztucznej inteligencji** (AGH), temat: **mapy głębi**.
Na zdjęciach z kamery stereo wykonanych w pomieszczeniu (*students room*, 4 sekwencje, 258 par stereo)
porównujemy mapy głębi z czterech monokularnych sieci neuronowych (MDE) z mapami z dopasowania stereo SGBM.
Mapy MDE korygujemy na podstawie SGBM, łączymy metodą TSDF w mesh i oceniamy względem ground truth
(chmury punktów TLS i map głębi GT z serwisu RODBUK AGH).

> **Autorzy:** Katarzyna Drożdż, Oliwia Grądzka, Laura Wojtyla, Natalia Kadłuczka, Radosław Górecki · **Rok akademicki:** 2026/2027

---

## Spis treści
- [Wprowadzenie: dane i cel](#wprowadzenie)
- [Zgodność z wymaganiami projektu](#zgodność-z-wymaganiami-projektu)

1. [Realizacja poszczególnych etapów pracy](#1-realizacja-poszczególnych-etapów-pracy)
2. [Workflow](#2-workflow)
3. [Dane](#3-dane)
4. [Instalacja i uruchomienie](#4-instalacja-i-uruchomienie)
5. [Metodyka](#5-metodyka)
6. [Wyniki](#6-wyniki)
7. [Wnioski](#7-wnioski)
8. [Struktura repozytorium](#8-struktura-repozytorium)

---

## Wprowadzenie

### Czym jest mapa głębi
**Mapa głębi** to obraz, w którym każdy piksel zamiast jasności przechowuje **odległość od kamery** do
widocznego punktu (w metrach). Znając tę odległość i parametry kamery, można odtworzyć scenę w 3D:
jako chmurę punktów albo powierzchnię (mesh). Mapę głębi można uzyskać m.in.:
- **z pary zdjęć stereo**: z przesunięcia (paralaksy) tego samego punktu na zdjęciu lewym i prawym (np. SGBM),
- **z jednego zdjęcia**: za pomocą sieci neuronowej (MDE, *monocular depth estimation*), która „zgaduje”
  odległość na podstawie wyglądu sceny.

### Cel projektu
Sprawdzić, jak dokładne są mapy głębi z **czterech gotowych sieci MDE** w porównaniu z klasyczną metodą
stereo **SGBM**, czy sieci da się **poprawić za pomocą SGBM** i jak wypada zbudowany z nich **model 3D
pomieszczenia**. Wszystko porównujemy z bardzo dokładnym **skanem laserowym** tego samego pomieszczenia
(*ground truth*, GT).

### Skąd są dane

| Dane | Źródło | Opis |
|---|---|---|
| Zdjęcia stereo | MS Teams (od prowadzącego) | klatki z nagrań zbioru AGH VisualDepth po przetworzeniu przez ORB-SLAM3 (usunięta dystorsja, stereo-rektyfikacja); PNG 1280 × 960, w odcieniach szarości |
| Pozycje kamery (GT) | MS Teams (= folder `07_transformations_to_ground_truth_coordinate_system` zbioru) | pozycja lewej kamery w układzie skanu (x, y, z + kwaternion): trajektoria ORB-SLAM3 przeniesiona do układu skanu transformacją 6DoF wyznaczoną z markerów ArUco |
| Trajektoria SLAM | MS Teams | `poses.txt` w każdej sekwencji, pozycje kamery wyznaczone przez system SLAM |
| Parametry kamery | MS Teams (= `02_calibration_data/05_camera_data_for_stereorectified_images.yaml`) | ogniskowa f = 556,25 px, punkt główny (624,2; 479,5) px, baza stereo B = 30,4 cm |
| Sieci neuronowe | MS Teams | modele ONNX: UniDepth v2, Depth Anything V2 (ViT-L, *metric indoor*), Metric3D v2 (ConvNeXt-L), Depth Pro |
| Mapy głębi GT | [RODBUK AGH](https://agh.rodbuk.pl/dataset.xhtml?persistentId=doi:10.58032/AGH/TOGSQD), `01_students_room/08_ground_truth_depth_maps` | rzut chmury ze skanu na lewe zdjęcie (dla każdego piksela najbliższy punkt, filtry szumu); TIFF float32 w metrach, 0 = brak danych (np. okna) |
| Chmura punktów GT | RODBUK AGH, `01_students_room/05_ground_truth_point_cloud` | skan skanerem Leica C10 z 4 stanowisk, połączonych markerami ArUco (błąd rejestracji 2 mm) i ręcznie oczyszczony: 145 mln punktów (LAS, 2,9 GB) |

**Pochodzenie danych.** Wszystkie dane pochodzą ze zbioru **AGH VisualDepth** (AGH, Faculty of Geo-Data Science,
Geodesy, and Environmental Engineering), przygotowanego do oceny metod estymacji głębi z jednego zdjęcia (MDE).
Według opisu autorów:
- **Kamera stereo:** dwie kamery 1280 × 960 px (pole widzenia ok. 99° × 82°), baza 30 cm, synchronizacja
  zewnętrznym impulsem (ok. 3 µs), 10 klatek/s, nagrywane z ręki w wolnym marszu; kalibracja w modelu OpenCV.
- **Przetwarzanie zdjęć:** ORB-SLAM3 (usunięcie dystorsji, stereo-rektyfikacja, trajektoria kamery).
- **Skan (ground truth):** skaner Leica C10, w każdym pomieszczeniu 4 stanowiska, rejestracja w Leica Cyclone
  Register 360 na markerach ArUco (błąd 2 mm), potem ręczne usunięcie artefaktów.
- **Pozycje GT:** trajektoria ORB-SLAM3 przeniesiona do układu skanu jedną transformacją 6DoF
  (*multi-camera resection* na narożnikach markerów ArUco). Ponad 90% błędów reprojekcji jest poniżej 1 px,
  maksymalnie 2 px. Sekwencje są krótkie (10–30 s), żeby dryf SLAM był mały.
- **Mapy głębi GT:** punkty skanu rzutowane na lewe zdjęcie każdej klatki (najbliższy punkt na piksel,
  filtry szumu); brak głębi np. na szybach okien.

Zbiór zawiera dwie lokalizacje: `01_students_room` (używana w projekcie) i `02_yellow_hall` (korytarz,
97 mln punktów; nieużywany). Nie korzystamy też z surowych nagrań (rosbag2/MCAP), surowej kalibracji,
rzadkiej mapy ORB-SLAM3 ani współrzędnych markerów ArUco.

> Kolecki, J.; Malczewska, A. (2026). *AGH VisualDepth* (wersja 1). AGH University of Krakow.
> https://doi.org/10.58032/AGH/TOGSQD. Licencja CC BY 4.0.

### Ile mamy danych
Scena to **pokój studencki** (*students room*), nagrany 7 kwietnia 2026 r. w **czterech krótkich przejściach**
kamerą stereo (nazwy sekwencji to data i godzina nagrania).

| Sekwencja | Czas nagrania | Długość trasy kamery | Pary zdjęć stereo | Mapy i pozycje GT w zbiorze |
|---|--:|--:|--:|--:|
| 2026_04_07-14_05_46 | 12 s | 4,73 m | 61 | 135 |
| 2026_04_07-14_24_22 | 11 s | 3,52 m | 51 | 120 |
| 2026_04_07-14_24_55 | 13 s | 3,99 m | 62 | 149 |
| 2026_04_07-14_27_44 | 25 s | 5,01 m | 84 | 265 |
| **Razem** | **ok. 60 s** | **17,3 m** | **258 (516 zdjęć)** | **669** |

Mapy i pozycje GT są gęstsze niż zdjęcia stereo. Do obliczeń używamy tych **258**, które mają swoją parę
zdjęć. Rozmiar danych: zdjęcia 0,6 GB, modele ONNX 8,9 GB (cały folder z Teams, także nieużywane warianty),
mapy GT 3,1 GB, chmura GT 2,9 GB, czyli **ok. 15 GB**. Dlatego danych nie ma w repozytorium
(jak je przygotować: [3. Dane](#3-dane)).

### Co powstało (w liczbach)
- **1 548 map głębi z sieci**: 4 sieci × 258 zdjęć oraz warianty ze znaną ogniskową dla UniDepth i Depth Pro,
- **258 map głębi SGBM**,
- **24 warianty korekcji** (4 sieci × 3 metody × 2 zakresy), liczone w locie z [`correction_params.csv`](results/tables/correction_params.csv),
- **92 chmury punktów** (23 warianty × 4 sekwencje) i **44 modele 3D TSDF** (11 wariantów × 4 sekwencje),
- **15 996 wierszy metryk** (31 wariantów × 258 zdjęć × 2 maski pikseli) oraz rozkłady ECDF odległości do skanu.

---

## Zgodność z wymaganiami projektu

| Wymaganie | Gdzie |
|---|---|
| Kod źródłowy na GitHubie | to repozytorium: pakiet [`src/depthmaps/`](src/depthmaps/), skrypty [`scripts/`](scripts/) |
| README z opisem uruchomienia | [4. Instalacja i uruchomienie](#4-instalacja-i-uruchomienie) |
| Zależności w `requirements.txt` (venv) | [`requirements.txt`](requirements.txt): `pip install -r requirements.txt` instaluje wszystko |
| Mapy głębi z co najmniej 2 sieci | 4 sieci: UniDepth, Depth Anything V2, Metric3D, Depth Pro ([5.1](#51-monokularna-estymacja-głębi-etap-12)) |
| Porównanie z GT: ECDF lub inne metryki | ECDF + 8 metryk map głębi ([6.2](#62-metryki-map-głębi-b), [6.4](#64-chmury-punktów-w-układzie-gt-c2c-i-ecdf-a1a3)) |
| Chmury punktów | chmury dla wszystkich metod w układzie GT, z ewaluacją C2C ([6.4](#64-chmury-punktów-w-układzie-gt-c2c-i-ecdf-a1a3)) |
| Ponad minimum | SGBM, 3 metody korekcji, fuzja TSDF, trajektoria SLAM vs GT, czas działania, 22 testy, CI |
| Prezentacja | [`prezentacja_mapy_glebi.pptx`](prezentacja_mapy_glebi.pptx) |

---

## 1. Realizacja poszczególnych etapów pracy

| # | Etap | Skrypt | Wynik |
|---|---|---|---|
| 1 | MDE z wykorzystaniem modelu UniDepth | [`01_run_mde.py`](scripts/01_run_mde.py) | mapy `unidepth`, `unidepth_f` |
| 2 | MDE z wykorzystaniem innych modeli (Depth Anything V2, Metric3D, Depth Pro) | [`01_run_mde.py`](scripts/01_run_mde.py) | mapy `depth_anything`, `metric3d`, `depth_pro`, `depth_pro_f` |
| 3 | Obliczenie głębi metodą SGBM (OpenCV) | [`02_run_sgbm.py`](scripts/02_run_sgbm.py) | mapy `sgbm` |
| 4 | Liniowa korekcja MDE poprzez SGBM | [`03_fit_correction.py`](scripts/03_fit_correction.py) | [`correction_params.csv`](results/tables/correction_params.csv) |
| 5 | Fuzja map głębi metodą TSDF | [`05_tsdf_fusion.py`](scripts/05_tsdf_fusion.py) | meshe `.ply` |
| A1 | Obliczenie chmur punktów | [`06_point_clouds.py`](scripts/06_point_clouds.py) | chmury `.ply` |
| A2 | Transformacja chmur punktów do układu ground truth | [`06_point_clouds.py`](scripts/06_point_clouds.py), [`04_trajectory.py`](scripts/04_trajectory.py) | chmury w układzie GT, [`trajectory_ate.csv`](results/tables/trajectory_ate.csv) |
| A3 | Ewaluacja chmur punktów (odległość C2C, ECDF) | [`07_eval_clouds.py`](scripts/07_eval_clouds.py) | [`c2c_clouds.csv`](results/tables/c2c_clouds.csv), [`c2c_meshes.csv`](results/tables/c2c_meshes.csv) |
| B | Ewaluacja map głębi (wybrane metryki) | [`08_eval_depth_maps.py`](scripts/08_eval_depth_maps.py) | [`depth_metrics.csv`](results/tables/depth_metrics.csv) |

**Elementy dodatkowe:**
- **Trzy metody korekcji:** regresja liniowa (jak na wykładzie), RANSAC i metoda optymalizacyjna
  (minimalizacja funkcji straty Hubera). Każda w dwóch zakresach: osobno dla zdjęcia i wspólnie dla sekwencji.
- **Skalowanie znaną ogniskową** dla sieci, które same szacują ogniskową (UniDepth, Depth Pro): warianty `_f`.
- **Ocena meshy TSDF** względem chmury GT, a nie tylko chmur punktów.
- **Metryki na dwóch maskach:** cały ROI oraz tylko piksele, gdzie SGBM ma wynik. Druga maska daje
  uczciwe porównanie gęstych sieci MDE z pół-gęstym SGBM.
- **Analiza błędu w funkcji odległości.**
- **Porównanie trajektorii SLAM z GT** (ATE) jako weryfikacja transformacji do układu GT.
- **Pomiar czasu inferencji** każdej sieci (Apple M2, CPU).
- **Jakość kodu:** pakiet Pythona, konfiguracja w YAML, 22 testy jednostkowe, CI w GitHub Actions.

---

## 2. Workflow

```mermaid
flowchart LR
    L[Zdjęcie lewe] --> MDE[Sieć MDE<br/>UniDepth / DA V2 / Metric3D / Depth Pro]
    L --> SGBM
    R[Zdjęcie prawe] --> SGBM[SGBM<br/>OpenCV]
    MDE --> DM[Mapa głębi MDE]
    SGBM --> PAR[Mapa paralaks] --> SD["Głębia pół-gęsta<br/>d = f·B / p"]
    DM --> COR["Korekcja<br/>d' = a·d + b"]
    SD --> COR
    COR --> CD[Skorygowana mapa głębi]
    CAM[(Parametry kamery)] --> PC
    POSE[(Pozycje T_w_c)] --> PC
    DM --> PC[Chmura punktów<br/>w układzie GT]
    SD --> PC
    CD --> PC
    CD --> TSDF[Fuzja TSDF] --> MESH[Mesh]
    POSE --> TSDF
    PC --> EV[Ewaluacja C2C + ECDF]
    MESH --> EV
    GTC[(Chmura GT .las)] --> EV
    DM & SD & CD --> EVD[Metryki map głębi]
    GTD[(Mapy głębi GT)] --> EVD
```

---

## 3. Dane

Danych i modeli nie ma w repozytorium (razem ok. 15 GB). Po pobraniu trzeba je umieścić lokalnie w takim układzie:

```
01_dataset/                                   # z MS Teams
├── 01_images/<sekwencja>/left_*.png, right_*.png, poses.txt
├── 02_transformations_to_ground_truth/<sekwencja>/<znacznik>.txt   # x,y,z,qw,qx,qy,qz
└── 03_camera_data_for_stereorectified_images.yaml
02_neural_models/                             # z MS Teams (modele ONNX)
data/ground_truth/                            # z RODBUK AGH (doi:10.58032/AGH/TOGSQD)
├── depth_maps/<sekwencja>/<znacznik>.tif     # 01_students_room/08_ground_truth_depth_maps/*.zip
└── ground_truth_point_cloud.las              # 01_students_room/05_ground_truth_point_cloud/
```

Opis danych (źródła, liczby, parametry kamery) jest we [Wprowadzeniu](#wprowadzenie).
Do ewaluacji chmura GT (145 mln punktów) jest przycinana do prostopadłościanu wokół pozycji kamer (± 8 m) i przerzedzana do woksela 1 cm
(ok. 2,4 mln punktów); wynik trafia do pamięci podręcznej `outputs/gt/`.

---

## 4. Instalacja i uruchomienie

Wymagany Python 3.10–3.12 (open3d 0.19 nie ma paczek dla nowszych wersji; przetestowane na 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # wszystkie zależności + pakiet depthmaps z tego repozytorium

pytest                      # testy jednostkowe
./run_all.sh --limit 5      # szybki test całego pipeline'u (5 klatek / sekwencję)
./run_all.sh                # pełne przeliczenie
```

Każdy krok można też uruchomić osobno, np. `python scripts/01_run_mde.py --models unidepth --sequences 2026_04_07-14_05_46`.
Wszystkie parametry (ROI, SGBM, korekcja, TSDF, ewaluacja) są w [`configs/default.yaml`](configs/default.yaml).
Kroki pomijają wyniki, które już istnieją. Opcja `--overwrite` wymusza ponowne liczenie.

> **Uwaga:** w open3d 0.20 (macOS arm64) `ScalableTSDFVolume` zwraca pusty mesh, dlatego w
> `requirements.txt` przypięta jest wersja 0.19.0. Pozostałe wersje to te, na których projekt był liczony.

| Skrypt | Co robi | Wynik |
|---|---|---|
| `01_run_mde.py` | mapy głębi z 4 sieci (opcja `--models`) | `outputs/depth/<sieć>/` |
| `02_run_sgbm.py` | mapy głębi SGBM | `outputs/depth/sgbm/` |
| `03_fit_correction.py` | parametry korekcji (linear / RANSAC / Huber) | `outputs/correction/params.csv` |
| `04_trajectory.py` | trajektoria SLAM vs GT | `results/tables/trajectory_ate.csv` |
| `05_tsdf_fusion.py` | fuzja TSDF | `outputs/meshes/` |
| `06_point_clouds.py` | chmury punktów w układzie GT | `outputs/clouds/` |
| `07_eval_clouds.py` | C2C + ECDF chmur i meshy | `results/tables/c2c_*.csv`, `ecdf_*.csv` |
| `08_eval_depth_maps.py` | metryki map głębi | `results/tables/depth_metrics*.csv` |
| `09_figures.py` | wykresy i podsumowanie | `results/figures/`, `results/summary.md` |

Pełne przeliczenie na laptopie (Apple M2, CPU) trwa ok. 9–10 h, z czego ok. 7 h to sieć Depth Pro.
Szybszy wariant bez Depth Pro: `python scripts/01_run_mde.py --models unidepth depth_anything metric3d`.

---

## 5. Metodyka

### 5.1 Monokularna estymacja głębi (etap 1–2)
Wszystkie sieci dostają wycinek ROI (wiersze 34–918, kolumny 88–1270), który pomija czarne brzegi
po rektyfikacji. Zdjęcie w skali szarości jest powielane do 3 kanałów. Preprocessing jest zgodny
z przykładami z repozytoriów [NDE](https://github.com/kubakolecki/NDE) i
[slam_deep_mapper](https://github.com/kubakolecki/slam_deep_mapper):

| Sieć | Plik | Wejście | Wyjście |
|---|---|---|---|
| UniDepth v2 | `unidepthv2.onnx` | 462×616, normalizacja ImageNet | punkty 3D (Z = głębia) + oszacowana macierz K |
| Depth Anything V2 (ViT-L, metric indoor) | `depth_anything_v2_vitl_indoor_dynamic.onnx` | 518×518, ImageNet | głębia [m] |
| Metric3D v2 (ConvNeXt-L) | `metric3d_convnext_large.onnx` | 544×1216 z paddingiem | głębia „kanoniczna” (f = 1000 px) → × f·s / 1000 |
| Depth Pro | `model_fp16.onnx` | 1024×1024, [-1, 1] | głębia [m] + oszacowana ogniskowa |

**Warianty `_f`.** UniDepth i Depth Pro same szacują ogniskową, a skala głębi jest do niej
proporcjonalna. Wariant `_f` przeskalowuje więc głębię znaną ogniskową z kalibracji:
`d_f = d · f_kalibracja / f_sieci`. Dla UniDepth f_sieci to średnia geometryczna fx i fy z oszacowanej
macierzy K (przeliczona do pikseli wycinka). Depth Pro wyznacza ogniskową z **poziomego** pola widzenia
kwadratowego wejścia 1024×1024, więc przeliczamy ją skalą poziomą i porównujemy z fx.

### 5.2 SGBM (etap 3)
`cv2.StereoSGBM` z parametrami jak w [stereo_matching_node](https://github.com/kubakolecki/stereo_matching_node):
128 paralaks, blok 3×3, P1 = 8·3², P2 = 64·3², uniquenessRatio = 30, speckleWindowSize = 150, tryb HH.
Paralaksę przeliczamy na głębię wzorem **d = f · B / p**. Piksele bez dopasowania oraz głębie spoza zakresu
0.4–7 m są oznaczane jako brak danych.

### 5.3 Korekcja MDE (etap 4)
Dla pikseli, w których SGBM ma wynik, dopasowujemy model **d' = slope · d_MDE + intercept** trzema metodami:

| Metoda | Opis |
|---|---|
| `linear` | metoda najmniejszych kwadratów (slajd „Liniowa korekcja skali”) |
| `ransac` | RANSAC z progiem 5 cm, a na końcu MNK na inlierach. Odporna na błędne dopasowania SGBM |
| `huber` | metoda optymalizacyjna: `scipy.optimize.least_squares` z funkcją straty Hubera (δ = 5 cm) |

Każda metoda działa w dwóch zakresach: `image` (osobne parametry dla każdego zdjęcia) i `sequence`
(jedna para parametrów dla całej sekwencji).

### 5.4 Chmury punktów i transformacja do GT (A1, A2)
Mapę głębi zamieniamy na punkty w układzie kamery: **X = x·d/f, Y = y·d/f, Z = d**, gdzie x = c − cₓ
i y = r − c_y. Zamiast środka zdjęcia używamy skalibrowanego punktu głównego. Punkty przenosimy do układu GT:
**X_W = R·X_C + t**, gdzie R pochodzi z kwaternionu (wzór z wykładu, sprawdzony testem względem
`scipy.spatial.transform`). Chmury wszystkich klatek łączymy i przerzedzamy do woksela 1 cm.

### 5.5 Fuzja TSDF (etap 5)
`open3d.pipelines.integration.ScalableTSDFVolume` z parametrami: woksel 2 cm, sdf_trunc 8 cm,
depth_trunc 7 m. Do `integrate()` przekazywana jest macierz odwrotna, `T_c_w = T_w_c⁻¹`.

### 5.6 Ewaluacja (A3, B)
- **C2C.** Dla każdego punktu chmury lub wierzchołka meshu liczymy odległość do najbliższego punktu chmury
  GT. Wyniki przedstawiamy jako funkcję **ECDF**, czyli odsetek punktów z błędem ≤ x.
- **Metryki map głębi** (Eigen i in., 2014): AbsRel, SqRel, MAE, RMSE, RMSE_log oraz δ < 1.25, 1.25², 1.25³.
  Dodatkowo **coverage**, czyli odsetek pikseli GT, dla których metoda zwróciła głębię.

---

## 6. Wyniki

Wszystkie liczby dotyczą 258 klatek z 4 sekwencji. Pełne tabele są w [`results/tables/`](results/tables/),
a automatyczne zestawienie w [`results/summary.md`](results/summary.md).

### 6.1 Przykładowe mapy głębi

![Mapy głębi](results/figures/qualitative_depth_maps.png)

![Mapy błędów](results/figures/qualitative_error_maps.png)

*Różnica „głębia − GT” (czerwony = za daleko, niebieski = za blisko). Surowe UniDepth, Depth Anything V2
i Depth Pro zawyżają głębię w całym kadrze, a Metric3D ją zaniża. Po korekcji liniowej błąd spada do kilku
centymetrów, poza krawędziami obiektów.*

### 6.2 Metryki map głębi (B)

Średnie po klatkach, maska ROI. Wybrane warianty; komplet (31 wariantów × 2 maski) jest w
[`depth_metrics.csv`](results/tables/depth_metrics.csv).

| Metoda | AbsRel ↓ | RMSE [m] ↓ | δ < 1.25 ↑ | Coverage |
|---|--:|--:|--:|--:|
| **SGBM** | **0.016** | 0.102 | 0.996 | 0.39 |
| UniDepth | 0.071 | 0.204 | 0.938 | 1.00 |
| UniDepth `_f` (znana f) | 0.039 | 0.131 | 0.998 | 1.00 |
| UniDepth + huber (zdjęcie) | 0.019 | **0.073** | 0.998 | 1.00 |
| Depth Anything V2 | 0.805 | 2.183 | 0.000 | 1.00 |
| Depth Anything V2 + huber (zdjęcie) | 0.025 | 0.090 | 0.998 | 1.00 |
| Metric3D | 0.117 | 0.362 | 0.891 | 1.00 |
| Metric3D + huber (zdjęcie) | 0.040 | 0.136 | 0.992 | 1.00 |
| Depth Pro | 0.115 | 0.332 | 0.891 | 1.00 |
| Depth Pro `_f` (znana f) | 0.079 | 0.233 | 0.982 | 1.00 |
| Depth Pro + huber (zdjęcie) | 0.022 | 0.078 | 0.998 | 1.00 |

Na masce „tylko piksele SGBM” (ten sam zbiór pikseli dla wszystkich metod) wyniki są niemal takie same:
SGBM ma AbsRel 0.016, a UniDepth + huber 0.018.

Wyniki surowych sieci mocno zależą od sekwencji: AbsRel UniDepth waha się od 0.037 do 0.135, a Depth Pro
od 0.071 do 0.187. Po korekcji (huber, zdjęcie) rozrzut znika i wszystkie sieci poza Metric3D mieszczą się
w przedziale 0.016–0.029. W sekwencji 14_24_55 skorygowany UniDepth (0.0162) dorównuje SGBM (0.0164)
([`depth_metrics_per_sequence.csv`](results/tables/depth_metrics_per_sequence.csv)).

![Metryki map głębi](results/figures/depth_metrics.png)

![Błąd w funkcji odległości](results/figures/error_by_distance.png)

### 6.3 Korekcja MDE przez SGBM (etap 4)

Parametry korekcji (średnia ± odchylenie po zdjęciach, zakres `image`, metoda `linear`)
i AbsRel na ROI dla każdej metody dopasowania:

| Sieć | slope | intercept [m] | AbsRel: linear | ransac | huber | linear / sekwencja |
|---|---|---|--:|--:|--:|--:|
| UniDepth | 0.91 ± 0.11 | 0.14 ± 0.15 | 0.021 | **0.019** | **0.019** | 0.058 |
| Depth Anything V2 | 0.58 ± 0.04 | −0.10 ± 0.17 | 0.026 | 0.026 | **0.025** | 0.031 |
| Metric3D | 1.15 ± 0.14 | −0.07 ± 0.17 | 0.041 | 0.047 | **0.040** | 0.063 |
| Depth Pro | 0.92 ± 0.13 | 0.04 ± 0.14 | 0.023 | 0.024 | **0.022** | 0.073 |

![Dopasowanie korekcji](results/figures/correction_scatter.png)

*Przykład dopasowania dla jednego zdjęcia. Szare punkty to piksele (MDE, SGBM). Poziomy pas na ~1.45 m
to błędne dopasowania SGBM. Przy Metric3D RANSAC wybrał na tym zdjęciu właśnie ten pas zamiast
głównej chmury.*

### 6.4 Chmury punktów w układzie GT: C2C i ECDF (A1–A3)

| Metoda | Mediana C2C [cm] | ≤ 2 cm | ≤ 5 cm | ≤ 10 cm |
|---|--:|--:|--:|--:|
| **SGBM** | **1.4** | **62%** | **88%** | **97%** |
| UniDepth / `_f` | 6.6 / 5.8 | 20% / 21% | 42% / 45% | 62% / 72% |
| Depth Anything V2 | 184.8 | 0% | 0% | 0% |
| Metric3D | 19.5 | 7% | 17% | 30% |
| Depth Pro / `_f` | 14.6 / 11.2 | 9% / 11% | 20% / 26% | 38% / 46% |
| UniDepth + ransac (zdjęcie) | 2.3 | 46% | 78% | 93% |
| Depth Anything V2 + huber (zdjęcie) | 3.1 | 36% | 67% | 87% |
| Metric3D + huber (zdjęcie) | 5.1 | 22% | 49% | 77% |
| Depth Pro + huber (zdjęcie) | 2.8 | 38% | 71% | 92% |

![ECDF chmur — bez korekcji](results/figures/ecdf_clouds_raw.png)

![ECDF chmur — z korekcją](results/figures/ecdf_clouds_correction.png)

### 6.5 Fuzja TSDF (etap 5)

C2C wierzchołków meshy TSDF (pozycje GT) względem chmury GT:

| Mesh | Mediana C2C [cm] | ≤ 5 cm | ≤ 10 cm |
|---|--:|--:|--:|
| SGBM | 3.0 | 63% | 82% |
| UniDepth + linear (zdjęcie) | **2.6** | **76%** | **92%** |
| Depth Pro + linear (zdjęcie) | 2.7 | 71% | 88% |
| Depth Anything V2 + linear (zdjęcie) | 2.9 | 68% | 85% |
| Metric3D + linear (zdjęcie) | 5.4 | 47% | 77% |
| UniDepth (surowa) | 14.6 | 30% | 42% |

![ECDF meshy — z korekcją](results/figures/ecdf_meshes_correction.png)

### 6.6 Trajektoria SLAM vs GT (weryfikacja A2)

| Sekwencja | Długość [m] | ATE RMSE [mm] | Błąd obrotu (średni) [°] | Skala Sim(3) |
|---|--:|--:|--:|--:|
| 2026_04_07-14_05_46 | 4.73 | 0.5 | 0.03 | 1.000 |
| 2026_04_07-14_24_22 | 3.52 | 2.0 | 0.05 | 1.000 |
| 2026_04_07-14_24_55 | 3.99 | 2.8 | 0.40 | 1.000 |
| 2026_04_07-14_27_44 | 5.01 | 2.6 | 0.23 | 0.999 |

![Trajektorie](results/figures/trajectories.png)

### 6.7 Czas działania i ogniskowa

Apple M2, ONNX Runtime na CPU, czas samej inferencji jednego zdjęcia:

| Metoda | Czas [s] | Ogniskowa sieci [px] (kalibracja: 556.3) |
|---|--:|--:|
| SGBM | **0.31** | — |
| Depth Anything V2 | 4.5 | — |
| Metric3D | 4.8 | — (podawana z kalibracji) |
| UniDepth | 5.8 | 583 ± 60 |
| Depth Pro | 98.7 ± 27.7 | 614 ± 100 |

Depth Pro nie działa z CoreML Execution Provider (błąd podczas kompilacji modelu fp16), więc liczył się na CPU.
Duży rozrzut czasu wynika ze zmiennego obciążenia komputera podczas wielogodzinnego przebiegu.

---

## 7. Wnioski

1. **SGBM jest najdokładniejszy tam, gdzie daje wynik, ale wynik ma dla 39% pikseli.**
   AbsRel 0.016 i mediana C2C 1.4 cm potwierdzają poprawność kalibracji (f, B) oraz transformacji do
   układu GT. Brakuje danych na jednolitych powierzchniach (ściany, sufit, podłoga). Przy 128 paralaksach
   SGBM nie mierzy bliżej niż f·B/128 ≈ 1.32 m, a piksele GT poniżej 1 m mają błąd średnio 40 cm.
   Błąd SGBM rośnie z odległością (z 2 cm przy 1.5–2 m do ~10 cm przy 6–7 m), zgodnie z σ_d ∝ d².

2. **Surowe sieci MDE dobrze oddają kształt sceny, ale mają złą skalę.** Żadna sieć bez korekcji nie
   schodzi poniżej AbsRel 0.07. Depth Anything V2 (wersja *metric indoor*) zawyża głębię około 1.7 raza
   (slope 0.58), a mimo to po korekcji jest trzecią najlepszą siecią. Błąd ma więc charakter skali, a nie
   kształtu. Prawdopodobna przyczyna to szerokie pole widzenia kamery (~94° w poziomie), znacznie
   szersze niż w danych treningowych. Sieć nie zna ogniskowej, więc obiekty wydają się jej dalsze.

3. **Znana ogniskowa pomaga, ale nie wystarcza.** UniDepth i Depth Pro przeszacowują ogniskową
   (583 i 614 px wobec 556 px), przez co zawyżają głębię. Przeskalowanie znaną ogniskową (`_f`)
   zmniejsza AbsRel z 0.071 do 0.039 (UniDepth) i z 0.115 do 0.079 (Depth Pro). Pozostała część błędu
   to błąd skali niezależny od ogniskowej.

4. **Korekcja liniowa przez SGBM daje największy zysk ze wszystkich badanych zabiegów.** AbsRel spada
   od 3 razy (Metric3D) do 30 razy (Depth Anything V2), do 0.019–0.040. Skorygowane UniDepth i Depth Pro są niemal tak dokładne jak SGBM (AbsRel
   0.019 i 0.022 wobec 0.016), a przy tym mają głębię w każdym pikselu. W metryce RMSE są nawet lepsze
   od SGBM (7.3 cm wobec 10.2 cm), bo SGBM ma pojedyncze błędy grube.

5. **Korekcję trzeba liczyć dla każdego zdjęcia osobno.** Jedna para parametrów na sekwencję jest
   wyraźnie gorsza (AbsRel UniDepth 0.058 wobec 0.021), bo współczynnik skali zmienia się między zdjęciami
   (odchylenie standardowe slope ≈ 0.1–0.14). Wyjątkiem jest Depth Anything V2: jego błąd skali jest
   stały (slope 0.58 ± 0.04), więc korekcja na sekwencję działa prawie tak samo dobrze (0.031).

6. **Huber jest najlepszym wyborem metody dopasowania.** Daje najniższy AbsRel dla wszystkich czterech
   sieci (dla UniDepth ex aequo z RANSAC) i nie ma wad RANSAC. RANSAC przy Metric3D bywa „złapany” przez spójne grupy błędnych dopasowań
   SGBM (odchylenie interceptu 0.41 m wobec 0.17 m). Zwykła MNK jest niewiele gorsza, ale wrażliwa na
   błędy grube.

7. **Metric3D ma błąd, którego korekcja liniowa nie usuwa.** Na przykładowej mapie błędów po korekcji
   lewa część kadru jest za blisko, a prawa za daleko. Jego MAE jest wyższe niż w innych sieciach w całym
   zakresie 1–6 m (9–13 cm wobec 4–8 cm). Model
   `slope·d + intercept` nie opisuje takiego błędu, dlatego po korekcji Metric3D jest najsłabszy
   (AbsRel 0.040, mediana C2C 5.1 cm).

8. **W fuzji TSDF skorygowane MDE wygrywają z SGBM.** Mesh ze skorygowanego UniDepth ma medianę 2.6 cm
   i 76% wierzchołków ≤ 5 cm. Mesh z SGBM ma 3.0 cm i 63%. Gęste, gładkie mapy MDE wypełniają
   powierzchnie, na których SGBM ma dziury i szum. Surowe MDE dają w TSDF rozmyte, „rozwarstwione”
   meshe (mediana od 13 cm do 2.6 m), bo błąd skali zależy od zdjęcia i kolejne widoki do siebie nie pasują.
   Krzywe ECDF meshy wypłaszczają się na poziomie ~0.95: do 5% wierzchołków leży dalej niż 30 cm od GT.
   Są to głównie miejsca, których skan nie zawiera (autorzy zbioru podają, że skan nie ma np. powierzchni
   okien), oraz artefakty na brzegach fuzji.

9. **Transformacja do układu GT jest poprawna.** Pozycje GT pokrywają się z trajektorią SLAM
   z dokładnością 0.5–2.8 mm (ATE RMSE), a skala Sim(3) wynosi 1.000. Zgadza się to z opisem zbioru: pozycje GT
   to trajektoria ORB-SLAM3 przeniesiona do układu skanu jedną transformacją 6DoF. Ten test potwierdza więc
   poprawność naszej implementacji (kwaterniony, kierunek transformacji), a nie niezależną dokładność pozycji;
   tę autorzy zbioru oceniają na poniżej 1 px błędu reprojekcji. Osobna fuzja na pozycjach SLAM nie dałaby nic nowego.
   Opcja `poses: [slam_aligned]` pozostaje w konfiguracji.

10. **Koszt obliczeń.** SGBM jest 15–19 razy szybszy od sieci UniDepth, Depth Anything V2 i Metric3D
    (0.3 s wobec 4.5–6 s na CPU) i ponad 300 razy szybszy od Depth Pro (~100 s). Najlepszy kompromis
    daje **UniDepth + korekcja Hubera przez SGBM**: najlepsze metryki ze wszystkich gęstych map, kilka
    sekund na zdjęcie. Depth Pro po korekcji jest niemal równie dobry, ale kilkanaście razy wolniejszy.

---

## 8. Struktura repozytorium

```
├── configs/default.yaml        # wszystkie parametry
├── src/depthmaps/
│   ├── geometry.py             # kamera, rzutowanie wsteczne, kwaterniony, SE(3), Umeyama
│   ├── io.py                   # zdjęcia, pozycje, kalibracja, zapis/odczyt TIFF
│   ├── mde/models.py           # UniDepth, Depth Anything V2, Metric3D, Depth Pro (ONNX)
│   ├── stereo.py               # SGBM i przeliczenie paralaksy na głębię
│   ├── correction.py           # korekcja linear / RANSAC / Huber
│   ├── sources.py              # jednolity odczyt map: surowych, skorygowanych i GT
│   ├── fusion.py               # TSDF
│   ├── poses.py                # źródła pozycji (GT / SLAM wyrównany)
│   └── evaluation/             # metryki map głębi, C2C, ECDF
├── scripts/01_…09_*.py         # kolejne kroki pipeline'u
├── results/                    # tabele CSV i wykresy PNG (wersjonowane)
├── tests/                      # testy jednostkowe (pytest)
├── requirements.txt            # zależności (venv)
└── run_all.sh
```
