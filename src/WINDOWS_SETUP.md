# Fraud Detection — uruchomienie na Windowsie

Kompletna sekwencja komend, którą trzeba przejść raz przy stawianiu projektu na świeżej maszynie. Wszystkie komendy wykonuj w **PowerShellu**, z poziomu katalogu projektu (chyba że adnotacja mówi inaczej).

Jeśli wolisz pominąć większość tego setupu — w repozytorium leży `fraud_detection_colab.ipynb` do odpalenia w Google Colab z darmowym GPU.

---

## Wymagania wstępne

- **Python 3.11** widoczny w PATH (`python --version` musi go znaleźć). Python 3.13 nie ma jeszcze gotowych kół dla `torch-geometric` na Windowsie.
- **Konto Kaggle** z dwoma rzeczami załatwionymi:
  1. Wygenerowany token API (`kaggle.com/settings → API → Create New Token`) — pobiera plik `kaggle.json`.
  2. **Zaakceptowany regulamin konkursu IEEE-CIS** na `https://www.kaggle.com/competitions/ieee-fraud-detection/rules`. Sam token bez tego daje 401.

---

## 1. Instalacja PDM

```powershell
python -m pip install --user pdm
```

PDM ląduje w `C:\Users\<user>\AppData\Roaming\Python\Python311\Scripts`, którego domyślnie nie ma w PATH. Dwa rozwiązania, oba poprawne:

**Wariant A (bez ruszania PATH)** — wołaj `python -m pdm` zamiast `pdm`.

**Wariant B (dorzucenie do user PATH, jednorazowo)**:

```powershell
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
[Environment]::SetEnvironmentVariable(
    "Path",
    $userPath + ";C:\Users\$env:USERNAME\AppData\Roaming\Python\Python311\Scripts",
    "User"
)
```

Po tym **zamknij i otwórz PowerShell od nowa**. Weryfikacja:

```powershell
pdm --version
```

---

## 2. Projekt i zależności bazowe

```powershell
git clone <url-repo> fraud-detection
cd fraud-detection
pdm install
```

`pdm install` tworzy venv w `.venv\` i instaluje zależności z `pyproject.toml`. Pierwsze uruchomienie trwa kilka minut (`torch` jest duży).

---

## 3. Dociągnięcie pakietów spoza PyPI (krytyczne)

PyGOD używa `NeighborLoader`, który wymaga skompilowanych rozszerzeń PyG (`pyg-lib`, `torch-sparse`, `torch-scatter`). Plus pyCLAD do etapu 4. Wszystko instalujemy do **venva projektu**, a ten venv tworzony przez PDM nie ma `pip` — najpierw bootstrap:

```powershell
pdm run python -m ensurepip --upgrade
```

Potem trzy rozszerzenia PyG z dedykowanego indeksu (URL musi pasować do wersji `torch` w projekcie — dla domyślnego `torch>=2.12.0` używaj `torch-2.12.0+cpu.html`):

```powershell
pdm run python -m pip install pyg-lib torch-sparse torch-scatter `
    -f https://data.pyg.org/whl/torch-2.12.0+cpu.html
```

I pyCLAD:

```powershell
pdm run python -m pip install pyclad
```

Weryfikacja całości:

```powershell
pdm run python -c "import pyg_lib, torch_sparse, torch_scatter, pyclad; print('OK')"
```

Powinno wypisać `OK`. Jeśli zmienisz wersję `torch` w `pyproject.toml`, podmień `2.12.0` w URL-u rozszerzeń PyG. Format: `https://data.pyg.org/whl/torch-<MAJOR.MINOR.PATCH>+cpu.html`.

---

## 4. Token Kaggle

```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle" | Out-Null
Move-Item -Force "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
Test-Path "$env:USERPROFILE\.kaggle\kaggle.json"
```

Ostatnia linia ma zwrócić `True`.

> Jeśli kiedyś eksperymentowałeś ze zmiennymi `KAGGLE_USERNAME` / `KAGGLE_KEY`, mogą nadpisywać `kaggle.json`. Wyczyść je: `Remove-Item Env:KAGGLE_USERNAME; Remove-Item Env:KAGGLE_KEY`.

---

## 5. Pipeline danych i etap statyczny

Każda komenda zapisuje wyniki do `data\ieeecis\` i jest niezależna — można zatrzymać się i wznowić.

```powershell
pdm run fd download-ieeecis
pdm run fd split-ieeecis
pdm run fd preprocess-ieeecis
pdm run fd build-graphs-ieeecis
pdm run fd train-static-ieeecis
```

| Komenda | Wejście | Wyjście | Czas (CPU) |
|---|---|---|---|
| `download-ieeecis` | Kaggle API | `data\ieeecis\raw\*.csv` | 2–5 min |
| `split-ieeecis` | `raw\` | `data\ieeecis\splits\` (Q1–Q4 + test) | < 1 min |
| `preprocess-ieeecis` | `splits\` | `data\ieeecis\preprocessed\` | 2–5 min |
| `build-graphs-ieeecis` | `preprocessed\` | `data\ieeecis\graphs\` (PyG `HeteroData` .pt) | 1–3 min |
| `train-static-ieeecis` | `graphs\` | `data\ieeecis\static_models\` (GAE/DOMINANT/CoLA + metryki, wybór najlepszego) | 10–30 min |

Opcjonalne hiperparametry treningu statycznego:

```powershell
pdm run fd train-static-ieeecis --epoch 200 --hid-dim 128 --num-layers 2 --force
```

---

## 6. Etap ciągły (pyCLAD)

Uczenie ciągłe wykonane literalnie w pyCLAD — scenariusz `ConceptIncrementalScenario` nad konceptami `q1_q2 → Q3 [→ Q4]`, cztery strategie (Naive, Cumulative, ReplayEnhanced, EWC) w jednym wywołaniu, pełna macierz metryk plus kanoniczne metryki continual learning (Continual Average, Backward Transfer, Forward Transfer) liczone przez bibliotekę.

Są dwa warianty harmonogramu — różnią się tym, czy Q4 idzie do treningu, czy zostaje jako held-out:

```powershell
# Wariant 1: trening q1_q2 → Q3, ewaluacja na Q4 i test
pdm run fd train-continual-pyclad-ieeecis --variant q3_only

# Wariant 2: trening q1_q2 → Q3 → Q4, ewaluacja na test
pdm run fd train-continual-pyclad-ieeecis --variant q3q4
```

Każdy z dwóch przebiegów wewnątrz uruchamia cztery strategie w tym samym scenariuszu pyCLAD. Na CPU jeden wariant trwa typowo **30–60 minut** (4 strategie × kilka konceptów × pełny graf).

Opcjonalne parametry:

```powershell
pdm run fd train-continual-pyclad-ieeecis --variant q3_only `
    --epochs 100 --hid-dim 64 --num-layers 2 --lr 0.005 `
    --ewc-lambda 1000 --replay-buffer-size 4000 --force
```

---

## 7. Wyniki

**Po `train-static-ieeecis`** (`data\ieeecis\static_models\`):

- `static_metrics.json` — komplet metryk dla GAE/DOMINANT/CoLA (train + eval na nowych klientach z Q3), oraz wybrany najlepszy model.
- `best_model.pkl` — zwycięski model (selekcja przez generalizację na Q3, nie przez train AUC-PR).
- `best_model_meta.json` — wymiary cech i typy węzłów.
- `<MODEL>_train_client_scores.csv` — anomaly scores per klient.

**Po `train-continual-pyclad-ieeecis --variant <variant>`** (`data\ieeecis\continual_pyclad\<variant>\`):

- `<strategy>_results.json` — pełne wyniki pyCLAD dla każdej z czterech strategii (Naive, Cumulative, ReplayEnhanced, EWC). Zawiera macierz metryk dla ROC-AUC i AUC-PR (po nauczeniu konceptu N → ewaluacja na każdym koncepcie testowym) oraz kanoniczne agregaty: Continual Average, Backward Transfer (miara zapominania), Forward Transfer (transfer wprzód).
- `<strategy>_final.pt` — końcowe wagi sieci.
- `manifest.json` — konfiguracja przebiegu (warianty, hiperparametry, ścieżki).
- `time_evaluation_callback` w każdym JSON-ie — pyCLAD-owy pomiar czasu treningu i predykcji per koncept.

---

## Najczęstsze problemy

**`pdm: not recognized as the name of a cmdlet`**
PATH nie zawiera katalogu, w którym wylądował `pdm.exe`. Wariant A z sekcji 1 (`python -m pdm ...`) działa zawsze.

**Kaggle: `401 Unauthorized` / `User is not authenticated`**
Trzy najczęstsze przyczyny w kolejności prawdopodobieństwa:
1. Nie zaakceptowałeś regulaminu konkursu IEEE-CIS na stronie Kaggle.
2. Token w `kaggle.json` jest stary — wygenerowanie nowego unieważnia poprzedni. Wygeneruj świeży (`Expire Token` → `Create New Token`) i podmień plik.
3. Zmienne `KAGGLE_USERNAME` / `KAGGLE_KEY` w sesji nadpisują `kaggle.json` z błędnymi wartościami. Wyczyść je przed uruchomieniem.

**`ImportError: 'NeighborSampler' requires either 'pyg-lib' or 'torch-sparse'`**
Sekcja 3 została pominięta lub instalka poszła do złego Pythona. Używaj **`pdm run python -m pip install ...`**, nie `pdm run pip install ...` — PDM-owy venv nie ma własnego `pip`, więc `pdm run pip` sięga do bazowego Pythona poza venvem.

**`No module named pip` w venvie**
Wykonaj `pdm run python -m ensurepip --upgrade` przed jakimkolwiek `pip install` w venvie.

**`No module named torch_scatter` przy imporcie `torch_sparse`**
Brak `torch-scatter`. Zainstaluj wszystkie trzy rozszerzenia razem jedną komendą z sekcji 3 — `torch-sparse` go wymaga, ale automatycznie nie ciągnie.

**`No module named pyclad`**
Brakuje pakietu pyCLAD w venvie — wykonaj `pdm run python -m pip install pyclad`.

**`No matching distribution found for pyg-lib` lub `torch-sparse`**
Wersja `torch` nie ma kół na Windowsie w indeksie PyG. Cofnij `torch` w `pyproject.toml` do 2.5.1 (`torch>=2.5.1,<2.6.0`), zrób `pdm install`, potem powtórz sekcję 3 z `torch-2.5.1+cpu.html` w URL-u.
