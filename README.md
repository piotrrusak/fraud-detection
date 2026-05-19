# Fraud Detection z GNN — Przegląd Projektu
**Stanisław Barycki · Piotr Rusak**

---

## 1. Zbiór danych — dlaczego `ieeecis`

Używamy zbioru **IEEE-CIS Fraud Detection** (`ieeecis`) z Amazon Fraud Dataset Benchmark.

| Cecha | Wartość | Dlaczego to ważne |
|---|---|---|
| Liczba transakcji | 561 013 | Wystarczająco dużo danych na kilka tasków czasowych |
| Liczba cech | 67 | Bogata reprezentacja każdej transakcji |
| Odsetek fraudów | 3.5% | Realistyczny imbalance, nie ekstremalny |
| Timestamp | ✅ `TransactionDT` | Niezbędny do podziału chronologicznego |
| ID klienta | ✅ `card1+addr1` | Podstawa węzłów grafu |
| ID urządzenia | ✅ `DeviceInfo` | Drugi typ węzła w grafie |
| Dane rzeczywiste | ✅ | Wzorce fraudów są autentyczne |

Alternatywne zbiory zostały odrzucone jako główny dataset:
- `ccfraud` — brak identyfikatorów encji, nie można zbudować grafu heterogenicznego
- `fraudecom` — tylko 6 cech, zbyt ubogi dla GNN
- `sparknov` — dane syntetyczne, wzorce fraudów zbyt regularne

---

## 2. Podział danych

`ieeecis` zawiera transakcje z okresu około roku. Sortujemy chronologicznie po `TransactionDT` i dzielimy następująco:

```
──────────────────────────────────────────────────────────────────────
│     Q1 (25%)    │     Q2 (25%)    │   Q3 (25%)   │   Q4 + test    │
│                 │                 │              │                │
│  Trening PyGOD  │  Trening PyGOD  │  pyCLAD T1   │  pyCLAD T2  [TEST]
│  GAE, DOMINANT  │  GAE, DOMINANT  │              │                │
│  COLA           │  COLA           │              │                │
──────────────────────────────────────────────────────────────────────
```

- **Q1 + Q2** → trening statyczny PyGOD. Model uczy się wzorców fraudów z pierwszego półrocza.
- **Q3** → pyCLAD Task 1. Model adaptuje się do nowych wzorców nie zapominając Q1+Q2.
- **Q4 (większość)** → pyCLAD Task 2. Model adaptuje się dalej.
- **Zbiór testowy** → ostatnie kilka procent danych chronologicznie, wydzielone przez FDB. Nigdy nie używane podczas treningu. Służy do finalnej ewaluacji.

> **Dlaczego podział chronologiczny a nie losowy?**
> Losowy podział powoduje data leakage — model widziałby transakcje z przyszłości ucząc się na danych z przeszłości. W rzeczywistości system fraud detection nigdy nie zna przyszłości.

---

## 3. Preprocessing

`ieeecis` składa się z dwóch plików łączonych przez `TransactionID`:
- `train_transaction.csv` — dane transakcji
- `train_identity.csv` — dane urządzenia i tożsamości (około połowa transakcji ma odpowiadający wiersz)

### Krok 1 — Złączenie tabel

```python
df = train_transaction.merge(train_identity, on='TransactionID', how='left')
# how='left' — zachowujemy wszystkie transakcje, nawet bez danych identity
# transakcje bez identity dostaną NaN w kolumnach DeviceInfo, id_*
```

**Decyzja do podjęcia:** czy usuwać transakcje bez danych identity?

- **Opcja A — usunąć:** mniejszy ale czystszy dataset. Ryzyko: tracimy połowę danych.
- **Opcja B — zostawić:** nie tworzymy krawędzi klient↔urządzenie dla transakcji bez identity. Klient jest wtedy połączony tylko z węzłem email. Ryzyko: część klientów ma uboższe sąsiedztwo w grafie.

---

### Krok 2 — Obsługa brakujących wartości (NaN)

`ieeecis` ma bardzo dużo brakujących danych — brakujące wartości są tutaj regułą, nie wyjątkiem. Dokładne wartości procentowe wyjdą podczas EDA, ale znane problematyczne kolumny to:

| Kolumny | Strategia | Uzasadnienie |
|---|---|---|
| `V*` cechy (część) | Imputacja medianą | Usunięcie wierszy pozbawiłoby nas większości danych |
| `D1`–`D15` | Imputacja medianą + flaga `D1_was_nan` | Sam brak wartości może być sygnałem fraudu |
| `R_emaildomain` | Nowa kategoria `"unknown"` | Kolumna kategoryczna, nie numeryczna |
| `dist1`, `dist2` | Imputacja medianą lub usunięcie kolumny | Decyzja po sprawdzeniu % NaN w EDA |
| `id_*` (z tabeli identity) | Kolumny z ekstremalnym % NaN → usunąć | Zbyt mało danych żeby imputacja miała sens |

**Dlaczego flaga `D1_was_nan`?**
Sam fakt że brakuje informacji o czasie od poprzedniej transakcji może być sygnałem fraudu — nowe konto które nigdy wcześniej nie robiło transakcji nie ma historii. Flaga binarna przekazuje tę informację do modelu.

```python
df['D1_was_nan'] = df['D1'].isna().astype(int)
df['D1'] = df['D1'].fillna(df['D1'].median())
```

---

### Krok 3 — Encoding zmiennych kategorycznych

Kolumny kategoryczne nie mogą wejść do GNN jako tekst — muszą być liczbami.

| Kolumna | Przykładowe wartości | Metoda |
|---|---|---|
| `card4` | visa, mastercard, amex, discover | One-hot |
| `card6` | debit, credit | Binary (0/1) |
| `ProductCD` | W, H, C, S, R | One-hot |
| `P_emaildomain` | gmail.com, yahoo.com, ... | Label encoding |
| `DeviceType` | desktop, mobile | Binary (0/1) |
| `M1`–`M9` | T, F, NaN | 0, 1, -1 |

**Dlaczego nie one-hot dla `P_emaildomain`?**
`P_emaildomain` ma wiele unikalnych wartości — one-hot tworzyłby dużo rzadkich kolumn. Label encoding jest prostszy. Alternatywnie rzadkie domeny można pogrupować w kategorię `"other"`.

```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['P_emaildomain_enc'] = le.fit_transform(df['P_emaildomain'].fillna('unknown'))
```

---

### Krok 4 — Normalizacja cech numerycznych

GNN jest wrażliwy na skalę wartości — cecha z wartościami rzędu setek tysięcy będzie dominować nad cechą z wartościami [0, 1].

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# TransactionAmt ma silnie skośny rozkład — log-transform przed skalowaniem
df['TransactionAmt_log'] = np.log1p(df['TransactionAmt'])

scaler = StandardScaler()
numeric_cols = ['TransactionAmt_log', 'D1', 'D2', 'dist1', ...]
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
```

> **Ważne:** scaler fitujemy **tylko na Q1+Q2**, a transformujemy nim Q3, Q4 i zbiór testowy. Fitowanie na całym datasecie to data leakage.

---

### Krok 5 — Tworzenie pseudo-UID klienta

`ieeecis` nie ma kolumny "ID klienta". Tworzymy ją na podstawie podejścia stosowanego w rozwiązaniach konkursowych tego datasetu:

```python
df['client_uid'] = df['card1'].astype(str) + '_' + df['addr1'].astype(str)
# przykład: "13926_315"
```

`card1` identyfikuje kartę, `addr1` region rozliczenia. Razem tworzą identyfikator wystarczająco unikalny do budowy węzłów grafu. Dokładna jakość tego podejścia wymaga weryfikacji podczas EDA.

---

## 4. Budowa grafu — Strategia 3 (Heterogeniczny multigraf)

Graf heterogeniczny zawiera **różne typy węzłów i różne typy krawędzi**. Każdy typ węzła ma swój własny wektor cech.

```
        [klient_13926_315]
               │  │
    ┌──────────┘  └──────────┐
    │ krawędź "użył"         │ krawędź "użył"
    ▼                        ▼
[urządzenie:          [email:
 Windows_chrome62]     gmail.com]
```

### Węzeł KLIENT (`card1+addr1`)

W datasecie każdy wiersz to jedna transakcja — ten sam klient pojawia się w wielu wierszach:

```
TransactionID | client_uid | TransactionAmt | isFraud
──────────────────────────────────────────────────────
2987001       | 13926_315  | 49.00          | 0
2987002       | 13926_315  | 120.00         | 0
2987003       | 13926_315  | 9.99           | 1       ← ten sam klient, 3 wiersze
2987004       | 99812_201  | 250.00         | 0
```

W grafie klient musi być **jednym węzłem z jednym wektorem cech**. Żeby z wielu wierszy zrobić jeden wektor, agregujemy wszystkie transakcje danego klienta w jeden wiersz statystyk — to jest właśnie ten wektor cech węzła.

Wektor cech powstaje przez agregację wszystkich transakcji danego klienta:

```python
klient_features = df.groupby('client_uid').agg(
    avg_amt        = ('TransactionAmt', 'mean'),   # średnia kwota
    std_amt        = ('TransactionAmt', 'std'),    # zmienność kwot
    max_amt        = ('TransactionAmt', 'max'),    # maksymalna kwota
    n_transactions = ('TransactionID', 'count'),   # liczba transakcji
    avg_D1         = ('D1', 'mean'),               # średni czas między transakcjami
    card6          = ('card6', 'first'),            # debit/credit
    card4          = ('card4', 'first'),            # visa/mastercard/...
)
```

Przykład konkretnego węzła:
```
client_13926_315 = [49.0, 12.3, 120.0, 5, 3.2, 1.0, 0.0]
                    ↑avg  ↑std  ↑max   ↑n ↑D1  ↑credit ↑visa
```

> ⚠️ **Agregacja musi być robiona osobno dla każdego snapshotu — nie na całym datasecie.**
> Jeśli zagregujecie cały df naraz, klient z Q1 dostanie `avg_amt` liczone również z jego transakcji z Q3 i Q4, których model jeszcze "nie widział". To jest data leakage.
>
> ```python
> # ŹLE — przyszłość wcieka do przeszłości
> klient_features = df.groupby('client_uid').agg(...)
>
> # DOBRZE — każdy snapshot widzi tylko swoją historię
> klient_features_Q1Q2 = df[df['quarter'].isin([1,2])].groupby('client_uid').agg(...)
> klient_features_Q3   = df[df['quarter'].isin([1,2,3])].groupby('client_uid').agg(...)
> klient_features_Q4   = df[df['quarter'].isin([1,2,3,4])].groupby('client_uid').agg(...)
> ```
>
> W Q3 klient może mieć inne statystyki niż w Q1+Q2 bo wykonał więcej transakcji — to jest naturalne i właśnie o to chodzi w uczeniu ciągłym. Graf ewoluuje razem z danymi.

### Węzeł URZĄDZENIE (`DeviceInfo + DeviceType`)

```python
device_features = df.groupby('device_id').agg(
    n_unique_clients = ('client_uid', 'nunique'),  # ile różnych klientów używało
    n_transactions   = ('TransactionID', 'count'),
    avg_amt          = ('TransactionAmt', 'mean'),
)
```

Kluczowy sygnał: `n_unique_clients` — jedno urządzenie używane przez wielu różnych klientów to wzorzec charakterystyczny dla fraud ringu.

```
device_X: n_unique_clients = 1  → normalny laptop jednej osoby
device_Y: n_unique_clients = 47 → to samo urządzenie, 47 różnych klientów → podejrzane
```

### Węzeł EMAIL (`P_emaildomain`)

```python
email_features = df.groupby('P_emaildomain').agg(
    n_unique_clients = ('client_uid', 'nunique'),
    n_transactions   = ('TransactionID', 'count'),
    fraud_rate       = ('isFraud', 'mean'),
    avg_amt          = ('TransactionAmt', 'mean'),
)
```

`fraud_rate` per domena jest głównym sygnałem — pewne domeny email są statystycznie bardziej powiązane z fraudami. Dokładne wartości wyjdą podczas EDA.

### Typy krawędzi i zasady łączenia

| Krawędź | Warunek połączenia | Skąd wiemy |
|---|---|---|
| klient → urządzenie | klient wykonał transakcję na tym urządzeniu | `client_uid` + `DeviceInfo` w tym samym wierszu po złączeniu tabel |
| klient → email | klient użył tej domeny email | `client_uid` + `P_emaildomain` w tym samym wierszu |

```python
# Krawędzie klient → urządzenie (tylko tam gdzie jest DeviceInfo)
edges_client_device = df[df['device_id'].notna()][['client_uid', 'device_id']].drop_duplicates()

# Krawędzie klient → email
edges_client_email = df[df['P_emaildomain'].notna()][['client_uid', 'P_emaildomain']].drop_duplicates()
```

`drop_duplicates()` jest kluczowe — jeśli klient wykonał 10 transakcji na tym samym urządzeniu, to nadal jest **jedna krawędź**. Liczba transakcji jest zakodowana w atrybucie `n_transactions` węzła, nie w liczbie krawędzi.

### Zapis w PyTorch Geometric

```python
from torch_geometric.data import HeteroData
import torch

data = HeteroData()

data['klient'].x     = torch.tensor(klient_features.values,  dtype=torch.float)
data['urzadzenie'].x = torch.tensor(device_features.values,  dtype=torch.float)
data['email'].x      = torch.tensor(email_features.values,   dtype=torch.float)

data['klient'].y = torch.tensor(etykiety_klientow, dtype=torch.long)

data['klient', 'uzyl', 'urzadzenie'].edge_index = edge_index_klient_device
data['klient', 'uzyl', 'email'].edge_index      = edge_index_klient_email
```

---

## 5. Strategia alternatywna — Strategia 1 (Graf dwudzielny)

Prostsza wersja: tylko **dwa typy węzłów** — klienci i urządzenia, bez węzłów email. Pokrywa tylko transakcje które mają wpis w tabeli identity (około połowa datasetu). Przydatna jako baseline do weryfikacji że pipeline działa zanim przejdziemy do Strategii 3.

```
KLIENT_A ──── URZĄDZENIE_X
KLIENT_B ──── URZĄDZENIE_X  ← A i B współdzielają urządzenie → sygnał fraudu
```

---

## 6. Technologie i ich rola w projekcie

### FDB (fraud-dataset-benchmark)
Ładuje `ieeecis`, mapuje do wspólnego schematu (`EVENT_LABEL`, `ENTITY_ID`, `EVENT_TIMESTAMP`) i daje gotowy podział train/test. Nie robi żadnego preprocessingu ani budowy grafu.

```python
from fdb.datasets import FraudDatasetBenchmark
obj = FraudDatasetBenchmark(key="ieeecis")
df_train = obj.train
df_test  = obj.test
```

### pandas + scikit-learn
Cały preprocessing z sekcji 3 — imputacja NaN (`SimpleImputer`), encoding kategorii (`LabelEncoder`), normalizacja (`StandardScaler`).

### NetworkX
Budowa i eksploracja grafu przed konwersją do PyG. Pozwala zwizualizować fragment grafu i sprawdzić jego właściwości (gęstość, liczba węzłów, komponenty spójne) przed przekazaniem do modelu.

### PyTorch Geometric (PyG)
Reprezentacja grafu jako tensory gotowe do uczenia maszynowego. Klasa `HeteroData` obsługuje graf heterogeniczny z różnymi typami węzłów i krawędzi (Strategia 3).

### PyGOD
Detekcja anomalii na grafach — **faza statyczna**. Trenowany na Q1+Q2, porównujemy trzy algorytmy:

- **GAE** — baseline. Rekonstruuje macierz sąsiedztwa. Węzły trudne do zrekonstruowania = anomalie.
- **DOMINANT** — główny model. Rekonstruuje zarówno strukturę grafu jak i atrybuty węzłów. Wynik anomalii = kombinacja obu błędów rekonstrukcji.
- **COLA** — challenger. Uczy się kontrastowo odróżniać prawdziwe sąsiedztwa węzłów od losowych. Lepszy przy anomaliach atrybutowych.

Najlepszy model z tego porównania przechodzi do fazy uczenia ciągłego z pyCLAD.

```python
from pygod.detector import DOMINANT
model = DOMINANT(hid_dim=64, num_layers=4, epoch=100)
model.fit(graph_Q1Q2)
scores = model.decision_score_  # wynik anomalii dla każdego węzła
```

### pyCLAD
Uczenie ciągłe — **faza dynamiczna**. Adaptuje model z PyGOD do nowych wzorców fraudów (Q3, Q4) bez zapominania wzorców z Q1+Q2.

Dwie strategie do porównania:
- **EWC (Elastic Weight Consolidation):** oblicza które wagi sieci były ważne dla poprzednich tasków (macierz Fishera) i karze model za ich zmianę. Nie wymaga przechowywania historycznych danych.
- **Replay Buffer:** przechowuje próbki poprzednich transakcji i trenuje na nich równolegle z nowymi danymi. Prostszy koncepcyjnie, wymaga dodatkowej pamięci.

```
Q1+Q2 → PyGOD  → model_v1
Q3    → pyCLAD → model_v2  (pamięta Q1+Q2, zna Q3)
Q4    → pyCLAD → model_v3  (pamięta Q1-Q3, zna Q4)
               → EWALUACJA na zbiorze testowym
```

### scikit-learn (metryki)
Ewaluacja końcowa:
- `roc_auc_score` — AUC-ROC: separacja fraud/legit
- `average_precision_score` — AUC-PR: ważniejsze przy niezbalansowanych klasach (3.5% fraudów)
- `f1_score` — balans precyzji i recallu
- `confusion_matrix` — ile fraudów wykryto, ile pominięto, ile fałszywych alarmów

---

## 7. Otwarte decyzje implementacyjne

| Decyzja | Opcja A | Opcja B |
|---|---|---|
| Transakcje bez identity | Usuń | Zostaw, brak krawędzi do urządzenia |
| `dist1/dist2` przy wysokim % NaN | Usuń kolumny | Imputuj medianą |
| Wagi krawędzi | Graf nieważony | Waga = kwota transakcji |
| Próg anomalii w PyGOD | Stały próg percentylowy | Dynamiczny próg per kwartał |
| Strategia pyCLAD | EWC | Replay Buffer |