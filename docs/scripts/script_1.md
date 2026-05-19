# Scenariusz do prezentacji

## Fraud Detection z Grafowymi Sieciami Neuronowymi

Ten dokument jest przygotowany jako **ściąga na tablet** — slajd po slajdzie, z bulletpointami do mówienia bez patrzenia na prezentację.

---

## Slajd 1 — Tytuł

**Fraud Detection z Grafowymi Sieciami Neuronowymi**

- Nasz projekt dotyczy wykrywania fraudów finansowych.
- Chcemy podejść do tego problemu nie tylko klasycznym machine learningiem na tabeli, ale przez **grafowe sieci neuronowe**.
- Główna idea jest taka, że transakcje, klienci, urządzenia i domeny email tworzą relacje.
- Fraud często nie jest widoczny tylko w pojedynczej transakcji, ale w tym, **jak dana encja jest połączona z innymi**.
- W projekcie używamy datasetu **ieeecis**, biblioteki **PyGOD** do detekcji anomalii na grafach i **pyCLAD** do uczenia ciągłego.

---

## Slajd 2 — Cel projektu

**Główny cel:** automatyczna detekcja fraudów finansowych w czasie rzeczywistym.

- Projekt ma trzy główne filary.
- Pierwszy to **analiza strukturalna**.
  - Zamiast patrzeć tylko na pojedyncze rekordy, budujemy graf.
  - W grafie możemy zobaczyć na przykład, że wiele klientów korzysta z tego samego urządzenia albo podobnych domen email.
  - Takie wzorce mogą sugerować fraud ring, czyli grupę powiązanych oszustw.
- Drugi filar to **uczenie ciągłe**.
  - Fraudsterzy zmieniają strategie.
  - Model nauczony raz może szybko przestać działać.
  - Dlatego chcemy, żeby model adaptował się do nowych danych bez zapominania poprzednich wzorców.
- Trzeci filar to **benchmarking**.
  - Porównujemy różne algorytmy.
  - W fazie statycznej: GAE, DOMINANT i COLA.
  - W fazie ciągłej: EWC i Replay Buffer.

---

## Slajd 3 — Dane: ieeecis i podział czasowy

- Używamy datasetu **IEEE-CIS Fraud Detection**, czyli `ieeecis`.
- Dataset ma około **561 tysięcy transakcji**, **67 cech** i około **3,5% fraudów**.
- To jest ważne, bo fraud detection to problem mocno niezbalansowany.
- Większość transakcji jest normalna, a fraudy są rzadkie.
- Ten dataset jest dla nas dobry, bo ma trzy rzeczy potrzebne do grafu:
  - timestamp transakcji,
  - identyfikator klienta, który tworzymy jako `card1 + addr1`,
  - dane o urządzeniu, czyli `DeviceInfo`.
- Dane dzielimy **chronologicznie**, a nie losowo.
- Q1 i Q2 służą do trenowania modeli PyGOD.
- Q3 to pierwszy task dla pyCLAD.
- Q4 to drugi task dla pyCLAD.
- Ostatnia część danych to test.
- Chronologiczny podział jest ważny, bo w realnym świecie model nie może znać przyszłych transakcji.
- Gdybyśmy zrobili losowy split, mielibyśmy data leakage.

---

## Slajd 4 — Preprocessing

- Preprocessing zaczynamy od złączenia dwóch tabel:
  - `train_transaction`,
  - `train_identity`.
- Łączymy je po `TransactionID`.
- Robimy left join, żeby nie stracić transakcji, które nie mają danych identity.
- Potem obsługujemy braki danych.
- W tym zbiorze NaN-y są bardzo częste, więc nie możemy po prostu wyrzucić wszystkich wierszy.
- Dla cech numerycznych stosujemy imputację medianą.
- Dla kategorycznych dajemy kategorię `unknown`.
- Dodatkowo dla niektórych kolumn robimy flagi typu `D1_was_nan`, bo sam brak wartości może być sygnałem fraudu.
- Następnie kodujemy kategorie:
  - `card4` i `ProductCD` przez one-hot,
  - `card6` i `DeviceType` jako wartości binarne,
  - `P_emaildomain` przez label encoding.
- Potem normalizujemy cechy numeryczne.
- `TransactionAmt` najpierw logarytmujemy, bo kwoty mają skośny rozkład.
- Ważne: scaler fitujemy tylko na Q1 i Q2, a potem używamy go na kolejnych snapshotach.
- Na końcu tworzymy pseudo-ID klienta jako `card1_addr1`.

---

## Slajd 5 — Budowa grafu heterogenicznego

- Budujemy **graf heterogeniczny**, czyli graf z różnymi typami węzłów.
- Mamy trzy typy węzłów:
  - klient,
  - urządzenie,
  - domena email.
- Węzeł klienta powstaje z `card1 + addr1`.
- Jeden klient może mieć wiele transakcji, więc agregujemy jego transakcje do jednego wektora cech.
- Przykładowe cechy klienta:
  - średnia kwota transakcji,
  - odchylenie kwoty,
  - maksymalna kwota,
  - liczba transakcji,
  - średnie wartości wybranych cech czasowych.
- Węzeł urządzenia powstaje z `DeviceInfo + DeviceType`.
- Najważniejsza cecha urządzenia to liczba unikalnych klientów.
- Jeśli jedno urządzenie jest używane przez wielu klientów, może to być podejrzane.
- Węzeł email to domena z `P_emaildomain`.
- Dla domeny patrzymy na przykład na liczbę klientów, liczbę transakcji i fraud rate.
- Krawędzie są dwóch typów:
  - klient użył urządzenia,
  - klient użył domeny email.
- Usuwamy duplikaty krawędzi, bo wielokrotne użycie tego samego urządzenia przez klienta kodujemy w cechach, a nie w wielu identycznych krawędziach.

---

## Slajd 6 — PyGOD: faza statyczna

- W tej fazie uczymy modele na grafie z Q1 i Q2.
- To jest faza statyczna, czyli model widzi pierwszy okres danych i uczy się wykrywać anomalie.
- Porównujemy trzy algorytmy.
- Pierwszy to **GAE**, czyli Graph Autoencoder.
  - To jest baseline.
  - Model próbuje odtworzyć strukturę grafu.
  - Jeśli jakiś węzeł jest trudny do zrekonstruowania, może być anomalią.
- Drugi to **DOMINANT**.
  - To jest nasz główny model.
  - Rekonstruuje jednocześnie strukturę grafu i atrybuty węzłów.
  - Dzięki temu wykrywa zarówno anomalie strukturalne, jak i atrybutowe.
- Trzeci to **COLA**.
  - To model kontrastowy.
  - Uczy się odróżniać prawdziwe sąsiedztwo węzła od losowego.
  - Jeśli sąsiedztwo wygląda nietypowo albo przypadkowo, węzeł może dostać wysoki anomaly score.
- Po tej fazie wybieramy najlepszy model i przekazujemy go do uczenia ciągłego.

---

## Slajd 7 — pyCLAD: uczenie ciągłe

- Problem jest taki, że fraudy zmieniają się w czasie.
- Model nauczony na Q1 i Q2 może nie działać dobrze na Q3 i Q4.
- Gdybyśmy po prostu dotrenowali model na nowych danych, może pojawić się **catastrophic forgetting**.
- To znaczy, że model nauczy się nowych wzorców, ale zapomni stare.
- Dlatego używamy uczenia ciągłego z pyCLAD.
- Porównujemy dwie strategie.
- Pierwsza to **EWC**, czyli Elastic Weight Consolidation.
  - Model sprawdza, które wagi były ważne dla poprzednich tasków.
  - Potem podczas uczenia nowych danych dodaje karę za zmianę tych ważnych wag.
  - Plus EWC jest taki, że nie trzeba przechowywać starych danych.
- Druga strategia to **Replay Buffer**.
  - Przechowujemy reprezentatywne próbki ze starych tasków.
  - Przy uczeniu nowego tasku model dostaje jednocześnie nowe dane i próbki historyczne.
  - To jest prostsze koncepcyjnie, ale wymaga pamięci na stare dane.
- Celem jest adaptacja do nowych fraudów bez utraty wiedzy z wcześniejszych okresów.

---

## Slajd 8 — Architektura systemu

- Cały pipeline wygląda od lewej do prawej.
- Najpierw mamy dane `ieeecis`.
- Ładujemy je przez FDB, które daje nam train/test split.
- Potem robimy preprocessing:
  - obsługa NaN,
  - encoding,
  - normalizacja,
  - tworzenie pseudo-ID klienta.
- Następnie budujemy graf.
- Graf zapisujemy jako `HeteroData`, czyli strukturę z PyTorch Geometric dla grafów heterogenicznych.
- Potem przechodzimy do PyGOD.
- W PyGOD testujemy GAE, DOMINANT i COLA.
- Wybieramy najlepszy model na podstawie metryk.
- Następnie używamy pyCLAD.
- pyCLAD odpowiada za fazę ciągłą, czyli adaptację na Q3 i Q4.
- Na końcu robimy ewaluację na zbiorze testowym.
- Metryki to:
  - AUC-ROC,
  - AUC-PR,
  - F1,
  - confusion matrix.
- AUC-PR jest szczególnie ważne, bo mamy mocno niezbalansowany dataset.

---

## Slajd 9 — Podsumowanie

- Podsumowując: projekt łączy trzy rzeczy.
- Po pierwsze, realistyczny dataset fraud detection, czyli `ieeecis`.
- Po drugie, reprezentację grafową, gdzie klient, urządzenie i email są węzłami.
- Po trzecie, modele do detekcji anomalii i uczenia ciągłego.
- W fazie statycznej porównujemy GAE, DOMINANT i COLA.
- Najlepszy model przechodzi do pyCLAD.
- W fazie ciągłej porównujemy EWC i Replay Buffer.
- Całość ma odpowiedzieć na pytanie, czy grafowa reprezentacja i uczenie ciągłe pomagają lepiej wykrywać fraudy, które zmieniają się w czasie.
- Najważniejsze założenie projektu: fraud nie jest tylko cechą pojedynczej transakcji, ale też wzorcem relacji między klientami, urządzeniami i domenami email.

---

# Krótka wersja awaryjna

- Projekt wykrywa fraudy finansowe za pomocą grafowych sieci neuronowych.
- Używamy datasetu `ieeecis`, bo ma transakcje, timestampy, dane klienta i urządzenia.
- Dane dzielimy chronologicznie, żeby uniknąć data leakage.
- Po preprocessingu budujemy graf heterogeniczny: klient, urządzenie, email.
- Krawędzie pokazują, że klient użył danego urządzenia albo domeny email.
- W PyGOD testujemy GAE, DOMINANT i COLA.
- DOMINANT jest głównym modelem, bo wykrywa anomalie strukturalne i atrybutowe.
- Potem używamy pyCLAD, żeby model adaptował się do nowych wzorców fraudów.
- Porównujemy EWC i Replay Buffer.
- Ewaluujemy na teście przez AUC-ROC, AUC-PR, F1 i confusion matrix.
