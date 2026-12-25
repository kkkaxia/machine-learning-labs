<a id="readme-top"></a>

<p align="right"><a href="README.md">English</a> | <b>Polski</b></p>

<img src="docs/banner.png" alt="Baner z tytułem i wykresem: dokładność na losowych liczbach rośnie z błędem do 78%, a bez błędu wynosi 49%" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/machine-learning-labs/ci.yml?style=for-the-badge&label=testy&color=1e2648)](https://github.com/kkkaxia/machine-learning-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![Licencja: MIT](https://img.shields.io/badge/licencja-MIT-b5470f?style=for-the-badge)](LICENSE)

# Laboratoria z uczenia maszynowego

Pięć laboratoriów na małych tabelach, w scikit-learn. Wynik każdego modelu stoi obok najprostszego możliwego zgadywania, a każdy błąd oceny
jest zmierzony. Przy jednym z nich model wydaje się trafny w 78% na losowych liczbach, choć poprawna odpowiedź to 50%.

[Laboratoria](#laboratoria) | [Błędy oceny](#ile-dodaje-błąd-oceny) | [Znalezione błędy](#błędy-znalezione-przy-przepisywaniu) | [Uruchomienie](#uruchomienie) | [Struktura](#struktura)

## Laboratoria

Opisy laboratoriów są po angielsku.

<table>
<tr>
<td width="50%"><a href="labs/02_preparation/README.md"><img src="docs/cards/02_preparation.png" alt="Dwie linie: dokładność na losowych liczbach dochodzi z błędem do 78%, bez błędu do 49%" width="100%"></a><br><b><a href="labs/02_preparation/README.md">2. Przygotowanie danych</a></b><br>Braki, skalowanie, wybór kolumn. Wybór zrobiony przed podziałem danych znajduje zależności w samym szumie.</td>
<td width="50%"><a href="labs/03_features/README.md"><img src="docs/cards/03_features.png" alt="Krawędzie zdjęcia, w prawej połowie z obciętymi ujemnymi różnicami" width="100%"></a><br><b><a href="labs/03_features/README.md">3. Cechy</a></b><br>Zdania, obrazy, szeregi czasowe. Filtr z 8-bitowym wynikiem gubi połowę pikseli krawędzi na zdjęciu.</td>
</tr>
<tr>
<td><a href="labs/04_logistic/README.md"><img src="docs/cards/04_logistic.png" alt="Dwa słupki: 97% poprawnych odpowiedzi, 61% znalezionych chorych" width="100%"></a><br><b><a href="labs/04_logistic/README.md">4. Regresja logistyczna</a></b><br>Dokładność 97%, a 39% chorych jest pominiętych. Niższy próg znajduje 89% z nich, ale tylko 30% zgłoszeń jest wtedy trafnych.</td>
<td><a href="labs/05_classifiers/README.md"><img src="docs/splits.gif" alt="Animacja: F1 na 100 kolejnych częściach testowych. Las losowy jest najlepszy w 54 z nich, k-NN w 19, SVM w 15, regresja logistyczna w 11, a drzewo decyzyjne w 1" width="100%"></a><br><b><a href="labs/05_classifiers/README.md">5. Porównanie klasyfikatorów</a></b><br>W 100 pojedynczych podziałach każdy z pięciu modeli choć raz był najlepszy.</td>
</tr>
<tr>
<td><a href="labs/06_prices/README.md"><img src="docs/cards/06_prices.png" alt="Cena przewidziana i prawdziwa dla 201 samochodów, każda marka przewidziana bez wcześniejszych przykładów" width="100%"></a><br><b><a href="labs/06_prices/README.md">6. Ceny samochodów</a></b><br>Regresja liniowa myli się średnio o 1795 dolarów, a dla nieznanych marek o 4027 (wykres). Mediana ceny myli się o 5496.</td>
<td><a href="#ile-dodaje-błąd-oceny"><img src="docs/cards/07_mistakes.png" alt="Sześć par wyników z błędem oceny i bez niego" width="100%"></a><br><b><a href="#ile-dodaje-błąd-oceny">Wszystkie błędy na jednym wykresie</a></b><br>Od zera do 33 punktów. Krok po kroku pokazuje to <a href="notebooks/tour.ipynb">notatnik</a>.</td>
</tr>
</table>

Laboratorium 1 nie ma w tym repozytorium.

## Ile dodaje błąd oceny

Ten sam model jest oceniony dwa razy: z błędem w ocenie i bez niego.

<img src="docs/mistakes.png" alt="Sześć par wyników: wybór kolumn przed podziałem dodaje 29 punktów na losowych liczbach i nic na 3772 pacjentach, powtórzone wina dodają od 9 do 10 punktów" width="100%">

- **Wybór kolumn przed podziałem danych** dodaje 29 punktów przy 10 000 losowych kolumn. Przy 3772 pacjentach i 22 kolumnach nie dodaje nic, co dałoby się zmierzyć.
- **Powtórzone wiersze po obu stronach podziału** dodają 10 punktów F1 modelowi k-NN i 9 lasowi losowemu. Dla pozostałych modeli zysk mieści się w szumie.
- **Marki znane z części uczącej** sprawiają, że regresja liniowa usuwa 67% błędu mediany, a dla nowych marek 34%. Jest to błąd tylko wtedy, gdy
  model ma być używany dla nowych marek.
- **Najlepszy wynik z szukania parametrów** był tu zawyżony o 2 punkty, czyli w granicach szumu.

„W granicach szumu” znaczy, że różnica jest mniejsza niż połowa szerokości jej 95-procentowego przedziału. Przedział ma poprawkę na to, że części
uczące w walidacji krzyżowej się pokrywają.

## Błędy znalezione przy przepisywaniu

Pierwsze wersje to notatniki. W późniejszych był już pipeline i walidacja krzyżowa, więc większość błędów dotyczy laboratoriów 2-4.

| Lab | Błąd | Skutek | Teraz |
|---|---|---|---|
| 2 | mediany i wybór kolumn przed podziałem danych | żaden na prawdziwych pacjentach, 29 punktów na losowych kolumnach | wszystko, co uczy się z danych, jest w pipeline |
| 3 | w tekście wynik innej tabeli win, numer wiersza wśród kolumn | w tekście 55%, w obliczeniach 43% | 46% na właściwych kolumnach |
| 3 | 8-bitowy wynik filtrów Prewitta i Robertsa | zgubiona połowa pikseli krawędzi | różnice ze znakiem |
| 3 | usunięte wszystkie stop words, także „not” | 80,2% przy ocenie wydźwięku, z przeczeniami 83,4% | przeczenia zostają |
| 4 | dwa modele porównane przez AUC na 50 rzadkich przypadkach, kolejność odwrotna niż w wyniku | 0,8436 i 0,8493 to za mała różnica | 25 części testowych i przedział |

## Uruchomienie

```bash
git clone https://github.com/kkkaxia/machine-learning-labs.git
cd machine-learning-labs
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python labs/02_preparation/run.py
```

Każde laboratorium ma własny skrypt `run.py`, który zapisuje obok siebie `figure.png` i `results.json`. Dane są w repozytorium, więc nic nie jest
pobierane. Najdłużej, około minuty, działa laboratorium 6.

Testy: `pytest`. Uruchamiają wszystkie laboratoria od nowa i porównują liczby z zapisanymi. Notatnik sprawdza `pytest --nbmake notebooks`.

## Struktura

```text
labs/            osobny folder na każde laboratorium: opis, skrypt, rysunek, liczby
notebooks/       jeden notatnik, główny wynik krok po kroku
src/mllabs/
  data.py        otwarte tabele, sprawdzane sumą kontrolną
  synthetic.py   sztuczne dane ze znaną odpowiedzią
  evaluate.py    powtarzana walidacja krzyżowa, porównanie dwóch modeli
  prepare.py, features.py
  models.py      klasyfikatory i modele cen z ustawieniami
  thresholds.py  wybór progu, koszt pomyłek
data/            siedem plików z UCI, źródła i licencje
tests/           małe przykłady z odpowiedziami policzonymi ręcznie
```

## Ograniczenia

- Tabele są małe i stare. Wyniki mówią, jak oceniać model, a nie jak dobry byłby na dzisiejszych danych.
- Większości tabel z zajęć nie można było opublikować. Zastępują je otwarte tabele do tych samych zadań, dlatego liczby różnią się od pierwszych notatników.
- Porównane są tylko proste modele, a parametry były szukane tylko dla SVM i regresji grzbietowej (ridge).

## O projekcie

Zadania z przedmiotu Uczenie maszynowe na Politechnice Lubelskiej, semestr zimowy 2026/2027. Pierwsze notatniki są
w [historii repozytorium](https://github.com/kkkaxia/machine-learning-labs/commits/main), kod został przepisany w grudniu 2026. Dane i ich licencje
opisuje [`data/README.md`](data/README.md).

Kontakt: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">do góry</a>)</p>
