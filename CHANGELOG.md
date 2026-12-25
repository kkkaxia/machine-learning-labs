# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow [SemVer](https://semver.org/).

## [1.0.1] - 2026-12-25

### Added

- `docs/splits.gif`: five models on 100 test parts, one after another, with the number of times each was the best. It takes the place of the card of
  lab 5 in both READMEs.
- `labs/05_classifiers/splits.csv`: F1 of the five models in every split. `labs/05_classifiers/animate.py` draws the animation from it without training.
- Tests that compare the wins in the animation and in its description with the saved scores.

### Fixed

- README: `python3 -m venv .venv` instead of `python -m venv .venv`. A clean macOS has no `python` command until the environment is active.
- Page of lab 5: a fifth of the test parts have 271 wines, the others 272. The page said 272 for all. No score changes.

## [1.0.0] - 2026-12-24

### Changed

- Notebooks became one package, `mllabs`, with a script, a page and saved numbers for every lab.
- Every model is compared with the simplest guess, on 25 test parts instead of one, and a difference is reported with its interval.
- Identical rows stay on the same side of every split, also when a threshold is chosen. The only exception is the experiment that measures what copies add.
- Tables from class are replaced with open ones from UCI for the same tasks, so the numbers differ from the notebooks.

### Fixed

- Lab 2: medians were calculated and columns chosen before the split. On the open patient table AUC is 0.947 both ways. On 10 000 random columns the
  same order of steps gives 77.9% instead of 49.1%.
- Lab 3: the text gave 55.41% of variance for two principal components, a result of another wine table. The output said 43.07%, with the row number among
  the columns. The full wine table without the row number gives 45.7%.
- Lab 3: 8-bit output of `cv2.filter2D` removed negative differences. On a photo 49.8% of the edge pixels remained.
- Lab 3: removing stop words removed "not". Accuracy on sentences goes from 80.2% to 83.4% when negations are kept.
- Lab 3: the yearly cycle was read from a spectrum with the trend left in, where longer periods are stronger. The trend is now subtracted first.
- Lab 3: the text counted 2484 adults and 743 young adults, the output 2513 and 714.
- Lab 4: the text gave a slightly higher AUC to the model with 0.8436 than to the one with 0.8493. The difference is too small for 50 rare cases.

### Added

- Lab 6: ridge next to linear regression, and every comparison repeated with ten other ways of dividing the cars.
- Choice of a threshold for a wanted recall or for known costs (lab 4), nested search of parameters (lab 5), makes never seen in training (lab 6).
- Made-up data with known answers: random labels, copied rows, two overlapping clouds, planted prices.
- Tests with answers calculated by hand, a test that the choice of parameters never sees the test part, and a test that every saved number can be
  reproduced.
- A notebook that shows the main result step by step.
- README in English and Polish.

## [0.1.0] - 2026-12-02

- Notebooks of labs 2 to 6 from the course.
