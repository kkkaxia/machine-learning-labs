# Data

All files come from the UCI Machine Learning Repository and are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are stored unchanged, only `thyroid_sick.csv` joins `sick.data` and `sick.test`
into one file. Checksums are in [`src/mllabs/data.py`](../src/mllabs/data.py), and a file that differs is refused.

| File | What it is | Source | Used instead of |
|---|---|---|---|
| `winequality-red.csv` | 1599 red wines, 11 measurements, marks from tasters | P. Cortez et al., [Wine Quality](https://doi.org/10.24432/C56S3T) | the same wines from Kaggle, 1143 rows |
| `thyroid_sick.csv` | 3772 patients sent for thyroid tests, rare diagnosis "sick" | R. Quinlan, [Thyroid Disease](https://doi.org/10.24432/C5D010) | stroke table |
| `customer_churn.csv` | 3150 customers of a phone company, who left | [Iranian Churn](https://doi.org/10.24432/C5JW3Z) | bank customers |
| `automobile.csv` | 205 cars imported to the USA in 1985 | J. Schlimmer, [Automobile](https://doi.org/10.24432/C5B01C) | used cars |
| `sentences_amazon_cells.txt`, `sentences_imdb.txt`, `sentences_yelp.txt` | 3000 sentences from reviews, positive or negative | D. Kotzias et al., [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) | Reddit comments |

The files used in class are not in the repository, because their licences are unclear or allow only study. For the water quality table no open
replacement was found. One number from its notebook is quoted on the page of lab 4.

From Python packages:

- [iris](https://doi.org/10.24432/C56C76), [breast cancer (Wisconsin)](https://doi.org/10.24432/C5DW2B) and the
  [other wine table](https://doi.org/10.24432/C5PC7J) of lab 3 (`load_wine`) from scikit-learn, all from UCI, CC BY 4.0
- carbon dioxide on Mauna Loa from statsmodels, public domain, instead of the airline passengers
- two photos from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html): the cameraman by Lav Varshney, CC0, and the coins
  from the Brooklyn Museum, "no known copyright restrictions"

Known flaws, left in the files: one patient is 455 years old, 240 wines and 300 customers are repeated.
