# Lab 3: features

Turning sentences, pictures and time series into numbers, and reducing many columns to two.

![Accuracy of four ways of cutting sentences into words, two gradient pictures, and the spectrum of carbon dioxide with and without the trend](figure.png)

## Sentences

Logistic regression on TF-IDF, 3000 sentences from reviews. A guess gives 50%.

| Words | Accuracy | Against all words |
|---|---:|---|
| without stop words, negations kept | 83.4% | within noise |
| stems | 82.6% | within noise |
| all words | 82.0% | |
| without stop words | 80.2% | lower by 1.8 points, at the edge of noise |

The usual list of stop words contains "not", so "not good" becomes "good". Putting the negations back adds 3.2 points, which is more than noise.

## Pictures

`cv2.filter2D` with 8-bit output replaces negative differences with 0, so edges that go from bright to dark in one direction disappear. If a
pixel counts as an edge when its gradient is longer than 150, 49.8% of the edge pixels remain on a photo of a cameraman. The share depends a little on
this limit: 52.3% at 60 and 47.1% at 250. On a drawn square 51.7% remain. In the first version the Sobel operator kept the signs, while Prewitt and
Roberts lost them. The conclusion that Sobel gives the clearest outlines was partly an effect of this difference.

## Time series

A trend puts large amplitudes at long periods. In 43 years of carbon dioxide measurements the yearly cycle is only the ninth strongest period. After
subtracting a straight line it is the first. A made-up series with a planted period of 12 months gives the same result: 12 months without the
trend, 240 months with it.

## Principal components

The first version said that two components keep 55.41% of the variance, while its own output showed 43.07%. The larger number belongs to another
wine table, the one built into scikit-learn (55.4% here as well). The row number was also among the columns.

| Table | Variance kept by two components |
|---|---:|
| wine quality with the row number | 43.1% |
| wine quality, 11 measurements | 45.7% |
| the other wine table, 13 measurements | 55.4% |

## Changes from the first version

Reddit comments, the photo of horses and the airline passengers are replaced with open data, listed in [`data/README.md`](../../data/README.md).

## Code

[`src/mllabs/features.py`](../../src/mllabs/features.py), run with `python labs/03_features/run.py`.
