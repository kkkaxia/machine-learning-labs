# Lab 6: prices of cars

Linear regression, ridge and a random forest, with the error in dollars next to the error of the median price.

![Mean error of six models in dollars, for a random split and for makes that the model has never seen](figure.png)

## What came out

201 cars from 1985, median price 10 295 dollars.

| Mean error, $ | random split | make never seen |
|---|---:|---:|
| median price | 5496 | 6132 |
| line, one column | 2835 | 3454 |
| linear regression, all columns | 1795 | 4027 |
| ridge | 1687 | 3408 |
| ridge, log of price | 1524 | 2833 |
| random forest | 1590 | 2604 |

- In a random split almost every test car has a relative of the same make in the training part. When whole makes are held out, the error of linear
  regression more than doubles. It removes 34% of the median's error then, and 67% in the random split.
- Ridge is linear regression with a penalty for large coefficients. The penalty is chosen from 11 values inside the training part.
- The first version suggested the logarithm of the price as an improvement. In ridge it lowers the error by 163 dollars in the random split and by 575
  for new makes.

## Does the answer depend on the split?

With 22 makes it matters which of them are held out, so all comparisons were repeated with ten other ways of dividing the cars.

| Change of the error, $ | lowest and highest | larger than noise |
|---|---:|---:|
| make never seen, linear regression | +1972 to +2479 | 10 of 10 |
| make never seen, ridge | +1509 to +1921 | 9 of 10 |
| make never seen, ridge with log of price | +1182 to +1540 | 4 of 10 |
| make never seen, random forest | +869 to +1196 | 0 of 10 |
| log of price in ridge, random split | -217 to -128 | 0 of 10 |
| log of price in ridge, make never seen | -635 to -383 | 2 of 10 |
| ridge instead of linear regression, make never seen | -856 to -452 | 5 of 10 |

- Linear regression loses accuracy on new makes no matter how the cars are divided.
- The logarithm lowered the error every time, but mostly by less than the noise. This table is too small to say how much it helps.
- The forest and ridge with the logarithm cannot be told apart in any of the ten.

## Check on a known answer

Prices built from known coefficients were given to linear regression. It found 90.0 dollars per horsepower (planted 90), 4.03 per pound
(planted 4) and 1959 for a diesel engine (planted 2000).

## Changes from the first version

The table of used cars is replaced with an open one. Two columns of the new table are left out: the insurance risk symbol, because according to its
description it is first assigned from the price, and past insurance losses, which are not known for a new model.

## Code

[`src/mllabs/models.py`](../../src/mllabs/models.py), run with `python labs/06_prices/run.py`.
