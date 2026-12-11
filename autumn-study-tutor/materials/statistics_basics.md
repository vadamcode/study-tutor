# Introductory statistics

## Measures of central tendency

- Mean: the sum of the values divided by how many there are. Sensitive to outliers.
- Median: the middle value when the data are sorted (the average of the two middle values for an even count). Robust to outliers.
- Mode: the most frequent value.

Example: for 2, 3, 3, 5, 100 the mean is 22.6 but the median is 3, so the median describes a typical value better when there are outliers.

## Measures of spread

- Range: maximum minus minimum.
- Variance: the average squared distance from the mean. The sample variance divides by n − 1 (Bessel's correction) instead of n, because the sample mean is itself estimated from the data.
- Standard deviation: the square root of the variance, in the same units as the data.
- Interquartile range (IQR): Q3 − Q1, the spread of the middle 50 %.

## The normal distribution

A symmetric, bell-shaped distribution described by its mean μ and standard deviation σ.
Empirical rule (68-95-99.7): about 68 % of values lie within 1σ of the mean, 95 % within 2σ, and 99.7 % within 3σ.
A z-score measures how many standard deviations a value is from the mean: z = (x − μ) / σ.

## Correlation

The Pearson correlation coefficient r ranges from −1 to 1 and measures the strength of a *linear* relationship.
Correlation does not imply causation: two variables may both be driven by a third (confounding) variable, e.g. ice-cream sales and drownings both rise in summer.

## Hypothesis testing

1. State the null hypothesis H0 (no effect) and the alternative H1.
2. Choose a significance level α, often 0.05.
3. Compute a test statistic and its p-value.
4. If p < α, reject H0.

The p-value is the probability of seeing data at least this extreme *if H0 were true*. It is NOT the probability that H0 is true.
A Type I error is rejecting a true H0 (false positive, probability α); a Type II error is failing to reject a false H0 (false negative).
