# Legacy notebooks (version 1)

These are the original team notebooks and app, kept unchanged for reference.

**Don't use their accuracy numbers.** The reported R² of 0.998–1.000 comes from data leakage:
prices were joined to weather by district + year (each row copied ~365 times) and then split
randomly, and the same day's min/max price was used as an input. See the main README section
"Why the original 100% accuracy was wrong". The notebooks also expect `rice.csv`, which is now
`data/raw/rice_prices.csv`.
