# Can four body measurements identify a penguin’s species?

**Palmer Archipelago, 2007–2009 · Principal component analysis (PCA) and linear discriminant analysis (LDA)**

A large penguin with long flippers is often a Gentoo in this sample. The harder question is how to distinguish Adélie and Chinstrap penguins, whose average masses differ by just 32 g. Their average bill lengths differ by 10 mm. Using all four measurements, LDA identified **118 of 119 birds** from a later year correctly.

[PDF mini-report](penguin-report.pdf) · [Python analysis](analysis.py) · [Data](data/penguins.csv) · [Results](results/) · [Run locally](#reproduce-the-analysis)

## 1. Data and preparation

The [Palmer Penguins dataset](https://allisonhorst.github.io/palmerpenguins/) covers three species sampled on Biscoe, Dream and Torgersen islands. We use the [authors’ CSV](https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv) because it includes the year needed to test prediction on a later cohort. A [Kaggle version](https://www.kaggle.com/datasets/parulpandey/palmer-archipelago-antarctica-penguin-data) is also available. The included snapshot runs offline.

- The original table has 344 rows and eight fields. We checked numeric types, finite positive measurements, nonzero variance, species, years and full-row duplicates. There were no exact duplicates.
- Records 4 and 272 lack all four measurements. We excluded them and kept **342 birds**. Eleven sex values are missing, but sex is unused, so missing sex alone never excludes a bird. Record numbers start at 1 after the header.
- No value fell outside the pooled 1.5 × IQR fences. These fences flag unusual observations for review. They do not establish that a measurement is erroneous.
- The four predictors are bill length, bill depth, flipper length and body mass. Species supplies the LDA target and plot colors. Island and sex are excluded. Year determines the split.

| Species | Birds | Bill length (mm) | Bill depth (mm) | Flipper length (mm) | Body mass (g) |
|---|---:|---:|---:|---:|---:|
| Adélie | 151 | 38.79 | 18.35 | 189.95 | 3,701 |
| Chinstrap | 68 | 48.83 | 18.42 | 195.82 | 3,733 |
| Gentoo | 123 | 47.50 | 14.98 | 217.19 | 5,076 |

*Values are sample means. [Standard deviations](results/by_species.csv) and [year counts](results/counts.csv) are available separately.*

![Scatterplot with one line per species and a matrix of the six pairwise correlations](results/measurements.png)

Across all birds, longer flippers accompany greater mass (Pearson **r = 0.871**, 95% Fisher interval 0.843–0.895, two-sided p < 0.001). Spearman’s rank correlation is 0.840. The pooled correlation partly reflects the size difference between species. Within-species correlations remain positive for Adélie (0.468), Chinstrap (0.642) and Gentoo (0.703). These are exploratory associations. Sex and other differences could contribute, and no causal effect is established. [Correlation estimates](results/association.csv)

## 2. PCA — which measurements vary together?

PCA summarizes variation without using species labels. For this descriptive analysis we used all 342 birds and standardized each measurement as `(value − mean) / sample SD`. Otherwise the larger numerical scale of grams could dominate the millimeter measurements. The covariance of the standardized data equals the original correlation matrix.

Bartlett’s test of sphericity rejects an identity correlation matrix (χ² = 838.08, 6 df, p < 0.001). Overall KMO is 0.687, with individual values of 0.624–0.788. This indicates modest shared structure. Neither diagnostic measures predictive accuracy.

| Component | Eigenvalue | Variance | Cumulative | Shuffled 95th percentile |
|---|---:|---:|---:|---:|
| PC1 | 2.754 | 68.84% | 68.84% | 1.193 |
| PC2 | 0.773 | 19.31% | 88.16% | 1.077 |
| PC3 | 0.365 | 9.13% | 97.29% | 1.000 |
| PC4 | 0.108 | 2.71% | 100.00% | 0.940 |

![PCA scores colored by species and scree plot compared with 2,000 shuffled datasets](results/pca.png)

**One dominant component.** In 2,000 repetitions, we independently shuffled each measurement across birds and recomputed the ordered eigenvalues. Only PC1 exceeds the corresponding 95th percentile. The eigenvalue-above-one rule agrees. We keep PC1 as the dominant summary and display PC2 for a two-dimensional view.

**What the axes mean.** PC1 correlates strongly with flipper length (+0.956) and mass (+0.910), and also with bill length (+0.755) and depth (−0.664). High scores tend to describe heavier birds with longer flippers and shallower bills. PC2 mainly tracks bill depth (+0.701) and length (+0.525). Adélie and Chinstrap overlap on this map. [Loadings](results/pca_loadings.csv) are correlations with scores. [Weights](results/pca_weights.csv) multiply standardized measurements to compute scores. Axis signs may reverse without changing the interpretation.

## 3. LDA — can the measurements identify a later sample?

We trained on **223 birds from 2007–2008** and evaluated on **119 from 2009**. LDA uses the class means, a pooled within-class covariance matrix and training class frequencies to assign a species. With three classes there are at most two discriminant axes. LD1 separates Gentoo from the other two species. LD2 helps distinguish Adélie from Chinstrap.

The primary model uses all four measurements. For the comparison below we used the same five stratified training folds. Each pipeline learned scaling and any PCA projection inside its training fold. The descriptive PCA above never entered the classifier. The final model refitted its scaler and LDA on the 223 training records.

| Inputs to LDA | Mean validation accuracy | SD across folds |
|---|---:|---:|
| PC1 | 88.29% | 5.02 pp |
| PC1 and PC2 | 88.30% | 3.85 pp |
| All four measurements | **98.65%** | **2.03 pp** |

*pp = percentage points. [Fold-level accuracy and macro F1](results/validation.csv)*

![2009 discriminant scores with the one error circled and a confusion matrix with actual classes in rows](results/lda.png)

**2009 results.** Accuracy was **99.16%** (118/119, 95% Wilson interval 95.39%–99.85%). Always predicting Adélie, the most common training species, would give 43.70%. Balanced accuracy was 99.36% and macro F1 was 0.990. In 9,999 random reorderings of 2009 labels with predictions held fixed, none matched the observed accuracy (plus-one p = 0.0001). This check assumes exchangeable labels under independence.

| Species | Precision | Recall | F1 | Test birds |
|---|---:|---:|---:|---:|
| Adélie | 1.000 | 0.981 | 0.990 | 52 |
| Chinstrap | 0.960 | 1.000 | 0.980 | 24 |
| Gentoo | 1.000 | 1.000 | 1.000 | 43 |

The only error was [record 130](results/predictions.csv), an Adélie classified as Chinstrap. Its 44.1 mm bill and 210 mm flippers were longer than the Adélie averages. The dark circle marks it in the plot.

**Model assumptions.** On training data, [Box’s M](results/box_m.csv) suggests unequal class covariances (approximate χ² = 53.08, 20 df, p = 0.000079). The test is sensitive to non-normality. Of 12 within-species [Shapiro–Wilk tests](results/normality.csv), Gentoo bill length and flipper length depart from normality after Holm adjustment at 5%. Marginal checks cannot establish joint normality. The classification results support use in this sample despite those departures. Estimated probabilities should be treated cautiously.

## 4. Conclusion and limits

The two principal components preserve 88.16% of total variation, yet discarding the other directions costs about **10.34 percentage points** of cross-validated classification accuracy, calculated before rounding. PCA prioritizes variation across birds. LDA uses labels to find differences between species, including differences along lower-variance directions. For classification, retain all four measurements.

The observations cover three islands and three breeding seasons. Birds from the same location may be correlated. The Wilson interval treats records as independent, and holding out one year tests performance in the same region. Performance elsewhere remains unknown.

## Reproduce the analysis

Tested with Python 3.13 on Windows. From the project folder in PowerShell, run the following commands. Installation requires internet access. The analysis then uses the bundled CSV.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis.py
.\.venv\Scripts\python.exe -m unittest -v
```

With a compatible Python environment already active, use `python analysis.py` and `python -m unittest -v`. The script regenerates the CSV tables and three PNG figures in [results](results/). The PDF and README are snapshots of the reported run. Random seeds are fixed. [Tests](test_analysis.py) check cleaning, standardization, component reconstruction, the time split and agreement between predictions and metrics.

## Data credit and reading

- K. B. Gorman and Palmer Station LTER collected the observations. A. M. Horst, A. P. Hill and K. B. Gorman published [palmerpenguins](https://doi.org/10.5281/zenodo.3960218) and the [dataset description](https://doi.org/10.32614/RJ-2022-020). The observations are available under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- Y. Gatsoulis, *A Little Book of Python for Multivariate Analysis*, sections 2.1.4–2.1.6. W. McKinney, *Python for Data Analysis*, 2nd edition. C. Vințe, *Matrix Computing in Python Using numpy*.
- Method references include [parallel analysis](https://www.graphpad.com/guides/prism/latest/statistics/stat_pca_process_selection_parallel_analysis.htm) and [Box’s M test](https://search.r-project.org/CRAN/refmans/heplots/help/boxM.html).
