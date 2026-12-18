# depmarker

Which cancer gene dependencies can be predicted from a tumour's molecular profile, and do
those predictions survive in a cancer type the model has never seen?

## Why I built this

A drug target is far more useful when it comes with a biomarker, something you can measure
in the tumour that tells you which patients are likely to respond. KRAS inhibitors are given
to patients whose tumours carry a KRAS mutation. PRMT5 inhibitors are being trialled in
tumours that have lost the neighbouring gene MTAP. In both cases the biomarker is what turned
"this gene matters in some cancers" into a trial with a defined patient group.

The DepMap project has knocked out nearly every gene in over a thousand cancer cell lines and
measured how much each line suffers. The same lines have been profiled for gene expression,
mutations and copy number. So for each gene I can ask a supervised-learning question: given
the molecular profile of a line, can I predict how much it depends on this gene? Where the
answer is yes, the features the model relies on are candidate biomarkers.

My previous project ([toxshift](https://github.com/PatrickT99/toxshift)) was about how far
toxicity models can be trusted on chemistry they were not trained on. This one asks the same
kind of question about biology. A model that predicts dependency well on random held-out
lines may only have learned which tissue a line comes from, and tissue is not a biomarker
anyone needs a model for. So every model is also scored with whole cancer lineages held out.

## Data

Everything comes from the DepMap 24Q4 Public release (CC BY 4.0), downloaded from its
figshare record by `scripts/download_data.py`, which also verifies the checksums.

The quantity being predicted is the Chronos gene effect from the CRISPR screens. Zero means
knocking the gene out made no difference to the line; minus one is the typical effect of
knocking out a gene that every cell needs. I call a gene a dependency of a line when its
gene effect is below -0.5.

Not every gene is worth modelling. Genes that every line needs have nothing for a biomarker
to separate, and neither do genes that almost no line needs. A gene is kept as a target if
it is a dependency in at least 20 lines, is not one in at least 100, is not on DepMap's
common-essential list and was screened in every line.

The features are expression of protein-coding genes (log2 TPM + 1), whether each gene carries
a damaging or a hotspot mutation, and relative copy number. Features that barely vary across
lines are dropped; the thresholds are in [configs/default.yaml](configs/default.yaml). Cell
lines that DepMap labels as non-cancerous are removed.

## Method

Four predictors are compared, all trained on the same features:

- the mean gene effect of the training lines from the same lineage, which uses no omics at
  all and is the bar the others have to clear;
- ridge regression on every feature, one model per gene, with the penalty chosen by
  leave-one-out error;
- gradient-boosted trees (LightGBM), one model per gene, on a shortlist of the features most
  correlated with that gene;
- a multitask MLP that predicts every gene at once.

The shortlist for the tree model is rebuilt inside every training fold. Choosing features on
all the data and then cross-validating would leak the test lines into the model, and with
tens of thousands of features and about a thousand lines that leak is large.

Each model is cross-validated twice with five folds: once with lines assigned to folds at
random, and once with every lineage assigned to a single fold, so that the test lines always
come from tissues absent from training.

The score for a gene is the Pearson correlation between predicted and observed gene effect
across lines, using out-of-fold predictions only. I also report the same correlation after
subtracting each lineage's mean from both, which asks whether the model can rank lines of
the same tissue against each other. P-values for r > 0 are corrected across genes with
Benjamini-Hochberg.

To see which data type carries the signal, the tree model is re-run with expression only,
mutations only and copy number only.

As a check that the pipeline finds real biology, [biomarkers.py](src/depmarker/biomarkers.py)
lists 18 textbook relationships (KRAS-mutant lines need KRAS, MTAP-deleted lines need PRMT5,
lines that have lost SMARCA4 need its paralog SMARCA2, and so on) and the report states where
the expected gene lands in the tree model's feature ranking.

## Results

All numbers below come from one run on DepMap 24Q4 with the settings saved in
[results/config_used.yaml](results/config_used.yaml). After filtering there are 1,091 tumour
cell lines from 24 lineages, 35,602 features (15,782 expression, 1,487 mutation, 18,333 copy
number) and 2,371 target genes. Of the 17,916 genes in the screen, 13,262 are a dependency in
fewer than 20 lines, 1,454 are common essentials and 829 were not screened in every line.

### How predictable are dependencies?

| Model | Split | Median r | Median r within lineage | Genes r ≥ 0.2 | Genes r ≥ 0.4 | Genes r ≥ 0.6 |
|---|---|---|---|---|---|---|
| Lineage mean | random folds | 0.16 | | 834 | 109 | 9 |
| Lineage mean | lineage held out | -0.11 | | 0 | 0 | 0 |
| Ridge | random folds | 0.29 | 0.20 | 1769 | 452 | 38 |
| Ridge | lineage held out | 0.22 | 0.18 | 1371 | 183 | 11 |
| Multitask MLP | random folds | 0.23 | 0.13 | 1408 | 211 | 16 |
| Multitask MLP | lineage held out | 0.14 | 0.11 | 736 | 65 | 1 |
| Boosted trees | random folds | 0.26 | 0.17 | 1591 | 356 | 64 |
| Boosted trees | lineage held out | 0.19 | 0.15 | 1143 | 193 | 36 |

Here r is computed per gene, between out-of-fold predictions and observed gene effect across
all 1,091 lines. The lineage mean gives every line of a lineage the same value, so it has no
within-lineage score.

![Per-gene correlation by model and split](results/figures/fig1_predictability.png)

Most dependencies are only weakly predictable. Even with random folds the best median r is
0.29, and 452 of the 2,371 genes reach r ≥ 0.4 with ridge.

A good part of that is tissue. With random folds, the lineage mean on its own reaches r ≥ 0.2
for 834 genes and r ≥ 0.4 for 109, without looking at a single omics feature. All 109 are
among the 356 genes the tree model predicts at that level.

Holding lineages out removes that shortcut. The lineage mean then has nothing to offer, since
it falls back to the average of the training lines. Its r is below zero because of how the
folds are pooled: the training average is low exactly when the held-out fold is high. The
number of genes with r ≥ 0.4 drops from 452 to 183 for ridge, from 356 to 193 for the trees
and from 211 to 65 for the MLP.

![Tree model, random folds against lineage held out](results/figures/fig2_random_vs_lineage.png)

The genes that lose the most are transcription factors of blood cancers. PAX5 goes from
r = 0.72 to -0.07, EBF1 from 0.79 to 0.09 and IRF4 from 0.79 to 0.38. The model can predict
them only after it has seen other lines of the same lineage, so what it learned was the
tissue. KRAS (0.78 in both schemes), NRAS (0.72 and 0.73) and MDM2 (0.80 and 0.79) do not
move, because their biomarker is a mutation that means the same thing in every tissue.

Ridge and the trees are good at different genes. Ridge has the higher median and beats the
trees on 1,662 of the 2,371 genes when lineages are held out. The trees win on the genes that
matter most for this question: 36 genes reach r ≥ 0.6 against 11 for ridge, and of the 255
genes where either model reaches 0.4 the trees are ahead on 149. My reading is that most
genes carry a weak signal spread over many features, which a heavily penalised linear model
averages well, while the strongly predictable genes hinge on one or two features that a tree
can isolate.

The MLP is behind both. Its numbers come from a second run. In the first run it used a
learning rate of 0.001 and collapsed to predicting the same value for every line, which I
noticed because its r was negative for every gene. I lowered the learning rate to 0.0001,
picked from three values on the validation slice inside one training fold, and re-ran only
the MLP. It has had far less tuning than a fair deep-learning baseline would need, so I would
not read its position as evidence against neural networks for this problem.

### Which data type carries the signal?

| Features given to the tree model | Genes r ≥ 0.4, random folds | Genes r ≥ 0.4, lineage held out |
|---|---|---|
| Expression only | 335 | 182 |
| Mutation only | 18 | 12 |
| Copy number only | 7 | 6 |
| All three | 356 | 193 |

Expression alone gets almost everything the full model gets, in line with Dempster et al.
(2020). Mutations predict few genes, but they are the well-known oncogene addictions: with
lineages held out, the mutation-only model reaches r = 0.78 for NRAS, 0.75 for KRAS and 0.71
for BRAF, and 0.61 for MDM2 through TP53 status. The best copy-number-only genes are DDX3X
(0.69), ERBB2 (0.47) and VPS4A (0.47). The full table is in
[results/tables/feature_types.md](results/tables/feature_types.md).

### Does the pipeline recover known biology?

Of the 18 control relationships, 16 could be tested. ESR1 is a dependency in fewer than 20
lines, and PRMT5 is on the common-essential list in this release, so the MTAP example from
the introduction cannot be checked here. For the rest, the table gives the rank of the
expected gene among the tree model's features, by split gain, when fitted on all lines.

| Target | Expected | Rank of expected feature | Top feature | r, random | r, lineage held out |
|---|---|---|---|---|---|
| KRAS | KRAS | 1 | KRAS hotspot mutation | 0.78 | 0.78 |
| NRAS | NRAS | 1 | NRAS hotspot mutation | 0.72 | 0.73 |
| BRAF | BRAF | 1 | BRAF hotspot mutation | 0.78 | 0.75 |
| PIK3CA | PIK3CA | 1 | PIK3CA hotspot mutation | 0.60 | 0.55 |
| SOX10 | SOX10 | 1 | SOX10 expression | 0.84 | 0.83 |
| IRF4 | IRF4 | 1 | IRF4 expression | 0.79 | 0.38 |
| MYCN | MYCN | 1 | MYCN expression | 0.57 | 0.64 |
| MDM2 | TP53 | 1 | TP53 damaging mutation | 0.80 | 0.79 |
| SMARCA2 | SMARCA4 | 1 | SMARCA4 expression | 0.59 | 0.54 |
| ARID1B | ARID1A | 1 | ARID1A damaging mutation | 0.36 | 0.28 |
| STAG1 | STAG2 | 1 | STAG2 expression | 0.49 | 0.40 |
| ERBB2 | ERBB2 | 2 | PGAP3 expression | 0.60 | 0.53 |
| VPS4A | VPS4B | 3 | SERPINB8 copy number | 0.58 | 0.57 |
| WRN | MLH1 | 6 | SMAP1 expression | 0.62 | 0.58 |
| CTNNB1 | APC or CTNNB1 | 18 | AXIN2 expression | 0.72 | 0.69 |
| EGFR | EGFR | not ranked | C1orf116 expression | 0.56 | 0.54 |

In 11 of the 16 the expected gene is the single most important feature. For ERBB2 the top
feature is expression of PGAP3, which sits next to ERBB2 on chromosome 17 and is amplified
with it, so it is the same signal under a neighbour's name. For CTNNB1 the model leans on
expression of AXIN2, a gene that WNT signalling switches on, and not on the APC or CTNNB1
mutations themselves. EGFR is a miss: no EGFR feature gets any weight. I have not worked out
why SMAP1 expression ranks above MLH1 for WRN.

![Observed gene effect against the expected biomarker](results/figures/fig4_controls.png)

### Targets that come with a biomarker

I count a gene as having a usable biomarker when the tree model reaches r ≥ 0.4 with lineages
held out, the correlation is significant at q ≤ 0.05 in both schemes, and the model's top
feature is among the top five in at least 8 of the 10 cross-validation fits. 166 genes pass.
The full list is [results/candidates.csv](results/candidates.csv); these are the first twelve.

| Target | r, lineage held out | r, random | Top feature | Correlation of feature with gene effect |
|---|---|---|---|---|
| SOX10 | 0.83 | 0.84 | SOX10 expression | -0.85 |
| PAX8 | 0.81 | 0.83 | PAX8 expression | -0.67 |
| FAM50A | 0.81 | 0.81 | FAM50B expression | 0.75 |
| MDM2 | 0.79 | 0.80 | TP53 damaging mutation | 0.66 |
| KRAS | 0.78 | 0.78 | KRAS hotspot mutation | -0.77 |
| RPP25L | 0.77 | 0.77 | RPP25 expression | 0.73 |
| HNF1B | 0.75 | 0.74 | HNF1B expression | -0.76 |
| TP63 | 0.75 | 0.75 | TP63 expression | -0.67 |
| BRAF | 0.75 | 0.78 | BRAF hotspot mutation | -0.76 |
| EFR3A | 0.74 | 0.75 | EFR3B expression | 0.58 |
| NRAS | 0.73 | 0.72 | NRAS hotspot mutation | -0.79 |
| MYB | 0.72 | 0.77 | MYB expression | -0.66 |

A negative correlation means that more of the feature goes with a stronger dependency. The
list falls into a few recognisable groups. There are oncogenes marked by their own mutation
(KRAS, NRAS, BRAF), and transcription factors marked by their own expression (SOX10, PAX8,
HNF1B, TP63, MYB). There are paralog pairs, where a line needs one gene because it expresses
little of its twin: FAM50A with FAM50B, RPP25L with RPP25, EFR3A with EFR3B, DDX3X with DDX3Y.
And there are genes that are needed only where p53 still works (MDM2, MDM4, PPM1D). For 39 of
the 166 the top feature is the target gene itself, and for 155 it is an expression feature.

Two cautions about this list. GJA1 expression is the top feature for 16 of the 166 genes. One
gene explaining 16 different dependencies looks more like a marker of broad cell state than
16 separate biomarkers, so I would not take those at face value. And the q-value does almost
no filtering: with 1,091 lines even a small correlation is significant, and 2,200 of the
2,371 genes pass q ≤ 0.05 for the tree model with lineages held out. The threshold on r is
what does the work.

### Limits

These are cell lines grown in a dish, and gene effect measures growth in that setting. A
dependency that is predictable here is a hypothesis about patients at most.

Each scheme was run once, with one assignment of lines to folds, so there are no error bars.
Differences of a handful of genes between models should not be read into. With lineages held
out, each fold contains several lineages at once, and a different grouping would change the
per-gene numbers.

The ridge penalty is the only hyperparameter chosen by cross-validation. The tree settings
were fixed in advance and the MLP was barely tuned.

A top feature is a correlate found by split gain. It is not a cause, and nothing here has
been tested in the lab. Many of the paralog pairs are already described in the DepMap
literature as far as I know, and I have not checked each of the 166 candidates against it.

## Running it

```powershell
uv sync --extra app
uv run python scripts/download_data.py    # about 2.4 GB into data/raw
uv run python scripts/prepare_data.py     # builds data/processed
uv run python scripts/run_benchmark.py    # both split schemes, all models
uv run python scripts/make_report.py      # tables, figures, biomarkers.csv, candidates.csv
uv run pytest
uv run streamlit run app/app.py           # look up a gene
```

`run_benchmark.py --quick` runs 60 genes with small models and writes to `results/_quick`,
which is enough to check that everything is wired together. The full benchmark takes about
two hours on a 12-thread laptop CPU, most of it in the per-gene tree models.
`run_benchmark.py --models mlp` re-runs a single model and scores the others from their
saved predictions.

## Layout

```
src/depmarker/
    data.py          raw DepMap tables -> feature matrix and target matrix
    splits.py        random folds and lineage-held-out folds
    models.py        lineage mean, ridge, boosted trees, multitask MLP
    evaluation.py    per-gene correlation, within-lineage correlation, FDR
    biomarkers.py    feature rankings and the known-biology controls
scripts/             download_data, prepare_data, run_benchmark, make_report
configs/default.yaml every threshold and hyperparameter
tests/               unit tests on small synthetic data
app/app.py           Streamlit page for looking up one gene
results/             metrics, tables and figures written by the scripts
```

## References

- DepMap, Broad (2024). DepMap 24Q4 Public. Figshare+.
  https://doi.org/10.25452/figshare.plus.27993248.v1
- Tsherniak A. et al. (2017). Defining a cancer dependency map. *Cell*.
- Dempster J. M. et al. (2021). Chronos: a cell population dynamics model of CRISPR
  experiments that improves inference of gene fitness effects. *Genome Biology*.
- Dempster J. M. et al. (2020). Gene expression has more power for predicting in vitro
  cancer cell vulnerabilities than genomics. *bioRxiv*.
- Kryukov G. V. et al. (2016). MTAP deletion confers enhanced dependency on the PRMT5
  arginine methyltransferase in cancer cells. *Science*.
- Chan E. M. et al. (2019). WRN helicase is a synthetic lethal target in microsatellite
  unstable cancers. *Nature*.
