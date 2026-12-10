// ThermoPredict-AI — technical report (Phase 7).
// Build from the project root:  typst compile --root . report/thermopredict_report.typ
// Step 7.2: OUTLINE ONLY. Each section states its page budget and planned content;
// the text is written in later steps.

#set document(title: "ThermoPredict-AI: Predicting a Combined Cycle Power Plant's Output", author: "ThermoPredict-AI")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.9em, text(size: 13pt, it))

// A visible planning note (removed as each section is written).
#let plan(pages, body) = block(
  width: 100%, inset: 9pt, radius: 4pt, fill: luma(245), stroke: 0.5pt + luma(200),
  [#text(size: 9pt, fill: luma(90))[*Plan · about #pages* \ #body]],
)

#align(center)[
  #v(1.5cm)
  #text(size: 20pt, weight: "bold")[ThermoPredict-AI]
  #v(0.2em)
  #text(size: 13pt)[Predicting a combined cycle power plant's net electrical output \ from four ambient measurements]
  #v(0.8em)
  #text(size: 10pt, fill: luma(80))[Technical report · outline draft]
  #v(1cm)
]

#plan[0.5 page (abstract)][
  The problem in two sentences; the method (eight models from four families, several written from scratch and
  checked against libraries; model choice by 5-fold cross-validation; a test set used once).
  The headline result: XGBoost, test RMSE *2.926 MW* (95% CI 2.73–3.14), R² 0.970, against 16.94 MW
  for predicting the mean. The practice that frames the report: *39 predictions written down
  before their results*, with the exact count of each verdict (tallied in the prediction-record step)
  and the refuted ones reported. The served system (API +
  dashboard) in one sentence.
]

= Introduction

A combined cycle power plant generates electricity in two linked stages. A gas turbine burns fuel
in compressed ambient air; its hot exhaust then raises steam in a heat-recovery boiler, which drives
a steam turbine whose exhaust is condensed under vacuum. How much electricity the plant delivers
at full load depends strongly on the ambient air (its temperature, pressure and humidity) and on
how well the condenser holds its vacuum. Predicting that output from a handful of routine
measurements is useful for planning and for spotting a plant that underperforms its conditions.

This report studies that prediction on a public dataset: 9,568 hourly averages from one plant
at full load, 2006–2011 (UCI Machine Learning Repository, dataset 294). The task is a regression:
predict the net electrical output *PE* (MW) from ambient temperature *AT* (°C), exhaust vacuum
*V* (cm Hg), ambient pressure *AP* (mbar) and relative humidity *RH* (%).

The aim was not only an accurate model but a trustworthy result. Four practices run through the
work, and through this report:

+ *Model choice by cross-validation, with a test set used once.* Eight models were compared on the
  same five folds of the training data; the held-out test set was evaluated a single time, at the
  end, after a dry run had reproduced every earlier score.
+ *Implementations from scratch, each checked against a reference.* The linear solvers, a
  regression tree, kernel ridge regression, a neural network with backpropagation and three
  optimisers were written in NumPy and compared with scikit-learn or PyTorch, or with exact
  identities such as finite-difference gradients.
+ *Predictions written down before results.* At the end of each phase, the expected outcomes of the
  next were recorded, then marked confirmed or refuted with evidence: 39 predictions in all.
+ *A served model that provably serves the evaluated numbers.* The chosen models run behind a
  tested web API and dashboard, and every layer is shown to reproduce the evaluated predictions
  exactly.

Section 2 describes the data and the evaluation protocol, Section 3 what the data shows before
any model, and Section 4 the models. Section 5 gives the results, Section 6 how the models behave
outside the data, and Section 7 the served system. Section 8 lists every prediction and its verdict;
Sections 9 and 10 cover limitations and reproducibility. Full derivations, every experiment and
every number are in the project's documentation, which this report cites by experiment number
(E01–E32).

= Data and evaluation protocol

== The data

The dataset has 9,568 rows, five numeric columns and no missing values; its minima and maxima match
the published ones exactly. Two features needed a decision. There are 41 pairs of exactly
duplicated rows; all were kept, as in the original study, so that results stay comparable. When
the data were split, 6 test rows and 12 validation rows turned out to have an exact copy in the
training set (0.42% and 0.84% of those sets), a small leakage reported rather than removed. And
55 hours have RH slightly above 100% (at most 100.16%); these were kept unchanged, as the excess is
within humidity-sensor error. The rows carry no timestamps and arrive shuffled, so nothing here
measures the ability to forecast future hours.

== Split and model selection

The rows were split once, at random with seed 42, into training (6,698 rows, 70%), validation
(1,435, 15%) and test (1,435, 15%) sets. The three have similar output distributions (mean PE
454.4, 454.8 and 453.8 MW; standard deviation 17.1, 17.0 and 16.9 MW).

Every model was fitted on the training set only, and every statistic it uses, such as the means
and standard deviations for scaling, came from the training rows. From Phase 3 onwards, every
choice of model settings was made by *5-fold cross-validation (CV) on the training set*, with the
same five folds (1,339–1,340 rows each) for every model, so that models can be compared fold by
fold. Some of the first comparisons in Phase 2 looked at validation scores; of the settings that
reach the final comparison, only the polynomial degree was first chosen that way, and it was chosen
again by CV (E11). The validation set was otherwise
used to report, not to choose.

The *test set was used once*, at the end (E32). Before it was read, the evaluation script was run
on the validation set and had to reproduce every model's logged validation score to 0.001 MW; it
then evaluated the test set and refuses to run on it again.

== Metrics and uncertainty

Models are compared by root mean squared error, with mean absolute error and the coefficient of
determination alongside:
$ "RMSE" = sqrt(1/n sum_(i=1)^n (y_i - hat(y)_i)^2), quad
  "MAE" = 1/n sum_(i=1)^n |y_i - hat(y)_i|, quad
  R^2 = 1 - (sum_i (y_i - hat(y)_i)^2) / (sum_i (y_i - macron(y))^2). $
All are in MW except $R^2$. The reference point is the *mean baseline*, which predicts the
training mean for every hour; its RMSE is close to the standard deviation of PE, about 17 MW.

A single test set of 1,435 hours gives a noisy estimate, so final scores carry 95% bootstrap
intervals (2,000 resamples of the test rows). Two models are compared on the *same* resamples, so
that their difference, not just each score, gets an interval. Comparisons on CV folds report the
mean difference, its standard error and the number of folds on which one model wins.

== Recording predictions

Each phase ended with a table of predictions about the next one, with the reasoning behind each,
committed to the project's history before the next phase's code was written. Each was later marked
confirmed, refuted or not tested, with evidence. Section 8 collects all 39.

= What the data says

Ambient temperature dominates. Its correlation with output is $r = -0.948$, so a straight line in
AT alone accounts for about 90% of the variance in PE. The physics is direct: warmer air is less
dense, the compressor draws less mass, and the gas turbine produces less. Exhaust vacuum is next
($r = -0.870$): a poorer vacuum raises the steam turbine's back-pressure and cuts its work. Pressure
($+0.518$) and humidity ($+0.390$) matter less.

The inputs overlap heavily. AT and V are correlated at $+0.844$, plausibly because hot days mean
warmer cooling water and a poorer vacuum. A linear model can still predict well from both, but
cannot apportion the effect between them reliably: their coefficients vary more from sample to
sample than those of AP and RH (confirmed by bootstrap in Phase 2, P6).

#figure(
  image("../reports/figures/04_RH_vs_PE_by_temperature.png", width: 92%),
  caption: [Humidity against output within 4 °C bands of temperature. In every band the slope is
  negative; pooled over all hours it is positive. Cold hours are both more humid and more productive.],
) <fig-simpson>

Humidity shows why one variable at a time can mislead (@fig-simpson). Over all hours, more humid
hours produce *more* ($r = +0.390$), which contradicts the physics: humid air is slightly less dense.
Within every 4 °C band of temperature, the relationship is *negative*, and the partial correlation
of RH with output once AT's linear effect is removed is $-0.467$. This is Simpson's paradox: cold
hours are both more humid and more productive. The same control shows that most of pressure's raw
correlation was temperature in disguise (partial $r = +0.136$), while the condenser vacuum keeps a
substantial effect of its own ($-0.408$).

These observations set the modelling agenda: a model must capture AT's dominant, slightly curved
effect (output flattens above about 28 °C), use V's independent information, and not be misled by
correlated inputs. The remaining sections show how far each family of models gets.

= Models
#plan[3 pages · Fig. 14 (boosting) and Fig. 19 (network averaging); one verification table][
  Short subsection per family, each with its key idea, its one equation, and how it was *verified*:
  - *Linear family:* normal equation and gradient descent (agree to 10⁻⁶; conditioning 4.4×10¹⁰ → 23.8
    after standardising); polynomial degree chosen by CV (degree 5); ridge and lasso (no accuracy gain).
  - *Trees:* a regression tree from scratch (identical to scikit-learn up to depth 5); Random Forest;
    gradient boosting and XGBoost.
  - *Kernels:* kernel ridge from scratch (matches scikit-learn to 4×10⁻¹²); SVR.
  - *Neural networks:* an MLP with backpropagation in NumPy (gradient check 10⁻¹¹), mini-batch
    SGD / momentum / Adam from scratch, size by CV, early stopping, averaging five seeds; the same
    network in PyTorch (gradients agree to 7×10⁻¹⁷).
  Verification table: each from-scratch component, its reference, and the agreement.
]

= Results
#plan[2.5 pages · new Fig. A (test RMSE with 95% CIs) · new Fig. B (CV vs validation vs test)][
  The CV leaderboard and how it was built up phase by phase. The final test leaderboard with
  bootstrap CIs and paired differences: every neighbouring gap is real except SVR vs kernel ridge.
  Why every model scored *better* on test than on validation (three unusual cold hours in
  validation), and why CV was the closer guide. Averaging networks vs single networks (3.54 vs 3.79).
]

= Behaviour outside the data
#plan[1.5 pages · Fig. 21 (extrapolation)][
  The three families extrapolate differently: trees exactly flat, linear keeps its slope, tanh
  networks bend towards flat. Disagreement grows to tens of MW just past the training range, which
  is why the API flags out-of-range inputs rather than trusting any model there. The cold hours:
  every model missed the same three validation hours by 30–49 MW; the test set has none (U4 refuted).
]

= From models to a served system
#plan[1.5 pages · one small architecture diagram (new)][
  Saved artefacts reproduce the evaluated predictions bit for bit. The FastAPI service: validation
  (and the two crashes the first version had), the out-of-range flag, batch predictions, speed.
  The dashboard: a pure client of the API. The checks that keep one source of truth: the
  leaderboard vs the research notes, published vs enforced limits, schema vs generated types,
  and no data in the dashboard. 112 automated tests.
]

= The prediction record
#plan[1.5 pages · one table (all 39 predictions, compact) or a summary table + appendix][
  Every prediction (P1–P7, Q1–Q7, R1–R7, S1–S6, T1–T6, U1–U6) with its verdict. Counts confirmed /
  partly / refuted / untested. What the refuted ones taught: Q7 (degree 5 beat degree 3), R3 (a single
  network only tied the kernels), S5 (the first API crashed on bad input), U4 (the error floor was
  three hours, not the models).
]

= Limitations and future work
#plan[0.75 page][
  No timestamps, so no forecasting claims; one dataset, one plant; a single train/test split
  (1,435 test hours); the out-of-range check is per input, not joint; no prediction intervals;
  the service isn't production-ready (no authentication or monitoring); browser checks were
  scripted by hand. Future: prediction intervals (e.g. quantile boosting or conformal), a joint
  out-of-distribution check, Playwright tests.
]

= Reproducibility
#plan[0.5 page][
  Environment and versions; commands that rebuild every number (split, scripts, artefacts,
  tests, report); data and test-file hashes; where each experiment is logged (E01–E32).
]

#plan[References: about 0.5 page][
  UCI dataset (Tüfekci 2014 and Kaya et al. 2012), XGBoost (Chen & Guestrin 2016), Random Forests
  (Breiman 2001), Adam (Kingma & Ba 2015), Xavier initialisation (Glorot & Bengio 2010),
  scikit-learn, FastAPI. To be checked against the original sources before inclusion.
]
