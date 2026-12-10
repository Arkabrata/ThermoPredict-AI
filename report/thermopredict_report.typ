// ThermoPredict-AI — technical report (Phase 7).
// Build from the project root (figures and tables first):
//   python report/make_figures.py && python report/make_tables.py
//   typst compile --root . --input commit=$(git rev-parse --short HEAD) \
//     report/thermopredict_report.typ report/thermopredict_report.pdf

#set document(title: "ThermoPredict-AI: Predicting a Combined Cycle Power Plant's Output", author: "ThermoPredict-AI",
              date: datetime(year: 2026, month: 12, day: 10))   // fixed, so rebuilds give identical PDFs
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.9em, text(size: 13pt, it))
#import "predictions.typ": prediction-table, prediction-counts


#align(center)[
  #v(1.5cm)
  #text(size: 20pt, weight: "bold")[ThermoPredict-AI]
  #v(0.2em)
  #text(size: 13pt)[Predicting a combined cycle power plant's net electrical output \ from four ambient measurements]
  #v(0.8em)
  #text(size: 10pt, fill: luma(80))[Technical report · December 2026 · built from commit
  #raw(sys.inputs.at("commit", default: "(not recorded)"))]
  #v(1cm)
]

#block(inset: (x: 1.2cm))[
  #set text(size: 9.8pt)
  #set par(justify: true)
  *Abstract.* This report predicts the net hourly electrical output of a combined cycle power
  plant from four ambient measurements (temperature, exhaust vacuum, pressure and humidity), using
  9,568 hours of full-load operation from a public dataset. Eight models from four families
  (linear and polynomial regression, kernel methods, neural networks and tree ensembles) were
  compared on the same five cross-validation folds of a 70% training split. Their key parts were
  implemented from scratch and checked against reference libraries, agreeing to $10^(-6)$ or
  better. On a held-out test set used once, the best model, XGBoost, reaches an RMSE of
  *2.926 MW* (95% interval 2.73–3.14), MAE 2.160 MW and $R^2 = 0.970$, against 16.94 MW for
  predicting the mean. The ranking chosen by cross-validation held, and cross-validation was a
  closer guide to test performance than a single validation split. The models diverge sharply
  outside the conditions they were trained on, so the served system flags such inputs. Throughout
  the work, 39 predictions were written down before their results: #prediction-counts.at("Confirmed")
  were confirmed, #prediction-counts.at("Confirmed, qualified") confirmed with qualifications,
  #prediction-counts.at("Partly refuted") partly refuted, #prediction-counts.at("Refuted") refuted
  and #prediction-counts.at("Not tested") left untested. The chosen models are served by a tested
  web API and dashboard, which are shown to reproduce the evaluated predictions exactly.
]

= Introduction

A combined cycle power plant generates electricity in two linked stages. A gas turbine burns fuel
in compressed ambient air; its hot exhaust then raises steam in a heat-recovery boiler, which drives
a steam turbine whose exhaust is condensed under vacuum. How much electricity the plant delivers
at full load depends strongly on the ambient air (its temperature, pressure and humidity) and on
how well the condenser holds its vacuum. Predicting that output from a handful of routine
measurements is useful for planning and for spotting a plant that underperforms its conditions.

This report studies that prediction on a public dataset: 9,568 hourly averages from one plant
at full load, 2006–2011 (UCI Machine Learning Repository, dataset 294 @uci_ccpp @tufekci2014).
The task is a regression:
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

Eight models from four families reach the final comparison. Each family was built up step by step,
with the key parts written from scratch in NumPy and checked before a library version
(scikit-learn @pedregosa2011, XGBoost @chen2016 or PyTorch) was used for tuning. Settings were chosen by 5-fold CV throughout (Section 2.2).

== Linear models

The four-input linear model $hat(y) = theta_0 + bold(w)^top bold(x)$ minimises squared error, with
the closed-form solution $bold(theta)^* = (X^top X)^(-1) X^top bold(y)$ (the normal equation).
It reaches a validation RMSE of 4.739 MW, against 16.990 for the mean and 5.587 for temperature alone.
Its coefficients confirm the physics of Section 3: about $-2$ MW per °C of temperature, and a
negative weight on humidity once temperature is in the model.

The same solution was reached by batch gradient descent, but only after standardising the inputs:
it cuts the condition number of $X^top X$ from $4.4 times 10^10$ to $23.8$, without which gradient
descent stalls. The lesson carried straight into the neural networks.

The linear model's residuals are U-shaped in temperature: output is a slightly convex function of
AT. One added $"AT"^2$ term lowers validation RMSE from 4.74 to 4.54 MW. Full polynomials of the
standardised inputs go further; cross-validation chose degree 5 (125 terms, CV 4.029 MW), which beat
degree 3 on all five folds. Ridge and lasso regularisation gained less than 0.01 MW: with 6,698 rows,
these models are limited by their shape (bias), not by noisy estimates (variance).

== Trees and tree ensembles

A regression tree splits the input space into boxes and predicts each box's mean, choosing each
split to minimise the summed squared error of the two halves. A single tree approximates the smooth
temperature effect with a staircase and is worse than the polynomial (best CV 4.114 MW). Its
strength appears when many trees are combined.

A *Random Forest* @breiman2001 averages 300 deep trees, each grown on a bootstrap sample and choosing each split
from 2 randomly chosen inputs. Averaging $M$ predictors whose errors have variance $sigma^2$ and
pairwise correlation $rho$ gives variance $rho sigma^2 + (1 - rho) sigma^2 \/ M$, so decorrelated
trees average away much of their variance. The forest reaches CV 3.331 MW.

*Gradient boosting* @friedman2001 instead grows trees in sequence, each fitted to the errors of the model so far:
$ F_m (bold(x)) = F_(m-1) (bold(x)) + eta thin h_m (bold(x)), quad
  h_m approx "argmin"_h sum_i (y_i - F_(m-1) (bold(x)_i) - h(bold(x)_i))^2 . $
A small learning rate $eta$ needs more trees but overfits far less (@fig-boosting, left). The tuned
XGBoost model uses trees of depth 6, $eta = 0.03$, row subsampling 0.8 and 2,306 trees, and reaches
the best CV score of the project, 3.085 MW. Tree ensembles fit the training rows almost exactly
(XGBoost: 0.93 MW) and still generalise best: a large train/test gap alone does not mean a bad model.

#figure(
  image("figures/boosting.png", width: 100%),
  caption: [Gradient boosting. Left: boosting written from scratch with depth-4 trees; with
  $eta = 1$ the held-out error is lowest after about 47 trees and then rises, while smaller rates
  keep improving (held-out fold solid, training dotted). Right: XGBoost's CV error by tree depth,
  learning rate $eta$ and row subsampling $s$; depth 6 with $eta = 0.03$, $s = 0.8$ is best.],
) <fig-boosting>

== Kernel methods

Kernel ridge regression predicts with a weighted sum of similarities to every training hour,
$ hat(y)(bold(x)) = macron(y) + sum_(i=1)^n alpha_i k(bold(x), bold(x)_i), quad
  bold(alpha) = (K + lambda I)^(-1) (bold(y) - macron(y)), quad
  k(bold(x), bold(x)') = exp(-gamma ||bold(x) - bold(x)'||^2), $
on standardised inputs, solved with a Cholesky factorisation of the $6,698 times 6,698$ kernel
matrix. Support vector regression (SVR) uses the same kernel with an $epsilon$-insensitive loss that
ignores errors under $epsilon$. Tuned by CV ($gamma = 1, lambda = 0.1$; SVR $C = 100, epsilon = 1$
MW), the two tie at CV 3.850 and 3.854 MW. Like every smooth model in this study they trail the tree
ensembles by about 0.8 MW, which suggests sharp, region-like structure that a smooth surface cannot
follow; one plausible (unproven) source is the handful of exhaust-vacuum levels at which the
condenser commonly runs.

== Neural networks

The networks are multilayer perceptrons with $tanh$ hidden layers and a linear output,
$ bold(h)^((l)) = tanh(W^((l)) bold(h)^((l-1)) + bold(b)^((l))), quad
  hat(y) = W^((L)) bold(h)^((L-1)) + b^((L)), $
trained on standardised inputs and target to minimise $J = 1/(2n) sum_i (hat(y)_i - y_i)^2$, with
gradients from backpropagation. Plain gradient descent, mini-batch SGD, momentum and Adam were all
written from scratch; mini-batches of 64 reached the full-batch solution about 60 times faster, and
Adam @kingma2015 ($alpha = 0.003$) was used from then on. CV chose two hidden layers of 64 units, trained for 500
epochs.

A single network is a good smooth model, not a better one: CV 3.930 MW on average over five random
seeds, level with kernel ridge. Changing only the seed moves its validation error by 0.071 MW
(standard deviation), more than the gaps between the largest architectures. Averaging the five
seeds' networks is what moves the result (@fig-ensemble): CV 3.678 MW, better than kernel ridge on
every fold. Early stopping on a held-out 10% made single networks slightly better but their
average *worse* (3.758): averaging gains most from varied, flexible members, as in a forest.

The same network was rebuilt in PyTorch. Its automatic gradients match the NumPy backpropagation to
$7 times 10^(-17)$ in 64-bit arithmetic, and a step-by-step replay of Adam training matches to
$3 times 10^(-15)$ after 4,200 updates. Idiomatic PyTorch (32-bit, its own initialisation) reproduces
the averaged result statistically (CV 3.684 vs 3.678 MW).

#figure(
  image("../reports/figures/19_network_ensemble.png", width: 100%),
  caption: [Networks: early stopping and averaging (5-fold CV, mean ± SE). Left: single networks
  sit near kernel ridge; averaging five seeds moves the error well below it. Right: the error falls
  with each network added, more for networks trained for a fixed 500 epochs than for early-stopped
  ones.],
) <fig-ensemble>

== Verification

Every from-scratch component was checked against an independent reference before it was trusted
(@tab-verify). Where two correct implementations differed, the cause was traced: for trees and
boosting, every difference came from an exact tie, two splits with identical gain in a node of a few
rows, where both answers are equally optimal.

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, left, left),
    stroke: none,
    inset: (x: 6pt, y: 4pt),
    table.hline(),
    table.header([*Component (from scratch)*], [*Reference*], [*Agreement*]),
    table.hline(stroke: 0.5pt),
    [Normal equation], [`numpy.linalg.lstsq`], [$3 times 10^(-9)$ in the weights],
    [Batch gradient descent], [Normal equation], [$10^(-6)$],
    [Lasso (coordinate descent)], [Optimality (KKT) conditions], [$10^(-7)$],
    [Cross-validation loop], [scikit-learn, same folds], [$3 times 10^(-12)$],
    [Regression tree], [scikit-learn], [Identical to depth 5; deeper, exact ties],
    [Gradient boosting], [scikit-learn], [Identical for 105 trees; then an exact tie],
    [Kernel ridge], [scikit-learn `KernelRidge`], [$4 times 10^(-12)$],
    [Network gradients], [Finite differences], [$10^(-11)$ relative error],
    [Network, no hidden layer], [Linear regression], [$10^(-12)$ MW],
    [Network gradients], [PyTorch autograd (64-bit)], [$7 times 10^(-17)$],
    [Adam training], [`torch.optim.Adam`, replayed], [$3 times 10^(-15)$ after 4,200 steps],
    [Served model files], [The training code], [Bit-identical ($10^(-13)$ MW, linear)],
    table.hline(),
  ),
  caption: [Checks of the from-scratch implementations (E03, E04, E09–E16, E20, E21).],
) <tab-verify>

= Results

== The final test results

@tab-test gives every model's single evaluation on the test set, and @fig-test shows the
uncertainty. *XGBoost is the best model: test RMSE 2.926 MW (95% interval 2.73–3.14), MAE 2.160 MW
and $R^2 = 0.970$*, against 16.938 MW for the mean baseline. The order is the one chosen by
cross-validation, except that SVR and kernel ridge, tied in both, swap places; the predictions
written down before the test set was read had expected this ranking (U2, U3; Section 8).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: none,
    inset: (x: 6pt, y: 3.5pt),
    table.hline(),
    table.header([*Model*], [*Test RMSE (MW)*], [*95% interval*], [*Test MAE (MW)*], [*Test $R^2$*]),
    table.hline(stroke: 0.5pt),
    [*XGBoost*], [*2.926*], [2.73–3.14], [*2.160*], [*0.970*],
    [Random Forest], [3.158], [2.98–3.36], [2.367], [0.965],
    [Network, 64 × 64, average of 5], [3.543], [3.36–3.74], [2.676], [0.956],
    [SVR (RBF)], [3.675], [3.49–3.87], [2.749], [0.953],
    [Kernel ridge (RBF)], [3.678], [3.51–3.86], [2.845], [0.953],
    [Network, single (mean of 5)], [3.791], [—], [—], [—],
    [Polynomial, degree 5], [3.962], [3.78–4.15], [3.109], [0.945],
    [Linear, 4 inputs], [4.483], [4.31–4.67], [3.612], [0.930],
    [Mean baseline], [16.938], [16.48–17.34], [14.663], [−0.002],
    table.hline(),
  ),
  caption: [The final evaluation: every model once, on 1,435 test hours, fitted on the training
  set only with settings chosen by CV (E32). Intervals from 2,000 bootstrap resamples.],
) <tab-test>

#figure(
  image("figures/test_rmse.png", width: 88%),
  caption: [Test RMSE with 95% bootstrap intervals (the mean baseline, 16.94 MW, is off the scale).],
) <fig-test>

Individual intervals overlap, but they ignore the fact that all models are scored on the *same*
hours: a hard hour is hard for every model. Comparing models on the same bootstrap resamples removes
that shared difficulty. On those paired comparisons, every model is better than the next one down
the ranking, with an interval that excludes zero, except one pair:

- XGBoost beats the Random Forest by 0.232 MW (95% interval 0.152 to 0.321);
- the Random Forest beats the network average by 0.385 MW (0.289 to 0.490);
- the network average beats SVR by 0.131 MW (0.046 to 0.214);
- kernel ridge minus SVR is +0.003 MW (−0.042 to +0.048): *no difference*, as in CV;
- kernel ridge beats the polynomial by 0.284 MW, and the polynomial beats the linear model by 0.522 MW.

Averaging networks pays off on the test set by the same amount it did in CV: the five-network
average scores 3.543 MW against 3.791 for a single network (the mean of its five members), a gain
of 0.25 MW, matching the CV gain (3.930 → 3.678).

== Cross-validation, validation and test

#figure(
  image("figures/cv_val_test.png", width: 92%),
  caption: [Each model's 5-fold CV, validation and test RMSE. The ranking is the same on all three
  (apart from the tied SVR and kernel ridge); validation is the hardest set for every model and test
  the easiest.],
) <fig-sets>

@fig-sets compares the three estimates. The ranking agrees on all three (apart from the tied pair),
but every model scored
*better on test* than in CV (by 0.05–0.18 MW) and than on validation (by 0.26–0.50 MW).

The validation set is the outlier, and the reason is known. It contains three cold hours whose
conditions suggest about 480 MW but whose actual output was about 436–449 MW, plausibly hours when
the plant was not at full load. Every model, from every family, misses each of them by 31–49 MW,
and those three hours alone add about 0.6 MW to XGBoost's validation RMSE (3.42 with them, 2.82
without). The test set contains no such hours: no model misses any test hour by more than 25 MW
(Section 6.2).

Two lessons follow. First, *cross-validation was the better guide*. Five folds of about 1,340 hours
average out unusual hours that a single split of 1,435 cannot, and CV landed within 0.18 MW of
every test score, while validation was off by up to 0.5 MW. Second, the test scores show *no sign
of optimism from model selection*. Choosing settings by CV can make CV scores flattering; here the
test scores are, if anything, lower. The final numbers are not the product of tuning to a lucky
split.

= Behaviour outside the data

Accuracy on held-out hours says how a model does where the data are. Two further questions matter
for anyone using its predictions: what it does *beyond* the conditions it was trained on, and what
it cannot predict at all.

== Extrapolation

To see the models' shapes, each input was swept across the whole range the served API accepts,
with the other three held at their training medians (@fig-extrap). The three families behave in
three different ways once an input leaves its training range (E23):

- *Trees are exactly flat.* Every split in every tree uses a value seen in training, so beyond the
  last split each tree lands in the same leaf. XGBoost's prediction is identical at every point past
  all eight edges (four inputs, two sides each).
- *The linear model keeps its slope.* Its prediction reaches 531 MW at −18 °C and 378 MW at 58 °C,
  far outside the 420–496 MW the plant produced in training.
- *The tanh networks bend towards flat.* Each tanh unit saturates as its input grows, so the
  network tends slowly to a constant: over the 92 °C below the training range of AT, the network
  average changes by 4.8 MW, against 184 MW for the linear model.

#figure(
  image("figures/extrapolation.png", width: 100%),
  caption: [Each input swept beyond its training range (grey band), the others at their training
  medians. Outside the band, XGBoost is exactly flat, the linear model keeps its slope and the
  network average bends towards flat. Note the different y-axis scales.],
) <fig-extrap>

So the models disagree most where they know least. Just past the hottest hour in training
(37.11 °C), XGBoost holds at 444 MW, the network average drifts to 435 MW and the linear model falls
below 420 MW; at 45 °C with 15% humidity (other inputs mid-range) the three span 413 to 440 MW, against about 4 MW in the
middle of the data. Nothing in the data says which is right. The served API therefore does not
choose: every prediction carries a flag listing any input outside the training range, with that
range. About 2 in 1,435 hours from the same distribution should be flagged by chance; 3 validation
hours and 1 test hour were.

The flag has two blind spots. It checks each input on its own, so it cannot see a *combination*
that never occurred, such as a hot hour with a very low exhaust-vacuum reading (AT and V are correlated at
$+0.84$). And XGBoost already goes flat *inside* the range where training data are sparse, below
about 4 °C and 34% humidity. A joint check, such as the distance to the nearest training hours,
would address both; it was not built.

== The hours no model can predict

Three validation hours stood out in every phase (@tab-cold). They were cool (6–7 °C) with an
ordinary vacuum, conditions under which the plant normally delivers about 480 MW, yet their actual
output was 436–449 MW. Every model, from the linear model to XGBoost, missed each of them by
31–49 MW, and the models agreed with each other on these hours to within a few MW. The error is
therefore not a modelling failure but information the four inputs do not contain; one plausible
explanation is that the plant was not at full load, which the dataset's description rules out in
principle but cannot guarantee hour by hour.

#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 6pt, y: 3.5pt),
    table.hline(),
    table.header([*Hour (row)*], [*AT (°C)*], [*V (cm Hg)*], [*AP (mbar)*], [*RH (%)*],
                 [*Actual PE*], [*Linear model's miss*]),
    table.hline(stroke: 0.5pt),
    [7664], [7.14], [41.22], [1016.60], [97.09], [435.58], [−43.11],
    [3383], [6.22], [39.85], [1012.05], [86.88], [443.73], [−38.52],
    [7398], [7.06], [41.74], [1021.95], [90.38], [448.97], [−31.09],
    table.hline(),
  ),
  caption: [The three validation hours that every model missed (actual minus predicted, MW;
  E03 residual analysis). The tree ensembles and networks missed them by up to 49 MW.],
) <tab-cold>

Because every family missed these hours, the Phase 6 notes predicted that the test set would hold
similar ones: *every model would miss at least one test hour by more than 25 MW* (U4). It was
*refuted*. No model misses any test hour by more than 24.65 MW (XGBoost's worst), and only the mean
baseline exceeds 25 MW. The "error floor" was a property of three hours in the validation sample,
not a law of the models. It is also why every model scored better on test than on validation
(Section 5.2). The lesson is about evidence: a pattern carried by 3 hours out of 1,435 says little
about the next 1,435.

= From models to a served system

A model is useful only if the numbers people see are the numbers that were evaluated. The chosen
models were therefore served through a web API and a dashboard, and every hand-over between
stages was checked (@fig-arch).

#let stage(title, body) = box(
  width: 100%, inset: 6pt, radius: 4pt, stroke: 0.6pt + luma(140), fill: luma(250),
  [#text(weight: "bold", size: 8.5pt)[#title] \ #text(size: 7.5pt)[#body]],
)
#let arrow = align(center + horizon, text(size: 12pt, fill: luma(110))[→])
#let check(body) = text(size: 7pt, fill: luma(70))[#body]

#figure({
  set par(justify: false)                   // diagram text: ragged, never stretched or hyphenated
  set text(hyphenate: false)
  grid(
    columns: (1fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1fr),
    row-gutter: 5pt,
    align: (top, horizon, top, horizon, top, horizon, top, horizon, top),
    stage[Training data][6,698 rows; the only data the models see],
    arrow,
    stage[Training script][linear, XGBoost, 5 networks; fixed seeds],
    arrow,
    stage[Model files][three files + metadata: training range, scores, data hash],
    arrow,
    stage[API (FastAPI)][validation, out-of-range flag, single and batch predictions, leaderboard],
    arrow,
    stage[Dashboard (React)][prediction panel, sweep chart, leaderboard],
    check[Test set read once, by a separate script],
    [],
    check[Retraining gives byte-identical files],
    [],
    check[Reloaded predictions equal training-time ones (S1)],
    [],
    check[Never opens a data file (S6); 112 tests],
    [],
    check[Types generated from the API's schema (T4); no data inside (T6)],
  )},
  caption: [The served system. Each stage hands numbers to the next; the line beneath each stage
  is the check that its numbers are unchanged.],
) <fig-arch>

== The model files and the API

The three served models (the linear model, XGBoost and the five-network average) are written to
disk with everything needed to use them: the networks' scaling statistics sit in the same file as
their weights, so they cannot be applied with the wrong ones. Reloaded by separate serving code,
XGBoost and the networks reproduce the training-time predictions bit for bit, and the linear
model to $10^(-13)$ MW, a difference traced to the order of floating-point additions, not to
saving (E21). Retraining from scratch gives byte-identical files.

The API (FastAPI) accepts the four inputs as strict JSON numbers within loose physical limits
(for example, temperature between −90 and 60 °C), rejects anything else with a message naming the
field, and returns each prediction with its out-of-range flag. Its first version failed its own
prediction (S5): of 22 test requests, most of them deliberately invalid, 3 crashed the server and
1 returned a
*successful* response containing `null`. Two of the crashes came from the error message itself,
which echoed a NaN input that JSON cannot represent; the third, and the `null`, came from an
extreme but finite input that overflowed XGBoost's 32-bit arithmetic and the linear model. After
two fixes, none of 28 test requests crashes it, and every invalid one gets a clear rejection
(E22). Speed is not a constraint: a single request takes 1–2 ms and a batch of all 1,435
validation hours about 15 ms at most, mostly in HTTP and JSON
rather than the models (E24).

Three independent checks show the API never reads the test set (S6): its code names no data
file; a Python audit hook sees no file under `data/` opened while it serves every endpoint; and a
copy of the service in a folder with no data at all serves identical predictions (E25).

== The dashboard

The dashboard is a React and TypeScript application that shows the API's status, a prediction
panel with all three models side by side, a live version of @fig-extrap, and the full leaderboard
of Section 5. It holds no data of its own: the production build contains none of the data values,
and with the API stopped the page shows no numbers at all (T6, E31). Its types are generated from
the API's published schema, so renaming a field in the API breaks the dashboard's build at the
exact line that uses it, rather than failing silently in a browser (T4, E29). The 2,400 values in
a set of sweeps were compared, as raw 64-bit floats, with the serving code: all identical (T2,
E30).

Testing in a real browser found bugs that unit tests had not: a stale error message left on screen
after the input had been fixed, and a sweep whose last point, computed as
$"lo" + ("hi" - "lo") dot 199 \/ 199$ with $"hi" = 100.2$, came out as $100.20000000000002$, just
above the API's humidity limit, so every humidity sweep was rejected (E28, E30).

== Keeping one source of truth

Wherever two copies of the same numbers exist, a test compares them: the served leaderboard with
the table in the research notes, the published input limits with the ones the API enforces, the
committed API schema with the running application, and the dashboard's code with the data it
must not contain. Three of these were shown to fail when a single value was changed on purpose;
the fourth tests each limit at its edge and $10^(-9)$ either side of it. The project's 112
automated tests run in about 5 seconds.

= The prediction record

At the end of every phase, the expected results of the next were written down with their
reasoning and committed before any of its code existed; each was later judged against the
evidence. @tab-verdicts counts the 39 verdicts, and Appendix A lists every prediction with its
result.

#figure(
  table(
    columns: (auto, auto),
    align: (left, right),
    stroke: none,
    inset: (x: 8pt, y: 3.5pt),
    table.hline(),
    table.header([*Verdict*], [*Predictions*]),
    table.hline(stroke: 0.5pt),
    [Confirmed], [#prediction-counts.at("Confirmed")],
    [Confirmed, with a stated qualification], [#prediction-counts.at("Confirmed, qualified")],
    [Partly refuted (half wrong, or wrong as first built)], [#prediction-counts.at("Partly refuted")],
    [Refuted], [#prediction-counts.at("Refuted")],
    [Not tested], [#prediction-counts.at("Not tested")],
    table.hline(),
  ),
  caption: [The 39 predictions (P1–P7, Q1–Q7, R1–R7, S1–S6, T1–T6, U1–U6) by verdict, counted
  from the project's research notes by a script.],
) <tab-verdicts>

Most confirmations were expected: once the data had been explored, many outcomes followed from
basic properties of the models. Their value is that they were stated in advance, with a number
attached, so they could have failed. The *qualified* confirmations record where a prediction was
right in direction but not in detail: the coefficient instability that P6 predicted was real but
practically small (±2%), and S2 expected the networks to extrapolate like the linear model, when
in fact they bend towards flat. P1, the mean baseline's RMSE, was written before any model existed
and could only be closed at the very end, on the test set (U1: 16.938 MW).

The misses taught the most:

- *Q7 (refuted):* polynomial degrees 3 to 6 differed on validation by under 0.1 MW, which looked
  like noise. Paired cross-validation showed degree 5 beating degree 3 on all five folds, by
  4.7 standard errors. A single split has no error bar; paired folds do.
- *R3 (partly refuted):* a far more flexible model was expected to beat the kernel methods. One
  network only tied them; it is still a smooth function and landed with the other smooth models.
  Averaging five networks did beat them.
- *S5 (wrong as first built):* the API's validation was expected never to crash. Its first
  version did, through its own error messages and through numeric overflow (Section 7.1). The
  prediction was right about the goal and wrong about the code, until the code was fixed.
- *U4 (refuted):* every model was expected to miss some test hour by over 25 MW, because every
  model had missed three validation hours by 31–49 MW. None did; the "floor" was a property of
  three hours (Section 6.2).

One prediction, R2 (that a network trained on unscaled inputs would stall), was never run; the
Phase 2 study of gradient descent had already shown the mechanism, so it was left open rather than
claimed.

= Limitations and future work

*What the data can support.* The hours carry no timestamps and were shuffled, so the results say
how well the models interpolate between conditions the plant has seen, not how well they would
forecast future hours; seasonal drift and equipment ageing are invisible here. The data come from
one plant at full load and contain only four inputs. The three hours that every model missed by
31–49 MW (Section 6.2) suggest that some operating state is not recorded at all.

*How much the numbers can be trusted.* The final scores come from one split and 1,435 test hours:
XGBoost's 95% interval spans about ±0.2 MW. Six test hours have an exact duplicate in the training
set (0.42%), a small leakage that was reported rather than removed. The search over model settings
was finite: networks used only $tanh$ units and five seeds, the network learning rate was chosen on
one fold, and SVR's best kernel width sat at the edge of its grid. One prediction (R2) was not
tested.

*What the system does not do.* Predictions are single numbers, without intervals. The
out-of-range flag checks each input separately and misses unusual combinations. The service has
no authentication, rate limiting or monitoring, and the dashboard's browser checks were scripted
by hand rather than run as automated tests.

*Next steps.* The most useful extensions would be (1) prediction intervals, for example by
conformal prediction or quantile boosting, so that each prediction states its own uncertainty;
(2) a joint out-of-distribution check, such as the distance to the nearest training hours;
(3) a time-ordered evaluation, if timestamped data become available; (4) plant records for the
three unexplained hours; and (5) automated browser tests (for example with Playwright).

= Reproducibility

Every number in this report is produced by code in the project repository, and every experiment
is logged with its setup and output (E01–E32 in `docs/experiment_log.md`).

*Environment.* Python 3.12.16 with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, XGBoost 3.4.1,
PyTorch 2.15.0, FastAPI 0.166.0 and pytest 9.2.0 (all pinned in `requirements.txt`); Node 24.10 with
React 19.3.1, TypeScript 7.0.2 and Vite 8.4.2 (pinned in `frontend/package-lock.json`); Typst 0.15.1
for this report.

*Data.* The split is produced by `scripts/split_data.py` (seed 42). SHA-256 fingerprints:
#block(inset: (left: 1em), above: 0.6em, below: 0.6em, text(size: 8.5pt)[
  training file #h(0.6em) #raw("7d0fdbc0307bff2ac5960481de7126f58e01a76c61042403378d5f54dd7167c6") \
  test file #h(2.05em) #raw("3bf1f1d6d34342b039a984a9eb0530735ce138144666ee8dd77d19de59cd16b1")
])

*Rebuilding.* `scripts/train_final_models.py` rebuilds the served models (byte-identical files);
`python -m pytest` runs the 112 tests; `scripts/final_evaluation.py --set val` repeats the dry run.
The test evaluation itself refuses to run a second time; its results are in
`reports/final_test_results.json`. This document is built by `report/make_figures.py`,
`report/make_tables.py` and Typst, from the commit shown on its first page.

#{
  set text(size: 9pt)
  bibliography("references.bib", title: "References", style: "ieee")
}

#pagebreak(weak: true)
#heading(numbering: none)[Appendix A. Every prediction and its verdict]
#text(size: 9pt)[Predictions are listed in the order they were made, by phase (P: Phase 2,
Q: Phase 3, R: Phase 4, S: Phase 5, T: Phase 6, U: Phase 7). Results are quoted from the research
notes; the experiment log has the full evidence. P1 was judged on validation in Phase 2 and closed
on the test set by U1.]
#v(4pt)
#{
  set text(size: 7.8pt)
  set par(justify: false)
  prediction-table
}
