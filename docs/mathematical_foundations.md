# Mathematical Foundations — ThermoPredict AI

The derivation behind each model, written before the model is implemented.

---

## 1. Linear regression and least squares (Step 2.1)

### 1.1 The model for one hour

For one observation $i$ with four inputs:

$$
\widehat{PE}_i = b + w_1\,AT_i + w_2\,V_i + w_3\,AP_i + w_4\,RH_i
$$

- $w_1 \dots w_4$ are **weights**: how many MW PE changes when that input rises by one unit *while the other three stay fixed*.
- $b$ is the **bias** (intercept): the prediction when every input is 0. It isn't physically meaningful here (0 mbar of pressure is impossible), but it's needed so the line can sit at the right height.

### 1.2 All hours at once: matrix form

Writing out 9,568 equations one by one is impractical. Stack them instead.

**The bias trick:** add a column of 1s to the inputs, so $b$ becomes just another weight.

$$
\underbrace{\begin{bmatrix} \hat y_1 \\ \hat y_2 \\ \vdots \\ \hat y_n \end{bmatrix}}_{\hat{\mathbf y}\ (n\times 1)}
=
\underbrace{\begin{bmatrix}
1 & AT_1 & V_1 & AP_1 & RH_1 \\
1 & AT_2 & V_2 & AP_2 & RH_2 \\
\vdots & \vdots & \vdots & \vdots & \vdots \\
1 & AT_n & V_n & AP_n & RH_n
\end{bmatrix}}_{X\ (n\times 5)}
\underbrace{\begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix}}_{\boldsymbol\theta\ (5\times 1)}
$$

$$
\boxed{\hat{\mathbf y} = X\boldsymbol\theta}
$$

This is the same `X @ W + b` from `Practice/matrix_practice.py`. The column of 1s simply moves `b` inside the matrix product. Shapes: $(n \times 5)(5 \times 1) = (n \times 1)$.

### 1.3 What "best" means: the loss function

The **residual** for hour $i$ is $e_i = y_i - \hat y_i$, the actual minus the predicted value. We choose $\boldsymbol\theta$ to minimise the **mean squared error**:

$$
J(\boldsymbol\theta) = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat y_i)^2 = \frac{1}{n}\,(\mathbf y - X\boldsymbol\theta)^\top(\mathbf y - X\boldsymbol\theta)
$$

Why square the errors instead of, say, taking absolute values?
1. **Signs don't cancel.** An error of +5 MW and one of −5 MW both count as bad.
2. **Large errors count more.** A 10 MW error costs 4× as much as a 5 MW error, not 2×.
3. **It's smooth**, so it can be differentiated everywhere. That gives a closed-form solution, plus the gradient that gradient descent uses.
4. **Statistical link:** if the errors are normally distributed, minimising MSE is the same as maximum-likelihood estimation.

Downside: the squaring makes it sensitive to outliers. The Phase 0 data had no extreme outliers.

### 1.4 Expanding the loss

Write $\mathbf r = \mathbf y - X\boldsymbol\theta$. Then $nJ = \mathbf r^\top \mathbf r$:

$$
nJ = (\mathbf y - X\boldsymbol\theta)^\top(\mathbf y - X\boldsymbol\theta)
= \mathbf y^\top\mathbf y - \mathbf y^\top X\boldsymbol\theta - \boldsymbol\theta^\top X^\top \mathbf y + \boldsymbol\theta^\top X^\top X\boldsymbol\theta
$$

$\mathbf y^\top X\boldsymbol\theta$ is a single number (1×1), so it equals its own transpose $\boldsymbol\theta^\top X^\top\mathbf y$. The two middle terms combine:

$$
nJ = \mathbf y^\top\mathbf y \;-\; 2\,\boldsymbol\theta^\top X^\top\mathbf y \;+\; \boldsymbol\theta^\top (X^\top X)\,\boldsymbol\theta
$$

This is a **quadratic in $\boldsymbol\theta$**, the matrix version of $a - 2\theta c + \theta^2 d$.

### 1.5 Taking the gradient

Two matrix-calculus rules (the vector versions of $\frac{d}{d\theta}(c\theta) = c$ and $\frac{d}{d\theta}(d\theta^2) = 2d\theta$):

$$
\nabla_{\boldsymbol\theta}\left(\boldsymbol\theta^\top \mathbf a\right) = \mathbf a
\qquad\qquad
\nabla_{\boldsymbol\theta}\left(\boldsymbol\theta^\top A\,\boldsymbol\theta\right) = 2A\boldsymbol\theta \quad (A \text{ symmetric})
$$

$X^\top X$ is symmetric, because $(X^\top X)^\top = X^\top X$. Applying both rules:

$$
\boxed{\nabla_{\boldsymbol\theta} J = \frac{2}{n}\left(X^\top X\boldsymbol\theta - X^\top\mathbf y\right) = -\frac{2}{n}X^\top(\mathbf y - X\boldsymbol\theta)}
$$

**Keep this equation.** Gradient descent (Step 2.x) is built entirely on it.

### 1.6 Setting the gradient to zero: the normal equation

At the minimum the slope is zero in every direction:

$$
X^\top X\,\boldsymbol\theta = X^\top \mathbf y
\quad\Longrightarrow\quad
\boxed{\boldsymbol\theta^* = (X^\top X)^{-1} X^\top \mathbf y}
$$

Shapes: $X^\top X$ is $5\times5$, whether $n$ is 3 or 9,568. The whole dataset reduces to a small $5\times5$ system.

### 1.7 Why this is a minimum, and the only one

The second derivative (Hessian) is $\frac{2}{n}X^\top X$. For any vector $\mathbf v$:

$$
\mathbf v^\top X^\top X\,\mathbf v = (X\mathbf v)^\top(X\mathbf v) = \lVert X\mathbf v\rVert^2 \ \ge\ 0
$$

So $J$ is a **convex bowl**: it has no local minima to get stuck in, only one lowest region. That lowest point is a **single unique point** when $X^\top X$ is invertible, which requires:
- **at least as many rows as parameters** ($n \ge 5$), and
- **no column that is an exact combination of the others.**

> **Connection to your practice file:** `matrix_practice.py` had 3 rows and 5 parameters ($n = 3 < 5$). That system has **infinitely many** weight sets that fit all 3 rows perfectly. The weights you chose were one of them, which is why they reproduced PE exactly.

### 1.8 What the solution means geometrically

Rearranging the normal equation:

$$
X^\top(\mathbf y - X\boldsymbol\theta^*) = X^\top \mathbf r = \mathbf 0
$$

At the optimum, the **residuals are orthogonal to every column of $X$**:
- **Against the column of 1s:** $\sum_i r_i = 0$. The residuals average out to exactly zero, so the model is unbiased on the training data.
- **Against each feature column:** the residuals have zero correlation with AT, V, AP and RH. Any straight-line pattern the inputs could still explain has already been used.

Both can be checked numerically after fitting (Step 2.x).

### 1.9 Connection to Phase 1: multicollinearity

If two columns of $X$ are nearly parallel (AT and V, r = +0.84), then $X^\top X$ is **close to singular**. That has three effects:
- $(X^\top X)^{-1}$ contains large numbers.
- Small changes in the data cause large changes in $w_{AT}$ and $w_V$. That's **prediction P6**.
- Predictions $\hat{\mathbf y}$ can still be accurate, because the errors in the two coefficients roughly cancel.

**Ridge regression** (Phase 2, later) fixes this by adding $\lambda I$:
$\boldsymbol\theta^*_{\text{ridge}} = (X^\top X + \lambda I)^{-1}X^\top\mathbf y$, which is always invertible for $\lambda > 0$.

### 1.10 Implementation notes for Step 2.x

- **Never compute the inverse explicitly** with `np.linalg.inv`. Solve the system $X^\top X\boldsymbol\theta = X^\top\mathbf y$ with `np.linalg.solve` (or `np.linalg.lstsq`). It's faster and more numerically accurate, and the gap matters when $X^\top X$ is close to singular.
- **Fit on the training set only.** $X$ and $\mathbf y$ in every formula above mean training data.

### 1.11 Worked example by hand

Data: 3 points, 1 feature.

| $x$ | $y$ |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 5 |

$$
X = \begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\quad
X^\top X = \begin{bmatrix}3&6\\6&14\end{bmatrix},\quad
X^\top\mathbf y = \begin{bmatrix}11\\25\end{bmatrix}
$$

$\det(X^\top X) = 3\cdot14 - 6\cdot6 = 6$, so

$$
(X^\top X)^{-1} = \frac{1}{6}\begin{bmatrix}14&-6\\-6&3\end{bmatrix},\qquad
\boldsymbol\theta^* = \frac{1}{6}\begin{bmatrix}14\cdot11 - 6\cdot25\\ -6\cdot11 + 3\cdot25\end{bmatrix}
= \frac{1}{6}\begin{bmatrix}4\\9\end{bmatrix}
= \begin{bmatrix}0.667\\1.5\end{bmatrix}
$$

So $\hat y = 0.667 + 1.5x$. The predictions are 2.167, 3.667 and 5.167, so the residuals are −0.167, +0.333 and −0.167.

Checks:
- **Residuals sum to zero:** −0.167 + 0.333 − 0.167 = 0 ✓ (orthogonal to the column of 1s)
- **Residuals orthogonal to $x$:** 1(−0.167) + 2(0.333) + 3(−0.167) = 0 ✓
- **Matches the one-input formula from Step 1.4:** slope = cov/var = 3/2 = 1.5 ✓

The one-input formula `cov(x, y) / var(x)` used in Phase 1 is this normal equation specialised to a single feature.

---

## 2. Gradient descent (Step 2.5)

### 2.1 Why use an iterative method when a formula exists?

The normal equation needs $X^\top X$ to be solvable in one step. That works here, with only 5 parameters. It **doesn't** work for:
- models with no closed-form solution: Lasso, logistic regression, and **every neural network** (Phase 4);
- problems with millions of parameters, where forming and solving $X^\top X$ is too expensive.

Gradient descent works for all of them. Linear regression is the ideal place to learn it, because we already know the exact answer to check against.

### 2.2 The idea

The gradient $\nabla J$ points in the direction where the loss rises fastest. Step the opposite way and repeat:

$$
\boxed{\boldsymbol\theta^{(k+1)} = \boldsymbol\theta^{(k)} - \alpha\,\nabla J(\boldsymbol\theta^{(k)})}
\qquad\text{with}\qquad
\nabla J = -\frac{2}{n}X^\top(\mathbf y - X\boldsymbol\theta)
$$

- $\alpha$ is the **learning rate** (step size).
- The gradient is exactly the one derived in §1.5.
- Because $J$ is a convex bowl (§1.7), every downhill path leads to the same minimum, **if** the step size is right.

### 2.3 How large can the step be?

For this quadratic loss, the curvature is the Hessian $H = \frac{2}{n}X^\top X$, which is the same in every position. Let $\lambda_{\max}$ and $\lambda_{\min}$ be its largest and smallest eigenvalues (the steepest and flattest curvature of the bowl).

- **Stability:** gradient descent converges only if $\alpha < 2/\lambda_{\max}$. A larger step overshoots across the steep direction, a little further each time, and **diverges**.
- **Speed:** the flattest direction shrinks by a factor of about $(1 - \alpha\lambda_{\min})$ per step. With the largest safe $\alpha \approx 1/\lambda_{\max}$, the number of steps needed grows with the **condition number**

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}
$$

  A round bowl ($\kappa \approx 1$) converges in a few steps. A long, narrow valley ($\kappa$ huge) needs a vast number of steps: the step size is limited by the steep walls, while progress along the floor is tiny.

### 2.4 Why the raw features give a terrible bowl

The diagonal of $\frac{1}{n}X^\top X$ contains the **mean square** of each column. For AP that's about $1013^2 \approx 10^6$; for the bias column it's 1. The bowl is about a million times steeper in the AP direction than in others. Also, AP's values sit far from zero (around 1013 but varying by only ±6), so the AP column and the bias column are almost parallel. That makes $\lambda_{\min}$ tiny. The result is an astronomically large $\kappa$.

### 2.5 The fix: standardisation

Rescale each input to mean 0 and standard deviation 1:

$$
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}
$$

- $\mu_j$ and $\sigma_j$ come from the **training set only**, and the same values are applied to the validation and test sets. Otherwise information from those sets leaks into training.
- With every column centred and equally scaled, $\frac{1}{n}Z^\top Z$ (plus the bias) is close to the **correlation matrix**. Its condition number depends only on how correlated the inputs are (AT–V r = 0.84), not on their units.

### 2.6 Converting back to original units

Gradient descent on standardised inputs learns $\widehat{PE} = \beta_0 + \sum_j \beta_j z_j$. Substituting $z_j = (x_j - \mu_j)/\sigma_j$:

$$
\widehat{PE} = \underbrace{\Big(\beta_0 - \sum_j \beta_j \frac{\mu_j}{\sigma_j}\Big)}_{b}
+ \sum_j \underbrace{\frac{\beta_j}{\sigma_j}}_{w_j} x_j
$$

So $w_j = \beta_j/\sigma_j$ and $b = \beta_0 - \sum_j \beta_j\mu_j/\sigma_j$. These must match the normal-equation solution (E03). That's the correctness check.

**Bonus:** $\beta_j$ is directly the **effect of a one-standard-deviation change** in input $j$, which is the comparison made by hand in E03.

### 2.7 When to stop

Stop when the gradient is almost zero ($\lVert\nabla J\rVert < 10^{-8}$) or when a maximum number of iterations is reached. Record the loss at every iteration to get the **loss curve**, the main diagnostic for any iterative training, including neural networks in Phase 4.

---

## 3. Polynomial regression (Step 2.6)

### 3.1 A curve from a "linear" model

The residuals in Step 2.4 showed that the AT–PE relationship bends. A straight line can't bend, but a parabola can:

$$
\widehat{PE} = b + w_1 AT + w_2 AT^2 + \dots
$$

Treat $AT^2$ as **just another column** of $X$. The model stays **linear in the parameters $\boldsymbol\theta$**. It's only non-linear in the inputs. So everything from §1 and §2 still applies unchanged: the loss is still a convex bowl, the normal equation still gives the exact minimum, and gradient descent still works.

> "Linear regression" means linear in θ, not linear in x.

### 3.2 Polynomial features of degree d

Degree 2 on four inputs adds every square and every pairwise product:

$$
\underbrace{AT,\ V,\ AP,\ RH}_{\text{degree 1}},\quad
\underbrace{AT^2,\ V^2,\ AP^2,\ RH^2}_{\text{squares}},\quad
\underbrace{AT\!\cdot\!V,\ AT\!\cdot\!AP,\ AT\!\cdot\!RH,\ V\!\cdot\!AP,\ V\!\cdot\!RH,\ AP\!\cdot\!RH}_{\text{interactions}}
$$

- **Squares** let the effect of one input bend.
- **Interactions** let the effect of one input **depend on another**. For example, the AT·V term lets the effect of condenser vacuum change with ambient temperature. In Step 1.4 the RH slopes inside the temperature bands were roughly, but not exactly, parallel; an AT·RH term can capture that difference.

The number of features (excluding the bias) for $p$ inputs at degree $d$ is $\binom{p+d}{d} - 1$:

| Degree | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Features (p = 4) | 4 | 14 | 34 | 69 | 125 | 209 |

### 3.3 Standardise before raising to powers

- **Scale:** $AP^2 \approx 10^6$ and $AP^4 \approx 10^{12}$. Without scaling, the condition number from §2.4 becomes astronomically large.
- **Collinearity:** for raw AP (always about 1013), $AP$ and $AP^2$ are almost perfectly correlated. A parabola that far from zero is nearly straight over the narrow data range. After centring ($z = (x-\mu)/\sigma$), $z$ and $z^2$ are much less correlated, because $z$ takes both signs while $z^2$ is always positive.

So: standardise the 4 inputs (using training statistics), **then** build the powers and products.

### 3.4 The bias–variance trade-off

Adding features always reduces the **training** error, or at least never increases it: the larger model contains the smaller one as a special case (set the extra weights to 0). The **validation** error is different:

- **Too simple (high bias):** the model can't represent the true shape. Training and validation errors are both high (the straight line's U-shaped residuals).
- **Too flexible (high variance):** the model fits noise specific to the training sample. Training error keeps falling while validation error stops improving or rises. This is **overfitting**.

The degree is a **hyperparameter**: it's chosen by comparing **validation** error, never training error, and never test error.

### 3.5 Solving high-degree systems

At high degree, the columns of $X$ become strongly correlated (e.g. $z$, $z^3$ and $z^5$ look alike), so $X^\top X$ approaches singular. Forming $X^\top X$ **squares** the condition number of $X$. `np.linalg.lstsq` works directly on $X$ using the singular value decomposition, so it avoids that squaring and is the safer choice for this sweep. For well-conditioned problems it gives the same answer as `np.linalg.solve` on the normal equation.

---

## 4. Ridge regression: L2 regularisation (Step 2.7)

### 4.1 The problem it solves

Two problems have shown up so far:
1. **Collinearity (§1.9):** AT and V are strongly correlated, so $X^\top X$ is close to singular and their individual weights are unstable (prediction P6).
2. **Overfitting (§3.4):** high-degree polynomials have many weights, and least squares uses all of them to chase training noise.

Both come from weights that are **free to become large**. Ridge adds a cost for large weights.

### 4.2 The penalised loss

$$
J_{\text{ridge}}(\boldsymbol\theta) = \frac{1}{n}\lVert\mathbf y - X\boldsymbol\theta\rVert^2 \;+\; \lambda\sum_{j=1}^{p} w_j^2
$$

- $\lambda \ge 0$ sets the strength of the penalty. $\lambda = 0$ is ordinary least squares; $\lambda \to \infty$ forces every weight to 0, leaving only the mean.
- **The bias $b$ is not penalised.** Shrinking it would only pull every prediction toward 0 MW, which makes no sense.
- **The inputs must be standardised.** The penalty treats every weight equally, but a weight's size depends on its input's units (a weight per mbar vs a weight per °C). For polynomial models, the expanded features are standardised as well, using training statistics.

### 4.3 Closed-form solution

Let $D = \operatorname{diag}(0, 1, 1, \dots, 1)$, which penalises every parameter except the bias. Then $J = \frac{1}{n}\lVert\mathbf y - X\boldsymbol\theta\rVert^2 + \lambda\,\boldsymbol\theta^\top D\boldsymbol\theta$. Setting the gradient to zero:

$$
-\frac{2}{n}X^\top(\mathbf y - X\boldsymbol\theta) + 2\lambda D\boldsymbol\theta = 0
\quad\Longrightarrow\quad
\boxed{\boldsymbol\theta^*_{\text{ridge}} = \left(X^\top X + n\lambda D\right)^{-1}X^\top\mathbf y}
$$

It's the normal equation with $n\lambda$ added to the diagonal (except the bias entry). For $\lambda > 0$ this matrix is **always invertible** (its eigenvalues are pushed up by $n\lambda$), however collinear the columns are.

### 4.4 What the penalty actually does

Work in the eigen-directions of $\frac{1}{n}Z^\top Z$ (centred, standardised inputs), with eigenvalues $d_k$. Least squares estimates the weight along direction $k$; Ridge multiplies that estimate by

$$
\frac{d_k}{d_k + \lambda}
$$

- **Directions with plenty of variation** ($d_k \gg \lambda$) are barely changed.
- **Directions with little variation** ($d_k \ll \lambda$) are shrunk strongly toward 0.

The small-$d_k$ directions are exactly the poorly determined ones: for AT and V, the direction "AT up, V down", where the data contains little independent variation. That's where least squares weights are noisiest, and that's where Ridge acts.

### 4.5 The trade: a little bias for less variance

Ridge estimates are **biased** (systematically shrunk toward 0) but have **lower variance** (they change less from one sample to the next). Expected prediction error = bias² + variance + noise. If the reduction in variance exceeds the added bias², validation error falls.

$\lambda$ is a hyperparameter, chosen on the **validation** set.

### 4.6 Measuring coefficient stability: the bootstrap

The textbook standard errors for regression weights assume normally distributed residuals, which Step 2.4 showed isn't true here. The **bootstrap** needs no such assumption:

1. Draw $n$ rows **with replacement** from the training set (some rows appear twice, others not at all).
2. Fit the model and record its weights.
3. Repeat $B$ times (here $B = 1000$).

The spread (standard deviation) of each weight across the $B$ fits estimates its sampling uncertainty.

On standardised inputs, the weights are all in the same units (MW per 1 std), so their spreads can be compared directly. Theory predicts the spread of $\beta_j$ scales with $\sqrt{\text{VIF}_j}$, where the **variance inflation factor**

$$
\text{VIF}_j = \frac{1}{1 - R_j^2}
$$

and $R_j^2$ is the R² from regressing input $j$ on the other inputs. VIF = 1 means input $j$ is uncorrelated with the others. VIF = 5 means its weight's variance is 5× larger than it would be with no collinearity.

---

## 5. Lasso regression: L1 regularisation (Step 2.8)

### 5.1 The penalised loss

$$
J_{\text{lasso}}(\boldsymbol\theta) = \frac{1}{2n}\lVert\mathbf y - X\boldsymbol\theta\rVert^2 \;+\; \lambda\sum_{j=1}^{p}\lvert w_j\rvert
$$

- It's the same idea as Ridge, but the penalty uses **absolute values** instead of squares.
- The factor $\tfrac{1}{2n}$ (instead of $\tfrac{1}{n}$) is the usual convention for Lasso and makes the update formula below cleaner. So λ values here are **not** on the same scale as Ridge's λ.
- As before, the bias is not penalised and the inputs are standardised.

### 5.2 Why L1 gives exact zeros

- **Ridge:** the penalty $w^2$ has slope $2w$, which becomes negligible as $w \to 0$. The pull toward zero fades just before reaching it, so Ridge shrinks weights but almost never makes them exactly 0.
- **Lasso:** the penalty $\lvert w\rvert$ has slope $\pm 1$ **however small $w$ is**. The pull toward zero never weakens. If a feature's benefit to the fit is smaller than λ, its weight is driven **exactly to 0**, and that feature is removed from the model.

So Lasso does **feature selection** and shrinkage at the same time.

### 5.3 No closed form: coordinate descent

$\lvert w\rvert$ has a corner at 0 and can't be differentiated there, so there's no normal equation to solve. Instead, minimise **one weight at a time**, holding the others fixed.

Assume the columns are standardised so that $\frac{1}{n}\sum_i z_{ij}^2 = 1$, and $y$ is centred (so $b = \bar y$). For weight $j$, define the **partial residual** (the residual with feature $j$'s own contribution added back):

$$
\rho_j = \frac{1}{n}\,\mathbf z_j^\top\!\left(\mathbf r + \mathbf z_j w_j\right), \qquad \mathbf r = \mathbf y - \bar y - Z\mathbf w
$$

Minimising over $w_j$ alone gives the **soft-thresholding** rule:

$$
\boxed{w_j \leftarrow S(\rho_j, \lambda) = \operatorname{sign}(\rho_j)\,\max\!\left(\lvert\rho_j\rvert - \lambda,\ 0\right)}
$$

In words: work out how strongly feature $j$ explains what's still unexplained ($\rho_j$). If that's weaker than λ, set its weight to 0. Otherwise, keep it but reduce it by λ.

**Algorithm**
1. Start with $\mathbf w = 0$, $\mathbf r = \mathbf y - \bar y$.
2. For each $j$: compute $\rho_j$, set the new $w_j = S(\rho_j,\lambda)$, and update $\mathbf r \leftarrow \mathbf r - \mathbf z_j(w_j^{\text{new}} - w_j^{\text{old}})$.
3. Repeat full sweeps until no weight changes by more than a tolerance.

The objective is convex, so this converges to the global minimum.

### 5.4 The largest useful λ

At $\mathbf w = 0$, $\rho_j = \frac{1}{n}\mathbf z_j^\top(\mathbf y - \bar y)$. Every weight stays at 0 when $\lambda \ge \lambda_{\max} = \max_j \lvert\rho_j\rvert$. With standardised inputs, $\rho_j$ is the covariance of $z_j$ with $y$, so **the first feature to enter as λ decreases is the one most correlated with PE**.

A **path** of λ values is solved from $\lambda_{\max}$ downward, starting each fit from the previous solution ("warm start"), which makes each fit fast.

### 5.5 Checking the answer: optimality (KKT) conditions

At the Lasso minimum, with $\mathbf r$ the final residual:

| Case | Condition |
|---|---|
| $w_j \ne 0$ | $\frac{1}{n}\mathbf z_j^\top\mathbf r = \lambda\,\operatorname{sign}(w_j)$ |
| $w_j = 0$ | $\left\lvert\frac{1}{n}\mathbf z_j^\top\mathbf r\right\rvert \le \lambda$ |

This is the L1 counterpart of the orthogonality check $X^\top\mathbf r = 0$ in §1.8 (which is the λ = 0 case). The largest violation is reported as the correctness check.

### 5.6 Lasso and correlated features

When features are strongly correlated (AT and V; or z, z³ and z⁵ in a polynomial), Lasso tends to **keep one and drop the others**, and which one survives can change with small changes in the data. Ridge instead **shares** the weight among them. So Lasso's selected set is best read as "a sufficient set of features", not "the only features that matter".

---

## 6. k-fold cross-validation (Step 3.1)

### 6.1 The weakness of a single split

Every Phase 2 comparison used the **same 1,435 validation rows**. A validation RMSE is an *estimate* of how the model would do on new data, and it depends on which hours happened to land in that set. Two problems follow:
1. **No error bars:** a difference of 0.05 MW might be real or might be noise in the choice of rows.
2. **Optimism from selection:** choosing the best of many models by validation score slightly favours models that got lucky on those particular rows.

### 6.2 The procedure

Split the **training set** into $k$ equal parts (folds) at random. For each fold $i = 1 \dots k$:
1. Fit the model on the other $k-1$ folds.
2. Score it on fold $i$, which it hasn't seen.

That gives $k$ scores, $s_1 \dots s_k$. Report their mean and spread:

$$
\overline{s} = \frac{1}{k}\sum_i s_i, \qquad
\text{SD} = \sqrt{\frac{1}{k-1}\sum_i (s_i - \overline{s})^2}, \qquad
\text{SE} \approx \frac{\text{SD}}{\sqrt{k}}
$$

Every training row is used for scoring exactly once and for fitting $k-1$ times. Here $k = 5$, so each fit uses about 5,358 rows and each score uses about 1,340. The **validation and test sets are still not touched**.

**Everything learned from data must be re-learned inside each fold,** including the standardisation means and standard deviations. If the scaler is fitted on all the training rows first, the scoring fold has already influenced its own preprocessing. That's a subtle form of leakage.

### 6.3 Comparing two models fairly: paired differences

To compare model A with model B, use the **same folds** for both. Then the fold-to-fold variation (some folds are just harder) affects both equally. Look at the per-fold differences:

$$
\delta_i = s_i^{A} - s_i^{B}, \qquad \overline{\delta} = \frac{1}{k}\sum_i \delta_i, \qquad \text{SE}_\delta = \frac{\text{SD}(\delta)}{\sqrt{k}}
$$

$\text{SD}(\delta)$ is usually much smaller than the SD of either model's scores, because the hard-fold effect cancels. A useful rule of thumb: if $\lvert\overline{\delta}\rvert$ is less than about $2\,\text{SE}_\delta$ (and the sign of $\delta_i$ isn't consistent across folds), the data can't reliably tell the two models apart.

**Caution:** the $k$ folds share training rows, so the $\delta_i$ aren't fully independent, and SE tends to be underestimated. Treat it as a guide, not a formal significance test.

### 6.4 Choosing among close models: the one-standard-error rule

When several models score similarly, choose the **simplest** one whose mean CV score is within one standard error of the best. This favours models that are easier to interpret and less likely to have overfitted the selection process.

---

## 7. Regression trees (Step 3.2)

### 7.1 A different kind of model

Every model so far was a **single formula** applied to every hour: $\hat y = \boldsymbol\theta^\top\mathbf x$, possibly with powers. A regression tree instead **divides the input space into boxes** and predicts a **constant** in each box: the average PE of the training hours that fell in it.

```
                     AT ≤ 18.5 ?
                   /             \
              yes /               \ no
          AT ≤ 12.0 ?           V ≤ 66.2 ?
          /       \             /       \
      479.3 MW  464.4 MW    446.6 MW  435.7 MW      ← leaf = mean PE of its hours
```

(This is the actual depth-2 tree fitted on the training set; the depth-3 version is in `reports/figures/12_tree_depth3.png`.)

To predict for a new hour, answer the questions from the top down and read off the leaf value. The model is a **piecewise-constant** function: a staircase, not a smooth curve.

### 7.2 Choosing a split

At a node holding the set of training rows $S$, consider every feature $j$ and every threshold $t$. The candidate split sends rows with $x_j \le t$ left ($L$) and the rest right ($R$). Each side predicts its own mean, so the squared error after splitting is

$$
\text{SSE}(j, t) = \sum_{i\in L}(y_i - \bar y_L)^2 + \sum_{i\in R}(y_i - \bar y_R)^2
$$

Choose the $(j, t)$ that **minimises** this, which is the same as maximising the **reduction** in SSE compared with not splitting:

$$
\Delta(j,t) = \text{SSE}(S) - \text{SSE}(j,t)
$$

**Efficient search:** sort the rows by $x_j$. Moving the threshold one row to the right moves one row from $R$ to $L$. Using running sums of $y$ and $y^2$:

$$
\text{SSE}(L) = \sum_{L} y^2 - \frac{\left(\sum_{L} y\right)^2}{\lvert L\rvert}
$$

so every threshold for one feature is evaluated in a single pass after sorting. Only thresholds **between two different values** are valid, and the threshold is placed at their midpoint.

### 7.3 Growing the tree

Apply the split search recursively to each child, until a **stopping rule** is met:
- **maximum depth** reached, or
- a node has fewer than `min_samples_leaf` rows on one side, or
- no split reduces the SSE.

The search is **greedy**: each split is the best one at that moment, with no look-ahead. The resulting tree isn't guaranteed to be the globally best tree of that size (finding that is computationally intractable), but greedy trees work well in practice.

### 7.4 Depth controls bias and variance

- **Shallow tree** (few leaves): coarse steps, **high bias**. It can't follow a smooth trend like AT closely.
- **Deep tree** (many leaves): fine steps, eventually one training row per leaf. Training error → 0, but each leaf mean is based on very few rows, so it's dominated by noise: **high variance**.

Depth (or minimum leaf size) is the hyperparameter, chosen by cross-validation.

### 7.5 Properties that differ from linear models

| Property | Linear / polynomial | Tree |
|---|---|---|
| Needs standardised inputs? | Yes (for gradient descent, Ridge and Lasso) | **No.** A split depends only on the *order* of values. |
| Captures interactions? | Only if product terms are added by hand | **Automatically.** A split on V inside an AT branch is an AT × V interaction. |
| Smooth predictions? | Yes | **No.** It's a staircase. |
| Extrapolates beyond the training range? | Continues the trend | **Flat:** returns the edge leaf's value |
| Interpretable? | Through the weights | Through the questions (if shallow) |

### 7.6 Feature importance

For each feature, add up the SSE reduction $\Delta$ from every split that uses it, and divide by the total over all features. That gives the share of the tree's error reduction each feature is responsible for. It's measured on **training** data and tends to favour features with many possible split points. It's a description of the tree, not proof of a physical effect.

---

## 8. Bagging and Random Forests (Step 3.3)

### 8.1 Averaging noisy models

A deep tree has **low bias** (it can follow almost any shape) but **high variance** (Step 3.2: its predictions change a lot with the training sample). Averaging many such trees keeps the low bias and reduces the variance.

Suppose each of $B$ trees has prediction variance $\sigma^2$, and any two trees' predictions have correlation $\rho$. The variance of their average is

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B}\hat f_b(\mathbf x)\right) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2
$$

- The second term **shrinks as $B$ grows**, so more trees always help (or at worst don't hurt). A forest does **not** overfit by adding trees.
- The first term, $\rho\sigma^2$, **doesn't** shrink. If the trees are highly correlated (they all make the same mistakes), averaging helps little. **Reducing $\rho$ is the key.**

### 8.2 Bagging (bootstrap aggregating)

To get different trees from one dataset, train each tree on a **bootstrap sample**: $n$ rows drawn with replacement (the same idea as Step 2.7). Each tree sees a slightly different dataset, so it grows differently. The forest predicts the **average** of the trees.

### 8.3 Random Forest: decorrelating the trees

With plain bagging, every tree is free to split on the strongest feature first. Here that's AT, so all the trees start alike and stay correlated. A **Random Forest** adds one more rule: **at each split, only a random subset of `max_features` features may be considered.** Sometimes AT isn't available, so the tree has to use V, AP or RH. That makes the trees more different from one another (lower $\rho$), at the cost of each tree being slightly worse (higher $\sigma^2$ and bias). With 4 features, `max_features` can be 1, 2, 3 or 4; the value 4 is plain bagging.

### 8.4 Out-of-bag (OOB) error: a free validation estimate

The chance that a particular row is **not** drawn in a bootstrap sample of size $n$ is

$$
\left(1 - \tfrac{1}{n}\right)^n \approx e^{-1} \approx 0.368
$$

So each tree never sees about 37 % of the training rows. For each row, average the predictions of only the trees that didn't train on it. Scoring those predictions gives the **OOB error**, an honest estimate of performance on new data that needs no separate validation set.

### 8.5 Feature importance: two kinds

1. **Impurity-based (mean decrease in SSE):** the §7.6 measure, averaged over all trees. It's computed on **training** data and tends to favour features with many distinct values.
2. **Permutation importance:** take held-out data and **shuffle one feature's column**, breaking its link to PE while leaving the others intact. Then measure how much the error increases. A large increase means the model relies on that feature. It's computed on held-out data, so it reflects what the model actually needs to predict well.

With correlated features (AT and V), both measures can understate a feature, because the model can partly substitute the other.

---

## 9. Gradient boosting and XGBoost (Step 3.4)

### 9.1 A different way to combine trees

| | Random Forest (§8) | Gradient boosting |
|---|---|---|
| Trees | Deep, grown **independently** | **Small** (depth 2–8), grown **one after another** |
| Each tree learns | The whole target, from a bootstrap sample | The **errors left by the trees before it** |
| Combination | Average | Sum, each tree scaled down |
| Mainly reduces | Variance | Bias |

### 9.2 The algorithm (squared-error loss)

1. Start with a constant: $F_0(\mathbf x) = \bar y$.
2. For $m = 1, \dots, M$:
   - compute the **residuals** $r_i = y_i - F_{m-1}(\mathbf x_i)$;
   - fit a small regression tree $h_m$ to the residuals (inputs $\mathbf x_i$, targets $r_i$);
   - update $F_m(\mathbf x) = F_{m-1}(\mathbf x) + \eta\, h_m(\mathbf x)$.
3. The prediction is $F_M(\mathbf x) = \bar y + \eta\sum_{m=1}^{M} h_m(\mathbf x)$.

Each tree corrects what's still wrong. $\eta$ (the **learning rate**, between 0 and 1) means each tree fixes only part of the remaining error.

### 9.3 Why it's called *gradient* boosting

For the loss $L = \frac{1}{2}\sum_i (y_i - F(\mathbf x_i))^2$, the derivative with respect to the prediction for row $i$ is

$$
\frac{\partial L}{\partial F(\mathbf x_i)} = -(y_i - F(\mathbf x_i)) = -r_i
$$

So the residuals are exactly the **negative gradient**, and fitting a tree to them and taking a step of size $\eta$ is **gradient descent**, as in §2. The difference is that each step moves the **predictions** (by adding a function) instead of moving weights $\boldsymbol\theta$. For other loss functions, the same recipe fits trees to the negative gradient of that loss.

### 9.4 Controlling overfitting

Unlike a Random Forest, boosting **does** overfit if it runs too long: later trees start fitting noise in the residuals.

- **Learning rate $\eta$:** smaller steps need more trees but generalise better. This is called shrinkage.
- **Number of trees $M$:** chosen by watching held-out error and stopping once it stops improving (**early stopping**).
- **Tree depth:** depth $d$ allows interactions among up to $d$ features. Depth 1 ("stumps") gives a purely additive model.
- **Row subsampling:** fitting each tree on a random fraction of rows adds randomness that reduces variance (stochastic gradient boosting).

### 9.5 What XGBoost adds

XGBoost is an efficient, regularised implementation of gradient boosting.

**A regularised objective.** For a tree with $T$ leaves and leaf values $w_1 \dots w_T$:

$$
\text{Obj} = \sum_i L\big(y_i, F_{m-1}(\mathbf x_i) + h_m(\mathbf x_i)\big) + \gamma T + \tfrac{1}{2}\lambda\sum_{t=1}^{T} w_t^2
$$

There's a cost per leaf ($\gamma$) and a Ridge-style penalty on leaf values ($\lambda$).

**A second-order (Newton) step.** Expand the loss to second order. Let $g_i$ be the gradient and $h_i$ the second derivative for row $i$, and let $G_t, H_t$ be their sums over the rows in leaf $t$. The best value for each leaf is

$$
w_t^* = -\frac{G_t}{H_t + \lambda}
$$

For squared error, $g_i = F(\mathbf x_i) - y_i$ and $h_i = 1$, so $w_t^* = \dfrac{\sum_{i \in t} r_i}{n_t + \lambda}$: the leaf's **mean residual, shrunk toward zero** by $\lambda$. With $\lambda = 0$ it's plain gradient boosting.

**A split gain that includes the penalty.** A split is made only if

$$
\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma \;>\; 0
$$

For squared error with $\lambda = \gamma = 0$, this is exactly the SSE reduction from §7.2.

**Speed:** XGBoost groups feature values into histogram bins and uses multiple CPU cores. It also supports column subsampling.

---

## 10. Kernel methods: kernel ridge and Support Vector Regression (Step 3.5)

### 10.1 The kernel idea

Polynomial regression (§3) created new features $\phi(\mathbf x)$ (squares, products) and fitted a linear model in that larger space. The feature count grows quickly: 125 terms at degree 5. **Kernels** get the same effect without ever building $\phi(\mathbf x)$.

The key observation: for Ridge regression, the solution can always be written as a weighted sum over the **training rows**,

$$
\hat f(\mathbf x) = \sum_{i=1}^{n} \alpha_i\, \phi(\mathbf x_i)^\top\phi(\mathbf x) = \sum_{i=1}^{n}\alpha_i\, k(\mathbf x_i, \mathbf x)
$$

so only **inner products** $k(\mathbf x_i, \mathbf x) = \phi(\mathbf x_i)^\top\phi(\mathbf x)$ are ever needed. A **kernel** is a function that computes that inner product directly. The most common is the **RBF (Gaussian) kernel**:

$$
k(\mathbf x, \mathbf x') = \exp\!\left(-\gamma\,\lVert\mathbf x - \mathbf x'\rVert^2\right)
$$

- It equals 1 when $\mathbf x = \mathbf x'$ and falls toward 0 as the two points move apart. It measures **similarity**.
- Its implicit feature space is **infinite-dimensional**, so it can represent any smooth function given enough data.
- $\gamma$ sets the **reach** of each training point. A large $\gamma$ means each point influences only its immediate neighbourhood (wiggly fit, high variance); a small $\gamma$ means broad influence (smooth fit, high bias).
- Distances mix all inputs, so the inputs **must be standardised**. Otherwise AP's large numbers would dominate every distance.

### 10.2 Kernel ridge regression (closed form)

Ridge (§4) in the kernel's feature space has the solution

$$
\boxed{\boldsymbol\alpha = (K + \lambda I)^{-1}\mathbf y_c}, \qquad K_{ij} = k(\mathbf x_i, \mathbf x_j)
$$

with $\mathbf y_c = \mathbf y - \bar y$ (centred target), and prediction $\hat f(\mathbf x) = \bar y + \sum_i \alpha_i k(\mathbf x_i, \mathbf x)$.

- It's the normal equation again, but now with an $n \times n$ system (one row and column per training hour) instead of $p \times p$.
- **Cost:** $K$ has $n^2$ entries (6,698² ≈ 45 million numbers), and solving takes about $n^3$ operations. Kernel methods become slow above roughly 10⁴–10⁵ rows.
- (Here λ multiplies $I$ directly, the convention used by scikit-learn's `KernelRidge`; it isn't on the same scale as the λ in §4.)

### 10.3 Support Vector Regression (SVR)

SVR uses the same kernels but a different loss, the **ε-insensitive loss**:

$$
L_\varepsilon(y, \hat y) = \max\!\big(0,\ \lvert y - \hat y\rvert - \varepsilon\big)
$$

Errors smaller than $\varepsilon$ cost **nothing**; beyond that, the cost grows **linearly**, not quadratically. SVR solves

$$
\min_{\mathbf w, b}\ \ \tfrac{1}{2}\lVert\mathbf w\rVert^2 + C\sum_i L_\varepsilon\big(y_i, \mathbf w^\top\phi(\mathbf x_i) + b\big)
$$

- **$C$** trades off fit against flatness: a large $C$ fits the training data more closely. It acts like $1/\lambda$.
- **$\varepsilon$** is the width of the "no-penalty tube" around the prediction, in MW.
- The solution depends **only on the rows on or outside the tube**, the **support vectors**. Rows inside the tube have $\alpha_i = 0$, so the model is sparse in training rows.
- **Linear rather than squared** penalties make SVR much **less sensitive to outliers** than least squares. That's relevant here because of the heavy-tailed cold-weather errors (Step 2.4).
- There's no closed form. The problem is a quadratic programme, solved by specialised algorithms (scikit-learn uses libsvm).

### 10.4 Hyperparameters

| Parameter | Controls | Too small | Too large |
|---|---|---|---|
| $\gamma$ | Reach of each training point | Over-smooth (bias) | Wiggly, memorises (variance) |
| $C$ (SVR) / $1/\lambda$ (kernel ridge) | Fit vs smoothness | Underfits | Overfits, and fitting is slow |
| $\varepsilon$ (SVR) | Tolerance tube width (MW) | Many support vectors, slow | Ignores real errors |

All are chosen by cross-validation.

---

## 11. Feed-forward neural networks and backpropagation (Step 4.1)

### 11.1 The model

A **multilayer perceptron (MLP)** is a chain of layers. Each layer takes the previous layer's output, applies a linear map, then (except at the output) a fixed nonlinear **activation** $g$:

$$
\mathbf z^{(\ell)} = \mathbf a^{(\ell-1)} W^{(\ell)} + \mathbf b^{(\ell)}, \qquad \mathbf a^{(\ell)} = g\big(\mathbf z^{(\ell)}\big), \qquad \mathbf a^{(0)} = \mathbf x
$$

For regression the last layer has one unit and **no** activation: $\hat y = z^{(L)}$.

- Written for a whole batch, $A^{(\ell-1)}$ is $n \times d_{\ell-1}$, $W^{(\ell)}$ is $d_{\ell-1} \times d_\ell$, and $\mathbf b^{(\ell)}$ is added to every row. This is the `Y = XW + b` form from the practice scripts, repeated.
- This project uses $g = \tanh$: smooth, zero-centred, with $g'(z) = 1 - \tanh^2(z)$.
- **No hidden layer** ($L = 1$) gives $\hat y = \mathbf x W + b$: exactly linear regression (§1). With MSE loss it has the same unique minimum, so gradient descent must reach the normal-equation answer (prediction R1).
- **Without the activation**, stacking layers adds nothing: a product of linear maps is still one linear map. The nonlinearity is what lets a network bend.

### 11.2 Loss

$$
J = \frac{1}{2n}\sum_{i=1}^{n}\big(\hat y_i - y_i\big)^2
$$

The $\tfrac12$ only tidies the derivative: $\partial J/\partial \hat y_i = (\hat y_i - y_i)/n$. The minimiser is the same as for MSE.

### 11.3 Backpropagation

Backpropagation is the **chain rule**, applied from the output backwards, reusing each intermediate result. Define the error signal at layer $\ell$ as $\Delta^{(\ell)} = \partial J / \partial Z^{(\ell)}$ (an $n \times d_\ell$ matrix). Then:

$$
\Delta^{(L)} = \frac{1}{n}\big(\hat{\mathbf y} - \mathbf y\big)
$$

$$
\frac{\partial J}{\partial W^{(\ell)}} = A^{(\ell-1)\top}\Delta^{(\ell)}, \qquad
\frac{\partial J}{\partial \mathbf b^{(\ell)}} = \sum_{\text{rows}} \Delta^{(\ell)}
$$

$$
\Delta^{(\ell-1)} = \big(\Delta^{(\ell)} W^{(\ell)\top}\big) \odot g'\big(Z^{(\ell-1)}\big)
$$

($\odot$ is element-wise multiplication.)

- **Why it works:** $Z^{(\ell)}$ depends on $W^{(\ell)}$ linearly, so the weight gradient is "input to the layer × error at its output". The error passes backwards through $W^\top$ and is scaled by the slope of the activation.
- **Cost:** one backward pass costs about the same as one forward pass, whatever the number of weights. Computing each derivative separately would be far slower.
- **For the linear case** ($L = 1$): $\partial J/\partial W = \tfrac1n X^\top(\hat{\mathbf y} - \mathbf y)$, the gradient from §2 (up to the factor 2 from the $\tfrac12$).

### 11.4 Checking the gradient numerically

Backpropagation code is easy to get subtly wrong. A **central difference** gives an independent estimate for any single weight $\theta$:

$$
\frac{\partial J}{\partial \theta} \approx \frac{J(\theta + h) - J(\theta - h)}{2h}
$$

Its error is $O(h^2)$, plus rounding error that grows as $h$ shrinks; $h \approx 10^{-5}$ balances the two in 64-bit floating point. The two gradient vectors are compared by relative error,

$$
\text{rel. err} = \frac{\lVert \mathbf g_{\text{backprop}} - \mathbf g_{\text{numeric}}\rVert}{\lVert \mathbf g_{\text{backprop}}\rVert + \lVert \mathbf g_{\text{numeric}}\rVert}
$$

A correct implementation gives about $10^{-8}$ or smaller; a bug typically gives $10^{-2}$ or more.

### 11.5 Initialisation and scaling

- **Weights can't all start at zero.** Every hidden unit would then compute the same thing and receive the same gradient, so they'd stay identical forever. Small random weights break this symmetry. The network's result therefore depends on the random seed (prediction R5).
- **Xavier-style initialisation** draws $W^{(\ell)}$ from a normal distribution with variance $1/d_{\ell-1}$ (one over the number of inputs to the layer), so each unit's input $z$ starts at about unit size: not so large that tanh saturates ($g' \approx 0$, no gradient flows), not so small that the signal dies out.
- **Standardisation** (§2) matters even more than for linear regression: inputs of very different sizes would push some units into saturation from the start. The **target** is standardised too (train mean and standard deviation), so the output layer starts at the right scale; predictions are converted back to MW before scoring.

### 11.6 Non-convexity

For a network with hidden layers, $J$ is **not convex**: there can be many minima and flat regions, and which one gradient descent reaches depends on the initial weights and the learning rate. There's no closed form and no guarantee of the global minimum. In practice, for small regression networks like this one, different seeds reach solutions of similar quality — how similar is what R5 tests.

---

## 12. Optimisers: mini-batch SGD, momentum and Adam (Step 4.2)

All three methods below use the gradient $\mathbf g = \nabla J(\theta)$ from backpropagation (§11.3). They differ in **which rows** the gradient is computed on and **how** it's turned into a step.

### 12.1 Mini-batch stochastic gradient descent (SGD)

Full-batch gradient descent (§2) computes the exact gradient over all $n$ rows before every step. **Mini-batch SGD** shuffles the rows, cuts them into batches of $B$ rows, and takes one step per batch:

$$
\theta \leftarrow \theta - \alpha\, \mathbf g_B, \qquad \mathbf g_B = \nabla J_B(\theta) \text{ (the loss on one batch)}
$$

- One pass over all rows is an **epoch**. With $n = 5{,}358$ rows and $B = 64$, an epoch has 84 steps instead of 1.
- $\mathbf g_B$ is an **unbiased but noisy** estimate of the full gradient. Its noise shrinks like $1/\sqrt B$.
- **Why it's faster:** a batch of 64 rows already points roughly the right way, so 84 cheap, slightly noisy steps make far more progress than one exact step. The noise can also help the optimiser move off flat stretches.
- **The cost:** with a fixed $\alpha$, the noise never fully dies out, so the loss keeps jittering near the minimum instead of settling exactly.

### 12.2 Momentum

Plain gradient descent zig-zags across narrow valleys and crawls along flat ones (§2: the step size is limited by the steepest direction). **Momentum** keeps a running average of past gradients, a "velocity":

$$
\mathbf v \leftarrow \beta\,\mathbf v + \mathbf g_B, \qquad \theta \leftarrow \theta - \alpha\,\mathbf v
$$

- Components that keep the same sign add up: along a consistent direction the step grows to about $\alpha/(1-\beta)$, which is $10\alpha$ for the usual $\beta = 0.9$.
- Components that flip sign (zig-zag) cancel out.
- Like a ball rolling downhill, it builds up speed along gentle slopes and damps oscillation across steep ones.

### 12.3 Adam

**Adam** (adaptive moment estimation) keeps two running averages per weight: of the gradient ($\mathbf m$, like momentum) and of its square ($\mathbf s$), and divides one by the root of the other:

$$
\mathbf m \leftarrow \beta_1\mathbf m + (1-\beta_1)\,\mathbf g, \qquad
\mathbf s \leftarrow \beta_2\mathbf s + (1-\beta_2)\,\mathbf g\odot\mathbf g
$$

$$
\hat{\mathbf m} = \frac{\mathbf m}{1-\beta_1^t}, \qquad \hat{\mathbf s} = \frac{\mathbf s}{1-\beta_2^t}, \qquad
\theta \leftarrow \theta - \alpha\,\frac{\hat{\mathbf m}}{\sqrt{\hat{\mathbf s}} + \epsilon}
$$

(Default $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$; $t$ counts steps.)

- **Each weight gets its own step size.** Dividing by $\sqrt{\hat{\mathbf s}}$ (the typical gradient size for that weight) makes every step about $\alpha$ in size, whether the weight's gradients are tiny or large. That fixes the main weakness of plain gradient descent on badly scaled problems, the issue standardisation addressed in §2, now applied per weight.
- **Bias correction** ($\div\,(1-\beta^t)$): $\mathbf m$ and $\mathbf s$ start at 0, so early on they underestimate the true averages. Dividing by $1-\beta^t$ removes that bias; it has no effect once $t$ is large.
- On flat stretches the gradient is small but consistent, so $\hat{\mathbf m}/\sqrt{\hat{\mathbf s}}$ stays near ±1 and Adam keeps moving at full speed. Plain gradient descent slows to a crawl there (E16, finding 4).

### 12.4 Comparing optimisers fairly

- **Per epoch**, mini-batch methods take many more steps than full-batch descent for the same amount of arithmetic, so "steps" isn't a fair axis. Epochs (rows processed) and **wall-clock time** are.
- Every optimiser has its own good learning rate, so each needs at least a rough choice of $\alpha$.
- All start from the **same initial weights**, so differences come only from the optimiser.

---

## 13. Early stopping and averaging networks (Step 4.4)

### 13.1 Early stopping

A network trained for long enough fits the noise in its training rows: training error keeps falling while held-out error turns upward (E18, the 128 × 128 test). **Early stopping** keeps the weights from the epoch where held-out error was lowest.

- It needs held-out rows to watch, and **those rows can't be the ones used to score the model**, or the score would be chosen to look good. Inside each CV fold, a further 10 % of the fitting rows is set aside as a **stopping set**. The network trains on the other 90 %, and the weights are kept from the epoch with the lowest stopping-set error. The fold's held-out rows are only used to score.
- **Why it acts like regularisation:** weights start small and grow during training. Stopping early keeps them closer to their small starting values, similar in effect to the L2 penalty of Ridge (§4). For a linear model trained by gradient descent, the number of steps plays roughly the role of $1/\lambda$.
- **The cost:** the network trains on 10 % fewer rows. Whether stopping gains more than that loses is an empirical question.

### 13.2 Averaging networks trained with different seeds

Different random seeds (initial weights and batch order) lead to different networks with similar accuracy but partly **different errors** (E18). Averaging $M$ such networks gives the same variance formula as bagging (§8.1):

$$
\operatorname{Var}\Big(\frac1M\sum_{m=1}^{M}\hat f_m(\mathbf x)\Big) = \rho\,\sigma^2 + \frac{1-\rho}{M}\,\sigma^2
$$

where $\sigma^2$ is the seed-to-seed variance of one network's prediction and $\rho$ the correlation between two networks' predictions.

- The **seed-dependent part** of the error, $(1-\rho)\sigma^2$, shrinks like $1/M$: most of the gain comes from the first few networks.
- Averaging **doesn't reduce bias**. If every network shares the same systematic error (a smooth surface where the truth is sharp, or the cold hours), the average shares it too.
- The cost is $M$ times the training and prediction time.

---

## 14. Automatic differentiation and PyTorch (Step 4.5)

### 14.1 What PyTorch does differently

Steps 4.1–4.4 wrote backpropagation by hand (§11.3). **PyTorch computes it automatically.** During the forward pass it records every operation applied to a tensor that has `requires_grad=True`, building a **computation graph**. Calling `loss.backward()` walks that graph from the loss back to the weights, applying the chain rule at each node.

- This is **reverse-mode automatic differentiation**. It's the same algorithm as hand-written backpropagation, just generated from the forward code instead of derived on paper. For one scalar loss it costs about one extra forward pass, whatever the number of weights (§11.3).
- It's **exact**, not a numerical approximation like the finite differences of §11.4. The two implementations should therefore agree up to floating-point rounding (prediction R7).
- In exchange, PyTorch provides building blocks (`nn.Linear`, `nn.Tanh`, `torch.optim.Adam`) and can run on a GPU. For a 4-input network with a few thousand rows, a GPU doesn't help: the matrices are too small.

### 14.2 Floating-point precision

- NumPy defaults to **64-bit** floats (about 16 significant digits). PyTorch defaults to **32-bit** (about 7 digits): half the memory, faster on most hardware.
- A gradient sums many products, so rounding errors build up. In 32-bit, a relative difference of about $10^{-7}$–$10^{-6}$ between two correct implementations is normal. In 64-bit it should be about $10^{-15}$–$10^{-12}$.
- **To test R7 fairly**, the comparison is made in 64-bit (where only the order of operations differs) and repeated in 32-bit to show the size of ordinary rounding.

### 14.3 Why identical code can still give different networks

Even with the same architecture, two training runs match exactly only if **everything** matches: initial weights, batch order, optimiser formula and precision. PyTorch's default initialisation (uniform, with bound $1/\sqrt{d_\text{in}}$) differs from the Xavier-style normal draw used here (§11.5), and it uses 32-bit arithmetic. An idiomatic PyTorch run is therefore expected to agree with the NumPy results **statistically** (similar CV error and seed spread), not digit for digit.
