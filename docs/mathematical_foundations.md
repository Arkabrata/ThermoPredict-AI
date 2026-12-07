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
