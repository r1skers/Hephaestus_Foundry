---
date: '2026-12-20T00:00:00+09:00'
draft: false
title: 'When Can We Stop Solving the Pressure Equation?'
summary: 'On a staggered grid with 128 cells per side, CG takes the divergence down by a factor of about 440,000 between steps 161 and 289, while the velocity error only falls from 1.17×10⁻⁴ to 1.08×10⁻⁴. In single precision the divergence stalls near 0.06. Follow the two curves and try to draw a stopping line for the pressure solve.'
description: 'Separate the algebraic and discretization errors of a projection on a staggered grid, use one sequence of CG increments to test the effect of single-precision accumulation, and compare the cost of stopping early, switching precision, and restarting CG.'
tags: ["PDE", "Numerical Methods", "Projection Method", "Iterative Methods"]
categories: ["Notes"]
series: ["Poisson to Navier-Stokes"]
note_kind: "research"
weight: 10
---

## 1. Objective {#objective}

In [Study 08, Projection on a Staggered Grid](/en/notes/systems/poisson-to-ns/staggered-grid/), the residual of the pressure equation and the divergence of the corrected velocity finally agreed. There the conjugate gradient method (CG) solved a cosine test in the closed box, and one step was enough to get below $10^{-8}$. With an example like that, there was no need to think about where to stop.

This time I changed the flow and divided each side of the box into 128 cells. The same tolerance now takes **289 steps**. I pulled out the velocity at step 161 and the velocity at the last step and compared each with the known divergence-free flow. The largest velocity error is $1.17\times10^{-4}$ in one and $1.08\times10^{-4}$ in the other.

There are exactly 128 steps in between. Where did they go? I copied out the divergence column as well. At step 161 it still reads $4.21\times10^{-3}$. By step 289 only $9.53\times10^{-9}$ is left, smaller by a factor of about 440,000.

From here on, every time step will need a pressure solve. If all we care about is how accurate the projection can make the velocity, how many of those last 128 steps can we save? And going one step further, could the opening stretch run in single precision?

## 2. Methods {#methods}

### 2.1 How much of the added velocity can we remove? {#test-field}

We keep the unit box and the staggered grid of Study 08, with cell width $h=1/N$ and capital letters for grid values. The pressure-correction potential $\Phi$ sits at the cell centers, the horizontal velocity $U$ at the midpoints of vertical faces, and the vertical velocity $V$ at the midpoints of horizontal faces. The normal velocity on the walls is fixed at zero. This time the streamfunction $\chi$ and the gradient potential $\psi$ are the same polynomial,

$$
q(x)=x^2(1-x)^2,\qquad \chi(x,y)=\psi(x,y)=256\,q(x)\,q(y).
$$

First use it to build a divergence-free flow $\mathbf u_s=(\partial_y\chi,-\partial_x\chi)$. Then add a gradient to obtain the provisional velocity $\mathbf u^*=\mathbf u_s+\nabla\psi$. Both $q$ and $q'$ vanish on the walls, so neither part flows through them, and in the continuous problem a single correction with $\psi$ recovers $\mathbf u_s$. Call the values of the two velocity fields on the cell faces $\mathbf U_s$ and $\mathbf U^*$.

There is an easy mistake to make here. For the $\nabla\psi$ that we add, **differentiate the polynomial first, then sample it on the faces**. In the actual projection, the solver can only take the difference of the potential at two adjacent cell centers. If an interior vertical face has its midpoint at $(x,y)$, for example, the horizontal velocities we add and later subtract are

$$
256\,q'(x)\,q(y),\qquad
\frac{\Phi(x+h/2,y)-\Phi(x-h/2,y)}{h}.
$$

Had we differenced $\psi$ at the cell centers in the same way before adding it, the experiment would be missing one of the errors it is meant to check.

### 2.2 Which three numbers do we record at each step? {#three-readings}

The divergence $D_h$, the gradient $G_h$, and the five-point Laplacian $L_h=D_hG_h$ are the ones from Study 08. The solver is [CG from Study 03](/en/notes/systems/poisson-to-ns/conjugate-gradient/), this time with the ordinary dot product. Multiplying both sides of the Poisson equation by $-1$ lets us write it next to the velocity correction.

$$
A_h=-L_h,\qquad b=-D_h\mathbf U^*,\qquad
A_h\Phi=b,\qquad \mathbf U^{(k)}=\mathbf U^*-G_h\Phi^{(k)}.
$$

Start from $\Phi^{(0)}=0$ and $p^{(0)}=r^{(0)}=b$. The residual here, $r^{(k)}=b-A_h\Phi^{(k)}$, differs from the one in Study 08 only in sign, so its maximum absolute value is the same. After each update of $\Phi^{(k)}$, we go back to the original $\mathbf U^*$ and subtract $G_h\Phi^{(k)}$ again. The three numbers below are read in three different places.

| Reading | Where it is measured | What it is for |
|---|---|---|
| $\lVert r^{(k)}\rVert_\infty$ | The residual array that CG updates by recurrence | The stopping rule used so far |
| $S_k=\lVert D_h\mathbf U^{(k)}\rVert_\infty$ | Put the corrected velocity back into every cell and recompute the net outflow divided by the area | How much divergence is left anywhere in the box |
| $E_k=\lVert\mathbf U^{(k)}-\mathbf U_s\rVert_\infty$ | Subtract the target values on the faces from both velocity components, then take the largest absolute value over the two | How accurate the projected velocity is |

In double precision (FP64), the run stops the first time the maximum absolute value of the recurrence residual falls below $10^{-8}$. Call this step $K$, and take its error $E_K$ as the error floor on that grid. Then search from the beginning for the first step with $E_k\leq 1.1E_K$ and call it $k^*$. The floor is a reference value chosen for convenience, and the error at some earlier step may be slightly below it.

In single precision (FP32), $\mathbf U^*$ is first computed in double precision and then converted. The potential, the residual, the search direction, and the inner products are all in single precision, and the run goes the full $10N$ steps. The velocity is converted back to double precision only to measure $E_k$ against the same $\mathbf U_s$.

<details>
<summary>What does each step do to the potential and to the residual?</summary>

Let $\alpha_k$ be the step length at step $k$. The potential moves along $p^{(k)}$, and the residual moves along $-A_hp^{(k)}$ to match.

$$
\Phi^{(k+1)}=\Phi^{(k)}+\alpha_k p^{(k)},\qquad
r^{(k+1)}=r^{(k)}-\alpha_k A_h p^{(k)}.
$$

Fix the mean of the potential at zero and call the solution of the discrete equation $\Phi_\infty$. Along $p^{(k)}$, CG chooses the step length that minimizes the $A_h$ norm of the potential error $\Phi^{(k+1)}-\Phi_\infty$. The ordinary 2-norm of the residual has no such guarantee, and it may well grow in some step.

</details>

## 3. Results {#results}

### 3.1 Can we tell at step 161 that it is time to stop? {#double-precision}

[![Left panel compares the velocity error and the maximum divergence of double-precision CG with 128 cells per side, shaded from step 161 to step 289. Right panel compares the velocity-error floor on four grids with a second-order slope.](cg-velocity-floor.en.png)](cg-velocity-floor.en.png)

Move right through the shaded part of the left panel. The violet line is already nearly flat, and the blue line is still falling. I looked for the left edge of this shading on each of the four grids. The table uses the readings from my local program. With 256 cells per side, its $K$ is one step later than in the original reference record. At step 582 the maximum residual is $9.34\times10^{-9}$ in the reference record and $1.05\times10^{-8}$ locally, just on opposite sides of the threshold.

| Cells per side $N$ | $k^*$ | $K$ | Divergence $S_{k^*}$ at step $k^*$ | Velocity-error floor $E_K$ |
|---:|---:|---:|---:|---:|
| 32 | 35 | 70 | 0.01694 | $1.490\times10^{-3}$ |
| 64 | 75 | 143 | 0.00536 | $4.103\times10^{-4}$ |
| 128 | 161 | 289 | 0.00421 | $1.079\times10^{-4}$ |
| 256 | 344 | 583 | 0.00234 | $2.765\times10^{-5}$ |

Each doubling of the cells per side shrinks the velocity-error floor, to $1/3.63$, $1/3.80$, and $1/3.90$ of its previous value in turn. But if we cover up everything after step 161, we do not even know $E_K$ yet. A program that really has to decide when to stop usually has no $\mathbf U_s$ either. The $k^*$ in the table can only be found in hindsight.

### 3.2 On finer grids, does single precision reach the same floor? {#single-precision}

Start with a comparison that is generous to single precision. Look through all $10N$ steps and pick the one with the most accurate velocity. Take the minimum of the divergence separately.

| $N$ | Smallest $S_k$ (step) | Smallest $E_k$ (step) | Smallest $E_k$ relative to the FP64 floor |
|---:|---:|---:|---:|
| 32 | 0.00138 (47) | $1.489\times10^{-3}$ (41) | 1.00 |
| 64 | 0.00749 (91) | $4.076\times10^{-4}$ (82) | 0.99 |
| 128 | 0.04894 (157) | $1.514\times10^{-4}$ (167) | 1.40 |
| 256 | 0.28998 (280) | $4.116\times10^{-4}$ (292) | 14.9 |

When I reached the row for 256, I looked back at the previous table. The $4.116\times10^{-4}$ that took 292 steps is almost the same as the $4.103\times10^{-4}$ that double precision reached with **64 cells per side**. And in none of the four rows do the smallest divergence and the smallest velocity error fall on the same step.

## 4. Discussion {#discussion}

### 4.1 The divergence is already tiny. Where is the velocity still off? {#three-velocities}

Put one more velocity field between $\mathbf U^{(k)}$ and $\mathbf U_s$. Imagine that the pressure equation on this grid has been solved exactly, and call the solution $\Phi_\infty$. The corrected velocity is then

$$
\mathbf U_\infty=\mathbf U^*-G_h\Phi_\infty,\qquad D_h\mathbf U_\infty=0.
$$

Between the two velocities, subtract it and then add it back.

$$
\mathbf U^{(k)}-\mathbf U_s
=\underbrace{\mathbf U^{(k)}-\mathbf U_\infty}_{\text{algebraic error}}
+\underbrace{\mathbf U_\infty-\mathbf U_s}_{\text{discretization error}}.
$$

Take the first part. Both corrections start from the same $\mathbf U^*$, so their difference leaves only $-G_h(\Phi^{(k)}-\Phi_\infty)$. In exact arithmetic, its divergence is

$$
D_h\mathbf U^{(k)}=D_h(\mathbf U^{(k)}-\mathbf U_\infty)
=A_h(\Phi^{(k)}-\Phi_\infty)=-(b-A_h\Phi^{(k)})=-r^{(k)}.
$$

These are the two numbers that agreed in Study 08. As $\mathbf U^{(k)}$ approaches $\mathbf U_\infty$, the divergence goes to zero as well. But when I measure the velocity error, what the program subtracts is $\mathbf U_s$.

Why should $\mathbf U_s$ and $\mathbf U_\infty$ be different? Take a single cell. For the continuous flow, the flux integrals over its four sides add up to exactly zero. The program holds only one midpoint value for each side and multiplies it by the side length in place of the integral. The four approximations need not add up to zero. I fed the known $\mathbf U_s$ straight into the divergence function. For $N=32$ my estimate on paper was a maximum of about $0.02$, and the program gave $0.0211$. At that point CG had not taken a single step.

Add the gap in Section 2.1 between the analytic derivative and the difference of cell-center values, and there are exactly two errors. Both stay in the second part. On a fixed grid, the extra 128 steps can still shrink the first part, but the second is already settled. During review this was checked by another route, which bypasses CG and solves for $\Phi_\infty$ directly with a discrete cosine transform. On the four grids of Section 3.1, the resulting $\lVert\mathbf U_\infty-\mathbf U_s\rVert_\infty$ agrees with the $E_K$ in the table to better than one part in a million.

<details>
<summary>Why is the error floor close to second order? Follow the two half-cell differences</summary>

We may subtract the velocities on the left and right faces of a cell, or the potentials at the two cell centers on either side of a face. In both cases we expand about the point exactly in the middle, and both use the same half-cell difference.

$$
\frac{f(x+h/2)-f(x-h/2)}{h}
=f'(x)+\frac{h^2}{24}f'''(x)+O(h^4).
$$

Let $\psi_h$ be $\psi$ sampled at the cell centers, and write $\tau_D=D_h\mathbf U_s$ and $\tau_G=G_h\psi_h-(\nabla\psi)_{\rm face}$. For our polynomial, $q'''(x)=24x-12$ and all derivatives of order five and higher are zero. At a cell center $(x,y)$ of this problem, the divergence error can therefore be written down directly as

$$
\tau_D=\frac{256h^2}{24}
\left[q'''(x)q'(y)-q'(x)q'''(y)\right].
$$

Write $P_h=I-G_hL_h^{-1}D_h$, where $L_h^{-1}$ is applied only to cell-centered values with zero mean. The operator $P_h$ keeps the discretely divergence-free part and removes discrete gradients. Substituting $\mathbf U^*=\mathbf U_s+G_h\psi_h-\tau_G$ into $\mathbf U_\infty=P_h\mathbf U^*$ gives

$$
\mathbf U_\infty-\mathbf U_s=-G_hL_h^{-1}\tau_D-P_h\tau_G.
$$

At this point I still had a doubt. Both terms carry an $h^2$. After passing through the operators, could they pick up a factor of $1/h$ again? Treat each operator as a linear system and first measure the largest factor by which it can amplify its input.

Take $\lVert\cdot\rVert_{2,h}=h\lVert\cdot\rVert_2$, which for cell-centered values is the root mean square. By the relation $D_h=-G_h^{\mathsf T}$ from Study 08, $P_h$ is an orthogonal projection and its gain is at most 1. Next take any $f$ with zero mean and let $z=L_h^{-1}f$, again choosing the solution with zero mean. If $\lambda_1$ is the smallest nonzero eigenvalue of $-L_h$, then

$$
\lambda_1\lVert z\rVert_2^2\leq \lVert G_hz\rVert_2^2
=-z^{\mathsf T}f\leq\lVert z\rVert_2\lVert f\rVert_2.
$$

On this grid $\lambda_1=4h^{-2}\sin^2(\pi h/2)\geq4$, so $\lVert G_hL_h^{-1}\rVert_2\leq1/2$. Multiplying the input and output norms by the same $h$ leaves the gain unchanged. The two terms together give

$$
\lVert\mathbf U_\infty-\mathbf U_s\rVert_{2,h}
\leq \tfrac12\lVert\tau_D\rVert_{2,h}+\lVert\tau_G\rVert_{2,h}=O(h^2).
$$

Both norms on the right can also be replaced by maximum norms. The values of $\tau_D$ sit on $N^2$ cell centers, so that replacement is direct. Those of $\tau_G$ sit on $2N(N-1)$ interior faces and need an extra factor of $\sqrt2$, which leaves the order unchanged.

Two rulers have to be kept apart here. Suppose only one of the $N^2$ cell centers has an error of $h$ and all the others have none. The root mean square is $h/N=h^2$, while the maximum is still $h$. This derivation gives a bound in the discrete $L^2$ norm. That the maximum error in Section 3.1 is also close to second order is something the data show.

</details>

### 4.2 About 96% of the cells stood still. How did they all start moving again? {#fp32-addition}

Single precision behaves a little strangely. With 128 cells per side, the largest residual that CG holds at step 200 is only $1.22\times10^{-4}$, yet the divergence recomputed from the velocity is $0.0596$. In floating-point arithmetic, the $r^{(k)}$ obtained by recurrence may already be far from the $b-A_h\Phi^{(k)}$ recomputed from the current $\Phi^{(k)}$.

My first guess was that the steps were too long in single precision and the velocity kept swinging from one side of the solution to the other. But the divergence curve keeps only one number per step, the largest absolute value, and that shows no direction. So I ran double precision once more, pushed the residual below $10^{-12}$, and used the final velocity as an approximation of $\mathbf U_\infty$. Then I joined the two velocity components of each step into one vector and compared the angle between successive differences $\mathbf U^{(k)}-\mathbf U_\infty$.

If the whole error were turning back on itself, the cosine of that angle would become negative. Yet on the first plateau, from step 170 to step 300, it stayed above 0.98, and the ratio of successive lengths differed from 1 by only about 1%. It looked more as if the velocity could no longer move.

I went back to the line that updates the potential. Let $\operatorname{fl}_{32}$ denote rounding a result to single precision. The single-precision increment computed at step $j$ is $s^{(j)}$. The difference between the two values actually stored before and after the update is $w^{(j)}$.

$$
s^{(j)}=\operatorname{fl}_{32}(\alpha_jp^{(j)}),\qquad
\Phi^{(j+1)}=\operatorname{fl}_{32}(\Phi^{(j)}+s^{(j)}),\qquad
w^{(j)}=\Phi^{(j+1)}-\Phi^{(j)}.
$$

Suppose that at some cell center, the spacing from $\Phi^{(j)}$ to the next larger floating-point number is $\Delta$. Add $0.2\Delta$ to it, round to nearest, and the number written back is the old one. So at each step I counted how many cells had $s^{(j)}\ne0$ while the $w^{(j)}$ actually written was zero.

[![The first 400 steps with 128 cells per side. From top to bottom, the maximum divergence, the share of cells whose nonzero increment is lost entirely, and the median increment per step relative to the float spacing. Vertical lines mark steps 200 and 250.](fp32-stuck-updates.en.png)](fp32-stuck-updates.en.png)

Look at the second row first. Around step 200 the share has climbed to about 96%. The third row agrees, since the median increment is then only about 1/20 of the float spacing. Had I stopped looking here, I would probably have blamed the plateau on this one addition. But move another 50 steps to the right and the share is back to zero, while the orange line in the top row is still near $0.06$. I also counted the velocity correction. Even at the peak, only 0.56% of the interior faces had a gradient that changed and a velocity that did not follow.

Go back to the same cell center. What if we add $0.8\Delta$? This time a full $\Delta$ gets written, which is $0.2\Delta$ too much. The counter no longer records this cell, but the addition still has an error. Besides, the shortfalls and excesses of the previous two hundred steps may still be sitting in $\Phi^{(j)}$.

### 4.3 The same numbers, added in another precision {#accumulation-control}

If we simply subtracted the $\Phi^{(k)}$ of a separate FP64 solve, the step lengths and search directions would change along with the addition. To look at the addition alone, place one more array beside the FP32 CG. Each time CG computes an $s^{(j)}$, hand the same numbers to this array and keep adding them in double precision. This array only keeps the tally and takes no part in the next iteration.

```python
s = alpha * p                       # the same increment, computed in FP32
phi = phi + s                       # the original FP32 update
phi_ref = phi_ref + s.astype(np.float64)
```

Starting from zero, let $\hat\Phi^{(k)}$ be the exact sum of these increments, which `phi_ref` approximates. The amount by which each step writes too little or too much carries a sign.

$$
\delta^{(j)}=w^{(j)}-s^{(j)},\qquad
\varepsilon^{(k)}=\Phi^{(k)}-\hat\Phi^{(k)}=\sum_{j=0}^{k-1}\delta^{(j)}.
$$

At every step the velocity comes from a fresh subtraction from the original $\mathbf U^*$, and the velocity of the previous step is never passed back to CG. The potential, in contrast, stays for the next addition. Write $\hat{\mathbf U}^{(k)}=\mathbf U^*-G_h\hat\Phi^{(k)}$. Ignore the rounding in the later operations for now and carry the extra $\varepsilon^{(k)}$ through the gradient and the divergence. The result is

$$
\begin{aligned}
\mathbf U^{(k)}&=\hat{\mathbf U}^{(k)}-G_h\varepsilon^{(k)},\\
D_h\mathbf U^{(k)}&=D_h\hat{\mathbf U}^{(k)}-L_h\varepsilon^{(k)}.
\end{aligned}
$$

This time both sides take the single-precision provisional velocity that CG received and convert it back to double precision before computing the gradient, the velocity, and the divergence. Even the last few differences then use the same precision.

[![The same single-precision increments with 128 cells per side, accumulated in single precision (orange) and in double precision (blue). The green dashed line is the maximum absolute value of the accumulation error after the five-point Laplacian. A vertical line marks step 250.](pressure-accumulation.en.png)](pressure-accumulation.en.png)

Freeze the figure at that awkward step 250, when every nonzero increment does change the stored potential.

| At step 250 | Maximum absolute value |
|---|---:|
| Divergence with FP32 accumulation, orange | 0.06150 |
| Divergence with FP64 accumulation, blue | 0.00346 |
| $L_h\varepsilon^{(k)}$ on its own, green dashed | 0.05948 |

With only the orange and green lines, I would not have dared to draw a conclusion. The identity above holds in every cell. Once we take the maximum absolute value of each term separately, the peaks may sit in different cells, and the terms may cancel when we combine them. What really changed my mind was the blue line. Changing nothing but the precision of the accumulation brings the divergence down to about **1/18** of its value.

I had expected the plateau to disappear. The figure still shows a lower one, and further on the blue line catches up with the orange. What this comparison shows is that rounding in the accumulation of the potential accounts for most of the first plateau. It does not yet explain the later rise.

### 4.4 The potential is off by a millionth. How can the divergence be off by 0.06? {#five-point-gain}

The potential itself is of order 1. At step 250 the two potentials differ by at most $1.429\times10^{-6}$. Draw one interior cell center on paper, then its four neighbors. Pull out the average of the four neighbors, and the five-point difference becomes

$$
(L_h\varepsilon)_{ij}
=\frac{4}{h^2}\left(\overline{\varepsilon}_{\text{neighbors}}-\varepsilon_{ij}\right).
$$

If the same extra amount had been written into all five cells, the difference would cancel it completely. Now lay out the [checkerboard from Study 04](/en/notes/systems/poisson-to-ns/time-stepping/) once more. Let $\varepsilon_{\max}$ be the largest absolute error in the box. Put $-\varepsilon_{\max}$ in the center cell and $+\varepsilon_{\max}$ in all four neighbors, and we get $8\varepsilon_{\max}/h^2$. When the ruler is the maximum absolute value, **a single** group of five like this anywhere on the grid is enough to reach the largest gain.

For $N=128$, multiplying the potential error above by this bound gives $8\times128^2\times1.429\times10^{-6}\approx0.187$. The measured $0.05948$ uses only about 32% of it. This ratio says how much the peak was amplified. It cannot be used to count how many places on the grid look like a checkerboard.

<details>
<summary>From the RMS error of one addition to the peak over the whole grid</summary>

Here I borrowed a calculation used for the quantization error of an ADC. Watch one cell center and assume that the rounding error $\delta$ of a single addition is uniformly distributed on $[-\Delta/2,\Delta/2]$. As with the RMS value of an AC voltage, add up the squares of all the small pieces weighted by probability, then take the square root,

$$
a=\sqrt{\frac{1}{\Delta}
\int_{-\Delta/2}^{\Delta/2}\delta^2\,d\delta}
=\frac{\Delta}{\sqrt{12}}.
$$

When the errors of different steps have zero mean and are uncorrelated, it is the variances that add, $\sigma_k^2=\sum_{j=0}^{k-1}a_j^2$. If every step has the same RMS value $a$ but the errors at different iterations are correlated, expanding the square brings in cross terms. Over all pairs $(\delta^{(i)},\delta^{(j)})$ with $i\lt j$, let $\bar\rho$ be the average correlation coefficient. Then

$$
\sigma_k=a\sqrt{k+k(k-1)\bar\rho}.
$$

First ignore the cross terms and use $2^{-23}$ as a representative spacing. After 250 steps, $\sigma_{250}\approx5.44\times10^{-7}$. This spacing is on the large side. It is the distance between adjacent single-precision numbers from 1 to 2, whereas the potential here never exceeds 0.744 in the first 250 steps, so its spacing is at most $2^{-24}$. And this is still only the RMS value at one cell center. I got stuck here for a while. What the program uses is `np.max`, which picks the largest of 16,384 cell centers.

Make two more approximations. The accumulated error of one cell follows a normal distribution with zero mean, and the cells are independent of one another. Let $F(t)$ be the probability that the absolute error at one cell center does not exceed $t$. The probability that the whole grid passes is then $F(t)^{N^2}$. Set $F(t)^{128^2}=1/2$ and invert the standard normal distribution. The median of the largest absolute error on the grid comes out at about $4.09\sigma_{250}$, or $2.23\times10^{-6}$. The measured value is $1.429\times10^{-6}$, so only the order of magnitude matches.

In reality, the float spacing changes with the cell and with the iteration, and neighboring cells move together. For example, when all the nonzero increments in a patch of cells are rounded away, $\delta^{(j)}=-s^{(j)}$. However similar two neighboring values of the search direction were, that similarity then shows up in the rounding errors too.

</details>

I also tried to guess one grid ahead. Assume that the accumulated error in the potential grows like $\sqrt{k}$, and that neither the factor from taking the maximum nor the share of the gain actually used changes much. Assume also that the number of steps to the point of interest roughly satisfies $k\propto N$ (the CG step count grows roughly with the square root of the condition number, which is proportional to $N^2$). Then the size of $\varepsilon^{(k)}$ grows like $N^{1/2}$, and each further difference brings in one more factor of $N$. By the time we reach the velocity, $G_h\varepsilon^{(k)}$ grows roughly like $N^{3/2}$. One more difference brings us to the divergence, where $L_h\varepsilon^{(k)}$ grows roughly like $N^{5/2}$, a factor of 5.66 for each doubling of the grid. In the table of Section 3.2 the smallest divergence grew by factors of 5.4, 6.5, and 5.9, which is not far off. Using the velocity estimate to guess the smallest velocity error also requires this term to make up most of that error already.

| From 256 to 512 cells per side | Written down before the run | Measured |
|---|---:|---:|
| Double-precision velocity-error floor | $6.9\times10^{-6}$ | $7.00\times10^{-6}$ |
| Smallest single-precision velocity error | $1.08\times10^{-3}$ | $1.26\times10^{-3}$ |

For double precision I divided the floor by 4. For single precision I used the $3.815\times10^{-4}$ from the reference data I had for 256 at the time and multiplied it by $2^{3/2}$. With the local program of Section 3.2 on both grids, the measured factor is 3.05. At first glance that is not far from 2.83. But I also copied down the steps at which the minima occur, and for 128, 256, and 512 they are 167, 292, and **2,296**. The first two are $1.30N$ and $1.14N$, while the last one is $4.48N$. The guess hit the right order of magnitude, but the step-count assumption behind it went wrong at 512.

### 4.5 Stop first, or switch precision first? {#stopping-line}

Return to step 161 from the opening. Now we want a program that no longer depends on $\mathbf U_s$, and $S_k$ is something we can still measure directly. The gain estimate in the collapsed part of Section 4.1 gives

$$
\lVert\mathbf U^{(k)}-\mathbf U_\infty\rVert_{2,h}
\leq \tfrac12\lVert D_h\mathbf U^{(k)}\rVert_{2,h}
\leq S_k/2.
$$

The discretization error shrinks roughly like $h^2$ as the grid is refined, so I tried letting the stopping line for the divergence shrink with it. The rule is to **stop once $S_k\leq 10/N^2$**. The 10 came from trying values against the known velocity of this flow, from 32 to 512 cells per side. When the program decides whether to stop or to switch precision, it reads only the grid size and the divergence. For another flow, this coefficient would have to be checked again, especially because the bound above controls the discrete $L^2$ norm while the final check looks at the maximum error.

Check the line in FP32 first. If it has not been reached, look at the average slope of $\log_{10}S_k$ over the last $N/4$ steps. Once a descent has been seen, switch to FP64 if the recent descent is slower than one tenth of the rate in the fastest earlier window, or if the curve has gone flat or turned back up.

The switch itself leaves a choice. There are three arrays in hand, $\Phi$, $r$, and $p$. Which ones should come along? My guess was that carrying only $\Phi$ would be better. Take the stopping line away for a moment and see how far each version can go.

[![Two ways to continue after the precision switch on four grids, carrying all three arrays or only the potential. The horizontal axis is k/N, shown up to 5. The top row is the maximum divergence and the bottom row is the maximum velocity error. The green line carries only the potential and restarts.](precision-switch.en.png)](precision-switch.en.png)

Look at the bottom panel in the rightmost column. Both versions go back to the original double-precision $\mathbf U^*$. The black dashed line converts all three arrays to FP64 and keeps using them. Its smallest velocity error after the switch is still 16.2 times the floor. Further on, the error grows by several orders of magnitude, and over the full $10N$ steps the recurrence residual never gets down to $10^{-8}$. I leave the reason open for now. The green line carries only $\Phi$, recomputes $r=b-A_h\Phi$, and then sets $p=r$. Its velocity error comes back to the neighborhood of the floor.

Finally, put the stopping line back and continue the way the green line does. Every row of the table below measures the velocity error at the step where the program decides to stop. The times in parentheses are medians of three runs on the same machine, and they include the cost of measuring the divergence and checking the velocity at every step.

| $N$ | Double precision to $10^{-8}$ | Double precision with the stopping line | Single-precision steps + double-precision steps (same stopping line) | $E_k/E_K$ for the mixed run |
|---:|---:|---:|---:|---:|
| 32 | 70 (8 ms) | 36 (4 ms) | 36 + 0 (5 ms) | 1.014 |
| 64 | 143 (19 ms) | 79 (11 ms) | 90 + 2 (12 ms) | 1.000 |
| 128 | 289 (78 ms) | 182 (49 ms) | 168 + 27 (43 ms) | 0.990 |
| 256 | 583 (583 ms) | 396 (428 ms) | 315 + 98 (282 ms) | 1.026 |
| 512 | 1,173 (18.4 s) | 841 (13.2 s) | 572 + 843 (18.5 s) | 1.030 |

On the four grids from 32 to 256 cells per side, the last column is at most 1.026. With double precision alone and the same stopping line, this ratio is at most 1.011 on all five grids. Compared with solving in double precision all the way to the residual tolerance, mixed precision with the stopping line takes about 29% to 49% fewer steps on the first four grids.

With 32 cells per side, step 36 is already enough, before the run gets to the switch at step 48 in the figure. With 128, double precision meets the stopping line at step 182, which is 21 steps after the step 161 we found in hindsight. Of the 128 steps in the opening, this line alone saves 107.

Now look at 256. Double precision with the stopping line takes 396 steps. Switching precision takes $315+98=413$, which is 17 more, yet the time falls from 428 ms to 282 ms. Only by separating these two columns did I see it clearly. **Stopping early saves iterations. Whether running the first stretch in single precision saves time also depends on how many steps are left after the switch.**

### 4.6 The restart leaves out one term. How far does the effect reach? {#restart}

Look again at the row for 512. After 572 steps in single precision, the run still needs **843 steps** in double precision. Starting from zero and using double precision throughout, it takes only 841 steps to reach the same line.

At first I thought the switch was like going back to the first few steps of double precision. But one look at the recomputed residual shows that the work of the first 572 steps is still in $\Phi^{(k)}$. Call the piece still missing $c$ and write $\Phi=\Phi^{(k)}+c$. We are now solving the following equation, starting from $c^{(0)}=0$.

$$
A_hc=b-A_h\Phi^{(k)}.
$$

Then I looked at the line right after the residual is recomputed, `p = r.copy()`. An ordinary step would also add back the previous direction times a coefficient,

$$
p^{(k)}=r^{(k)}+\beta_{k-1}p^{(k-1)},\qquad
\beta_{k-1}=\frac{\lVert r^{(k)}\rVert_2^2}{\lVert r^{(k-1)}\rVert_2^2}.
$$

Expanding $p^{(k-1)}$ backward, I noticed that when two successive $\beta$ are multiplied, the sum of squared residuals between them cancels. Written all the way back to $p^{(0)}=r^{(0)}$, this gives

$$
p^{(k)}=\sum_{i=0}^{k}\frac{\lVert r^{(k)}\rVert_2^2}{\lVert r^{(i)}\rVert_2^2}\,r^{(i)}.
$$

Only one term is left out, but the residuals of all the earlier steps are inside it. So to which of the old directions is the first direction after the restart still conjugate?

Stay with one equation, take $k$ steps in exact arithmetic, and restart, assuming the run has not converged yet. With the mean of the potential fixed at zero, $A_h=G_h^{\mathsf T}G_h$ is symmetric positive definite on this subspace. Let $p^{(k)}$ be the direction CG would have taken, and mark quantities after the restart with a tilde, so that the first direction is $\tilde p^{(k)}=r^{(k)}$. As in Study 03, write the ordinary dot product as $\langle\cdot,\cdot\rangle$. The original directions are mutually conjugate, with $\langle p^{(i)},A_hp^{(j)}\rangle=0$ ($i\ne j$). Pair the new direction with the step we have just taken, however, and we get

$$
\begin{aligned}
\langle\tilde p^{(k)},A_hp^{(k-1)}\rangle
&=\langle p^{(k)}-\beta_{k-1}p^{(k-1)},\,A_hp^{(k-1)}\rangle\\
&=-\beta_{k-1}\langle p^{(k-1)},A_hp^{(k-1)}\rangle\lt 0.
\end{aligned}
$$

Look one direction further back, at $p^{(k-2)}$, and both terms vanish. But the new directions also have to be built one step at a time. After one more step, does that zero survive?

Write the old directions across the top in reverse order, and list the new ones downward from the restart. Each entry is the sign of the $A_h$ inner product of the two directions. In the first row, the negative sign falls on $p^{(k-1)}$. When I worked out the second row, the entry at $p^{(k-2)}$ became negative too. Only then did I begin to sense a symmetry, and I guessed that in the third row it would be the turn of $p^{(k-3)}$.

| New direction against old | $p^{(k-1)}$ | $p^{(k-2)}$ | $p^{(k-3)}$ | $p^{(k-4)}$ |
|---|:---:|:---:|:---:|:---:|
| $\tilde p^{(k)}$ | **negative** | 0 | 0 | 0 |
| $\tilde p^{(k+1)}$ | ? | **negative** | 0 | 0 |
| $\tilde p^{(k+2)}$ | ? | ? | **negative** | 0 |
| $\tilde p^{(k+3)}$ | ? | ? | ? | **negative** |

The question marks are entries that this derivation does not decide. As long as the nonzero directions in question exist, the two superscripts along this diagonal of the table always add up to $2k-1$, and

$$
\langle\tilde p^{(k+j)},A_hp^{(k-1-j)}\rangle\lt 0,\qquad 0\leq j\leq k-1.
$$

<details>
<summary>Why does the negative sign move exactly one place to the right each time?</summary>

Start with the second row. From $\tilde p^{(k)}=r^{(k)}$ we get $\tilde p^{(k+1)}=(1+\tilde\beta_k)r^{(k)}-\tilde\alpha_kA_hr^{(k)}$. In the $A_h$ inner product with $p^{(k-2)}$, the first term is zero and $-\tilde\alpha_k\langle p^{(k-2)},A_h^2r^{(k)}\rangle$ remains.

Here I almost assumed that directions conjugate under $A_h$ would still be conjugate under $A_h^2$. When two channels have gains 1 and 2, their contributions can cancel exactly. Pass through once more and the gains become 1 and 4. To decide the sign, we have to go back to CG itself. Use the symmetry of $A_h$ to move one $A_h$ onto the old direction,

$$
\begin{aligned}
\langle p^{(k-2)},A_h^2r^{(k)}\rangle
&=\frac{\langle r^{(k-2)}-r^{(k-1)},A_hr^{(k)}\rangle}{\alpha_{k-2}}\\
&=-\frac{\langle p^{(k-1)},A_hr^{(k)}\rangle}{\alpha_{k-2}}\gt 0.
\end{aligned}
$$

The last step expands the two old residuals with $r^{(i)}=p^{(i)}-\beta_{i-1}p^{(i-1)}$ (and $r^{(0)}=p^{(0)}$), which is where the zeros in the first row of the table are used. Multiply back the $-\tilde\alpha_k$ outside, and the result is negative.

For the general case I thought of induction. Again we expand the new direction first and then move one $A_h$ onto the old one. The step still missing was to **prove the zeros to the right of the negative sign along with it**. Write $v^{(n)}=\tilde p^{(k+n)}$ and $m=k-1-n$. Assume that every row from the first to the current one follows the pattern in the table. The current row then has $\langle v^{(n)},A_hp^{(m)}\rangle\lt0$, and $\langle v^{(n)},A_hp^{(i)}\rangle=0$ for $i\lt m$.

Eliminating the residual twice from the CG updates gives

$$
v^{(n+1)}=(1+\tilde\beta_{k+n})v^{(n)}
-\tilde\beta_{k+n-1}v^{(n-1)}
-\tilde\alpha_{k+n}A_hv^{(n)}.
$$

When $i\lt m$, the $A_h$ inner products of the first two terms with $p^{(i)}$ are both zero. In the third term, move one $A_h$ to the right and substitute

$$
A_hp^{(i)}=\frac{r^{(i)}-r^{(i+1)}}{\alpha_i}
=\frac{(1+\beta_i)p^{(i)}-\beta_{i-1}p^{(i-1)}-p^{(i+1)}}{\alpha_i}.
$$

When $n=0$ or $i=0$, leave out the term with $v^{(-1)}$ or $p^{(-1)}$, respectively. Among the old directions, only the term with $p^{(i+1)}$ has to stay,

$$
\langle v^{(n+1)},A_hp^{(i)}\rangle
=\frac{\tilde\alpha_{k+n}}{\alpha_i}\,\langle v^{(n)},A_hp^{(i+1)}\rangle
\qquad(0\leq i\lt m).
$$

The ratio of step lengths is positive. With $i=m-1$ we read the negative number of the previous row. Further to the right, we read only zeros of the previous row. This takes us from one row to the next.

The result was later checked against the 1952 [original paper on conjugate gradients](https://nvlpubs.nist.gov/nistpubs/jres/049/6/v49.n06.a08.pdf#page=6) by Hestenes and Stiefel. For the search direction written as a weighted sum of past residuals, see equation (5:2) on page 414. For the three-term recurrence used above to eliminate the residuals, see equation (5:7b) on the next page.

</details>

This table tells me which directions lose their conjugacy to the old ones after a restart. It does not tell me how far a negative number is from zero, let alone how many more steps that number costs on the way to the stopping line. The actual switch also went back to the double-precision input and recomputed the residual.

Back on the grid with 128 cells per side, I used to spend 289 steps waiting for the residual to fall to $10^{-8}$. Now, looking only at the divergence, double precision stops after 182. With 512, starting from a potential that already has 572 steps behind it, why is the road that remains as long as the one from zero? For now I just note down these 843 steps.

*These experiments are recorded in Study 10, December 7–20, 2026, and four pages of my handwritten notes are attached at the end. The original projection and CG code, the flux estimate, the idea of checking whether updates are actually written back, the use of the divergence plateau to switch precision, and the choice of the stopping line come from my own experiments. Codex introduced the reference that accumulates the same increments separately in double precision. Claude generated the reference data, explained the discretization error and the stability argument, wrote the diagnostic and mixed-precision scripts, and tried out the slope window and ratio. I calculated the mean square of a single rounding error, and derived the accumulation and extreme-value estimates with guidance from Codex. In the section on restarting, the first two pairs of inner products were worked out in discussion. I proposed the mirrored pairing and the idea of induction, and Codex completed the induction proof with the zeros included. Codex also corrected details of precision and statistics in the original program, reran the checks, and organized the write-up. GPT and I worked together on Section 4, from the three velocity fields through the accumulated single-precision error to the stopping line and the restart. During review, Claude recomputed every number except the timings, checked the error floor with a discrete cosine transform, and redrew the four data figures.*

## Handwritten notes {#handwritten-notes}

<details>
<summary>Open the four pages</summary>

[![First page, from the provisional velocity to the pressure Poisson equation, followed by the residual, search direction, step length, and updates of conjugate gradients.](/notes/systems/poisson-to-ns/solve-budget/handwritten-cg.jpg)](/notes/systems/poisson-to-ns/solve-budget/handwritten-cg.jpg)

[![Second page, placing three velocity fields side by side and expanding from the half-cell difference to the discrete projection operator.](/notes/systems/poisson-to-ns/solve-budget/handwritten-projection-error.jpg)](/notes/systems/poisson-to-ns/solve-budget/handwritten-projection-error.jpg)

[![Third page. The upper half estimates the gains of two operators from the orthogonal projection and the smallest nonzero eigenvalue. The lower half goes from single-precision addition to the gain of the five-point Laplacian.](/notes/systems/poisson-to-ns/solve-budget/handwritten-stability-rounding.jpg)](/notes/systems/poisson-to-ns/solve-budget/handwritten-stability-rounding.jpg)

[![Fourth page, from the cross term of two rounding errors to many accumulated steps, and then from the probability at one cell to the median of the maximum over the grid.](/notes/systems/poisson-to-ns/solve-budget/handwritten-rounding-model.jpg)](/notes/systems/poisson-to-ns/solve-budget/handwritten-rounding-model.jpg)

</details>
