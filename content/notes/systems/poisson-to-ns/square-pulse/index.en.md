---
date: '2026-12-07T00:00:00+09:00'
draft: false
title: 'A Square Pulse on a Ring: Why Does the Peak Rise Above 1 as the Error Falls?'
summary: 'Swap the Gaussian pulse of Study 05 for a square one, and the first step with the same Lax–Wendroff weights turns a 1 into 1.125. Work through two steps at the edge, follow the height and position of the peak on four grids, then limit the flux correction near the jumps.'
description: 'Compare upwind, Lax–Wendroff, and the van Leer limiter on a periodic ring. Track the overshoot of a square pulse, the width of its oscillations, and the discrete L¹ error after one lap.'
tags: ["PDE", "Numerical Methods", "Advection"]
categories: ["Notes"]
series: ["Poisson to Navier-Stokes"]
note_kind: "research"
weight: 9
---

## 1. Objective {#objective}

In [Study 05](/en/notes/systems/poisson-to-ns/advection/), the Lax–Wendroff scheme (LW from here on) carried a Gaussian pulse once around a 128-node ring. Its peak-height error was only about $1/21$ of the upwind error. That run left a loose end. The initial pulse was positive everywhere, yet the LW minimum came out at $-0.0077$.

This time we keep the ring, the speed, and the weights, and replace the Gaussian with a square pulse that takes only the values 0 and 1. The exact solution only moves to the right and never leaves $[0,1]$. Whenever a value above 1 or below 0 appears, we can follow the edge and find the node and the step that produced it.

The experiment asks three questions. How does the overshoot first appear? Why does the error after a full lap shrink on finer grids while the peak still exceeds 1? If we add less of the LW correction near a jump, can we stay within both bounds and still smear the pulse less than upwind does?

## 2. Methods {#methods}

### 2.1 How do we carry the pulse around, and how do we measure the error? {#setup}

We solve the one-dimensional linear advection equation $u_t+c\,u_x=0$. The ring has length 1 and $c=1$. The $N$ nodes are at $x_j=jh$ with $h=1/N$, and the two ends join periodically. The initial value is 1 where $0.25\le x_j\lt0.75$ and 0 elsewhere. With the Courant number fixed at $\nu=c\Delta t/h=0.5$, the signal moves half a cell to the right per step and returns to its starting point after exactly $2N$ steps. The four grids have $N=128,256,512,1024$, and every run uses double precision.

After one lap the exact solution is the initial array $U^{(0)}$. For the final numerical solution, record the maximum, the minimum, and the discrete $L^1$ error

$$
E_1=h\sum_{j=0}^{N-1}\left|U_j^{(2N)}-U_j^{(0)}\right|.
$$

The first two say how high and how low the solution gets. $E_1$ adds up the area between the numerical and exact solutions around the whole ring. A tall, narrow spike can affect these two kinds of measurement very differently.

### 2.2 Which values do upwind and LW read at the same node? {#update-weights}

At node $j$, the new value comes from the old array. The table gives all the weights for $\nu=0.5$. `np.roll(u, 1)` supplies the left neighbor and `np.roll(u, -1)` the right one, so the same rule also works at both ends of the array.

| Scheme | Left neighbor $U_{j-1}$ | Center $U_j$ | Right neighbor $U_{j+1}$ |
|---|---:|---:|---:|
| Upwind | $1/2$ | $1/2$ | $0$ |
| LW | $3/8$ | $6/8$ | $-1/8$ |

Both rows sum to 1, so a constant plateau keeps its value after an update. The difference between the schemes only shows at the edge of a plateau. I first run each of them for a full lap. On 256 nodes I then add a second comparison, where the differences on the two sides of node $j$ decide how much of the LW correction goes into the interface between nodes $j$ and $j+1$.

## 3. Results {#results}

### 3.1 The edges are sharper. How high is the overshoot? {#after-one-lap}

[![Left panel shows the square pulse after one lap on 256 nodes. Upwind spreads out both steps, and LW oscillates beside the two jumps. Right panel compares the maximum after one lap on four grids.](square-pulse-one-revolution.en.png)](square-pulse-one-revolution.en.png)

Start at the falling edge, $x=0.75$, in the left panel. The blue upwind curve leaves 1 early and slopes down. The orange LW curve squeezes the transition into a narrower stretch, but first it rises to a peak. At the rising edge, $x=0.25$, there is a matching dip below 0.

| Nodes $N$ | Upwind max | Upwind min | Upwind $E_1$ | LW max | LW min | LW $E_1$ |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.9999 | 0.0001 | 0.0996 | 1.2257 | −0.2257 | 0.0685 |
| 256 | 1.0000 | 0.0000 | 0.0705 | 1.2352 | −0.2352 | 0.0451 |
| 512 | 1.0000 | 0.0000 | 0.0499 | 1.2419 | −0.2419 | 0.0299 |
| 1024 | 1.0000 | 0.0000 | 0.0353 | 1.2480 | −0.2480 | 0.0197 |

LW has a smaller $E_1$ than upwind on all four grids. Within the LW columns, going from 128 to 1,024 nodes lowers $E_1$ from $0.0685$ to $0.0197$, while the part of the peak above 1 grows from $0.2257$ to $0.2480$. The upwind columns are rounded to four decimal places. On 256 nodes, for example, the actual minimum is about $1.34\times10^{-8}$.

### 3.2 How steep an edge can we keep by limiting the flux correction? {#limiter-results}

The comparison includes two ways to limit the correction. The hard switch chooses between upwind and the full LW correction according to whether adjacent differences have the same sign. Van Leer also adjusts the amount of correction according to the ratio of the slopes on the two sides. Section 4.3 describes both. My prediction for van Leer, written in the study notes, was that after one lap the solution would still be within $[0,1]$ and its error would be smaller than upwind's. The table fixes $N=256$, and every method runs for 512 steps.

| Scheme | Minimum | Maximum | $E_1$ |
|---|---:|---:|---:|
| Upwind | $1.34\times10^{-8}$ | 0.9999999866 | 0.07049 |
| LW | −0.23524 | 1.23524 | 0.04507 |
| Hard switch | −0.07368 | 1.07368 | 0.02556 |
| van Leer | $1.46\times10^{-36}$ | 1 | 0.01699 |

The hard switch reduces the overshoot but still leaves the range. In this experiment van Leer stays inside it, with an $E_1$ about **76%** lower than upwind's. Look at the falling edge in the figure below. Upwind spreads the step into a gentle slope. The van Leer curve stays close to a height of 1 for longer, then comes down to 0 over a shorter distance.

[![The falling edge after one lap on 256 nodes. Top panel compares the exact square pulse with upwind, LW, and van Leer. Bottom panel zooms in near height 1 to compare the hard switch with van Leer.](square-pulse-limiter-comparison.en.png)](square-pulse-limiter-comparison.en.png)

## 4. Discussion {#discussion}

### 4.1 Which node produces the first 1.125? {#one-and-two-steps}

At the falling edge, write down six consecutive old values, $1,1,1,0,0,0$, and put a finger on the **last 1**. Upwind reads the left neighbor and the node itself, giving $(1+1)/2=1$. Move right to the first 0 and it gives $(1+0)/2=1/2$. Every new value is the average of two old ones, so a solution that starts in $[0,1]$ stays there.

Put your finger back on the last 1 and use LW this time. Its left, center, and right values are $(1,1,0)$, and the first step gives

$$
\tfrac38\cdot1+\tfrac68\cdot1-\tfrac18\cdot0
=\tfrac98=1.125.
$$

On a plateau of ones, the right neighbor would contribute $-1/8$ and bring the sum back to exactly 1. Here the right neighbor is 0 and that term disappears. At the rising edge, the last 0 reads $(0,0,1)$ and the output is $-1/8$. A single step has already produced both an overshoot and an undershoot.

For a second step, convolve $(3,6,-1)/8$ with itself. Each new value now reads five initial nodes.

| Initial node | $j-2$ | $j-1$ | $j$ | $j+1$ | $j+2$ |
|---|---:|---:|---:|---:|---:|
| Combined weight over two steps | $9/64$ | $36/64$ | $30/64$ | $-12/64$ | $1/64$ |
| Initial values centered on the last 1 | 1 | 1 | 1 | 0 | 0 |

The peak after the second step is therefore $(9+36+30)/64=75/64=1.171875$. We can work out these two steps term by term. To tell how refinement changes the overshoot after a full lap, we also have to account for the total step count $2N$, which grows too.

### 4.2 Why does the peak move closer to the jump without coming down? {#peak-position}

First find where the peak is. Look only at the highest point to the left of $x=0.75$. We can measure its distance to the jump with two rulers.

| $N$ | Peak position | Cells to the jump | Physical distance to the jump |
|---:|---:|---:|---:|
| 128 | 0.6797 | 9 | 0.0703 |
| 256 | 0.7070 | 11 | 0.0430 |
| 512 | 0.7227 | 14 | 0.0273 |
| 1024 | 0.7334 | 17 | 0.0166 |

The peak goes from trailing the jump by 9 cells to trailing it by 17. Counted in cells, it is farther away. Multiply by the cell width, though, and $17/1024$ is much smaller than $9/128$. On a finer grid the oscillations can concentrate in a narrower stretch while the peak still rises well above 1. This also explains how $E_1$ and the maximum can move in opposite directions.

<details>
<summary>Why does the distance in cells grow roughly as the cube root of N? An estimate from the two-step weights</summary>

Two steps correspond to an exact shift of one cell. Take node $j-1$, the one the exact update reads, as the origin, and let $z^k$ stand for the node $k$ places to its right, or to its left for negative $k$. Write the five weights from the previous section as a polynomial in these relative positions, then subtract 1, the coefficient of the exact update. This gives

$$
\frac{9z^{-1}+36+30z-12z^2+z^3}{64}-1
=\frac{(z-1)^3(z-9)}{64z}.
$$

Here $z-1$ takes one difference between adjacent nodes. If the profile needs $\ell$ cells to change appreciably, one difference contributes a factor of about $1/\ell$ and three contribute $1/\ell^3$. The remaining factor is about $-1/8$ when $z\approx1$. One lap contains $N$ two-step blocks, so by this estimate the accumulated deviation from the exact shift is of order $N/\ell^3$.

The Gaussian pulse in Study 05 has a fixed physical width, so $\ell$ grows in proportion to $N$ and the estimate gives $O(N^{-2})$. The jumps of a square pulse come with no prescribed transition width. Work backward and set $N/\ell^3$ to $O(1)$. The scale on which an error of finite amplitude may survive is then $\ell\sim N^{1/3}$ cells, or about $\ell h\sim N^{-2/3}$ in physical width. Dividing the 9, 11, 14, and 17 in the table by $N^{1/3}$ gives ratios between 1.69 and 1.79. The peak can only fall on a node, which rounds its position by up to half a cell, or about 6% at 9 cells. Allowing for that, the ratios are compatible with this scaling. The argument only estimates a scale. Why the peak value still rises slightly across the four grids remains an open question in my notes.

</details>

### 4.3 If LW turns on only where the signs agree, why does step 4 still overshoot? {#flux-limiting}

Start with the simplest switch. Write $\Delta_j^-=U_j-U_{j-1}$ and $\Delta_j^+=U_{j+1}-U_j$, the $\Delta U_j$ and $\Delta U_{j+1}$ of Studies 06 and 07. Where the two differences have the same sign, give the right interface the full LW flux correction. Everywhere else, use upwind. This rule passes the first test. At the last 1 of the initial falling edge the left difference is zero, so the first update leaves it at 1. A few steps later the edge has spread out. At $x=0.75$ the value after step 3 is $0.984375$, only $0.015625$ below the upper bound. Step 4 adds a net amount of about $0.075195$, and the result is $1.059570$. The two differences can share a sign even when one side is nearly flat and the other is steep.

So keep the upwind flux as the base and ask how much correction each interface should get. With $c=1$ in this problem, the flux at the right interface and the conservative update are

$$
F_{j+1/2}=U_j+\tfrac12(1-\nu)\,\phi_j\,\Delta_j^+,\qquad
U_j^{\rm new}=U_j-\nu(F_{j+1/2}-F_{j-1/2}).
$$

Two adjacent nodes share the flux through the interface between them, so whatever one side loses, the other gains. With $\phi_j=0$ the interface uses upwind, and with $\phi_j=1$ it takes the full LW flux. The van Leer version sets $\phi_j=0$ when the two differences have opposite signs or either one is zero. Otherwise, let $r_j=\Delta_j^-/\Delta_j^+$ and set the amount of correction with $\phi_j=2r_j/(1+r_j)$. If the left difference is only a third of the right one, for example, then $r_j=1/3$ and $\phi_j=1/2$, so half of the correction goes in. When the two slopes are equal, $r_j=1$ recovers the full LW flux. When the left side is steeper, $\phi_j$ lies between 1 and 2 and adds more than LW does.

Now we can return to step 4 of the hard switch. Because $\Delta_{j-1}^+=\Delta_j^-$, the update above combines into a single move from the node's own value toward its left neighbor's,

$$
U_j^{\rm new}=U_j-C_j\,\Delta_j^-,\qquad
C_j=\nu\left[1+\frac{1-\nu}{2}\left(\frac{\phi_j}{r_j}-\phi_{j-1}\right)\right],
$$

where $\phi_j/r_j$ also counts as 0 when $\phi_j=0$. As long as $0\le C_j\le1$, the new value lies between the node's old value and its left neighbor's. For upwind, $C_j$ is always $1/2$. After step 3, the three consecutive values starting from the left neighbor of $x=0.75$ are $1,\ 63/64,\ 57/128$. The left difference is $-1/64$ and the right difference is $-69/128$, so $r_j=2/69$. The hard switch still takes $\phi_j=1$, while $\phi_{j-1}$ at the left interface is 0. This gives $C_j=4.8125$, and the move goes far past the left neighbor. Hand the same row of old values to van Leer and we get $\phi_j=4/71\approx0.056$, $C_j\approx0.743$, and a new value of $0.995984$, still below 1.

The same coefficient shows why van Leer stays in bounds for the entire lap. Both $\phi_j$ and $\phi_j/r_j=2/(1+r_j)$ lie between 0 and 2. At $\nu=0.5$, this keeps $C_j$ between $1/4$ and $3/4$. Every new value is a weighted average of the node and its left neighbor, so a solution that starts in $[0,1]$ never leaves.

In Study 05, the negative weight on the right neighbor helped a smooth peak lose less of its height. This time, placing the same set of weights on the last 1 shows where the extra $1/8$ at the peak comes from. Van Leer uses the local slopes to change the weights. My notes still hold a stricter question. Keep the Courant number at $0.5$ and require the three weights to be fixed and nonnegative. Can such a scheme still be second-order accurate, as LW is? I leave that derivation for another time.

*These experiments are recorded in Study 09, December 2–7, 2026. I wrote the update code, derived the one-step and two-step weights, estimated the scale of the oscillations from the shift polynomial, and implemented the limiter. Claude generated the reference data and the figures and helped record the discussions. DeepSeek suggested the van Leer formula. Codex reran the code, checked the numbers in the tables, designed the limiter comparison figure, and organized the write-up. GPT and I worked together on Section 4, from the two-step weights through the overshoot and the scale of the oscillations to flux limiting. During review, Claude added the two paragraphs in Section 4.3 that explain why step 4 overshoots and prove that van Leer stays within bounds.*
