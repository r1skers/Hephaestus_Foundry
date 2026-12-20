---
date: '2026-12-02T00:00:00+09:00'
draft: false
title: 'Projection on a Staggered Grid: When Does the Pressure Residual Equal the Velocity Divergence?'
summary: 'Put pressure at cell centers and velocities on faces, and the two measurements that separated in Study 02 agree at every sweep. Why does one Jacobi update reach tolerance while the other leaves a checkerboard?'
description: 'Build the discrete divergence, gradient, and five-point Laplacian from three MAC-grid arrays. Use a closed-box projection to test wall reflections, two Jacobi updates, and conjugate gradients.'
tags: ["PDE", "Numerical Methods", "Projection Method"]
categories: ["Notes"]
series: ["Poisson to Navier-Stokes"]
note_kind: "research"
weight: 8
---

## 1. Objective {#objective}

In [Study 02, The Projection Step](/en/notes/systems/poisson-to-ns/projection-step/), we traced a divergence plateau to its source. On a grid with 32 cells per side, the Poisson residual fell below $10^{-8}$, yet the divergence of the corrected velocity stayed at $0.04745$. Following the calculation along $x$ showed why. Taking two centered differences on the same nodes reaches $i-2$ and $i+2$. The solver's Laplacian uses the immediate neighbors $i-1$ and $i+1$.

This time we keep the box and the test field but change where we sample the fields. The pressure-correction potential moves from nodes to cell centers, and each velocity component sits on the face halfway between adjacent centers. Does that half-cell shift make the pressure residual and the velocity divergence agree **at every sweep**? A second question comes from solving the same Poisson equation two ways. Why does one Jacobi update reach tolerance while the other is still flipping signs after 200,000 sweeps?

## 2. Methods {#methods}

### 2.1 Draw nine cells. How large are the three arrays? {#three-arrays}

Divide the unit square into $N\times N$ cells of width $h=1/N$. Start by drawing a $3\times3$ grid on paper. Put the pressure-correction potential $\Phi$ at each cell center, a horizontal $U$ arrow on each vertical face, and a vertical $V$ arrow on each horizontal face. As in Study 02, capital letters denote grid values. Follow one row from the left wall to the right. It passes three centers and four vertical faces. That fourth face accounts for the $+1$ in the array shape. This arrangement is called a MAC staggered grid.

| Array | Stores | NumPy shape | Physical location of index $(i,j)$ |
|---|---|---|---|
| `u` | $U$ | $(N+1,N)$ | Center of a vertical face, $(ih,(j+\tfrac12)h)$ |
| `v` | $V$ | $(N,N+1)$ | Center of a horizontal face, $((i+\tfrac12)h,jh)$ |
| `phi` | $\Phi$ | $(N,N)$ | Cell center, $((i+\tfrac12)h,(j+\tfrac12)h)$ |

On paper $U$ has three rows and four columns. In the code, `indexing="ij"` makes $x$ the first index, so `u.shape == (4, 3)`. Within one array, increasing an index by one moves a distance $h$. Across arrays, the same index can refer to points half a cell apart. For example, `u[0,j]` is on the left wall, whereas `phi[0,j]` is $h/2$ inside it. The walls are impermeable. Set `u[0,:]`, `u[-1,:]`, `v[:,0]`, and `v[:,-1]` to zero and keep those normal velocities at zero throughout the correction.

<details>
<summary>Open my sketch and follow the two faces of one cell</summary>

[![Handwritten sketch of a three-by-three staggered grid, the sampling points for divergence and gradient, and three ways to fill the ghost cell outside the left wall.](/notes/systems/poisson-to-ns/staggered-grid/handwritten-mac-projection.jpg)](/notes/systems/poisson-to-ns/staggered-grid/handwritten-mac-projection.jpg)

Look at the bottom-left cell. Its left arrow sits on the wall, and its right arrow sits between two cell centers. Both arrows enter the divergence of this cell. To find the pressure gradient at the right arrow, read the two cell centers on either side of it. The lowercase $u$, $v$, and $\phi$ in the sketch correspond to $U$, $V$, and $\Phi$ in the text.

</details>

### 2.2 From face velocities to cell centers, and from cell centers back to faces {#operators}

Start with the net flow out of one cell. The outward flux through its right face is $U_{i+1,j}h$, and the inward flux through its left face is $U_{i,j}h$. Their difference divided by the cell area $h^2$ gives the $x$ contribution to the divergence. The top and bottom faces give the $y$ contribution. To correct the velocity on an interior vertical face, take $\Phi$ at the center on its right, subtract $\Phi$ at the center on its left, and divide by the distance $h$ between them. The same check works for both operations. **The midpoint of the two samples must be exactly where the result is stored.**

```python
def divergence(u, v, h):
    return (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h

def gradient(phi, h):
    N = phi.shape[0]
    gx = np.zeros((N + 1, N))
    gy = np.zeros((N, N + 1))
    gx[1:N, :] = (phi[1:, :] - phi[:-1, :]) / h
    gy[:, 1:N] = (phi[:, 1:] - phi[:, :-1]) / h
    return gx, gy
```

Call these operators $D_h$ and $G_h$. To measure the Poisson residual independently, implement a five-point Laplacian $L_h$ on the cell centers. If a cell has $n$ neighbors inside the box and their values sum to $S$, then $L_h\Phi=(S-n\Phi)/h^2$. An interior cell has $n=4$, a cell touching one wall has $n=3$, and a corner cell has $n=2$. The code can count them directly. Pad an array of ones with zeros and sum the four neighbors. The result gives $n$ at every cell, the `neighbor_count` array in `mac.py`.

### 2.3 Project the same test field using two Jacobi updates {#projection}

As in Study 02, take $\mathbf u^*=\mathbf u_s+\nabla\psi$, where $\mathbf u_s=(\partial_y\chi,-\partial_x\chi)$, $\chi=\sin(2\pi x)\sin(2\pi y)$, and $\psi=\cos(\pi x)\cos(\pi y)$. Sample each component on its own faces to obtain $\mathbf U^*=(U^*,V^*)$. The flow $\mathbf u_s$ is already divergence-free because its two mixed derivatives cancel. The added velocity $\nabla\psi$ is what we want the projection to remove. This gives us a second check alongside divergence. We can compare the corrected velocity directly with the known divergence-free field.

The projection has three steps. Compute $f_h=D_h\mathbf U^*$, solve $L_h\Phi=f_h$, and correct the velocity with $\mathbf U^{(k)}=\mathbf U^*-G_h\Phi^{(k)}$. In the sum of $f_h$ over the box, each interior face carries flow out of one cell and into the next, and the wall fluxes vanish. Thus $h^2\sum f_h=0$, the compatibility condition for the Neumann problem. Adding a constant to $\Phi$ leaves its gradient unchanged. Study 02 used the negative Laplacian $A_h$ and wrote the equation as $A_h\Phi=-D_h\mathbf U^*$. Here the exercise and the sketch use $L_h$ directly. For a given discrete equation and iterate, switching between these conventions reverses the sign of the residual and preserves its magnitude. We use $r^{(k)}=f_h-L_h\Phi^{(k)}$ below.

Start from $\Phi^{(0)}=0$ and compare two Jacobi updates in double precision. Both read only the old iterate $\Phi^{(k)}$. In the cellwise formulas below, $\Phi$ is the old value of the cell being updated and $f_h$ is its source. As in Section 2.2, $n$ counts its neighbors inside the box (four in the interior, three beside one wall, two in a corner), and $S$ sums their old values. A uses these neighbors and divides by $n$. B adds one layer of ghost cells outside the walls. Each missing neighbor contributes a copy of the old value $\Phi$, so the four values sum to $S+(4-n)\Phi$. B then divides by four.

$$
\Phi_{\rm new}^{\rm A}=\frac{S-h^2f_h}{n},
\qquad
\Phi_{\rm new}^{\rm B}=\frac{S+(4-n)\Phi-h^2f_h}{4}.
$$

At each sweep, record $\max|r^{(k)}|$ and $\max|D_h\mathbf U^{(k)}|$ over all cell centers. Compute the second quantity by taking fresh differences of the two corrected velocity arrays. Stop when the maximum absolute residual falls below $10^{-8}$ or when the run reaches 200,000 sweeps.

## 3. Results {#results}

### 3.1 If the two measurements agree, why is there still a plateau? {#residual-and-divergence}

[![Left panel shows the cell-centered potential and face velocities. Right panel compares the divergence after correction on 32 cells per side for Study 02 and for the two staggered-grid Jacobi updates.](staggered-grid-projection.en.png)](staggered-grid-projection.en.png)

Follow the three curves in the right panel. The gray curve is from Study 02. The pressure solve reached tolerance, yet the velocity divergence leveled off at $0.04745$. On the staggered grid, the divergence for A also levels off, this time **together with its own Poisson residual**, at $0.01994$. With B, both measurements fall below $10^{-8}$ on sweep 4,434. The plateau in Study 02 appeared when we corrected the velocity. For A here, we can already see it in the Poisson iteration.

| Cells per side $N$ | Divergence plateau in Study 02 | Maximum absolute residual for A after 200,000 sweeps | Stopping sweep for B (reference) |
|---:|---:|---:|---:|
| 16 | 0.1884 | 0.08291 | 1,103 |
| 32 | 0.04745 | 0.01994 | 4,434 |
| 64 | 0.01188 | 0.004898 | 17,758 |
| 128 | 0.002972 | 0.001214 | 71,054 |

On all four grids, the two measurements for each update agree to within $10^{-11}$ throughout the reference record. Running the exercise implementation in `mac.py` gives **71,055** sweeps for B on 128 cells per side. The reference code sums only neighbors inside the box and subtracts $n\Phi$. The implementation in `mac.py` first fills the missing neighbors with the cell's own value and then subtracts $4\Phi$. The expressions agree in exact arithmetic. Changing this order of operations in double precision reproduces the one-sweep difference at the stopping threshold.

### 3.2 What happens if the pressure operator uses `reflect` at the wall? {#shifted-mirror}

Keep the velocity correction and change only the pressure operator's padding from `symmetric` to `reflect`. To isolate the effect, solve the modified equation directly with a discrete cosine transform, then check the velocity with `gradient` and `divergence` from Section 2.2. On the $16\times16$ grid, the modified Poisson equation has a residual of order $10^{-13}$, yet the magnitude of the divergence in a corner cell is **9.76**. Separate the measurements by location to see where the discrepancy comes from.

| Cells per side $N$ | Maximum absolute divergence along one wall (corners excluded) | Maximum absolute divergence in the four corner cells |
|---:|---:|---:|
| 16 | 4.7662 | 9.7591 |
| 32 | 4.8949 | 9.8419 |
| 64 | 4.9251 | 9.8627 |
| 128 | 4.9324 | 9.8679 |

The differences still cancel in the interior. In these runs the peak along a single wall approaches $\pi^2/2$, and the corner peak approaches $\pi^2$. When the maximum includes the cells next to the walls, the discrepancy persists under refinement.

## 4. Discussion {#discussion}

### 4.1 Why does the residual equal the divergence in every cell? {#cellwise-identity}

Fix $j$ and choose an interior cell. First find the pressure gradients on its two vertical faces. Then subtract the left gradient from the right. Write $D_x$ and $G_x$ for the $x$ parts of $D_h$ and $G_h$. Keeping both divisions by $h$ visible gives

$$
(D_xG_x\Phi)_{i,j}
=\frac{(\Phi_{i+1,j}-\Phi_{i,j})-(\Phi_{i,j}-\Phi_{i-1,j})}{h^2}
=\frac{\Phi_{i+1,j}-2\Phi_{i,j}+\Phi_{i-1,j}}{h^2}.
$$

Now do the same calculation beside the left wall. The normal gradient on the left face is zero. The usual difference on the right face leaves $(\Phi_{1,j}-\Phi_{0,j})/h^2$. Starting instead from $L_h$, the wall lies halfway between the ghost at $x=-h/2$ and the first center at $x=h/2$. Mirroring sets $\Phi_{-1,j}=\Phi_{0,j}$ and gives exactly the same expression. At a corner there is one missing neighbor in each direction, and the normal gradients on both wall faces vanish. Thus $D_hG_h=L_h$ holds cell by cell, including the walls and corners. For any iterate $\Phi^{(k)}$,

$$
D_h\mathbf U^{(k)}=D_h(\mathbf U^*-G_h\Phi^{(k)})=f_h-L_h\Phi^{(k)}=r^{(k)}.
$$

This explains why the two histories stay together even when A stalls. The identity holds for every $\Phi^{(k)}$, at any stage of the solve. With this article's sign convention, the corresponding relation on the node grid in Study 02 was $D_h\mathbf U^{(k)}=r^{(k)}+(L_5-D_hG_h)\Phi^{(k)}$, where $L_5$ is the five-point Laplacian on that grid. Moving the velocities to the faces gives $L_h=D_hG_h$, so the extra term vanishes.

<details>
<summary>Once the divergence checks out, how accurate are the potential and the velocity?</summary>

The divergence-free part of this particular test field has a useful property. Sample $\mathbf u_s$ on the faces and apply $D_h$. Both directional differences pick up the same trigonometric factor and cancel in exact arithmetic. We can also work out the gradient on each face. Let $\psi_h$ be $\psi$ sampled at the cell centers and set $a=\sin(\pi h/2)/(\pi h/2)$. Then $G_h\psi_h=a\,(\nabla\psi)_{\rm face}$, where the gradient on the right is sampled on the interior faces. The zero-mean discrete solution $\Phi_\infty=\psi_h/a$ therefore **removes the added gradient exactly** at the velocity samples.

Check the two quantities separately. At $N=32$, $\max|\Phi_\infty-\psi_h|$ is about $4.01\times10^{-4}$. At $N=64$, it falls to $1.00\times10^{-4}$, consistent with second-order error. Now use $\Phi_\infty$ directly in the velocity correction and compare with $\mathbf u_s$ sampled on the faces. The largest absolute error in either component is about $1.1\times10^{-14}$ and $2.6\times10^{-14}$ on the two grids, respectively. The cancellation relies on the trigonometric functions chosen for this experiment. Stopping the iteration at a finite tolerance also leaves some solver error in the velocity.

</details>

### 4.2 How can one layer of ghost cells change the equation? {#ghost-cells}

Fix $j$ and look along $x$ from the left wall. Call the values at the first two cell centers $\Phi_0$ and $\Phi_1$, and the ghost value outside the wall $\Phi_{-1}$. In both rows of the figure, the wall is at $x=0$ and the ghost is at $-h/2$. Follow each arrow from the cell being copied to the ghost. The midpoint between the two ends of the arrow locates the mirror.

[![In the top row, symmetric copies Φ₀ from the first cell into the ghost and the mirror lies on the wall. In the bottom row, reflect copies Φ₁ from the second cell into the same ghost and the mirror lies at the first cell center.](cell-centered-ghost-mirror.en.svg)](cell-centered-ghost-mirror.en.svg)

Reading the three values from left to right, the second difference in $x$ at the first cell is $(\Phi_{-1}-2\Phi_0+\Phi_1)/h^2$. Substitute the ghost value $\Phi_{-1}$ from each row.

- In the top row, `symmetric` sets $\Phi_{-1}=\Phi_0$. The two values across the wall agree, so the normal difference there is zero. The second difference in the first cell becomes $(\Phi_0-2\Phi_0+\Phi_1)/h^2=$ $(\Phi_1-\Phi_0)/h^2$.
- In the bottom row, `reflect` sets $\Phi_{-1}=\Phi_1$, shifting the mirror half a cell inward. The second difference becomes $(\Phi_1-2\Phi_0+\Phi_1)/h^2=$ $2(\Phi_1-\Phi_0)/h^2$. The same difference between neighboring cells is counted twice.

| Ghost fill | Jacobi divisor | Effect at the first cell beside the left wall |
|---|---|---|
| `symmetric` copies the cell itself | 4 | The wall-normal difference vanishes. This gives update B. |
| Zero as a placeholder | Number of neighbors inside the box | Only actual neighbors contribute. This gives update A, with the same fixed-point equation as B. |
| Zero | 4 | Fixes the value at the ghost center. Even a nonzero constant field acquires a difference at the wall. |
| `reflect` copies the second cell | 4 | The mirror shifts by half a cell. The second difference normal to the left wall becomes $2(\Phi_{1,j}-\Phi_{0,j})/h^2$. |

In the third row, it matters where the zero is imposed. The wall is halfway between the ghost center and the first cell center. To make a linear interpolation vanish *at the wall*, the ghost must carry the negative of the first cell's value. Setting the ghost itself to zero pins the potential half a cell outside the box.

In the last row, the first cell gives the second cell twice the weight that the second gives back. The resulting matrix loses symmetry in the ordinary inner product. Its compatibility condition changes too. The right-hand side must have zero weighted sum, with weights $1,1/2,1/4$ in the interior, beside one wall, and at a corner. The cosine right-hand side happens to satisfy this condition as well, so the shifted-mirror equation can be solved accurately. But when we take that solution back to the velocity faces, $G_h$ still assigns zero normal gradient at the left wall. The resulting $D_hG_h$ cannot reproduce the doubled second difference. That accounts for the small residual and the large wall divergence in Section 3.2.

### 4.3 If A and B solve the same equation, why does the checkerboard persist only in A? {#checkerboard}

Subtract a discrete solution from the current iterate to form the error $e$. The fixed source term cancels in the error update. Consider the checkerboard $e_{ij}=a(-1)^{i+j}$, with adjacent cells taking the values $+a$ and $-a$. Follow one Jacobi sweep in the figure. Start at the dark $+a$ cell in each panel and read the old values above, below, to the left, and to the right. The dashed orange squares are the ghosts supplied by B.

[![One Jacobi sweep on a checkerboard error. An interior cell has four neighbors of value −a, so both updates give −a. A also gives −a beside a wall and at a corner. B copies +a into each missing neighbor, giving −a/2 beside one wall and zero at a corner.](checkerboard-jacobi-step.en.svg)](checkerboard-jacobi-step.en.svg)

Start with the middle panel. A counts three neighbors and takes their average, $(-a-a-a)/3=-a$. B copies the cell's own $+a$ across the left wall and gets $(-a-a-a+a)/4=-a/2$. In the right panel the corner cell supplies one $+a$ ghost at the left wall and another at the bottom wall. B's average is $(-a-a+a+a)/4=0$. Starting at a $-a$ cell reverses all the signs.

Across all three panels, A flips the sign at every cell. The next sweep flips the entire board back. The corresponding residual component $-L_he$ has magnitude $2n|a|/h^2$ at each cell, in the ratio $4:3:2$ for the interior, a single wall, and a corner. Its sign flips but its magnitude persists, producing the plateau in the maximum absolute residual. With B, just one sweep gives different amplitudes at the three locations.

Why could a mirror on the node grid in Study 02 extend the alternating signs right through the wall? Follow a single row in the next figure. The vertical line marks the left wall, filled dots are array values, open circles are padded ghosts, and the dashed line extends the sampled function outside the box. The left column gives a smooth cosine for comparison. It is even about the wall, so both grids, each with its own mirror rule, put the open circle on the curve.

[![Both smooth cosines in the left column agree with their mirrored ghost values. On the right, the node-grid ghost lies on the checkerboard curve. Half a cell outside the cell-centered grid the curve takes −1, while the padded ghost takes +1.](ghost-mirror-continuation.en.svg)](ghost-mirror-continuation.en.svg)

For the right column, set the checkerboard amplitude to $a=1$. The top-right nodes start on the wall, and their alternating values can be written as $\cos(\pi x/h)$. Padding with `reflect` copies the $-1$ at $x=h$ to $x=-h$, continuing the pattern. In the bottom-right panel the first cell center is at $h/2$. The alternating sequence again starts at $+1$, now sampled from $\sin(\pi x/h)$. At $-h/2$ the dashed curve gives $-1$, while `symmetric` copies the $+1$ from $h/2$. The orange open circle sits two units above the curve.

Using `reflect` on the cell-centered grid would copy the opposite sign from the second cell. All four neighbors of a $+a$ cell would then be $-a$, so even a corner would flip at full amplitude. With the mirror in its correct position, we can express B in terms of A to see how far each cell moves in one sweep.

$$
\Phi_{\rm new}^{\rm B}
=\left(1-\frac n4\right)\Phi+\frac n4\,\Phi_{\rm new}^{\rm A}
=\Phi+\frac{h^2}{4}(L_h\Phi-f_h).
$$

B takes the full A step in the interior, $3/4$ of it beside one wall, and half of it at a corner. The last equality connects this update to the [heat equation in Study 04](/en/notes/systems/poisson-to-ns/time-stepping/). If the iteration advances $\partial_\tau\Phi=L_h\Phi-f_h$ in an auxiliary time, B is a forward Euler step of size $h^2/4$. Another option is to keep A's divisor and take a fixed fraction $\omega$ of its update everywhere. The checkerboard multiplier becomes $1-2\omega$. At $\omega=0.8$ each sweep reverses the sign and retains 60% of the amplitude. This damped version of A reaches the same tolerance in **1,215** and **5,209** sweeps on 16 and 32 cells per side, respectively.

<details>
<summary>Why does doubling the grid resolution roughly quadruple B's sweep count?</summary>

Now take a smooth pattern. Use $\psi_h$ from Section 4.1, with $\psi_{h,ij}=\cos(\pi x_i)\cos(\pi y_j)$ at the cell centers $x_i,y_j$. Along one direction, the two neighbors sum to $2\cos(\pi h)$ times the center value. Adding both directions and dividing by four shows that B multiplies this mode by $\cos(\pi h)$ at each sweep. The cosine is even about the physical wall, so the mirror preserves the calculation at the boundary. In exact arithmetic the initial residual in this test consists entirely of this mode. This gives the following estimate for the number of sweeps.

$$
K\approx\frac{\ln(\lVert r^{(0)}\rVert_\infty/10^{-8})}{-\ln\cos(\pi h)}.
$$

On a fine grid the denominator is approximately $\pi^2h^2/2$, so $K$ grows as $N^2$. Substituting the initial residual for each grid and rounding up gives 1,103, 4,434, 17,758, and 71,054, exactly the reference counts in the table. The extra sweep in `mac.py` on 128 cells per side comes from the roundoff near the threshold discussed in Section 3.1. In Study 02 the wall ran through a node, where `reflect` also extended this cosine correctly. That explains why its Poisson solve took almost the same number of sweeps as B here.

</details>

### 4.4 Does CG need the weights from Study 03? {#conjugate-gradients}

Take only the normal velocities on interior faces as unknowns. The zero normal velocities fixed at the walls drop out. For a face between two cells, its velocity enters the two divergences with opposite signs. The gradient on that same face takes the difference of the two cell-center values. It follows that $D_h=-G_h^{\mathsf T}$ in the ordinary inner product. Writing the negative Laplacian as $A_h=-L_h$, as in the first three studies, gives

$$
A_h=G_h^{\mathsf T}G_h,\qquad
\Phi^{\mathsf T}A_h\Phi=\|G_h\Phi\|_2^2.
$$

The expression on the right is the sum of squared gradients over all interior faces. It vanishes only when every pair of adjacent centers has the same $\Phi$, leaving a constant throughout the box. Fixing the mean potential at zero makes $A_h$ symmetric positive definite on the resulting subspace. In the [node-grid box of Study 03](/en/notes/systems/poisson-to-ns/conjugate-gradient/), the weights depended on position. Here each center represents the same area, so conjugate gradients (CG) can use the ordinary dot product. We can evaluate $A_h$ using either A's sum over neighbors inside the box or B's mirrored ghosts. For a diagonal preconditioner, the actual diagonal entry of $A_h$ is $n/h^2$.

Why does CG need only **one step** in this test? Starting from $\Phi^{(0)}=0$ to solve $A_h\Phi=-f_h$, the initial residual and search direction are both $b=-f_h$. The cosine in Section 4.3 is also an eigenvector of $A_h$. If $A_hb=\lambda b$, the first CG step has length $\alpha_0=1/\lambda$ and gives $\Phi=b/\lambda$. All four grids reach tolerance on that first step. A right-hand side containing many frequencies gives a different picture. Draw standard normal values with `np.random.default_rng(42)` and subtract their grid mean to obtain $f_h$. Restart the generator at seed 42 for each grid and keep the same $10^{-8}$ maximum absolute residual tolerance. On 16, 32, 64, and 128 cells per side, CG takes **65, 134, 269, and 521** steps, roughly doubling when the resolution doubles.

Returning to the question that Study 02 left open, the two measurements tell us where to look when a projection stalls. When A stalls on the checkerboard, the divergence recomputed from the corrected velocities still matches the Poisson residual. That points to the iteration. With `reflect` at a cell-centered wall, the pressure solve can reach nearly roundoff accuracy while the recomputed divergence peaks in the corners. In that case, check which two points the wall gradient and the Laplacian each use.

*Based on my notes for Study 08, November 19 to December 2, 2026. The grid layout, the derivation along one coordinate, and the relation between A and B at the wall come from my sketch and notes. The reference curves come from the exercise data generated by Claude, whose explanations also informed the discussion of cosine modes and CG. Codex organized the write-up and used the original discrete operators to check the shifted mirror, the velocity and potential errors in the test field, fixed damping, and the random right-hand side. GPT and I worked together on Section 4, from the cellwise residual–divergence identity through ghost cells and checkerboards to ordinary CG.*
