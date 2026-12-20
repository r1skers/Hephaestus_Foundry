---
date: '2026-11-19T00:00:00+09:00'
draft: false
title: 'From Poisson to the Incompressible Navier–Stokes Equations'
summary: 'Starting with pressure in a closed box, this thread explores how projection corrects velocity and how advection and viscosity advance it in time.'
description: 'Once the pressure solve reaches its tolerance, how much divergence remains in the corrected velocity field?'
tags: ["PDE", "Numerical Methods"]
categories: ["Notes"]
series: ["Poisson to Navier-Stokes"]
note_kind: "research"
weight: 1
---

The [self-directed Poisson rewrite](/en/notes/systems/poisson-equation/self-directed-rewrite/) checked the solver against a known solution and tracked its residual. Here that solver becomes part of a time step for incompressible flow. Advection and viscosity give a provisional velocity. A Poisson solve then supplies a gradient that corrects it. Alongside the Poisson residual, we can now measure the divergence of the corrected velocity.

## Reading order

1. **[The pressure equation in a closed box](/en/notes/systems/poisson-to-ns/closed-box-pressure/).** Impose homogeneous Neumann conditions on all four walls and track the Jacobi residual for two problems with known solutions.
2. **[The projection step](/en/notes/systems/poisson-to-ns/projection-step/).** Correct the provisional velocity with the computed gradient. Compare the Poisson residual with the velocity divergence at each iteration.
3. **[From Jacobi to conjugate gradients](/en/notes/systems/poisson-to-ns/conjugate-gradient/).** Keep the same pressure equation and compare how the two solvers converge.
4. **[Time stepping](/en/notes/systems/poisson-to-ns/time-stepping/).** Vary the time step in an explicit heat-equation solver and observe how it represents diffusion.
5. **[Advection around a ring](/en/notes/systems/poisson-to-ns/advection/).** Carry a profile once around a periodic domain with an upwind scheme and see how much of its shape survives.
6. **[A steady boundary layer](/en/notes/systems/poisson-to-ns/boundary-layer/).** Compare centered and upwind differences in a thin layer where advection balances diffusion.
7. **[A Burgers shock](/en/notes/systems/poisson-to-ns/burgers-shock/).** Track the position of the same discontinuity under two discretizations.
8. **[Projection on a staggered grid](/en/notes/systems/poisson-to-ns/staggered-grid/).** Revisit the second study with pressure at cell centers and velocity components on cell faces. Compare the residual and divergence again.
9. **[A square pulse on a ring](/en/notes/systems/poisson-to-ns/square-pulse/).** Replace the Gaussian of the fifth study with a square pulse and find the step where its peak first rises above 1. Then limit the flux correction near the jumps.
10. **[When can we stop solving the pressure equation?](/en/notes/systems/poisson-to-ns/solve-budget/)** Stay on the staggered grid of the eighth study and follow the divergence and the velocity error step by step. Draw a stopping line, then see whether the opening stretch can run in single precision.
