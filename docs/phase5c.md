# Phase V-C: the vehicle dynamics inside the MPC in closed form

The vehicle model inside the MPC is a chain with only one 2 × 2 matrix in it that is not trivial. So the matrices that `equality` spends 60% of its time on can be written down in closed form, and computed in 2 µs instead of 160. **With that, laps are computed 2.6 times as fast (`structured`) or 2.8 times (`structured-fused`), and 3.5 and 4.1 times without the residual.** The largest error of an entry is 5e-15 on recorded points, where today's finite differences are off by 5e-8 in the median.

**The driving is the same as far as this can be tested.** None of 7,214 runs has another outcome, verdict or number of solver failures. In two hard cases the same spin is noticed 10 ms earlier or later. All correctness criteria are met.

**The slowest steps stay slow.** They are the ones that need OSQP. They get shorter by the same 0.17 to 0.19 ms as every other step, which is less than 1% of the slowest one without the residual.

|  |  | Step, median, µs | p95 | p99 | largest that comes back | A lap of about a minute | Laps against C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | C: equality (Phase V-B) | **207** | 222 | 1,557 | 26,647 | 0.289 s |  |
| MPC only | S: structured | **33.0** | 39.5 | 1,375 | 26,375 | 0.075 s | **3.46×** |
| MPC only | F: structured-fused | **23.1** | 28.0 | 1,366 | 26,470 | 0.062 s | **4.11×** |
| with the residual, NumPy | C: equality (Phase V-B) | **262** | 274 | 1,035 | 5,393 | 0.346 s |  |
| with the residual, NumPy | S: structured | **82.1** | 88.4 | 852 | 5,245 | 0.127 s | **2.56×** |
| with the residual, NumPy | F: structured-fused | **71.1** | 77.1 | 840 | 5,229 | 0.114 s | **2.84×** |

*Twelve laps with friction 1.0, with friction 0.65 and with pushes, Rust plant, policy 2, one process on an Apple M4, five fresh processes each. "Largest that comes back": the largest of the medians that each step has over the processes, so without single interruptions by the computer. Laps: mean over the twelve laps of the ratio of the medians.*

| | Recommendation, by the rule fixed beforehand | Why |
| --- | --- | --- |
| **F: `structured-fused`** | **adopt** wherever `equality` is chosen today | all criteria met, laps 2.8 and 4.1 times as fast, no longer tail. The same numbers as S to the last bit |
| **S: `structured`** | **adopt** in the same sense, and the one to read | all criteria met, laps 2.6 and 3.5 times as fast. F is another 1.11 and 1.17 times as fast, for 75 more lines |
| N1, N2: the same formulas without compiling | not worth it | save 39 µs and nothing, of 162 |
| T: Taylor polynomials of low degree | not worth it | at most 0.6 µs faster than S, with errors that S does not have |
| E: eigenvalues, or the inverse of S | not worth it | slower than S, and they divide by zero |

*"Adopt" is about the choice between `equality` and these two. It does not make them the default of the repository. The reason why `equality` is not the default, a slowest step that takes longer than with `fast`, is a matter of OSQP and is not removed here.*

Nothing drives differently unless it is asked to: `fast` stays the default, and `equality` is as it was.

## What was there, and what it cost

At every control step the MPC linearises its model at 20 points and turns each into a discrete step of 50 ms, and it does the same once for 30 ms to make up for the delay. `SlipMPC` and its successors do this with seven finite differences and SciPy's exponential of an 8 × 8 matrix. In a first look at four laps, about half of the time of the 20 stages was the exponential and half the differences and the affine term. With the `equality` backend of [Phase V-B](phase5b.md) these two jobs took 60% of the computing time.

The question was how much of that the mathematics of this model needs. The answer turned out to be: about 1% of it.

## The mathematics

The full derivation was written before the code and is in the [plan](phase5c_plan.md). This is what it comes to, and why it works.

**1. The model is a chain.** State x = (e_y, e_ψ, β, r, v), inputs u = (δ, a), curvature κ, v̂ = max(v, 0.5), θ = e_ψ + β, p = v̂ cos θ, s = sin θ, and σ = 1 if v >= 0.5, else 0. The linearised model ẋ = A x + B u + c is

```text
v'          = a                                                depends on the input only
q' = (β, r)' = S q + g_v v + g_δ δ + g_a a + (c_β, c_r)         the only coupled part: S is 2 × 2
e_ψ'        = r - σ κ v + c_eψ                                 an integral of what is above
e_y'        = p (e_ψ + β) + σ s v + c_ey                       an integral of what is above
```

Today an 8 × 8 matrix exponential is computed for this, 20 times per control step. All of it that is not a polynomial in T comes from S.

**2. Exact derivatives, and an affine term without cancellation.** The derivatives are elementary. The load transfer makes the stiffnesses linear in a, so its derivative is one more column of B. The affine term is by definition c = f(x̄, ū) - A x̄ - B ū, a small difference of larger numbers. But for fixed (v, a) the two force equations are linear and homogeneous in (β, r, δ), so by Euler's theorem these parts cancel exactly, and what is left is a product:

```text
(c_β, c_r) = -v̄ g_v - ā g_a          c_ey = -p θ          c_eψ = 0          (v >= 0.5; below, two more terms)
```

**3. The zero-order hold needs four integrals.** With φ_k(Z) = sum over n >= 0 of Z^n / (n + k)! and E_k = T^k φ_k(TS), variation of constants gives q(T) from E_0, E_1, E_2. One more integration gives e_ψ(T), with E_3, and another one e_y(T), with E_4. Φ, Γ and w are sums of products of entries of these five 2 × 2 matrices. There is no truncation in this: it is the same function as the exponential of the 8 × 8 matrix.

**4. All five matrices in one loop.** Z = TS has trace t and determinant d, and Z² = t Z - d (Cayley-Hamilton). So φ_k(Z) = α_k + β_k Z with two numbers, and φ_{k-1}(Z) = Z φ_k(Z) + 1 / (k-1)! becomes

```text
α_{k-1} = 1 / (k-1)! - d β_k          β_{k-1} = α_k + t β_k          from α_24 = 1/24!, β_24 = 0 down to k = 0
```

The last five steps of this loop *are* φ_4 to φ_0. It is 24 times two multiplications and two additions, without a division, a square root or a case distinction.

**5. How exact that is.** Z^n = a_n Z + b_n with |a_n| <= n ρ^{n-1} and |b_n| <= (n-1) ρ^n, where ρ is the spectral radius. So what is cut off after degree 24 is about ρ^24 / 24! times the size of Z: the norm of Z enters once, and only ρ enters to a high power. With ρ <= 2 that is 3e-17, and the terms of the sum add up to at most e^2 = 7 rounding units. Where ρ is larger, T is halved until it is not, and φ_k(2Z) follows from the φ_j(Z) ("modified squaring", Skaflestad and Wright).

**6. Why a general routine works so much harder.** `expm` cannot know that the large numbers stand off the diagonal or in the input columns, where they do no harm. It sees them in the norm and scales for them, which is known as overscaling (Al-Mohy and Higham). In the 1.1 million recorded linearisation points the 8 × 8 matrix has a norm of 16 in the median. The spectral radius of the one block that matters is 0.7:

| Recorded linearisation points | twelve laps, with and without the residual | one in 20 hard cases |
| --- | --- | --- |
| Control steps, with 20 stages each | 26,708 | 28,711 |
| Lowest speed, m/s | 3.32 | 2.40 |
| 1-norm of the 8 × 8 matrix, median | 16.03 | 16.03 |
| 1-norm of the block TS, median | 2.79 | 2.79 |
| largest | 9.23 | 12.87 |
| Spectral radius of TS, median | 0.68 | 0.72 |
| largest | 1.61 | 2.27 |
| Stages that need a halving | 0.00% | 0.06% |
| Stages where S has two complex eigenvalues | 75% | 62% |
| Control steps whose horizon passes equal eigenvalues | 30% | 33% |
| Stages where S has an unstable eigenvalue | 0.0% | 7.7% |
| Control steps whose horizon passes a singular S | 0% | 18% |

**7. The delay compensation is one step of a known method.** It linearises at the measured state and applies the result to that same state. Then Φ x̄ + Γ ū + w = x̄ + τ φ_1(τA) f(x̄, ū): the exponential Rosenbrock-Euler method (Hochbruck and Ostermann). The derivatives in δ and a and the affine term drop out, and with them half of the work. Also v(τ) = v̄ + τ a is known without the model, so all 21 curvatures can be looked up at once. `structured-fused` does that.

### Where it could have gone wrong, and does not

*The plan said that S becomes singular in normal driving. The recorded points say: only in hard cases. Equal eigenvalues are what normal driving has.*

| | What happens | Why it is no special case here |
| --- | --- | --- |
| S singular | in hard cases: under strong braking the load moves to the front, the model oversteers, and an eigenvalue crosses zero. Not once in the twelve laps | nothing is divided by the determinant |
| Equal eigenvalues | in normal driving: from real to complex between 4 and 8 m/s, in 30% of the horizons | nothing is divided by their difference |
| Low speed | the block gets stiff like 1/v: ρ = 14 for a prediction interval at the clamp | halving. A series without it loses up to e^14, 6 digits, and an explicit Runge-Kutta step diverges above ρ = 2.8 |
| The clamp at 0.5 m/s | the model has a kink. At exactly 0.5 the forward difference of today looks upwards | the derivative in v is that of above for v >= 0.5 and zero below, tested on both sides |
| Load transfer, large sideslip, yaw rate, curvature | stiffness factors, angles and rates far from those of normal driving | they enter t, d and the products as they are. No small-angle or other assumption is made beyond the linearisation that was there before |
| Not a number | the halving might never end | their number is bounded, and the result stays "not a number" and is rejected by the attempt, as before (tested) |

## What was tried

Ways to compute the same matrices, on 448 recorded control steps, one process, arrays in and arrays out. "Error" is that of the worst entry of Φ, Γ and w against 60 digits, relative to max(1, its size).

| Way | 20 stages, µs | Delay, µs | Saves, µs | Error, recorded points: median | largest | wide | S singular | equal eigenvalues | at the clamp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| today: 7 differences, `expm` | 132 | 30 |  | 4.9e-08 | 4.3e-07 | 9.3e-06 | 1.1e-06 | 1.9e-06 | 2.9e+01 |
| N1: exact derivatives, `expm` | 93 | 31 | 39 | 5.6e-16 | 4.5e-15 | 1.8e-14 | 2.1e-15 | 9.1e-15 | 9.4e-15 |
| N2: closed form, NumPy | 89 | 83 | -9.64 | 5.2e-16 | 4.5e-15 | 4.8e-15 | 1.8e-15 | 2.3e-15 | 3.4e-15 |
| **S: closed form, compiled** | 1.71 | 0.32 | 160 | 6.5e-16 | 4.5e-15 | 4.5e-15 | 3.3e-15 | 4.1e-15 | 3.3e-15 |
| T_4: Taylor, degree 4 (RK4) | 1.19 | 0.29 | 161 | 1.8e-03 | 1.3e+00 | 3.6e+03 | 1.9e-01 | 3.1e+00 | 2.4e+03 |
| T_6 | 1.21 | 0.29 | 161 | – | – | – | – | – | – |
| T_8 | 1.22 | 0.29 | 161 | 1.0e-07 | 1.2e-02 | 4.4e+04 | 7.7e-04 | 1.4e-02 | 3.6e+04 |
| T_12 | 1.28 | 0.30 | 161 | 6.4e-13 | 1.9e-05 | 1.1e+05 | 5.2e-07 | 8.0e-06 | 9.1e+04 |
| E: by eigenvalues | 2.27 | 0.34 | 160 | 8.1e-16 | 3.5e-06 | 9.8e-10 | ∞ | ∞ | 3.4e-15 |
| E: by the inverse of S | 1.95 | 0.33 | 160 | 8.2e-16 | 2.3e-06 | 5.5e-09 | ∞ | 3.7e-15 | 3.4e-15 |

| | Kind of change | What became of it |
| --- | --- | --- |
| **S** | the exponential: mathematically the same. The derivatives: more accurate | goes on. Fused with the delay and the attempt without limits into one compiled call it is **F** |
| N1, N2: the same without compiling | as S | **stopped.** They save a quarter and nothing. The arithmetic is so small that NumPy's calls cost more than what they do: the closed form in NumPy is no faster than N1 for 20 stages, and slower than today for the single one of the delay |
| T_M: a Taylor polynomial of low degree, no halving | approximation | **stopped.** At most 0.6 µs per control step are left to win, 0.2% of the control interval of `equality`, and the price is an error of up to 1.3 in driving with degree 4, which is what one RK4 step would do. The series is not what costs time any more |
| E: φ-functions from the eigenvalues, or with S⁻¹ | the same formula, worse arithmetic | **stopped,** as expected. Also slower than S. They lose up to 9 digits in recorded driving, and divide by zero where S is singular |

![Largest error by speed: today's code near 1e-6, S near 1e-15 at every speed, the Taylor polynomials grow by many orders towards low speed, and the inverse of S loses digits above 5 m/s](assets/phase5c/errors.png)

**Where S's time goes.** Of the 1.7 µs for 20 stages, 0.3 are the derivatives and 0.3 the φ-functions. The rest is putting the three arrays together, and the call from Python. So there is nothing left to optimise in the dynamics themselves: a perfect method that takes no time at all would save less than 2 µs per control step.

## How exact it is

Three things are kept apart here, because they are not the same kind of change.

**1. The closed form against the matrix exponential of the same A, B and c** is mathematically the same function. N1 and S differ only in this, and both are within 5e-15 of 60 digits on the recorded points.

**2. Exact derivatives instead of finite differences** are more accurate. This is the whole difference between S and today's code: today is off by 5e-8 in the median and 4e-7 at most, and that comes from the step of 1e-6 in the differences. In the median nearly all of it is one derivative, the one in the speed, which then gets multiplied by the speed in the affine term. Of the largest errors it is 60%:

| Made exact | Error, median | largest |
| --- | --- | --- |
| nothing (today) | 1.6e-08 | 4.0e-07 |
| only the derivative in v | 4.7e-10 | 1.6e-07 |
| only the one in the heading | 1.6e-08 | 4.0e-07 |
| only the one in the yaw rate | 1.6e-08 | 3.9e-07 |
| all seven (N1) | 4.9e-17 | 4.2e-15 |

*20,000 of the recorded linearisation points, 50 ms.*

At a few of the points built for it, today's code is off by up to 29: within 1e-6 below the clamp the forward difference looks across the kink of the model. The recorded points of this comparison all have more than 2.4 m/s. But at least one of the 6,814 hard cases slows down to 0.5 m/s, after it left the track. It ends in the same way with all backends.

**3. Approximations** add an error of their own. They are in the table above and were not pursued.

**Do the errors add up over the horizon?** 200 recorded horizons, propagated stage by stage with the solution's own commands:

| State in the horizon | after stage 1, median | largest | after stage 20, median | largest | largest anywhere |
| --- | --- | --- | --- | --- | --- |
| today: 7 differences, `expm` | 7.2e-11 | 2.8e-09 | 3.4e-10 | 6.0e-08 | 6.0e-08 |
| N1: exact derivatives, `expm` | 7.4e-17 | 1.1e-15 | 2.7e-16 | 2.1e-15 | 2.1e-15 |
| S: closed form, compiled | 7.9e-17 | 6.9e-16 | 4.1e-16 | 2.3e-15 | 3.3e-15 |
| T_4: Taylor, degree 4 (RK4) | 1.4e-04 | 1.4e-02 | 4.6e-05 | 1.8e-03 | 1.7e-02 |
| T_8 | 9.7e-09 | 6.4e-05 | 3.7e-09 | 1.4e-06 | 6.4e-05 |
| nonlinear model | 6.3e-05 | 3.0e-03 | 2.3e-04 | 4.7e-01 | 4.7e-01 |

For scale: the last line is how far the linearised model is from the nonlinear one. That is the error that the MPC lives with by design, and degree 4 would add one of the same order.

**The same control problems.** For 55,419 control steps, both backends were given the same measured state, the same commands and the same last solution, and their two QPs were solved exactly:

| The same control problems | laps without the residual | laps with the residual | hard cases | all |
| --- | --- | --- | --- | --- |
| Control steps | 13,374 | 13,334 | 28,711 | 55,419 |
| Largest difference of an entry of Φ | 1.2e-07 | 1.1e-07 | 3.9e-07 | 3.9e-07 |
| of Γ | 8.6e-09 | 7.8e-09 | 3.9e-08 | 3.9e-08 |
| of w | 4.3e-07 | 3.9e-07 | 9.5e-07 | 9.5e-07 |
| of the state after the delay | 1.8e-09 | 1.8e-09 | 9.2e-09 | 9.2e-09 |
| Exact steering command: p99 of the difference, rad | 4.5e-10 | 3.2e-10 | 2.7e-09 | 1.7e-09 |
| largest | **1.5e-09** | **1.4e-09** | **3.0e-08** | **3.0e-08** |
| Exact acceleration command: largest, m/s² | 2.3e-08 | 5.1e-09 | 4.3e-06 | 4.3e-06 |
| Attempt accepted, C and S | 12,911 and 12,911 | 13,079 and 13,079 | 21,572 and 21,572 | 47,562 and 47,562 |
| Another answer of the attempt | 0 | 0 | 0 | 0 |
| Iterations of OSQP, C and S | 76,525 and 76,525 | 32,150 and 32,150 | 2,269,975 and 2,269,975 | 2,378,650 and 2,378,650 |
| OSQP's steering command more than 1e-6 rad from the exact one, C and S | 11 and 11 | 1 and 1 | 127 and 127 | 139 and 139 |

So the matrices differ by up to 1e-6, and the exact steering commands by at most 3e-8 rad. That is far below what OSQP's own tolerance does, and the attempt without limits answers the same in every single step.

## Is it the same driving?

A small error in the matrices does not prove that. So everything was driven: the twelve laps, the 352 laps of Phase I, and all 6,814 recorded hard cases, most of which end in a failure because they were chosen for that.

**The control H.** If a run changes, is it the method, or would any change of that size have done it? H answers this. It is `equality` with finite differences of 5e-7 instead of 1e-6: just as valid as today's code, and its matrices differ from today's by about half as much as those of S.

| Runs |  | Compared with C | Outcome or failure | Verdict | Solver failures | Steps | End time | Lap time | Steering by > 1e-4 rad | Steering difference, median, rad | p99 | largest | Distance, p99, m | largest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Twelve laps, four controllers | S | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.5e-08 | 9.6e-08 | 1.2e-07 | 3.7e-08 | 3.8e-08 |
| Twelve laps, four controllers | F | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.5e-08 | 9.6e-08 | 1.2e-07 | 3.7e-08 | 3.8e-08 |
| Twelve laps, four controllers | H | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.6e-08 | 1.2e-07 | 1.5e-07 | 3.6e-08 | 3.8e-08 |
| 352 laps of Phase I | S | 352 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.4e-08 | 7.6e-07 | 1.3e-05 | 1.1e-06 | 4.3e-05 |
| 352 laps of Phase I | F | 352 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.4e-08 | 7.6e-07 | 1.3e-05 | 1.1e-06 | 4.3e-05 |
| 352 laps of Phase I | H | 352 | 0 | 0 | 0 | 1 | 1 | 0 | 1 | 1.4e-08 | 5.2e-07 | 7.8e-03 | 6.3e-07 | 3.7e-03 |
| Recorded hard cases | S | 6,814 | 0 | 0 | 0 | 0 | 2 | 0 | 12 | 1.3e-08 | 4.9e-06 | 4.6e-02 | 1.0e-05 | 1.6e-02 |
| Recorded hard cases | F | 6,814 | 0 | 0 | 0 | 0 | 2 | 0 | 12 | 1.3e-08 | 4.9e-06 | 4.6e-02 | 1.0e-05 | 1.6e-02 |
| Recorded hard cases | H | 6,814 | 0 | 0 | 0 | 0 | 1 | 0 | 11 | 9.8e-09 | 4.2e-06 | 6.2e-02 | 1.1e-05 | 2.6e-02 |

*Every run against the same run of C. Each column asks one thing by itself, with the limits of Phase V-A. No other outcome also means the same kind of failure.*

| Runs |  | Control steps | Solved without limits | Calls of OSQP | Iterations | Most in a call | Polishing failed | Solver failures | Safe runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| twelve laps | C | 53,383 | 95.583% | 2,358 | 257,425 | 4,000 | 21 | 0 | 48 |
| twelve laps | S | 53,383 | 95.583% | 2,358 | 257,425 | 4,000 | 21 | 0 | 48 |
| twelve laps | F | 53,383 | 95.583% | 2,358 | 257,425 | 4,000 | 21 | 0 | 48 |
| twelve laps | H | 53,383 | 95.583% | 2,358 | 257,425 | 4,000 | 21 | 0 | 48 |
| Phase I | C | 372,325 | 97.479% | 9,386 | 983,575 | 4,000 | 84 | 0 | 313 |
| Phase I | S | 372,325 | 97.479% | 9,386 | 983,575 | 4,000 | 84 | 0 | 313 |
| Phase I | F | 372,325 | 97.479% | 9,386 | 983,575 | 4,000 | 84 | 0 | 313 |
| Phase I | H | 372,326 | 97.479% | 9,387 | 983,800 | 4,000 | 82 | 0 | 313 |
| recorded hard cases | C | 637,334 | 74.657% | 161,520 | 47,512,575 | 4,000 | 2,579 | 0 | 1,130 |
| recorded hard cases | S | 637,334 | 74.657% | 161,520 | 47,520,700 | 4,000 | 2,576 | 0 | 1,130 |
| recorded hard cases | F | 637,334 | 74.657% | 161,520 | 47,520,700 | 4,000 | 2,576 | 0 | 1,130 |
| recorded hard cases | H | 637,334 | 74.657% | 161,519 | 47,508,625 | 4,000 | 2,575 | 0 | 1,130 |

**All limits are met.** F gives the bits of S in all 7,214 runs. The control H, which is today's method with another valid step, is over the limit once: one run of Phase I, which hits the wall in any case, does so 0.02 s later with it. So a limit of zero changed laps can be missed by a change that nobody would call an error, and that S meets it is partly luck.

**The two hard cases that end at another time** were driven again, also with every QP solved exactly:

| Hard case | Friction | Residual | C | S | F | H | Every QP solved exactly, C's dynamics | S's dynamics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2-p2-5520 | 0.6 | none | spin, 2.16 s | spin, 2.17 s | spin, 2.17 s | spin, 2.17 s | spin, 2.17 s | spin, 2.17 s |
| L2-pushes-9950 | 0.8 | NumPy | spin, 4.60 s | spin, 4.59 s | spin, 4.59 s | spin, 4.60 s | spin, 4.59 s | spin, 4.59 s |

Both are the same spin, noticed one 10 ms step of the simulation earlier or later. In both, S ends as the exact solutions do, and C does not. Two cases do not make a rule.

**13 hard cases end alike but drift apart on the way,** by more than 1 mm or 1e-4 rad. They were followed step by step:

| What set them apart first | S | F | H | Largest distance from C: S | H |
| --- | --- | --- | --- | --- | --- |
| the wheels reach the steering stop, and the simulated car sets them apart | 8 | 8 | 9 | 15.5 mm | 26.4 mm |
| OSQP stops at another point | 2 | 2 | 2 | 0.3 mm | 0.3 mm |
| nothing sudden was found: a small difference grows | 3 | 3 | 2 | 10.0 mm | 23.4 mm |

*Each run counts where it first came apart. The 13 are not all independent: L0-laps-207 and -208 give the same run, and so do L0-p2-1029 and L0-recovery-209.*

The largest group comes from the simulated car and not from the MPC. The car stops the wheels at 0.4189 rad inside its RK4 step. If they arrive 1e-12 rad short of it, they end there. If they arrive exactly, the last of the four stages of RK4 holds them, and they end a sixth of the step short, up to 0.005 rad. Commands that differ in the last digits decide which, and then the two cars are apart. This was tried directly on the simulated car, and [a test](../tests/test_rust_plant.py) keeps it. The plant was not changed. So any change of the MPC that rounds differently can end up elsewhere in such a case, however exact it is.

## How fast it is

All times are measured, one process at a time, with the programs of the baseline and of Phase V-B.

**The laps were measured twice.** In the first seven minutes other programs kept about six cores busy, and 6 of the 30 processes took 1.7 to 2.3 times as long. By the rule, times that differ by more than 5% between the processes support no verdict, and that was the case for 5 of the 6 variants. So the whole part was repeated, not single processes, and everything below uses the repetition. The medians had hardly suffered:

| Median step of a process, µs |  | First time: smallest | median | largest | Again: smallest | median | largest | Laps against C, first time | again |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | C | 207 | 208 | 471 | 205 | 207 | 207 |  |  |
| MPC only | S | 32.6 | 33 | 74.5 | 32.7 | 32.8 | 33.1 | 3.47× | 3.46× |
| MPC only | F | 22.7 | 23 | 53.6 | 23 | 23.1 | 23.2 | 4.14× | 4.11× |
| with the residual, NumPy | C | 259 | 260 | 597 | 260 | 262 | 263 |  |  |
| with the residual, NumPy | S | 81.9 | 82 | 187 | 81.8 | 81.9 | 82 | 2.54× | 2.56× |
| with the residual, NumPy | F | 70.3 | 70.5 | 71.7 | 70.8 | 71.1 | 71.1 | 2.83× | 2.84× |

*The parts after it (marks, hard cases, real time, cold starts) ran when those programs had ended, and were not repeated. The laps with marks agree within 1% between the processes, and these within 5%:*

| Median step of the processes |  |  | Processes | smallest to largest, µs | Spread |
| --- | --- | --- | --- | --- | --- |
| hard | C: equality (Phase V-B) | MPC only | 3 | 206 to 208 | 0.7% |
| hard | C: equality (Phase V-B) | with the residual, NumPy | 3 | 263 to 264 | 0.4% |
| hard | F: structured-fused | MPC only | 3 | 23.3 to 23.5 | 0.9% |
| hard | F: structured-fused | with the residual, NumPy | 3 | 73.3 to 74.1 | 1.0% |
| hard | S: structured | MPC only | 3 | 33.2 to 33.8 | 1.8% |
| hard | S: structured | with the residual, NumPy | 3 | 84.2 to 84.4 | 0.2% |
| laps | C: equality (Phase V-B) | MPC only | 5 | 205 to 207 | 1.0% |
| laps | C: equality (Phase V-B) | with the residual, NumPy | 5 | 261 to 263 | 0.7% |
| laps | F: structured-fused | MPC only | 5 | 23.0 to 23.2 | 1.1% |
| laps | F: structured-fused | with the residual, NumPy | 5 | 70.9 to 71.2 | 0.5% |
| laps | S: structured | MPC only | 5 | 32.8 to 33.2 | 1.4% |
| laps | S: structured | with the residual, NumPy | 5 | 81.8 to 82.2 | 0.6% |
| paced | C: equality (Phase V-B) | with the residual, NumPy | 4 | 2,334 to 2,404 | 3.0% |
| paced | F: structured-fused | with the residual, NumPy | 4 | 900 to 942 | 4.7% |
| paced | S: structured | with the residual, NumPy | 4 | 1,012 to 1,033 | 2.1% |

| Rust plant, µs |  | Step, median | mean | p95 | p99 | largest | p99 that comes back | largest that comes back | Interval, median | Lap, median | Real time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | C | **207** | 252 | 222 | 1,557 | 26,690 | 1,556 | 26,647 | 223 | 0.289 s | 210× |
| MPC only | S | **33.0** | 77.7 | 39.5 | 1,375 | 26,502 | 1,375 | 26,375 | 46.8 | 0.075 s | 815× |
| MPC only | F | **23.1** | 67.8 | 28.0 | 1,366 | 26,586 | 1,366 | 26,470 | 36.7 | 0.062 s | 981× |
| with the residual, NumPy | C | **262** | 283 | 274 | 1,035 | 5,409 | 1,021 | 5,393 | 281 | 0.346 s | 173× |
| with the residual, NumPy | S | **82.1** | 102 | 88.4 | 852 | 5,274 | 845 | 5,245 | 99.2 | 0.127 s | 472× |
| with the residual, NumPy | F | **71.1** | 91.3 | 77.1 | 840 | 5,267 | 836 | 5,229 | 88.0 | 0.114 s | 530× |

|  |  | Laps | single laps | single rounds | Step, median | p95 | p99 | p99 that comes back | largest that comes back |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | S against C | **3.46×** | 1.70 to 4.48 | 3.42 to 3.48 | 6.27× | 5.63× | 1.13× | 1.13× | 1.01× |
| MPC only | F against C | **4.11×** | 1.76 to 5.54 | 4.09 to 4.13 | 8.95× | 7.93× | 1.14× | 1.14× | 1.01× |
| MPC only | F against S | **1.17×** | 1.04 to 1.24 | 1.16 to 1.17 | 1.43× | 1.41× | 1.01× | 1.01× | 1.00× |
| with the residual, NumPy | S against C | **2.56×** | 1.90 to 2.80 | 2.55 to 2.57 | 3.19× | 3.10× | 1.21× | 1.21× | 1.03× |
| with the residual, NumPy | F against C | **2.84×** | 2.01 to 3.14 | 2.83 to 2.86 | 3.68× | 3.56× | 1.23× | 1.22× | 1.03× |
| with the residual, NumPy | F against S | **1.11×** | 1.06 to 1.13 | 1.10 to 1.11 | 1.15× | 1.15× | 1.01× | 1.01× | 1.00× |

|  | Laps | Laps: S against C | F against C | Step, p99, µs: C | S | F |
| --- | --- | --- | --- | --- | --- | --- |
| MPC only | friction 1.0 | 4.31× | 5.29× | 228 | 41.3 | 30.0 |
| MPC only | friction 0.65 | 3.86× | 4.61× | 900 | 716 | 703 |
| MPC only | pushes, friction 0.8 and 1.0 | 2.23× | 2.42× | 2,244 | 2,057 | 2,056 |
| with the residual, NumPy | friction 1.0 | 2.75× | 3.08× | 282 | 92.2 | 80.8 |
| with the residual, NumPy | friction 0.65 | 2.76× | 3.08× | 284 | 92.3 | 81.3 |
| with the residual, NumPy | pushes, friction 0.8 and 1.0 | 2.18× | 2.35× | 1,626 | 1,445 | 1,434 |

| Control step, µs | Attempt |  | Steps | median | mean | p99 | largest | Iterations | Mean, shorter than C by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| twelve laps, MPC only | accepted | C | 12,899 | 206 | 207 | 215 | 254 | – | – |
| twelve laps, MPC only | accepted | S | 12,899 | 32.9 | 33.1 | 36.3 | 60.5 | – | 174 |
| twelve laps, MPC only | accepted | F | 12,899 | 23.0 | 23.2 | 25.5 | 49.1 | – | 184 |
| twelve laps, MPC only | rejected | C | 463 | 1,224 | 1,497 | 3,944 | 26,647 | 165 | – |
| twelve laps, MPC only | rejected | S | 463 | 1,043 | 1,315 | 3,744 | 26,375 | 165 | 182 |
| twelve laps, MPC only | rejected | F | 463 | 1,033 | 1,308 | 3,747 | 26,470 | 165 | 190 |
| twelve laps, with the residual, NumPy | accepted | C | 13,067 | 262 | 262 | 270 | 304 | – | – |
| twelve laps, with the residual, NumPy | accepted | S | 13,067 | 82.0 | 82.2 | 86.7 | 114 | – | 180 |
| twelve laps, with the residual, NumPy | accepted | F | 13,067 | 71.0 | 71.2 | 75.5 | 103 | – | 191 |
| twelve laps, with the residual, NumPy | rejected | C | 255 | 1,115 | 1,298 | 2,942 | 5,393 | 126 | – |
| twelve laps, with the residual, NumPy | rejected | S | 255 | 935 | 1,116 | 2,755 | 5,245 | 126 | 182 |
| twelve laps, with the residual, NumPy | rejected | F | 255 | 923 | 1,104 | 2,740 | 5,229 | 126 | 194 |
| recorded hard cases | accepted | C | 21,269 | 262 | 257 | 278 | 307 | – | – |
| recorded hard cases | accepted | S | 21,269 | 83.0 | 78.5 | 93.1 | 119 | – | 178 |
| recorded hard cases | accepted | F | 21,269 | 72.5 | 68.0 | 82.4 | 104 | – | 189 |
| recorded hard cases | rejected | C | 7,101 | 1,946 | 2,554 | 13,433 | 26,768 | 318 | – |
| recorded hard cases | rejected | S | 7,101 | 1,765 | 2,373 | 13,293 | 26,654 | 318 | 181 |
| recorded hard cases | rejected | F | 7,101 | 1,757 | 2,364 | 13,297 | 26,617 | 318 | 191 |

**The gain is a constant, not a factor.** Every step gets 0.17 to 0.19 ms shorter, whether the attempt is accepted or not. For a step of 0.26 ms that is a lot, and for one of 26 ms it is nothing. The 99th percentile gains 1.1 to 1.2 times, and the largest step 1 to 3%:

|  |  | Median step, µs | Mean step, µs | Slowest 1%, mean, µs | Mean step shorter by, µs | Slowest 1% shorter by, µs | Median step | Slowest 1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MPC only | C | 207 | 251 | 2,590 |  |  |  |  |
| MPC only | S | 33.0 | 77.5 | 2,414 | 174 | 176 | 6.27× | 1.07× |
| MPC only | F | 23.0 | 67.7 | 2,410 | 184 | 180 | 8.96× | 1.07× |
| with the residual, NumPy | C | 262 | 282 | 1,638 |  |  |  |  |
| with the residual, NumPy | S | 82.0 | 102 | 1,456 | 180 | 182 | 3.19× | 1.13× |
| with the residual, NumPy | F | 71.0 | 91.0 | 1,444 | 191 | 195 | 3.68× | 1.13× |

![Share of control steps that take longer than a given time](assets/phase5c/tail.png)

| One in 20 recorded hard cases |  | Runs | Computing time, all runs | mean of the runs | Runs slower than C | Step, median, µs | p95 | p99 that comes back | largest that comes back | Steps over 10 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all, as recorded | C: equality (Phase V-B) | 341 |  |  | 0 | 264 | 3,415 | 6,564 | 26,768 | 132 |
| all, as recorded | S: structured | 341 | **1.45×** | 1.55× | 0 | 84.0 | 3,234 | 6,410 | 26,654 | 130 |
| all, as recorded | F: structured-fused | 341 | **1.48×** | 1.60× | 0 | 73.4 | 3,223 | 6,390 | 26,617 | 130 |
| with the residual, NumPy | C: equality (Phase V-B) | 326 |  |  | 0 | 264 | 3,458 | 6,733 | 26,768 | 126 |
| with the residual, NumPy | S: structured | 326 | **1.46×** | 1.56× | 0 | 84.3 | 3,277 | 6,567 | 26,654 | 124 |
| with the residual, NumPy | F: structured-fused | 326 | **1.49×** | 1.62× | 0 | 73.6 | 3,269 | 6,558 | 26,617 | 124 |
| MPC only | C: equality (Phase V-B) | 15 |  |  | 0 | 207 | 2,227 | 4,565 | 22,650 | 6 |
| MPC only | S: structured | 15 | **1.29×** | 1.24× | 0 | 33.5 | 2,047 | 4,400 | 22,576 | 6 |
| MPC only | F: structured-fused | 15 | **1.31×** | 1.26× | 0 | 23.5 | 2,038 | 4,346 | 22,631 | 6 |

*326 of the 341 cases were driven with the residual and 15 by the MPC alone, each by the controller that it was recorded with. 15 runs, most of them short, are too few to compare the two groups with each other.*

| One lap with pushes, NumPy, µs | back to back: median | back to back: p95 | back to back: p99 | in real time: median | in real time: p95 | in real time: p99 |
| --- | --- | --- | --- | --- | --- | --- |
| C: equality (Phase V-B) | 260 | 284 | 1,675 | 2,371 | 2,781 | 7,137 |
| S: structured | 81.8 | 94.1 | 1,487 | 1,026 | 1,238 | 6,187 |
| F: structured-fused | 71.4 | 82.2 | 1,495 | 932 | 1,105 | 6,434 |

| Fresh process, median | C | F | Nothing compiled yet: C | F |
| --- | --- | --- | --- | --- |
| Loading, until the first control step | 1.75 s | 1.75 s | 7.75 s | 9.80 s |
| First control step | 1.9 ms | 2.7 ms | 1.9 ms | 1.7 ms |
| Second control step | 0.32 ms | 0.10 ms | 0.33 ms | 0.11 ms |
| Memory after a lap | 389 MB | 392 MB | 394 MB | 610 MB |

**In real time, with 50 ms between the steps,** everything takes 9 to 13 times as long. This concerns all backends. The baseline found the same and saw most of these steps on the slower efficiency cores. The gain stays: 2.3 times for S and 2.5 for F in the median. The four processes of F are 4.7% apart, close to the limit of 5%.

**Compiling costs once.** The first process after an installation needs 2 s longer and 200 MB more with F. After that a start takes as long as with C. The first step takes 0.8 ms longer.

## Where the time goes now

![Computing time per control interval by part, for C, S and F](assets/phase5c/interval.png)

| Mean, µs | C |  | S |  | F |  |
| --- | --- | --- | --- | --- | --- | --- |
| **Control interval** | 304 | 100.0% | 123 | 100.0% | 112 | 100.0% |
| **Control step** | 284 | 93.2% | 104 | 85.0% | 93.9 | 83.7% |
| Delay to attempt, one call | – |  | – |  | 5.77 | 5.1% |
| Attempt without limits | 5.87 | 1.9% | 5.38 | 4.4% | 0.563 | 0.5% |
| Linearise and discretise 20 stages | 139 | 45.6% | 2.51 | 2.0% | – |  |
| Build the QP | 4.62 | 1.5% | 4.04 | 3.3% | 1.80 | 1.6% |
| OSQP: solve | 17.5 | 5.8% | 17.6 | 14.3% | 17.5 | 15.6% |
| OSQP: update | 1.33 | 0.4% | 1.32 | 1.1% | 1.32 | 1.2% |
| Delay compensation | 43.1 | 14.2% | 7.59 | 6.2% | – |  |
| Rest of the MPC | 16.7 | 5.5% | 15.0 | 12.2% | 16.0 | 14.3% |
| Residual: observation | 41.2 | 13.5% | 37.9 | 30.9% | 37.8 | 33.7% |
| Residual: network | 6.69 | 2.2% | 6.21 | 5.0% | 6.15 | 5.5% |
| Residual: clip, scale, add | 5.72 | 1.9% | 5.16 | 4.2% | 5.13 | 4.6% |
| Rest of the control step | 2.25 | 0.7% | 1.80 | 1.5% | 1.79 | 1.6% |
| Plant, in Rust | 9.37 | 3.1% | 9.27 | 7.5% | 9.19 | 8.2% |
| Simulation loop, log | 11.2 | 3.7% | 9.22 | 7.5% | 9.04 | 8.1% |

With marks, 304 µs per control interval become 123 and 112. **The dynamics go from 182 µs to 10 with S.** With F they are one call of 6 µs together with the attempt without limits. In both, the largest part is now the observation of the residual, a third of the interval.

What is left of S's 10 µs is not arithmetic. The prototypes say 1.7 µs for the 20 stages and 0.3 for the delay. The rest is looking up a curvature in Python, handing over arrays, and the marks themselves.

**What more could be gained** (estimates from this table, not measured: the part taken out completely, everything else as it is):

| Without | Interval, from 112 µs with F | At most |
| --- | --- | --- |
| the observation of the residual | 74 | 1.5× |
| OSQP | 93 | 1.2×, and the only one that matters for the slowest steps |
| plant and simulation loop | 94 | 1.2× |
| the rest of the MPC: three lookups along the line, arrays, Python | 96 | 1.2× |
| the whole compiled call: delay, dynamics and attempt | 106 | 1.05× |

So the dynamics are finished as a subject. **This is the practical limit that this phase was looking for:** a method that takes no time at all would make laps 5% faster.

## Criteria and expectations

All of them were fixed before anything was implemented, in [configs/phase5c.yaml](../configs/phase5c.yaml).

| Criterion | Limit | S | F | H |
| --- | --- | --- | --- | --- |
| Largest error of an entry of Φ, Γ, w or of the state after the delay, all points | 1.0e-12 | 2.1e-14 (9,200) | the same | – |
| Largest error of a state in 20 stages | 1.0e-11 | 3.3e-15 (200) | the same | – |
| Recorded points where S is further from the reference than today | 0 | 0 (8,000) | the same | – |
| Largest difference of the exact steering commands, rad | 1.0e-05 | 3.0e-08 (55,419) | the same | – |
| Twelve laps: other outcome, verdict, failures, steps or lap time | 0 | 0 of 48 | 0 of 48 | 0 of 48 |
| 352 laps of Phase I: the same | 0 | 0 of 352 | 0 of 352 | 1 of 352, over the limit |
| Recorded runs with another outcome or verdict | 0.1% | 0.000% (0 of 6,814) | 0.000% (0 of 6,814) | 0.000% (0 of 6,814) |
| Recorded runs with more solver failures | 0 | 0 of 6,814 | 0 of 6,814 | 0 of 6,814 |
| Runs in which F does not give the bits of S | 0 | – | 0 of 7,214 | – |

|  | Expected | Measured |  |
| --- | --- | --- | --- |
| H1 | the closed forms make the 20 stages cost less than 10 us and the delay compensation less than 15 us (with the lookup of the curvature), from 139 and 43 | MPC only: stages 2.4, MPC only: delay 7.5, with the residual: stages 2.5, with the residual: delay 7.6 µs | holds |
| H2 | laps are at least 1.8 times as fast with S. More than 2.48 is not possible by removing these two parts | 2.56 times, MPC only 3.46 | **does not hold** |
| H3 | on the recorded points S is at least 1,000 times closer to the 50-digit reference than today's code, and today's error is that of the derivative in v | at least 22,823 times; with an exact derivative in v 3% of the median error are left, and 40% of the largest | holds |
| H4 | a closed form with eigenvalues or with the inverse of S loses at least 6 digits on some recorded points | 8.9 and 8.7 digits | holds |
| H5 | no approximation passes "go_on". A lower degree saves less than 1 us per control step | none passes; at most 0.56 µs more than S | holds |
| H6 | without compiling, N1 and N2 save less than half of what S saves | 24% and -6% of what S saves | holds |
| H7 | the attempt without limits accepts the same share of steps with S as with C, within 0.1 percentage points, and OSQP needs the same iterations within 2% | at most 0.0000 points and 0.017% | holds |
| H8 | S changes the outcome or verdict of at most 0.1% of the recorded runs, and not of more than twice as many as the control H, or 3 if that is more | S 0, H 0 of 6,814 | holds |
| H9 | F is at least 1.05 times as fast as S, because calls from Python then cost more than the arithmetic in them | 1.11 times, MPC only 1.17 | holds |
| H10 | the slowest 1% of the steps get shorter by about what every step gets shorter by, not by the same factor. OSQP makes them slow, and nothing changes there | MPC only: 101% of what the mean step gets shorter by; with the residual, NumPy: 101% of what the mean step gets shorter by | holds |
| H11 | with S or F the observation of the residual is the largest part of the control interval | S: Residual: observation, 31% for the observation and F: Residual: observation, 34% for the observation | holds |

**H2 does not hold,** because laps became faster than the "more than 2.48 is not possible" in it. That bound was the mean time of an interval with and without the two parts. With today's marks it is 2.49, and the measured mean goes from 304 to 123 µs, which is 2.47. Two things put the laps above it: the 2.56 is the mean of twelve ratios, in which laps without pushes (2.75) count as much as those with pushes, which are longer to compute (2.18). And the parts that nobody touched got 9 µs shorter, the observation 3 of them. Probably they find more of their data in the cache now, but that was not examined.

**H3 holds, but only for the matrices.** For the state after the delay, S is never further from the reference than today, and in the median a million times closer. But in 216 of 4,000 comparisons it is less than 1,000 times closer, and in 22 both have the same error of 1e-16: driving straight at constant speed there is nothing to differentiate. And the largest errors of today do not come from the derivative in v alone: with that one exact, 40% of the largest is left. (That less than a tenth of the *median* may be left was my reading of the sentence, written down after the accuracy was known.)

**H1, H4 to H11 hold.**

## Limits and what is not known

- **One computer.** An Apple M4 with Accelerate. The ratios will be others elsewhere. That S and F give the same bits was tested here only, and the tests on Linux ask for it too.
- **The mathematics belongs to this model.** Linear tires with load transfer inside the MPC, the inputs held, the curvature held within a stage. Another tire model changes the derivatives, but not the chain. More coupled states, wheel speeds for example, make the block larger, and the 2 × 2 formulas end there.
- **Friction ellipse and scaled speed** use S's matrices with the frozen solver. They are tested for one stage against all stages, not driven.
- **Hard cases are not laps.** 6,814 of them were chosen because something went wrong. And they are not independent of each other: some differ only in how they were chosen. So "0 of 6,814" is not a failure rate.
- **More exact matrices do not make better driving here.** After one second the linearised model is 2e-4 off from the nonlinear one in the median, and up to 0.5. The error of today's finite differences is about a millionth of that. S is faster, not safer.
- **`solve_ms` means something else with F:** the time of the whole compiled call, because the attempt cannot be timed by itself there.
- **What the reference is:** the model of the MPC in 60 digits, differentiated by itself, and not the simulated car.
- **What was corrected after the review:** the saved timing data said "with the residual" for all 341 timed hard cases, though the MPC drove 15 of them alone. Only this label was changed, in four files. No time, digest or number of the solver was touched, nothing was measured again, and no criterion, expectation or recommendation depends on it. [What was changed, with hashes](../results/phase5c/raw/label_migration.json).
- **What was added after results were known:** derivatives.py, the table of the block S, the follow-up of the drifting runs, and the tables of these and of the repeated timing. No criterion, rule or expectation was changed. The plan has the expectations in words. What exactly counts as "holds" is in analysis.py, which was committed before the timing, but after the prototypes and the accuracy. The plan spoke of 50 digits, 60 were used. T_6 was only timed, because T_4 and T_8 on both sides of it had already lost.

## What could come next

Nothing of this was started.

1. **The observation of the residual** (38 of 112 µs). It looks up the line ahead in Python and NumPy. The same step as here, one compiled function that gives the same numbers, seems possible. It is input of the network, so the criterion would have to be bits or close to it.
2. **OSQP in the steps that need it.** The only way to a shorter tail. 2 to 3% of the steps in the laps and 25% in the hard cases, up to 27 ms each. With matrices this cheap, a method that goes on from the solution without limits (an active-set method, for example) could be tried. That is a change of the solver and needs the care of Phase V-B.
3. **Not worth it:** anything more about the dynamics, and lower precision for it.

## How to repeat it

```bash
unset PYTHONDONTWRITEBYTECODE   # or every start compiles again
export PYTHONPATH=.
uv run python results/phase5c/prototypes.py --out runs/phase5c           # a minute, nothing else running
uv run python results/phase5c/accuracy.py record --out runs/phase5c      # then points and horizon, a few minutes
uv run python results/phase5c/derivatives.py --out runs/phase5c
uv run python results/phase5c/problems.py --out runs/phase5c
uv run python results/phase5c/driving.py laps phase1 --out runs/phase5c
uv run python results/phase5c/driving.py recorded --out runs/phase5c     # 40 minutes with 8 processes. Also in parts: --shard 0/4 ... 3/4, then join
uv run python results/phase5c/afterwards.py --out runs/phase5c           # then again with --far
uv run python results/phase5c/timing.py notes --out runs/phase5c
uv run python results/phase5c/timing.py run --out runs/phase5c           # 50 minutes, nothing else running. It waits for a quiet computer, but at most a minute per process
uv run python results/phase5c/analysis.py --raw runs/phase5c             # without --raw: the saved data
uv run python tests/run.py -k phase5c
```

To drive with it:

```bash
uv run python -m pilot.demo --controller slip-rl --policy-backend numpy --mpc-backend structured-fused
```

[Programs and data](../results/phase5c/README.md). The mathematics with all formulas is in the [plan](phase5c_plan.md).

**Literature.** C. Van Loan, IEEE Trans. Automatic Control 23(3), 1978 (the augmented matrix that today's code uses). A. Al-Mohy and N. Higham, SIAM J. Matrix Anal. Appl. 31(3), 2009 (overscaling, and SciPy's `expm`). D. Bernstein and W. So, IEEE Trans. Automatic Control 38(8), 1993 (formulas for 2 × 2 matrices by cases of the eigenvalues, which this avoids). B. Skaflestad and W. Wright, Applied Numerical Mathematics 59, 2009 (modified squaring). M. Hochbruck and A. Ostermann, Acta Numerica 19, 2010 (φ-functions, exponential Rosenbrock methods). *Known to me from abstracts and from later papers that describe them, not from the full texts. The formulas used here were derived in the plan and checked against 60 digits.*
