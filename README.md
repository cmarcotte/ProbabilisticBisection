# Probabilistic Bisection Algorithm (PBA)

This is an implementation of the PBA following Waeber _et al_ (2013) [^1].

The method uses the prior belief $f: x \in \Omega \to \mathbb{R}$ for the closed interval $\Omega = [a, b] \subset \mathbb{R}$ (`a .. b`, from [IntervalSets.jl](https://github.com/JuliaMath/IntervalSets.jl)) for the location of the sign-change $x^*$ (hereafter, I'll refer to $x^*$ as a root, but the method works for the less specific condition).

The procedure requires an oracle, $Z: \Omega \to \mathbb{B}$, where $\mathbb{B} = \{0,1\}$ is a boolean, which returns $z_i = Z(x_i) = 1$ if the sign-change lies at or to the right of the input ($x_i \leq x^*$) and $z_i = 0$ if $x_i$ has overshot it, each answer being correct with _constant_ probability $1/2 < p \leq 1$, independently of the others.

The method only sees the oracle, so the underlying function needs exactly one sign change on $[a, b]$; it need not be continuous (continuity, with a sign change between $a$ and $b$, merely guarantees by the intermediate value theorem that a root exists).
What _is_ required is that the domain is an interval, so that medians and quantiles of the belief, and "left/right of $x$", make sense.
The belief itself may be any (Riemann-integrable) prior density: these are exactly the functions approximable from above and below by step functions, which is how the belief is represented (see [Implementation](#implementation)).

We define the CDF of the (normalised) belief $F(x) = \int_{a}^{x} f(x^\prime) \mathrm{d}x^\prime$, and define

$$
	\gamma(x) = (1 - p) F(x) + p (1 - F(x)).
$$

The update to the belief with each new sample $x_i$ and oracle value $z_i = Z(x_i)$ is given by:

$$
	f(y | x_i) =
		\begin{cases}
			\begin{cases}
				p f(y)/\gamma(x_i), &y \geq x_i \\
				(1 - p) f(y) / \gamma(x_i), &y < x_i \\
			\end{cases} &z_i = 1, \\
			\begin{cases}
				(1 - p) f(y) / (1 - \gamma(x_i), &y \geq x_i\\
				p f(y) / (1 - \gamma(x_i)), &y < x_i
			\end{cases} &z_i = 0,
		\end{cases}
$$

### Example

Let $f(x) = \mathcal{U}(0,1) = 1$, with fixed $1/2 < p \leq 1$, and let $x_1 \in (0,1)$. Then $F(x_1) = x_1$, and $\gamma(x_1) = (1 - p) x_1 + p (1 - x_1)$.
Let us assume that $z_1 = 1$; then the updated belief is:

$$
	f(x) =
		\begin{cases}
			\frac{(1-p)}{(1-p)x_1 + p(1-x_1)}, &x < x_1, \\
			\frac{p}{(1-p)x_1 + p(1-x_1)}, &x \geq x_1
		\end{cases},
$$
i.e., it shifts the previously uniformly distributed probability density to the left and right of $x_1$ according to the oracle.

## Implementation

One should specify a prior belief $f(x)$ -- this is typically just an uninformative uniform distribution over $\Omega: f(x) = \mathcal{U}(a,b)$.
In principle, one can approximate any prior with a $\mathcal{C}^0$ (piecewise constant) input, if desired.
The module uses an in-built `Sparse[Cumulative]Distribution{T}` type to represent the belief $f$, which assumes a piecewise constant (i.e. $\mathcal{C}^0$) prior.
The restriction to $\mathcal{C}^0$ beliefs is well-behaved because the update to the belief is multiplicative on each subinterval, so subdivision of each subdomain is sufficient for the posterior belief to have the same polynomial order as the prior belief (i.e. piecewise constant).

Because the normalisation $\gamma(x_i)$ (or $1 - \gamma(x_i)$) is just the total mass of the reweighted belief, `update!` splits the interval containing $x_i$, multiplies the density on either side by $p$ or $1-p$, and renormalises; it never evaluates $\gamma$ explicitly.

The CDF $F(x) = \int_{a}^{x} \mathrm{d}x' f(x')$ (`cumsum(f)`) is represented as a `SparseCumulativeDistribution{T}`, which runs from $F(a) = 0$ to $F(b) = 1$ and is piecewise linear between the knots.
Quantiles $F^{-1}(q)$ (`quantile(f, q)`, `median(f)`, extending `Statistics`) are evaluated by inverting this piecewise-linear function.

The bisection procedure will then sample the initial domain
according to the median rule (i.e. $x_1 = x: F(x) = \frac{1}{2}$), and update the belief according to the oracle values returned from the sample point $z_i = Z(x_i)$: $f(x | \{z_i\}_{i=1}^{n})$.

```julia
using ProbabilisticBisection
Z(x) = x <= 0.3                               # oracle: true if x is at or left of the root
prob = ProbabilisticRootFindingProblem(Z, 0 .. 1, 1.0)   # domain, p; optional `prior = SparseDistribution(...)`
sol = solve(prob; reltol=1e-6)                # CommonSolve.solve
sol.root, sol.interval, sol.converged         # posterior median, 95% credible interval, Bool
```

`sol.belief` is the posterior, and `sol.queries`/`sol.responses` record the oracle calls in order; `beliefs(sol)` replays them from `prob.prior` to give every intermediate belief. `solve` does not modify `prob`.

For testing and experiments, `NoisyOracle(root, p; rng)` is a synthetic oracle with a known root that answers correctly with probability `p`; pass an explicit `rng` (e.g. `Xoshiro(1)`) for reproducible runs.

### Convergence

The procedure stops when the equal-tailed $1-\alpha$ credible interval of the belief, $[F^{-1}(\alpha/2), F^{-1}(1-\alpha/2)]$ (`credible_interval(f; α)`), is narrower than `reltol * width(a .. b) + abstol` (defaults: $\alpha = 1/20$, `reltol = 1e-6`, `abstol = 0`), or after `maxiters` queries (then `sol.converged == false`).
It also stops, as converged, once no floating-point number lies strictly between the interval's endpoints, since no query can narrow it further; so a tolerance below machine resolution (e.g. `reltol = 0`) yields an interval one ulp wide rather than wasted oracle calls.
Since the belief is the exact posterior when $p$ is correct, the interval is calibrated: in testing the root lay inside the final 95% interval in about 95% of runs, for every $p$ tried.
For $p = 1$ this reduces to classical bisection.
For a noisy oracle it costs more queries: with tolerance $10^{-3}$ on $(0,1)$, the median number of queries was about 22 for $p = 0.9$, 65 for $p = 0.75$, and 420 for $p = 0.6$.

Each query adds at most one knot.
Inside `solve`, the belief is held in a balanced binary search tree (a treap, one node per interval, with subtree masses and lazily applied multipliers), so that with $n$ knots the update, the median and the credible interval each cost $O(\log n)$ expected time.
Building the tree from the prior and returning the posterior as a `SparseDistribution` cost $O(n_0)$ and $O(n_0 + K)$, so $K$ queries from $n_0$ knots cost $O(n_0 + K \log(n_0 + K))$ in total; the tree uses about four times the memory of the two knot vectors.
Applying `update!` to a `SparseDistribution` directly (e.g. to replay a solution) costs $O(n)$ per update.

In practice: about 0.3–0.7 µs per query for up to $10^4$ queries from a two-knot prior, about 45 ms in total for 20 queries from a $10^6$-knot prior (mostly converting to and from the tree), and a few µs for a whole typical solve.

## Plotting

Loading any Makie backend (`GLMakie`, `CairoMakie`, `WGLMakie`, ...) alongside this package activates the `ProbabilisticBisectionMakieExt` extension. Makie is not a hard dependency.
It lets you pass the distribution types directly to Makie:

```julia
using ProbabilisticBisection, CairoMakie

sol = solve(ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 1, 0.9); reltol=1e-3)

f = SparseDistribution([0.0, 0.25, 1.0], [3.0, 1.0])
fig, ax, _ = lines(f)          # piecewise-constant belief f(x), drawn as a staircase
lines!(ax, cumsum(f))          # piecewise-linear CDF F(x)
lines!(ax, sol)                # posterior belief of a ProbabilisticRootFindingSolution
```

`plot(f)` defaults to `lines`, and any point-based plot (`scatter`, `scatterlines`, ...) also accepts these types.
Each call copies the current state of `f`, so plotting while updating a belief records each iteration.

A full interactive example is in `demo/`; it has its own environment:

```sh
julia --project=demo -e 'using Pkg; Pkg.instantiate()'
julia --project=demo demo/demo.jl     # opens a window; exits when it is closed
```

To explore interactively, `include("demo/demo.jl")` in a REPL started with `julia --project=demo`, then call `setup_problem()`, `solve(problem; reltol=1e-3, maxiters=256)` and `plot_solution(solution)` separately.

[^1]: [Waeber, Rolf, Peter I. Frazier, and Shane G. Henderson. "Bisection search with noisy responses." SIAM Journal on Control and Optimization 51, no. 3 (2013): 2261-2279.](https://doi.org/10.1137/120861898)