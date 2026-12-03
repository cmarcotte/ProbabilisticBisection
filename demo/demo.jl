# Probabilistic bisection demo.
#
# Run from the repository root with:
#    julia --project=demo -e 'using Pkg; Pkg.instantiate()'
#    julia --project=demo demo/demo.jl
#
# `main` is the program entry point (`@main`, Julia ≥ 1.11). It is called automatically
# after non-interactive runs (`julia demo/demo.jl`, and also `julia -e '...'`), but not
# in the REPL. To work interactively, `include("demo/demo.jl")` in a REPL and call
# the functions step by step:
#    problem  = setup_problem()
#    solution = solve(problem; reltol=1e-3, maxiters=256)
#    fig      = plot_solution(solution)
using ProbabilisticBisection, GLMakie

"""
    setup_problem(; domain = 0 .. 1, root, p)

Problem on `domain` with a `NoisyOracle` hiding `root`, correct with probability `p`
(by default, both random). The root is only known to the oracle: `problem.oracle.root`.
"""
function setup_problem(;
    domain = 0.0 .. 1.0,
    root = (3minimum(domain) + maximum(domain)) / 4 + 1.0e-3rand(),
    p = (1 + rand()) / 2,
)
    root in domain || throw(ArgumentError("root must lie in $domain"))
    return ProbabilisticRootFindingProblem(NoisyOracle(root, p), domain, p)
end

"""
    log_safe(f)

Staircase vertices of the belief `f` with zero densities replaced by `NaN`, so a log-scale
axis shows them as gaps (log 0 = -∞) instead of failing to set its limits.
"""
log_safe(f::SparseDistribution) = [
    Point2(x, y > 0 ? y : oftype(y, NaN))
    for (x, y) in only(Makie.convert_arguments(Lines, f))
]

"""
    plot_solution(solution)

Top: the noiseless oracle and the noisy queries. Bottom: the belief `f(x)` after up to 16
evenly spaced updates, coloured from first (tomato) to last (olive), and the final credible
interval. The density axis is logarithmic; zero densities (e.g. ruled out by an exact
oracle, `p = 1`) are left blank.
"""
function plot_solution(sol::ProbabilisticRootFindingSolution)
    (; domain, p, oracle) = sol.problem
    a, b = extrema(domain)
    r = oracle.root

    fig = Figure()
    ax_z = Axis(
        fig[1, 1];
        ylabel = "Z(x; p)",
        title = "p = $(round(p; digits = 4)), root = $(round(r; digits = 4)), estimate = $(round(sol.root; digits = 4))",
    )
    ax_f = Axis(fig[2, 1]; xlabel = "x", ylabel = "f(x)", yscale = log2)
    linkxaxes!(ax_z, ax_f)

    lines!(
        ax_z,
        [a, r, r, b],
        [1, 1, 0, 0];
        color = :black,
        linewidth = 2,
        label = "E[Z(x; p)] = Z(x; p = 1)",
    )
    isempty(sol.queries) ||
        scatter!(ax_z, sol.queries, sol.responses; color = :black, label = "Z(x; p)")

    level = round(100 * (1 - sol.α); sigdigits = 3)
    vspan!(
        ax_f,
        extrema(sol.interval)...;
        color = (:gray, 0.2),
        label = "$(isinteger(level) ? Int(level) : level)% credible interval",
    )
    vlines!(ax_f, [r]; color = :gray, linestyle = :dash, label = "root")
    history = beliefs(sol)
    N = length(history)
    colors = range(
        Makie.HSL(colorant"tomato"),
        stop = Makie.HSL(colorant"olive"),
        length = max(N, 2),
    )
    for n in unique(round.(Int, range(1, N; length = min(N, 16))))
        # at most 16 snapshots, incl. first and last
        label = n == 1 ? "f(x)" : n == N ? "f(x | x₁…xₙ)" : nothing
        lines!(ax_f, log_safe(history[n]); linewidth = 1 + n / N, color = colors[n], label)
    end

    axislegend(ax_z; merge = true, unique = true)
    axislegend(ax_f; merge = true, unique = true)
    return fig
end

function (@main)(args)
    problem = setup_problem()
    solution = solve(problem; reltol = 1.0e-8, maxiters = 2^12)
    println("true root = ", problem.oracle.root)
    show(stdout, MIME"text/plain"(), solution)
    println()
    wait(display(plot_solution(solution))) # keep the window open until closed
    return 0
end
