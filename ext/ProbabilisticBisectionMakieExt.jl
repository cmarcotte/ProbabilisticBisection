module ProbabilisticBisectionMakieExt

using ProbabilisticBisection: SparseDistribution, SparseCumulativeDistribution, ProbabilisticRootFindingSolution
import Makie

#=
# Plotting support for any Makie backend (GLMakie, CairoMakie, WGLMakie, ...).
#
#   lines(f)              # piecewise-constant belief f(x) drawn as a staircase
#   lines!(ax, cumsum(f)) # piecewise-linear CDF F(x)
#   plot(f)               # same as lines(f)
#   lines(sol)            # posterior belief of a ProbabilisticRootFindingSolution
#
# Any point-based plot type (lines, scatter, scatterlines, band, ...) accepts
# these types. Each call converts the current state into new arrays, so plotting
# inside a bisection loop records a snapshot of the belief at that iteration.
=#

"""
    staircase(f::SparseDistribution)

Vertices of the polyline tracing the piecewise-constant density `f`:
`(x₁, y₁), (x₂, y₁), (x₂, y₂), (x₃, y₂), …, (xₙ₊₁, yₙ)`.
"""
function staircase(f::SparseDistribution{T}) where {T<:Real}
   xs = repeat(f.x; inner=2)[begin+1:end-1]
   ys = repeat(f.y; inner=2)
   return Makie.Point2{T}.(xs, ys)
end

Makie.plottype(::SparseDistribution) = Makie.Lines
Makie.plottype(::SparseCumulativeDistribution) = Makie.Lines
Makie.plottype(::ProbabilisticRootFindingSolution) = Makie.Lines

Makie.convert_arguments(P::Makie.PointBased, f::SparseDistribution) =
   Makie.convert_arguments(P, staircase(f))

Makie.convert_arguments(P::Makie.PointBased, F::SparseCumulativeDistribution) =
   Makie.convert_arguments(P, F.x, F.y)

Makie.convert_arguments(P::Makie.PointBased, sol::ProbabilisticRootFindingSolution) =
   Makie.convert_arguments(P, sol.belief)

end # module
