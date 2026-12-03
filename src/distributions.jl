abstract type AbstractSparseDistribution{T<:AbstractFloat} end

"""Internal tag: construct without copying or validating (caller guarantees the invariants)."""
struct Unchecked end

"""
    SparseDistribution(x, y)
    SparseDistribution(x)
    SparseDistribution(a .. b)

Piecewise-constant probability density on the knots `x₁ < x₂ < … < xₙ`: the density is
`yₖ` on `[xₖ, xₖ₊₁)` (and `yₙ₋₁` at `xₙ`), zero outside `x₁ .. xₙ`. The input arrays are
copied and `y` is normalised to unit mass. `SparseDistribution(x)` and
`SparseDistribution(a .. b)` are uniform.
"""
struct SparseDistribution{T<:AbstractFloat} <: AbstractSparseDistribution{T}
   x::Vector{T}
   y::Vector{T}
   function SparseDistribution{T}(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) where {T<:AbstractFloat}
      f = new{T}(collect(T, x), collect(T, y))
      check_knots(f.x)
      length(f.x) == length(f.y) + 1 || throw(ArgumentError("need length(x) == length(y) + 1"))
      all(yₖ -> isfinite(yₖ) && yₖ >= 0, f.y) || throw(ArgumentError("density values must be finite and non-negative"))
      return normalize!(f)
   end
end

SparseDistribution(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) =
   SparseDistribution{float(promote_type(eltype(x), eltype(y)))}(x, y)
SparseDistribution(x::AbstractVector{<:Real}) = SparseDistribution(x, ones(float(eltype(x)), max(length(x) - 1, 0)))
SparseDistribution(I::AbstractInterval{<:Real}) = SparseDistribution([leftendpoint(I), rightendpoint(I)])

Base.copy(f::SparseDistribution{T}) where {T} = SparseDistribution{T}(f.x, f.y)

"""
    SparseCumulativeDistribution(x, y)

Piecewise-linear cumulative distribution through the points `(xₖ, yₖ)`, with
`y₁ = 0 ≤ y₂ ≤ … ≤ yₙ = 1`; zero left of `x₁` and one right of `xₙ`. Usually built by
`cumsum(f::SparseDistribution)`.
"""
struct SparseCumulativeDistribution{T<:AbstractFloat} <: AbstractSparseDistribution{T}
   x::Vector{T}
   y::Vector{T}
   function SparseCumulativeDistribution{T}(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) where {T<:AbstractFloat}
      F = new{T}(collect(T, x), collect(T, y))
      check_knots(F.x)
      length(F.x) == length(F.y) || throw(ArgumentError("need length(x) == length(y)"))
      (iszero(first(F.y)) && isone(last(F.y)) && issorted(F.y)) ||
         throw(ArgumentError("CDF values must be non-decreasing from 0 to 1"))
      return F
   end
   SparseCumulativeDistribution{T}(x::Vector{T}, y::Vector{T}, ::Unchecked) where {T<:AbstractFloat} = new{T}(x, y)
end

SparseCumulativeDistribution(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) =
   SparseCumulativeDistribution{float(promote_type(eltype(x), eltype(y)))}(x, y)

function check_knots(x::Vector{<:AbstractFloat})
   length(x) >= 2 || throw(ArgumentError("need at least two knots"))
   all(isfinite, x) || throw(ArgumentError("knots must be finite"))
   all(k -> x[k] < x[k+1], firstindex(x):lastindex(x)-1) || throw(ArgumentError("knots must be strictly increasing"))
   return nothing
end

"""Support `x₁ .. xₙ` of a sparse distribution."""
support(f::AbstractSparseDistribution) = first(f.x) .. last(f.x)

"""Total mass `∑ₖ (xₖ₊₁ - xₖ) yₖ` of `f` (one, unless `f` is being updated)."""
Base.sum(f::SparseDistribution) = sum(k -> (f.x[k+1] - f.x[k]) * f.y[k], eachindex(f.y))

function normalize!(f::SparseDistribution, m=sum(f))
   (isfinite(m) && m > 0) || throw(ArgumentError("total mass must be positive and finite"))
   f.y ./= m
   return f
end

function (f::SparseDistribution{T})(x::Real) where {T}
   x in support(f) || return zero(T)
   return f.y[min(searchsortedlast(f.x, x), lastindex(f.y))]
end

function (F::SparseCumulativeDistribution{T})(x::Real) where {T}
   x <= first(F.x) && return zero(T)
   x >= last(F.x) && return one(T)
   k = searchsortedlast(F.x, x)
   return F.y[k] + (T(x) - F.x[k]) * (F.y[k+1] - F.y[k]) / (F.x[k+1] - F.x[k])
end

"""
    cumsum(f::SparseDistribution) -> SparseCumulativeDistribution

CDF `F(x) = ∫ₐˣ f(x′) dx′` of `f`. The result owns its arrays and is unaffected by later updates of `f`.
"""
function Base.cumsum(f::SparseDistribution{T}) where {T}
   masses = ((f.x[k+1] - f.x[k]) * f.y[k] for k in eachindex(f.y)) # lazy: mass of each interval
   F = Vector{T}(undef, length(f.x))
   F[begin] = zero(T)
   copyto!(@view(F[begin+1:end]), Iterators.accumulate(+, masses))
   F ./= last(F)
   # f's invariants (sorted finite knots, y ≥ 0, positive mass) already guarantee a valid CDF
   return SparseCumulativeDistribution{T}(copy(f.x), F, Unchecked())
end

"""
    quantile(F::SparseCumulativeDistribution, q)
    quantile(f::SparseDistribution, q)

Smallest `x` with `F(x) ≥ q`, for `0 ≤ q ≤ 1`.
"""
function quantile(F::SparseCumulativeDistribution{T}, q::Real) where {T}
   0 <= q <= 1 || throw(ArgumentError("quantile level must lie in [0, 1]"))
   k = searchsortedfirst(F.y, T(q))
   k == firstindex(F.y) && return first(F.x)
   return F.x[k-1] + (T(q) - F.y[k-1]) * (F.x[k] - F.x[k-1]) / (F.y[k] - F.y[k-1])
end

quantile(f::SparseDistribution, q::Real) = quantile(cumsum(f), q)
median(d::AbstractSparseDistribution) = quantile(d, 1 // 2)

"""
    credible_interval(f; α = 1//20) -> ClosedInterval

Equal-tailed `1 - α` credible interval of `f::SparseDistribution` (or of its CDF).
"""
function credible_interval(F::SparseCumulativeDistribution; α::Real=1 // 20)
   0 < α < 1 || throw(ArgumentError("α must lie in (0, 1)"))
   return quantile(F, α / 2) .. quantile(F, 1 - α / 2)
end

credible_interval(f::SparseDistribution; α::Real=1 // 20) = credible_interval(cumsum(f); α)

"""
    converged(f; α = 1//20, reltol = 1e-6, abstol = 0) -> Bool

True when the `1 - α` credible interval of `f::SparseDistribution` (or of its CDF) is
narrower than `reltol * width(support(f)) + abstol`, or when no floating-point number lies
strictly between its endpoints, so that no query can narrow it further.
"""
function converged(F::SparseCumulativeDistribution{T}; α::Real=1 // 20, reltol::Real=T(1e-6), abstol::Real=zero(T)) where {T}
   I = credible_interval(F; α)
   return width(I) < reltol * width(support(F)) + abstol || rightendpoint(I) <= nextfloat(leftendpoint(I))
end

converged(f::SparseDistribution{T}; α::Real=1 // 20, reltol::Real=T(1e-6), abstol::Real=zero(T)) where {T} =
   converged(cumsum(f); α, reltol, abstol)

"""Insert a knot at `x ∈ support(f)` (if not already present); return its index."""
function split!(f::SparseDistribution, x::Real)
   k = searchsortedlast(f.x, x)
   f.x[k] == x && return k
   insert!(f.x, k + 1, x)
   insert!(f.y, k + 1, f.y[k])
   return k + 1
end

"""
    update!(f::SparseDistribution, p, x, z::Bool) -> f

Bayesian update of the belief `f` after the oracle, which is correct with probability
`1/2 < p ≤ 1`, answered `z` at `x`: `z == true` means the root lies at or to the right of `x`.
The density right of `x` is scaled by `p` (or `1 - p` if `z == false`), the left by the
complement, and the result renormalised.
"""
function update!(f::SparseDistribution{T}, p::Real, x::Real, z::Bool) where {T}
   1 // 2 < p <= 1 || throw(ArgumentError("oracle reliability p must satisfy 1/2 < p ≤ 1"))
   x in support(f) || throw(ArgumentError("query point x must lie in $(support(f))"))
   k = split!(f, T(x))
   right, left = z ? (T(p), one(T) - T(p)) : (one(T) - T(p), T(p))
   m = zero(T) # new total mass, accumulated in the same pass as the reweighting
   for i in eachindex(f.y)
      f.y[i] *= ifelse(i < k, left, right)
      m += (f.x[i+1] - f.x[i]) * f.y[i]
   end
   return normalize!(f, m)
end
