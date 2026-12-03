"""
    NoisyOracle(root, p; rng = Random.default_rng())

Synthetic oracle with a known `root`, for testing, benchmarking and demonstrations:
`oracle(x)` reports `x ≤ root` correctly with probability `1/2 < p ≤ 1`, independently at
each call, drawing from `rng`.
"""
struct NoisyOracle{T<:AbstractFloat,R<:AbstractRNG}
   root::T
   p::T
   rng::R
   function NoisyOracle{T,R}(root::T, p::T, rng::R) where {T<:AbstractFloat,R<:AbstractRNG}
      isfinite(root) || throw(ArgumentError("root must be finite"))
      1 // 2 < p <= 1 || throw(ArgumentError("oracle reliability p must satisfy 1/2 < p ≤ 1"))
      return new{T,R}(root, p, rng)
   end
end

function NoisyOracle(root::Real, p::Real; rng::AbstractRNG=Random.default_rng())
   T = float(promote_type(typeof(root), typeof(p)))
   return NoisyOracle{T,typeof(rng)}(T(root), T(p), rng)
end

(o::NoisyOracle)(x::Real) = (rand(o.rng) <= o.p) == (x <= o.root)
