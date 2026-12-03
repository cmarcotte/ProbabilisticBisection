"""
    ProbabilisticRootFindingProblem(oracle, a .. b, p; prior = SparseDistribution(a .. b))

Locate the root `x*` in the interval `a .. b` from a noisy `oracle(x)::Bool`, which reports
`x ≤ x*` correctly with probability `1/2 < p ≤ 1`, independently at each query. The target
needs exactly one sign change in `a .. b`; it need not be continuous. The `prior` belief
(copied) must be supported on all of `a .. b`: its end knots must equal `a` and `b` in the
coarser of the two precisions, and are then set to `a` and `b` exactly.
"""
struct ProbabilisticRootFindingProblem{T<:AbstractFloat,O}
   oracle::O
   domain::ClosedInterval{T}
   p::T
   prior::SparseDistribution{T}
   function ProbabilisticRootFindingProblem{T,O}(oracle::O, domain::ClosedInterval{T}, p::T, prior::SparseDistribution{T}) where {T<:AbstractFloat,O}
      1 // 2 < p <= 1 || throw(ArgumentError("oracle reliability p must satisfy 1/2 < p ≤ 1"))
      support(prior) == domain || throw(ArgumentError("prior support $(support(prior)) must equal the domain $domain"))
      return new{T,O}(oracle, domain, p, prior)
   end
end

function ProbabilisticRootFindingProblem(oracle, domain::AbstractInterval{<:Real}, p::Real;
   prior::SparseDistribution=SparseDistribution(domain))
   S, D = eltype(prior.x), float(eltype(domain))
   T = float(promote_type(D, typeof(p), S))
   R = eps(S) >= eps(D) ? S : D # coarser precision
   a, b = leftendpoint(domain), rightendpoint(domain)
   (R(a) == R(first(prior.x)) && R(b) == R(last(prior.x))) ||
      throw(ArgumentError("prior support $(support(prior)) must equal the domain $domain"))
   x = collect(T, prior.x)
   x[begin], x[end] = a, b
   return ProbabilisticRootFindingProblem{T,typeof(oracle)}(oracle, ClosedInterval{T}(a, b), T(p), SparseDistribution{T}(x, prior.y))
end

"""
    ProbabilisticRootFindingSolution

Result of `solve(::ProbabilisticRootFindingProblem)`: the root estimate (posterior median),
the posterior `belief`, its `1 - α` credible `interval`, whether that interval met the
tolerance (`converged`), and the oracle `queries` and `responses` in order.
"""
struct ProbabilisticRootFindingSolution{T<:AbstractFloat,P<:ProbabilisticRootFindingProblem{T}}
   problem::P
   root::T
   belief::SparseDistribution{T}
   interval::ClosedInterval{T}
   α::T
   converged::Bool
   queries::Vector{T}
   responses::Vector{Bool}
end

"""
    solve(prob::ProbabilisticRootFindingProblem; α = 1//20, reltol = 1e-6, abstol = 0, maxiters = 1024)

Probabilistic bisection: query the oracle at the median of the belief and update the
belief, until the `1 - α` credible interval is narrower than
`reltol * width(prob.domain) + abstol`, or `maxiters` queries. `prob` is not modified.

Each query costs O(log n) for a belief with n intervals (the belief is held in an internal
balanced tree, `TreeBelief`), plus O(n₀) once to build it from the prior and to return
`belief` as a `SparseDistribution`.
"""
function CommonSolve.solve(prob::ProbabilisticRootFindingProblem{T}; α::Real=1 // 20,
   reltol::Real=T(1e-6), abstol::Real=zero(T), maxiters::Integer=1024) where {T}
   belief = TreeBelief(prob.prior) # O(log n) per query; prob.prior is not modified
   queries, responses = T[], Bool[]
   isconverged = converged(belief; α, reltol, abstol)
   while !isconverged && length(queries) < maxiters
      x = median(belief)
      z = prob.oracle(x)::Bool
      update!(belief, prob.p, x, z)
      push!(queries, x)
      push!(responses, z)
      isconverged = converged(belief; α, reltol, abstol)
   end
   return ProbabilisticRootFindingSolution(prob, median(belief), SparseDistribution(belief),
      credible_interval(belief; α), T(α), isconverged, queries, responses)
end

"""
    beliefs(sol::ProbabilisticRootFindingSolution) -> Vector{SparseDistribution}

The belief before the first query and after each update (`length(sol.queries) + 1`
distributions, the last equal to `sol.belief` up to rounding), reconstructed by replaying
the recorded queries and responses from the prior. Costs O(n) per query for n knots.
"""
function beliefs(sol::ProbabilisticRootFindingSolution{T}) where {T}
   f = copy(sol.problem.prior)
   history = [copy(f)]
   for (x, z) in zip(sol.queries, sol.responses)
      push!(history, copy(update!(f, sol.problem.p, x, z)))
   end
   return history
end

function Base.show(io::IO, ::MIME"text/plain", prob::ProbabilisticRootFindingProblem{T}) where {T}
   print(io, "ProbabilisticRootFindingProblem{$T} on ", prob.domain, " with p = ", prob.p)
end

function Base.show(io::IO, ::MIME"text/plain", sol::ProbabilisticRootFindingSolution{T}) where {T}
   println(io, "ProbabilisticRootFindingSolution{$T}")
   println(io, "  root:      ", sol.root)
   level = round(100 * (1 - sol.α); sigdigits=3)
   println(io, "  interval:  ", sol.interval, " (", isinteger(level) ? Int(level) : level, "% credible)")
   print(io, "  converged: ", sol.converged, " after ", length(sol.queries), " queries")
end
