"""
    TreeBelief(f::SparseDistribution)
    SparseDistribution(t::TreeBelief)

Internal working form of a piecewise-constant belief, used by `solve`. It holds the same
distribution as a `SparseDistribution`, as a treap (a randomised balanced binary search
tree) with one node per interval `[xl, xr)`, in order of position. Each node stores its
interval's endpoints and mass, the total mass of its subtree, and a multiplier still owed to
its children (applied lazily, on the way down).

`update!`, `quantile` and `converged` cost O(log n) expected for n intervals, instead of
O(n); conversion from and to a `SparseDistribution` costs O(n). Nodes live in flat arrays
indexed by node id (0 = no node). Heap priorities are a fixed hash of the node id, so the
tree never draws from the global random number generator.
"""
mutable struct TreeBelief{T<:AbstractFloat}
   const left::Vector{Int}
   const right::Vector{Int}
   const xl::Vector{T}
   const xr::Vector{T}
   const mass::Vector{T}    # own mass; exact once the ancestors' pending multipliers are pushed down
   const total::Vector{T}   # mass of the subtree
   const pending::Vector{T} # multiplier owed to the children
   const support::ClosedInterval{T}
   root::Int
end

"""SplitMix64 hash of the node id: a fixed pseudo-random heap priority."""
@inline function priority(i::Int)
   z = (i % UInt64) * 0x9e3779b97f4a7c15
   z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
   z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
   return z ⊻ (z >> 31)
end

support(t::TreeBelief) = t.support

@inline subtotal(t::TreeBelief{T}, i::Int) where {T} = i == 0 ? zero(T) : @inbounds t.total[i]

"""Multiply the whole subtree `i` by `c` (its children are owed `c` via `pending`)."""
@inline function scale!(t::TreeBelief, i::Int, c)
   i == 0 && return nothing
   @inbounds t.mass[i] *= c
   @inbounds t.total[i] *= c
   @inbounds t.pending[i] *= c
   return nothing
end

"""Pass node `i`'s pending multiplier on to its children."""
@inline function pushdown!(t::TreeBelief, i::Int)
   @inbounds c = t.pending[i]
   isone(c) && return nothing
   @inbounds scale!(t, t.left[i], c)
   @inbounds scale!(t, t.right[i], c)
   @inbounds t.pending[i] = one(c)
   return nothing
end

"""Recompute node `i`'s subtree mass from its children."""
@inline pull!(t::TreeBelief, i::Int) = @inbounds t.total[i] = subtotal(t, t.left[i]) + t.mass[i] + subtotal(t, t.right[i])

function node!(t::TreeBelief{T}, xl::T, xr::T, m::T) where {T}
   push!(t.left, 0); push!(t.right, 0)
   push!(t.xl, xl); push!(t.xr, xr)
   push!(t.mass, m); push!(t.total, m); push!(t.pending, one(T))
   return lastindex(t.mass)
end

"""Join subtrees `a` and `b`, all of whose intervals lie left of all of `b`'s."""
function join!(t::TreeBelief, a::Int, b::Int)::Int
   (a == 0 || b == 0) && return a + b
   if priority(a) > priority(b)
      pushdown!(t, a)
      t.right[a] = join!(t, t.right[a], b)
      pull!(t, a)
      return a
   else
      pushdown!(t, b)
      t.left[b] = join!(t, a, t.left[b])
      pull!(t, b)
      return b
   end
end

"""Partition subtree `i` into the intervals starting left of `x`, and the rest."""
function partition!(t::TreeBelief, i::Int, x)::Tuple{Int,Int}
   i == 0 && return (0, 0)
   pushdown!(t, i)
   if t.xl[i] < x
      a, b = partition!(t, t.right[i], x)
      t.right[i] = a
      pull!(t, i)
      return (i, b)
   else
      a, b = partition!(t, t.left[i], x)
      t.left[i] = b
      pull!(t, i)
      return (a, i)
   end
end

"""Right end of the last interval in subtree `i`."""
function last_xr(t::TreeBelief, i::Int)
   while t.right[i] != 0
      i = t.right[i]
   end
   return t.xr[i]
end

"""Cut the last interval of subtree `i` at `x` (strictly inside it), keeping its density;
return the new node holding `[x, xr)`, which is not yet part of any tree."""
function cut_last!(t::TreeBelief{T}, i::Int, x::T)::Int where {T}
   pushdown!(t, i)
   if t.right[i] != 0
      j = cut_last!(t, t.right[i], x)
      pull!(t, i)
      return j
   end
   xl, xr = t.xl[i], t.xr[i]
   density = t.mass[i] / (xr - xl)
   t.xr[i] = x
   t.mass[i] = density * (x - xl)
   pull!(t, i)
   return node!(t, x, xr, density * (xr - x))
end

function TreeBelief(f::SparseDistribution{T}) where {T}
   n = length(f.y)
   mass = [(f.x[k+1] - f.x[k]) * f.y[k] for k in 1:n]
   t = TreeBelief{T}(zeros(Int, n), zeros(Int, n), f.x[begin:end-1], f.x[begin+1:end],
      mass, copy(mass), ones(T, n), support(f), 0)
   # O(n) construction of the treap over nodes already in position order (a Cartesian tree):
   # a node leaves the stack only once its subtree is complete, so its total is final then.
   stack = Int[]
   for i in 1:n
      last = 0
      while !isempty(stack) && priority(stack[end]) < priority(i)
         last = pop!(stack)
         pull!(t, last)
      end
      t.left[i] = last
      isempty(stack) || (t.right[stack[end]] = i)
      push!(stack, i)
   end
   t.root = first(stack)
   while !isempty(stack)
      pull!(t, pop!(stack))
   end
   return t
end

function SparseDistribution(t::TreeBelief{T}) where {T}
   n = length(t.mass)
   x, y = Vector{T}(undef, n + 1), Vector{T}(undef, n)
   stack, i, k = Int[], t.root, 0
   while i != 0 || !isempty(stack) # in-order traversal, pushing multipliers down on the way
      while i != 0
         pushdown!(t, i)
         push!(stack, i)
         i = t.left[i]
      end
      i = pop!(stack)
      k += 1
      x[k], y[k] = t.xl[i], t.mass[i] / (t.xr[i] - t.xl[i])
      i = t.right[i]
   end
   x[end] = rightendpoint(t.support)
   return SparseDistribution{T}(x, y)
end

function update!(t::TreeBelief{T}, p::Real, x::Real, z::Bool) where {T}
   1 // 2 < p <= 1 || throw(ArgumentError("oracle reliability p must satisfy 1/2 < p ≤ 1"))
   x in support(t) || throw(ArgumentError("query point x must lie in $(support(t))"))
   ξ = T(x)
   right, left = z ? (T(p), one(T) - T(p)) : (one(T) - T(p), T(p))
   a, b = partition!(t, t.root, ξ)
   if a != 0 && last_xr(t, a) > ξ # ξ lies inside an interval: cut it
      b = join!(t, cut_last!(t, a, ξ), b)
   end
   scale!(t, a, left)
   scale!(t, b, right)
   t.root = join!(t, a, b)
   m = t.total[t.root]
   (isfinite(m) && m > 0) || throw(ArgumentError("total mass must be positive and finite"))
   scale!(t, t.root, inv(m))
   return t
end

function quantile(t::TreeBelief{T}, q::Real)::T where {T}
   0 <= q <= 1 || throw(ArgumentError("quantile level must lie in [0, 1]"))
   iszero(q) && return leftendpoint(t.support)
   i = t.root
   target = T(q) * t.total[i]
   while true # descend to the interval where the cumulative mass reaches q
      pushdown!(t, i)
      l = t.left[i]
      if l != 0 && target <= t.total[l]
         i = l
         continue
      end
      target -= subtotal(t, l)
      m = t.mass[i]
      if target <= m || t.right[i] == 0
         return m > 0 ? min(t.xl[i] + target / m * (t.xr[i] - t.xl[i]), t.xr[i]) : t.xl[i]
      end
      target -= m
      i = t.right[i]
   end
end

median(t::TreeBelief) = quantile(t, 1 // 2)

function credible_interval(t::TreeBelief; α::Real=1 // 20)
   0 < α < 1 || throw(ArgumentError("α must lie in (0, 1)"))
   return quantile(t, α / 2) .. quantile(t, 1 - α / 2)
end

function converged(t::TreeBelief{T}; α::Real=1 // 20, reltol::Real=T(1e-6), abstol::Real=zero(T)) where {T}
   I = credible_interval(t; α)
   return width(I) < reltol * width(support(t)) + abstol || rightendpoint(I) <= nextfloat(leftendpoint(I))
end
