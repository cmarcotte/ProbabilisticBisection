"Depth of the treap (number of nodes on the longest root-to-leaf path)."
function depth(t::PB.TreeBelief, i=t.root)
   i == 0 && return 0
   return 1 + max(depth(t, t.left[i]), depth(t, t.right[i]))
end

"`n` distinct sorted knots spanning [0, 1]."
knots(T, n) = (x = unique!(sort!(T[0; rand(T, n - 2); 1])); length(x) == n ? x : knots(T, n))

@testset "TreeBelief" begin

   @testset "Round trip" for T in (Float32, Float64), n in (2, 3, 10, 1000)
      x = knots(T, n)
      f = SparseDistribution(x, rand(T, n - 1))
      t = PB.TreeBelief(f)
      g = SparseDistribution(t)
      @test g isa SparseDistribution{T}
      @test g.x == f.x
      @test g.y ≈ f.y
      @test PB.support(t) == PB.support(f)
      @test f.x == x # the prior is not modified
   end

   @testset "Balanced" begin
      n = 2^16
      t = PB.TreeBelief(SparseDistribution(collect(range(0.0, 1.0; length=n + 1))))
      @test depth(t) <= 4 * log2(n) # expected depth ≈ 2 ln n ≈ 1.4 log2 n
      for _ in 1:2000
         PB.update!(t, 0.7, median(t), rand(Bool))
      end
      @test depth(t) <= 4 * log2(n + 2000)
   end

   @testset "Replay matches SparseDistribution updates" for T in (Float32, Float64)
      for trial in 1:100
         n = rand((2, 10, 500))
         f = SparseDistribution(knots(T, n), rand(T, n - 1))
         t = PB.TreeBelief(f)
         p = T(1 // 2) + T(1 // 2) * rand(T)
         for _ in 1:rand(1:200)
            x = if rand() < 0.1
               rand((zero(T), one(T)))                   # domain endpoints
            elseif rand() < 0.2 && length(f.x) > 2
               f.x[rand(2:length(f.x)-1)]                # an existing knot
            else
               median(f)
            end
            z = rand(Bool)
            PB.update!(f, p, x, z)
            PB.update!(t, p, x, z)
         end
         g = SparseDistribution(t)
         @test g.x == f.x
         @test isapprox(g.y, f.y; rtol=sqrt(eps(T)))
         w = width(credible_interval(f))
         for q in (0, 1 // 40, 1 // 4, 1 // 2, 3 // 4, 39 // 40) # q = 1 is ill-conditioned in both forms
            @test abs(quantile(t, q) - quantile(f, q)) <= sqrt(eps(T)) * max(w, eps(T))
         end
         @test PB.converged(t; reltol=T(1e-3)) == PB.converged(f; reltol=T(1e-3))
      end
   end

   @testset "Exact oracle zeroes the excluded side" begin
      t = PB.TreeBelief(SparseDistribution(0 .. 1))
      PB.update!(t, 1, 0.5, false)
      g = SparseDistribution(t)
      @test g.x == [0.0, 0.5, 1.0] && g.y ≈ [2.0, 0.0]
      @test quantile(t, 1 // 2) ≈ 0.25
      @test_throws ArgumentError PB.update!(t, 1, 0.5, true) # contradicts the belief
   end

   @testset "Errors" begin
      t = PB.TreeBelief(SparseDistribution(0 .. 1))
      @test_throws ArgumentError PB.update!(t, 0.5, 0.5, true)
      @test_throws ArgumentError PB.update!(t, 1.1, 0.5, true)
      @test_throws ArgumentError PB.update!(t, 0.9, 1.5, true)
      @test_throws ArgumentError quantile(t, -0.1)
      @test_throws ArgumentError credible_interval(t; α=1)
   end

   @testset "solve leaves the global RNG untouched" begin
      prob = ProbabilisticRootFindingProblem(x -> x <= 0.3, 0 .. 1, 1.0) # deterministic oracle
      Random.seed!(7); a = rand()
      Random.seed!(7); solve(prob); b = rand()
      @test a == b
   end

   @testset "Large prior" begin
      n = 10^5
      x = sort!([0.0; rand(n - 2); 1.0])
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.8), 0 .. 1, 0.8; prior=SparseDistribution(x))
      sol = solve(prob; reltol=1e-4)
      @test sol.converged
      @test length(sol.belief.x) == n + length(unique(setdiff(sol.queries, x)))
      @test 0.3 in sol.interval || abs(sol.root - 0.3) < 1e-3
   end
end
