@testset "ProbabilisticBisection" begin

   @testset "Constructors" begin
      for T in (Float32, Float64)
         x, y = T[0, 1 // 4, 1], T[3, 1]
         f = SparseDistribution(x, y)
         @test f isa SparseDistribution{T}
         @test x == T[0, 1 // 4, 1] && y == T[3, 1] # inputs neither normalised nor aliased
         @test f.x !== x && f.y !== y
         @test sum(f) ≈ 1
         @test f.y ≈ T[2, 2 // 3]
      end
      @test SparseDistribution([0, 2]) isa SparseDistribution{Float64}
      @test SparseDistribution([0, 2]).y == [1 / 2]
      @test SparseDistribution(Float32[0, 1], [1.0]) isa SparseDistribution{Float64}
      @test SparseDistribution(0 .. 2).x == [0.0, 2.0]
      @test SparseDistribution(0.0f0 .. 2.0f0) isa SparseDistribution{Float32}
      @test PB.support(SparseDistribution([0.0, 0.5, 2.0])) == 0.0 .. 2.0
      f = SparseDistribution([0.0, 0.5, 2.0], [1.0, 3.0])
      g = copy(f)
      @test g.x == f.x && g.y ≈ f.y && g.x !== f.x && g.y !== f.y
      @test_throws ArgumentError SparseDistribution(1 .. 1)                       # empty interior

      @test_throws ArgumentError SparseDistribution([0.0])                        # < 2 knots
      @test_throws ArgumentError SparseDistribution([0.0, 1.0], [1.0, 1.0])       # lengths
      @test_throws ArgumentError SparseDistribution([0.0, 1.0, 0.5], [1.0, 1.0])  # unsorted
      @test_throws ArgumentError SparseDistribution([0.0, 0.5, 0.5, 1.0])         # duplicate
      @test_throws ArgumentError SparseDistribution([0.0, Inf])                   # non-finite knot
      @test_throws ArgumentError SparseDistribution([0.0, 1.0], [-1.0])           # negative
      @test_throws ArgumentError SparseDistribution([0.0, 1.0], [NaN])            # non-finite
      @test_throws ArgumentError SparseDistribution([0.0, 1.0], [0.0])            # zero mass

      @test SparseCumulativeDistribution([0, 1], [0, 1]) isa SparseCumulativeDistribution{Float64}
      @test_throws ArgumentError SparseCumulativeDistribution([0.0, 1.0], [0.0, 0.9])
      @test_throws ArgumentError SparseCumulativeDistribution([0.0, 1.0, 2.0, 3.0], [0.0, 0.6, 0.4, 1.0])
      @test_throws ArgumentError SparseCumulativeDistribution([0.0, 1.0], [0.0, 0.5, 1.0])
   end

   @testset "Evaluation" begin
      for T in (Float32, Float64)
         f = SparseDistribution(T[0, 1 // 4, 1], T[3, 1]) # density 2 on [0, 1/4), 2/3 on [1/4, 1]
         @test f(T(1 // 8)) ≈ 2
         @test f(T(1 // 2)) ≈ 2 // 3
         @test f(T(0)) ≈ 2
         @test f(T(1 // 4)) ≈ 2 // 3 # a knot belongs to the interval on its right
         @test f(T(1)) ≈ 2 // 3
         @test f(-1) == 0 && f(2) == 0
         @test f(0.125) ≈ 2 && f(0.125) isa T

         F = cumsum(f)
         @test F isa SparseCumulativeDistribution{T}
         @test F.y ≈ T[0, 1 // 2, 1]
         @test F(T(1 // 8)) ≈ 1 // 4
         @test F(T(5 // 8)) ≈ 3 // 4
         @test F(-1) == 0 && F(2) == 1
      end
   end

   @testset "cumsum, quantile, median" begin
      for T in (Float32, Float64), (a, b) in ((0, 1), (0, 4), (1, 100))
         f = SparseDistribution(T[a, b])
         @test median(f) ≈ (a + b) / 2
         f = SparseDistribution(T[a, a + (b - a) // 4, b]) # uniform, extra knot
         @test cumsum(f).y ≈ T[0, 1 // 4, 1]
         @test median(f) ≈ (a + b) / 2
         @test quantile(f, 0) == a
         @test quantile(f, 1) ≈ b
         @test quantile(f, 1 // 8) ≈ a + (b - a) / 8
         @test quantile(f, 3 // 4) ≈ a + 3(b - a) / 4
      end
      f = SparseDistribution([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 1.0]) # zero mass on [1, 2)
      @test median(f) == 1.0 # smallest x with F(x) ≥ 1/2
      @test quantile(f, 3 // 4) ≈ 2.5
      @test_throws ArgumentError quantile(f, 1.5)

      f = SparseDistribution([0.0, 1.0])
      F = cumsum(f)
      PB.update!(f, 0.9, 0.3, true)
      @test F.x == [0.0, 1.0] && F.y == [0.0, 1.0] # unaffected by updates of f
   end

   @testset "update!" begin
      for T in (Float32, Float64)
         p = T(4 // 5)
         f = SparseDistribution(T[0, 1])
         @test PB.update!(f, p, T(1 // 4), true) === f
         @test f.x == T[0, 1 // 4, 1]
         @test sum(f) ≈ 1
         @test f.y[2] / f.y[1] ≈ p / (1 - p)
         PB.update!(f, p, T(1 // 4), false) # existing knot: no new knot, and the two updates cancel
         @test length(f.x) == 3
         @test f.y[1] ≈ f.y[2]
         PB.update!(f, p, T(0), true) # nothing lies left of a, nothing right of b
         PB.update!(f, p, T(1), false)
         @test length(f.x) == 3 && f.y[1] ≈ f.y[2] ≈ 1

         g = SparseDistribution(T[0, 1])
         PB.update!(g, 1, T(1 // 2), false) # p = 1 rules out the right half
         @test g.y ≈ T[2, 0]
         @test_throws ArgumentError PB.update!(g, 1, T(1 // 2), true) # contradicts the belief
         @test_throws ArgumentError PB.update!(f, 1 // 2, T(1 // 2), true)
         @test_throws ArgumentError PB.update!(f, 1.1, T(1 // 2), true)
         @test_throws ArgumentError PB.update!(f, p, T(2), true)
      end
   end

   @testset "credible_interval, converged" begin
      f = SparseDistribution(0 .. 4)
      @test credible_interval(f) isa ClosedInterval{Float64}
      @test leftendpoint(credible_interval(f)) ≈ 0.1 && rightendpoint(credible_interval(f)) ≈ 3.9
      @test leftendpoint(credible_interval(f; α=1 // 2)) ≈ 1 && rightendpoint(credible_interval(f; α=1 // 2)) ≈ 3
      @test !PB.converged(f; reltol=0.9)
      @test PB.converged(f; reltol=0.96)
      @test PB.converged(f; reltol=0, abstol=3.9)
      @test_throws ArgumentError credible_interval(f; α=0)
   end

   @testset "ProbabilisticRootFindingProblem" begin
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 1, 0.9)
      @test prob isa ProbabilisticRootFindingProblem{Float64,<:NoisyOracle{Float64}}
      @test prob.domain === 0.0 .. 1.0
      @test PB.support(prob.prior) == prob.domain && prob.prior.y == [1.0]
      @test ProbabilisticRootFindingProblem(NoisyOracle(0.3f0, 0.9f0), 0.0f0 .. 1.0f0, 0.9f0) isa ProbabilisticRootFindingProblem{Float32}

      prior = SparseDistribution([0.0, 0.5, 1.0], [3.0, 1.0])
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 1, 0.9; prior)
      @test prob.prior.y == prior.y && prob.prior.y !== prior.y # prior is copied

      @test_throws ArgumentError ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 1, 0.5)
      @test_throws ArgumentError ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 1, 1.1)
      @test_throws ArgumentError ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 2, 0.9; prior)

      # priors and domains of different precision agree to the coarser one; end knots snap to the domain
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.03, 0.9), 0 .. 0.1, 0.9; prior=SparseDistribution(0.0f0 .. 0.1f0))
      @test prob isa ProbabilisticRootFindingProblem{Float64}
      @test PB.support(prob.prior) == prob.domain == 0.0 .. 0.1
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.03f0, 0.9f0), 0.0f0 .. 0.1f0, 0.9f0; prior=SparseDistribution(0.0 .. 0.1))
      @test PB.support(prob.prior) == prob.domain == 0.0 .. Float64(0.1f0)
      @test_throws ArgumentError ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 1 .. 1, 0.9)
   end

   @testset "NoisyOracle" begin
      o = NoisyOracle(0.3, 0.9)
      @test o isa NoisyOracle{Float64}
      @test NoisyOracle(0.3f0, 0.9f0) isa NoisyOracle{Float32}
      exact = NoisyOracle(0.3, 1)
      @test exact(0.2) && exact(0.3) && !exact(0.4)
      @test_throws ArgumentError NoisyOracle(0.3, 0.5)
      @test_throws ArgumentError NoisyOracle(0.3, 1.1)
      @test_throws ArgumentError NoisyOracle(NaN, 0.9)
      errors = count(_ -> !o(0.2), 1:20_000) / 20_000 # wrong answers occur with probability 1 - p
      @test isapprox(errors, 0.1; atol=0.01)
      o1, o2 = NoisyOracle(0.3, 0.6; rng=Xoshiro(42)), NoisyOracle(0.3, 0.6; rng=Xoshiro(42))
      @test [o1(0.5) for _ in 1:100] == [o2(0.5) for _ in 1:100]
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.8; rng=Xoshiro(3)), 0 .. 1, 0.8)
      sol1 = solve(prob; reltol=1e-3)
      prob = ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.8; rng=Xoshiro(3)), 0 .. 1, 0.8)
      @test solve(prob; reltol=1e-3).queries == sol1.queries # reproducible with an explicit rng
   end

   @testset "solve" begin
      @testset "Exact oracle" for T in (Float32, Float64), (a, b) in ((0, 1), (0, 4), (-3, 100))
         tol = T(1e-4)
         for r in T(a) .+ T(b - a) .* rand(T, 8)
            sol = solve(ProbabilisticRootFindingProblem(NoisyOracle(r, one(T)), T(a) .. T(b), one(T)); reltol=tol)
            @test sol isa ProbabilisticRootFindingSolution{T}
            @test sol.converged
            @test width(sol.interval) < tol * (b - a)
            @test abs(sol.root - r) <= 2tol * (b - a)
            @test length(sol.queries) == length(sol.responses) == length(sol.belief.x) - 2
         end
      end

      @testset "Informative prior, problem not modified" for T in (Float32, Float64)
         r = rand(T)
         x = sort!(T[0; rand(T, 1023); 1])
         y = [exp(-16(m - r)^2) for m in (x[begin:end-1] .+ x[begin+1:end]) ./ 2]
         prob = ProbabilisticRootFindingProblem(NoisyOracle(r, one(T)), zero(T) .. one(T), one(T); prior=SparseDistribution(x, y))
         prior_x, prior_y = copy(prob.prior.x), copy(prob.prior.y)
         sol = solve(prob; reltol=T(1e-4))
         @test sol.problem === prob
         @test prob.prior.x == prior_x && prob.prior.y == prior_y
         @test abs(sol.root - r) <= T(2e-4)
      end

      @testset "beliefs replays the history" begin
         prob = ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.8), 0 .. 1, 0.8)
         sol = solve(prob; reltol=1e-3)
         history = beliefs(sol)
         @test history isa Vector{SparseDistribution{Float64}}
         @test length(history) == length(sol.queries) + 1
         @test first(history).x == prob.prior.x && first(history).y == prob.prior.y
         @test last(history).x == sol.belief.x && last(history).y ≈ sol.belief.y
         @test all(k -> length(history[k+1].x) - length(history[k].x) in (0, 1), 1:length(sol.queries))
         @test prob.prior.x == [0.0, 1.0] # replaying does not modify the problem
         @test length(beliefs(solve(prob; maxiters=0))) == 1
      end

      @testset "Noisy oracle calibration" begin
         p, runs = 0.9, 200
         hits = count(1:runs) do _
            r = rand()
            r in solve(ProbabilisticRootFindingProblem(NoisyOracle(r, p), 0 .. 1, p); reltol=1e-3).interval
         end
         @test hits >= 0.9runs # nominal coverage 0.95
      end

      @testset "Tolerance below floating-point resolution" for (T, a) in ((Float32, 0), (Float32, 1e4), (Float64, 1e10)), p in (1, 0.9)
         lo, hi = T(a), T(a + 1)
         r = lo + (hi - lo) * rand(T)
         sol = solve(ProbabilisticRootFindingProblem(NoisyOracle(r, T(p)), lo .. hi, T(p)); reltol=0)
         @test sol.converged
         @test rightendpoint(sol.interval) == nextfloat(leftendpoint(sol.interval)) # one ulp wide
         @test length(sol.queries) < 1024
         p == 1 && @test allunique(sol.queries) # no wasted queries with an exact oracle
      end

      @testset "maxiters" begin
         sol = solve(ProbabilisticRootFindingProblem(NoisyOracle(0.3, 0.9), 0 .. 1, 0.9); maxiters=3)
         @test !sol.converged
         @test length(sol.queries) == 3
      end

      @testset "show" begin
         sol = solve(ProbabilisticRootFindingProblem(NoisyOracle(0.3, 1.0), 0 .. 1, 1.0); reltol=1e-3)
         @test occursin("converged: true", repr(MIME"text/plain"(), sol))
         @test occursin("0.0 .. 1.0", repr(MIME"text/plain"(), sol.problem))
      end
   end
end
