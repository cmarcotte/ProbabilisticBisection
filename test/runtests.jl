using ProbabilisticBisection, Random, Test
using Statistics: median, quantile
using IntervalSets: ClosedInterval, leftendpoint, rightendpoint, width
const PB = ProbabilisticBisection

Random.seed!(0x5eed)

include("test_pba.jl")
include("test_tree.jl")

@testset "Makie extension" begin
   import Makie
   ext = Base.get_extension(ProbabilisticBisection, :ProbabilisticBisectionMakieExt)
   @test !isnothing(ext)
   for T in (Float32, Float64)
      f = SparseDistribution(T[0, 1 // 4, 1], T[3, 1])
      @test Makie.plottype(f) == Makie.Lines
      pts = only(Makie.convert_arguments(Makie.Lines, f))
      @test length(pts) == 2 * length(f.y)
      @test first.(pts) ≈ T[0, 1 // 4, 1 // 4, 1]
      @test last.(pts) ≈ T[f.y[1], f.y[1], f.y[2], f.y[2]]
      sol = solve(ProbabilisticRootFindingProblem(x -> 0.3 >= x, zero(T) .. one(T), one(T)); reltol=T(1e-2))
      @test Makie.plottype(sol) == Makie.Lines
      @test only(Makie.convert_arguments(Makie.Lines, sol)) == only(Makie.convert_arguments(Makie.Lines, sol.belief))
      F = cumsum(f)
      @test Makie.plottype(F) == Makie.Lines
      pts = only(Makie.convert_arguments(Makie.Lines, F))
      @test first.(pts) ≈ F.x
      @test last.(pts) ≈ F.y
   end
end
