module ProbabilisticBisection

import CommonSolve
import CommonSolve: solve
import Statistics: median, quantile
using Random: Random, AbstractRNG
using IntervalSets: AbstractInterval, ClosedInterval, (..), leftendpoint, rightendpoint, width

export AbstractSparseDistribution, SparseDistribution, SparseCumulativeDistribution,
   ProbabilisticRootFindingProblem, ProbabilisticRootFindingSolution, NoisyOracle,
   solve, credible_interval, beliefs, ..
public update!, converged, support

include("distributions.jl") # SparseDistribution, SparseCumulativeDistribution: priors, results, manual updates
include("tree.jl")          # TreeBelief: O(log n) working belief used inside solve
include("problem.jl")       # ProbabilisticRootFindingProblem / Solution, solve, beliefs
include("oracle.jl")        # NoisyOracle: synthetic oracle with a known root

end # module
