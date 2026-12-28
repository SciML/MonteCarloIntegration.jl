module MonteCarloIntegration

import PrecompileTools

include("vegas.jl")
include("vegas_batch_grid.jl")

export vegas, VEGASResult

"""
    VEGASResult

Result returned by [`vegas`](@ref), with the following fields.

- `integral_estimate` is the estimated integral.
- `standard_deviation` is the estimated standard error of the integral.
- `chi_squared_average` is the reduced chi-squared statistic across iterations.
- `adaptive_grid` stores the final bin edges, with one column per dimension.
- `grid_spacing` stores the corresponding bin widths.

Grid matrices use the promoted floating-point type of the integration bounds.
A BigFloat grid retains its integration precision for subsequent calls.
"""
VEGASResult

PrecompileTools.@compile_workload begin
    local f(x) = x[1] * x[2]
    vegas(f; ncalls = 100, nbins = 10, maxiter = 2, rtol = 0.0)
    vegas(f, [0.0, 0.0], [1.0, 1.0]; ncalls = 100, nbins = 10, maxiter = 2, rtol = 0.0)
end

end # module
