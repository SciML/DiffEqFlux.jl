module ODELSTMSolveTests

using Lux: Lux
using OrdinaryDiffEq: Tsit5
using SciMLBase: SciMLBase, successful_retcode
using SciMLBase: DiscreteCallback, ODEProblem, ReturnCode, solve, terminate!
using Test

# Load the cell definitions directly because the file also contains example code
# with dependencies outside the test project.
source = joinpath(@__DIR__, "..", "src", "Odelstm.jl")
definitions = Meta.parseall(read(source, String); filename = source).args
cell_start = findfirst(x -> Meta.isexpr(x, :struct) && x.args[2] == :(ODELSTMCell{F, S}), definitions)
model_start = findfirst(x -> Meta.isexpr(x, :struct) && x.args[2] == :(ODELSTMModel{C, O}), definitions)
for definition in definitions[cell_start:(model_start - 1)]
    Core.eval(@__MODULE__, definition)
end

# Supply fixed-step solver options at the solver boundary.
struct FixedStep{C}
    callback::C
end

function SciMLBase.solve(prob::ODEProblem, solver::FixedStep; adaptive)
    return solve(prob, Tsit5(); adaptive, dt = 0.25f0, callback = solver.callback)
end

@testset "ODE-LSTM hidden-state solve" begin
    lstm = Lux.LSTMCell(1 => 1)
    h = Float32[1]
    endpoint = 0.5f0
    state = (;)
    nan_drift(u, p, st) = (fill(Float32(NaN), size(u)), st)
    constant_drift(u, p, st) = (fill(2.0f0, size(u)), st)
    nan_cell = ODELSTMCell(lstm, nan_drift, Tsit5(), 1, 1)
    finite_cell = ODELSTMCell(lstm, constant_drift, Tsit5(), 1, 1)

    failed_solve = r"Hidden-state ODE solve.*0\.5.*retcode:"
    columns = hcat(h, h)
    @test_throws failed_solve solve_adaptive(nan_cell, h, endpoint, nothing, state)
    @test first(solve_adaptive(finite_cell, h, endpoint, nothing, state)) ≈ Float32[2]
    @test_throws failed_solve solve_adaptive(nan_cell, columns, endpoint, nothing, state)
    @test first(solve_adaptive(finite_cell, columns, endpoint, nothing, state)) ≈ Float32[2 2]

    stop = DiscreteCallback((u, t, integrator) -> t == 0.25f0, terminate!)
    stopped_cell = ODELSTMCell(lstm, constant_drift, FixedStep(stop), 1, 1)
    fixed_cell = ODELSTMCell(lstm, constant_drift, FixedStep(nothing), 1, 1)
    stopped_early = r"retcode: Terminated, last saved time: 0\.25"
    @test_throws stopped_early solve_fixed_step(stopped_cell, h, endpoint, nothing, state)

    at_endpoint(u, t, integrator) = t == endpoint
    fail_solve!(integrator) = terminate!(integrator, ReturnCode.Failure)
    fail_at_endpoint = DiscreteCallback(at_endpoint, fail_solve!)
    failed_cell = ODELSTMCell(lstm, constant_drift, FixedStep(fail_at_endpoint), 1, 1)
    failed_at_endpoint = r"retcode: Failure, last saved time: 0\.5"
    @test_throws failed_at_endpoint solve_fixed_step(failed_cell, h, endpoint, nothing, state)
    @test first(solve_fixed_step(fixed_cell, h, endpoint, nothing, state)) ≈ Float32[2]
end

end
