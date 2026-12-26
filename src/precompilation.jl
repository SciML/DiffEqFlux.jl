using PrecompileTools: @compile_workload, @setup_workload
using Random: MersenneTwister, Xoshiro

@setup_workload let
    rng = Xoshiro(0)
    mersenne = MersenneTwister(0)
    model = Chain(Dense(2, 4, tanh), Dense(4, 2))
    tspan = (0.0f0, 1.0f0)
    x = Float32[1, 0]

    # Use enough samples for the local quadratic fit at each endpoint.
    tpoints = Float32[0, 0.25, 0.5, 0.75, 1]
    data = Float32[1 2 3 4 5; 0 1 2 3 4]

    @compile_workload begin
        node = NeuralODE(model, tspan)
        ps, st = LuxCore.setup(rng, node)
        LuxCore.setup(mersenne, node)
        StatefulLuxLayer{true}(node.model, nothing, st)(x, ps)
        FFJORD(model, tspan, (2,))
        collocate_data(data, tpoints, TriangularKernel())
    end
end
