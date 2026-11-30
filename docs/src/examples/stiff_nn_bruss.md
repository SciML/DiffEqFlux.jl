# Learning the Brusselator Equation with a Universal Differential Equation (UDE)

This document walks through an example of using a Universal Differential Equation (UDE) to learn the dynamics of a reaction-diffusion system known as the Brusselator.

### Context: The Brusselator and UDEs

The **Brusselator** is a partial differential equation (PDE) that models a theoretical autocatalytic chemical reaction. It describes how the concentrations of two chemical species evolve over space and time, governed by two main processes:
1.  **Reaction**: The species interact with each other, changing their concentrations locally.
2.  **Diffusion**: The species spread out over the spatial domain.

A **Universal Differential Equation (UDE)** is a hybrid modeling approach that merges known physical laws with machine learning. The core idea is to encode the parts of the system you understand (e.g., diffusion) directly into the equations and use a neural network to learn the parts you don't (e.g., the complex reaction kinetics).

In this example, we will:
1.  Generate "ground truth" data by solving the full, known Brusselator PDE.
2.  Define a UDE with explicitly coded diffusion and partial Brusselator kinetics, then use a neural residual to learn the missing contribution.
3.  Train the neural network's parameters by requiring the UDE's solution to match the ground truth data.
4.  Visualize the results to confirm that our UDE has successfully learned the unknown reaction dynamics.

This showcases the power of scientific machine learning (SciML) to discover governing equations from data.

---

### 1. Problem Setup and Dependencies

First, we import the necessary Julia libraries. `OrdinaryDiffEq.jl` provides the ODE solvers, alongside `Lux.jl`, `Optimization.jl`, and `Plots.jl`. The rendered example uses a bounded grid and horizon; set `STIFF_FULL=true` to select the larger configuration for a local run.


```@example stiff_bruss
using OrdinaryDiffEq
using OrdinaryDiffEqRosenbrock: Rodas5P
using OrdinaryDiffEqSDIRK: KenCarp47, TRBDF2
using LinearSolve
using SciMLBase
using ADTypes: AutoFiniteDiff, AutoForwardDiff
using Lux
using Optimization, OptimizationOptimisers
using Optimisers
using NNlib
using Random
using Plots
using Base.Threads
using ComponentArrays
using Dates
# We disable the default plot saving and display them directly.

# 1. Problem Setup: Constants, Grid, and Initial Conditions

# -- Simulation Parameters --
const FULL_RUN  = get(ENV, "STIFF_FULL", "false") == "true"
const N         = FULL_RUN ? 16 : 8
const TEND      = FULL_RUN ? 12.0f0 : 2.0f0
const MAXITERS  = FULL_RUN ? 200 : 20
const RTOL_REF  = 1f-6
const ATOL_REF  = 1f-6
const FORCING_TIME = 1.1f0

# -- Grid and Discretization --
const xyd = range(0f0; step=1f0 / N, length=N)
const dx = step(xyd)
const α = 10.0f0
const αdx2 = α / (dx*dx)

@inline limit(a::Int, N::Int) = a == N + 1 ? 1 : (a == 0 ? N : a)
@inline function periodic_laplacian(u, i, j, k, N)
    return u[limit(i-1,N),j,k] + u[limit(i+1,N),j,k] +
           u[i,limit(j-1,N),k] + u[i,limit(j+1,N),k] - 4f0*u[i,j,k]
end
@inline brusselator_f(x, y, t) =
    (((x - 0.3f0)^2 + (y - 0.6f0)^2) <= 0.1f0^2) * (t >= FORCING_TIME) * 5.0f0

function init_u0(xyd)
    N = length(xyd)
    u = zeros(Float32, N, N, 2)
    @inbounds for I in CartesianIndices((N,N))
        x = Float32(xyd[I[1]]); y = Float32(xyd[I[2]])
        u[I,1] = 22f0 * (y*(1f0-y))^(3f0/2f0)
        u[I,2] = 27f0 * (x*(1f0-x))^(3f0/2f0)
    end
    return u
end
const u0   = init_u0(xyd)
```

### 2. Generating the Reference Solution (Ground Truth)
To train our UDE, we need data to learn from. We generate this by solving the full Brusselator PDE with its known equations. This solution will serve as our "ground truth" that we will try to replicate with the UDE. The rhs_ref! function defines the complete dynamics, including both diffusion and reaction terms.

```@example stiff_bruss
println("Stage 1/4: Ground truth not found. Generating..."); flush(stdout)

function rhs_ref!(du, u, p, t)
    A, B, αval = p
    αval_dx2 = αval / (dx*dx)
    @inbounds for I in CartesianIndices((N, N))
        i, j = Tuple(I)
        x, y = xyd[i], xyd[j]
        ip1, im1 = limit(i+1,N), limit(i-1,N)
        jp1, jm1 = limit(j+1,N), limit(j-1,N)
        u1 = u[i,j,1]; v1 = u[i,j,2]
        lap_u = periodic_laplacian(u, i, j, 1, N)
        lap_v = periodic_laplacian(u, i, j, 2, N)
        du[i,j,1] = αval_dx2*lap_u + B + u1^2*v1 - (A+1f0)*u1 + brusselator_f(x,y,t)
        du[i,j,2] = αval_dx2*lap_v + A*u1 - u1^2*v1
    end
    return nothing
end

p_ref    = (3.4f0, 1.0f0, 10.0f0)
prob_ref = ODEProblem(rhs_ref!, u0, (0.0f0, TEND), p_ref)
sol_ref  = solve(prob_ref, KenCarp47(linsolve=LinearSolve.KrylovJL_GMRES());
                    saveat=0.0f0:0.5f0:TEND, reltol=RTOL_REF, abstol=ATOL_REF,
                    tstops=(FORCING_TIME,))
@assert SciMLBase.successful_retcode(sol_ref)
@assert sol_ref.t == collect(0.0f0:0.5f0:TEND)

global Yref = Array(sol_ref)
global ts   = sol_ref.t

println("Ground truth loaded. Size: ", size(Yref))
```

### 3. Defining the Neural Network
The model places a trainable diagonal scaling between two dense subnetworks. Its initial weights decrease with the mode index. `ComponentArray` exposes the structured Lux parameters as a vector for the optimizer.

```@example stiff_bruss
# 3. Neural Network (UDE Component)

# This section defines the neural network architecture that will learn the
# unknown reaction term.

import LuxCore: initialparameters, initialstates

"""
Nonnegative diagonal scaling with mode-indexed weights.
"""
struct SigmaDiag <: Lux.AbstractLuxLayer
    kind::Symbol  # :logistic or :exp
end
function initialparameters(::AbstractRNG, Σ::SigmaDiag)
    if Σ.kind === :exp
        return (β = 1.0f0,)
    else
        return (a = -3.0f0, b = 4.0f0)  # logistic: σ_k = σ(a*k + b)
    end
end
initialstates(::AbstractRNG, ::SigmaDiag) = NamedTuple()
function (Σ::SigmaDiag)(x::AbstractVector{T}, ps, st) where {T}
    k = T.(1:length(x))
    σ = Σ.kind === :exp      ? exp.(-ps.β .* k) :
        Σ.kind === :logistic ? one(T) ./(one(T) .+ exp.(-(ps.a .* k .+ ps.b))) :
        error("Unknown Σ.kind=$(Σ.kind)")
    return σ .* x, st
end

"""
StiffUVSigma: F(x) = U( Σ( V(x) ) )   with U,V: ℝ^m→ℝ^m and diagonal Σ.
"""
struct StiffUVSigma{V,U,S} <: Lux.AbstractLuxLayer
    V::V
    Σ::S
    U::U
end
function initialparameters(rng::AbstractRNG, M::StiffUVSigma)
    return (V = initialparameters(rng, M.V),
            Σ = initialparameters(rng, M.Σ),
            U = initialparameters(rng, M.U))
end
function initialstates(rng::AbstractRNG, M::StiffUVSigma)
    return (V = initialstates(rng, M.V),
            Σ = initialstates(rng, M.Σ),
            U = initialstates(rng, M.U))
end
function (M::StiffUVSigma)(x, ps, st)
    yV, stV = M.V(x, ps.V, st.V)
    yΣ, stΣ = M.Σ(yV, ps.Σ, st.Σ)
    yU, stU = M.U(yΣ, ps.U, st.U)
    return yU, (V = stV, Σ = stΣ, U = stU)
end

# Model: U( Σ V(x) ) with m=2 state; H is width in U/V
const H = 16
const STIFF_KIND = Symbol(get(ENV, "STIFF_KIND", "logistic"))  # :logistic | :exp

Random.seed!(1234)
Vnet = Chain(Dense(2 => H, tanh), Dense(H => 2))
Σlay = SigmaDiag(STIFF_KIND)
Unet = Chain(Dense(2 => H, tanh), Dense(H => 2))
model = StiffUVSigma(Vnet, Σlay, Unet)

rng   = Random.default_rng()
ps0, st0 = Lux.setup(rng, model)
const ST = st0
θ0 = ComponentArray(ps0)
```

### 4. Constructing the Universal Differential Equation (UDE)
Here is the core of the UDE. `rhs_ude!` keeps the known diffusion and Brusselator reaction structure, but starts with incomplete kinetics: `B0 = 0.8` instead of the reference production term `B = 1.0`. The residual network must learn the missing `+0.2` contribution to the first species. This function defines the ODEProblem used for training and evaluation.

```@example stiff_bruss
const RESIDUAL   = true
const COUT       = 8.0
const RESID_COUT = 0.7
const A0         = 3.4
const B0         = 0.8f0

function residual_source(state, θ_vec)
    ŷ, _ = model(state, θ_vec, ST)
    return (clamp(ŷ[1], -RESID_COUT, RESID_COUT), clamp(ŷ[2], -RESID_COUT, RESID_COUT))
end

function rhs_ude!(du, u, θ_vec, t)
    Tz = eltype(u)
    @inbounds for I in CartesianIndices((N,N))
        i, j = Tuple(I); x = xyd[i]; y = xyd[j]
        u1 = u[i,j,1]; v1 = u[i,j,2]
        lap_u = periodic_laplacian(u, i, j, 1, N)
        lap_v = periodic_laplacian(u, i, j, 2, N)
        if RESIDUAL
            r1 = B0 + u1^2*v1 - (A0 + 1f0)*u1
            r2 = A0*u1 - u1^2*v1
            δ1, δ2 = residual_source(Tz[u1, v1], θ_vec)
            du[i,j,1] = αdx2*lap_u + (r1 + δ1) + brusselator_f(x,y,t)
            du[i,j,2] = αdx2*lap_v + (r2 + δ2)
        else
            ŷ, _ = model(Tz[u1, v1], θ_vec, ST)
            y1 = clamp(ŷ[1], -COUT, COUT); y2 = clamp(ŷ[2], -COUT, COUT)
            du[i,j,1] = αdx2*lap_u + y1 + brusselator_f(x,y,t)
            du[i,j,2] = αdx2*lap_v + y2
        end
    end
    return nothing
end

prob_ude = ODEProblem(rhs_ude!, u0, (0.0f0, TEND), θ0)

# Exercise the reference and UDE RHS stencils on each axis's discrete cosine mode.
# Subtract each known reaction/forcing term to isolate diffusion.
for axis in 1:2
    mode = [Float32(cospi(2 * (i - 1) / N)) for i in 1:N]
    cosine_field = [mode[axis == 1 ? i : j] for i in 1:N, j in 1:N, species in 1:2]
    # The unit-period eigenvalue uses h = 1/N independently of the RHS grid.
    eigenvalue = -4 * α * N^2 * sinpi(1 / N)^2
    stencil_du_ref = similar(cosine_field)
    stencil_du_ude = similar(cosine_field)
    rhs_ref!(stencil_du_ref, cosine_field, p_ref, 0.0f0)
    rhs_ude!(stencil_du_ude, cosine_field, zero.(θ0), 0.0f0)
    for (i, j) in ((1, 1), (N, N), (cld(N, 2), cld(N, 2))), species in 1:2
        u1 = cosine_field[i,j,1]
        v1 = cosine_field[i,j,2]
        reaction_ref = species == 1 ? p_ref[2] + u1^2*v1 - (p_ref[1] + 1f0)*u1 :
                                      p_ref[1]*u1 - u1^2*v1
        reaction_ude = species == 1 ? B0 + u1^2*v1 - (A0 + 1f0)*u1 :
                                      A0*u1 - u1^2*v1
        expected_diffusion = eigenvalue * cosine_field[i,j,species]
        measured_diffusion = αdx2 * periodic_laplacian(cosine_field, i, j, species, N)
        tol = 32f0 * eps(Float32) * max(1f0, abs(expected_diffusion))
        @assert isapprox(measured_diffusion, expected_diffusion; atol=tol, rtol=0)
        @assert isapprox(stencil_du_ref[i,j,species] - reaction_ref, expected_diffusion; atol=tol, rtol=0)
        @assert isapprox(stencil_du_ude[i,j,species] - reaction_ude, expected_diffusion; atol=tol, rtol=0)
    end
end
```

### 5. Training the UDE
The baseline kinetics deliberately use `B0 = 0.8` while the reference uses `B = 1.0`, leaving a known `+0.2` contribution to the first species for the neural residual to learn. The training solve ends at the last training sample. The loss only scores successful solves that return all requested sample times. `AutoForwardDiff` differentiates through the training solve directly. To verify the seeded output-bias derivative, we compare it with central differences from a separate Float64 `Rodas5P` solve. Both solvers stop at the forcing jump. We refine the reference solver tolerances and the difference step before checking that the AD derivative agrees within 1% plus the observed reference refinement errors.

```@example stiff_bruss
println("Stage 2/4: Set loss + optimizer …"); flush(stdout)
const ALG_FINAL   = TRBDF2(autodiff=AutoFiniteDiff())
const FINAL_RTOL  = 1f-4
const FINAL_ATOL  = 1f-4
const FINAL_DTMAX = 0.1f0

const TRAIN_TOL = 1f-5
const LAMBDA = 3e-3

# Curriculum in time for training only
const TRAIN_FRAC = 0.75
const TRAIN_IDX  = 1:clamp(ceil(Int, TRAIN_FRAC * length(ts)), 1, length(ts))
const ts_train   = ts[TRAIN_IDX]
const Yref_train = Yref[:,:,:,TRAIN_IDX]
const W_WEIGHTS  = reshape(1 .+ collect(ts_train)./maximum(ts_train), 1,1,1,length(TRAIN_IDX))
prob_train = remake(prob_ude; tspan=(first(prob_ude.tspan), last(ts_train)))

function solve_training(θ_vec)
    return solve(remake(prob_train; p=θ_vec), ALG_FINAL;
                 saveat=ts_train, reltol=TRAIN_TOL, abstol=TRAIN_TOL,
                 save_everystep=false, tstops=(FORCING_TIME,))
end

function training_score(sol, θ_vec)
    if !SciMLBase.successful_retcode(sol) || sol.t != ts_train
        return oftype(first(θ_vec), Inf)
    end
    Y = Array(sol)
    if size(Y) != size(Yref_train)
        return oftype(first(θ_vec), Inf)
    end
    data_mse = sum(abs2, (Y .- Yref_train) .* W_WEIGHTS) / length(Yref_train)
    reg = LAMBDA * sum(abs2, θ_vec)
    return data_mse + reg
end

loss(θ_vec) = training_score(solve_training(θ_vec), θ_vec)

# Check the optimizer's output-bias direction against tolerance-refined
# central differences on the same seeded reduced solve.
import ForwardDiff
bias0 = θ0.U.layer_2.bias[1]
const bias_direction = zero.(θ0)
bias_direction.U.layer_2.bias[1] = 1f0
output_bias(value) = loss(θ0 .+ (value - bias0) .* bias_direction)
grad_ad = ForwardDiff.derivative(output_bias, bias0)

θ64 = Float64.(θ0)
prob_gradient_ref = remake(prob_train; u0=Float64.(u0), p=θ64, tspan=Float64.(prob_train.tspan))
function reference_loss(offset, tolerance)
    θ = θ64 .+ offset .* bias_direction
    sol = solve(remake(prob_gradient_ref; p=θ), Rodas5P(autodiff=AutoFiniteDiff());
                saveat=Float64.(ts_train), reltol=tolerance, abstol=tolerance,
                save_everystep=false, tstops=(Float64(FORCING_TIME),))
    @assert SciMLBase.successful_retcode(sol)
    return training_score(sol, θ)
end

hs = (2e-3, 1e-3, 5e-4)
central_difference(h, tolerance) =
    (reference_loss(h, tolerance) - reference_loss(-h, tolerance)) / (2h)
grad_fd = [central_difference(h, 1e-9) for h in hs]
grad_fd_loose = central_difference(last(hs), 1e-7)
grad_reference = last(grad_fd)
step_error = maximum(abs, diff(grad_fd))
solver_error = abs(grad_reference - grad_fd_loose)
fd_budget = 5e-4 * abs(grad_reference)
@assert step_error <= fd_budget && solver_error <= fd_budget
grad_tol = 0.01 * abs(grad_reference) + step_error + solver_error
@assert abs(grad_ad - grad_reference) <= grad_tol
println("Output-bias directional derivative: AD=$grad_ad FD(1e-7)=$grad_fd_loose FD(1e-9)=$grad_fd budget=$grad_tol")

optf    = OptimizationFunction((θ, _)->loss(θ), AutoForwardDiff())
optprob = OptimizationProblem(optf, θ0)

println("Stage 3/4: Training …"); flush(stdout)
k_iter = 0
function cb(state, L)
    global k_iter += 1
    if k_iter % 5 == 0
        println("  it=$k_iter  loss=$(round(L; digits=6))"); flush(stdout)
    end
    return false
end

initial_lr = 0.0010
decay_lr   = 0.00035
switch_it  = 40

function train_with_schedule()
    it1 = min(MAXITERS, switch_it)
    opt1 = Optimisers.OptimiserChain(Optimisers.ClipNorm(1.0f0), Optimisers.Adam(initial_lr))
    stg1 = solve(optprob, opt1; maxiters=it1, callback=cb)
    rem = MAXITERS - it1
    if rem > 0
        optprob2 = OptimizationProblem(optf, ComponentArray(stg1.u))
        opt2 = Optimisers.OptimiserChain(Optimisers.ClipNorm(1.0f0), Optimisers.Adam(decay_lr))
        stg2 = solve(optprob2, opt2; maxiters=rem, callback=cb)
        return stg2
    else
        return stg1
    end
end

solopt = train_with_schedule()

θ★ = ComponentArray(solopt.u)
```

### 6. Evaluation and Visualization
Finally, we evaluate the optimized UDE against reference data from a held-out initial condition and compare the spatial fields for both species:

The four heatmaps compare both species from the reference and learned solutions at the final time on the held-out initial condition. The relative squared field error includes every spatial node and both species across the full horizon. Training should improve that error over the zero-residual baseline. We also check the source applied by the UDE at representative states sampled from the held-out reference. The first-species source should be within 0.12 of the missing contribution and the second-species source within 0.10 of zero.

```@example stiff_bruss
println("\nStage 4/4: Final evaluation …"); flush(stdout)
println("  Config: N=$(N), TEND=$(TEND), TRAIN_FRAC=$(TRAIN_FRAC)")
println("  Threads during final solve: DISABLED | Algorithm: ", typeof(ALG_FINAL))
t_start = time()

sol_ude_final = solve(remake(prob_ude; p=θ★), ALG_FINAL;
          saveat=ts, reltol=FINAL_RTOL, abstol=FINAL_ATOL,
          save_everystep=false, dtmax=FINAL_DTMAX, tstops=(FORCING_TIME,))

println("  Final solve retcode = ", sol_ude_final.retcode)
println("  Saved points = ", length(sol_ude_final.t))
println("  Final solve wall time = $(round(time()-t_start; digits=3)) s")

u0_holdout = init_u0(xyd) .* reshape(Float32[0.85, 1.1], 1, 1, 2)
prob_holdout = ODEProblem(rhs_ref!, u0_holdout, (0.0f0, TEND), p_ref)
sol_ref_holdout = solve(prob_holdout, KenCarp47(linsolve=LinearSolve.KrylovJL_GMRES());
    saveat=ts, reltol=RTOL_REF, abstol=ATOL_REF, tstops=(FORCING_TIME,))
@assert SciMLBase.successful_retcode(sol_ref_holdout)
prob_ude_holdout = ODEProblem(rhs_ude!, u0_holdout, (0.0f0, TEND), θ0)
θzero = zero.(θ0)
function solve_heldout(θ)
    return solve(remake(prob_ude_holdout; p=θ), ALG_FINAL; saveat=ts,
                 reltol=FINAL_RTOL, abstol=FINAL_ATOL, dtmax=FINAL_DTMAX, tstops=(FORCING_TIME,))
end
sol_ude_holdout_zero = solve_heldout(θzero)
sol_ude_holdout = solve_heldout(θ★)
@assert SciMLBase.successful_retcode(sol_ude_final)
@assert SciMLBase.successful_retcode(sol_ude_holdout_zero)
@assert SciMLBase.successful_retcode(sol_ude_holdout)
@assert sol_ude_final.t == ts && sol_ref_holdout.t == ts && sol_ude_holdout.t == ts
@assert sol_ude_holdout_zero.t == ts
heldout_error(sol) = sum(abs2, Array(sol) .- Array(sol_ref_holdout)) / sum(abs2, Array(sol_ref_holdout))
zero_error = heldout_error(sol_ude_holdout_zero)
trained_error = heldout_error(sol_ude_holdout)
@assert trained_error < zero_error
println("done. Held-out relative squared field error: zero=$zero_error trained=$trained_error")

reference_holdout = Array(sol_ref_holdout)
representative_states = (
    reference_holdout[1,1,:,2],
    reference_holdout[cld(N,2),cld(N,2),:,end-1],
    reference_holdout[N,N,:,end],
)
expected_source = (p_ref[2] - B0, 0f0)
source_atol = (0.12f0, 0.10f0)
probe_states = (Float32[1, 1], Float32[2, 0.5], Float32[0.5, 2])
@assert all(
    abs(residual_source(state, θ★)[1] - expected_source[1]) <= source_atol[1]
    for state in probe_states
)
recovers_source(sources) = all(
    all(abs.(source .- expected_source) .<= source_atol) for source in sources
)
correction = [residual_source(state, θ★) for state in representative_states]
@assert recovers_source(correction) "Expected source $expected_source, recovered $correction"
println("Recovered source corrections at representative states: ", correction)

learned_holdout = Array(sol_ude_holdout)
fields = Any[]
for species in 1:2
    push!(fields, heatmap(xyd, xyd, reference_holdout[:,:,species,end],
                          title="Reference species $species"))
    push!(fields, heatmap(xyd, xyd, learned_holdout[:,:,species,end],
                          title="Learned species $species"))
end
plot(fields..., layout=(2,2))
```
