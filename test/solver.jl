using Usadel
using Test
using LinearAlgebra

function check_newton_convergence(converged::Bool, newton_err::Array{Array{Float64}})
    @test converged
    for i = 1:size(newton_err, 1)
        for j = 1:size(newton_err, 2)
            for k = 1:size(newton_err, 3)
                @test newton_err[i, j, k][end] <= 1e-8 * newton_err[i, j, k][1]
            end
        end
    end
end

function check_gap_fit(
    u::Array{Float64},
    tlist::Vector{Float64},
    xlist::Vector{Tuple{Int64,Int64}},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    rel_tol::Float64,
    abs_tol::Float64,
)
    for (ti, t) in enumerate(tlist)
        # for q = 0, check that delta roughly follows BCS fit deep in S layer
        delta, _ = split_uhat(u[:, ti, 1], pSolver, pStackup)
        for (xi, layer) in xlist
            @test isapprox(
                delta[xi, layer],
                1.76 * pStackup.Tr[layer] * tanh(1.74 * sqrt(pStackup.Tr[layer] / t - 1)),
                rtol = rel_tol,
                atol = abs_tol,
            )
        end
    end
end

function check_zero_curvature(
    u::Array{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    for ti = 1:size(u, 2)
        for layer = 1:pStackup.num_layer
            theta = u[
                Usadel.slice_theta(pSolver, pStackup)[Usadel.slice_greens_func_energy(
                    pSolver,
                    pStackup,
                    1,
                )[Usadel.slice_greens_func_layer(pSolver, layer)]],
                ti,
                1,
            ]
            if pSolver.use_spectral
                curvature = pSolver.luS1S0 \ (pSolver.D2 * theta)
                @test norm(curvature, 2) < 1e-10
            else
                curvature = (-2.0 * theta[2:(end-1)] + theta[1:(end-2)] + theta[3:end])
                @test norm(curvature, 2) < 1e-10
            end
        end
    end
end

function check_dos(
    u::Array{Float64},
    theta::Array{ComplexF64},
    xlist::Vector{Tuple{Int64,Int64}},
    pSolver::SolverParameters,
    pSolverReAx::SolverParameters,
    pStackup::StackupParameters,
    rel_tol::Float64,
    abs_tol::Float64,
)
    for ti = 1:size(u, 2)
        # verify the DOS follows expected n(E) = E/sqrt(E^2-delta^2)
        # deep in the S layer for q = 0
        for (xi, layer) in xlist
            delta, _ = split_uhat(u[:, ti, 1], pSolver, pStackup)
            theta_t = split_thetahat(theta[:, ti, 1], pSolverReAx, pStackup)
            dos = real.(cos.(theta_t[xi, :, layer]))
            for (ne, E) in enumerate(pSolverReAx.energies)
                @test isapprox(
                    dos[ne],
                    E < delta[xi, layer] ? 0 : E / sqrt(E^2 - delta[xi, layer]^2),
                    rtol = rel_tol,
                    atol = abs_tol,
                )
            end
        end
    end
end

function check_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    # calculate solutions with Matsubara formalism
    u, converged, _, _, newton_err =
        solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
    check_newton_convergence(converged, newton_err)
    if pStackup.num_layer == 3
        check_gap_fit(
            u,
            tlist,
            [(1, 1), (pSolver.N_grid, 3)],
            pSolver,
            pStackup,
            1e-1,
            1e-2,
        )
    elseif pStackup.num_layer == 2
        check_gap_fit(u, tlist, [(1, 1)], pSolver, pStackup, 1e-1, 1e-2)
    else
        check_gap_fit(
            u,
            tlist,
            collect(zip(1:pSolver.N_grid, repeat([1], pSolver.N_grid))),
            pSolver,
            pStackup,
            5e-2,
            1e-3,
        )
        check_zero_curvature(u, pSolver, pStackup)
    end
    return u
end

function check_realaxis(
    u::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    # now calculate in terms of QP energies (instead of Matsubara)
    # and comare with BCS (again deep in the S layer)
    # requires running check_matsubara_sn() first to calculate Delta(x)
    Elist = collect(range(0.1, 5, 64))
    pSolverReAx = SolverParameters(
        pSolver.N_grid,
        pSolver.N_angle,
        pSolver.pJFNK,
        Elist,
        pSolver.use_spectral ? :ultraspherical : :finitedifference,
    )
    theta, converged, _, newton_err = solve_theta_realaxis(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        tlist,
        qlist,
        pSolverReAx,
        pStackup,
        false,
    )
    check_newton_convergence(converged, newton_err)
    if pStackup.num_layer == 3
        check_dos(
            u,
            theta,
            [(1, 1), (pSolver.N_grid, 3)],
            pSolver,
            pSolverReAx,
            pStackup,
            1e-1,
            1e-1,
        )
    elseif pStackup.num_layer == 2
        check_dos(u, theta, [(1, 1)], pSolver, pSolverReAx, pStackup, 1e-1, 1e-1)
    else
        check_dos(u, theta, [(1, 1)], pSolver, pSolverReAx, pStackup, 1e-8, 1e-10)
    end
end

@testset verbose = true "solver" begin
    # solver settings
    pNewton = IterativeParameters(1e-8, 0, 15)
    pGCR = IterativeParameters(1e-9, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    # environment parameters
    N_t = 3
    N_q = 3
    N_angle = 10
    qlist = collect(range(0.0, 0.4, N_q))
    @testset verbose = true "solve-theta-delta" begin
        for num_layer = 1:3
            if num_layer < 3
                continue
            end
            if num_layer == 3
                s1_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
                n_layer = Material(1.4e29, 8.0e-7, 10e-9, 0.0)
                s2_layer = Material(9.0e28, 2.0e-6, 100e-9, 7.0)
                gamma = [10.0, 1.0]
                Z = [0.0, 0.0]
                pStackup =
                    StackupParameters([s1_layer, n_layer, s2_layer], gamma, Z, :inplane)
            elseif num_layer == 2
                s_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
                n_layer = Material(1.4e29, 8.0e-7, 10e-9, 0.0)
                gamma = [0.1]
                Z = [0.0]
                pStackup = StackupParameters([s_layer, n_layer], gamma, Z, :inplane)
            else
                s_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
                pStackup = StackupParameters([s_layer], [0.0], [0.0], :inplane)
            end
            for quadrature in (:monienfrac, :monien, :monieneven, :unitspace)
                N_energy =
                    quadrature == :unitspace ? 100 : quadrature == :monienfrac ? 10 : 30
                tlist = 10 .^ range(quadrature == :unitspace ? -0.5 : -2, -0.2, N_t)
                for discretization in (:ultraspherical, :finitedifference)
                    # don't use a lot of grid points for monolayer since the solver
                    # is a bit ill-conditioned, so the curvature test fails if there
                    # are too many gridpoints
                    N_grid = num_layer == 1 ? 4 : 32
                    testname =
                        (num_layer == 3 ? "sns-" : (num_layer == 2 ? "sn-" : "s-")) *
                        (
                            quadrature == :monien ? "monien-" :
                            quadrature == :monienfrac ? "monienfrac-" :
                            quadrature == :monieneven ? "monieneven-" : "unitspace-"
                        ) *
                        (discretization == :ultraspherical ? "us" : "fd")
                    @testset "$testname" begin
                        pSolver = SolverParameters(
                            N_grid,
                            N_energy,
                            N_angle,
                            pJFNK,
                            discretization,
                            quadrature,
                        )
                        u = check_matsubara(tlist, qlist, pSolver, pStackup)
                        check_realaxis(u, tlist, qlist, pSolver, pStackup)
                    end
                end
            end
        end
    end
    @testset verbose = true "calculate-current" begin
        # solve equilibrium, get depairing current as a function of temperature
        # check that it fits
        s_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
        pStackup = StackupParameters([s_layer], [0.0], [0.0], :inplane)
        N_grid = 8
        N_angle = 10
        N_t = 10
        N_q = 50
        tlist = collect(range(0.6, 0.95, N_t))
        qlist = collect(range(0.0, 0.7, N_q))
        for quadrature in (:monienfrac, :monien, :monieneven, :unitspace)
            N_energy = quadrature == :unitspace ? 16 : 8
            for discretization in (:ultraspherical, :finitedifference)
                testname =
                    (
                        quadrature == :monien ? "monien-" :
                        quadrature == :monienfrac ? "monienfrac-" :
                        quadrature == :monieneven ? "monieneven-" : "unitspace-"
                    ) * (discretization == :ultraspherical ? "us" : "fd")
                @testset "$testname" begin
                    pSolver = SolverParameters(
                        N_grid,
                        N_energy,
                        N_angle,
                        pJFNK,
                        discretization,
                        quadrature,
                    )
                    u, _, _, _ =
                        solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
                    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
                    # check that depairing current fits theory
                    idep = maximum(current, dims = 1)
                    @test isapprox(idep', (1 .- tlist .^ 2) .^ 1.5, rtol = 5e-2)
                end
            end
        end
    end
end
