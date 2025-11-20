using Usadel
using Test
using LinearAlgebra

"""
    function check_newton_convergence(
        converged::Bool,
        newton_err::Array{Array{Float64}},
        newton_cfg::IterativeParameters,
    )

Make sure that stopping criteria defined by `newton_cfg` is reached
based on the output `newton_err`.
"""
function check_newton_convergence(
    converged::Bool,
    newton_err::Array{Array{Float64}},
    newton_cfg::IterativeParameters,
)
    @test converged
    for i = 1:size(newton_err, 1)
        for j = 1:size(newton_err, 2)
            for k = 1:size(newton_err, 3)
                @test newton_err[i, j, k][end] <=
                      max(newton_cfg.err_rel * newton_err[i, j, k][1], newton_cfg.err_abs)
            end
        end
    end
end

"""
    function check_delta_bcs_temp(
        u::Array{Float64},
        tlist::Vector{Float64},
        xlist::Vector{Tuple{Int64,Int64}},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        rel_tol::Float64,
        abs_tol::Float64,
    )

Check that for q = 0, Delta roughly follows BCS temperature fit deep in the S layer.
"""
function check_delta_bcs_temp(
    u::Array{Float64},
    tlist::Vector{Float64},
    xlist::Vector{Tuple{Int64,Int64}},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    rel_tol::Float64,
    abs_tol::Float64,
)
    for (ti, t) in enumerate(tlist)
        delta, _, _, _ = split_uhat(u[:, ti, 1], pSolver, pStackup)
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

"""
    function check_zero_curvature(
        u::Array{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Check that curvature of solution is sufficiently small
"""
function check_zero_curvature(
    u::Array{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    max_curvature::Float64,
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
                @test norm(curvature, 2) < max_curvature
            else
                curvature = (-2.0 * theta[2:(end-1)] + theta[1:(end-2)] + theta[3:end])
                @test norm(curvature, 2) < max_curvature
            end
        end
    end
end

"""
    function check_dos(
        uhat_im::Array{Float64},
        uhat_re::Array{ComplexF64},
        xlist::Vector{Tuple{Int64,Int64}},
        pSolver::SolverParameters,
        pSolverReAx::SolverParameters,
        pStackup::StackupParameters,
        rel_tol::Float64,
        abs_tol::Float64,
    )

Check that DOS follows expected n(E) = E/sqrt(E^2 - delta^2)
deep in the S layer for q = 0
"""
function check_dos(
    uhat_im::Array{Float64},
    uhat_re::Array{ComplexF64},
    xlist::Vector{Tuple{Int64,Int64}},
    pSolver::SolverParameters,
    pSolverReAx::SolverParameters,
    pStackup::StackupParameters,
    rel_tol::Float64,
    abs_tol::Float64,
)
    for ti = 1:size(uhat_im, 2)
        for (xi, layer) in xlist
            delta, _, _, _ = split_uhat(uhat_im[:, ti, 1], pSolver, pStackup)
            _, _, theta, _ = split_uhat(uhat_re[:, ti, 1], pSolverReAx, pStackup)
            dos = real.(cos.(theta[xi, :, layer]))
            for (ne, E) in enumerate(pSolverReAx.energies)
                @test isapprox(
                    dos[ne],
                    abs(E) < delta[xi, layer] ? 0 : abs(E) / sqrt(E^2 - delta[xi, layer]^2),
                    rtol = rel_tol,
                    atol = abs_tol,
                )
            end
        end
    end
end

"""
    function check_matsubara(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Solve on imaginary frequency axis with [solve_usadel_matsubara](@ref).
Depending on number of layers, perform different tests.

For trilayer SNS, check delta follows BCS temperature fit at both ends.
For bilayer SN, check delta follows BCS temperature fit at first end.
For monolayer S, check delta follows BCS temperature dependence everywhere,
and that solution has zero curvature.
"""
function check_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    # calculate solutions with Matsubara formalism
    uhat_im, qtilde, converged, _, _, newton_err =
        solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
    check_newton_convergence(converged, newton_err, pSolver.pJFNK.pNewton)
    if pStackup.num_layer == 3
        check_delta_bcs_temp(
            uhat_im,
            tlist,
            [(1, 1), (pSolver.N_grid, 3)],
            pSolver,
            pStackup,
            1e-1,
            1e-2,
        )
    elseif pStackup.num_layer == 2
        check_delta_bcs_temp(uhat_im, tlist, [(1, 1)], pSolver, pStackup, 1e-1, 1e-2)
    else
        check_delta_bcs_temp(
            uhat_im,
            tlist,
            collect(zip(1:pSolver.N_grid, repeat([1], pSolver.N_grid))),
            pSolver,
            pStackup,
            5e-2,
            1e-3,
        )
        check_zero_curvature(uhat_im, pSolver, pStackup, 1e-10)
    end
    return uhat_im, qtilde
end

"""
    function check_realaxis(
        uhat_im::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Solve on real ferquency axis with [solve_usadel_realaxis
"""
function check_realaxis(
    uhat_im::Array{Float64},
    qtilde::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    # now calculate in terms of QP energies (instead of Matsubara)
    # and comare with BCS (again deep in the S layer)
    # requires running check_matsubara_sn() first to calculate Delta(x)
    Elist = collect(range(-3, 3, 50))
    pSolverReAx = SolverParameters(pSolver, Elist)
    uhat_re, converged, _, newton_err = solve_usadel_realaxis(
        uhat_im,
        qtilde,
        tlist,
        qlist,
        pSolverReAx,
        pSolver,
        pStackup,
        false,
    )
    check_newton_convergence(converged, newton_err, pSolver.pJFNK.pNewton)
    if pStackup.num_layer == 3
        check_dos(
            uhat_im,
            uhat_re,
            [(1, 1), (pSolver.N_grid, 3)],
            pSolver,
            pSolverReAx,
            pStackup,
            1e-1,
            1e-1,
        )
    elseif pStackup.num_layer == 2
        check_dos(uhat_im, uhat_re, [(1, 1)], pSolver, pSolverReAx, pStackup, 1e-1, 1e-1)
    else
        check_dos(uhat_im, uhat_re, [(1, 1)], pSolver, pSolverReAx, pStackup, 1e-8, 1e-10)
    end
end

@testset verbose = true "solver" begin
    # solver settings
    pJFNK = JFNKParameters(20, 50)
    # environment parameters
    N_t = 3
    N_q = 3
    qlist = collect(range(0.0, 0.4, N_q))
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    @testset verbose = true "solve-theta-delta" begin
        for num_layer = 1:3
            if num_layer != 2
                continue
            end
            if num_layer == 3
                s1_layer = Material(s0.n, s0.rho, 10 * s0.xi, s0.Tc)
                n_layer = Material(2 * s0.n, 0.125 * s0.rho, 2 * s0.xi, 0.0)
                s2_layer = Material(0.5 * s0.n, 4 * s0.rho, 10 * s0.xi, 0.7 * s0.Tc)
                gamma = [10.0, 1.0]
                Z = [100.0, 100.0]
                pStackup =
                    StackupParameters([s1_layer, n_layer, s2_layer], gamma, Z, :inplane)
            elseif num_layer == 2
                s_layer = Material(s0.n, s0.rho, 10 * s0.xi, s0.Tc)
                n_layer = Material(2 * s0.n, 0.125 * s0.rho, 2 * s0.xi, 0.0)
                gamma = [0.1]
                Z = [100.0]
                pStackup = StackupParameters([s_layer, n_layer], gamma, Z, :inplane)
            else
                s_layer = Material(s0.n, s0.rho, s0.xi, s0.Tc)
                pStackup = StackupParameters(s_layer, :inplane)
            end
            for quadrature in
                (:monienfrac, :monien, :monieneven, :sparseir, :expprune, :unitspace)
                if quadrature == :unitspace
                    N_energy = 100
                elseif quadrature == :expprune
                    N_energy = 50
                elseif quadrature == :monienfrac
                    N_energy = 8
                else
                    N_energy = 20
                end
                if (quadrature == :unitspace) | (quadrature == :expprune)
                    tlist = 10 .^ range(-0.5, -0.2, N_t)
                else
                    tlist = 10 .^ range(-2, -0.2, N_t)
                end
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
                            quadrature == :monieneven ? "monieneven-" :
                            quadrature == :sparseir ? "sparseir-" :
                            quadrature == :expprune ? "expprune-" : "unitspace-"
                        ) *
                        (discretization == :ultraspherical ? "us" : "fd")
                    @testset "$testname" begin
                        pSolver = SolverParameters(
                            N_grid,
                            N_energy,
                            pJFNK,
                            discretization,
                            quadrature,
                        )
                        uhat_im, qtilde = check_matsubara(tlist, qlist, pSolver, pStackup)
                        check_realaxis(uhat_im, qtilde, tlist, qlist, pSolver, pStackup)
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
