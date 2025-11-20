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
        uhat::Array{Float64},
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
    uhat::Array{Float64},
    tlist::Vector{Float64},
    xlist::Vector{Tuple{Int64,Int64}},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    rel_tol::Float64,
    abs_tol::Float64,
)
    for (ti, t) in enumerate(tlist)
        delta, _, _, _ = split_uhat(uhat[:, ti, 1], pSolver, pStackup)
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
        uhat::Array{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Check that curvature of solution is sufficiently small
"""
function check_zero_curvature(
    uhat::Array{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    max_curvature::Float64,
)
    for ti = 1:size(uhat, 2)
        for layer = 1:pStackup.num_layer
            s_theta = Usadel.slice_theta(pSolver, pStackup)
            s_theta_energy = s_theta[Usadel.slice_greens_func_energy(pSolver, pStackup, 1)]
            s_theta_layer = s_theta_energy[Usadel.slice_greens_func_layer(pSolver, layer)]
            theta = uhat[s_theta_layer, ti, 1]
            curvature = pSolver.luS1S0 \ (pSolver.D2 * theta)
            @test norm(curvature, 2) < max_curvature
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
    function check_jj_current(
        uhat::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        rel_tol::Float64,
        abs_tol::Float64,
    )

Check that current is conserved through the JJ
"""
function check_jj_current(
    uhat::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    rel_tol::Float64,
    abs_tol::Float64,
)
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            j_total, _ =
                Usadel._calculate_spectral_current(uhat[:, ti, qi], t, q, pSolver, pStackup)
            j_avg = sum(j_total)/length(j_total)
            @test norm(j_total .- j_avg) <= max(abs_tol, norm(j_total)*rel_tol)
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
    if pStackup.num_layer == 1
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
    else
        for layer in (1, pStackup.num_layer)
            if pStackup.is_N[layer]
                continue
            end
            check_delta_bcs_temp(
                uhat_im,
                tlist,
                [(layer == 1 ? 1 : pSolver.N_grid, layer)],
                pSolver,
                pStackup,
                1e-1,
                1e-2,
            )
        end
    end
    if pStackup.jdir == :normal
        check_jj_current(uhat_im, tlist, qlist, pSolver, pStackup, 1e-3, 1e-5)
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

Solve on real ferquency axis with [solve_usadel_realaxis](@ref)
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
    Elist = collect(range(0.01, 3, 50))
    pSolverReAx = SolverParameters(pSolver, Elist)
    uhat_re, converged, _, _, newton_err = solve_usadel_realaxis(
        uhat_im,
        qtilde,
        tlist,
        qlist,
        20,
        pSolverReAx,
        pSolver,
        pStackup,
        false,
    )
    if pStackup.num_layer == 1
        check_dos(uhat_im, uhat_re, [(1, 1)], pSolver, pSolverReAx, pStackup, 1e-8, 1e-10)
    else
        for layer in (1, pStackup.num_layer)
            if pStackup.is_N[layer]
                continue
            end
            check_dos(
                uhat_im,
                uhat_re,
                [(layer == 1 ? 1 : pSolver.N_grid, layer)],
                pSolver,
                pSolverReAx,
                pStackup,
                1e-1,
                1e-1,
            )
        end
    end
end

function make_stackups()
    # base material
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    # define layers relative to base material
    s1_layer = Material(s0.n, s0.rho, 10 * s0.xi, s0.Tc)
    n_layer = Material(2 * s0.n, 0.125 * s0.rho, 2 * s0.xi, 0.0)
    s2_layer = Material(0.5 * s0.n, 4 * s0.rho, 10 * s0.xi, 0.7 * s0.Tc)
    # thin n layer
    nt_layer = Material(2 * s0.n, 0.125 * s0.rho, 1 * s0.xi, 0.0)
    # thin s layer
    st_layer = Material(s0.n, s0.rho, s0.xi, s0.Tc)
    return [
        StackupParameters([s1_layer, n_layer, s2_layer], [0.1, 0.1], [1e6, 1e6], :inplane),
        StackupParameters([s1_layer, nt_layer], [1.0], [1e6], :inplane),
        StackupParameters(st_layer, :inplane),
        StackupParameters([s1_layer, s2_layer], [0.1], [1e6], :normal),
    ]
end

@testset verbose = true "solver" begin
    quadratures = (:monienfrac, :monien, :monieneven, :sparseir, :expprune, :unitspace)
    discretizations = (:ultraspherical, :finitedifference)
    N_t = 3
    N_q = 3
    @testset verbose = true "solve-theta-delta" begin
        pStackups = make_stackups()
        for pStackup in pStackups
            if pStackup.jdir == :normal
                qlist = collect(range(0.0, 0.01, N_q))
                pJFNK = JFNKParameters(20, 500)
            else
                qlist = collect(range(0.0, 0.4, N_q))
                pJFNK = JFNKParameters(20, 200)
            end
            for quadrature in quadratures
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
                for discretization in discretizations
                    # don't use a lot of grid points for monolayer since the solver
                    # is a bit ill-conditioned, so the curvature test fails if there
                    # are too many gridpoints
                    N_grid = pStackup.num_layer == 1 ? 8 : 32
                    stackup_name = join(map(t -> (t ? "n" : "s"), pStackup.is_N), "")
                    stackup_name *= pStackup.jdir == :normal ? "-jj-" : "-bl-"
                    testname =
                        stackup_name *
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
                        # check maximum current fits temperature dependence
                        if pStackup.num_layer == 1
                            tlist_idep = collect(range(0.6, 0.95, 10))
                            qlist_idep = collect(range(0.0, 0.7, 50))
                            u, _, _, _ = solve_usadel_matsubara(
                                tlist_idep,
                                qlist_idep,
                                20,
                                pSolver,
                                pStackup,
                                false,
                            )
                            current = calculate_current(
                                u,
                                tlist_idep,
                                qlist_idep,
                                pSolver,
                                pStackup,
                            )
                            # check that depairing current fits theory
                            idep = maximum(current, dims = 1)
                            @test isapprox(
                                idep',
                                (1 .- tlist_idep .^ 2) .^ 1.5,
                                rtol = 5e-2,
                            )
                        end
                    end
                end
            end
        end
    end
end
