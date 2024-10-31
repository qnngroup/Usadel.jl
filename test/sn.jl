using UsadelBilayer
using Test

function check_matsubara_sn(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)
    # calculate solutions with Matsubara formalism
    # and compare with BCS fit deep in the S layer
    u, _, _, newton_err =
        solve_usadel_simultaneous(tlist, qlist, 20, pSolver, pBilayer, false)
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            if isassigned(newton_err, ti, qi)
                @test newton_err[ti, qi][end] <= 1e-8 * newton_err[ti, qi][1]
            end
        end
        # for q = 0, check that delta roughly follows BCS fit deep in S layer
        _, delta = split_uhat(u[:, ti, 1], pSolver, pBilayer, true)
        @test isapprox(
            delta[1, 1],
            1.76 * tanh(1.74 * sqrt(1 / t - 1)),
            rtol = 1e-1,
            atol = 1e-2,
        )
    end
    return u
end

function check_quasiparticle_energy_sn(
    u::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)
    # now calculate in terms of QP energies (instead of Matsubara)
    # and comare with BCS (again deep in the S layer)
    # requires running check_matsubara_sn() first to calculate Delta(x)
    Elist = collect(range(0.1, 5, 64))
    pSolverQuasiparticleEnergy =
        SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, _, newton_err = solve_theta_quasiparticle_energies(
        u[UsadelBilayer.slice_delta(pSolver, pBilayer), :, :],
        tlist,
        qlist,
        pSolverQuasiparticleEnergy,
        pBilayer,
        false,
    )
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            for (ne, E) in enumerate(pSolver.energies)
                # check that we converged
                if isassigned(newton_err, ti, qi, ne)
                    @test newton_err[ti, qi, ne][end] <= 1e-8 * newton_err[ti, qi, ne][1]
                end
            end
        end
        # verify the DOS follows expected n(E) = E/sqrt(E^2-delta^2)
        # deep in the S layer for q = 0
        _, delta = split_uhat(u[:, ti, 1], pSolver, pBilayer, true)
        theta_t = split_thetahat(theta[:, ti, 1], pSolverQuasiparticleEnergy, true)
        dos = real.(cos.(theta_t[1, :, 1]))
        for (ne, E) in enumerate(Elist)
            @test isapprox(
                dos[ne],
                E < delta[1, 1] ? 0 : E / sqrt(E^2 - delta[1, 1]^2),
                rtol = 1e-1,
                atol = 1e-1,
            )
        end
    end
end

@testset verbose = true "sn" begin
    # bilayer setup
    s_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
    n_layer = Material(1.4e29, 8.0e-7, 10e-9, 0.0)
    gamma = 0.1
    pBilayer = BilayerParameters(s_layer, n_layer, gamma)
    # solver settings
    pNewton = IterativeParameters(1e-8, 0, 10)
    pGCR = IterativeParameters(1e-8, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, 1e-9, true)
    # discretization settings
    N_grid = 32
    N_energy_unit = 8
    N_energy_quad = 32
    K_deriv = 32
    L_ChebyshevRational = 1.0
    # environment parameters
    N_t = 5
    qlist = collect(range(0.0, 0.4, 10))
    tlist = 10 .^ range(-2, -0.1, N_t)
    # solve with energy quadrature
    for ultraspherical in (true, false)
        testname = ultraspherical ? "us" : "fd"
        @testset "sn-quadrature-$(testname)" begin
            pSolver = SolverParameters(
                N_grid,
                N_energy_unit,
                N_energy_quad,
                K_deriv,
                L_ChebyshevRational,
                pJFNK,
                ultraspherical,
            )
            u = check_matsubara_sn(tlist, qlist, pSolver, pBilayer)
            check_quasiparticle_energy_sn(u, tlist, qlist, pSolver, pBilayer)
        end
        println("sn-quadrature-$(testname) complete")
    end
    # solve with unit-spaced energies
    tlist = 10 .^ range(-1, -0.1, N_t)
    N_energy = 40
    for ultraspherical in (true, false)
        testname = ultraspherical ? "us" : "fd"
        @testset "sn-unitspaced-$(testname)" begin
            pSolver = SolverParameters(N_grid, N_energy, pJFNK, ultraspherical)
            u = check_matsubara_sn(tlist, qlist, pSolver, pBilayer)
            check_quasiparticle_energy_sn(u, tlist, qlist, pSolver, pBilayer)
        end
        println("sn-unitspaced-$(testname) complete")
    end
end
