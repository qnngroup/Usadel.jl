using UsadelBilayer
using Test
using LinearAlgebra

function check_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Array{Float64}
    u, _, _, newton_err =
        solve_usadel_simultaneous(tlist, qlist, 20, pSolver, pBilayer, false)
    for (ti, t) in enumerate(tlist)
        # check that we converged
        @test newton_err[ti, 1][end] < 1e-8
        # now check the result is qualitatively correct
        # 1. check that delta follows BCS fit
        _, delta = split_uhat(u[:, ti, 1], pSolver, pBilayer, true)
        for xi = 1:pSolver.N_grid
            for layer = 1:2
                @test isapprox(
                    delta[xi, layer],
                    1.76 * tanh(1.74 * sqrt(1 / t - 1)),
                    rtol = 5e-2,
                )
            end
        end
        # 2. check that there's no curvature for theta (at the first Matsubara freq)
        for layer = 1:2
            theta = u[UsadelBilayer.slice_theta_ne(1, pSolver, layer), ti, 1]
            if pSolver.use_spectral
                curvature = pSolver.S1S0 \ (pSolver.D2 * theta)
                @test norm(curvature, 2) < 1e-9
            else
                curvature = (-2.0 * theta[2:end-1] + theta[1:end-2] + theta[3:end])
                @test norm(curvature, 2) < 1e-9
            end
        end
    end
    return u
end

function check_quasiparticle_energy(
    u::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)
    # now calculate in terms of QP energies (instead of Matsubara) and
    # check that result matches BCS
    # don't try to solve for E = 0 and q = 0, since this will give an underdetermined
    # system that will fail to converge
    Elist = collect(range(0.01, 5, 100))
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
        # check that we converged for all energies
        for ne = 1:length(pSolver.energies)
            @test newton_err[ti, 1, ne][end] < 1e-8
        end
        # verify the DOS follows expected n(E) = E/sqrt(E^2-delta^2)
        _, delta = split_uhat(u[:, ti, 1], pSolver, pBilayer, true)
        theta_t = split_thetahat(theta[:, ti, 1], pSolverQuasiparticleEnergy, true)
        dos = real.(cos.(theta_t[1, :, 1]))
        for (ne, E) in enumerate(Elist)
            @test isapprox(
                dos[ne],
                E < delta[1, 1] ? 0 : E / sqrt(E^2 - delta[1, 1]^2),
                rtol = 1e-8,
                atol = 1e-12,
            )
        end
    end
    nothing
end

@testset verbose = true "bcs" begin
    # check that solving for a monolayer gives the BCS result for q = 0
    # and that it follows the BCS gap fit within 5%
    layer = Material(6.46e28, 4.07e-6, 25e-9, 9.0)
    gamma = 0.0
    pBilayer = BilayerParameters(layer, layer, gamma)
    N_grid = 8
    N_t = 5
    pNewton = IterativeParameters(1e-8, 0, 10)
    pGCR = IterativeParameters(1e-8, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, 1e-9, true)
    @testset "equilibrium-quadrature" begin
        # energy quadrature
        tlist = 10 .^ range(-1, -0.001, N_t)
        N_energy_unit = 4
        N_energy_quad = 16
        K_deriv = 16
        L_ChebyshevRational = 1.0
        for ultraspherical in (true, false)
            pSolver = SolverParameters(
                N_grid,
                N_energy_unit,
                N_energy_quad,
                K_deriv,
                L_ChebyshevRational,
                pJFNK,
                ultraspherical,
            )
            u = check_matsubara(tlist, [0.0], pSolver, pBilayer)
            check_quasiparticle_energy(u, tlist, [0.0], pSolver, pBilayer)
        end
    end
    @testset "equilibrium-unitspaced" begin
        # unit-spaced energies
        tlist = 10 .^ range(-1, -0.001, N_t)
        N_energy = 40
        for ultraspherical in (true, false)
            pSolver = SolverParameters(N_grid, N_energy, pJFNK, ultraspherical)
            u = check_matsubara(tlist, [0.0], pSolver, pBilayer)
            check_quasiparticle_energy(u, tlist, [0.0], pSolver, pBilayer)
        end
    end
end
