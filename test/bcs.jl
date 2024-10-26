using UsadelBilayer
using Test

@testset verbose = true "bcs" begin
    # TODO add tests
    # check that solving for a monolayer gives the BCS result for q = 0
    # and that it follows the BCS gap fit within 1%
    layer = Material(6.46e28, 4.07e-6, 25e-9, 9.0)
    gamma = 0.0
    pBilayer = BilayerParameters(layer, layer, gamma)
    N_grid = 8
    N_t = 20
    tlist = 10 .^ range(-3, -0.001, N_t)
    qlist = [0.0]
    pNewton = IterativeParameters(1e-8, 0, 10)
    pGCR = IterativeParameters(1e-8, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, 1e-9, true)
    @testset "equilibrium-quadrature" begin
        # energy quadrature
        N_energy_unit = 4
        N_energy_quad = 16
        K_deriv = 16
        L_ChebyshevRational = 1.0
        pSolverUSQuad = SolverParameters(
            N_grid,
            N_energy_unit,
            N_energy_quad,
            K_deriv,
            L_ChebyshevRational,
            pJFNK,
            true,
        )
        u_quad, _, _, newton_err =
            solve_usadel_simultaneous(tlist, qlist, 20, pSolverUSQuad, pBilayer, true)
        for ti = 1:N_t
            @test newton_err[ti, 1][end] < 1e-8
        end
        for ti = 1:N_t
            theta_bot, theta_top, delta_bot, delta_top =
                split_uhat!(u_quad[:, ti, qi], pSolver, pBilayer)
        end
        # check that there's no curvature
    end
end
