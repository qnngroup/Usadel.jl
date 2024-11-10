using Revise
using Usadel
using Plots
using LaTeXStrings
using BenchmarkTools
using ProfileCanvas

using Plots.PlotMeasures

# solver options
pNewton = IterativeParameters(1e-8, 0, 10)
pGCR = IterativeParameters(1e-8, 0, 300)
pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, 1e-9, true)

s1 = Material(6.5e28, 4.0e-6, 30e-9, 9.0)
s2 = Material(2.5e28, 1.0e-5, 20e-9, 4.0)
n = Material(5.4e29, 2.0e-6, 10e-9, 0.0)
sns_stackup = StackupParameters([s1, n, s2], [0.0, 0.5])

dpi = 100 # fixed internal DPI
cm_to_px = dpi / 2.54
font_scaling = 0.8333
fontsize = 10

function resize_fig!(p, size)
    plot!(p, fontfamily = "Computer Modern")
    plot!(
        p,
        xtickfontsize = round(fontsize * font_scaling),
        ytickfontsize = round(fontsize * font_scaling),
        xguidefontsize = round(fontsize * font_scaling),
        yguidefontsize = round(fontsize * font_scaling),
        legendfontsize = round(fontsize * font_scaling),
    )
    plot!(p, size = (size[1] * cm_to_px, size[2] * cm_to_px))
    plot!(p, margin = 0mm)
end

function fig1_setup()
    N_grid = 32
    N_energy = 16
    use_spectral = true
    use_quadrature = true
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, use_spectral, use_quadrature)
    tlist = [0.09]
    qlist = [0.0]
    u, _, _, _ = solve_usadel_simultaneous(tlist, qlist, 20, pSolver, sns_stackup, false)
    return u, pSolver, tlist, qlist
end

function fig1a()
    u, pSolver, _, _ = fig1_setup()
    p = plot()
    for interface in cumsum(sns_stackup.l[1:end-1])
        plot!(
            p,
            [interface; interface],
            [-0.08; 0.08 + pi / 2],
            linestyle = :dash,
            label = "",
            color = :gray,
        )
    end
    n_color = Int(ceil(pSolver.N_energy * 1.3))
    colors = palette(cgrad(:default), n_color, rev = true)[n_color-pSolver.N_energy:end]
    plot_theta!(p, u, 1, 1, pSolver, sns_stackup, colors = colors)
    resize_fig!(p, (9, 5.5))
    plot!(legend = false)
    xlabel!(p, L"x/\xi_{c,1}")
    savefig("images/fig1a.svg")
    return p
end

function fig1b()
    Elist = collect(range(0.001, 4, 100))
    #Elist = [range(0.001, 0.3, 50)]#; range(0.301, 0.8, 40); range(0.801, 1.5, 10); range(1.501, 2, 30); range(2.01, 5, 10)]
    Elist = [
        range(0.001, 0.07, 5)
        range(0.07, 0.15, 20)
        range(0.15, 0.5, 20)
        range(0.5, 0.8, 70)
        range(0.8, 1.7, 50)
        range(1.7, 1.9, 20)
        range(1.9, 3, 20)
    ]
    u, pSolver, tlist, qlist = fig1_setup()
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, _, _ = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, sns_stackup), :, :],
        tlist,
        qlist,
        pSolverQE,
        sns_stackup,
        false,
    )
    p = plot()
    xlist = [1, Int(round(1.5 * pSolver.N_grid)), 3 * pSolver.N_grid]
    n_color = 5
    colors =
        palette(cgrad(:grays), n_color)[Int(round(n_color / 2))-1:Int(round(n_color / 2))+1]
    for x_plot in xlist
        plot_dos!(p, theta, 1, 1, x_plot, pSolverQE, sns_stackup, colors = colors)
    end
    resize_fig!(p, (6, 5.5))
    savefig("images/fig1b.svg")
    return p
end

function profile_matsubara(tlist, qlist, N_grid, N_energy, use_spectral, use_quadrature)
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, use_spectral, use_quadrature)
    solve_usadel_simultaneous(tlist, qlist, 20, pSolver, sns_stackup, false)
end
