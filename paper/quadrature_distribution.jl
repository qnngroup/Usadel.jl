function quadrature_distribution(N_energy)
    pNewton = IterativeParameters(1e-9, 0, 20)
    pGCR = IterativeParameters(1e-9, 0, 500)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-9, 1e-10, true)
    markers = [:rect; :hexagon; :dtriangle; :diamond; :circ; :utriangle]
    techniques = [:unitspace; :expprune; :sparseir; :monieneven; :monien; :monienfrac]
    p = plot()
    for (marker, technique) in zip(markers, techniques)
        pSolver = SolverParameters(4, N_energy, 10, pJFNK, :finitedifference, technique)
        plot!(p, 2 * pSolver.energies .- 1, label = "$(technique)", markershape = marker)
    end
    plot!(p, xlabel = L"k", ylabel = L"\omega_k/\pi t")
    plot!(p, yaxis = :log)
    lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p)))]
    plot!(p, yticks = 10.0 .^ (lims[1]:1:lims[2]), legend = :left)
    return p
end
