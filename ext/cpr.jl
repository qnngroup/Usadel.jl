"""
    function Usadel.plot_jq!(
        p::Plots.Plot,
        uhat::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Nothing

Plots the current-momentum relation. Provide a plot handle `p`,
a solution `uhat`, list of temperatures and momenta `tlist`, `qlist`,
and solver/stackup parameters `pSolver`, `pStackup`.

Current is normalized to ``j_0``, the zero-temperature depairing
current of highest ``T_c`` layer.
"""
function Usadel.plot_jq!(
    p::Plots.Plot,
    uhat::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Nothing
    current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)
    for (ti, t) in enumerate(tlist)
        plot!(
            p,
            qlist,
            current[ti, :],
            markershape = :circle,
            markersize = 2,
            label = L"t = %$(t)",
        )
    end
    xlabel!(p, L"q\xi_c")
    ylabel!(p, L"j/j_0")
    return nothing
end

"""
    function Usadel.plot_jdphi!(
        p::Plots.Plot,
        uhat::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Nothing

Plots the current-phase relation of a junction. Provide a plot handle `p`,
a solution `uhat`, list of temperatures and momenta `tlist`, `qlist`,
and solver/stackup parameters `pSolver`, `pStackup`.

Current is normalized to ``j_0``, the zero-temperature depairing
current of highest ``T_c`` layer.
"""
function Usadel.plot_jdphi!(
    p::Plots.Plot,
    uhat::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Nothing
    current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)
    phase = similar(qlist)
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            _, phi, _, _ = Usadel.split_uhat(uhat[:, ti, qi], pSolver, pStackup)
            phase[qi] = phi[1, end] - phi[1, 1]
        end
        plot!(
            p,
            phase,
            current[ti, :],
            markershape = :circle,
            markersize = 2,
            label = L"t = %$(t)",
        )
    end
    xlabel!(p, L"\delta\phi")
    ylabel!(p, L"j/j_0")
    return nothing
end
