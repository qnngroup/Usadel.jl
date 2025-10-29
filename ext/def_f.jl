"""
    function Usadel.plot_def_f_theta(
        uhat::Vector{<:Number},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [Usadel.plot\\_f\\_uhat!](@ref). Returns ``\\Theta``
with shape `(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_theta(
    uhat::Vector{<:Number},
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, theta, _ = split_uhat(uhat, pSolver, pStackup)
    ylabel = pSolver.realaxis ? L"\Theta(z,\omega)" : L"\Theta(z,i\omega_n)"
    return theta, ylabel
end

"""
    function Usadel.plot_def_f_chi(
        uhat::Vector{<:Number},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [Usadel.plot\\_f\\_uhat!](@ref). Returns ``\\chi``
with shape `(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_chi(
    uhat::Vector{<:Number},
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, _, chi = split_uhat(uhat, pSolver, pStackup)
    ylabel = pSolver.realaxis ? L"\chi(z,\omega)" : L"\chi(z,i\omega_n)"
    return chi, ylabel
end

"""
    function Usadel.plot_def_f_delta(
        uhat::Vector{<:Number},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [Usadel.plot\\_f\\_uhat!](@ref). Returns ``\\Delta``
with shape `(pSolver.N_grid, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_delta(
    uhat::Vector{<:Number},
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    delta, _, _, _ = split_uhat(uhat, pSolver, pStackup)
    return delta, L"\Delta(z,\omega)"
end

"""
    function Usadel.plot_def_f_phi(
        uhat::Vector{<:Number},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [Usadel.plot\\_f\\_uhat!](@ref). Returns ``\\varphi``
with shape `(pSolver.N_grid, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_phi(
    uhat::Vector{<:Number},
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, phi, _, _ = split_uhat(uhat, pSolver, pStackup)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            phi[:, layer] .= NaN
        end
    end
    return phi, L"\varphi(z,\omega)"
end

"""
    function Usadel.plot_def_f_matsubara_summand(
        uhat::Vector{<:Number},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [Usadel.plot\\_f\\_uhat!](@ref).
Returns ``|\\Delta| - \\omega_ne^{i(\\chi-\\varphi)}\\sin\\Theta``.
"""
function Usadel.plot_def_f_matsubara_summand(
    uhat::Vector{<:Number},
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    summand = similar(theta)
    for layer = 1:pStackup.num_layers
        if pStackup.is_N[layer]
            summand[:, :, layer] .= NaN
        end
        for ne = 1:pSolver.N_energy
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            if pStackup.jdir == :normal
                summand[:, ne, layer] =
                    delta[:, layer] -
                    omega_n *
                    exp.(1im * (chi[:, ne, layer] - phi[:, layer])) *
                    sin.(theta[:, ne, layer])
            else
                summand[:, ne, layer] =
                    delta[:, layer] - omega_n * sin.(theta[:, ne, layer])
            end
        end
    end
    ylabel =
        pStackup.jdir == :normal ?
        L"|\Delta(z)| - \omega_ne^{i(\chi(z,i\omega_n)-\varphi(z))}\sin(\Theta(z,i\omega_n))" :
        L"\Delta(z) - \omega_n\sin(\Theta(z,i\omega_n))"
    return summand, ylabel
end

"""
    function Usadel.plot_def_f_dos(
        uhat::Vector{<:Number},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [Usadel.plot\\_f\\_uhat!](@ref).
Returns ``\\operatorname{Re}\\cos(\\Theta)``
"""
function Usadel.plot_def_f_dos(
    uhat::Vector{ComplexF64},
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{Float64},LaTeXString}
    if !pSolver.realaxis
        error(
            "cannot plot DOS for imaginary axis solutions. ",
            "Please solve with solve_usadel_realaxis first",
        )
    end
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, theta, _ = split_uhat(uhat, pSolver, pStackup)
    ylabel = pSolver.realaxis ? L"\\Re\\cos(\Theta(z,\omega))" : L"\Theta(z,i\omega_n)"
    return theta, ylabel
end
