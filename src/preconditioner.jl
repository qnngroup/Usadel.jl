# Usadel.jl
# Copyright (C) 2025  Reed Foster
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
    function jf_approx(
        uhat::Array{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        mult_bandlimit::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{<:Number,Int}

Approximate sparse Jacobian for Usadel equations
Excludes lower off-diagonal terms (i.e. contributions from
``\\partial\\Delta`` or ``\\partial\\varphi`` to diffusion
equation and boundary conditions).
This is done in order to keep ``J_F`` roughly upper triangular
(minus a few terms below the main diagonal due to the bandedness of the
derivative operator and nonlinear contributions from ``\\Theta`` and ``\\chi``
in the diffusion equation).  This means that the LU factors of ``J_F``
are sparse, which allows fast application of the preconditioner
when performing iterative solves.
"""
function jf_approx(
    uhat::Array{Float64},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    mult_bandlimit::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{Float64,Int}
    N = size_u(pSolver, pStackup)
    Jf = spzeros(N, N)
    jf_approx_diffusion!(Jf, uhat, qtilde, t, q, mult_bandlimit, pSolver, pStackup)
    jf_approx_boundary_conditions!(
        Jf,
        uhat,
        qtilde,
        t,
        q,
        mult_bandlimit,
        pSolver,
        pStackup,
    )
    jf_approx_self_consistency!(Jf, uhat, t, q, mult_bandlimit, pSolver, pStackup)
    return Jf
end

"""
    function jf_approx_realaxis(
        uhat_greens_func::Array{ComplexF64},
        uhat_order_param::Array{Float64},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        mult_bandlimit::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{ComplexF64,Int}

Approximate sparse Jacobian for Usadel equations on
real frequency axis. See also [`jf_approx`](@ref).
"""
function jf_approx_realaxis(
    uhat_greens_func::Array{ComplexF64},
    uhat_order_param::Array{Float64},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    mult_bandlimit::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{ComplexF64,Int}
    uhat = [uhat_order_param; uhat_greens_func]
    N = size_u(pSolver, pStackup)
    Jf = spzeros(eltype(uhat), N, N)
    jf_approx_diffusion!(Jf, uhat, qtilde, t, q, mult_bandlimit, pSolver, pStackup)
    jf_approx_boundary_conditions!(
        Jf,
        uhat,
        qtilde,
        t,
        q,
        mult_bandlimit,
        pSolver,
        pStackup,
    )
    N_order = size_order_param(pSolver, pStackup) * pStackup.num_S
    return Jf[(N_order+1):end, (N_order+1):end]
end

"""
    function jf_approx_diffusion!(
        Jf::SparseMatrixCSC{<:Number, Int},
        uhat::Array{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Estimate jacobian for diffusion equation. See also [`jf_approx`](@ref).
"""
function jf_approx_diffusion!(
    Jf::SparseMatrixCSC{<:Number,Int},
    uhat::Array{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    mult_bandlimit::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    temp_theta = zeros(eltype(uhat), pSolver.N_grid)
    temp_dtheta = zeros(eltype(uhat), pSolver.N_grid)
    temp_chi = zeros(eltype(uhat), pSolver.N_grid)
    temp_dchi = zeros(eltype(uhat), pSolver.N_grid)
    temp_d2chi = zeros(eltype(uhat), pSolver.N_grid)
    temp_f = zeros(eltype(uhat), pSolver.N_grid)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:(pStackup.num_layer)
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            end
            D2 =
                isinf(pStackup.l[layer]) ? pSolver.D2rc :
                (2 / pStackup.l[layer])^2 * pSolver.D2
            D1 =
                isinf(pStackup.l[layer]) ? ((layer == 1 ? -1 : 1) * pSolver.D1rc) :
                (2 / pStackup.l[layer]) * pSolver.D1
            temp_theta = uhat[s_theta_layer]
            temp_dtheta = pSolver.luS0 \ (D1 * temp_theta)
            chebyshev_values!(temp_theta, pSolver.dct_c2g)
            chebyshev_values!(temp_dtheta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                temp_chi = uhat[s_chi_layer]
                temp_dchi = pSolver.luS0 \ (D1 * temp_chi)
                temp_d2chi = pSolver.luS1S0 \ (D2 * temp_chi)
                chebyshev_values!(temp_chi, pSolver.dct_c2g)
                chebyshev_values!(temp_dchi, pSolver.dct_c2g)
                chebyshev_values!(temp_d2chi, pSolver.dct_c2g)
                temp_dchi .+= qtilde[layer]
            end
            # first diffusion equation, Theta dependence
            for nx = 1:(pSolver.N_grid)
                qx = pStackup.jdir == :normal ? temp_dchi[nx] : q
                temp_f[nx] =
                    -2 * omega_n * cos(temp_theta[nx]) -
                    pStackup.Dr[layer] * qx^2 * cos(2 * temp_theta[nx])
                if !pStackup.is_N[layer]
                    re_mag =
                        pStackup.jdir == :normal ?
                        cos(uhat[s_phi_layer[nx]] - temp_chi[nx]) : 1
                    temp_f[nx] -= 2 * uhat[s_delta_layer[nx]] * re_mag * sin(temp_theta[nx])
                end
            end
            chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
            M = pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 0) : spdiagm(temp_f)
            Jf[s_theta_layer, s_theta_layer] = pStackup.Dr[layer] * D2 + pSolver.S1S0 * M
            if pStackup.jdir == :normal
                # first diffusion equation, Chi dependence
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] = temp_dchi[nx] * sin(2 * temp_theta[nx])
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                M = pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 1) : spdiagm(temp_f)
                Jf[s_theta_layer, s_chi_layer] = -pStackup.Dr[layer] * pSolver.S1 * M * D1
                if !pStackup.is_N[layer]
                    for nx = 1:(pSolver.N_grid)
                        temp_f[nx] =
                            2 *
                            uhat[s_delta_layer[nx]] *
                            sin(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                            cos(temp_theta[nx])
                    end
                    chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                    M =
                        pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 0) :
                        spdiagm(temp_f)
                    Jf[s_theta_layer, s_chi_layer] += pSolver.S1S0 * M
                end
                # second diffusion equation, Theta dependence
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        2 *
                        pStackup.Dr[layer] *
                        cos(2 * temp_theta[nx]) *
                        temp_dtheta[nx] *
                        temp_dchi[nx]
                    temp_f[nx] +=
                        pStackup.Dr[layer] * sin(2 * temp_theta[nx]) * temp_d2chi[nx]
                    if !pStackup.is_N[layer]
                        temp_f[nx] +=
                            2 *
                            uhat[s_delta_layer[nx]] *
                            sin(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                            cos(temp_theta[nx])
                    end
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                M = pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 0) : spdiagm(temp_f)
                Jf[s_chi_layer, s_theta_layer] = pSolver.S1S0 * M
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        pStackup.Dr[layer] * sin(2 * temp_theta[nx]) * temp_dchi[nx]
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                M = pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 1) : spdiagm(temp_f)
                Jf[s_chi_layer, s_theta_layer] += pSolver.S1 * M * D1
                # second diffusion equation, Chi dependence
                if !pStackup.is_N[layer]
                    for nx = 1:(pSolver.N_grid)
                        temp_f[nx] =
                            -2 *
                            uhat[s_delta_layer[nx]] *
                            cos(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                            sin(temp_theta[nx])
                    end
                    chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                    M =
                        pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 0) :
                        spdiagm(temp_f)
                    Jf[s_chi_layer, s_chi_layer] = pSolver.S1S0 * M
                else
                    Jf[s_chi_layer, s_chi_layer] .= 0
                end
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        pStackup.Dr[layer] * sin(2 * temp_theta[nx]) * temp_dtheta[nx]
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                M = pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 1) : spdiagm(temp_f)
                Jf[s_chi_layer, s_chi_layer] += pSolver.S1 * M * D1
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] = pStackup.Dr[layer] * sin(temp_theta[nx])^2
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                M = pSolver.use_spectral ? mult(temp_f, mult_bandlimit, 2) : spdiagm(temp_f)
                Jf[s_chi_layer, s_chi_layer] += M * D2
                # condition
                Jf[s_chi_layer, s_chi_layer] *= omega_n
                Jf[s_chi_layer, s_theta_layer] *= omega_n
            end
        end
    end
    return nothing
end

"""
    function _dalpha_int_tn_transparency(alpha::Number)::Number

See also [`_int_tn_transparency`](@ref).
Analytically computes the quantity:
``\\partial_{\\alpha}\\int_{\\pi/2}^{\\pi/2}d\\phi\\frac{\\cos^3\\phi}{\\cos^2\\phi+\\alpha}``

Uses closed form in terms of ``\\coth^{-1}`` when ``\\alpha`` is not too large or too small.
Uses two different Taylor expansions for ``\\alpha \\gg 1`` and ``\\alpha \\ll 1``.
Accuracy of Taylor expansion doesn't matter since high accuracy of the value is not very important for the preconditioner.
"""
function _dalpha_int_tn_transparency(alpha::Number)::Number
    if (1e-10 < abs(alpha)) & (abs(alpha) < 1e10)
        return (sqrt(1 + alpha) - (2 + alpha)*acoth(sqrt(1+alpha)))/(1+alpha)^1.5
    elseif abs(alpha) < 1
        # taylor expansion for small alpha
        return (1 - log(4/alpha)) + (1/2) * (-3 + 2 * log(4/alpha)) * alpha -
               9/16 * (-3 + 2 * log(4/alpha)) * alpha^2 +
               1/48 * (-89 + 60 * log(4/alpha)) * alpha^3 +
               5/1536 * (-617 + 420 * log(4/alpha)) * alpha^4
    else
        # taylor expansion for large alpha
        beta = 1/(1 + alpha)
        return -4/3 * beta^2 - 8/15 * beta^3 - 12/35 * beta^4 - 16/63*beta^5 - 20/99*beta^6
    end
end

"""
    function jf_approx_boundary_conditions!(
        Jf::SparseMatrixCSC{<:Number, Int},
        uhat::Array{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Estimate jacobian for boundary conditions. See also [`jf_approx`](@ref).
"""
function jf_approx_boundary_conditions!(
    Jf::SparseMatrixCSC{<:Number,Int},
    uhat::Array{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    mult_bandlimit::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    for ne = 1:(pSolver.N_energy)
        Emag =
            pSolver.realaxis ? pSolver.energies[ne] :
            pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:(pStackup.num_layer)
            scale =
                isinf(pStackup.l[layer]) ? (layer == 1 ? -2 : 2) : (2 / pStackup.l[layer])
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            end
            if (layer == 1) & (!isinf(pStackup.l[layer]))
                Jf[s_theta_layer[pSolver.bc_idx[1]], s_theta_layer] =
                    (2 / pStackup.l[layer]) * pSolver.neumann[1]
                if pStackup.jdir == :normal
                    Jf[s_theta_layer[pSolver.bc_idx[1]], s_chi_layer] .= 0
                    Jf[s_chi_layer[pSolver.bc_idx[1]], s_chi_layer] =
                        (2 / pStackup.l[layer]) * pSolver.neumann[1]
                    Jf[s_chi_layer[pSolver.bc_idx[1]], s_theta_layer] .= 0
                end
            end
            if (layer == pStackup.num_layer) & (!isinf(pStackup.l[layer]))
                bc_idx = pSolver.bc_idx[pStackup.num_layer == 1 ? 2 : 1]
                Jf[s_theta_layer[bc_idx], s_theta_layer] =
                    (2 / pStackup.l[layer]) * pSolver.neumann[2]
                if pStackup.jdir == :normal
                    Jf[s_theta_layer[bc_idx], s_chi_layer] .= 0
                    Jf[s_chi_layer[bc_idx], s_chi_layer] = pSolver.dirichlet[2]
                    Jf[s_chi_layer[bc_idx], s_theta_layer] .= 0
                end
            end
            if pStackup.num_layer > 1
                theta_left, dtheta_left, chi_left, dchi_left = get_boundary_variables(
                    uhat,
                    s_theta_energy,
                    pStackup.jdir == :normal ? s_chi_energy : s_theta_energy,
                    qtilde,
                    layer,
                    :left,
                    pSolver,
                    pStackup,
                )
                theta_right, dtheta_right, chi_right, dchi_right = get_boundary_variables(
                    uhat,
                    s_theta_energy,
                    pStackup.jdir == :normal ? s_chi_energy : s_theta_energy,
                    qtilde,
                    layer,
                    :right,
                    pSolver,
                    pStackup,
                )
                sigma = zeros(2)
                sigma[1] = pStackup.Nr[layer] * pStackup.Dr[layer]
                if layer + 1 <= pStackup.num_layer
                    sigma[2] = pStackup.Nr[layer+1] * pStackup.Dr[layer+1]
                end
                if layer < pStackup.num_layer
                    theta, dtheta, chi, dchi =
                        theta_right, dtheta_right, chi_right, dchi_right
                    s_theta_layer_right =
                        s_theta_energy[slice_greens_func_layer(pSolver, layer + 1)]
                    if isinf(pStackup.l[layer])
                        if layer == 1
                            neumann_left = -2 * pSolver.neumann[1]
                            dirichlet_left = pSolver.dirichlet[1]
                        else
                            neumann_left = 2 * pSolver.neumann[2]
                            dirichlet_left = pSolver.dirichlet[2]
                        end
                    else
                        neumann_left = (2 / pStackup.l[layer]) * pSolver.neumann[2]
                        dirichlet_left = pSolver.dirichlet[2]
                    end
                    scale_right = isinf(pStackup.l[layer+1]) ? 2 : (2 / pStackup.l[layer+1])
                    neumann_right = scale_right * pSolver.neumann[1]
                    dirichlet_right = pSolver.dirichlet[1]
                    # enforce current continuity on right interface
                    Jf[s_theta_layer[pSolver.bc_idx[2]], s_theta_layer] =
                        -sigma[1] *
                        (
                            sin(chi[1]) * cos(2 * theta[1]) * dchi[1] * dirichlet_left -
                            cos(chi[1]) * neumann_left
                        ) *
                        Emag
                    Jf[s_theta_layer[pSolver.bc_idx[2]], s_theta_layer_right] =
                        sigma[2] *
                        (
                            sin(chi[2]) * cos(2 * theta[2]) * dchi[2] * dirichlet_right -
                            cos(chi[2]) * neumann_right
                        ) *
                        Emag
                    if pStackup.jdir == :normal
                        s_chi_layer_right =
                            s_chi_energy[slice_greens_func_layer(pSolver, layer + 1)]
                        Jf[s_theta_layer[pSolver.bc_idx[2]], s_chi_layer] =
                            -(sigma[1] / 2) *
                            (
                                (
                                    2 * sin(chi[1]) * dtheta[1] +
                                    cos(chi[1]) * sin(2 * theta[1]) * dchi[1]
                                ) * dirichlet_left +
                                sin(chi[1]) * sin(2 * theta[1]) * neumann_left
                            ) *
                            Emag
                        Jf[s_theta_layer[pSolver.bc_idx[2]], s_chi_layer_right] =
                            (sigma[2] / 2) *
                            (
                                (
                                    2 * sin(chi[2]) * dtheta[2] +
                                    cos(chi[2]) * sin(2 * theta[2]) * dchi[2]
                                ) * dirichlet_right +
                                sin(chi[2]) * sin(2 * theta[2]) * neumann_right
                            ) *
                            Emag
                        # second equation (imaginary part)
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_theta_layer] =
                            sigma[1] *
                            (
                                cos(chi[1]) * cos(2 * theta[1]) * dchi[1] * dirichlet_left +
                                sin(chi[1]) * neumann_left
                            ) *
                            Emag
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_theta_layer_right] =
                            -sigma[2] *
                            (
                                cos(chi[2]) *
                                cos(2 * theta[2]) *
                                dchi[2] *
                                dirichlet_right + sin(chi[2]) * neumann_right
                            ) *
                            Emag
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_chi_layer] =
                            (sigma[1] / 2) *
                            (
                                (
                                    2 * cos(chi[1]) * dtheta[1] -
                                    sin(chi[1]) * sin(2 * theta[1]) * dchi[1]
                                ) * dirichlet_left +
                                cos(chi[1]) * sin(2 * theta[1]) * neumann_left
                            ) *
                            Emag
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_chi_layer_right] =
                            -(sigma[2] / 2) *
                            (
                                (
                                    2 * cos(chi[2]) * dtheta[2] -
                                    sin(chi[2]) * sin(2 * theta[2]) * dchi[2]
                                ) * dirichlet_right +
                                cos(chi[2]) * sin(2 * theta[2]) * neumann_right
                            ) *
                            Emag
                    end
                end
                if layer > 1
                    theta, dtheta, chi, dchi = theta_left, dtheta_left, chi_left, dchi_left
                    gamma =
                        pStackup.Nr[layer-1] *
                        pStackup.Dr[layer-1] *
                        pStackup.gamma[layer-1] / 2
                    gamma_cond = (gamma != 0) ? 1/sqrt(gamma) : 1
                    Z = pStackup.Z[layer-1]
                    s_theta_layer_left =
                        s_theta_energy[slice_greens_func_layer(pSolver, layer - 1)]
                    beta =
                        1+cos(theta[1]) * cos(theta[2])+cos(chi[2]-chi[1]) *
                                                        sin(theta[1]) *
                                                        sin(theta[2])
                    if imag(beta) == 0
                        beta = real(beta)
                        beta = (beta >= 2) ? 2 - eps() : beta
                    else
                        beta = (real(beta) >= 2) ? 2 + 1im*imag(beta) - eps() : beta
                    end
                    partial_beta =
                        (
                            _int_tn_transparency(
                                Z*sqrt(2/(2-beta)),
                            )+(2*Z^2/(2-beta)) *
                              _dalpha_int_tn_transparency(2*Z^2/(2-beta))
                        ) / (_int_tn_transparency(Z) * (2 - beta)^2)
                    I_avg = tanaka_nazarov_I_avg(theta, chi, Z)
                    alpha =
                        cos(theta[2])*sin(theta[1]) -
                        cos(chi[2]-chi[1])*sin(theta[2])*cos(theta[1])
                    if isinf(pStackup.l[layer-1])
                        if layer-1 == 1
                            neumann_left = -2 * pSolver.neumann[1]
                            dirichlet_left = pSolver.dirichlet[1]
                        else
                            neumann_left = 2 * pSolver.neumann[2]
                            dirichlet_left = pSolver.dirichlet[2]
                        end
                    else
                        neumann_left = (2 / pStackup.l[layer-1]) * pSolver.neumann[2]
                        dirichlet_left = pSolver.dirichlet[2]
                    end
                    dirichlet_right = pSolver.dirichlet[1]
                    # enforce transparency on left interface
                    bc_idx = pSolver.bc_idx[layer == pStackup.num_layer ? 2 : 1]
                    # F[theta]nu_theta_1
                    Jf[s_theta_layer[bc_idx], s_theta_layer_left] =
                        (
                            gamma * neumann_left +
                            (
                                partial_beta *
                                alpha *
                                (
                                    cos(chi[2] - chi[1]) * cos(theta[1]) * sin(theta[2]) -
                                    sin(theta[1])*cos(theta[2])
                                ) +
                                I_avg * (
                                    cos(chi[2] - chi[1]) *
                                    sin(theta[1]) *
                                    sin(theta[2])+cos(theta[1]) * cos(theta[2])
                                )
                            ) * dirichlet_left
                        ) *
                        Emag *
                        gamma_cond
                    # F[theta]nu_theta_2
                    Jf[s_theta_layer[bc_idx], s_theta_layer] =
                        (
                            partial_beta *
                            alpha *
                            (
                                cos(chi[2]-chi[1])*sin(
                                    theta[1],
                                )*cos(theta[2])-cos(theta[1])*sin(theta[2])
                            ) -
                            I_avg * (
                                cos(chi[2] - chi[1]) * cos(theta[2]) * cos(theta[1]) +
                                sin(theta[2]) * sin(theta[1])
                            )
                        ) *
                        dirichlet_right *
                        Emag *
                        gamma_cond
                    if pStackup.jdir == :normal
                        s_chi_layer_left =
                            s_chi_energy[slice_greens_func_layer(pSolver, layer - 1)]
                        # F[theta]nu_chi_1
                        Jf[s_theta_layer[bc_idx], s_chi_layer_left] =
                            (
                                partial_beta *
                                alpha *
                                sin(chi[2]-chi[1]) *
                                sin(theta[1]) *
                                sin(theta[2]) -
                                I_avg *
                                sin(chi[2] - chi[1]) *
                                sin(theta[2]) *
                                cos(theta[1])
                            ) *
                            dirichlet_left *
                            Emag *
                            gamma_cond
                        # F[theta]nu_chi_2
                        Jf[s_theta_layer[bc_idx], s_chi_layer] =
                            -(
                                partial_beta *
                                alpha *
                                sin(chi[2]-chi[1]) *
                                sin(theta[1]) *
                                sin(theta[2]) -
                                I_avg *
                                sin(chi[2] - chi[1]) *
                                sin(theta[2]) *
                                cos(theta[1])
                            ) *
                            dirichlet_right *
                            Emag *
                            gamma_cond
                        # second equation (imaginary part)
                        # F[chi]nu_theta_1
                        Jf[s_chi_layer[bc_idx], s_theta_layer_left] =
                            (
                                gamma * cos(theta[1]) * dchi[1] -
                                partial_beta *
                                sin(chi[2] - chi[1]) *
                                sin(theta[2]) *
                                (
                                    cos(chi[2] - chi[1]) * cos(theta[1]) * sin(theta[2]) -
                                    sin(theta[1])*cos(theta[2])
                                )
                            ) *
                            dirichlet_left *
                            Emag *
                            gamma_cond
                        # F[chi]nu_theta_2
                        Jf[s_chi_layer[bc_idx], s_theta_layer] =
                            (
                                -partial_beta *
                                sin(chi[2] - chi[1]) *
                                sin(theta[2]) *
                                (
                                    cos(chi[2]-chi[1])*sin(
                                        theta[1],
                                    )*cos(theta[2])-cos(theta[1])*sin(theta[2])
                                ) - I_avg*sin(chi[2]-chi[1])*cos(theta[2])
                            ) *
                            dirichlet_right *
                            Emag *
                            gamma_cond
                        # F[chi]nu_chi_1
                        Jf[s_chi_layer[bc_idx], s_chi_layer_left] =
                            (
                                gamma * sin(theta[1]) * neumann_left +
                                (
                                    -partial_beta *
                                    sin(chi[2]-chi[1]) *
                                    sin(theta[2]) *
                                    sin(chi[2]-chi[1]) *
                                    sin(theta[1]) *
                                    sin(theta[2]) +
                                    I_avg * cos(chi[2]-chi[1]) * sin(theta[2])
                                ) * dirichlet_left
                            ) *
                            Emag *
                            gamma_cond
                        # F[chi]nu_chi_2
                        Jf[s_chi_layer[bc_idx], s_chi_layer] =
                            (
                                partial_beta *
                                sin(chi[2]-chi[1]) *
                                sin(theta[2]) *
                                sin(chi[2]-chi[1]) *
                                sin(theta[1]) *
                                sin(theta[2]) - I_avg * cos(chi[2]-chi[1]) * sin(theta[2])
                            ) *
                            dirichlet_right *
                            Emag *
                            gamma_cond
                    end
                end
            end
        end
    end
    return nothing
end

"""
    function jf_approx_self_consistency!(
        Jf::SparseMatrixCSC{Float64, Int},
        uhat::Array{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Estimate jacobian for self-consistency equation. See also [`jf_approx`](@ref).
"""
function jf_approx_self_consistency!(
    Jf::SparseMatrixCSC{Float64,Int},
    uhat::Array{Float64},
    t::Float64,
    q::Float64,
    mult_bandlimit::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    temp_theta = zeros(eltype(uhat), pSolver.N_grid)
    temp_chi = zeros(eltype(uhat), pSolver.N_grid)
    temp_f = zeros(eltype(uhat), pSolver.N_grid)
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    if pSolver.sum_type == :sparseir
        # this will need to be redefined eventually, since it looks like after v1.1.4,
        # they've dropped the .matrix_svd field when migrating over to using C
        # with a Julia API (instead of native Julia implementation).
        decomp = pSolver.matsubara_sampling.matrix_svd
        sparseir_operator = (decomp.V * ((1 ./ decomp.S) .* decomp.UrealT))
    end
    for layer = 1:(pStackup.num_layer)
        if pStackup.is_N[layer]
            continue
        end
        s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
        if pStackup.jdir == :normal
            s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            Jf[s_delta_layer, s_phi_layer] .= 0
            Jf[s_phi_layer, s_delta_layer] .= 0
            Jf[s_phi_layer, s_phi_layer] .= 0
        end
        Jf[s_delta_layer, s_delta_layer] =
            log(t / pStackup.Tr[layer]) * sparse(1.0I, pSolver.N_grid, pSolver.N_grid)
        for ne = 1:(pSolver.N_energy)
            if pSolver.sum_type == :sparseir
                weight = sparseir_operator[:, ne]' * pSolver.matsubara_weights
            else
                weight = pSolver.matsubara_weights[ne]
            end
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            Jf[s_delta_layer, s_delta_layer] +=
                2 * pi * t / omega_n * weight * sparse(1.0I, pSolver.N_grid, pSolver.N_grid)
            temp_theta = uhat[s_theta_layer]
            chebyshev_values!(temp_theta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                temp_chi = uhat[s_chi_layer]
                chebyshev_values!(temp_chi, pSolver.dct_c2g)
                # nu_phi
                Jf[s_delta_layer, s_phi_layer] -=
                    2 *
                    pi *
                    t *
                    weight *
                    spdiagm(sin.(temp_chi .- uhat[s_phi_layer]) .* sin.(temp_theta))
                # nu_theta
                Jf[s_delta_layer, s_theta_layer] -=
                    2 *
                    pi *
                    t *
                    weight *
                    spdiagm(cos.(temp_chi .- uhat[s_phi_layer]) .* cos.(temp_theta))
                # nu_chi
                Jf[s_delta_layer, s_chi_layer] +=
                    2 *
                    pi *
                    t *
                    weight *
                    spdiagm(sin.(temp_chi .- uhat[s_phi_layer]) .* sin.(temp_theta))
                # nu_phi
                Jf[s_phi_layer, s_phi_layer] +=
                    -weight *
                    spdiagm(cos.(temp_chi .- uhat[s_phi_layer]) .* sin.(temp_theta))
                # nu_theta
                Jf[s_phi_layer, s_theta_layer] +=
                    weight *
                    spdiagm(sin.(temp_chi .- uhat[s_phi_layer]) .* cos.(temp_theta))
                # nu_chi
                Jf[s_phi_layer, s_chi_layer] +=
                    weight *
                    spdiagm(cos.(temp_chi .- uhat[s_phi_layer]) .* sin.(temp_theta))
            else
                Jf[s_delta_layer, s_theta_layer] -=
                    2 * pi * t * weight * spdiagm(cos.(temp_theta))
            end
        end
    end
    return nothing
end

"""
    function make_preconditioner(
        Jf::SparseMatrixCSC{<:Number, Int},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Function

Creates a function which applies a preconditioner.

Properties of returned function:

Applies a preconditioner to `input` and writes to buffer `output`,
based on supplied approximate Jacobian `Jf`.
"""
function make_preconditioner(
    Jf::SparseMatrixCSC{<:Number,Int},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Function
    # efficiently apply DFT operators to handle hat{Theta}
    # in self-consistency equation
    #
    # First, decompose Jf into two parts, the part that corresponds
    # to diffusion/boundary conditions
    N_order = size_order_param(pSolver, pStackup) * pStackup.num_S
    unit = (pSolver.realaxis ? 1.0 + 0im : 1.0)
    Jf_theta = sparse(unit*I, size(Jf))
    Jf_theta[(N_order+1):end, (N_order+1):end] = Jf[(N_order+1):end, (N_order+1):end]
    # when N_grid >> N_energy, the boundary conditions can make UMFPACK think
    # there is a dense row and adjust the row reordering scheme.
    # This causes the LU factors to be computed with a much more dense U
    # factor (e.g. 10x as many non-zero entries).
    #
    # If we override the ordering of the matrix, then this won't happen.
    # The optimal ordering keeps the upper block identity matrix the same,
    # and then reverses the order of the remaining rows.
    lu_Jf_theta = lu(Jf_theta, q = [1:N_order; size(Jf, 2):-1:(N_order+1)])
    Jf_delta_inv = sparse(unit*I, N_order, size(Jf, 2))
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    for layer = 1:pStackup.num_layer
        s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
        if pStackup.jdir == :normal
            s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
        end
        for nx = 1:(pSolver.N_grid)
            Jf_delta_inv[s_delta_layer[nx], s_delta_layer[nx]] =
                1 / Jf[s_delta_layer[nx], s_delta_layer[nx]]
            if pStackup.jdir == :normal
                Jf_delta_inv[s_phi_layer[nx], s_phi_layer[nx]] =
                    1 / Jf[s_phi_layer[nx], s_phi_layer[nx]]
            end
        end
        for ne = 1:(pSolver.N_energy)
            s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            if pStackup.jdir == :normal
                s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
            end
            for nx = 1:(pSolver.N_grid)
                Jf_delta_inv[s_delta_layer[nx], s_theta_layer[nx]] =
                    -Jf[s_delta_layer[nx], s_theta_layer[nx]] /
                    Jf[s_delta_layer[nx], s_delta_layer[nx]]
                if pStackup.jdir == :normal
                    Jf_delta_inv[s_delta_layer[nx], s_chi_layer[nx]] =
                        -Jf[s_delta_layer[nx], s_chi_layer[nx]] /
                        Jf[s_delta_layer[nx], s_delta_layer[nx]]
                    Jf_delta_inv[s_phi_layer[nx], s_theta_layer[nx]] =
                        -Jf[s_phi_layer[nx], s_theta_layer[nx]] /
                        Jf[s_delta_layer[nx], s_delta_layer[nx]]
                    Jf_delta_inv[s_phi_layer[nx], s_chi_layer[nx]] =
                        -Jf[s_phi_layer[nx], s_chi_layer[nx]] /
                        Jf[s_delta_layer[nx], s_delta_layer[nx]]
                end
            end
        end
    end
    function apply(output, input)
        output[:] = lu_Jf_theta \ input
        local temp1
        if pSolver.realaxis
            temp1 = Vector{ComplexF64}(undef, pSolver.N_grid)
        else
            temp1 = Vector{Float64}(undef, pSolver.N_grid)
        end
        temp2 = similar(temp1)
        if pStackup.jdir == :normal
            temp3 = similar(temp1)
        end
        # now we transform input rows and multiply by Jf_delta_inv
        for layer = 1:pStackup.num_layer
            s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
            if pStackup.jdir == :normal
                s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            end
            for nx = 1:(pSolver.N_grid)
                temp2[nx] =
                    Jf_delta_inv[s_delta_layer[nx], s_delta_layer[nx]] *
                    output[s_delta_layer[nx]]
            end
            if pStackup.jdir == :normal
                for nx = 1:(pSolver.N_grid)
                    temp3[nx] =
                        Jf_delta_inv[s_phi_layer[nx], s_delta_layer[nx]] *
                        output[s_delta_layer[nx]]
                    temp3[nx] +=
                        Jf_delta_inv[s_phi_layer[nx], s_phi_layer[nx]] *
                        output[s_phi_layer[nx]]
                end
            end
            for ne = 1:pSolver.N_energy
                s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
                s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
                if pStackup.jdir == :normal
                    s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
                    s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                end
                temp1 = output[s_theta_layer]
                chebyshev_values!(temp1, pSolver.dct_c2g)
                for nx = 1:(pSolver.N_grid)
                    temp2[nx] +=
                        Jf_delta_inv[s_delta_layer[nx], s_theta_layer[nx]] * temp1[nx]
                end
                if pStackup.jdir == :normal
                    for nx = 1:(pSolver.N_grid)
                        temp3[nx] +=
                            Jf_delta_inv[s_phi_layer[nx], s_theta_layer[nx]] * temp1[nx]
                    end
                    temp1 = output[s_chi_layer]
                    chebyshev_values!(temp1, pSolver.dct_c2g)
                    for nx = 1:(pSolver.N_grid)
                        temp3[nx] +=
                            Jf_delta_inv[s_phi_layer[nx], s_chi_layer[nx]] * temp1[nx]
                    end
                end
            end
            output[s_delta_layer] = temp2
            if pStackup.jdir == :normal
                output[s_phi_layer] = temp3
            end
        end
    end
    return apply
end
