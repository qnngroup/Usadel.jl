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
    @inline function size_order_param(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine combined size of ``\\Delta`` and ``\\varphi`` unknown vectors with
configuration `pSolver` and `pStackup`.
"""
@inline function size_order_param(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Int
    return (pStackup.jdir == :inplane ? 1 : 2) * pSolver.N_grid
end

"""
    @inline function size_greens_func(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine combined size of ``\\Theta`` and ``\\chi`` unknown vectors with
configuration `pSolver` and `pStackup`.
"""
@inline function size_greens_func(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Int
    return (pStackup.jdir == :inplane ? 1 : 2) * pSolver.N_grid * pSolver.N_energy
end

"""
    @inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of unknown vector with configuration `pSolver` and
`pStackup`.
"""
@inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return size_order_param(pSolver, pStackup) * pStackup.num_S +
           size_greens_func(pSolver, pStackup) * pStackup.num_layer
end

"""
    @inline function slice_delta(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::StepRange{Int64, Int64}

Get indices for ``|\\Delta|``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_delta(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::StepRange{Int64,Int64}
    step = pStackup.jdir == :inplane ? 1 : 2
    return 1:step:(size_order_param(pSolver, pStackup)*pStackup.num_S)
end

"""
    @inline function slice_phi(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::StepRange{Int64, Int64}

Get indices for ``\\varphi``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_phi(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::StepRange{Int64,Int64}
    return 2:2:(size_order_param(pSolver, pStackup)*pStackup.num_S)
end

"""
    @inline function slice_theta(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::StepRange{Int64, Int64}

Get indices for ``\\Theta``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_theta(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::StepRange{Int64,Int64}
    step = pStackup.jdir == :inplane ? 1 : 2
    return (size_order_param(pSolver, pStackup)*pStackup.num_S+1):step:size_u(
        pSolver,
        pStackup,
    )
end

"""
    @inline function slice_chi(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::StepRange{Int64, Int64}

Get indices for ``\\chi``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_chi(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::StepRange{Int64,Int64}
    return (size_order_param(pSolver, pStackup)*pStackup.num_S+2):2:size_u(
        pSolver,
        pStackup,
    )
end

"""
    @inline function slice_order_param_layer(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        layer::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer of a ``\\Delta`` or ``\\varphi`` vector
"""
@inline function slice_order_param_layer(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    layer::Int64,
)::UnitRange{Int64}
    step = pStackup.jdir == :inplane ? 1 : 2
    offset =
        (sum(1 .- pStackup.is_N[1:layer]) - 1) *
        div(size_order_param(pSolver, pStackup), step) + 1
    offset = (offset <= 0) ? 1 : offset
    return offset:(offset-1+div(size_order_param(pSolver, pStackup), step))
end

"""
    @inline function slice_greens_func_energy(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific ``\\Theta_e`` or ``\\chi_e`` out of a
``\\Theta`` or ``\\chi`` vector.
"""
@inline function slice_greens_func_energy(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    ne::Int64,
)::UnitRange{Int64}
    offset = (ne - 1) * (pStackup.num_layer) * pSolver.N_grid + 1
    return offset:(offset-1+(pStackup.num_layer)*pSolver.N_grid)
end

"""
    @inline function slice_greens_func_layer(
        pSolver::SolverParameters,
        layer::Int64
    )::StepRange{Int64, Int64}

Get indices for selecting a specific layer of a
``\\Theta_e`` or ``\\chi_e`` vector.
"""
@inline function slice_greens_func_layer(
    pSolver::SolverParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (layer - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end

"""
    @inline function tanaka_nazarov_I_avg(
        beta::Number,
        r::Float64,
        Z::Float64,
        weights::Vector{Float64},
        angles::Vector{Float64},
    )::Number

Computes modified angle-averaged current for Tanaka Nazarov boundary conditions.
See also [`bc_transparency`](@ref). Note that this is not the usual definition
of the matrix current ``I`` used in the literature, and instead is a real-valued
integral that appears in both the real and imaginary components of the full
Tanaka-Nazarov boundary condition.
"""
@inline function tanaka_nazarov_I_avg(
    beta::Number,
    r::Float64,
    Z::Float64,
    weights::Vector{Float64},
    angles::Vector{Float64},
)::Number
    s = 0
    for (weight, phi) in zip(weights, angles)
        s += weight * cos(phi) * _tanaka_nazarov_I_avg_integrand(phi, beta, r, Z)
    end
    # double result since angles are only on [0, pi/2]
    return 2 * s
end

"""
    @inline function _tanaka_nazarov_I_avg_integrand(
        phi::Float64,
        beta::Number,
        r::Float64,
        Z::Float64
    )::Number

Integrand for modified angle-averaged current
(does not include angle measure ``\\cos\\phi d\\phi``).
To simplify evaluation and allow reuse for Jacobian calculation
for the preconditioner, the current ``I`` is redefined here to ``\\tilde I``:

```math
I = \\frac{1}{2}[G_1,G_2]\\tilde I
```

Evaluates

```math
\\frac{4T(\\phi)}{4+(\\beta - 2)T(\\phi)}
```

where

```math
T(\\phi) = \\frac{4r\\cos\\phi\\sqrt{1-r^2\\sin^2\\phi}}{4rZ^2+(r\\cos\\phi+sqrt{1-r^2\\sin^2\\phi})^2}
```

and

```math
\\beta = 2G_1G_2 + F_1F_2^*+F_1^*F_2 = 2\\cos\\Theta_1\\cos\\Theta_2+2\\cos\\delta\\chi\\sin\\Theta_1\\sin\\Theta_2
```
"""
@inline function _tanaka_nazarov_I_avg_integrand(
    phi::Float64,
    beta::Number,
    r::Float64,
    Z::Float64,
)::Number
    t1 = r * cos(phi)
    t2 = sqrt(1 - r^2 * sin(phi)^2)
    T = 4 * t1 * t2/(4*r*Z^2 + (t1 + t2)^2)
    return 4 * T/(4 + T * (beta - 2))
end

"""
    @inline function _tanaka_nazarov_beta(
        theta::Vector{<:Number},
        chi::Vector{<:Number},
    )::Number

Evaluate ``\\beta``

```math
\\beta = 2G_1G_2 + F_1F_2^*+F_1^*F_2 = 2\\cos\\Theta_1\\cos\\Theta_2+2\\cos\\delta\\chi\\sin\\Theta_1\\sin\\Theta_2
```
"""
@inline function _tanaka_nazarov_beta(
    theta::Vector{<:Number},
    chi::Vector{<:Number},
)::Number
    return 2 * cos(theta[1]) * cos(theta[2]) +
           2 * cos(chi[2]-chi[1]) * sin(theta[1]) * sin(theta[2])
end

"""
    @inline function bc_current_conservation(
        sigma::Vector{Float64},
        dtheta::Vector{<:Number},
        theta::Vector{<:Number},
        dchi::Vector{<:Number},
        chi::Vector{<:Number},
    )::Vector{<:Number}

Computes current conservation boundary condition.

``\\sigma_1\\hat G_1\\partial_x \\hat G_1 = \\sigma_2\\hat G_2\\partial_x\\hat G_2``
"""
@inline function bc_current_conservation(
    sigma::Vector{Float64},
    dtheta::Vector{<:Number},
    theta::Vector{<:Number},
    dchi::Vector{<:Number},
    chi::Vector{<:Number},
)::Vector{<:Number}
    result = zeros(eltype(theta), 2)
    # loop over either side of the boundary
    for i = 1:2
        result[1] +=
            (-1)^(i + 1) *
            sigma[i] *
            (
                cos(chi[i]) * dtheta[i] -
                sin(chi[i]) * sin(theta[i]) * cos(theta[i]) * dchi[i]
            )
        result[2] +=
            (-1)^(i + 1) *
            sigma[i] *
            (
                sin(chi[i]) * dtheta[i] +
                cos(chi[i]) * sin(theta[i]) * cos(theta[i]) * dchi[i]
            )
    end
    return result
end

"""
    @inline function bc_transparency(
        gamma::Float64,
        dtheta::Vector{<:Number},
        theta::Vector{<:Number},
        dchi::Vector{<:Number},
        chi::Vector{<:Number},
        Z::Float64,
        pSolver::SolverParameters,
    )::Vector{<:Number}

Computes boundary condition for drop in pair amplitude due to current
across finite-transparency boundary. See also [`tanaka_nazarov_I_avg`](@ref)

``\\gamma\\xi_c\\hat G_1\\partial_x\\hat G_1 = \\langle \\hat I \\rangle``
"""
@inline function bc_transparency(
    gamma::Float64,
    kf_ratio::Float64,
    dtheta::Vector{<:Number},
    theta::Vector{<:Number},
    dchi::Vector{<:Number},
    chi::Vector{<:Number},
    Z::Float64,
    pSolver::SolverParameters,
)::Vector{<:Number}
    result = zeros(eltype(theta), 2)
    beta = _tanaka_nazarov_beta(theta, chi)
    Iavg = tanaka_nazarov_I_avg(beta, kf_ratio, Z, pSolver.tn_weights, pSolver.tn_angles)
    result[1] =
        cos(theta[2]) * sin(theta[1]) - cos(chi[2] - chi[1]) * sin(theta[2]) * cos(theta[1])
    result[1] = gamma * dtheta[1] + result[1] * Iavg
    result[2] =
        gamma * sin(theta[1]) * dchi[1] - sin(chi[2] - chi[1]) * sin(theta[2]) * Iavg
    return result
end

"""
    @inline function get_boundary_variables(
        uhat::Vector{<:Number},
        s_theta_energy::StepRange{Int64,Int64},
        s_chi_energy::StepRange{Int64,Int64},
        qtilde::Vector{Float64},
        layer::Int64,
        side::Symbol,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Vector{<:Number},Vector{<:Number},Vector{<:Number},Vector{<:Number}}
"""
@inline function get_boundary_variables(
    uhat::Vector{<:Number},
    s_theta_energy::StepRange{Int64,Int64},
    s_chi_energy::StepRange{Int64,Int64},
    qtilde::Vector{Float64},
    layer::Int64,
    side::Symbol,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Vector{<:Number},Vector{<:Number},Vector{<:Number},Vector{<:Number}}
    # theta, dtheta, chi, dchi
    theta = zeros(eltype(uhat), 2)
    dtheta = zeros(eltype(uhat), 2)
    chi = zeros(eltype(uhat), 2)
    dchi = zeros(eltype(uhat), 2)
    layer_left = side == :left ? layer - 1 : layer
    layer_right = side == :right ? layer + 1 : layer
    if layer_left > 0
        s_theta_left = s_theta_energy[slice_greens_func_layer(pSolver, layer_left)]
        boundary_index = (isinf(pStackup.l[layer_left]) & (layer_left == 1)) ? 1 : 2
        scale =
            isinf(pStackup.l[layer_left]) ? (layer_left == 1 ? -2 : 2) :
            (2 / pStackup.l[layer_left])
        theta[1] = pSolver.dirichlet[boundary_index]' * uhat[s_theta_left]
        dtheta[1] = scale * pSolver.neumann[boundary_index]' * uhat[s_theta_left]
        if pStackup.jdir == :normal
            s_chi_left = s_chi_energy[slice_greens_func_layer(pSolver, layer_left)]
            chi[1] = pSolver.dirichlet[boundary_index]' * uhat[s_chi_left]
            if !isinf(pStackup.l[layer_left])
                chi[1] += pStackup.l[layer_left] * qtilde[layer_left]
            end
            dchi[1] = scale * pSolver.neumann[boundary_index]' * uhat[s_chi_left]
            dchi[1] += qtilde[layer_left]
        end
    end
    if layer_right <= pStackup.num_layer
        s_theta_right = s_theta_energy[slice_greens_func_layer(pSolver, layer_right)]
        boundary_index = (isinf(pStackup.l[layer_right]) & (layer_right == 1)) ? 2 : 1
        scale =
            isinf(pStackup.l[layer_right]) ? (layer_right == 1 ? -2 : 2) :
            (2 / pStackup.l[layer_right])
        theta[2] = pSolver.dirichlet[boundary_index]' * uhat[s_theta_right]
        dtheta[2] = scale * pSolver.neumann[boundary_index]' * uhat[s_theta_right]
        if pStackup.jdir == :normal
            s_chi_right = s_chi_energy[slice_greens_func_layer(pSolver, layer_right)]
            chi[2] = pSolver.dirichlet[boundary_index]' * uhat[s_chi_right]
            dchi[2] = scale * pSolver.neumann[boundary_index]' * uhat[s_chi_right]
            dchi[2] += qtilde[layer_right]
        end
    end
    return theta, dtheta, chi, dchi
end

"""
    @inline function get_qtilde(
        uhat::Vector{Float64},
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Computes qtilde, the an estimate for the linear part of the superfluid momentum.
For end contacts, evaluates Greens function at the vacuum interface.
For internal layers, evaluates at midpoint (Tn(0) = cos(n*pi/2)).
"""
@inline function get_qtilde(
    uhat::Vector{Float64},
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    # determine bulk phase evolution rate (qtilde) to conserve current
    s_theta = slice_theta(pSolver, pStackup)
    qtilde = Array{Float64}(undef, pStackup.num_layer)
    if pSolver.use_spectral
        Tn_center = cos.((0:(pSolver.N_grid-1)) .* pi/2)
    else
        Tn_center = zeros(pSolver.N_grid);
        Tn_center[div(pSolver.N_grid, 2)] = 1;
    end
    if pSolver.sum_type == :sparseir
        summand = Array{Float64}(undef, pSolver.N_energy)
    end
    if pStackup.jdir == :normal
        qtilde[1] = q
        local j
        for layer = 1:pStackup.num_layer
            pair_density = 0
            for ne = 1:pSolver.N_energy
                s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
                s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
                if layer == 1
                    theta =
                        pSolver.dirichlet[isinf(pStackup.l[1]) ? 2 : 1]' *
                        uhat[s_theta_layer]
                elseif layer == pStackup.num_layer
                    theta = pSolver.dirichlet[2]' * uhat[s_theta_layer]
                else
                    theta = Tn_center' * uhat[s_theta_layer]
                end
                if pSolver.sum_type == :sparseir
                    summand[ne] = theta
                else
                    pair_density += pSolver.matsubara_weights[ne] * sin(theta)^2
                end
            end
            if pSolver.sum_type == :sparseir
                pair_density = real(
                    SparseIR.fit(pSolver.matsubara_sampling, summand)' *
                    pSolver.matsubara_weights,
                )
            end
            if layer == 1
                j = q * pStackup.Nr[layer] * pStackup.Dr[layer] * pair_density
            else
                qtilde[layer] = j / (pStackup.Nr[layer] * pStackup.Dr[layer] * pair_density)
            end
        end
    end
    return qtilde
end

"""
    @inline function f_diffusion!(
        f::Vector{<:Number},
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        temp_f::Vector{<:Number},
        temp_theta::Vector{<:Number},
        temp_chi::Vector{<:Number},
        temp_dchi::Vector{<:Number},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation
"""
@inline function f_diffusion!(
    f::Vector{<:Number},
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_f::Vector{<:Number},
    temp_theta::Vector{<:Number},
    temp_chi::Vector{<:Number},
    temp_dchi::Vector{<:Number},
)::Nothing
    # slices
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    for ne = 1:pSolver.N_energy
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        E = pSolver.realaxis ? -1im * pSolver.energies[ne] : omega_n
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:(pStackup.num_layer)
            # slices
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            end
            # finite contacts -> use standard affine coordinate remapping
            # infinite contacts -> use rational chebyshev coordinate remapping
            # for infinite contacts, first layer is flipped to go from -infty to 0
            D2 =
                isinf(pStackup.l[layer]) ? pSolver.D2rc :
                (2 / pStackup.l[layer])^2 * pSolver.D2
            D1 =
                isinf(pStackup.l[layer]) ? ((layer == 1 ? -1 : 1) * pSolver.D1rc) :
                (2 / pStackup.l[layer]) * pSolver.D1
            # get variables on the grid for evaluating nonlinear terms
            temp_theta = uhat[s_theta_layer]
            chebyshev_values!(temp_theta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                # get chi and d/dz chi
                temp_chi = uhat[s_chi_layer]
                temp_dchi = pSolver.luS0 \ (D1 * temp_chi)
                chebyshev_values!(temp_chi, pSolver.dct_c2g)
                chebyshev_values!(temp_dchi, pSolver.dct_c2g)
                temp_dchi .+= qtilde[layer]
            end
            # nonlinear term
            for nx = 1:(pSolver.N_grid)
                # inplane
                # 2 * |Delta| * cos(Theta) - sin(Theta)*(2 * E + D * q^2 * cos(Theta))
                # normal
                # 2 * |Delta| * cos(Theta) * cos(phi - chi) - sin(Theta)*(2 * E + D * (d/dz chi)^2 * cos(Theta))
                if pStackup.is_N[layer]
                    temp_f[nx] = 0
                else
                    temp_f[nx] = 2 * uhat[s_delta_layer[nx]] * cos(temp_theta[nx])
                    if pStackup.jdir == :normal
                        temp_f[nx] *= cos(uhat[s_phi_layer[nx]] - temp_chi[nx])
                    end
                end
                qx = pStackup.jdir == :normal ? temp_dchi[nx] : q
                temp_f[nx] -=
                    sin(temp_theta[nx]) *
                    (2 * E + (pStackup.Dr[layer] * qx^2) * cos(temp_theta[nx]))
            end
            # convert to ultraspherical coefficients
            chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
            temp_f = pSolver.S1S0 * temp_f
            temp_theta = uhat[s_theta_layer]
            # add diffusive term
            temp_f += pStackup.Dr[layer] * (D2 * temp_theta)
            f[s_theta_layer] = temp_f
            # equation for chi (only for current flowing normal to interface)
            if pStackup.jdir == :normal
                # nonlinear diffusive term first
                chebyshev_values!(temp_theta, pSolver.dct_c2g)
                for nx = 1:(pSolver.N_grid)
                    qx = temp_dchi[nx]
                    temp_f[nx] = sin(temp_theta[nx])^2 * qx
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                f[s_chi_layer] = pStackup.Dr[layer] * (pSolver.S1 * D1 * temp_f)
                # nonlinear term
                if !pStackup.is_N[layer]
                    for nx = 1:(pSolver.N_grid)
                        temp_f[nx] =
                            2 *
                            uhat[s_delta_layer[nx]] *
                            sin(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                            sin(temp_theta[nx])
                    end
                    chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                    temp_f = pSolver.S1S0 * temp_f
                    f[s_chi_layer] += temp_f
                end
                # condition
                f[s_chi_layer] .*= abs(E)
            end
        end
    end
    return nothing
end

"""
    @inline function f_boundary_conditions!(
        f::Vector{<:Number},
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        temp_f::Vector{<:Number},
        temp_theta::Vector{<:Number},
        temp_chi::Vector{<:Number},
        temp_dchi::Vector{<:Number},
    )::Nothing

Applies boundary conditions for ``\\hat{\\Theta}`` differential equation.

See also [`bc_current_conservation`](@ref) and [`bc_transparency`](@ref)
"""
@inline function f_boundary_conditions!(
    f::Vector{<:Number},
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_f::Vector{<:Number},
    temp_theta::Vector{<:Number},
    temp_chi::Vector{<:Number},
    temp_dchi::Vector{<:Number},
)::Nothing
    # slices
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_chi = slice_chi(pSolver, pStackup)
    end
    for ne = 1:pSolver.N_energy
        # Emag used for conditioning
        Emag =
            pSolver.realaxis ? pSolver.energies[ne] :
            pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:(pStackup.num_layer)
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            temp_theta = uhat[s_theta_layer]
            ##############################
            # vacuum boundary conditions
            ##############################
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                temp_chi = uhat[s_chi_layer]
            end
            if layer == 1
                # left Neumann BC with vacuum
                if !isinf(pStackup.l[layer])
                    # note that we overwrite [end-1] here, but if !isinf(l) is true,
                    # then this row of the matrix would actually only correspond to
                    # nonlinear terms; the effect of the derivative is zero.
                    f[s_theta_layer[pSolver.bc_idx[1]]] =
                        (2 / pStackup.l[layer]) * pSolver.neumann[1]' * temp_theta
                    if pStackup.jdir == :normal
                        f[s_chi_layer[pSolver.bc_idx[1]]] =
                            (2 / pStackup.l[layer]) * pSolver.neumann[1]' * temp_chi
                    end
                end
                # if layer is infinite-thickness, no vacuum boundary condition
            end
            if layer == pStackup.num_layer
                # right Neumann BC with vacuum
                if !isinf(pStackup.l[layer])
                    # if stackup is just a single layer, then use the final row(s)
                    # for the Neumann condition(s)
                    f[s_theta_layer[pSolver.bc_idx[pStackup.num_layer == 1 ? 2 : 1]]] =
                        (2 / pStackup.l[layer]) * pSolver.neumann[2]' * temp_theta
                    if pStackup.jdir == :normal
                        f[s_chi_layer[pSolver.bc_idx[pStackup.num_layer == 1 ? 2 : 1]]] =
                            pSolver.dirichlet[2]' * temp_chi
                    end
                end
                # if layer is infinite-thickness, no vacuum boundary condition
            end
            #########################################
            # interior boundary conditions
            # current continuity, Tanaka Nazarov
            #########################################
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
                    # enforce current continuity on right interface
                    bc = bc_current_conservation(
                        sigma,
                        dtheta_right,
                        theta_right,
                        dchi_right,
                        chi_right,
                    )
                    f[s_theta_layer[pSolver.bc_idx[2]]] = bc[1] * Emag
                    if pStackup.jdir == :normal
                        f[s_chi_layer[pSolver.bc_idx[2]]] = bc[2] * Emag
                    end
                end
                if layer > 1
                    # enforce transparency on left interface
                    gamma = pStackup.gamma[layer-1]
                    bc = bc_transparency(
                        # gamma, kf_ratio, dtheta, theta, dchi, chi, Z, pSolver,
                        gamma,
                        pStackup.kf_ratio[layer-1],
                        dtheta_left,
                        theta_left,
                        dchi_left,
                        chi_left,
                        pStackup.Z[layer-1],
                        pSolver,
                    )
                    # normally, we put the transparency condition on the second to last row,
                    # but for the final layer, we put the vacuum condition on the second-to-last
                    # row in case it's not required (e.g. in the case of Rational Chebyshev basis
                    # for the semi-infinite interval).
                    bc_idx = pSolver.bc_idx[layer == pStackup.num_layer ? 2 : 1]
                    gamma_cond = (gamma != 0) ? 1/gamma : (1 + pStackup.Z[layer-1]^2)
                    f[s_theta_layer[bc_idx]] = bc[1] * Emag * gamma_cond
                    if pStackup.jdir == :normal
                        f[s_chi_layer[bc_idx]] = bc[2] * Emag * gamma_cond
                    end
                end
            end
        end
    end
    return nothing
end

"""
    function f_self_consistency!(
        f::Vector{Float64},
        uhat::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        temp_f::Vector{Float64},
        temp_theta::Vector{Float64},
        temp_chi::Vector{Float64},
        temp_sum::Vector{Float64},
    )::Vector{Float64}

Applies Matsubara gap self-consistency equation, using discretization set by
`pSolver.use_spectral`.

``\\Delta\\log\\frac{T}{T_{\\rm c0}} - 2\\pi T\\sum_{\\omega}\\left(\\sin\\Theta - \\frac{\\Delta}{\\omega}\\right)``
"""
function f_self_consistency!(
    f::Vector{Float64},
    uhat::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_f::Vector{Float64},
    temp_theta::Vector{Float64},
    temp_chi::Vector{Float64},
    temp_sum::Vector{Float64},
)::Nothing
    # slices
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    f[s_delta] .= 0
    if pStackup.jdir == :normal
        f[s_phi] .= 0
    end
    if pSolver.sum_type == :sparseir
        if pStackup.jdir == :normal
            summand = Array{Float64}(undef, pSolver.N_grid, pSolver.N_energy, 2)
        else
            summand = Array{Float64}(undef, pSolver.N_grid, pSolver.N_energy)
        end
    end
    for layer = 1:(pStackup.num_layer)
        if pStackup.is_N[layer]
            continue
        end
        s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
        if pStackup.jdir == :normal
            s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
        end
        for ne = 1:(pSolver.N_energy)
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
            if pStackup.jdir == :normal
                s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
            end
            # slices
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
            end
            # temp vars
            temp_theta = uhat[s_theta_layer]
            chebyshev_values!(temp_theta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                # get chi
                temp_chi = uhat[s_chi_layer]
                chebyshev_values!(temp_chi, pSolver.dct_c2g)
            end
            for nx = 1:(pSolver.N_grid)
                if pSolver.sum_type == :sparseir
                    if pStackup.jdir == :normal
                        summand[nx, ne, 1] =
                            uhat[s_delta_layer[nx]] / omega_n -
                            sin(temp_theta[nx]) * cos(temp_chi[nx] - uhat[s_phi_layer[nx]])
                        summand[nx, ne, 2] =
                            sin(temp_theta[nx]) * sin(temp_chi[nx] - uhat[s_phi_layer[nx]])
                    else
                        summand[nx, ne] =
                            uhat[s_delta_layer[nx]] / omega_n - sin(temp_theta[nx])
                    end
                else
                    if pStackup.jdir == :normal
                        f[s_delta_layer[nx]] +=
                            pSolver.matsubara_weights[ne] * (
                                uhat[s_delta_layer[nx]] / omega_n -
                                sin(temp_theta[nx]) *
                                cos(temp_chi[nx] - uhat[s_phi_layer[nx]])
                            )
                        f[s_phi_layer[nx]] +=
                            pSolver.matsubara_weights[ne] *
                            sin(temp_theta[nx]) *
                            sin(temp_chi[nx] - uhat[s_phi_layer[nx]])
                    else
                        f[s_delta_layer[nx]] +=
                            pSolver.matsubara_weights[ne] *
                            (uhat[s_delta_layer[nx]] / omega_n - sin(temp_theta[nx]))
                    end
                end
            end
        end
        if pSolver.sum_type == :sparseir
            for nx = 1:(pSolver.N_grid)
                if pStackup.jdir == :normal
                    f[s_delta_layer[nx]] = real(
                        SparseIR.fit(pSolver.matsubara_sampling, summand[nx, :, 1])' *
                        pSolver.matsubara_weights,
                    )
                    f[s_phi_layer[nx]] = real(
                        SparseIR.fit(pSolver.matsubara_sampling, summand[nx, :, 2])' *
                        pSolver.matsubara_weights,
                    )
                else
                    f[s_delta_layer[nx]] = real(
                        SparseIR.fit(pSolver.matsubara_sampling, summand[nx, :])' *
                        pSolver.matsubara_weights,
                    )
                end
            end
        end
    end
    for layer = 1:(pStackup.num_layer)
        if pStackup.is_N[layer]
            continue
        end
        s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
        for nx = 1:(pSolver.N_grid)
            f[s_delta_layer[nx]] *= 2 * pi * t
            f[s_delta_layer[nx]] += uhat[s_delta_layer[nx]] * log(t / pStackup.Tr[layer])
        end
    end
    return nothing
end

"""
    function f_usadel(
        uhat::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Applies Usadel differential equation, boundary conditions, and
Matsubara gap self-consistency equation simultaneously.

See also [`f_diffusion!`](@ref), [`f_boundary_conditions!`](@ref),
and [`f_self_consistency!`](@ref).
"""
function f_usadel(
    uhat::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    f = zeros(size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    # apply diffusion, boundary conditions, and self-consistency equation to f
    f_diffusion!(f, uhat, qtilde, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_boundary_conditions!(
        f,
        uhat,
        qtilde,
        t,
        q,
        pSolver,
        pStackup,
        temp_f,
        temp_1,
        temp_2,
        temp_3,
    )
    f_self_consistency!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    return f
end

function f_usadel_realaxis(
    uhat_greens_func::Vector{ComplexF64},
    uhat_order_param::Vector{Float64},
    t::Float64,
    q::Float64,
    qtilde::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{ComplexF64}
    uhat = [uhat_order_param .+ 0im; uhat_greens_func]
    f = zeros(ComplexF64, size(uhat))
    temp_f = Vector{ComplexF64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    # apply diffusion equation and boundary conditions to f
    f_diffusion!(f, uhat, qtilde, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_boundary_conditions!(
        f,
        uhat,
        qtilde,
        t,
        q,
        pSolver,
        pStackup,
        temp_f,
        temp_1,
        temp_2,
        temp_3,
    )
    f_greens_func = f[(size_order_param(pSolver, pStackup)*pStackup.num_S+1):end]
    return f_greens_func
end

"""
    function _f_usadel_theta(
        uhat_greens_func::Vector{Float64},
        uhat_order_param::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Used only for [`solve_usadel_matsubara_fixed_point`](@ref).
Can be used to solve diffusion equation and boundary
conditions for ``\\Theta`` and ``\\chi`` holding
``\\Delta`` and ``\\varphi`` constant.
"""
function _f_usadel_theta(
    uhat_greens_func::Vector{Float64},
    uhat_order_param::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    uhat = [uhat_order_param; uhat_greens_func]
    f = zeros(Float64, size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    # apply diffusion equation and boundary conditions to f
    f_diffusion!(f, uhat, qtilde, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_boundary_conditions!(
        f,
        uhat,
        qtilde,
        t,
        q,
        pSolver,
        pStackup,
        temp_f,
        temp_1,
        temp_2,
        temp_3,
    )
    f_greens_func = f[(size_order_param(pSolver, pStackup)*pStackup.num_S+1):end]
    return f_greens_func
end

"""
    function _f_usadel_delta(
        uhat_order_param::Vector{Float64},
        uhat_greens_func::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Used only for [`solve_usadel_matsubara_fixed_point`](@ref).
Can be used to solve self-consistency equation for ``\\Delta``
and ``\\varphi`` holding ``\\Theta`` and ``\\chi`` constant.
"""
function _f_usadel_delta(
    uhat_order_param::Vector{Float64},
    uhat_greens_func::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    uhat = [uhat_order_param; uhat_greens_func]
    f = zeros(Float64, size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    # apply diffusion, boundary conditions, and self-consistency equation to f
    f_self_consistency!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_order_param = f[1:(size_order_param(pSolver, pStackup)*pStackup.num_S)]
    return f_order_param
end

"""
    function _f_usadel_delta_nested!(
        uhat_greens_func::Vector{Float64},
        uhat_order_param::Vector{Float64},
        preconditioner!::Function,
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Used only for [`solve_usadel_matsubara_nested_newton`](@ref).
Can be used to solve self-consistency equation for ``\\Delta``
and ``\\varphi``. Solves for ``\\Theta`` and ``\\chi`` based
on initial guess.

Returns full-sized ``f`` (i.e. including both greens function
and order parameter information).
"""
function _f_usadel_delta_nested!(
    uhat_greens_func::Vector{Float64},
    uhat_order_param::Vector{Float64},
    preconditioner::Function,
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    # update theta, chi guess based on delta, phi
    _, _, _, uhat_greens_func[:] = newton(
        (uh_t) -> _f_usadel_theta(uh_t, uhat_order_param, t, q, pSolver, pStackup),
        preconditioner,
        uhat_greens_func,
        pSolver.pJFNK,
    )
    # apply self-consistency equation
    uhat = [uhat_order_param; uhat_greens_func]
    f = zeros(Float64, size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    f_self_consistency!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_order_param = f[1:(size_order_param(pSolver, pStackup)*pStackup.num_S)]
    return f_order_param
end
