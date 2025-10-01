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
        theta::Vector{<:Number},
        chi::Vector{<:Number},
        Z::Float64,
        pSolver::SolverParameters,
        N_angle::Int,
    )::Number

Computes modified angle-averaged current for Tanaka Nazarov boundary conditions.
See also [bc\\_transparency](@ref). Note that this is not the usual definition
of the matrix current ``I`` used in the literature, and instead is a real-valued
integral that appears in both the real and imaginary components of the full
Tanaka Nazarov boundary condition.
"""
@inline function tanaka_nazarov_I_avg(
    theta::Vector{<:Number},
    chi::Vector{<:Number},
    Z::Float64,
    pSolver::SolverParameters,
)::Number
    # First compute denominator (average of transmission sigma_N(phi))
    sigma(phi) = cos(phi)^2 / (cos(phi)^2 + Z^2)
    sigma_avg = 0
    for i = 1:(pSolver.N_angle)
        sigma_avg +=
            pSolver.tn_weights[i] * sigma(pSolver.tn_angles[i]) * cos(pSolver.tn_angles[i])
    end
    # now compute numerator (weigthed average of current)
    sigma_scaling = 1 + prod(cos.(theta)) + cos(chi[2] - chi[1]) * prod(sin.(theta))
    sigma_scaling *= 2
    I_avg = 0
    for i = 1:(pSolver.N_angle)
        sigma_phi = sigma(pSolver.tn_angles[i])
        I_avg +=
            pSolver.tn_weights[i] * 2 * sigma_phi * cos(pSolver.tn_angles[i]) /
            (4 - sigma_phi * sigma_scaling)
    end
    # divide out by denominator
    I_avg /= sigma_avg
    return I_avg
end

"""
    @inline function bc_current_conservation(
        sigma::Vector{Float64},
        dtheta::Vector{Float64},
        theta::Vector{Float64},
        dchi::Vector{Float64},
        chi::Vector{Float64},
    )::Vector{<:Number}

Computes current conservation boundary condition.

``\\sigma_1G_1\\partial_x G_1 = \\sigma_2G_2\\partial_xG_2``
"""
@inline function bc_current_conservation(
    sigma::Vector{Float64},
    dtheta::Vector{Float64},
    theta::Vector{Float64},
    dchi::Vector{Float64},
    chi::Vector{Float64},
)::Vector{<:Number}
    result = zeros(2)
    # loop over either side of the boundary
    for i = 1:2
        result[1] +=
            (-1)^i *
            sigma[i] *
            (
                cos(chi[i]) * dtheta[i] -
                sin(chi[i]) * sin(theta[i]) * cos(theta[i]) * dchi[i]
            )
        result[2] +=
            (-1)^i *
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
        dtheta::Vector{Float64},
        theta::Vector{Float64},
        dchi::Vector{Float64},
        chi::Vector{Float64},
    )::Vector{<:Number}

Computes boundary condition for drop in pair amplitude due to current
across finite-transparency boundary. See also [tanaka\\_nazarov\\_I\\_avg](@ref)

``\\gamma\\xi_cG_1\\partial_x G_1 = \\langle I \\rangle``
"""
@inline function bc_transparency(
    gamma::Float64,
    dtheta::Vector{Float64},
    theta::Vector{Float64},
    dchi::Vector{Float64},
    chi::Vector{Float64},
    Z::Float64,
    pSolver::SolverParameters,
)::Vector{<:Number}
    result = zeros(2)
    Iavg = tanaka_nazarov_I_avg(theta, chi, Z, pSolver)
    result[1] =
        cos(chi[2] - chi[1]) * sin(theta[2]) * cos(theta[1]) - cos(theta[2]) * sin(theta[1])
    result[1] = result[1] * Iavg - gamma * dtheta[1]
    result[2] =
        gamma * sin(theta[1]) * dchi[1] - sin(chi[2] - chi[1]) * sin(theta[2]) * Iavg
    return result
end

"""
    @inline function get_qtilde(
        uhat::Vector{Float64},
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Computes qtilde, the superfluid momentum at infinity for a semi-infinite contact.
"""
@inline function get_qtilde(
    uhat::Vector{Float64},
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    s_delta = slice_delta(pSolver, pStackup)
    s_phi = slice_phi(pSolver, pStackup)
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = zeros(2)
    if pStackup.jdir == :normal
        qtilde[1] = q
        sum_top = 0
        sum_bot = 0
        s_theta = slice_theta(pSolver, pStackup)
        for ne = 1:(pSolver.N_energy)
            # slices
            s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
            s_theta_top = s_theta_energy[slice_greens_func_layer(pSolver, 1)]
            s_theta_bot =
                s_theta_energy[slice_greens_func_layer(pSolver, pStackup.num_layer)]
            w = pSolver.matsubara_weights[ne]
            sum_top +=
                w *
                sin(
                    pSolver.dirichlet[isinf(pStackup.l[end]) ? 2 : 1]' * uhat[s_theta_top],
                )^2
            sum_bot += w * sin(pSolver.dirichlet[2]' * uhat[s_theta_bot])^2
        end
        qtilde[2] = q * (pStackup.Nr[1] * pStackup.Dr[1] * sum_top)
        qtilde[2] /= pStackup.Nr[end] * pStackup.Dr[end] * sum_bot
    end
    return qtilde
end

"""
    @inline function f_diffusion!(
        f::Vector{<:Number},
        uhat::Vector{Float64},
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
    f::Vector{Float64},
    uhat::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_f::Vector{Float64},
    temp_theta::Vector{Float64},
    temp_chi::Vector{Float64},
    temp_dchi::Vector{Float64},
)::Nothing
    # slices
    s_delta = slice_delta(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_phi = slice_phi(pSolver, pStackup)
        s_chi = slice_chi(pSolver, pStackup)
    end
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        E = pSolver.complex_theta ? -1im * pSolver.energies[ne] : omega_n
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
            # infinite contacts -> use rational chebyshev coordinate remapping
            # finite contacts -> use standard affine coordinate remapping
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
                if (layer == 1)
                    # fix chi = 0 at first interface
                    temp_chi .-=
                        pSolver.dirichlet[isinf(pStackup.l[layer]) ? 2 : 1]' * temp_chi
                end
                temp_dchi = pSolver.luS0 \ (D1 * temp_chi)
                chebyshev_values!(temp_chi, pSolver.dct_c2g)
                chebyshev_values!(temp_dchi, pSolver.dct_c2g)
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
                end
                qx = q
                if pStackup.jdir == :normal
                    temp_f[nx] *= cos(uhat[s_phi_layer[nx]] - temp_chi[nx])
                    qx = temp_dchi[nx]
                    if (layer == 1) | (layer == pStackup.num_layer)
                        qx += qtilde[layer == 1 ? 1 : 2]
                    end
                end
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
                    if (layer == 1) | (layer == pStackup.num_layer)
                        qx += qtilde[layer == 1 ? 1 : 2]
                    end
                    temp_f[nx] = sin(temp_theta[nx])^2 * qx
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                f[s_chi_layer] = pStackup.Dr[layer] * (D1 * temp_f)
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
                    temp_f = pSolver.S0 * temp_f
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
        uhat::Vector{Float64},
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

See also [bc\\_current\\_conservation](@ref) and [bc\\_transparency](@ref)
"""
@inline function f_boundary_conditions!(
    f::Vector{Float64},
    uhat::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_f::Vector{Float64},
    temp_theta::Vector{Float64},
    temp_chi::Vector{Float64},
    temp_dchi::Vector{Float64},
)::Nothing
    # slices
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_chi = slice_chi(pSolver, pStackup)
    end
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        E = pSolver.complex_theta ? -1im * pSolver.energies[ne] : omega_n
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:(pStackup.num_layer)
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
            end
            ##############################
            # vacuum boundary conditions
            ##############################
            # restore temp_theta for use in boundary conditions
            temp_theta = uhat[s_theta_layer]
            if pStackup.jdir == :normal
                temp_chi = uhat[s_chi_layer]
                if (layer == 1)
                    # fix chi = 0 at first interface
                    temp_chi .-=
                        pSolver.dirichlet[isinf(pStackup.l[layer]) ? 2 : 1]' * temp_chi
                end
            end
            if layer == 1
                # left Neumann BC with vacuum
                if !isinf(pStackup.l[layer])
                    # note that we overwrite [end-1] here, but if !isinf(l) is true,
                    # then this row of the matrix would actually only correspond to
                    # nonlinear terms; the effect of the derivative is zero.
                    f[s_theta_layer[end-1]] = pSolver.neumann[1]' * temp_theta
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end-1]] = pSolver.neumann[1]' * temp_chi - qtilde[1]
                    end
                end
                # if layer is infinite-thickness, no vacuum boundary condition
            end
            if layer == pStackup.num_layer
                # right Neumann BC with vacuum
                if !isinf(pStackup.l[layer])
                    # if stackup is just a single layer, then use the final row(s)
                    # for the Neumann condition(s)
                    f[s_theta_layer[end-(pStackup.num_layer==1 ? 0 : 1)]] =
                        pSolver.neumann[2]' * temp_theta
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end-(pStackup.num_layer==1 ? 0 : 1)]] =
                            pSolver.neumann[2]' * temp_chi - qtilde[2]
                    end
                end
                # if layer is infinite-thickness, no vacuum boundary condition
            end
            #########################################
            # interior boundary conditions
            # current continuity, Tanaka Nazarov
            #########################################
            # remember to scale dtheta and dchi accordingly
            # also remember to add qtilde for dchi
            if pStackup.num_layer > 1
                sigma = zeros(2)
                dtheta = zeros(2)
                dchi = zeros(2)
                theta = zeros(2)
                chi = zeros(2)
                if layer < pStackup.num_layer
                    # enforce current continuity
                    for lr = 0:1
                        # lr = 0 -> left, lr = 1 -> right
                        s_theta_layer_lr =
                            s_theta_energy[slice_greens_func_layer(pSolver, layer + lr)]
                        if pStackup.jdir == :normal
                            s_chi_layer_lr =
                                s_chi_energy[slice_greens_func_layer(pSolver, layer + lr)]
                        end
                        sigma[lr+1] = pStackup.Nr[layer+lr] * pStackup.Dr[layer+lr]
                        # if using Rational Chebyshev mapping, scale by 2/L, for now L = 1
                        boundary_idx = 2 - lr
                        if isinf(pStackup.l[layer+lr])
                            if layer + lr == 1
                                scale = -2
                                boundary_idx = 1
                            else
                                scale = 2
                            end
                        else
                            scale = 2 / pStackup.l[layer+lr]
                        end
                        dtheta[lr+1] =
                            scale * pSolver.neumann[boundary_idx]' * uhat[s_theta_layer_lr]
                        theta[lr+1] =
                            pSolver.dirichlet[boundary_idx]' * uhat[s_theta_layer_lr]
                        if pStackup.jdir == :normal
                            dchi[lr+1] =
                                scale *
                                pSolver.neumann[boundary_idx]' *
                                uhat[s_chi_layer_lr]
                            chi[lr+1] =
                                pSolver.dirichlet[boundary_idx]' * uhat[s_chi_layer_lr]
                            if (layer+lr == 1) & isinf(pStackup.l[layer+lr])
                                chi[lr+1] -= pSolver.dirichlet[2]' * uhat[s_chi_layer_lr]
                            end
                            if isinf(pStackup.l[layer+lr]) &
                               ((layer + lr == pStackup.num_layer) | (layer + lr == 1))
                                dchi[lr+1] += qtilde[layer + lr == 1 ? 1 : 2]
                            end
                        end
                    end
                    bc = bc_current_conservation(sigma, dtheta, theta, dchi, chi)
                    f[s_theta_layer[end]] = bc[1]
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end]] = bc[2]
                    end
                end
                if layer > 1
                    # enforce Tanaka Nazarov transparency condition
                    for lr = 0:1
                        # lr = 0 -> left, lr = 1 -> right
                        s_theta_layer_lr =
                            s_theta_energy[slice_greens_func_layer(pSolver, layer - 1 + lr)]
                        if pStackup.jdir == :normal
                            s_chi_layer_lr = s_chi_energy[slice_greens_func_layer(
                                pSolver,
                                layer - 1 + lr,
                            )]
                        end
                        # if using Rational Chebyshev mapping, scale by 2/L, for now L = 1
                        # if not using Rational Chebyshev, scale by 2/l where l is layer thickness
                        boundary_idx = 2 - lr
                        if isinf(pStackup.l[layer-1+lr])
                            if layer - 1 + lr == 1
                                scale = -2
                                boundary_idx = 1
                            else
                                scale = 2
                            end
                        else
                            scale = 2 / pStackup.l[layer-1+lr]
                        end
                        dtheta[lr+1] =
                            scale * pSolver.neumann[boundary_idx]' * uhat[s_theta_layer_lr]
                        theta[lr+1] =
                            pSolver.dirichlet[boundary_idx]' * uhat[s_theta_layer_lr]
                        if pStackup.jdir == :normal
                            dchi[lr+1] =
                                scale *
                                pSolver.neumann[boundary_idx]' *
                                uhat[s_chi_layer_lr]
                            chi[lr+1] =
                                pSolver.dirichlet[boundary_idx]' * uhat[s_chi_layer_lr]
                            if (layer-1+lr == 1) & isinf(pStackup.l[layer-1+lr])
                                chi[lr+1] -= pSolver.dirichlet[2]' * uhat[s_chi_layer_lr]
                            end
                            if isinf(pStackup.l[layer-1+lr]) & (
                                (layer - 1 + lr == pStackup.num_layer) |
                                (layer - 1 + lr == 1)
                            )
                                dchi[lr+1] += qtilde[layer - 1 + lr == 1 ? 1 : 2]
                            end
                        end
                    end
                    bc = bc_transparency(
                        # gamma, dtheta, theta, dchi, chi, Z, pSolver
                        pStackup.Nr[layer-1] *
                        pStackup.Dr[layer-1] *
                        pStackup.gamma[layer-1] / 2,
                        dtheta,
                        theta,
                        dchi,
                        chi,
                        pStackup.Z[layer-1],
                        pSolver,
                    )
                    # scale by 1/sqrt(gamma) to improve condition number
                    if pStackup.gamma[layer-1] != 0
                        bc ./= sqrt(pStackup.gamma[layer-1])
                    end
                    # normally, we put the transparency condition on the second to last row,
                    # but for the final layer, we put the vacuum condition on the second-to-last
                    # row in case it's not required (e.g. in the case of Rational Chebyshev basis
                    # for the semi-infinite interval).
                    f[s_theta_layer[end-(layer==pStackup.num_layer ? 0 : 1)]] = bc[1]
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end-(layer==pStackup.num_layer ? 0 : 1)]] = bc[2]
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
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:(pStackup.num_layer)
            if pStackup.is_N[layer]
                continue
            end
            # slices
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            end
            # temp vars
            temp_theta = uhat[s_theta_layer]
            chebyshev_values!(temp_theta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                # get chi
                temp_chi = uhat[s_chi_layer]
                if (layer == 1)
                    # fix chi = 0 at first interface
                    temp_chi .-=
                        pSolver.dirichlet[isinf(pStackup.l[layer]) ? 2 : 1]' * temp_chi
                end
                chebyshev_values!(temp_chi, pSolver.dct_c2g)
            end
            for nx = 1:(pSolver.N_grid)
                if pStackup.jdir == :normal
                    f[s_delta_layer[nx]] +=
                        pSolver.matsubara_weights[ne] * (
                            sin(temp_theta[nx]) *
                            cos(temp_chi[nx] - uhat[s_phi_layer[nx]]) -
                            uhat[s_delta_layer[nx]] / omega_n
                        )
                    f[s_phi_layer[nx]] +=
                        pSolver.matsubara_weights[ne] *
                        sin(temp_theta[nx]) *
                        sin(temp_chi[nx] - uhat[s_phi_layer[nx]])
                else
                    f[s_delta_layer[nx]] +=
                        pSolver.matsubara_weights[ne] *
                        (sin(temp_theta[nx]) - uhat[s_delta_layer[nx]] / omega_n)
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
            f[s_delta_layer[nx]] -= uhat[s_delta_layer[nx]] * log(t / pStackup.Tr[layer])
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
    )::Vector{<:Number}

Applies Usadel differential equation, boundary conditions, and
Matsubara gap self-consistency equation simultaneously.

See also [f\\_diffusion!](@ref), [f\\_boundary\\_conditions!](@ref),
and [f\\_self\\_consistency!](@ref).
"""
function f_usadel(
    uhat::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = zeros(size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    f_diffusion!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_boundary_conditions!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_self_consistency!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    return f
end
