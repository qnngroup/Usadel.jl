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
    println(sigma_avg)
    # now compute numerator (weigthed average of current)
    sigma_scaling = 1 + prod(cos.(theta)) + cos(diff(chi)[1]) * prod(sin.(theta))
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
    @inline function current_conservation_bc(
        sigma::Vector{Float64},
        dtheta::Vector{Number},
        theta::Vector{<:Number},
        dchi::Vector{Float64},
        chi::Vector{Float64},
    )::Vector{<:Number}

Computes current conservation boundary condition.

``\\sigma_1G_1\\partial_x G_1 = \\sigma_2G_2\\partial_xG_2``
"""
@inline function current_conservation_bc(
    sigma::Vector{Float64},
    dtheta::Vector{Number},
    theta::Vector{<:Number},
    dchi::Vector{Float64},
    chi::Vector{Float64},
)::Vector{<:Number}
    result = zeros(2)
    for i = 1:2
        result[1] +=
            (-1)^i *
            sigma[i] *
            (cos(chi[i]) * dtheta[i] - 0.5 * sin(chi[i]) * sin(2 * theta[i]) * dchi[i])
        result[2] +=
            (-1)^i *
            sigma[i] *
            (sin(chi[i]) * dtheta[i] + 0.5 * cos(chi[i]) * sin(2 * theta[i]) * dchi[i])
    end
    return result
end

"""
    @inline function transparency_bc(
        gamma::Float64,
        dtheta::Vector{Number},
        theta::Vector{<:Number},
        dchi::Vector{Float64},
        chi::Vector{Float64},
    )::Vector{<:Number}

Computes boundary condition for drop in pair amplitude due to current
across finite-transparency boundary.

``\\gamma\\xi_cG_1\\partial_x G_1 = \\langle I \\rangle``
"""
@inline function transparency_bc(
    gamma::Float64,
    dtheta::Vector{Number},
    theta::Vector{<:Number},
    dchi::Vector{Float64},
    chi::Vector{Float64},
    Z::Float64,
    pSolver::SolverParameters,
)::Vector{<:Number}
    result = zeros(2)
    Iavg = tanaka_nazarov_I_avg(theta, chi, Z, pSolver)
    result[1] =
        cos(diff(chi)[1]) * sin(theta[2]) * cos(theta[1]) - cos(theta[2]) * sin(theta[1])
    result[1] = result[1] * Iavg - gamma * dtheta[1]
    result[2] = gamma * sin(theta[1]) * dchi[1] - sin(diff(chi)[1]) * sin(theta[2]) * Iavg
    return result
end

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
            sum_top += w * sin(pSolver.dirichlet[1]' * uhat[s_theta_top])^2
            if isinf(pStackup.l[end])
                sum_bot += w * sin(pSolver.dirichlet[1]' * uhat[s_theta_bot])^2
            else
                sum_bot += w * sin(pSolver.dirichlet[2]' * uhat[s_theta_bot])^2
            end
        end
        qtilde[2] = q * pStackup.Nr[1] * pStackup.Dr[1] * sum_top
        qtilde[2] /= pStackup.Nr[end] * pStackup.Dr[end] * sum_bot
    end
    return qtilde
end

"""
    @inline function f_diffusion!(
        f::Vector{<:Number},
        uhat::Vector{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        temp_theta::Vector{<:Number},
        temp_f::Vector{<:Number},
        temp_chi::Vector{<:Number},
        temp_dchi::Vector{<:Number},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation
"""
@inline function f_diffusion!(
    f::Vector{Float64},
    uhat::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_theta::Vector{Float64},
    temp_f::Vector{Float64},
    temp_chi::Vector{Float64},
    temp_dchi::Vector{Float64},
)::Nothing
    # slices
    s_delta = slice_delta(pSolver, pStackup)
    s_phi = slice_phi(pSolver, pStackup)
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        E = pSolver.complex_theta ? -1im * pSolver.energies[ne] : omega_n
        s_theta_energy =
            slice_theta(pSolver, pStackup)[slice_greens_func_energy(pSolver, pStackup, ne)]
        s_chi_energy =
            slice_chi(pSolver, pStackup)[slice_greens_func_energy(pSolver, pStackup, ne)]
        for layer = 1:(pStackup.num_layer)
            # slices
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
            s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
            s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            # layer properties
            l = pStackup.l[layer]
            Dr = pStackup.Dr[layer]
            # infinite contacts -> use rational chebyshev coordinate remapping
            # finite contacts -> use standard affine coordinate remapping
            D2 = isinf(l) ? pSolver.D2rc : (2 / l)^2 * pSolver.D2
            D1 = isinf(l) ? pSolver.D1rc : (2 / l) * pSolver.D1
            # get variables on the grid for evaluating nonlinear terms
            temp_theta = uhat[s_theta_layer]
            chebyshev_values!(temp_theta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                # get chi and d/dz chi
                temp_chi = uhat[s_chi_layer]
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
                temp_f[nx] = 2 * uhat[s_delta_layer[nx]] * cos(temp_theta[nx])
                qx = q
                if pStackup.jdir == :normal
                    temp_f[nx] *= cos(uhat[s_phi_layer[nx]] - temp_chi)
                    qx = temp_dchi[nx]
                    if (layer == 1) | (layer == pStackup.num_layer)
                        qx += qtilde[layer == 1 ? 1 : 2]
                    end
                end
                temp_f[nx] -=
                    sin(temp_theta[nx]) * (2 * E + (Dr * qx^2) * cos(temp_theta[nx]))
            end
            # convert to ultraspherical coefficients
            chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
            temp_f = pSolver.S1S0 * temp_f
            temp_theta = uhat[s_theta_layer]
            # add diffusive term
            temp_f += Dr * (D2 * temp_theta)
            f[s_theta_layer[1:(end-1)]] = temp_f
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
                f[s_chi_layer[1:(end-1)]] = Dr * (D1 * temp_f)
                # nonlinear term
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        2 *
                        uhat[s_delta_layer[nx]] *
                        sin(uhat[s_phi_layer[nx]] - temp_chi) *
                        sin(temp_theta[nx])
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                temp_f = pSolver.S0 * temp_f
                f[s_chi_layer[1:(end-1)]] += temp_f
            end
        end
    end
    return nothing
end

"""
    @inline function f_boundary_conditions!(
        f::Vector{<:Number},
        uhat::Vector{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        temp_theta::Vector{<:Number},
        temp_f::Vector{<:Number},
        temp_chi::Vector{<:Number},
        temp_dchi::Vector{<:Number},
    )::Nothing

Applies boundary conditions for ``\\hat{\\Theta}`` differential equation
"""
@inline function f_boundary_conditions!(
    f::Vector{Float64},
    uhat::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_theta::Vector{Float64},
    temp_f::Vector{Float64},
    temp_chi::Vector{Float64},
    temp_dchi::Vector{Float64},
)::Nothing
    # slices
    s_delta = slice_delta(pSolver, pStackup)
    s_phi = slice_phi(pSolver, pStackup)
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        E = pSolver.complex_theta ? -1im * pSolver.energies[ne] : omega_n
        s_theta_energy =
            slice_theta(pSolver, pStackup)[slice_greens_func_energy(pSolver, pStackup, ne)]
        s_chi_energy =
            slice_chi(pSolver, pStackup)[slice_greens_func_energy(pSolver, pStackup, ne)]
        for layer = 1:(pStackup.num_layer)
            ##############################
            # vacuum boundary conditions
            ##############################
            # restore temp_theta for use in boundary conditions
            temp_theta = uhat[s_theta_layer]
            temp_chi = uhat[s_chi_layer]
            if layer == 1
                # left Neumann BC with vacuum
                if !isinf(l)
                    # note that we overwrite [end-1] here, but if !isinf(l) is true,
                    # then this row of the matrix would actually only correspond to
                    # nonlinear terms; the effect of the derivative is zero.
                    f[s_theta_layer[end-1]] = pSolver.neumann[1]' * temp_theta
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end-1]] = pSolver.neumann[1]' * temp_chi
                    end
                end
                # if layer is infinite-thickness, no vacuum boundary condition
            end
            if layer == pStackup.num_layer
                # right Neumann BC with vacuum
                if !isinf(l)
                    # if stackup is just a single layer, then use the final row(s)
                    # for the Neumann condition(s)
                    f[s_theta_layer[end-(pStackup.num_layer == 1 ? 0 : 1)]] =
                        pSolver.neumann[2]' * temp_theta
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end-(pStackup.num_layer == 1 ? 0 : 1)]] =
                            pSolver.neumann[2]' * temp_chi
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
                        s_chi_layer_lr =
                            s_chi_energy[slice_greens_func_layer(pSolver, layer + lr)]
                        sigma[lr+1] = pStackup.Nr[layer+lr] * pStackup.Dr[layer+lr]
                        # if using Rational Chebyshev mapping, scale by 2/L, for now L = 1
                        scale = isinf(pStackup.l[layer+lr]) ? 2 : 1
                        dtheta[lr+1] =
                            scale * pSolver.neumann[2-lr]' * uhat[s_theta_layer_lr]
                        theta[lr+1] = pSolver.dirichlet[2-lr]' * uhat[s_theta_layer_lr]
                        if pStackup.jdir == :normal
                            dchi[lr+1] =
                                scale * pSolver.neumann[2-lr]' * uhat[s_chi_layer_lr]
                            if isinf(pStackup.l[layer+lr])
                                dchi[lr+1] += qtilde[layer + lr == 1 ? 1 : 2]
                            end
                            chi[lr+1] = pSolver.dirichlet[2-lr]' * uhat[s_chi_layer_lr]
                        end
                    end
                    bc = current_conservation_bc(sigma, dtheta, theta, dchi, chi)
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
                        s_chi_layer_lr =
                            s_chi_energy[slice_greens_func_layer(pSolver, layer - 1 + lr)]
                        # if using Rational Chebyshev mapping, scale by 2/L, for now L = 1
                        # if not using Rational Chebyshev, scale by 2/l where l is layer thickness
                        scale =
                            isinf(pStackup.l[layer-1+lr]) ? 2 : (2 / pStackup.l[layer-1+lr])
                        dtheta[lr+1] =
                            scale * pSolver.neumann[2-lr]' * uhat[s_theta_layer_lr]
                        theta[lr+1] = pSolver.dirichlet[2-lr]' * uhat[s_theta_layer_lr]
                        if pStackup.jdir == :normal
                            dchi[lr+1] =
                                scale * pSolver.neumann[2-lr]' * uhat[s_chi_layer_lr]
                            if isinf(pStackup.l[layer-1+lr])
                                dchi[lr+1] += qtilde[layer - 1 + lr == 1 ? 1 : 2]
                            end
                            chi[lr+1] = pSolver.dirichlet[2-lr]' * uhat[s_chi_layer_lr]
                        end
                    end
                    bc = transparency_bc(
                        # gamma, dtheta, theta, dchi, chi, Z, pSolver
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
                    # scale by E (omega_n or -i*omega) to improve condition number
                    bc .*= abs(E)
                    # normally, we put the transparency condition on the second to last row,
                    # but for the final layer, we put the vacuum condition on the second-to-last
                    # row in case it's not required (e.g. in the case of Rational Chebyshev basis
                    # for the semi-infinite interval).
                    f[s_theta_layer[end-(layer == pStackup.num_layer ? 0 : 1)]] = bc[1]
                    if pStackup.jdir == :normal
                        f[s_chi_layer[end-(layer == pStackup.num_layer ? 0 : 1)]] = bc[2]
                    end
                end
            end
        end
    end
end

"""
    function f_selfconsistency!(
        f::Vector{Float64},
        uhat::Vector{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        temp_theta::Vector{Float64},
        temp_f::Vector{Float64},
        temp_chi::Vector{Float64},
        temp_dchi::Vector{Float64},
    )::Vector{Float64}

Applies Matsubara gap self-consistency equation, using discretization set by
`pSolver.use_spectral`.

``\\Delta\\log\\frac{T}{T_{\\rm c0}} - 2\\pi T\\sum_{\\omega}\\left(\\sin\\Theta - \\frac{\\Delta}{\\omega}\\right)``
"""
function f_selfconsistency!(
    f::Vector{Float64},
    uhat::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    temp_theta::Vector{Float64},
    temp_f::Vector{Float64},
    temp_chi::Vector{Float64},
    temp_dchi::Vector{Float64},
)::Vector{Float64}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    summand = Array{Float64}(
        undef,
        size_delta(pSolver, pStackup),
        pSolver.N_energy,
        pStackup.num_S,
    )
    total = Array{Float64}(undef, size_delta(pSolver, pStackup), pStackup.num_S)
    theta_layer = Vector{Float64}(undef, pSolver.N_grid)
    delta_layer = Vector{Float64}(undef, size_delta(pSolver, pStackup))
    for ne = 1:(pSolver.N_energy)
        omega_n = t * pi * (2 * pSolver.energies[ne] - 1)
        layer_index = 0
        for layer = 1:(pStackup.num_layer)
            if pStackup.is_N[layer]
                continue
            end
            layer_index += 1
            theta_layer =
                uhat_theta[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                    pSolver,
                    layer,
                )]]
            delta_layer = uhat_delta[slice_delta_layer(pSolver, pStackup, layer)]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_layer, pSolver.dct_c2g)
            end
            for nx = 1:size_delta(pSolver, pStackup)
                summand[nx, ne, layer_index] =
                    sin(theta_layer[nx]) - delta_layer[nx] / omega_n
            end
        end
    end
    # compute sum
    for nx = 1:size_delta(pSolver, pStackup)
        total[nx, :] .= 0
        for ne = 1:(pSolver.N_energy)
            for layer = 1:(pStackup.num_S)
                total[nx, layer] += pSolver.matsubara_weights[ne] * summand[nx, ne, layer]
            end
        end
    end
    layer_index = 0
    for layer = 1:(pStackup.num_layer)
        if pStackup.is_N[layer]
            continue
        end
        layer_index += 1
        delta_layer = uhat_delta[slice_delta_layer(pSolver, pStackup, layer)]
        f[slice_delta_layer(pSolver, pStackup, layer)] =
            log(t / pStackup.Tr[layer]) .* delta_layer -
            (2.0 * pi * t) .* total[:, layer_index]
    end
    return f
end

"""
    function f_usadel(
        uhat::Vector{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{<:Number}

Applies Matsubara gap self-consistency equation and Usadel differential equation
simultaneously, using discretization set by `pSolver.use_spectral`. Uses energy
quadrature if `pSolver.use_energy_quadrature` is `true`.

See also [f\\_theta](@ref) and [f\\_delta](@ref).
"""
function f_usadel(
    uhat::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    f[slice_delta(pSolver, pStackup)] = f_selfconsistency(
        uhat[slice_delta(pSolver, pStackup)],
        uhat[slice_theta(pSolver, pStackup)],
        q,
        t,
        pSolver,
        pStackup,
    )
    f[slice_theta(pSolver, pStackup)] = f_diffusion(
        uhat[slice_theta(pSolver, pStackup)],
        uhat[slice_delta(pSolver, pStackup)],
        q,
        t,
        pSolver,
        pStackup,
    )
    return f
end
