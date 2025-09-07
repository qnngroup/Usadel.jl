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
        theta_left::Number
        theta_right::Number,
        chi_left::Number,
        chi_right::Number,
        Z::Float64,
        pSolver::SolverParameters,
        N_angle::Int,
    )::Number

Computes modified angle-averaged current for Tanaka Nazarov boundary conditions.
"""
@inline function tanaka_nazarov_I_avg(
    theta_left::Number,
    theta_right::Number,
    chi_left::Number,
    chi_right::Number,
    Z::Float64,
    pSolver::SolverParameters,
)::Number
    # First compute denominator (average of transmission sigma_N(phi))
    sigma(phi) = cos(phi)^2/(cos(phi)^2+Z^2)
    sigma_avg = 0
    for i = 1:pSolver.N_angle
        sigma_phi = sigma(pSolver.tn_angles[i])
        sigma_avg += pSolver.tn_weights[i] * sigma_phi * cos(pSolver.tn_angles[i])
    end
    println(sigma_avg)
    # now compute numerator (weigthed average of current)
    sigma_scaling =
        1 +
        cos(theta_left) * cos(theta_right) +
        cos(chi_left - chi_right) * sin(theta_left) * sin(theta_right)
    sigma_scaling *= 2
    I_avg = 0
    for i = 1:pSolver.N_angle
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
    @inline function f_theta_ultraspherical!(
        uhat_greens_func::AbstractVector{<:Number},
        order_param::Array{Float64},
        ne::Int,
        j::Float64,
        t::Float64,
        jdir::Symbol,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        f::Vector{<:Number},
        temp1::Vector{<:Number},
        temp2::Vector{<:Number},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation using ultraspherical
discretization.
"""
@inline function f_theta_ultraspherical!(
    uhat_greens_func::Vector{<:Number},
    order_param::Vector{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    f::Vector{<:Number},
    temp1::Vector{<:Number},
    temp2::Vector{<:Number},
)::Nothing
    # energy term
    omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
    E = pSolver.complex_theta ? -1im * pSolver.energies[ne] : omega_n
    for layer = 1:pStackup.num_layer
        l = pStackup.l[layer]
        Dr = pStackup.Dr[layer]
        if isinf(l)
            # infinite contacts, use rational chebyshev coordinate remapping
            D2 = pSolver.D2rc
        else
            # finite contacts, use standard affine coordinate remapping
            D2 = (2 / l)^2 * pSolver.D2
        end
        if pStackup.jdir == :inplane
            delta_slice = slice_delta(pSolver, pStackup)[slice_order_param_layer(
                pSolver,
                pStackup,
                layer,
            )]
            theta_slice = slice_theta(pSolver, pStackup)[slice_theta_layer(pSolver, layer)]
            # nonlinear term
            temp1 = uhat_greens_func[theta_slice]
            chebyshev_values!(temp1, pSolver.dct_c2g)
            for nx = 1:pSolver.N_grid
                temp2[nx] = 2 * order_param[delta_slice] * cos(temp1[nx])
                temp2[nx] -= sin(temp1[nx]) * (2 * E + (Dr * q^2) * cos(temp1[nx]))
            end
            # convert to ultraspherical coefficients
            chebyshev_coeffs!(temp2, pSolver.dct_g2c)
            temp1 = pSolver.S1S0 * temp2
            # add diffusive term
            temp2 = Dr * (D2 * uhat_greens_func[theta_slice])
            temp2 += temp1
            # boundary conditions
            temp1 = uhat_theta[theta_slice]
            if layer == 1
                if isinf(l)
                    # Dirichlet BC with bulk value
                    delta = order_param[delta_slice][1]
                    temp2[end-1] =
                        sin(pSolver.dirichlet[1]' * temp1) -
                        delta / sqrt(delta^2 + omega_n^2)
                else
                    # Neumann BC with vacuum
                    temp2[end-1] = pSolver.neumann[1]' * temp1
                end
            else
                scale_r = Dr * pStackup.Nr[layer] / l
                scale_l = pStackup.Dr[layer-1] * pStackup.Nr[layer-1] / pStackup.l[layer-1]
                # Neumann current conservation BC
                dtheta_right = pSolver.neumann[1]' * temp1
                if isinf(l)
                    # scale by 2/L, for now L = 1
                    dtheta_right *= 2
                end
                theta_slice_left =
                    slice_theta(pSolver, pStackup)[slice_theta_layer(pSolver, layer - 1)]
                dtheta_left = pSolver.neumann[2]' * uhat_theta[theta_slice_left]
                if isinf(pStackup.l[layer-1])
                    # scale by 2/L, for now L = 1
                    dtheta_left *= 2
                end
                temp2[end-1] = scale_r * dtheta_right - scale_l * dtheta_left
            end
            if layer == pStackup.num_layer
                if isinf(l)
                    # Dirichlet BC with bulk value
                    delta = order_param[delta_slice][end]
                    temp2[end] =
                        sin(pSolver.dirichlet[2]' * temp1) -
                        delta / sqrt(delta^2 + omega_n^2)
                else
                    # Neumann BC with vacuum
                    temp2[end] = pSolver.neumann[2]' * temp1
                end
            else
                # Neumann/Dirichlet current continuity BC (Tanaka Nazarov)
                slice_right = slice_theta_layer(pSolver, layer + 1)
                slice_left = slice_theta_layer(pSolver, layer)
                theta_left = pSolver.dirichlet[2]' * uhat_theta[slice_left]
                theta_right = pSolver.dirichlet[1]' * uhat_theta[slice_right]
                gamma_l = (pStackup.gamma[layer] / 2) * 2 / pStackup.l[layer+1]
                temp2[end] = tanaka_nazarov_I_avg(
                    theta_left,
                    theta_right,
                    chi_left,
                    chi_right,
                    pStackup.Z[layer],
                    pSolver,
                )
                if gamma_l > 0
                    # scale by 1/sqrt(gamma) to improve condition number
                    dtheta_right = pSolver.neumann[1]' * uhat_theta[slice_right]
                    temp2[end] /= sqrt(gamma_l)
                    temp2[end] += sqrt(gamma_l) * dtheta_right
                end
                # scale by E (omega_n or -i*omega) to improve condition number
                temp2[end] *= abs(E)
            end
            f[slice_theta_layer(pSolver, layer)] = temp2
        elseif pStackup.jdir == :normal
            foo
        end
    end
    nothing
end

"""
    @inline function f_theta_finitediff!(
        u_theta::AbstractVector{<:Number},
        delta::Array{Float64},
        ne::Int,
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        f::Vector{<:Number},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation using 2nd-order finite
difference discretization.
"""
@inline function f_theta_finitediff!(
    u_theta::AbstractVector{<:Number},
    delta::Array{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    f::Vector{<:Number},
)::Nothing
    # energy term
    omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
    E = pSolver.complex_theta ? -1im * pSolver.energies[ne] : omega_n
    # get theta_n/theta_s
    for layer = 1:pStackup.num_layer
        @views theta = u_theta[slice_theta_layer(pSolver, layer)]
        l = pStackup.l[layer]
        Dr = pStackup.Dr[layer]
        for nx = 2:(pSolver.N_grid-1)
            f[slice_theta_layer(pSolver, layer)[nx]] =
                (-2.0 * theta[nx] + theta[nx-1] + theta[nx+1]) *
                ((pSolver.N_grid - 1.0) / l)^2.0 +
                (1.0 / Dr) * (
                    2.0 * delta[nx, layer] * cos(theta[nx]) -
                    sin(theta[nx]) * (2 * E + (Dr * q^2) * cos(theta[nx]))
                )
        end
        if layer == 1
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            f[slice_theta_layer(pSolver, layer)[1]] =
                -3 * theta[1] + 4 * theta[2] - theta[3]
        else
            # Neumann current conservation BC (1/N^2 accuracy)
            dtheta_right =
                -3 * u_theta[slice_theta_layer(pSolver, layer)[1]] +
                4 * u_theta[slice_theta_layer(pSolver, layer)[2]] -
                u_theta[slice_theta_layer(pSolver, layer)[3]]
            dtheta_left =
                3 * u_theta[slice_theta_layer(pSolver, layer - 1)[end]] -
                4 * u_theta[slice_theta_layer(pSolver, layer - 1)[end-1]] +
                u_theta[slice_theta_layer(pSolver, layer - 1)[end-2]]
            f[slice_theta_layer(pSolver, layer)[1]] =
                (
                    pStackup.l[layer-1] / pStackup.l[layer] * pStackup.Dr[layer] /
                    pStackup.Dr[layer-1] * pStackup.Nr[layer] / pStackup.Nr[layer-1]
                ) * dtheta_right - dtheta_left
        end
        if layer == pStackup.num_layer
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            dtheta = 3 * theta[end] - 4 * theta[end-1] + theta[end-2]
            f[slice_theta_layer(pSolver, layer)[end]] = dtheta
        else
            # Neumann/Dirichlet current continuity BC (1/N^2 accuracy)
            dtheta_right =
                -1.5 * u_theta[slice_theta_layer(pSolver, layer + 1)[1]] +
                2 * u_theta[slice_theta_layer(pSolver, layer + 1)[2]] -
                0.5 * u_theta[slice_theta_layer(pSolver, layer + 1)[3]]
            theta_left = u_theta[slice_theta_layer(pSolver, layer)[end]]
            theta_right = u_theta[slice_theta_layer(pSolver, layer + 1)[1]]
            gamma_l =
                (pStackup.gamma[layer] / 2) * (pSolver.N_grid - 1.0) / pStackup.l[layer+1]
            if gamma_l == 0
                f[slice_theta_layer(pSolver, layer)[end]] = tanaka_nazarov_I_avg(
                    theta_left,
                    theta_right,
                    pStackup.Z[layer],
                    pSolver.N_angle,
                )
            else
                # scale by 1/sqrt(gamma) to improve condition number
                f[slice_theta_layer(pSolver, layer)[end]] =
                    tanaka_nazarov_I_avg(
                        theta_left,
                        theta_right,
                        pStackup.Z[layer],
                        pSolver.N_angle,
                    ) / sqrt(gamma_l) + sqrt(gamma_l) * dtheta_right
            end
            # scale by E (omega_n or -i*omega) to improve condition number
            f[slice_theta_layer(pSolver, layer)[end]] *= abs(E)
        end
    end
    nothing
end

"""
    function f_theta(
        uhat_theta::Vector{Float64},
        uhat_delta::Vector{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{<:Number}

Applies ``\\hat{\\Theta}`` differential equation with Matsubara formalism, using
discretization set by `pSolver.use_spectral`. Inlines
[f\\_theta\\_ultraspherical!](@ref) or [f\\_theta\\_finitediff\\!](@ref) to actually
implement the function.

``D\\partial_x^2\\Theta - (2\\omega_n + Dq^2\\cos\\Theta)\\sin\\Theta + 2\\Delta\\cos\\Theta``
"""
function f_theta(
    uhat_theta::Vector{Float64},
    uhat_delta::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    f_ne = Vector{Float64}(undef, pSolver.N_grid * pStackup.num_layer)
    theta = Vector{Float64}(undef, pSolver.N_grid)
    if pSolver.use_spectral
        temp2 = similar(theta)
        temp1 = similar(theta)
    end
    delta = Array{Float64}(undef, size_delta(pSolver, pStackup), pStackup.num_layer)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            delta[:, layer] = zeros(size_delta(pSolver, pStackup))
        else
            @views delta[:, layer] =
                uhat_delta[slice_delta(pSolver, pStackup)[slice_delta_layer(
                    pSolver,
                    pStackup,
                    layer,
                )]]

        end
    end
    for ne = 1:pSolver.N_energy
        if pSolver.use_spectral
            @views f_theta_ultraspherical!(
                uhat_theta[slice_theta_ne(pSolver, pStackup, ne)],
                delta,
                ne,
                q,
                t,
                pSolver,
                pStackup,
                f_ne,
                temp2,
                temp1,
            )
        else
            @views f_theta_finitediff!(
                uhat_theta[slice_theta_ne(pSolver, pStackup, ne)],
                delta,
                ne,
                q,
                t,
                pSolver,
                pStackup,
                f_ne,
            )
        end
        f[slice_theta_ne(pSolver, pStackup, ne)] = f_ne
    end
    return f
end

"""
    function f_theta_complex(
        uhat_theta::Vector{ComplexF64},
        delta::Array{Float64},
        ne::Int,
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{ComplexF64}

Applies ``\\hat{\\Theta}`` differential equation with quasiparticle energy
formulation, using discretization set by `pSolver.use_spectral`. Inlines
[f\\_theta\\_ultraspherical!](@ref) or [f\\_theta\\_finitediff\\!](@ref) to actually
implement the function.

``D\\partial_x^2\\Theta + (2iE - Dq^2\\cos\\Theta)\\sin\\Theta + 2\\Delta\\cos\\Theta``
"""
function f_theta_complex(
    uhat_theta::Vector{ComplexF64},
    delta::Array{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{ComplexF64}
    f = similar(uhat_theta)
    if pSolver.use_spectral
        temp1 = Array{ComplexF64}(undef, pSolver.N_grid)
        temp2 = similar(temp1)
        f_theta_ultraspherical!(
            uhat_theta,
            delta,
            ne,
            q,
            t,
            pSolver,
            pStackup,
            f,
            temp1,
            temp2,
        )
    else
        f_theta_finitediff!(uhat_theta, delta, ne, q, t, pSolver, pStackup, f)
    end
    return f
end

"""
    function f_delta(
        uhat_delta::Vector{Float64},
        uhat_theta::Vector{Float64},
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Applies Matsubara gap self-consistency equation, using discretization set by
`pSolver.use_spectral`.

``\\Delta\\log\\frac{T}{T_{\\rm c0}} - 2\\pi T\\sum_{\\omega}\\left(\\sin\\Theta - \\frac{\\Delta}{\\omega}\\right)``
"""
function f_delta(
    uhat_delta::Vector{Float64},
    uhat_theta::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    f = similar(uhat_delta)
    summand = Array{Float64}(
        undef,
        size_delta(pSolver, pStackup),
        pSolver.N_energy,
        pStackup.num_S,
    )
    total = Array{Float64}(undef, size_delta(pSolver, pStackup), pStackup.num_S)
    theta_layer = Vector{Float64}(undef, pSolver.N_grid)
    delta_layer = Vector{Float64}(undef, size_delta(pSolver, pStackup))
    for ne = 1:pSolver.N_energy
        omega_n = t * pi * (2 * pSolver.energies[ne] - 1)
        layer_index = 0
        for layer = 1:pStackup.num_layer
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
        for ne = 1:pSolver.N_energy
            for layer = 1:pStackup.num_S
                total[nx, layer] += pSolver.matsubara_weights[ne] * summand[nx, ne, layer]
            end
        end
    end
    layer_index = 0
    for layer = 1:pStackup.num_layer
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
        uhat::Vector{<:Number},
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
    uhat::Vector{<:Number},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    f[slice_delta(pSolver, pStackup)] = f_delta(
        uhat[slice_delta(pSolver, pStackup)],
        uhat[slice_theta(pSolver, pStackup)],
        q,
        t,
        pSolver,
        pStackup,
    )
    f[slice_theta(pSolver, pStackup)] = f_theta(
        uhat[slice_theta(pSolver, pStackup)],
        uhat[slice_delta(pSolver, pStackup)],
        q,
        t,
        pSolver,
        pStackup,
    )
    return f
end
