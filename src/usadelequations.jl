"""
    @inline function size_delta(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of `Delta` unknown vector with configuration `pSolver` and
`pStackup`.
"""
@inline function size_delta(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return (pSolver.N_grid - 2) * pStackup.num_S
end

"""
    @inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of unknown vector with configuration `pSolver` and
`pStackup`.
"""
@inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return pSolver.N_grid * (pStackup.num_layer * pSolver.N_energy) +
           size_delta(pSolver, pStackup)
end

"""
    @inline function slice_delta(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::UnitRange{Int64}

Get indices for ``\\Delta``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_delta(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::UnitRange{Int64}
    return 1:size_delta(pSolver, pStackup)
end

"""
    @inline function slice_theta(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::UnitRange{Int64}

Get indices for ``\\Theta``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_theta(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::UnitRange{Int64}
    return size_delta(pSolver, pStackup)+1:size_u(pSolver, pStackup)
end

"""
    @inline function slice_delta_layer(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        layer::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer of a ``\\Delta`` vector
"""
@inline function slice_delta_layer(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (sum(1 .- pStackup.is_N[1:layer]) - 1) * (pSolver.N_grid - 2) + 1
    return offset:(offset-1+pSolver.N_grid-2)
end

"""
    @inline function slice_theta_ne(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific ``\\Theta_e`` out of a ``\\Theta`` vector
"""
@inline function slice_theta_ne(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    ne::Int64,
)::UnitRange{Int64}
    offset = (ne - 1) * (pStackup.num_layer) * pSolver.N_grid + 1
    return offset:(offset-1+(pStackup.num_layer)*pSolver.N_grid)
end

"""
    @inline function slice_theta_layer(
        pSolver::SolverParameters,
        layer::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer of a ``\\Theta_e`` vector
"""
@inline function slice_theta_layer(
    pSolver::SolverParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (layer - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end

"""
    function split_thetahat(
        thetahat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_theta::Bool,
    )::Array{<:Number}

Convert vector ``\\hat{\\Theta}`` into an array of ``\\Theta`` (a vector for
each layer). If `reverse_theta` is `true`, then reverse the ``\\Theta`` vectors
after applying a Chebyshev transform (useful for plotting).
"""
function split_thetahat(
    thetahat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_theta::Bool,
)::Array{<:Number}
    theta =
        Array{eltype(thetahat)}(undef, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    theta_layer = Vector{eltype(thetahat)}(undef, pSolver.N_grid)
    for ne = 1:pSolver.N_energy
        ne_slice = slice_theta_ne(pSolver, pStackup, ne)
        for layer = 1:pStackup.num_layer
            theta_layer = thetahat[ne_slice[slice_theta_layer(pSolver, layer)]]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_layer, pSolver.dct_c2g)
                if (reverse_theta)
                    reverse!(theta_layer)
                end
            end
            theta[:, ne, layer] = theta_layer
        end
    end
    return theta
end

"""
    function split_deltahat(
        deltahat::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_delta::Bool,
    )::Array{Float64}

Convert vector ``\\hat{\\Delta}`` into an array of ``\\Delta`` (a vector for
each layer). If `reverse_theta` is `true`, then reverse the ``\\Delta`` vectors
after applying a Chebyshev transform (useful for plotting).
"""
function split_deltahat(
    deltahat::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_delta::Bool,
)::Array{Float64}
    delta = Array{Float64}(undef, pSolver.N_grid - 2, pStackup.num_layer)
    delta_layer = Vector{Float64}(undef, pSolver.N_grid - 2)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            delta_layer = zeros(pSolver.N_grid - 2)
        else
            delta_layer = deltahat[slice_delta_layer(pSolver, pStackup, layer)]
        end
        delta[:, layer] = delta_layer
    end
    return delta
end

"""
    function split_uhat(
        uhat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_u::Bool,
    )::Tuple{Array{<:Number},Array{<:Number}}

Convert unknown vector ``\\hat{u}`` into arrays of ``\\Delta`` and ``\\Theta``.
If `reverse_theta` is `true`, then reverse the ``\\Delta`` and ``\\Theta``
vectors after applying a Chebyshev transform (useful for plotting).
"""
function split_uhat(
    uhat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_u::Bool,
)::Tuple{Array{<:Number},Array{<:Number}}
    delta =
        split_deltahat(uhat[slice_delta(pSolver, pStackup)], pSolver, pStackup, reverse_u)
    theta =
        split_thetahat(uhat[slice_theta(pSolver, pStackup)], pSolver, pStackup, reverse_u)
    return theta, delta
end

"""
    function generate_uhat!(
        delta::Array{<:Number},
        theta::Array{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{<:Number}

Use arrays of ``\\Theta(x)`` and ``\\Delta(x)`` to construct an unknown vector
``\\hat{u}``. Spatial discretization must be on a Chebyshev extrema grid if
`pSolver.use_spectral` is `true`.
"""
function generate_uhat!(
    delta::Array{<:Number},
    theta::Array{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
    uhat = Vector{eltype(theta)}(undef, size_u(pSolver, pStackup))
    layer_index = 0
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            continue
        end
        layer_index += 1
        delta_slice = delta[:, layer_index]
        uhat[slice_delta(pSolver, pStackup)[slice_delta_layer(pSolver, pStackup, layer)]] =
            delta_slice
    end
    for layer = 1:pStackup.num_layer
        for ne = 1:pSolver.N_energy
            theta_slice = theta[(ne-1)*pSolver.N_grid+1:ne*pSolver.N_grid, layer]
            if (pSolver.use_spectral)
                reverse!(theta_slice)
                chebyshev_coeffs!(theta_slice, pSolver.dct_g2c)
            end
            uhat[slice_theta(pSolver, pStackup)[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                pSolver,
                layer,
            )]]] = theta_slice
        end
    end
    return uhat
end

"""
    @inline function f_theta_ultraspherical!(
        uhat_theta::AbstractVector{<:Number},
        delta::Array{Float64},
        ne::Int,
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        f::Vector{<:Number},
        nonlinear::Vector{<:Number},
        temp::Vector{<:Number},
        cos_theta::Vector{<:Number},
        sin_theta::Vector{<:Number},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation using ultraspherical
discretization.
"""
@inline function f_theta_ultraspherical!(
    uhat_theta::AbstractVector{<:Number},
    delta::Array{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    f::Vector{<:Number},
    nonlinear::Vector{<:Number},
    temp::Vector{<:Number},
    cos_theta::Vector{<:Number},
    sin_theta::Vector{<:Number},
)::Nothing
    # energy term
    E =
        pSolver.complex_theta ? -2im * pSolver.energies[ne] :
        2 * pi * t * (2 * pSolver.energies[ne] - 1)
    # get theta_n/theta_s
    for layer = 1:pStackup.num_layer
        theta = uhat_theta[slice_theta_layer(pSolver, layer)]
        chebyshev_values!(theta, pSolver.dct_c2g)
        reverse!(theta)
        l = pStackup.l[layer]
        Dr = pStackup.Dr[layer]
        x_n = chebyshev_nodes(pSolver.N_grid)
        for nx = 2:pSolver.N_grid-1
            temp[nx] =
                (-2.0 * theta[nx] + theta[nx-1] + theta[nx+1]) * (1 / l)^2.0 /
                (x_n[nx] - x_n[nx-1]) / (x_n[nx+1] - x_n[nx]) +
                (1.0 / Dr) * (
                    2.0 * delta[nx-1, layer] * cos(theta[nx]) -
                    sin(theta[nx]) * (E + (Dr * q^2) * cos(theta[nx]))
                )
        end
        #for nx = 2:pSolver.N_grid-1
        #    nonlinear[nx] =
        #        (((l / 2)^2) / Dr) * (
        #            2 * delta[nx-1, layer] * cos(theta[nx]) -
        #            sin(theta[nx]) * (E + (Dr * q^2) * cos(theta[nx]))
        #        )
        #end
        #@views theta = uhat_theta[slice_theta_layer(pSolver, layer)]
        ## 2nd spatial derivative with ultraspherical differentiation matrix D2
        #temp = pSolver.S1S0 \ (pSolver.D2 * theta)
        #chebyshev_values!(temp, pSolver.dct_c2g)
        #for nx = 1:pSolver.N_grid
        #    temp[nx] = temp[nx] + nonlinear[nx]
        #end
        #if layer == 1
        #    # Neumann BC with vacuum
        #    temp[1] = pSolver.neumann[1]' * theta
        #else
        #    # current conservation BC
        #    temp[1] =
        #        (pStackup.Dr[layer] * pStackup.Nr[layer] / pStackup.l[layer]) *
        #        pSolver.neumann[1]' *
        #        uhat_theta[slice_theta_layer(pSolver, layer)] -
        #        (pStackup.Dr[layer-1] * pStackup.Nr[layer-1] / pStackup.l[layer-1]) *
        #        pSolver.neumann[2]' *
        #        uhat_theta[slice_theta_layer(pSolver, layer - 1)]
        #end
        #if layer == pStackup.num_layer
        #    # Neumann BC with vacuum
        #    temp[pSolver.N_grid] = pSolver.neumann[2]' * theta
        #else
        #    # current conservation BC
        #    temp[pSolver.N_grid] =
        #        (
        #            pStackup.gamma[layer] * 2 / pStackup.l[layer+1] * (
        #                pSolver.neumann[1]' *
        #                uhat_theta[slice_theta_layer(pSolver, layer + 1)]
        #            )
        #        ) + sin(
        #            pSolver.dirichlet[2]' * uhat_theta[slice_theta_layer(pSolver, layer)] -
        #            pSolver.dirichlet[1]' *
        #            uhat_theta[slice_theta_layer(pSolver, layer + 1)],
        #        )
        #end
        f[slice_theta_layer(pSolver, layer)] = temp

        theta = uhat_theta[slice_theta_layer(pSolver, layer)]
        chebyshev_values!(theta, pSolver.dct_c2g)
        reverse!(theta)
        if layer == 1
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            f[slice_theta_layer(pSolver, layer)[1]] = -theta[1] + theta[2]
        else
            theta_prev = uhat_theta[slice_theta_layer(pSolver, layer - 1)]
            chebyshev_values!(theta_prev, pSolver.dct_c2g)
            reverse!(theta_prev)
            # Neumann continuity BC (1/N^2 accuracy)
            f[slice_theta_layer(pSolver, layer)[1]] =
                (
                    pStackup.l[layer-1] / pStackup.l[layer] * pStackup.Dr[layer] /
                    pStackup.Dr[layer-1] * pStackup.Nr[layer] / pStackup.Nr[layer-1]
                ) * (-theta[1] + theta[2]) - (theta_prev[end] - theta_prev[end-1])
        end
        if layer == pStackup.num_layer
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            f[slice_theta_layer(pSolver, layer)[end]] = theta[end] - theta[end-1]
        else
            theta_next = uhat_theta[slice_theta_layer(pSolver, layer + 1)]
            chebyshev_values!(theta_next, pSolver.dct_c2g)
            reverse!(theta_next)
            # Dirichlet continuity BC (1/N^2 accuracy)
            dx = x_n[2] - x_n[1]
            f[slice_theta_layer(pSolver, layer)[end]] =
                (pStackup.gamma[layer] * dx / pStackup.l[layer+1]) *
                (-theta_next[1] + theta_next[2]) + sin(theta[end] - theta_next[1])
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
    E =
        pSolver.complex_theta ? -2im * pSolver.energies[ne] :
        2 * pi * t * (2 * pSolver.energies[ne] - 1)
    # get theta_n/theta_s
    for layer = 1:pStackup.num_layer
        @views theta = u_theta[slice_theta_layer(pSolver, layer)]
        l = pStackup.l[layer]
        Dr = pStackup.Dr[layer]
        for nx = 2:pSolver.N_grid-1
            f[slice_theta_layer(pSolver, layer)[nx]] =
                (-2.0 * theta[nx] + theta[nx-1] + theta[nx+1]) *
                ((pSolver.N_grid - 1.0) / l)^2.0 +
                (1.0 / Dr) * (
                    2.0 * delta[nx-1, layer] * cos(theta[nx]) -
                    sin(theta[nx]) * (E + (Dr * q^2) * cos(theta[nx]))
                )
        end
        if layer == 1
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            f[slice_theta_layer(pSolver, layer)[1]] =
                -3 * theta[1] + 4 * theta[2] - theta[3]
        else
            # Neumann continuity BC (1/N^2 accuracy)
            f[slice_theta_layer(pSolver, layer)[1]] =
                (
                    pStackup.l[layer-1] / pStackup.l[layer] * pStackup.Dr[layer] /
                    pStackup.Dr[layer-1] * pStackup.Nr[layer] / pStackup.Nr[layer-1]
                ) * (
                    -3 * u_theta[slice_theta_layer(pSolver, layer)[1]] +
                    4 * u_theta[slice_theta_layer(pSolver, layer)[2]] -
                    u_theta[slice_theta_layer(pSolver, layer)[3]]
                ) - (
                    3 * u_theta[slice_theta_layer(pSolver, layer - 1)[end]] -
                    4 * u_theta[slice_theta_layer(pSolver, layer - 1)[end-1]] +
                    u_theta[slice_theta_layer(pSolver, layer - 1)[end-2]]
                )
        end
        if layer == pStackup.num_layer
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            f[slice_theta_layer(pSolver, layer)[end]] =
                3 * theta[end] - 4 * theta[end-1] + theta[end-2]
        else
            # Dirichlet continuity BC (1/N^2 accuracy)
            f[slice_theta_layer(pSolver, layer)[end]] =
                (pStackup.gamma[layer] * (pSolver.N_grid - 1.0) / pStackup.l[layer+1]) * (
                    -1.5 * u_theta[slice_theta_layer(pSolver, layer + 1)[1]] +
                    2 * u_theta[slice_theta_layer(pSolver, layer + 1)[2]] -
                    0.5 * u_theta[slice_theta_layer(pSolver, layer + 1)[3]]
                ) + sin(
                    u_theta[slice_theta_layer(pSolver, layer)[end]] -
                    u_theta[slice_theta_layer(pSolver, layer + 1)[1]],
                )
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
        nonlinear = similar(theta)
        temp = similar(theta)
        cos_theta = similar(theta)
        sin_theta = similar(theta)
        delta_layer = Vector{Float64}(undef, pSolver.N_grid)
    end
    delta = Array{Float64}(undef, pSolver.N_grid - 2, pStackup.num_layer)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            delta[:, layer] = zeros(pSolver.N_grid - 2)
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
                nonlinear,
                temp,
                cos_theta,
                sin_theta,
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
        nonlinear = Array{ComplexF64}(undef, pSolver.N_grid)
        temp = similar(nonlinear)
        cos_theta = similar(temp)
        sin_theta = similar(temp)
        f_theta_ultraspherical!(
            uhat_theta,
            delta,
            ne,
            q,
            t,
            pSolver,
            pStackup,
            f,
            nonlinear,
            temp,
            cos_theta,
            sin_theta,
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
    summand = Array{Float64}(undef, pSolver.N_grid - 2, pSolver.N_energy, pStackup.num_S)
    total = Array{Float64}(undef, pSolver.N_grid - 2, pStackup.num_S)
    theta_layer = Vector{Float64}(undef, pSolver.N_grid)
    delta_layer = Vector{Float64}(undef, pSolver.N_grid - 2)
    for ne = 1:pSolver.N_energy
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
                reverse!(theta_layer)
            end
            omega_n = t * pi * (2 * pSolver.energies[ne] - 1)
            for nx = 1:pSolver.N_grid-2
                summand[nx, ne, layer_index] =
                    sin(theta_layer[nx+1]) - delta_layer[nx] / omega_n
            end
        end
    end
    # compute sum
    for nx = 1:pSolver.N_grid-2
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
