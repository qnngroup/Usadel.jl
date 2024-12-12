"""
    @inline function omega_n(
        t::Float64,
        n::Int64,
        pSolver::SolverParameters
    )::Float64

Get Matsubara frequency ``\\omega_{n}`` from ``n`` and ``t``
"""
@inline function omega_n(t::Float64, n::Int64, pSolver::SolverParameters)::Float64
    return pi * t * (2 * pSolver.matsubara_indices[n] - 1)
end


"""
    @inline function f_theta_ultraspherical!(
        uhat_theta_ne::AbstractVector{Float64},
        theta_ne::Array{Float64},
        z_ne::Array{Float64},
        phi_ne::Array{Float64},
        ne::Int,
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        f::Vector{Float64},
        nonlinear::Vector{Float64},
        temp::Vector{Float64},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation using ultraspherical
discretization.
"""
@inline function f_theta_ultraspherical!(
    uhat_theta_ne::AbstractVector{Float64},
    theta_ne::AbstractArray{Float64},
    z_ne::AbstractArray{Float64},
    phi_ne::AbstractArray{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    f::Vector{Float64},
    nonlinear::Vector{Float64},
    temp::Vector{Float64},
)::Nothing
    omega_ne = omega_n(t, ne, pSolver)
    for layer = 1:pStackup.N_layer
        temp = theta_ne[:, layer]
        l = pStackup.l[layer]
        Dr = pStackup.Dr[layer]
        for nx = 1:pSolver.N_grid
            nonlinear[nx] =
                2 * (phi_ne[nx, layer] / z_ne[nx, layer]) * cos(temp[nx]) -
                sin(temp[nx]) *
                (2 * z_ne[nx, layer] * omega_ne + (Dr * q^2) * cos(temp[nx]))
        end
        # convert nonlinear term back to ultraspherical basis
        chebyshev_coeffs!(nonlinear, pSolver.dct_plan)
        temp = pSolver.S1S0 * nonlinear
        for nx = 1:pSolver.N_grid
            nonlinear[nx] = (((l / 2)^2) / Dr) * temp[nx]
        end
        @views theta = uhat_theta_ne[slice_theta_layer(pSolver, layer)]
        # 2nd spatial derivative with ultraspherical differentiation matrix D2
        temp = pSolver.D2 * theta
        for nx = 1:pSolver.N_grid
            temp[nx] += nonlinear[nx]
        end
        if layer == 1
            # Neumann BC with vacuum
            @views temp[pSolver.N_grid-1] = pSolver.neumann[1]' * theta
        else
            # Neumann continuity BC
            @views temp[pSolver.N_grid-1] =
                (pStackup.Dr[layer] * pStackup.Nr[layer] / pStackup.l[layer]) *
                pSolver.neumann[1]' *
                uhat_theta_ne[slice_theta_layer(pSolver, layer)] -
                (pStackup.Dr[layer-1] * pStackup.Nr[layer-1] / pStackup.l[layer-1]) *
                pSolver.neumann[2]' *
                uhat_theta_ne[slice_theta_layer(pSolver, layer - 1)]
        end
        if layer == pStackup.N_layer
            # Neumann BC with vacuum
            @views temp[pSolver.N_grid] = pSolver.neumann[2]' * theta
        else
            # Dirichlet continuity BC
            @views temp[pSolver.N_grid] =
                (
                    pStackup.gamma[layer] * 2 / pStackup.l[layer+1] * (
                        pSolver.neumann[1]' *
                        uhat_theta_ne[slice_theta_layer(pSolver, layer + 1)]
                    )
                ) + sin(
                    pSolver.dirichlet[2]' *
                    uhat_theta_ne[slice_theta_layer(pSolver, layer)] -
                    pSolver.dirichlet[1]' *
                    uhat_theta_ne[slice_theta_layer(pSolver, layer + 1)],
                )
        end
        f[slice_theta_layer(pSolver, layer)] = temp
    end
    nothing
end

"""
    @inline function f_theta_finitediff!(
        u_theta_ne::AbstractVector{Float64},
        u_z_ne::AbstractVector{Float64},
        u_phi_ne::AbstractVector{Float64},
        ne::Int,
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        f::Vector{Float64},
    )::Nothing

Applies ``\\hat{\\Theta}`` differential equation using 2nd-order finite
difference discretization.
"""
@inline function f_theta_finitediff!(
    u_theta_ne::AbstractVector{Float64},
    u_z_ne::AbstractVector{Float64},
    u_phi_ne::AbstractVector{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    f::Vector{Float64},
)::Nothing
    # energy term
    omega_ne = omega_n(t, ne, pSolver)
    # get theta_n/theta_s
    for layer = 1:pStackup.N_layer
        @views theta = u_theta_ne[slice_theta_layer(pSolver, layer)]
        @views phi = u_phi_ne[slice_phi_layer(pSolver, pStackup, layer)]
        @views z = u_z_ne[slice_z_layer(pSolver, pStackup, layer)]
        l = pStackup.l[layer]
        Dr = pStackup.Dr[layer]
        for nx = 2:pSolver.N_grid-1
            f[slice_theta_layer(pSolver, layer)[nx]] =
                (-2.0 * theta[nx] + theta[nx-1] + theta[nx+1]) *
                ((pSolver.N_grid - 1.0) / l)^2.0 +
                (1.0 / Dr) * (
                    2.0 * (phi[nx] / z[nx]) * cos(theta[nx]) -
                    sin(theta[nx]) * (2 * z[nx] * omega_ne + (Dr * q^2) * cos(theta[nx]))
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
                    -3 * u_theta_ne[slice_theta_layer(pSolver, layer)[1]] +
                    4 * u_theta_ne[slice_theta_layer(pSolver, layer)[2]] -
                    u_theta_ne[slice_theta_layer(pSolver, layer)[3]]
                ) - (
                    3 * u_theta_ne[slice_theta_layer(pSolver, layer - 1)[end]] -
                    4 * u_theta_ne[slice_theta_layer(pSolver, layer - 1)[end-1]] +
                    u_theta_ne[slice_theta_layer(pSolver, layer - 1)[end-2]]
                )
        end
        if layer == pStackup.N_layer
            # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            f[slice_theta_layer(pSolver, layer)[end]] =
                3 * theta[end] - 4 * theta[end-1] + theta[end-2]
        else
            # Dirichlet continuity BC (1/N^2 accuracy)
            f[slice_theta_layer(pSolver, layer)[end]] =
                (pStackup.gamma[layer] * (pSolver.N_grid - 1.0) / pStackup.l[layer+1]) * (
                    -1.5 * u_theta_ne[slice_theta_layer(pSolver, layer + 1)[1]] +
                    2 * u_theta_ne[slice_theta_layer(pSolver, layer + 1)[2]] -
                    0.5 * u_theta_ne[slice_theta_layer(pSolver, layer + 1)[3]]
                ) + sin(
                    u_theta_ne[slice_theta_layer(pSolver, layer)[end]] -
                    u_theta_ne[slice_theta_layer(pSolver, layer + 1)[1]],
                )
        end
    end
    nothing
end

"""
    function f_theta(
        uhat_theta::Vector{Float64},
        uhat_z::Vector{Float64},
        uhat_phi::Vector{Float64},
        theta::Array{Float64},
        z::Array{Float64},
        phi::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Applies ``\\hat{\\Theta}`` differential equation with Matsubara formalism, using
discretization set by `pSolver.use_spectral`. Inlines
[f\\_theta\\_ultraspherical!](@ref) or [f\\_theta\\_finitediff\\!](@ref) to actually
implement the function.

``D\\partial_x^2\\Theta - (2\\omega_n + Dq^2\\cos\\Theta)\\sin\\Theta + 2\\Delta\\cos\\Theta``
"""
function f_theta(
    uhat_theta::Vector{Float64},
    uhat_z::Vector{Float64},
    uhat_phi::Vector{Float64},
    theta::Array{Float64},
    z::Array{Float64},
    phi::Array{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    f_ne = Vector{Float64}(undef, pSolver.N_grid * pStackup.N_layer)
    if pSolver.use_spectral
        nonlinear = Vector{Float64}(undef, pSolver.N_grid)
        temp = similar(nonlinear)
    end
    for ne = 1:pSolver.N_matsubara
        if pSolver.use_spectral
            @views f_theta_ultraspherical!(
                uhat_theta[slice_theta_ne(pSolver, pStackup, ne)],
                theta[:, ne, :],
                z[:, ne, :],
                phi[:, ne, :],
                ne,
                q,
                t,
                pSolver,
                pStackup,
                f_ne,
                nonlinear,
                temp,
            )
        else
            @views f_theta_finitediff!(
                uhat_theta[slice_theta_ne(pSolver, pStackup, ne)],
                uhat_z[slice_z_ne(pSolver, pStackup, ne)],
                uhat_phi[slice_phi_ne(pSolver, pStackup, ne)],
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
    function f_zphi(
        theta::Array{Float64},
        z::Array{Float64},
        phi::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Vector{Float64}, Vector{Float64}}

Evaluate self-consistency equations for ``Z`` and ``\\phi = \\Delta Z``.
Returns tuple `f_z`, `f_phi` equal to the error for ``Z`` and ``\\phi``
respectively.
"""
function f_zphi(
    theta::Array{Float64},
    z::Array{Float64},
    phi::Array{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Vector{Float64},Vector{Float64}}
    size_z = size_order(pSolver, pStackup)
    f_z = Vector{Float64}(undef, size_z)
    f_phi = Vector{Float64}(undef, size_z)
    omega_d = 30
    for layer = 1:pStackup.N_layer
        if pStackup.is_N[layer]
            continue
        end
        layer_slice = slice_z_layer(pSolver, pStackup, layer)
        Tr2 = pStackup.Tr[layer]^2
        l0 = pStackup.layers[layer].lambda0
        for ne = 1:pSolver.N_matsubara
            ne_slice = slice_z_ne(pSolver, pStackup, ne)
            omega_ne = omega_n(t, ne, pSolver)
            for nx = 1:pSolver.N_grid
                sin_sum = 0
                cos_sum = 0
                for me = 1:pSolver.N_matsubara
                    omega_me = omega_n(t, me, pSolver)
                    domega2 = (omega_ne - omega_me)^2
                    # omega0 ~ Tc^2/lambda0
                    lambda = Tr2 / (Tr2 / l0 + (omega_ne - omega_me)^2)
                    #if (domega2 == 0)
                    #    lambda = l0
                    #else
                    #    lambda = l0 / omega_d^2 * (omega_d^2 + domega2 * log(domega2 / (omega_d^2 + domega2)))
                    #end
                    #println(lambda)
                    #sin_sum +=
                    #    pSolver.matsubara_weights[me] * lambda * sin(theta[nx, me, layer])
                    #cos_sum +=
                    #    pSolver.matsubara_weights[me] * lambda * cos(theta[nx, me, layer])
                    sin_sum +=
                        pSolver.matsubara_weights[me] * lambda * phi[nx, me, layer] /
                        sqrt(phi[nx, me, layer]^2 + z[nx, me, layer]^2 * omega_me^2)
                    cos_sum +=
                        pSolver.matsubara_weights[me] *
                        lambda *
                        z[nx, me, layer] *
                        omega_me^2 /
                        sqrt(phi[nx, me, layer]^2 + z[nx, me, layer]^2 * omega_me^2)
                end
                @views f_z[ne_slice[layer_slice[nx]]] =
                    z[nx, ne, layer] - 1 - 2 * pi * t * cos_sum / omega_ne
                @views f_phi[ne_slice[layer_slice[nx]]] =
                    phi[nx, ne, layer] - 2 * pi * t * sin_sum
            end
        end
    end
    return f_z, f_phi
end

"""
    function f_usadel(
        uhat::Vector{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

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
)::Vector{Float64}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    theta, z, phi = split_uhat(uhat, pSolver, pStackup, false)
    f[slice_theta(pSolver, pStackup)] = f_theta(
        uhat[slice_theta(pSolver, pStackup)],
        uhat[slice_z(pSolver, pStackup)],
        uhat[slice_phi(pSolver, pStackup)],
        theta,
        z,
        phi,
        q,
        t,
        pSolver,
        pStackup,
    )
    f[slice_z(pSolver, pStackup)], f[slice_phi(pSolver, pStackup)] =
        f_zphi(theta, z, phi, q, t, pSolver, pStackup)
    return f
end
