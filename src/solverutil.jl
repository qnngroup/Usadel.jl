"""
    function split_greens_func(
        ghat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{<:Number}

Convert vector ``\\hat{\\Theta}`` or ``\\hat{\\chi}`` into an array of ``\\Theta``
or ``\\chi`` (a vector for each energy and layer).
"""
function split_greens_func(
    ghat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{<:Number}
    g = Array{eltype(ghat)}(undef, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    g_layer = Vector{eltype(ghat)}(undef, pSolver.N_grid)
    for ne = 1:pSolver.N_energy
        ne_slice = slice_greens_func_energy(pSolver, pStackup, ne)
        for layer = 1:pStackup.num_layer
            g_layer = ghat[ne_slice[slice_greens_func_layer(pSolver, layer)]]
            if (pSolver.use_spectral)
                chebyshev_values!(g_layer, pSolver.dct_c2g)
            end
            g[:, ne, layer] = g_layer
        end
    end
    return g
end

"""
    function split_order_param(
        delta::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Convert vector ``\\hat{\\Delta}`` or ``\\hat{\\varphi}`` into an array of ``\\Delta`` or ``\\varphi``
(a vector for each layer).
"""
function split_order_param(
    d::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    d = Array{Float64}(undef, pSolver.N_grid, pStackup.num_layer)
    d_layer = Vector{Float64}(undef, pSolver.N_grid)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            d_layer = zeros(pSolver.N_grid)
        else
            d_layer = d[slice_order_param_layer(pSolver, pStackup, layer)]
        end
        d[:, layer] = d_layer
    end
    return d
end

"""
    function split_uhat(
        uhat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{Float64},Array{<:Number}}

Convert unknown vector ``\\hat{u}`` into arrays of ``\\Delta`` and ``\\Theta``.
"""
function split_uhat(
    uhat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{Float64},Array{Float64},Array{<:Number},Array{<:Number}}
    delta = split_order_param(uhat[slice_delta(pSolver, pStackup)], pSolver, pStackup)
    phi = split_order_param(uhat[slice_phi(pSolver, pStackup)], pSolver, pStackup)
    theta = split_greens_func(uhat[slice_theta(pSolver, pStackup)], pSolver, pStackup)
    chi = split_greens_func(uhat[slice_chi(pSolver, pStackup)], pSolver, pStackup)
    return delta, phi, theta, chi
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
            theta_slice = theta[((ne-1)*pSolver.N_grid+1):(ne*pSolver.N_grid), layer]
            if (pSolver.use_spectral)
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
    function theta_jacobian(
        uhat::Vector{<:Number},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{<:Number,Int}

Generates sparsified Jacobian for a single energy, based on largest values of
finite-difference Jacobian calculated for current state ``\\hat{u}`` and
reduced temperature ``t`` and gauge-invariant superfluid momentum ``q``.
`pSolver.pJFNK.Jf_threshold` is used to determine "largness" of Jacobian
values, and `pSolver.pJFNK.Jf_fd` is used to determine the step size used for
the finite-difference Jacobian.
"""
function theta_jacobian(
    uhat::Vector{<:Number},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{<:Number,Int}
    if pSolver.complex_theta
        pOneEnergy = SolverParameters(
            pSolver.N_grid,
            pSolver.N_angle,
            pSolver.pJFNK,
            [maximum(abs.(pSolver.energies))],
            pSolver.use_spectral ? :ultraspherical : :finitedifference,
        )
        Jf_theta = Jacobian_FD(
            (uh_t) -> f_theta_complex(
                uh_t,
                split_delta(real.(uhat[slice_delta(pSolver, pStackup)]), pSolver, pStackup),
                1,
                q,
                t,
                pOneEnergy,
                pStackup,
            ),
            uhat[slice_theta(pSolver, pStackup)][slice_theta_ne(pSolver, pStackup, 1)],
            pSolver.pJFNK.Jf_fd,
        )
    else
        pOneEnergy = SolverParameters(
            pSolver.N_grid,
            1,
            pSolver.N_angle,
            pSolver.pJFNK,
            pSolver.use_spectral ? :ultraspherical : :finitedifference,
            :unitspace,
        )
        Jf_theta = Jacobian_FD(
            (uh_t) -> f_theta(
                uh_t,
                uhat[slice_delta(pSolver, pStackup)],
                q,
                t,
                pOneEnergy,
                pStackup,
            ),
            uhat[slice_theta(pSolver, pStackup)][slice_theta_ne(pSolver, pStackup, 1)],
            pSolver.pJFNK.Jf_fd,
        )
    end
    Jf_theta_sparse =
        pSolver.pJFNK.Jf_threshold * sparse(
            eltype(uhat),
            I,
            pStackup.num_layer * pSolver.N_grid,
            pStackup.num_layer * pSolver.N_grid,
        )
    for r = 1:(pStackup.num_layer*pSolver.N_grid)
        N = norm(Jf_theta[r, :], Inf)
        indices = findall(abs.(Jf_theta[r, :]) .> pSolver.pJFNK.Jf_threshold * N)
        Jf_theta_sparse[r, indices] = Jf_theta[r, indices]
    end
    return Jf_theta_sparse
end

"""
    usadel_jacobian(
        theta_jacobian::SparseMatrixCSC{<:Number,Int},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{<:Number,Int}

Generates sparsified Jacobian for Usadel equations based on single-energy
Theta Jacobian (`theta_jacobian`).
"""
function usadel_jacobian(
    theta_jacobian::SparseMatrixCSC{<:Number,Int},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{<:Number,Int}
    N_unknown = size_u(pSolver, pStackup)
    Jf_usadel = sparse(eltype(theta_jacobian), I, N_unknown, N_unknown)
    Jf_usadel[slice_theta(pSolver, pStackup), slice_theta(pSolver, pStackup)] = kron(
        sparse(eltype(theta_jacobian), I, pSolver.N_energy, pSolver.N_energy),
        theta_jacobian,
    )
    return Jf_usadel
end

"""
    function _quad_interpolate(
        left_bulk::Float64,
        extremum_bulk::Float64,
        right_bulk::Float64,
        width::Float64,
        x_n::Vector{Float64},
    )::Vector{Float64}

Helper for [generate_uinit](@ref) used to smoothly interpolate variables between
estimated bulk and interfacial values. Generates values of 2nd-order interpolating
polynomial that takes on the values left (-width) and right (width) and extremum.
"""
function _quad_interpolate(
    left_bulk::Float64,
    extremum_bulk::Float64,
    right_bulk::Float64,
    x_n::Vector{Float64},
)::Vector{Float64}
    left = left_bulk
    right = right_bulk
    extremum = extremum_bulk
    b = (right - left) / 2
    b0 = left + right - 2 * extremum
    if (abs(extremum - left) < 1e-12) | (abs(extremum - right) < 1e-12)
        a = b0 / 4
    else
        if extremum > max(left, right)
            a = (b0 - sqrt(b0^2 - 4 * b^2)) / 4
        else
            a = (b0 + sqrt(b0^2 - 4 * b^2)) / 4
        end
    end
    if a == 0
        c = extremum
    else
        c = extremum + b^2 / (4a)
    end
    return a * (x_n .^ 2) .+ b * x_n .+ c
end

"""
    function generate_uinit(
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Generates initial guess ``\\hat{u}`` for Matsubara formalism assuming a reduced
temperature ``t``. Assumes uniform spatial distribution of ``\\Theta(\\omega)``
and ``\\Delta``, and assumes ``\\Delta`` follows the BCS temperature fit
``\\Delta(T) = 1.764 \\tanh(1.74\\sqrt{T_c/T - 1})``.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function generate_uinit(
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    N_g = pSolver.N_grid
    N_e = pSolver.N_energy
    N_d = size_delta(pSolver, pStackup)
    delta = zeros(N_d, pStackup.num_S)
    delta_bulk = zeros(pStackup.num_layer)
    theta = zeros(N_g * N_e, pStackup.num_layer)
    theta_bulk = zeros(N_e, pStackup.num_layer)
    omega_n = pi * t * (2 * pSolver.energies .- 1)
    # estimate bulk values for delta
    for layer = 1:pStackup.num_layer
        t_eff = t / pStackup.Tr[layer]
        if pStackup.is_N[layer] || t_eff > 1
            delta_bulk[layer] = 0
        else
            delta_bulk[layer] =
                1.764 * pStackup.Tr[layer] * tanh(1.74 * sqrt(1 / t_eff - 1))
        end
    end
    x_n = pSolver.use_spectral ? chebyshev_nodes(N_g) : collect(range(-1, 1, N_g))
    delta_idx = 1
    theta_intf = zeros(2, N_e)
    delta_intf = zeros(2)
    for layer = 1:pStackup.num_layer
        interface_layers =
            [[max(layer - 1, 1), layer], [layer, min(layer + 1, pStackup.num_layer)]]
        # from Martinis
        for interface = 1:2
            layers = interface_layers[interface]
            if pStackup.Tr[layers[1]] > pStackup.Tr[layers[2]]
                s_layer = layers[1]
                n_layer = layers[2]
            else
                s_layer = layers[2]
                n_layer = layers[1]
            end
            dn_s = pStackup.l[s_layer] * pStackup.Nr[s_layer]
            dn_n = pStackup.l[n_layer] * pStackup.Nr[n_layer]
            alpha = dn_n / dn_s
            if (layer == 1 && interface == 1) ||
               (layer == pStackup.num_layer && interface == 2)
                tau = -1
                delta_intf[interface] = delta_bulk[layer]
            else
                gamma_idx = interface == 1 ? layer - 1 : layer
                # modified to do a sort of softmax of delta_bulk[s_layer]
                # by computing a harmonic mean of the suppression
                a =
                    (
                        pStackup.Nr[s_layer] * pStackup.gamma[gamma_idx] /
                        pStackup.Nr[layers[1]] / (1.13 * (1 + 1 / alpha))
                    )^alpha
                delta_intf[interface] = delta_bulk[s_layer] * a / (1 + a)
                # alternative, heuristic
                a = 1 - 1 / (2 + pStackup.gamma[gamma_idx])
                delta_intf[interface] =
                    a * delta_bulk[s_layer] + (1 - a) * delta_bulk[n_layer]
                if delta_intf[interface] == 0
                    # small offset that will make Theta nonzero, otherwise solver struggles to converge
                    delta_intf[interface] = 1e-6
                end
                tau =
                    pStackup.Nr[layers[1]] / pStackup.gamma[gamma_idx] *
                    (1 / dn_s + 1 / dn_n)
            end
            for ne = 1:N_e
                if tau >= 0
                    theta_intf[interface, ne] = asin(
                        delta_intf[interface] /
                        sqrt(delta_intf[interface]^2 + omega_n[ne]^2),
                    )
                    (
                        1 -
                        pStackup.l[layers[interface]] * pStackup.Nr[layers[interface]] /
                        (dn_s + dn_n) * 1 / (1 + omega_n[ne] / tau)
                    )
                else
                    theta_intf[interface, ne] =
                        asin(delta_bulk[layer] / sqrt(delta_bulk[layer]^2 + omega_n[ne]^2))
                end
            end
        end
        # interpolate theta
        for ne = 1:N_e
            theta_middle =
                asin(delta_bulk[layer] / sqrt(delta_bulk[layer]^2 + omega_n[ne]^2))
            theta[((ne-1)*N_g+1):(ne*N_g), layer] =
                _quad_interpolate(theta_intf[1, ne], theta_middle, theta_intf[2, ne], x_n)
        end
        # interpolate delta 
        if !pStackup.is_N[layer]
            delta[:, delta_idx] = _quad_interpolate(
                delta_intf[1],
                #0.5 * (delta_bulk[layer] + delta_bulk[interface_layers[1][1]]),
                delta_bulk[layer],
                delta_intf[2],
                #0.5 * (delta_bulk[layer] + delta_bulk[interface_layers[2][2]]),
                x_n,
            )
            delta_idx += 1
        end
    end
    return generate_uhat!(delta, theta, pSolver, pStackup)
end

"""
    function generate_thetainit(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{ComplexF64}

Generates initial guess for complex-valued ``\\Theta`` in quasiparticle energy
formulation of Usadel equations. Assumes a spatially invariant and energy
invariant initial distribution of ``\\Theta = \\frac{\\pi}{4}``.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function generate_thetainit(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{ComplexF64}
    size_theta = pStackup.num_layer * pSolver.N_energy * pSolver.N_grid
    theta_init = zeros(ComplexF64, size_theta)
    theta_init_slice = zeros(ComplexF64, pSolver.N_grid)
    for layer = 1:pStackup.num_layer
        for (ne, E) in enumerate(pSolver.energies)
            theta_init_slice = (pi / 4) .* ones(pSolver.N_grid) .+ 0.0im
            if (pSolver.use_spectral)
                chebyshev_coeffs!(theta_init_slice, pSolver.dct_g2c)
            end
            theta_init[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                pSolver,
                layer,
            )]] = theta_init_slice
        end
    end
    return theta_init
end

"""
    function calculate_current(
        uhat::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Float64

Calculates out-of-plane current from a solution vector ``\\hat{u}`` at a
given reduced temperature ``t`` and gauge-invariant momentum ``q``.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function calculate_current(
    uhat::Array{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Float64
    sin2_theta = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    theta_layer = zeros(pSolver.N_grid)
    total = zeros(pSolver.N_grid, pStackup.num_layer)
    thetahat = uhat[slice_theta(pSolver, pStackup)]
    for ne = 1:pSolver.N_energy
        omega_n = t * pi * (2 * pSolver.energies[ne] - 1)
        for layer = 1:pStackup.num_layer
            theta_layer = thetahat[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                pSolver,
                layer,
            )]]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_layer, pSolver.dct_c2g)
            end
            l = pStackup.l[layer] / pStackup.l_tot
            DrNr = pStackup.Dr[layer] * pStackup.Nr[layer]
            sin2_theta[:, ne, layer] = sin.(theta_layer) .^ 2 .* (l * DrNr)
        end
    end
    # compute sum
    for nx = 1:pSolver.N_grid
        total[nx, :] .= 0
        for ne = 1:pSolver.N_energy
            for layer = 1:pStackup.num_layer
                total[nx, layer] +=
                    pSolver.matsubara_weights[ne] * sin2_theta[nx, ne, layer]
            end
        end
    end
    for layer = 1:(pStackup.num_layer-1)
        # divide current at interfaces by 2 so we average contribution of the two overlapping gridpoints
        total[end, layer] /= 2
        total[1, layer+1] /= 2
    end
    sum_sin2_theta = sum(total, dims = 2)[:, 1]
    if pSolver.use_spectral
        # perform integration by transforming to coefficient space and using
        # analytic expression for integral of Chebyshev basis polynomials
        j = q * t * (sum_sin2_theta)
        chebyshev_coeffs!(j, pSolver.dct_g2c)
        current = sum(pSolver.x_int_Tn .* j) / 2
    else
        current = q * t * trapz(range(0, 1, pSolver.N_grid), sum_sin2_theta)
    end
    current *= 4 * pi
    # scale by zero-temperature depairing current
    # see:
    #   Clem, Kogan (PRB 2012)
    #   Kupriyanov, Lukichev (LowTempPhys 1980)
    #   Maki (ProgTheorPhys 1963,1964)
    current /= (1.765^1.5) * 1.491
    return current
end

"""
    function calculate_current(
        uhat::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Calculates out-of-plane current for several solution vectors ``\\hat{u}`` at
reduced temperatures given by `tlist` and gauge-invariant momenta given by
`qlist`.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function calculate_current(
    uhat::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    current = zeros(length(qlist), length(tlist))
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            current[qi, ti] = calculate_current(uhat[:, ti, qi], q, t, pSolver, pStackup)
        end
    end
    return current
end
