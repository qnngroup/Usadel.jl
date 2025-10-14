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
    g_split =
        Array{eltype(ghat)}(undef, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    g_layer = Vector{eltype(ghat)}(undef, pSolver.N_grid)
    for ne = 1:pSolver.N_energy
        ne_slice = slice_greens_func_energy(pSolver, pStackup, ne)
        for layer = 1:pStackup.num_layer
            g_layer = ghat[ne_slice[slice_greens_func_layer(pSolver, layer)]]
            chebyshev_values!(g_layer, pSolver.dct_c2g)
            g_split[:, ne, layer] = g_layer
        end
    end
    return g_split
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
    d_split = Array{Float64}(undef, pSolver.N_grid, pStackup.num_layer)
    d_layer = Vector{Float64}(undef, pSolver.N_grid)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            d_layer = zeros(pSolver.N_grid)
        else
            d_layer = d[slice_order_param_layer(pSolver, pStackup, layer)]
        end
        d_split[:, layer] = d_layer
    end
    return d_split
end

"""
    function split_uhat(
        uhat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{Float64},Array{Float64},Array{Float64},Array{Float64}}

Convert unknown vector ``\\hat{u}`` into arrays of ``\\Delta``, ``\\varphi``, ``\\Theta`` and ``\\chi``.
If current direction is `:inplane`, then ``\\varphi`` and ``\\chi`` will be zero.
"""
function split_uhat(
    uhat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{Float64},Array{Float64},Array{<:Number},Array{<:Number}}
    delta = split_order_param(uhat[slice_delta(pSolver, pStackup)], pSolver, pStackup)
    theta = split_greens_func(uhat[slice_theta(pSolver, pStackup)], pSolver, pStackup)
    if pStackup.jdir == :normal
        phi = split_order_param(uhat[slice_phi(pSolver, pStackup)], pSolver, pStackup)
        chi = split_greens_func(uhat[slice_chi(pSolver, pStackup)], pSolver, pStackup)
    else
        phi = zeros(pSolver.N_grid, pStackup.num_layer)
        chi = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    end
    return delta, phi, theta, chi
end

"""
    function generate_uhat(
        delta::Array{Float64},
        phi::Array{Float64},
        theta::Array{Float64},
        chi::Array{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Helper function for [generate\\_uinit](@ref). Use arrays of
``\\Delta(x_n)``, ``\\varphi(x_n)``, ``\\Theta(x_n)``, and
``\\chi(x_n)`` to construct an unknown vector ``\\hat{u}``.
"""
function generate_uhat(
    delta::Array{Float64},
    phi::Array{Float64},
    theta::Array{Float64},
    chi::Array{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    uhat = Vector{eltype(theta)}(undef, size_u(pSolver, pStackup))
    s_delta = slice_delta(pSolver, pStackup)
    s_phi = slice_phi(pSolver, pStackup)
    s_theta = slice_theta(pSolver, pStackup)
    s_chi = slice_chi(pSolver, pStackup)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            continue
        end
        uhat[s_delta[slice_order_param_layer(pSolver, pStackup, layer)]] = delta[:, layer]
        if pStackup.jdir == :normal
            uhat[s_phi[slice_order_param_layer(pSolver, pStackup, layer)]] = phi[:, layer]
        end
    end
    for ne = 1:pSolver.N_energy
        s_energy = slice_greens_func_energy(pSolver, pStackup, ne)
        for layer = 1:pStackup.num_layer
            s_layer = slice_greens_func_layer(pSolver, layer)
            theta_slice = theta[:, ne, layer]
            chi_slice = chi[:, ne, layer]
            chebyshev_coeffs!(theta_slice, pSolver.dct_g2c)
            chebyshev_coeffs!(chi_slice, pSolver.dct_g2c)
            uhat[s_theta[s_energy[s_layer]]] = theta_slice
            if pStackup.jdir == :normal
                uhat[s_chi[s_energy[s_layer]]] = chi_slice
            end
        end
    end
    return uhat
end

"""
    function _quad_interpolate(
        left_bulk::Float64,
        extremum_bulk::Float64,
        right_bulk::Float64,
        x_n::Vector{Float64},
    )::Vector{Float64}

Helper for [generate\\_uinit](@ref) used to smoothly interpolate variables between
estimated bulk and interfacial values. Generates values of 2nd-order interpolating
polynomial that takes on the values left (x=-1) and right (x=1) and extremum.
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
    # if extremum is between left/right endpoints, just set it to the endpoint it's closer to
    if (extremum > min(left, right)) & (extremum < max(left, right))
        if abs(extremum - min(left, right)) > abs(extremum - max(left, right))
            extremum = min(left, right)
        else
            extremum = max(left, right)
        end
    end
    b = (right - left) / 2
    b0 = left + right - 2 * extremum
    if (abs(extremum - left) < 1e-9) | (abs(extremum - right) < 1e-9)
        a = b0 / 4
    else
        if extremum < min(left, right)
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
    p = a * (x_n .^ 2) .+ b * x_n .+ c
    return p
end

"""
    function generate_uinit(
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Generates initial guess ``\\hat{u}`` for imaginary (Matsubara) frequency
assuming a reduced temperature ``t``. Uses BCS temperature fit
for bulk values of ``\\Delta`` and ``\\Theta`` at the center of each layer
and uses eqn 5 of [Martinis 2000](https://doi.org/10.1016/S0168-9002(99)01320-0)
to estimate their interfacial values.

For now, just initializes ``\\varphi = \\chi = 0``.
"""
function generate_uinit(
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    delta = zeros(pSolver.N_grid, pStackup.num_layer)
    phi = zeros(pSolver.N_grid, pStackup.num_layer)
    theta = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    chi = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    delta_bulk = zeros(pStackup.num_layer)
    theta_bulk = zeros(pSolver.N_energy, pStackup.num_layer)
    omega_n = pi * t * (2 * pSolver.energies .- 1)
    theta_approx(delta, omega) = asin(delta/sqrt(delta^2 + omega^2))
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
    # heuristic to estimate enhancement of delta based on thickness of layer and boundary transparency
    delta_bulk_unproximitized = delta_bulk[:]
    for layer = 2:(pStackup.num_layer-1)
        delta_bulk[layer] = 0
        w = 0
        for i = -1:1
            # if length of layer is much larger than coherence length, then increasing
            # length should not change amount of proximitization, so we roll off weighting
            # at 1 coherence length. if length is very small, then the effect of
            # proximitization will be small, so weight less strongly.
            w_i = pStackup.l[layer+i] / (1 + pStackup.l[layer+i])
            g_i = i == 0 ? 1 : 1/(2 + pStackup.gamma[layer+(i==-1 ? -1 : 0)])
            w += g_i * w_i
            delta_bulk[layer] += w_i * g_i * delta_bulk_unproximitized[layer+i]
        end
        delta_bulk[layer] /= w
    end
    if pSolver.use_spectral
        x_n = chebyshev_nodes(pSolver.N_grid)
    else
        x_n = collect(range(-1, 1, pSolver.N_grid))
    end
    theta_intf = zeros(2, pStackup.num_layer + 1, pSolver.N_energy)
    delta_intf = zeros(2, pStackup.num_layer + 1)
    for interface = 1:(pStackup.num_layer+1)
        if (interface == 1) || (interface == pStackup.num_layer + 1)
            # just use the bulk value for the exterior/vacuum interfaces
            layer = (interface == 1) ? 1 : pStackup.num_layer
            delta_intf[:, interface] .= delta_bulk[layer]
            for ne = 1:pSolver.N_energy
                theta_intf[:, interface, ne] .= theta_approx(delta_bulk[layer], omega_n[ne])
            end
        else
            left_layer = interface - 1
            right_layer = interface
            hi_tc_layer = left_layer
            lo_tc_layer = right_layer
            if pStackup.Tr[hi_tc_layer] < pStackup.Tr[lo_tc_layer]
                hi_tc_layer, lo_tc_layer = lo_tc_layer, hi_tc_layer
            end
            # layer to left exists and layer to right exists (i.e. neither interface is vacuum)
            # roughly approximate solution to KL boundary conditions
            sigma_l = pStackup.Nr[left_layer] * pStackup.Dr[left_layer]
            sigma_r = pStackup.Nr[right_layer] * pStackup.Dr[right_layer]
            gamma = pStackup.gamma[left_layer]# * sigma_l
            # heuristic for estimating value of delta at the interface based on
            # the bulk value of delta on either side as well as the transparency
            # of the interface.
            a = 1 - 1 / (2 + gamma)
            a = (1 + gamma) / (2 + gamma)
            delta_intf[:, interface] .=
                a * delta_bulk[hi_tc_layer] + (1 - a) * delta_bulk[lo_tc_layer]
            # estimate Theta
            for ne = 1:pSolver.N_energy
                theta_l_bulk = theta_approx(delta_bulk[left_layer], omega_n[ne])
                theta_r_bulk = theta_approx(delta_bulk[right_layer], omega_n[ne])
                theta_intf[1, interface, ne] =
                    (
                        theta_l_bulk*sigma_l +
                        theta_r_bulk*sigma_r +
                        gamma * sigma_l * sigma_r * theta_l_bulk
                    ) / (sigma_l + sigma_r + gamma * sigma_l * sigma_r)
                theta_intf[2, interface, ne] =
                    theta_r_bulk +
                    (theta_l_bulk*sigma_l - theta_r_bulk*sigma_l) /
                    (sigma_l + sigma_r + gamma * sigma_l * sigma_r)
            end
        end
    end
    phase = 0
    j =
        pStackup.Dr[1] * pStackup.Nr[1] * q * delta_bulk[1] / (4 * t) *
        tanh(delta_bulk[1] / (2 * t))
    for layer = 1:pStackup.num_layer
        # interpolate theta
        for ne = 1:pSolver.N_energy
            theta[:, ne, layer] = _quad_interpolate(
                max(theta_intf[2, layer, ne], 0),
                max(theta_approx(delta_bulk[layer], omega_n[ne]), 0),
                max(theta_intf[1, layer+1, ne], 0),
                isinf(pStackup.l[layer]) & (layer == 1) ? -x_n : x_n,
            )
        end
        # interpolate delta 
        if !pStackup.is_N[layer]
            delta[:, layer] = _quad_interpolate(
                max(delta_intf[2, layer], 0),
                max(delta_bulk[layer], 0),
                max(delta_intf[1, layer+1], 0),
                isinf(pStackup.l[layer]) & (layer == 1) ? -x_n : x_n,
            )
        end
        # assume phi = chi and dchi = q.
        if delta_bulk[layer] == 0
            q_layer = 0
        else
            q_layer =
                j / (
                    pStackup.Dr[layer] * pStackup.Nr[layer] * delta_bulk[layer] / (4 * t) *
                    tanh(delta_bulk[layer] / (2 * t))
                )
        end
        if isinf(pStackup.l[layer])
            phi[:, layer] = phase * ones(pSolver.N_grid)
        else
            phi[:, layer] = phase .+ (x_n .+ 1) * (pStackup.l[layer] / 2) * q_layer
            phase += pStackup.l[layer] * q_layer
        end
        for ne = 1:pSolver.N_energy
            chi[:, ne, layer] = phi[:, layer]
        end
    end
    chi[:, :, :] .-= chi[end, 1, end]
    phi[:, :] .-= phi[end, end]
    return generate_uhat(delta, phi, theta, chi, pSolver, pStackup)
end

"""
    function generate_thetainit(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{ComplexF64}

Generates initial guess for complex-valued ``\\Theta`` in quasiparticle energy
formulation of Usadel equations. Assumes a spatially invariant and energy
invariant initial distribution of ``\\Theta = \\frac{\\pi}{4}``.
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
    function theta_jacobian(
        uhat::Vector{<:Number},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{<:Number,Int}

Generates sparsified Jacobian for a single energy, based on largest values of
finite-difference Jacobian. `pSolver.pJFNK.Jf_threshold` is used to determine
"largness" of Jacobian values, and `pSolver.pJFNK.Jf_fd` is used to determine
the step size used for the finite-difference Jacobian.
"""
function theta_jacobian(
    uhat::Vector{<:Number},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{<:Number,Int}
    N = pStackup.num_layer * pSolver.N_grid
    return sparse(1.0I, N, N)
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
    function jf_approx_diffusion!(
        Jf::SparseMatrixCSC{Float64, Int},
        uhat::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{Float64,Int}

Approximate sparse Jacobian for Usadel equations
Excludes self-consistency equation and any quantities that operate
on ``\\Delta`` or ``\\varphi`` in order to keep ``J_F`` sparse.
"""
function jf_approx(
    uhat::Array{Float64},
    q::Float64,
    t::Float64,
    mult_bandlimit::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{Float64,Int}
    N = size_u(pSolver, pStackup)
    Jf = spzeros(N, N)
    jf_approx_diffusion!(Jf, uhat, q, t, mult_bandlimit, pSolver, pStackup)
    jf_approx_boundary_conditions!(Jf, uhat, q, t, mult_bandlimit, pSolver, pStackup)
    return Jf
end

"""
    function jf_approx_diffusion!(
        Jf::SparseMatrixCSC{Float64, Int},
        uhat::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{Float64,Int}

Estimate jacobian for diffusion equation
"""
function jf_approx_diffusion!(
    Jf::SparseMatrixCSC{Float64,Int},
    uhat::Array{Float64},
    q::Float64,
    t::Float64,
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
    temp_theta = zeros(pSolver.N_grid)
    temp_dtheta = zeros(pSolver.N_grid)
    temp_chi = zeros(pSolver.N_grid)
    temp_dchi = zeros(pSolver.N_grid)
    temp_d2chi = zeros(pSolver.N_grid)
    temp_f = zeros(pSolver.N_grid)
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
            end
            # first diffusion equation, Theta dependence
            for nx = 1:(pSolver.N_grid)
                qx = pStackup.jdir == :normal ? temp_dchi[nx] : q
                re_mag =
                    pStackup.jdir == :normal ? cos(uhat[s_phi_layer[nx]] - temp_chi[nx]) : 1
                temp_f[nx] =
                    -2 * omega_n * cos(temp_theta[nx]) -
                    pStackup.Dr[layer] * qx^2 * cos(2 * temp_theta[nx]) -
                    2 * uhat[s_delta_layer[nx]] * re_mag * sin(temp_theta[nx])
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
                Jf[s_theta_layer, s_chi_layer] =
                    -pStackup.Dr[layer] * pSolver.S1 * mult(temp_f, mult_bandlimit, 1) * D1
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        2 *
                        uhat[s_delta_layer[nx]] *
                        sin(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                        cos(temp_theta[nx])
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                Jf[s_theta_layer, s_chi_layer] +=
                    pSolver.S1S0 * mult(temp_f, mult_bandlimit, 0)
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
                    temp_f[nx] +=
                        2 *
                        uhat[s_delta_layer[nx]] *
                        sin(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                        cos(temp_theta[nx])
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                Jf[s_chi_layer, s_theta_layer] =
                    pSolver.S1S0 * mult(temp_f, mult_bandlimit, 0)
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        pStackup.Dr[layer] * sin(2 * temp_theta[nx]) * temp_dchi[nx]
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                Jf[s_chi_layer, s_theta_layer] +=
                    pSolver.S1 * mult(temp_f, mult_bandlimit, 1) * D1
                # second diffusion equation, Chi dependence
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        -2 *
                        uhat[s_delta_layer[nx]] *
                        cos(uhat[s_phi_layer[nx]] - temp_chi[nx]) *
                        sin(temp_theta[nx])
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                Jf[s_chi_layer, s_chi_layer] =
                    pSolver.S1S0 * mult(temp_f, mult_bandlimit, 0)
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] =
                        pStackup.Dr[layer] * sin(2 * temp_theta[nx]) * temp_dtheta[nx]
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                Jf[s_chi_layer, s_chi_layer] +=
                    pSolver.S1 * mult(temp_f, mult_bandlimit, 1) * D1
                for nx = 1:(pSolver.N_grid)
                    temp_f[nx] = pStackup.Dr[layer] * sin(temp_theta[nx])^2
                end
                chebyshev_coeffs!(temp_f, pSolver.dct_g2c)
                Jf[s_chi_layer, s_chi_layer] += mult(temp_f, mult_bandlimit, 2) * D2
                # condition
                Jf[s_chi_layer, s_chi_layer] *= omega_n
                Jf[s_chi_layer, s_theta_layer] *= omega_n
            end
        end
    end
    return nothing
end

"""
    function jf_approx_boundary_conditions!(
        Jf::SparseMatrixCSC{Float64, Int},
        uhat::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{Float64,Int}

Estimate jacobian for boundary conditions
"""
function jf_approx_boundary_conditions!(
    Jf::SparseMatrixCSC{Float64,Int},
    uhat::Array{Float64},
    q::Float64,
    t::Float64,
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
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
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
            if (layer == 1) & (!isinf(pStackup.l[layer]))
                Jf[s_theta_layer[pSolver.bc_idx[1]], s_theta_layer] = pSolver.neumann[1]
                if pStackup.jdir == :normal
                    Jf[s_chi_layer[pSolver.bc_idx[1]], s_chi_layer] =
                        (2 / pStackup.l[layer]) * pSolver.neumann[1]
                end
            end
            if (layer == pStackup.num_layer) & (!isinf(pStackup.l[layer]))
                Jf[
                    s_theta_layer[pSolver.bc_idx[pStackup.num_layer == 1 ? 2 : 1]],
                    s_theta_layer,
                ] = pSolver.neumann[2]
                if pStackup.jdir == :normal
                    Jf[
                        s_chi_layer[pSolver.bc_idx[pStackup.num_layer == 1 ? 2 : 1]],
                        s_chi_layer,
                    ] = pSolver.dirichlet[2]
                end
            end
            if pStackup.num_layer > 1
                theta_left, dtheta_left, chi_left, dchi_left = get_boundary_variables(
                    uhat,
                    s_theta_energy,
                    pStackup.jdir == :normal ? s_chi_energy : s_theta_energy,
                    layer,
                    :left,
                    qtilde,
                    pSolver,
                    pStackup,
                )
                theta_right, dtheta_right, chi_right, dchi_right = get_boundary_variables(
                    uhat,
                    s_theta_energy,
                    pStackup.jdir == :normal ? s_chi_energy : s_theta_energy,
                    layer,
                    :right,
                    qtilde,
                    pSolver,
                    pStackup,
                )
                sigma = zeros(2)
                sigma[1] = pStackup.Nr[layer] * pStackup.Dr[layer]
                if layer + 1 <= pStackup.num_layer
                    sigma[2] = pStackup.Nr[layer+1] * pStackup.Dr[layer+1]
                end
                if layer < pStackup.num_layer
                    s_theta_layer_right =
                        s_theta_energy[slice_greens_func_layer(pSolver, layer + 1)]
                    # enforce current continuity on right interface
                    Jf[s_theta_layer[pSolver.bc_idx[2]], s_theta_layer] =
                        -sigma[1]*(
                            sin(chi_right[1]) *
                            cos(2 * theta_right[1]) *
                            dchi_right[1] *
                            pSolver.dirichlet[2] +
                            sin(chi_right[1]) *
                            (2 / pStackup.l[layer]) *
                            pSolver.neumann[2]
                        )
                    Jf[s_theta_layer[pSolver.bc_idx[2]], s_theta_layer_right] =
                        sigma[2]*(
                            sin(chi_right[2]) *
                            cos(2 * theta_right[2]) *
                            dchi_right[2] *
                            pSolver.dirichlet[1] +
                            sin(chi_right[2]) *
                            (2 / pStackup.l[layer+1]) *
                            pSolver.neumann[1]
                        )
                    if pStackup.jdir == :normal
                        s_chi_layer_right =
                            s_chi_energy[slice_greens_func_layer(pSolver, layer + 1)]
                        Jf[s_theta_layer[pSolver.bc_idx[2]], s_chi_layer] =
                            -(
                                sigma[1]/2
                            )*(
                                (
                                    2*sin(chi_right[1])*dtheta_right[1] +
                                    cos(chi_right[1]) *
                                    sin(2 * theta_right[1]) *
                                    dchi_right[1]
                                ) * pSolver.dirichlet[2] +
                                sin(chi_right[1]) *
                                sin(2*theta_right[1]) *
                                (2 / pStackup.l[layer]) *
                                pSolver.neumann[2]
                            )
                        Jf[s_theta_layer[pSolver.bc_idx[2]], s_chi_layer_right] =
                            (
                                sigma[2]/2
                            )*(
                                (
                                    2*sin(chi_right[2])*dtheta_right[2] +
                                    cos(chi_right[2]) *
                                    sin(2 * theta_right[2]) *
                                    dchi_right[2]
                                ) * pSolver.dirichlet[1] +
                                sin(chi_right[2]) *
                                sin(2*theta_right[2]) *
                                (2 / pStackup.l[layer+1]) *
                                pSolver.neumann[1]
                            )
                        # second equation (imaginary part)
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_theta_layer] =
                            sigma[1]*(
                                cos(chi_right[1]) *
                                cos(2 * theta_right[1]) *
                                dchi_right[1] *
                                pSolver.dirichlet[2] +
                                sin(chi_right[1]) *
                                (2 / pStackup.l[layer]) *
                                pSolver.neumann[2]
                            )
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_theta_layer_right] =
                            -sigma[2]*(
                                cos(chi_right[2]) *
                                cos(2 * theta_right[2]) *
                                dchi_right[2] *
                                pSolver.dirichlet[1] +
                                sin(chi_right[2]) *
                                (2 / pStackup.l[layer+1]) *
                                pSolver.neumann[1]
                            )
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_chi_layer] =
                            (
                                sigma[1]/2
                            )*(
                                (
                                    2*cos(chi_right[1])*dtheta_right[1] -
                                    sin(chi_right[1]) *
                                    sin(2 * theta_right[1]) *
                                    dchi_right[1]
                                ) * pSolver.dirichlet[2] +
                                cos(chi_right[1]) *
                                sin(2*theta_right[1]) *
                                (2 / pStackup.l[layer]) *
                                pSolver.neumann[2]
                            )
                        Jf[s_chi_layer[pSolver.bc_idx[2]], s_chi_layer_right] =
                            -(
                                sigma[2]/2
                            )*(
                                (
                                    2*cos(chi_right[2])*dtheta_right[2] -
                                    sin(chi_right[2]) *
                                    sin(2 * theta_right[2]) *
                                    dchi_right[2]
                                ) * pSolver.dirichlet[1] +
                                cos(chi_right[2]) *
                                sin(2*theta_right[2]) *
                                (2 / pStackup.l[layer+1]) *
                                pSolver.neumann[1]
                            )
                    end
                end
                if layer > 1
                    gamma =
                        pStackup.Nr[layer-1] *
                        pStackup.Dr[layer-1] *
                        pStackup.gamma[layer-1] / 2
                    s_theta_layer_left =
                        s_theta_energy[slice_greens_func_layer(pSolver, layer - 1)]
                    # enforce transparency on left interface
                    Jf[
                        s_theta_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 : 1]],
                        s_theta_layer_left,
                    ] =
                        2 * gamma * (2 / pStackup.l[layer-1]) * pSolver.neumann[2] +
                        (
                            cos(dchi_left[2] - dchi_left[1]) *
                            sin(theta_left[2]) *
                            sin(theta_left[1]) + cos(theta_left[2]) * cos(theta_left[1])
                        ) * pSolver.dirichlet[2]
                    Jf[
                        s_theta_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 : 1]],
                        s_theta_layer,
                    ] =
                        -(
                            cos(dchi_left[2] - dchi_left[1]) *
                            cos(theta_left[2]) *
                            cos(theta_left[1]) + sin(theta_left[2]) * sin(theta_left[1])
                        ) * pSolver.dirichlet[1]
                    if pStackup.jdir == :normal
                        s_chi_layer_left =
                            s_chi_energy[slice_greens_func_layer(pSolver, layer - 1)]
                        Jf[
                            s_theta_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 :
                                                         1]],
                            s_chi_layer_left,
                        ] =
                            -sin(dchi_left[2] - dchi_left[1]) *
                            sin(theta_left[2]) *
                            cos(theta_left[1]) *
                            pSolver.dirichlet[2]
                        Jf[
                            s_theta_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 :
                                                         1]],
                            s_chi_layer,
                        ] =
                            sin(dchi_left[2] - dchi_left[1]) *
                            sin(theta_left[2]) *
                            cos(theta_left[1]) *
                            pSolver.dirichlet[1]
                        # second equation (imaginary part)
                        Jf[
                            s_chi_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 : 1]],
                            s_theta_layer_left,
                        ] =
                            2 *
                            gamma *
                            cos(theta_left[1]) *
                            dchi_left[1] *
                            pSolver.dirichlet[2]
                        Jf[
                            s_chi_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 : 1]],
                            s_theta_layer,
                        ] =
                            -sin(chi_left[2] - chi_left[1]) *
                            cos(theta_left[2]) *
                            pSolver.dirichlet[1]
                        Jf[
                            s_chi_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 : 1]],
                            s_chi_layer_left,
                        ] =
                            2 *
                            gamma *
                            (2 / pStackup.l[layer-1]) *
                            sin(theta_left[1]) *
                            pSolver.neumann[2] +
                            cos(dchi_left[2] - dchi_left[1]) *
                            sin(theta_left[2]) *
                            pSolver.dirichlet[2]
                        Jf[
                            s_chi_layer[pSolver.bc_idx[layer==pStackup.num_layer ? 2 : 1]],
                            s_chi_layer,
                        ] =
                            -cos(dchi_left[2] - dchi_left[1]) *
                            sin(theta_left[2]) *
                            pSolver.dirichlet[1]
                    end
                end
            end
        end
    end
    return nothing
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
    sin2_theta = Array{Float64}(undef, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    theta_layer = Array{Float64}(undef, pSolver.N_grid)
    total = Array{Float64}(undef, pSolver.N_grid, pStackup.num_layer)
    s_theta = slice_theta(pSolver, pStackup)
    for ne = 1:pSolver.N_energy
        omega_n = t * pi * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        for layer = 1:pStackup.num_layer
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            theta_layer = uhat[s_theta_layer]
            chebyshev_values!(theta_layer, pSolver.dct_c2g)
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
