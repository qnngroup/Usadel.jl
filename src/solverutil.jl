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
    delta =
        split_order_param(Float64.(uhat[slice_delta(pSolver, pStackup)]), pSolver, pStackup)
    theta = split_greens_func(uhat[slice_theta(pSolver, pStackup)], pSolver, pStackup)
    if pStackup.jdir == :normal
        phi = split_order_param(
            Float64.(uhat[slice_phi(pSolver, pStackup)]),
            pSolver,
            pStackup,
        )
        chi = split_greens_func(uhat[slice_chi(pSolver, pStackup)], pSolver, pStackup)
    else
        phi = zeros(pSolver.N_grid, pStackup.num_layer)
        chi = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    end
    return delta, phi, theta, chi
end

"""
    function generate_uhat(
        delta::Array{<:Number},
        phi::Array{<:Number},
        theta::Array{<:Number},
        chi::Array{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{<:Number}

Helper function for [generate\\_uinit](@ref).
Uses arrays of ``\\Delta(x_n)``, ``\\varphi(x_n)``, ``\\Theta(x_n)``, and
``\\chi(x_n)`` to construct an unknown vector ``\\hat{u}``.
"""
function generate_uhat(
    delta::Array{<:Number},
    phi::Array{<:Number},
    theta::Array{<:Number},
    chi::Array{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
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
polynomial that takes on the values left (``x=-1``) and right (``x=1``) and extremum.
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
for bulk values of ``\\Delta`` and ``\\Theta`` at the center of each layer.
Interfacial values are fit using a heuristic.

For now, just initializes ``\\varphi = \\chi``.  Assumes
``\\partial_z\\varphi = q`` at the left-most interface, and initializes
``\\varphi`` and ``\\chi`` according to current conservation based on
the initialized pair density ``\\sin^2\\Theta``.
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
    theta_approx(delta, omega) = asin(delta / sqrt(delta^2 + omega^2))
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
            g_i = i == 0 ? 1 : 1 / (2 + pStackup.gamma[layer+(i == -1 ? -1 : 0)])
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
                        theta_l_bulk * sigma_l +
                        theta_r_bulk * sigma_r +
                        gamma * sigma_l * sigma_r * theta_l_bulk
                    ) / (sigma_l + sigma_r + gamma * sigma_l * sigma_r)
                theta_intf[2, interface, ne] =
                    theta_r_bulk +
                    (theta_l_bulk * sigma_l - theta_r_bulk * sigma_l) /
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
    function generate_uinit_realaxis(
        uhat_matsubara::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{ComplexF64}

Generates initial guess for complex-valued ``\\Theta`` in quasiparticle energy
formulation of Usadel equations. Requires a self-consistent solution for ``\\Delta``
computed on imaginary frequency axis (see [solve\\_usadel\\_matsubara](@ref)).
``\\Delta`` is supplied by passing the solution vector `uhat_matsubara` computed with the
Matsubara solver.
"""
function generate_uinit_realaxis(
    uhat_matsubara::Vector{Float64},
    pSolver::SolverParameters,
    pSolverMatsubara::SolverParameters,
    pStackup::StackupParameters,
)::Vector{ComplexF64}
    delta = zeros(pSolver.N_grid, pStackup.num_layer)
    phi = zeros(pSolver.N_grid, pStackup.num_layer)
    theta = zeros(ComplexF64, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    chi = zeros(ComplexF64, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    chi_temp = Array{Float64}(undef, pSolver.N_grid)
    # theta[nx] = atan(1im * delta[nx], omega)
    # determine theta
    s_delta = slice_delta(pSolver, pStackup)
    if pStackup.jdir == :normal
        s_chi = slice_chi(pSolver, pStackup)
        s_phi = slice_phi(pSolver, pStackup)
        # just take chi at the final matsubara freq
        s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, 1)]
    end
    for layer = 1:pStackup.num_layer
        s_delta_layer = s_delta[slice_order_param_layer(pSolver, pStackup, layer)]
        if pStackup.jdir == :normal
            s_phi_layer = s_phi[slice_order_param_layer(pSolver, pStackup, layer)]
            s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
        end
        for ne = 1:pSolver.N_energy
            theta[:, ne, layer] .= (1 + 1im) / (1 + abs(pSolver.energies[ne]))
            #if pStackup.is_N[layer]
            #    theta[:, ne, layer] .= 1 / (1 + pSolver.energies[ne])#atan(1e-6im / pSolver.energies[ne])
            #else
            #    for nx=1:pSolver.N_grid
            #        if abs(pSolver.energies[ne]) < uhat_matsubara[s_delta_layer[nx]]
            #            theta[nx, ne, layer] =
            #                pi/2 + 1im * atanh(pSolver.energies[ne] / uhat_matsubara[s_delta_layer[nx]])
            #        else
            #            theta[nx, ne, layer] =
            #                1im * atanh(uhat_matsubara[s_delta_layer[nx]] / pSolver.energies[ne])
            #        end
            #    end
            #end
            if pStackup.jdir == :normal
                chi_temp = uhat_matsubara[s_chi_layer]
                chebyshev_values!(chi_temp, pSolverMatsubara.dct_c2g)
                chi[:, ne, layer] .= chi_temp
            end
        end
        delta[:, layer] = uhat_matsubara[s_delta_layer]
        if pStackup.jdir == :normal
            phi[:, layer] = uhat_matsubara[s_phi_layer]
        end
    end
    return generate_uhat(delta, phi, theta, chi, pSolver, pStackup)
end

"""
    function _calculate_spectral_current(
        uhat::Array{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{Float64}, Array{Float64}}

Calculates spatially-varying frequency-dependent
spectral current as well as total
(frequency-integrated) current. Takes as arguments
a solution vector ``\\hat{u}`` at a given reduced
temperature ``t`` and gauge-invariant momentum ``q``.

See also [calculate\\_current\\_inplane](@ref) and
[calculate\\_current\\_normal](@ref).
"""
function _calculate_spectral_current(
    uhat::Array{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{Float64},Array{Float64}}
    j_energy = Array{Float64}(undef, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    j_sum = zeros(pSolver.N_grid, pStackup.num_layer)
    theta = Array{Float64}(undef, pSolver.N_grid)
    s_theta = slice_theta(pSolver, pStackup)
    if pStackup.jdir == :normal
        dchi = Array{Float64}(undef, pSolver.N_grid)
        s_chi = slice_chi(pSolver, pStackup)
    end
    for ne = 1:pSolver.N_energy
        s_theta_energy = s_theta[slice_greens_func_energy(pSolver, pStackup, ne)]
        if pStackup.jdir == :normal
            s_chi_energy = s_chi[slice_greens_func_energy(pSolver, pStackup, ne)]
        end
        for layer = 1:pStackup.num_layer
            DrNr = pStackup.Dr[layer] * pStackup.Nr[layer]
            s_theta_layer = s_theta_energy[slice_greens_func_layer(pSolver, layer)]
            theta = uhat[s_theta_layer]
            chebyshev_values!(theta, pSolver.dct_c2g)
            if pStackup.jdir == :normal
                s_chi_layer = s_chi_energy[slice_greens_func_layer(pSolver, layer)]
                dchi = uhat[s_chi_layer]
                if isinf(pStackup.l[layer])
                    D = (layer == 1 ? -1 : 1) * pSolver.D1rc
                else
                    D = (2 / pStackup.l[layer]) * pSolver.D1
                end
                dchi = pSolver.luS0 \ (D * dchi)
                chebyshev_values!(dchi, pSolver.dct_c2g)
            end
            for nx = 1:pSolver.N_grid
                qx = pStackup.jdir == :normal ? dchi[nx] : q
                j_energy[nx, ne, layer] = DrNr * qx * sin(theta[nx]) .^ 2
            end
        end
    end
    # compute sum
    for layer = 1:pStackup.num_layer
        if pSolver.sum_type == :sparseir
            for nx = 1:pSolver.N_grid
                j_sum[nx, layer] += real(
                    SparseIR.fit(pSolver.matsubara_sampling, j_energy[nx, :, layer])' *
                    pSolver.matsubara_weights,
                )
            end
        else
            for ne = 1:pSolver.N_energy
                j_sum[:, layer] += pSolver.matsubara_weights[ne] * j_energy[:, ne, layer]
            end
        end
    end
    # scale to get in correct units
    k = 4 * pi * t
    return j_sum * k, j_energy * k
end

"""
    function calculate_current_inplane(
        uhat::Array{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Float64

Calculates current density parallel to interface
(in units of ``j_0``, where ``j_0`` is the depairing
current density at ``T = 0`` of the highest-``T_c`` layer).
Takes in solution vector ``\\hat{u}`` at a given reduced
temperature ``t`` and gauge-invariant momentum ``q``.
"""
function calculate_current_inplane(
    uhat::Array{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Float64
    # scale by zero-temperature depairing current
    # see:
    #   Clem, Kogan (PRB 2012)
    #   Kupriyanov, Lukichev (LowTempPhys 1980)
    #   Maki (ProgTheorPhys 1963,1964)
    j0 = (1.765^1.5) * 1.491
    j_sum, _ = _calculate_spectral_current(uhat, t, q, pSolver, pStackup)
    for layer = 1:(pStackup.num_layer-1)
        # divide current at interfaces by 2 so we average contribution of the two overlapping gridpoints
        j_sum[end, layer] /= 2
        j_sum[1, layer+1] /= 2
    end
    current = 0
    for layer = 1:pStackup.num_layer
        j = j_sum[:, layer]
        if pSolver.use_spectral
            # perform integration by transforming to coefficient space and using
            # analytic expression for integral of Chebyshev basis polynomials
            chebyshev_coeffs!(j, pSolver.dct_g2c)
            current += (pSolver.x_int_Tn' * j) * (pStackup.l[layer] / 2)
        else
            current += trapz(range(-1, 1, pSolver.N_grid), j) * (pStackup.l[layer] / 2)
        end
    end
    # convert back to a current density in units of j0
    return current / (pStackup.l_tot * j0)
end

"""
    function calculate_current_normal(
        uhat::Array{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Float64

Calculates current density flowing normal to interface at
the leftmost interface. Takes as arguments a solution
vector ``\\hat{u}`` at a given reduced temperature ``t``
and gauge-invariant momentum ``q``.
"""
function calculate_current_normal(
    uhat::Array{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Float64
    # scale by zero-temperature depairing current
    # see:
    #   Clem, Kogan (PRB 2012)
    #   Kupriyanov, Lukichev (LowTempPhys 1980)
    #   Maki (ProgTheorPhys 1963,1964)
    j0 = (1.765^1.5) * 1.491
    j_sum, _ = _calculate_spectral_current(uhat, t, q, pSolver, pStackup)
    return j_sum[1, 1] / j0
end

"""
    function calculate_current(
        uhat::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Calculates out-of-plane current for several solution
vectors ``\\hat{u}`` at reduced temperatures given by
`tlist` and gauge-invariant momenta given by `qlist`.

See also [calculate\\_current\\_inplane](@ref) and
[calculate\\_current\\_normal](@ref).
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
            if pStackup.jdir == :normal
                current[qi, ti] =
                    calculate_current_normal(uhat[:, ti, qi], t, q, pSolver, pStackup)
            else
                current[qi, ti] =
                    calculate_current_inplane(uhat[:, ti, qi], t, q, pSolver, pStackup)
            end
        end
    end
    return current
end
