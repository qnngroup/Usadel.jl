# functions for actually solving the bilayer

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

Generates values of 2nd-order interpolating polynomial that
takes on the values left (-width) and right (width) and extremum.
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
    function solve_usadel_matsubara(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_q_steps::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool,
    )::Tuple{Array{Float64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}

Solve Matsubara formulation of Usadel equations self-consistently, given a list
of reduced temperatures `tlist` and gauge-invariant momenta `qlist`. Uses
adaptive `q`-stepping if convergence for a particular value of `q` in `qlist`
fails to converge. `max_q_steps` sets the maximum number of adaptive steps
for each value of `q` in `qlist`.

If `progress_bar` is `true`, then displays a progress bar.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pStackup`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`), and whether
or not the solver converged. Also returns, for each `ti`, `qi` pair: the number
of adaptive `q` steps taken, the number of GCR iterations for each Newton
iteration, and the relative error in `uhat` for each Newton iteration.
"""
function solve_usadel_matsubara(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_q_steps::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool,
)::Tuple{Array{Float64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist);
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    q_steps = Array{Int}(undef, length(tlist), length(qlist))
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(qlist))
    newton_err = Array{Array{Float64}}(undef, length(tlist), length(qlist))
    converged_list = Array{Bool}(undef, length(tlist))
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, Tinv_theta, current_peak, converged
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            Jf_theta = theta_jacobian(uinit, t, qlist[1], pSolver, pStackup)
            Jf_usadel = usadel_jacobian(Jf_theta, pSolver, pStackup)
            Tinv_usadel = lu(Jf_usadel)
            Tinv_theta = lu(
                Jf_usadel[slice_theta(pSolver, pStackup), slice_theta(pSolver, pStackup)],
            )
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
            Tinv_theta = lu(sparse(1.0I, 2, 2))
        end
        for (qi, q) in enumerate(qlist)
            u_guess = (qi == 1) ? uinit : u[:, ti, qi-1]
            converged = false
            if qi > 1
                dq = qlist[qi] - qlist[qi-1]
            else
                if length(qlist) > 1
                    dq = qlist[2] - qlist[1]
                else
                    dq = 0
                end
            end
            q_solve = q
            q_steps[ti, qi] = 0
            prev_converged = 0
            while (q_steps[ti, qi] < max_q_steps)
                converged, gcr_iter[ti, qi], newton_err[ti, qi], u[:, ti, qi] = newton(
                    (uguess) -> f_usadel(uguess, q_solve, t, pSolver, pStackup),
                    Tinv_usadel,
                    u_guess,
                    pSolver.pJFNK,
                )
                q_steps[ti, qi] += 1
                if converged
                    u_guess = u[:, ti, qi]
                    if q_solve == q
                        break
                    end
                    if prev_converged > 1
                        q_solve = min(q, q_solve + dq)
                        dq = min(qlist[2] - qlist[1], 2dq)
                    else
                        q_solve = min(q, q_solve + dq / 2)
                    end
                    prev_converged += 1
                else
                    prev_converged = 0
                    if qi == 1
                        # can't resolve by q-stepping
                        break
                    end
                    dq /= 2
                    q_solve = max(qlist[qi-1], q_solve - dq)
                end
            end
            # get current
            current = abs(
                calculate_current(u[:, ti, qi], q, t, pSolver, pStackup) / (1 - t^2)^1.5,
            )
            next!(
                progress;
                showvalues = [
                    (:t, t),
                    (:q, q),
                    (:q_steps, q_steps[ti, qi]),
                    (:gcr_iter, gcr_iter[ti, qi]),
                    (:newton_err, round.(newton_err[ti, qi], sigdigits = 3)),
                ],
            )
            if (!converged) || (current < current_peak / 1e3)
                if (!converged)
                    error_msg = "did not converge for t = $(t), q = $(q)"
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi])"
                    error_msg *= "newton err = $(newton_err[ti, qi])"
                    error(error_msg)
                end
                # finish progress bar so it finishes at 100%
                for i = (qi+1):length(qlist)
                    next!(progress)
                end
                break
            end
            if current > current_peak
                current_peak = current
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), q_steps, gcr_iter, newton_err
end

"""
    function solve_theta_realaxis(
        delta::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool,
    )::Tuple{Array{ComplexF64},Bool,Array{Array{Int}},Array{Array{Float64}}}

Solve Usadel equations in terms of quasiparticle energies specified by
`pSolver.energies`, over a list of reduced temperatures `tlist` and
gauge-invariant momenta `qlist`. Requires a solution ``\\Delta(x)`` that
gives the spatial dependence of the superconducting gap. This can be determined
with [`solve_usadel_matsubara`](@ref).

If `progress_bar` is `true`, then displays a progress bar.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pStackup`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`), as well as
whether or not the solver converged. Also returns, for each `ti`, `qi` pair:
the number of GCR iterations for each Newton iteration and the relative error
in `uhat` for each Newton iteration.
"""
function solve_theta_realaxis(
    delta::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool,
)::Tuple{Array{ComplexF64},Bool,Array{Array{Int}},Array{Array{Float64}}}
    # preallocate solution
    size_theta = pStackup.num_layer * pSolver.N_energy * pSolver.N_grid
    u = zeros(ComplexF64, size_theta, length(tlist), length(qlist))
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist) * length(pSolver.energies);
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    gcr_iter =
        Array{Array{Int}}(undef, length(tlist), length(qlist), length(pSolver.energies))
    newton_err =
        Array{Array{Float64}}(undef, length(tlist), length(qlist), length(pSolver.energies))
    # for ti = 1:length(tlist)
    converged_list = Array{Bool}(undef, length(tlist))
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_theta, converged
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            # Use BCS result to generate a preconditioner
            theta_init = generate_thetainit(pSolver, pStackup)
            uinit = [delta[:, ti, 1]; theta_init]
            Jf_theta = theta_jacobian(uinit, t, qlist[1], pSolver, pStackup)
            Tinv_theta = lu(Jf_theta)
        else
            Tinv_theta = lu(sparse(1.0I, 2, 2))
        end
        theta_ne = Vector{ComplexF64}(undef, pStackup.num_layer * pSolver.N_grid)
        for (qi, q) in enumerate(qlist)
            converged = false
            delta_qi = split_delta(delta[:, ti, qi], pSolver, pStackup)
            for (ne, E) in Iterators.reverse(enumerate(pSolver.energies))
                converged, gcr_iter[ti, qi, ne], newton_err[ti, qi, ne], theta_ne = newton(
                    (uguess) ->
                        f_theta_complex(uguess, delta_qi, ne, q, t, pSolver, pStackup),
                    Tinv_theta,
                    theta_init[slice_theta_ne(pSolver, pStackup, ne)],
                    pSolver.pJFNK,
                )
                u[slice_theta_ne(pSolver, pStackup, ne), ti, qi] = theta_ne
                next!(
                    progress;
                    showvalues = [
                        (:t, t),
                        (:q, q),
                        (:gcr_iter, gcr_iter[ti, qi, ne]),
                        (:newton_err, round.(newton_err[ti, qi, ne], sigdigits = 3)),
                    ],
                )
                if (!converged)
                    error_msg = "did not converge for E = $(E), ne = $(ne), q = $(q), t = $(t)"
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi, ne])"
                    error_msg *= "newton err = $(newton_err[ti, qi, ne])"
                    error(error_msg)
                end
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), gcr_iter, newton_err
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
    # scale by zero-temperature depairing current
    current *= 4 * pi / (1.765^1.5) / 1.491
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
