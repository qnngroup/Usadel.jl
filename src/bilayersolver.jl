# functions for actually solving the bilayer

"""
    function theta_jacobian(
        uhat::Vector{<:Number},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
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
    pBilayer::BilayerParameters,
)::SparseMatrixCSC{<:Number,Int}
    if pSolver.complex_theta
        pOneEnergy = SolverParameters(
            pSolver.N_grid,
            pSolver.pJFNK,
            [maximum(abs.(pSolver.energies))],
            pSolver.use_spectral,
        )
        Jf_theta = Jacobian_FD(
            (uh_t) -> f_theta_complex(
                uh_t,
                split_deltahat(
                    real.(uhat[slice_delta(pSolver, pBilayer)]),
                    pSolver,
                    pBilayer,
                    false,
                ),
                1,
                q,
                t,
                pOneEnergy,
                pBilayer,
            ),
            uhat[slice_theta(pSolver, pBilayer)][slice_theta_ne(1, pSolver)],
            pSolver.pJFNK.Jf_fd,
        )
    else
        pOneEnergy =
            SolverParameters(pSolver.N_grid, 1, pSolver.pJFNK, pSolver.use_spectral)
        Jf_theta = Jacobian_FD(
            (uh_t) -> f_theta(
                uh_t,
                uhat[slice_delta(pSolver, pBilayer)],
                q,
                t,
                pOneEnergy,
                pBilayer,
            ),
            uhat[slice_theta(pSolver, pBilayer)][slice_theta_ne(1, pSolver)],
            pSolver.pJFNK.Jf_fd,
        )
    end
    Jf_theta_sparse =
        pSolver.pJFNK.Jf_threshold *
        sparse(eltype(uhat), I, 2 * pSolver.N_grid, 2 * pSolver.N_grid)
    for r = 1:2*pSolver.N_grid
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
        pBilayer::BilayerParameters,
    )::SparseMatrixCSC{<:Number,Int}

Generates sparsified Jacobian for Usadel equations based on single-energy
Theta Jacobian (`theta_jacobian`).
"""
function usadel_jacobian(
    theta_jacobian::SparseMatrixCSC{<:Number,Int},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::SparseMatrixCSC{<:Number,Int}
    N_unknown = size_u(pSolver, pBilayer)
    Jf_usadel = sparse(eltype(theta_jacobian), I, N_unknown, N_unknown)
    Jf_usadel[slice_theta(pSolver, pBilayer), slice_theta(pSolver, pBilayer)] = kron(
        sparse(eltype(theta_jacobian), I, pSolver.N_energy, pSolver.N_energy),
        theta_jacobian,
    )
    return Jf_usadel
end

"""
    function generate_uinit(
        t::Float64,
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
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
    pBilayer::BilayerParameters,
)::Vector{Float64}
    N_g = pSolver.N_grid
    N_eu = pSolver.N_energy_unit
    N_eq = pSolver.N_energy_quad
    vec_energy =
        e -> vec(
            ones(N_g) .*
            asin.(
                1 ./ (
                    1 .+
                    ((pi * t) .* (2 .* e .+ 1)) ./ (1.764 * tanh(1.74 * sqrt(1 / t - 1)))
                )
            )',
        )
    delta = 1.764 * tanh(1.74 * sqrt(1 / t - 1)) .* ones(N_g)
    if pSolver.use_energy_quadrature
        e_unit = pSolver.energies[1:pSolver.N_energy_unit]
        e_quad = pSolver.energies[1+pSolver.N_energy_unit:end]
        theta_quad = [vec_energy(e_unit); vec_energy(e_quad)]
        return generate_uhat!([theta_quad theta_quad], [delta delta], pSolver, pBilayer)
    else
        theta = vec_energy(0:N_eu-1)
        return generate_uhat!([theta theta], [delta delta], pSolver, pBilayer)
    end
end

"""
    function generate_thetainit(
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
    )::Vector{ComplexF64}

Generates initial guess for complex-valued ``\\Theta`` in quasiparticle energy
formulation of Usadel equations. Assumes a spatially invariant and energy
invariant initial distribution of ``\\Theta = \\frac{\\pi}{4}``.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function generate_thetainit(
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Vector{ComplexF64}
    size_theta = 2 * pSolver.N_energy * pSolver.N_grid
    theta_init = zeros(ComplexF64, size_theta)
    theta_init_slice = zeros(ComplexF64, pSolver.N_grid)
    for layer = 1:2
        for (ne, E) in enumerate(pSolver.energies)
            theta_init_slice = (pi / 4) .* ones(pSolver.N_grid) .+ 0.0im
            if (pSolver.use_spectral)
                chebyshev_coeffs!(theta_init_slice, pSolver.x_dct_plan_theta)
            end
            theta_init[slice_theta_ne(ne, pSolver, layer)] = theta_init_slice
        end
    end
    return theta_init
end

"""
    function solve_usadel_simultaneous(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_q_steps::Int,
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
        progress_bar::Bool,
    )::Tuple{Array{Float64},Array{Int},Array{Array{Int}},Array{Array{Float64}}}

Solve Matsubara formulation of Usadel equations self-consistently, given a list
of reduced temperatures `tlist` and gauge-invariant momenta `qlist`. Uses
adaptive `q`-stepping if convergence for a particular value of `q` in `qlist`
fails to converge. `max_q_steps` sets the maximum number of adaptive steps
for each value of `q` in `qlist`.

If `progress_bar` is `true`, then displays a progress bar.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pBilayer`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`). Also returns,
for each `ti`, `qi` pair: the number of adaptive `q` steps taken, the number of
GCR iterations for each Newton iteration, and the relative error in `uhat` for
each Newton iteration.
"""
function solve_usadel_simultaneous(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_q_steps::Int,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    progress_bar::Bool,
)::Tuple{Array{Float64},Array{Int},Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pBilayer), length(tlist), length(qlist))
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
    # Threads.@threads for ti = 1:length(tlist)
    # local uinit
    for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, Tinv_theta, current_peak
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, pSolver, pBilayer)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            Jf_theta = theta_jacobian(uinit, t, qlist[1], pSolver, pBilayer)
            Jf_usadel = usadel_jacobian(Jf_theta, pSolver, pBilayer)
            Tinv_usadel = lu(Jf_usadel)
            Tinv_theta = lu(
                Jf_usadel[slice_theta(pSolver, pBilayer), slice_theta(pSolver, pBilayer)],
            )
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
            Tinv_theta = lu(sparse(1.0I, 2, 2))
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                u_guess = uinit
                if (pSolver.use_energy_quadrature)
                    converged, _, _, u_guess[slice_theta(pSolver, pBilayer)] = newton(
                        (uguess) -> f_theta(
                            uguess,
                            u_guess[slice_delta(pSolver, pBilayer)],
                            q,
                            t,
                            pSolver,
                            pBilayer,
                        ),
                        Tinv_theta,
                        u_guess[slice_theta(pSolver, pBilayer)],
                        pSolver.pJFNK,
                    )
                    if (~converged)
                        break
                    end
                end
            else
                u_guess = u[:, ti, qi-1]
            end
            converged = false
            if length(qlist) > 1
                dq = qlist[2] - qlist[1]
            else
                dq = 0
            end
            q_solve = q
            q_steps[ti, qi] = 0
            prev_converged = 0
            while (q_steps[ti, qi] < max_q_steps)
                converged, gcr_iter[ti, qi], newton_err[ti, qi], u[:, ti, qi] = newton(
                    (uguess) -> f_usadel(uguess, q_solve, t, pSolver, pBilayer),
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
                calculate_current(u[:, ti, qi], q, t, pSolver, pBilayer) / (1 - t^2)^1.5,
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
                    println("did not converge for t = $(t), q = $(q)")
                    println("gcr iter = $(gcr_iter[ti, qi])")
                    println("newton err = $(newton_err[ti, qi])")
                end
                # finish progress bar so it finishes at 100%
                for i = qi+1:length(qlist)
                    next!(progress)
                end
                break
            end
            if current > current_peak
                current_peak = current
            end
        end
    end
    return u, q_steps, gcr_iter, newton_err
end

"""
    function solve_theta_quasiparticle_energies(
        deltahat::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
        progress_bar::Bool,
    )::Tuple{Array{ComplexF64},Array{Array{Int}},Array{Array{Float64}}}

Solve Usadel equations in terms of quasiparticle energies specified by
`pSolver.energies`, over a list of reduced temperatures `tlist` and
gauge-invariant momenta `qlist`. Requires a solution ``\\hat{\\Delta}(x)`` that
gives the spatial dependence of the superconducting gap. This can be determined
with [`solve_usadel_simultaneous`](@ref).

If `progress_bar` is `true`, then displays a progress bar.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pBilayer`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`). Also returns,
for each `ti`, `qi` pair: the number of GCR iterations for each Newton iteration
and the relative error in `uhat` for each Newton iteration.
"""
function solve_theta_quasiparticle_energies(
    deltahat::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    progress_bar::Bool,
)::Tuple{Array{ComplexF64},Array{Array{Int}},Array{Array{Float64}}}
    # preallocate solution
    size_theta = 2 * pSolver.N_energy * pSolver.N_grid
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
    # Threads.@threads for ti = 1:length(tlist)
    for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_theta
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            # Use BCS result to generate a preconditioner
            theta_init = generate_thetainit(pSolver, pBilayer)
            uinit = [deltahat[:, ti, 1]; theta_init]
            Jf_theta = theta_jacobian(uinit, t, qlist[1], pSolver, pBilayer)
            Tinv_theta = lu(Jf_theta)
        else
            Tinv_theta = lu(sparse(1.0I, 2, 2))
        end
        theta_ne = Vector{ComplexF64}(undef, 2 * pSolver.N_grid)
        for (qi, q) in enumerate(qlist)
            delta = split_deltahat(deltahat[:, ti, qi], pSolver, pBilayer, false)
            local converged
            theta_ne = u[slice_theta_ne(length(pSolver.energies), pSolver), ti, qi]
            for (ne, E) in Iterators.reverse(enumerate(pSolver.energies))
                converged, gcr_iter[ti, qi, ne], newton_err[ti, qi, ne], theta_ne = newton(
                    (uguess) ->
                        f_theta_complex(uguess, delta, ne, q, t, pSolver, pBilayer),
                    Tinv_theta,
                    theta_init[slice_theta_ne(ne, pSolver)],
                    pSolver.pJFNK,
                )
                u[slice_theta_ne(ne, pSolver), ti, qi] = theta_ne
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
                    println("did not converge for E = $(E), ne = $(ne), q = $(q), t = $(t)")
                    println("gcr iter = $(gcr_iter[ti, qi, ne])")
                    println("newton err = $(newton_err[ti, qi, ne])")
                end
            end
        end
    end
    return u, gcr_iter, newton_err
end

"""
    function calculate_current(
        uhat::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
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
    pBilayer::BilayerParameters,
)::Float64
    sin2_theta = zeros(pSolver.N_grid, pSolver.N_energy, 2)
    theta_i = zeros(pSolver.N_grid)
    total = zeros(pSolver.N_grid, 2)
    int = zeros(pSolver.N_energy)
    deriv = zeros(pSolver.N_energy)
    deriv_terms = zeros(Int(floor(pSolver.K_deriv / 2)) + 1)
    thetahat = uhat[slice_theta(pSolver, pBilayer)]
    for ne = 1:pSolver.N_energy
        for i = 1:2
            theta_i = thetahat[slice_theta_ne(ne, pSolver, i)]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_i, pSolver.x_dct_plan_theta)
            end
            l = i == 1 ? pBilayer.ls / pBilayer.l : pBilayer.ln / pBilayer.l
            DrNr = i == 1 ? 1 : pBilayer.Dr * pBilayer.Nr
            sin2_theta[:, ne, i] = sin.(theta_i) .^ 2 .* (l * DrNr)
        end
    end
    # compute sum
    if pSolver.use_energy_quadrature
        for i = 1:2
            for nx = 1:pSolver.N_grid
                # manual sum terms
                total[nx, i] = sum(sin2_theta[nx, 1:pSolver.N_energy_unit, i])
                # derivative terms
                xslice = sin2_theta[nx, pSolver.N_energy_unit+1:end, i]
                chebyshev_roots_coeffs!(xslice, pSolver.e_dct_plan)
                deriv_terms = pSolver.e_deriv_Tn' * xslice
                total[nx, i] -= deriv_terms[1] + (pSolver.K_deriv > 1 ? deriv_terms[2] : 0)
                for k = 3:length(deriv_terms)
                    if abs(deriv_terms[k]) > abs(deriv_terms[k-2])
                        break
                    end
                    total[nx, i] -= deriv_terms[k]
                end
                # integral term
                xslice =
                    sin2_theta[nx, pSolver.N_energy_unit+1:end, i] .* pSolver.scale_ChebyInt
                chebyshev_roots_coeffs!(xslice, pSolver.e_dct_plan)
                total[nx, i] += pSolver.e_int_Tn' * xslice
            end
        end
    else
        total = sum(sin2_theta, dims = 2)[:, 1, :]
    end
    # divide center point by 2 so we average contribution of the two overlapping gridpoints
    total[end, 1] /= 2
    total[1, 2] /= 2
    sum_sin2_theta = sum(total, dims = 2)[:, 1]
    if pSolver.use_spectral
        # perform integration by transforming to coefficient space and using
        # analytic expression for integral of Chebyshev basis polynomials
        j = q * t * (sum_sin2_theta)
        chebyshev_coeffs!(j, pSolver.x_dct_plan_delta)
        current = sum(pSolver.x_int_Tn .* j) / 2
    else
        current = q * t * trapz(range(0, 1, pSolver.N_grid), sum_sin2_theta)
    end
    # scale by zero-temperature depairing current
    current *= 4 * pi / (1.76^1.5) / 1.491
    return current
end

"""
    function calculate_current(
        uhat::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pBilayer::BilayerParameters,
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
    pBilayer::BilayerParameters,
)::Array{Float64}
    current = zeros(length(qlist), length(tlist))
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            current[qi, ti] = calculate_current(uhat[:, ti, qi], q, t, pSolver, pBilayer)
        end
    end
    return current
end
