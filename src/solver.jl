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
    progress_bar::Bool;
    allow_unconverged::Bool = false,
    suppress_warning::Bool = false,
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
    pStackupKL = StackupParameters(
        pStackup.layers,
        pStackup.gamma,
        1e9 * ones(size(pStackup.gamma)),
        pStackup.jdir,
    )
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, current_peak, converged
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, qlist[1], pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            Jf_usadel = jf_approx(
                uinit,
                0.5 * (qlist[end] + qlist[1]),
                t,
                pSolver.N_grid,
                pSolver,
                pStackup,
            )
            Tinv_usadel = lu(Jf_usadel)
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                _, _, _, uguess = newton(
                    (uh_t) -> f_usadel(uh_t, t, 0.0, pSolver, pStackupKL),
                    Tinv_usadel,
                    uinit,
                    pSolver.pJFNK,
                )
            else
                uguess = u[:, ti, qi-1]
            end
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
                    (uh_t) -> f_usadel(uh_t, t, q_solve, pSolver, pStackup),
                    Tinv_usadel,
                    uguess,
                    pSolver.pJFNK,
                )
                q_steps[ti, qi] += 1
                if converged
                    uguess = u[:, ti, qi]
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
            current = abs(calculate_current(u[:, ti, qi], q, t, pSolver, pStackup))
            next!(
                progress;
                showvalues = [
                    (:t, round(t, sigdigits = 3)),
                    (:q, round(q, sigdigits = 3)),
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
                    if allow_unconverged
                        if !suppress_warning
                            println(error_msg)
                        end
                        return u, reduce(&, converged_list), q_steps, gcr_iter, newton_err
                    else
                        error(error_msg)
                    end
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
        order_param::Vector{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool,
    )::Tuple{Array{ComplexF64},Bool,Array{Array{Int}},Array{Array{Float64}}}

Solve Usadel equations in terms of real energies normalized to the gap energy
specified by `pSolver.energies`, over a list of reduced temperatures `tlist` and
gauge-invariant momenta `qlist`. Requires a solution ``\\Delta(x)`` that
gives the spatial dependence of the superconducting gap for the same
`tlist` and `qlist`. This can be determined with [solve\\_usadel\\_matsubara](@ref).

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
    uhat_matsubara::Array{Float64},
    qtilde::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool,
)::Tuple{Array{ComplexF64},Bool,Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(
        ComplexF64,
        size_greens_func(pSolver, pStackup) * pStackup.num_layer,
        length(tlist),
        length(qlist),
    )
    N_order_param = Usadel.size_order_param(pSolver, pStackup) * pStackup.num_S
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist) * pSolver.N_energy;
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(qlist), pSolver.N_energy)
    newton_err =
        Array{Array{Float64}}(undef, length(tlist), length(qlist), pSolver.N_energy)
    converged_list = Array{Bool}(undef, length(tlist))
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv, converged, greens_func_ne
        greens_func_ne =
            Vector{Float64}(undef, size_order_param(pSolver, pStackup) * pStackup.num_layer)
        uinit = generate_uinit_realaxis(uhat_matsubara[:, ti, 1], pSolver, pStackup)
        for (qi, q) in enumerate(qlist)
            converged = false
            delta_qi = uhat_matsubara[1:N_order_param, ti, qi]
            uguess = qi == 1 ? uinit[(N_order_param+1):end] : u[:, ti, qi-1]
            for ne = 1:pSolver.N_energy
                pSolver_ne = SolverParameters(pSolver, [pSolver.energies[ne]])
                slice_g_ne = slice_greens_func_energy(pSolver, pStackup, ne)
                slice_ne = slice_theta(pSolver, pStackup)[slice_g_ne]
                if pStackup.jdir == :normal
                    slice_ne = union(slice_ne, slice_chi(pSolver, pStackup)[slice_g_ne])
                end
                # shift by N_order_param so that we're indexing into greens function vector
                # slice_ne will be unitsteprange, so we can just take the start and end
                slice_ne = (slice_ne[1]-N_order_param):(slice_ne[end]-N_order_param)
                # create preconditioner
                if pSolver.pJFNK.matrix_free
                    Jf_re = jf_approx_realaxis(
                        uguess[slice_ne],
                        uhat_matsubara[1:N_order_param, ti, 1],
                        0.5 * (qlist[end] + qlist[1]),
                        t,
                        pSolver.N_grid,
                        pSolver_ne,
                        pStackup,
                    )
                    Tinv = lu(Jf_re)
                else
                    Tinv = lu(sparse(1.0I, 2, 2))
                end
                converged,
                gcr_iter[ti, qi, ne],
                newton_err[ti, qi, ne],
                u[slice_ne, ti, qi] = newton(
                    (uh_t) -> f_usadel_realaxis(
                        uh_t,
                        delta_qi,
                        t,
                        q,
                        qtilde[:, ti, qi],
                        pSolver_ne,
                        pStackup,
                    ),
                    Tinv,
                    uguess[slice_ne],
                    pSolver.pJFNK,
                )
                next!(
                    progress;
                    showvalues = [
                        (:t, round(t, sigdigits = 3)),
                        (:q, round(q, sigdigits = 3)),
                        (:E, round(pSolver.energies[ne], sigdigits = 3)),
                        (:gcr_iter, gcr_iter[ti, qi, ne]),
                        (:newton_err, round.(newton_err[ti, qi, ne], sigdigits = 3)),
                    ],
                )
                if (!converged)
                    error_msg = "did not converge for E = $(round(pSolver.energies[ne], sigdigits=3)), q = $(q), t = $(t)"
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
    function _f_usadel_theta(
        uhat_greens_func::Vector{Float64},
        uhat_order_param::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Helper for [solve\\_usadel\\_matsubara\\_fixed\\_point](@ref).
Can be used to solve diffusion equation and boundary
conditions for ``\\Theta`` and ``\\chi`` holding
``\\Delta`` and ``\\varphi`` constant.
"""

function _f_usadel_theta(
    uhat_greens_func::Vector{Float64},
    uhat_order_param::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    uhat = [uhat_order_param; uhat_greens_func]
    f = zeros(Float64, size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    # determine bulk phase evolution rate (qtilde) to conserve current
    qtilde = get_qtilde(uhat, q, pSolver, pStackup)
    # apply diffusion, boundary conditions, and self-consistency equation to f
    f_diffusion!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_boundary_conditions!(
        f,
        uhat,
        t,
        q,
        qtilde,
        pSolver,
        pStackup,
        temp_f,
        temp_1,
        temp_2,
        temp_3,
    )
    f_greens_func = f[(size_order_param(pSolver, pStackup)*pStackup.num_S+1):end]
    return f_greens_func
end

"""
    function _f_usadel_delta(
        uhat_order_param::Vector{Float64},
        uhat_greens_func::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Helper for [solve\\_usadel\\_matsubara\\_fixed\\_point](@ref).
Can be used to solve self-consistency equation for ``\\Delta``
and ``\\varphi`` holding ``\\Theta`` and ``\\chi`` constant.
"""
function _f_usadel_delta(
    uhat_order_param::Vector{Float64},
    uhat_greens_func::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    uhat = [uhat_order_param; uhat_greens_func]
    f = zeros(Float64, size(uhat))
    temp_f = Vector{Float64}(undef, pSolver.N_grid)
    temp_1 = similar(temp_f)
    temp_2 = similar(temp_f)
    temp_3 = similar(temp_f)
    # apply diffusion, boundary conditions, and self-consistency equation to f
    f_self_consistency!(f, uhat, t, q, pSolver, pStackup, temp_f, temp_1, temp_2, temp_3)
    f_order_param = f[1:size_order_param(pSolver, pStackup)*pStackup.num_S]
    return f_order_param
end

"""
    function solve_usadel_matsubara_fixed_point(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_fixed_point_iter::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool,
    )::Tuple{Array{Float64},Bool,Array{Array{Array{Int}}},Array{Array{Array{Float64}}}}

Solve Matsubara formulation of Usadel equations self-consistently with a fixed-point
iteration scheme. Used for comparing efficacy of fixed-point iteration to the
simultaneous Newton solve implemented by [solve\\_usadel\\_matsubara](@ref).

See also [\\_f\\_usadel\\_theta](@ref) and [\\_f\\_usadel\\_delta](@ref).
"""
function solve_usadel_matsubara_fixed_point(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_fixed_point_iter::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool;
    allow_unconverged::Bool = false,
    suppress_warning::Bool = false,
)::Tuple{Array{Float64},Bool,Array{Array{Array{Int}}},Array{Array{Array{Float64}}}}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    N_order_param = Usadel.size_order_param(pSolver, pStackup) * pStackup.num_S
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist);
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    gcr_iter = Array{Array{Array{Int}}}(undef, length(tlist), length(qlist))
    newton_err = Array{Array{Array{Float64}}}(undef, length(tlist), length(qlist))
    converged_list = Array{Bool}(undef, length(tlist))
    pStackupKL = StackupParameters(
        pStackup.layers,
        pStackup.gamma,
        1e9 * ones(size(pStackup.gamma)),
        pStackup.jdir,
    )
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, Tinv_greens_func, Tinv_order_param, converged
        # generate initial guess
        uinit = generate_uinit(t, qlist[1], pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            Jf_usadel = jf_approx(
                uinit,
                0.5 * (qlist[end] + qlist[1]),
                t,
                pSolver.N_grid,
                pSolver,
                pStackup,
            )
            Tinv_usadel = lu(Jf_usadel)
            Tinv_greens_func = lu(Jf_usadel[N_order_param+1:end, N_order_param+1:end])
            Tinv_order_param = lu(Jf_usadel[1:N_order_param, 1:N_order_param])
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
            Tinv_greens_func = lu(sparse(1.0I, 2, 2))
            Tinv_order_param = lu(sparse(1.0I, 2, 2))
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                _, _, _, uguess = newton(
                    (uh_t) -> f_usadel(uh_t, t, 0.0, pSolver, pStackupKL),
                    Tinv_usadel,
                    uinit,
                    pSolver.pJFNK,
                )
            else
                uguess = u[:, ti, qi-1]
            end
            # do fixed-point iteration
            err = Array{Float64}(undef, max_fixed_point_iter + 1)
            gcr_iter[ti, qi] = Array{Array{Int}}(undef, max_fixed_point_iter + 1)
            newton_err[ti, qi] = Array{Array{Float64}}(undef, max_fixed_point_iter + 1)
            pNewton = pSolver.pJFNK.pNewton
            k = 1
            err[1] = norm(uguess, Inf)
            unext = uguess[:]
            converged = false
            while k <= max_fixed_point_iter
                if (err[k] <= max(pNewton.err_abs, pNewton.err_rel * err[1]))
                    gcr_iter[ti, qi] = gcr_iter[ti, qi][1:(k-1)]
                    newton_err[ti, qi] = newton_err[ti, qi][1:(k-1)]
                    break
                end
                # solve for greens function
                converged, gcr_iter_theta, newton_err_theta, unext[N_order_param+1:end] =
                    newton(
                        (uh_t) -> _f_usadel_theta(
                            uh_t,
                            unext[1:N_order_param],
                            t,
                            q,
                            pSolver,
                            pStackup,
                        ),
                        Tinv_greens_func,
                        unext[N_order_param+1:end],
                        pSolver.pJFNK,
                    )
                if (!converged)
                    break
                end
                # solve for order parameter
                converged, gcr_iter_delta, newton_err_delta, unext[1:N_order_param] =
                    newton(
                        (uh_t) -> _f_usadel_delta(
                            uh_t,
                            unext[N_order_param+1:end],
                            t,
                            q,
                            pSolver,
                            pStackup,
                        ),
                        Tinv_order_param,
                        unext[1:N_order_param],
                        pSolver.pJFNK,
                    )
                if (!converged)
                    break
                end
                gcr_iter[ti, qi][k] = [gcr_iter_theta; gcr_iter_delta]
                newton_err[ti, qi][k] = [newton_err_theta; newton_err_delta]
                err[k+1] = norm(unext - uguess, Inf)
                uguess = unext[:]
                k = k + 1
            end
            converged = (err[k] <= max(pNewton.err_abs, pNewton.err_rel * err[1]))
            gcr_iter[ti, qi] = gcr_iter[ti, qi][1:(k-1)]
            newton_err[ti, qi] = newton_err[ti, qi][1:(k-1)]
            u[:, ti, qi] = unext
            next!(
                progress;
                showvalues = [
                    (:t, round(t, sigdigits = 3)),
                    (:q, round(q, sigdigits = 3)),
                    (:fp_iter, k - 1),
                    (
                        :gcr_iter,
                        size(gcr_iter[ti, qi], 1) > 1 ?
                        "$(gcr_iter[ti, qi][1])...$(gcr_iter[ti,qi][k-1])" :
                        gcr_iter[ti, qi][1],
                    ),
                    (
                        :newton_err,
                        size(newton_err[ti, qi], 1) > 1 ?
                        "$(round.(newton_err[ti, qi][1], sigdigits=3))...$(round.(newton_err[ti,qi][k-1], sigdigits=3))" :
                        round.(newton_err[ti, qi][1], sigdigits = 3),
                    ),
                ],
            )
            if (!converged)
                error_msg = "did not converge for t = $(t), q = $(q)\n"
                error_msg *= "gcr iter = $(gcr_iter[ti, qi])\n"
                error_msg *= "newton err = $(newton_err[ti, qi])\n"
                error_msg *= "fixed-point iter = $(k-1)\n"
                error_msg *= "final err = $(err[k])"
                if allow_unconverged
                    if !suppress_warning
                        println(error_msg)
                    end
                    return u, reduce(&, converged_list), gcr_iter, newton_err
                else
                    error(error_msg)
                end
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), gcr_iter, newton_err
end
