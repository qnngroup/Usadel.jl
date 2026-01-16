function solve_usadel_vortex(
    tlist::AbstractArray{Float64},
    hlist::AbstractArray{Float64},
    pSolver::SolverParameters,
)::Tuple{Array{Float64},Bool,Array{Array{Int}},Array{Array{Float64}}}
    ## Preallocate solution and solver status outputs
    u = zeros(Float64, size_u(pSolver), length(tlist), length(hlist))
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(hlist))
    newton_err = Array{Array{Float64}}(undef, length(tlist), length(hlist))
    converged_list = Array{Bool}(undef, length(tlist))
    for ti = 1:length(tlist)
        t = tlist[ti]
        uinit = generate_uinit_vortex(t, pSolver)
        local converged
        if pSolver.pJFNK.matrix_free
            ## Use finite-difference approximation for Jacobian.
            Jf_fd = sparse(
                Usadel.Jacobian_FD(
                    (uh_t) -> f_usadel_vortex(uh_t, t, hlist[1], pSolver),
                    uinit,
                    1e-6,
                ),
            )
            N_order_param = size_delta(pSolver)
            ## Don't include effect of Delta on diffusion equation
            ## (i.e. neglect Delta * cos(Theta) term) in order
            ## to preserve some sparsity of the LU factors.
            Jf_fd_upper = Jf_fd[:, :]
            Jf_fd_upper[(N_order_param+1):end, 1:N_order_param] .= 0
            droptol!(Jf_fd_upper, 0)
            Jf_fd_upper = sparse(Jf_fd_upper)
            Tinv_usadel = lu(Jf_fd_upper)
            preconditioner = (output, input) -> output[:] = Tinv_usadel \ input
        else
            preconditioner = (output, input) -> output[:] = input
        end
        for (hi, h) in enumerate(hlist)
            if (hi == 1)
                uguess = uinit
            else
                uguess = u[:, ti, hi-1]
            end
            converged, gcr_iter[ti, hi], newton_err[ti, hi], u[:, ti, hi] = Usadel.newton(
                (uh_t) -> f_usadel_vortex(uh_t, t, h, pSolver),
                preconditioner,
                uguess,
                pSolver.pJFNK,
            )
            if (!converged)
                error_msg = "did not converge for t = $(t), h = $(h), "
                error_msg *= "gcr iter = $(gcr_iter[ti, hi]), "
                error_msg *= "newton err = $(newton_err[ti, hi])"
                println(error_msg)
                return u, false, gcr_iter, newton_err
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), gcr_iter, newton_err
end;
