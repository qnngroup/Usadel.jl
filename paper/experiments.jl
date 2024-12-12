using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays

pNewton = IterativeParameters(1e-9, 0, 15)
pGCR = IterativeParameters(1e-9, 0, 1000)
pJFNK = JFNKParameters(pNewton, pGCR, 1e-9, false)

setprecision(1024)

t = 0.1
qlist = collect(range(0, 0.1, 5))

pSolver = SolverParameters(4, 64, pJFNK, true, false)
#pSolver = SolverParameters(4, 40, pJFNK, true, false)
pStackup = StackupParameters(
    [Material(6e28, 1e-7, 10e-9, 10.0, 0.1)],
    #[Material(6e28, 1e-7, 10e-9, 10.0, 2.0), Material(1e29, 1e-8, 10e-9, 1.0, 0.1)],
    #[Material(6e28, 1e-7, 10e-9, 10.0, 2.0), Material(1e29, 1e-8, 10e-9, 0.0, 1.0)],
    [1.0],
)

u = Usadel.init_matsubara(t, pSolver, pStackup)

Jf = Usadel.Jacobian_FD(
    (uh_t) -> Usadel.f_usadel(uh_t, qlist[1], t, pSolver, pStackup),
    u,
    pSolver.pJFNK.Jf_fd,
)
Jf_pre = Usadel.preconditioner(t, qlist[1], pSolver, pStackup)

#Tinv_exact = lu(sparse(Jf))
Tinv = lu(Jf_pre)

println("cond Jf              = ", cond(Jf))
println("cond lu(Jf_pre) \\ Jf = ", cond(Tinv \ Jf))
println("")
println("nnz Jf         = ", nnz(sparse(Jf)))
#println("nnz lu(Jf)     = ", nnz(Tinv_exact))
println("nnz Jf_pre     = ", nnz(Jf_pre))
println("nnz lu(Jf_pre) = ", nnz(Tinv))

println("solving Usadel equations")

u_solved, converged, q_steps, gcr_iter, newton_err =
    solve_usadel_matsubara([t], qlist, 20, pSolver, pStackup, true)

p = plot()

n_color = Int(ceil(pSolver.N_matsubara * 1.3))
colors = palette(cgrad(:default), n_color, rev = true)[n_color-pSolver.N_matsubara:end]
plot_theta!(p, u_solved, 1, 1, pSolver, pStackup, colors = colors)
