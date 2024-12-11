using Revise, Usadel, Plots, LinearAlgebra, SparseArrays

pNewton = IterativeParameters(1e-9, 0, 15)
pGCR = IterativeParameters(1e-9, 0, 300)
pJFNK = JFNKParameters(pNewton, pGCR, 1e-9, 1e-7, true)

setprecision(1024)

pSolver = SolverParameters(16, 16, pJFNK, true, true)
pStackup = StackupParameters(
    [Material(6e28, 1e-7, 10e-9, 10.0, 2.0), Material(1e29, 1e-8, 10e-9, 1.0, 1.0)],
    #[Material(6e28, 1e-7, 10e-9, 10.0, 2.0), Material(1e29, 1e-8, 10e-9, 0.0, 1.0)],
    [1.0],
)
u = Usadel.init_matsubara(0.1, pSolver, pStackup)

Jf = Usadel.Jacobian_FD(
    (uh_t) -> Usadel.f_usadel(uh_t, 0.0, 0.1, pSolver, pStackup),
    u,
    pSolver.pJFNK.Jf_fd,
)
Jf_pre = Usadel.preconditioner(0.1, 0.0, pSolver, pStackup)

Tinv_exact = lu(Jf)
Tinv = lu(Usadel.preconditioner(0.1, 0.0, pSolver, pStackup))

println(cond(Jf))
println(cond(Tinv_exact \ Jf))
println(cond(Tinv \ Jf))
