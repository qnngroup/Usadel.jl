function size_delta(pSolver::SolverParameters)::Int
    return pSolver.N_grid
end

function size_theta(pSolver::SolverParameters)::Int
    return pSolver.N_energy * pSolver.N_grid
end

function size_u(pSolver::SolverParameters)::Int
    return size_delta(pSolver) + size_theta(pSolver)
end

function slice_delta(pSolver::SolverParameters)::UnitRange{Int64}
    return 1:size_delta(pSolver)
end

function slice_theta(pSolver::SolverParameters)::UnitRange{Int64}
    return (size_delta(pSolver)+1):size_u(pSolver)
end

function slice_theta_energy(pSolver::SolverParameters, ne::Int64)::UnitRange{Int64}
    offset = (ne - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end;

function chebyshev_rational_nodes(N::Int64)::Vector{Float64}
    x = chebyshev_nodes(pSolver.N_grid)
    r = (1 .+ x) ./ (1 .- x)
    return r
end;
