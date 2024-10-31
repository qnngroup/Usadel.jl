# numerical methods:
# options for iterative solvers
# sparse ultraspherical matrices
# grid<->coefficient Chebyshev transforms

struct IterativeParameters
    err_rel::Float64
    err_abs::Float64
    max_iter::Int
end

struct JFNKParameters
    pNewton::IterativeParameters
    pGCR::IterativeParameters
    Jf_fd::Float64
    Jf_threshold::Float64
    matrix_free::Bool
end

function diff(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}
    return (2^(lambda - 1) * factorial(lambda - 1)) .* spdiagm(lambda => lambda:N-1)
end

function sconv(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}
    if lambda >= 1
        return spdiagm(
            0 => lambda ./ (lambda .+ collect(0:N-1)),
            2 => -lambda ./ (lambda .+ collect(2:N-1)),
        )
    end
    S0 = spdiagm(0 => ones(N), 2 => -ones(N - 2))
    S0[1, 1] = 2
    return S0 ./ 2
end

function chebyshev_extrema(N_grid::Int64)::Vector{Float64}
    x_n = cos.(pi / (N_grid - 1) .* (0:N_grid-1))
    reverse!(x_n)
    return x_n
end

function chebyshev_roots(N_grid::Int64)::Vector{Float64}
    x_n = cos.((pi / N_grid) .* ((0:N_grid-1) .+ 0.5))
    reverse!(x_n)
    return x_n
end

function chebyshev_coeffs!(u_n::Vector{<:Number}, pDCT1::FFTW.Plan)
    # pDCT1 = FFTW.r2r(u_n, FFTW.REDFT00, 1)
    pDCT1 * u_n # in place
    u_n ./= length(u_n) - 1.0
    # c_0, c_(N-1) = 2, c_k = 1 otherwise
    u_n[1] /= 2.0
    u_n[end] /= 2.0
    nothing
end

function chebyshev_values!(uhat_k::Vector{<:Number}, pDCT1::FFTW.Plan)
    # DCT is its own inverse, so undo division by c_k
    uhat_k[1] *= 2.0
    uhat_k[end] *= 2.0
    # pDCT1 = FFTW.r2r(uhat_k, FFTW.REDFT00, 1)
    pDCT1 * uhat_k
    uhat_k ./= 2.0
    nothing
end

function chebyshev_roots_coeffs!(u_n::Vector{<:Number}, pDCT2::FFTW.Plan)
    # pDCT2 = FFTW.r2r(u_n, FFTW.REDFT10, 1)
    pDCT2 * u_n # in place
    u_n ./= length(u_n)
    # c_0 = 1/2, c_k = 1 otherwise
    u_n[1] /= 2.0
    nothing
end

function chebyshev_roots_values!(uhat_k::Vector{<:Number}, pDCT3::FFTW.Plan)
    uhat_k[1] *= 2.0
    # pDCT3 = FFTW.r2r(uhat_k, FFTW.REDFT01, 1)
    pDCT3 * uhat_k
    uhat_k ./= 2.0
    nothing
end

function mfgcr(
    feval::Function,
    Tinv::SparseArrays.UMFPACK.UmfpackLU{<:Number,Int64},
    u0::Vector{<:Number},
    pGCR::IterativeParameters,
)::Tuple{Vector{Float64},Vector{<:Number}}
    r0 = -feval(u0)
    r = Tinv \ r0[:]
    rnorms = Array{Float64}(undef, pGCR.max_iter)
    rnorms[1] = norm(r0, 2)
    p = Array{eltype(u0)}(undef, length(u0), pGCR.max_iter)
    Ap = similar(p)
    du = zeros(eltype(u0), length(u0)) # does actually need to be initialized to zero
    temp1 = similar(du)
    temp2 = similar(du)
    j = 1
    eps_x = 1e-9 * norm(u0, 2)
    local beta = 0.0
    while (j < pGCR.max_iter)
        eps = eps_x / rnorms[j]
        if (rnorms[j] < max(pGCR.err_abs, rnorms[1] * pGCR.err_rel))
            return rnorms[1:j], du
        end
        p[:, j] = r
        temp1 = eps .* r
        temp2 = u0 + temp1
        temp1 = feval(temp2)
        temp2 = temp1 + r0
        temp1 = Tinv \ temp2
        Ap[:, j] = temp1 #(Tinv \ (feval(u0 + (eps .* r)) + r0))
        @views Ap[:, j] .*= (1.0 / eps)
        if (j > 1)
            for i = 1:j-1
                @views beta = Ap[:, j]' * Ap[:, i]
                for k = 1:length(u0)
                    dp = beta * p[k, i]
                    dAp = beta * Ap[k, i]
                    p[k, j] = p[k, j] - dp
                    Ap[k, j] = Ap[k, j] - dAp
                end
            end
        end
        @views norm_Ap = norm(Ap[:, j], 2)
        for i = 1:length(u0)
            Ap[i, j] /= norm_Ap
            p[i, j] /= norm_Ap
        end
        @views alpha = r' * Ap[:, j]
        for i = 1:length(u0)
            du[i] += alpha * p[i, j]
            r[i] -= alpha * Ap[i, j]
        end
        rnorms[j+1] = norm(r, 2)
        j = j + 1
    end
    return rnorms[1:j], du
end

function newton(
    feval::Function,
    Tinv::SparseArrays.UMFPACK.UmfpackLU{<:Number,Int64},
    uprev::Vector{<:Number},
    pSolver::JFNKParameters,
)::Tuple{Bool,Vector{Int},Vector{Float64},Vector{<:Number}}
    unext = uprev[:]
    unorm = norm(uprev, Inf)
    gcr_iter = Array{Int}(undef, pSolver.pNewton.max_iter + 1)
    error = Array{Float64}(undef, pSolver.pNewton.max_iter + 1)
    error[1] = unorm
    k = 1
    dk = similar(unext)
    while (k <= pSolver.pNewton.max_iter)
        if (error[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
            return true, gcr_iter[1:k-1], error[1:k], unext
        end
        if (pSolver.matrix_free)
            rGCR, dk = mfgcr(feval, Tinv, unext, pSolver.pGCR)
            gcr_iter[k] = length(rGCR)
        else
            Jf = Jacobian_FD(feval, unext, 1e-6)
            droptol!(sparse(Jf), 1e-6)
            dk = Jf \ (-feval(unext))
        end
        unext = unext + dk
        error[k+1] = norm(dk, Inf)
        k = k + 1
    end
    converged = (error[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
    return converged, gcr_iter[1:k-1], error[1:k], unext
end

function Jacobian_FD(feval::Function, u0::Vector{<:Number}, eps::Float64)::Array{<:Number}
    Jf = Array{eltype(u0)}(undef, length(u0), length(u0))
    for i = 1:length(u0)
        eps_x = max(abs(u0[i] * eps), 1e-12)
        evet = zeros(length(u0))
        evet[i] = 1
        Jf[:, i] = sparse((1 / eps_x) .* (feval(u0 + evet .* eps_x) - feval(u0)))
    end
    return Jf
end
