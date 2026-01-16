using Usadel
using FFTW
using SpecialFunctions
using SparseArrays
using LinearAlgebra
using Test

@testset verbose = true "numerics" begin
    # check Chebyshev roots grid<->coeff transforms
    # also check chebyshev_interp
    @testset "chebyshev-extrema" begin
        N = 16
        x_n = Usadel.chebyshev_nodes(N)
        x_n_rand = 2 * rand(N) .- 1
        d = zeros(N)
        p_g2c = FFTW.plan_r2r!(d, FFTW.REDFT10, 1, flags = FFTW.ESTIMATE)
        p_c2g = FFTW.plan_r2r!(d, FFTW.REDFT01, 1, flags = FFTW.ESTIMATE)
        for m = 0:(N-1)
            d = [zeros(m); 1; zeros(N - 1 - m)]
            d_interp = Usadel.chebyshev_interp(d, x_n)
            d_interp_rand = Usadel.chebyshev_interp(d, x_n_rand)
            Usadel.chebyshev_values!(d, p_c2g)
            # make sure the reverse transform gives the polynomials when
            # passed a delta function
            @test isapprox(d, cos.(m * acos.(x_n)))
            @test isapprox(d_interp, cos.(m * acos.(x_n)))
            @test isapprox(d_interp_rand, cos.(m * acos.(x_n_rand)))
            # make sure the forward transform returns the original coefficients
            Usadel.chebyshev_coeffs!(d, p_g2c)
            @test isapprox(d, [zeros(m); 1; zeros(N - 1 - m)])
        end
    end
    # check ultraspherical differentiation, conversion, and multiplication matrices
    @testset "ultraspherical" begin
        N = 32
        x_n = Usadel.chebyshev_nodes(N)
        # test differentiation/conversion operators
        # check derivative of e^x is e^x
        y_n = exp.(x_n)
        p_g2c = FFTW.plan_r2r!(x_n, FFTW.REDFT10, 1, flags = FFTW.ESTIMATE)
        Usadel.chebyshev_coeffs!(y_n, p_g2c)
        S = sparse(1.0I, N, N)
        # check d^n of e^x is e^x
        for i = 1:5
            S = Usadel.sconv(N, i - 1) * S
            @test isapprox(Usadel.diff(N, i) * y_n, S * y_n)
        end
        # test multiplication/conversion operators
        # generate random polynomial to multiply y_n by
        y_n = 1 ./ (1 .+ x_n .^ 2)
        yhat = y_n[:]
        Usadel.chebyshev_coeffs!(yhat, p_g2c)
        for m = 1:8
            a_mon = rand(m)
            a_n = zeros(N)
            for i = 0:(m-1)
                a_n += a_mon[i+1] * (x_n .^ i)
            end
            ahat = a_n[:]
            phat = y_n .* a_n
            Usadel.chebyshev_coeffs!(ahat, p_g2c)
            Usadel.chebyshev_coeffs!(phat, p_g2c)
            S = sparse(1.0I, N, N)
            for lambda = 1:5
                # should only need order m
                M = Usadel.mult(ahat, m, lambda)
                S = Usadel.sconv(N, lambda - 1) * S
                @test isapprox(M * S * yhat, S * phat)
            end
        end
    end
    @testset "monien-general" begin
        # generate random a,b and test that Monien quadrature exactly
        # approximates infinite sum for a random polynomial of degree 2N.
        for b in [0.5; 1.0; 2.0; 0.5 .^ rand(2:5, 20)]
            a = b
            while a <= 1
                a += 1
            end
            for N = 2:20
                testname = "$b*m+$a: N=$N"
                @testset "$testname" begin
                    # check it's exact for random polynomial a0/n^2 + a1/n^3 + a2/n^4 + ...
                    # of degree 2N-1 in 1/n^b
                    x_k, w_k = Usadel.monien_general(N, a, b)
                    # technically should be 2 * N - 1, but error tol is a little loose
                    fk = rand(2 * N)
                    S =
                        w_k' *
                        sum(f * x_k .^ (-b * (k - 1) - a) for (k, f) in enumerate(fk))
                    exact = sum(f * zeta(b * (k - 1) + a) for (k, f) in enumerate(fk))
                    @test isapprox(S, exact)
                end
            end
        end
    end
    @testset "newton-krylov" begin
        for N = 2:32
            # first test exact Newton-LU method on a linear problem
            # since problem is linear, Newton should converge in 1 iteration
            pJFNK = JFNKParameters(1)
            # generate an orthogonal matrix
            Q, R = qr(randn(N, N))
            A = Q*Diagonal(sign.(diag(R)))
            f(x) = A*x
            preconditioner = (output, input) -> output[:] = input
            converged, gcr_iter, newton_iter, x0 =
                Usadel.newton(f, preconditioner, zeros(N), pJFNK)
            # check converged
            @test converged
            # check x0 is a root
            @test norm(f(x0)) < 1e-9
            # test GCR method on the same problem
            pGCR = IterativeParameters(1e-9, 1e-9, N)
            p = Array{Float64}(undef, N, pGCR.max_iter)
            Ap = similar(p)
            rnorms, u = Usadel.mfgcr(f, preconditioner, zeros(N), p, Ap, pGCR)
            @test rnorms[end] < 1e-9
            @test norm(f(u)) < 1e-9
            # it should converge in 1 iteration with exact preconditioner
            lu_A = lu(sparse(A))
            preconditioner = (output, input) -> output[:] = lu_A \ input
            pGCR = IterativeParameters(1e-9, 1e-9, 1)
            rnorms, u = Usadel.mfgcr(f, preconditioner, zeros(N), p, Ap, pGCR)
            @test rnorms[end] < 1e-9
            @test norm(f(u)) < 1e-9
        end
    end
    @testset "fd-jacobian" begin
        xlist = collect(range(-10, 10, 21))
        @test norm(Usadel.Jacobian_FD(x -> x .^ 2, xlist, 1e-8) - 2 * diagm(xlist)) < 1e-6
    end
end
