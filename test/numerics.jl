using Usadel
using FFTW
using SpecialFunctions
using SparseArrays
using LinearAlgebra
using Test

@testset verbose = true "numerics" begin
    # TODO add tests
    # check Clenshaw-Curtis quadrature
    @testset "clenshaw-curtis" begin
        for m = 4:4:32
            xi, wi = Usadel.clenshaw_curtis(m - 1, :interior)
            xe, we = Usadel.clenshaw_curtis(m - 1, :exterior)
            # generate random polynomial of degree m
            a_mon = rand(m)
            f(x) = sum(a_mon .* (x .^ (0:(m-1))))
            I = sum(a_mon .* (1 .+ (-1) .^ (0:(m-1))) ./ (1:m))
            println(I - wi' * f.(xi), ", ", I - we' * f.(xe))
            @test abs(I - wi' * f.(xi)) < 1e-14
            @test abs(I - we' * f.(xe)) < 1e-14
        end
    end
    # check Chebyshev roots grid<->coeff transforms
    @testset "chebyshev-extrema" begin
        N = 16
        x_n = Usadel.chebyshev_nodes(N)
        d = zeros(N)
        p_g2c = FFTW.plan_r2r!(d, FFTW.REDFT10, 1, flags = FFTW.ESTIMATE)
        p_c2g = FFTW.plan_r2r!(d, FFTW.REDFT01, 1, flags = FFTW.ESTIMATE)
        for m = 0:(N-1)
            d = [zeros(m); 1; zeros(N - 1 - m)]
            Usadel.chebyshev_values!(d, p_c2g)
            # make sure the reverse transform gives the polynomials when
            # passed a delta function
            @test isapprox(d, cos.(m * acos.(x_n)))
            # make sure the forward transform returns the original coefficients
            Usadel.chebyshev_coeffs!(d, p_g2c)
            @test isapprox(d, [zeros(m); 1; zeros(N - 1 - m)])
        end
    end
    # check ultraspherical differentiation, conversion, and multiplication matrices
    @testset "ultraspherical" begin
        N = 32
        x_n = Usadel.chebyshev_nodes(N)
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
        for b in [0.5, 1.0, 2.0]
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
    # check Newton method on toy problem
    # check MFGCR against Julia \ direct solve
end
