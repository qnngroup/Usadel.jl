using Usadel
using FFTW
using SpecialFunctions
using Test

@testset verbose = true "numerics" begin
    # TODO add tests
    # check Chebyshev roots grid<->coeff transforms
    @testset "chebyshev-extrema" begin
        N = 16
        x_n = Usadel.chebyshev_nodes(N)
        d = zeros(N)
        p_g2c = FFTW.plan_r2r!(d, FFTW.REDFT10, 1, flags = FFTW.ESTIMATE)
        p_c2g = FFTW.plan_r2r!(d, FFTW.REDFT01, 1, flags = FFTW.ESTIMATE)
        for m = 0:(N-1)
            d = zeros(N)
            d[m+1] = 1
            Usadel.chebyshev_values!(d, p_c2g)
            # make sure the reverse transform gives the polynomials when
            # passed a delta function
            @test isapprox(d, cos.(m * acos.(x_n)))
            # make sure the forward transform returns the original coefficients
            Usadel.chebyshev_coeffs!(d, p_g2c)
            @test isapprox(d, [zeros(m); 1; zeros(N - 1 - m)])
        end
    end
    # check ultraspherical differentiation/conversion matrices
    @testset "ultraspherical" begin
        N = 16
        x_n = Usadel.chebyshev_nodes(N)
        # check derivative of e^x is e^x
        y_n = exp.(x_n)
        p_g2c = FFTW.plan_r2r!(x_n, FFTW.REDFT10, 1, flags = FFTW.ESTIMATE)
        Usadel.chebyshev_coeffs!(y_n, p_g2c)
        local S
        for i = 1:5
            if i == 1
                S = Usadel.sconv(N, i - 1)
            else
                S = Usadel.sconv(N, i - 1) * S
            end
            @test isapprox(S \ (Usadel.diff(N, i) * y_n), y_n)
        end
        # check d^n of e^x is e^x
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
