using Usadel
using MPFR_wrap
using FFTW
using Test

function zeta(n::Int)::BigFloat
    return zeta!(big(float(n)), big(float(n)))
end

@testset verbose = true "numerics" begin
    # TODO add tests
    # check Chebyshev roots grid<->coeff transforms
    @testset "chebyshev-extrema" begin
        N = 16
        x_n = Usadel.chebyshev_nodes(N)
        d = zeros(N)
        p_g2c = FFTW.plan_r2r!(d, FFTW.REDFT00, 1, flags = FFTW.ESTIMATE)
        p_c2g = FFTW.plan_r2r!(d, FFTW.REDFT00, 1, flags = FFTW.ESTIMATE)
        for m = 0:N-1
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
        p_g2c = FFTW.plan_r2r!(x_n, FFTW.REDFT00, 1, flags = FFTW.ESTIMATE)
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
        for N = 2:20
            # check it's exact for random polynomial a0/n^2 + a1/n^3 + a2/n^4 + ...
            # of degree 2N-1
            x_k, w_k = Usadel.monien_general(N)
            # technically should be 2 * N - 2, but error tol is a little loose
            ak = rand(2 * N)
            S = w_k' * sum(a * x_k .^ (-k - 1) for (k, a) in enumerate(ak))
            exact = sum(a * zeta(k + 1) for (k, a) in enumerate(ak))
            @test isapprox(S, exact)
        end
    end
    @testset "monien-even" begin
        for N = 2:20
            # check it's exact for random polynomial a0/n^2 + a1/n^4 + a2/n^6 + ...
            # of degree 4N-2
            x_k, w_k = Usadel.monien_even(N)
            # technically should be 2 * N - 1, but error tol is a little loose
            ak = rand(2 * N)
            S = w_k' * sum(a * x_k .^ (-2 * k) for (k, a) in enumerate(ak))
            exact = sum(a * zeta(2 * k) for (k, a) in enumerate(ak))
            @test isapprox(S, exact)
        end
    end
    # check Newton method on toy problem
    # check MFGCR against Julia \ direct solve
end
