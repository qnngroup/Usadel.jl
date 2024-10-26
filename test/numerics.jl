using UsadelBilayer
using FFTW
using Test

@testset verbose = true "numerics" begin
    # TODO add tests
    # check Chebyshev extrema grid<->coeff transforms
    @testset "chebyshev-extrema" begin
        N = 16
        x_n = UsadelBilayer.chebyshev_extrema(N)
        reverse!(x_n)
        d = zeros(N)
        p = FFTW.plan_r2r!(d, FFTW.REDFT00, 1, flags = FFTW.ESTIMATE)
        for m = 0:N-1
            d = zeros(N)
            d[m+1] = 1
            UsadelBilayer.chebyshev_values!(d, p)
            # make sure the reverse transform gives the polynomials when
            # passed a delta function
            @test isapprox(d, cos.(m * acos.(x_n)))
            # make sure the forward transform returns the original coefficients
            UsadelBilayer.chebyshev_coeffs!(d, p)
            @test isapprox(d, [zeros(m); 1; zeros(N - 1 - m)])
        end
    end
    # check Chebyshev roots grid<->coeff transforms
    @testset "chebyshev-roots" begin
        N = 16
        x_n = UsadelBilayer.chebyshev_roots(N)
        reverse!(x_n)
        d = zeros(N)
        p_g2c = FFTW.plan_r2r!(d, FFTW.REDFT10, 1, flags = FFTW.ESTIMATE)
        p_c2g = FFTW.plan_r2r!(d, FFTW.REDFT01, 1, flags = FFTW.ESTIMATE)
        for m = 0:N-1
            d = zeros(N)
            d[m+1] = 1
            UsadelBilayer.chebyshev_roots_values!(d, p_c2g)
            # make sure the reverse transform gives the polynomials when
            # passed a delta function
            @test isapprox(d, cos.(m * acos.(x_n)))
            # make sure the forward transform returns the original coefficients
            UsadelBilayer.chebyshev_roots_coeffs!(d, p_g2c)
            @test isapprox(d, [zeros(m); 1; zeros(N - 1 - m)])
        end
    end
    # check ultraspherical differentiation/conversion matrices
    @testset "ultraspherical" begin
        N = 16
        x_n = UsadelBilayer.chebyshev_extrema(N)
        reverse!(x_n)
        # check derivative of e^x is e^x
        y_n = exp.(x_n)
        p = FFTW.plan_r2r!(x_n, FFTW.REDFT00, 1, flags = FFTW.ESTIMATE)
        UsadelBilayer.chebyshev_coeffs!(y_n, p)
        local S
        for i = 1:5
            if i == 1
                S = UsadelBilayer.sconv(N, i - 1)
            else
                S = UsadelBilayer.sconv(N, i - 1) * S
            end
            @test isapprox(S \ (UsadelBilayer.diff(N, i) * y_n), y_n)
        end
        # check d^n of e^x is e^x
    end
    # check Newton method on toy problem
    # check MFGCR against Julia \ direct solve
end
