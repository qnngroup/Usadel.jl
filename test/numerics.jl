using UsadelBilayer
using FFTW
using Test

@testset verbose = true "numerics" begin
    # TODO add tests
    # check Chebyshev extrema grid<->coeff transforms
    @testset "chebyshev-extrema" begin
        N = 16
        x_n = cos.(pi * (0:N-1) / (N - 1))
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
    # check ultraspherical differentiation/conversion matrices
    # check Newton method on toy problem
    # check MFGCR against Julia \ direct solve
end
