# simulation setup: material parameters and bilayer settings

struct Material
    n::Float64 # carrier density /m^3
    rho::Float64 # resitivity Ohm*m
    d::Float64 # thickness in m
    D::Float64 # diffusivity in m^2/s
    vf::Float64 # fermi velocity in m/s
    xi::Float64 # coherence length in m
    N0::Float64 # single-spin electron density of states at fermi level in normal state in 1/J/m^3
    Tc::Float64 # critical temperature in Kelvin
    function Material(n::Float64, rho::Float64, d::Float64, Tc::Float64)
        vf = hbar * (3 * pi * n)^(1 / 3) / me
        l = me * vf / (n * e^2 * rho)
        D = vf * l / 3
        N0 = 1 / (2 * rho * e^2 * D)
        return new(n, rho, d, D, vf, sqrt(hbar * D / (2 * kB * Tc)), N0, Tc)
    end
end

struct SolverParameters
    N_grid::Int # number of gridpoints
    N_energy::Int # total number of energies to solve at
    N_energy_unit::Int # number of unit-spaced energies to sum over
    N_energy_quad::Int # number of additional energies for Euler-Maclaurin formula
    K_deriv::Int # highest order derivative to include in Euler-Maclaurin formula
    use_spectral::Bool # if true, use spectral representation for spatial dimension
    use_energy_quadrature::Bool # if true, use Euler-Maclaurin formula with modified Clenshaw-Curtis quadrature to approximate infinite Matsubara sum

    pJFNK::JFNKParameters # parameters for matrix free newton solver

    complex_theta::Bool # if true, treat theta as complex and use imaginary energy
    energies::Vector{Float64} # list of energies. unitspaced if use_energy_quadrature is false, otherwise integral quadrature points first, then derivative quadrature points

    L_ChebyRational::Float64 # length scale of semi-infinite interval for Chebyshev Rational functions
    scale_ChebyInt::Vector{Float64} # (y + N_energy_quad)^2/(2N_energy_quad) scaling factor to ensure convergence of integral of Chebyshev Rational functions

    neumann::Array{Vector{Float64}} # derivative of nth Chebyshev T polynomial at endpoints (N_grid)
    dirichlet::Array{Vector{Float64}} # evaluation of nth Chebyshev T polynomial at endpoints (N_grid)

    x_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [-1,1] for N_grid points
    e_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [0,1] for N_energy_quad points
    e_deriv_Tn::Array{Float64} # up to K_deriv derivatives of nth Chebyshev T polynomials for N_energy_quad points
    D1::SparseMatrixCSC{Float64,Int} # Ultraspherical differentiation matrix
    D2::SparseMatrixCSC{Float64,Int} # Ultraspherical laplacian (D1*D1)
    S1S0::SparseMatrixCSC{Float64,Int} # Chebyshev T (U0) -> Ultraspherical 2 (U2) conversion matrix
    x_dct_plan::FFTW.Plan # FFT plan for DCT-1 on spatial coordinates (length N_grid)
    e_dct_plan::FFTW.Plan # FFT plan for DCT-2 (value->coeff) on energy coordinates (length N_energy_quad)
    # constructor for complex_theta
    function SolverParameters(
        N_grid::Int,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        use_spectral::Bool,
    )
        return SolverParameters(
            N_grid,
            length(energies),
            0,
            0,
            0.0,
            pJFNK,
            energies,
            true,
            use_spectral,
            false,
        )
    end
    # constructor for unitspaced energies
    function SolverParameters(
        N_grid::Int,
        N_energy::Int,
        pJFNK::JFNKParameters,
        use_spectral::Bool,
    )
        return SolverParameters(
            N_grid,
            N_energy,
            0,
            0,
            0.0,
            pJFNK,
            Float64.(collect(0:N_energy-1)),
            false,
            use_spectral,
            false,
        )
    end
    # constructor for energy quadrature
    function SolverParameters(
        N_grid::Int,
        N_energy_unit::Int,
        N_energy_quad::Int,
        K_deriv::Int,
        L_ChebyRational::Float64,
        pJFNK::JFNKParameters,
        use_spectral::Bool,
    )
        energies = [
            (0:N_energy_unit-1)
            L_ChebyRational .*
            (cot.(pi / (2 * N_energy_quad) .* ((0:N_energy_quad-1) .+ 0.5))) .^ 4
        ]
        return SolverParameters(
            N_grid,
            N_energy_unit,
            N_energy_quad,
            K_deriv,
            L_ChebyRational,
            pJFNK,
            energies,
            false,
            use_spectral,
            true,
        )
    end
    # general constructor
    function SolverParameters(
        N_grid::Int,
        N_energy_unit::Int,
        N_energy_quad::Int,
        K_deriv::Int,
        L_ChebyRational::Float64,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        complex_theta::Bool,
        use_spectral::Bool,
        use_energy_quadrature::Bool,
    )
        u = rand(complex_theta ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCTx = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        if use_energy_quadrature
            u = rand(Float64, N_energy_quad)
            # DCT-II (value -> coeff)
            pDCTe = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)
        end
        # starting index of Euler Maclaurin formula
        x_alpha =
            (sqrt(big(N_energy_unit)) - sqrt(big(L_ChebyRational))) /
            (sqrt(big(N_energy_unit)) + sqrt(big(L_ChebyRational)))
        #big(N_energy_unit - L_ChebyRational) / big(N_energy_unit + L_ChebyRational)
        # boundary conditions
        neumann = [(-1) .^ (1:N_grid) .* (0:N_grid-1) .^ 2, (0:N_grid-1) .^ 2]
        dirichlet = [(-1) .^ (0:N_grid-1), ones(N_grid)]
        return new(
            N_grid,
            N_energy_unit + N_energy_quad,
            N_energy_unit,
            N_energy_quad,
            K_deriv,
            use_spectral,
            use_energy_quadrature,
            pJFNK,
            complex_theta,
            energies,
            L_ChebyRational,
            sqrt.(energies[1+N_energy_unit:end] ./ L_ChebyRational) .*
            (sqrt.(energies[1+N_energy_unit:end]) .+ sqrt(L_ChebyRational)) .^ 2,
            #(0.5 / L_ChebyRational) .*
            #(energies[1+N_energy_unit:end] .+ L_ChebyRational) .^ 2,
            neumann,
            dirichlet,
            int_ChebyTn(N_grid),
            partial_int_ChebyTn(Float64(x_alpha), N_energy_quad),
            euler_maclaurin_derivatives(
                x_alpha,
                L_ChebyRational,
                big(N_energy_quad),
                big(K_deriv),
            ),
            diff(N_grid, 1),
            diff(N_grid, 2),
            sconv(N_grid, 1) * sconv(N_grid, 0),
            pDCTx,
            use_energy_quadrature ? pDCTe : pDCTx,
        )
    end
end

struct BilayerParameters
    ls::Float64 # dimensionless S-layer thickness (in xi)
    ln::Float64 # dimensionless N-layer thickness (in xi)
    l::Float64 # dimensionless total thickness (in xi)
    Dr::Float64 # dimensionless ratio of diffusivities (DN/DS)
    Nr::Float64 # dimensionless ratio of single-spin electron DOS at fermi level in normal state (N0N/N0S)
    Tr::Float64 # dimensionless ratio of critical temperatures for SS' bilayer (Tc0,S'/Tc0,S)
    xi::Float64
    S_layer::Material
    N_layer::Material
    ss::Bool # true if structure is SS' instead of SN
    function BilayerParameters(S_layer::Material, N_layer::Material)
        ls = S_layer.d / S_layer.xi
        ln = N_layer.d / S_layer.xi
        Dr = N_layer.D / S_layer.D
        Nr = N_layer.N0 / S_layer.N0
        Tr = N_layer.Tc / S_layer.Tc
        return new(
            ls,
            ln,
            ls + ln,
            Dr,
            Nr,
            Tr,
            S_layer.xi,
            S_layer,
            N_layer,
            N_layer.Tc > 0,
        )
    end
end

function int_ChebyTn(N::Int)::Array{Float64}
    int_Tn = (1 .+ (-1) .^ (0:N-1)) ./ (1 .- (0:N-1) .^ 2)
    if N >= 2
        int_Tn[2] = 0
    end
    return int_Tn
end

function partial_int_ChebyTn(x_alpha::Float64, N::Int)::Array{Float64}
    # integral of Chebyshev T polynomials over [x_alpha,1]
    n = 0:N-1
    theta = n .* acos(x_alpha)
    int =
        (1 .- x_alpha .* cos.(theta) .- n .* sqrt(1 - x_alpha^2) .* sin.(theta)) ./
        (1 .- n .^ 2)
    if N > 1
        int[2] = 0.5 - x_alpha^2 / 2
    end
    return int
end

function bernoulli_over_factorial(N_max)::Array{BigFloat}
    Bn = Array{BigFloat}(undef, N_max + 1)
    for n = 0:N_max
        krange = 0:n-1
        if (n > 1) & (n % 2 == 1)
            Bn[n+1] = 0
        else
            Bn[n+1] =
                (n == 0 ? 1 : 0) / factorial(big(n)) -
                sum(Bn[1:n] ./ (n .- krange .+ 1) ./ factorial.(big.(n .- krange)))
        end
    end
    return Bn
end

function bell_terms(Jx_y::Function, K::BigInt, P::BigInt)::Array{BigFloat}
    # incomplete Bell polynomial for chain rule calculation of derivatives of
    # coordinate-transformed Chebyshev T polynomials
    B = zeros(BigFloat, K, P)
    B[1, 1] = 1
    for p = 1:P-1
        for k = 1:K-1
            for i = max(k - p, 0):-1:0
                B[k+1, p+1] += binomial(k - 1, i) * Jx_y(i + 1) * B[k-1-i+1, p-1+1]
            end
        end
    end
    return B
end

function gegenbauer_C(n_max::Int, m_families::Array{Int}, x::BigFloat)::Array{BigFloat}
    # don't really need big float, but might as well do full-precision since
    # it will get promoted in dyk_Tn
    C = zeros(BigFloat, n_max + 1, length(m_families))
    C[1, :] .= 1
    for (mi, m) in enumerate(m_families)
        C[2, mi] = 2 * m * x
        for n = 2:n_max
            C[n+1, mi] =
                2 * x * (n - 1 + m) / n * C[n, mi] - (n + 2 * (m - 1)) / n * C[n-1, mi]
        end
    end
    return C
end

function chebyshev_T(n_max::Int, x::BigFloat)::Array{BigFloat}
    Tn = zeros(BigFloat, n_max + 1)
    Tn[1] = 1
    Tn[2] = x
    for n = 2:n_max
        Tn[n+1] = 2 * x * Tn[n] - Tn[n-1]
    end
    return Tn
end

function dyk_Tn(alpha::BigFloat, Jx_y::Function, N::BigInt, K::BigInt)::Array{BigFloat}
    # kth y derivative of Tn(x(y)) with the y-derivative of the
    # coordinate transformation x(y) determined by Jx_y
    derivatives = zeros(BigFloat, N, K)
    Bkp = bell_terms(Jx_y, K, K)
    Tn = chebyshev_T(Int(N - 1), alpha)
    Cnm = gegenbauer_C(Int(N - 1), collect(0:Int(K)-1), alpha)
    derivatives[:, 1] = Tn
    for n = 1:N-1
        for k = 1:K-1
            for p = 0:min(n, k) # derivatives of Tn(x) of order n or higher are zero
                dxp_Tn =
                    p == 0 ? Tn[n+1] : 2^(p - 1) * n * factorial(p - 1) * Cnm[n-p+1, p+1]
                derivatives[n+1, k+1] += dxp_Tn * Bkp[k+1, p+1]
            end
        end
    end
    return derivatives
end

function dyk_g(alpha::BigFloat, L::Float64, K::BigInt)::Array{BigFloat}
    M = L * (1 + alpha)^2 / (1 - alpha)^2
    Bkp = bell_terms(i -> M^(1 / 2 - i) * prod(1 / 2 .- (0:i-1)), K, K)
    derivatives = zeros(BigFloat, K)
    for k = 1:K
        dyk_r = factorial(k) * (alpha - 1)^(k + 1) / (2 * L)^k
        derivatives[k] = dyk_r * sum(Bkp[k, 1:k])
    end
    return derivatives
end

function euler_maclaurin_derivatives(
    alpha::BigFloat,
    L::Float64,
    N::BigInt,
    K::BigInt,
)::Array{Float64}
    # Matrix which evaluates nonzero derivatives up to order K of
    # Chebyshev T polynomials under the transformation x(y) = (y - L)/(y + L)
    # derivatives are evaluated at the endpoint y = L (x = 0)
    if N == 0
        return [0]
    end
    coord_jacobian = dyk_g(alpha, L, K)
    Jx_y = k -> coord_jacobian[k]
    #rational_jacobian = k -> k == 0 ? alpha : factorial(k) * (alpha - 1)^(k + 1) / (2 * L)^k
    derivatives = dyk_Tn(alpha, Jx_y, N, K)
    bernoulli = bernoulli_over_factorial(K)
    mat = derivatives .* bernoulli[2:end]'
    nonzero_bernoulli = [1; 2:2:K]
    return Float64.(mat[:, nonzero_bernoulli])
end
