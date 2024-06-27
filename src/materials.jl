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
    N_energy_int::Int # number of quadrature points for estimating integral of Euler-Maclaurin formula
    N_energy_deriv::Int # number of quadrature points for estimating derivative terms
    N_energy::Int # total number of quadrature points (ordering is int, then deriv)
    use_spectral::Bool # if true, use spectral representation for spatial dimension
    use_energy_quadrature::Bool # if true, use Euler-Maclaurin formula with modified Clenshaw-Curtis quadrature to approximate infinite Matsubara sum

    pJFNK::JFNKParameters # parameters for matrix free newton solver

    complex_theta::Bool # if true, treat theta as complex and use imaginary energy
    energies::Vector{Float64} # list of energies. unitspaced if use_energy_quadrature is false, otherwise integral quadrature points first, then derivative quadrature points

    L_ChebyRational::Float64 # scaling parameter for Clenshaw-Curtis quadrature with Chebyshev Rational basis functions
    M_ChebyT::Float64 # scaling parameter for quadrature points for derivative approximation

    neumann::Array{Float64} # derivative of nth Chebyshev T polynomial at endpoints
    dirichlet::Array{Float64} # evaluation of nth Chebyshev T polynomial at endpoints
    x_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [-1,1] for N_grid points
    e_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [-1,1] for N_energy_int points
    e_deriv_Tn::Array{Float64} # derivatives of nth Chebyshev T polynomials for N_energy_deriv points
    D1::SparseMatrixCSC{Float64,Int} # Ultraspherical differentiation matrix
    D2::SparseMatrixCSC{Float64,Int} # Ultraspherical laplacian (D1*D1)
    S1S0::SparseMatrixCSC{Float64,Int} # Chebyshev T (U0) -> Ultraspherical 2 (U2) conversion matrix
    x_dct_plan::FFTW.Plan # FFT plan for DCT-1 on spatial coordinates (length N_grid)
    ederiv_dct_plan::FFTW.Plan # FFT plan for DCT-1 on energy coordinates (length N_energy_deriv)
    eint_dct_plan::FFTW.Plan # FFT plans for DCT-2 (value->coeff) on energy coordinates (length N_energy_int)
    # constructor for complex_theta
    function SolverParameters(
        N_grid::Int,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        use_spectral::Bool,
    )
        return SolverParameters(
            N_grid,
            1,
            1,
            length(energies),
            pJFNK,
            energies,
            true,
            use_spectral,
            false,
            0.0,
            0.0,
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
            1,
            1,
            N_energy,
            pJFNK,
            Float64.(collect(0:N_energy-1)),
            false,
            use_spectral,
            false,
            0.0,
            0.0,
        )
    end
    # constructor for energy quadrature
    function SolverParameters(
        N_grid::Int,
        N_energy_int::Int,
        N_energy_deriv::Int,
        pJFNK::JFNKParameters,
        use_spectral::Bool,
    )
        N_energy = N_energy_int + N_energy_deriv
        L_ChebyRational = 1.0
        M_ChebyT = 4.0#1.0 * N_energy_deriv#1000.0#1.0 * N_energy_deriv
        energies_int =
            L_ChebyRational .*
            (cot.(pi / (2 * N_energy_int) .* ((0:N_energy_int-1) .+ 0.5))) .^ 2
        energies_deriv =
            (M_ChebyT / 2) .* (cos.(pi / (N_energy_deriv - 1) .* (0:N_energy_deriv-1)) .+ 1)
        energies = [energies_int; energies_deriv]
        return SolverParameters(
            N_grid,
            N_energy_int,
            N_energy_deriv,
            N_energy,
            pJFNK,
            energies,
            false,
            use_spectral,
            true,
            L_ChebyRational,
            M_ChebyT,
        )
    end
    # general constructor
    function SolverParameters(
        N_grid::Int,
        N_energy_int::Int,
        N_energy_deriv::Int,
        N_energy::Int,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        complex_theta::Bool,
        use_spectral::Bool,
        use_energy_quadrature::Bool,
        L_ChebyRational::Float64,
        M_ChebyT::Float64,
    )
        u = rand(complex_theta ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCTx = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        if use_energy_quadrature
            u = rand(Float64, N_energy_deriv)
            pDCTederiv = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
            u = rand(Float64, N_energy_int)
            # DCT-II (value -> coeff)
            pDCTeint = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)
        end
        neumann = [(-1) .^ (1:N_grid) .* (0:N_grid-1) .^ 2 (0:N_grid-1) .^ 2]'
        dirichlet = [(-1) .^ (0:N_grid-1) ones(N_grid)]'
        return new(
            N_grid,
            N_energy_int,
            N_energy_deriv,
            N_energy,
            use_spectral,
            use_energy_quadrature,
            pJFNK,
            complex_theta,
            energies,
            L_ChebyRational,
            M_ChebyT,
            neumann,
            dirichlet,
            int_ChebyTn(N_grid),
            int_ChebyTn(N_energy_int),
            #(2 / M_ChebyT) .^ (0:N_energy_deriv-1) .*
            Float64.(deriv_ChebyTn(M_ChebyT, N_energy_deriv)),
            diff(N_grid, 1),
            diff(N_grid, 2),
            sconv(N_grid, 1) * sconv(N_grid, 0),
            pDCTx,
            use_energy_quadrature ? pDCTederiv : pDCTx,
            use_energy_quadrature ? pDCTeint : pDCTx,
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

function int_ChebyTn_sqrt1n(N::Int)::Array{Float64}
    int_Tn_sqrt1n = (-1) .^ (1:N) .* (2 * sqrt(2)) ./ ((2 .* (0:N-1)) .^ 2 .- 1)
    return int_Tn_sqrt1n
end

function deriv_ChebyTn(M::Float64, N::Int)::Array{BigFloat}
    bernoulli_num = bernoulli_over_factorial(N)
    dk_Tn = zeros(BigFloat, N, N)
    for k = 0:N-1
        for n = 0:N-1
            dk_Tn[k+1, n+1] = (-1)^(k + n) * bernoulli_num[k+2]
            for l = 0:k-1
                dk_Tn[k+1, n+1] *= big(2 / M) * big(n^2 - l^2) / big(2 * l + 1)
            end
        end
    end
    return dk_Tn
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

function rational_jacobian(N::BigInt)::BigFloat
    # assumes L = 1
    return N == 0 ? 0 : factorial(N) * (-1)^(N + 1) / 2^(N)
end

function bell_term(x::Function, k::BigInt, p::BigInt)::BigFloat
    if k == 0
        return p == 0 ? 1 : 0
    elseif p == 0
        return 0
    end
    s = 0
    for i = 0:k-p
        s += binomial(k - 1, i) * x(i + 1) * bell_term(x, k - 1 - i, p - 1)
    end
    return s
end

function bell_term_array(x::Function, K::BigInt, P::BigInt)::Array{BigFloat}
    B = zeros(BigFloat, K, P)
    B[1, 1] = 1
    for p = 1:P-1
        for k = 1:K-1
            for i = max(k - p, 0):-1:0
                B[k+1, p+1] += binomial(k - 1, i) * x(i + 1) * B[k-1-i+1, p-1+1]
            end
        end
    end
    return B
end

function dyk_Tn(x::Function, N::BigInt, K::BigInt)::Array{BigFloat}
    derivatives = zeros(BigFloat, N, K)
    Bkp = bell_term_array(x, K, K)
    tnp_list = [1 0 -1 0]
    derivatives[:, 1] = tnp_list[((0:N-1).%4).+1]
    for n = 1:N-1
        for k = 1:K-1
            for p = 0:min(n, k) # derivatives of Tn(x) of order n or higher are zero
                if (n - p) % 2 == 0
                    m = Int((n - p) / 2)
                    # pth x-derivative of Tn(x)
                    tnp =
                        p == 0 ? tnp_list[(p%4)+1] :
                        2.0^(p - 1) * n * factorial(p - 1) * (-1)^m
                    for q = 0:m-1
                        tnp *= (p + q) / (q + 1)
                    end
                    derivatives[n+1, k+1] += tnp * Bkp[k+1, p+1]
                end
            end
        end
    end
    return derivatives
end

function euler_maclaurin_derivatives(N::BigInt, K::BigInt)::Array{BigFloat}
    derivatives = dyk_Tn(rational_jacobian, N, K)
    bernoulli = bernoulli_over_factorial(K)
    return derivatives .* bernoulli[2:end]'
end
