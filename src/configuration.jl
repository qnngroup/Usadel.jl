# structs for configuring materials, stackups, and solver

"""
Struct for storing material properties
"""
struct Material
    n::Float64 # carrier density /m^3
    rho::Float64 # resitivity Ohm*m
    d::Float64 # thickness in m
    D::Float64 # diffusivity in m^2/s
    vf::Float64 # fermi velocity in m/s
    xi::Float64 # coherence length in m
    N0::Float64 # single-spin electron density of states at fermi level in normal state in 1/J/m^3
    Tc::Float64 # critical temperature in Kelvin
    @doc """
        function Material(
            n::Float64,
            rho::Float64,
            d::Float64,
            Tc::Float64
        )::Material

    Creates a new instance with carrier density `n` in [``{\\rm m}^{-3}``],
    resistivity `rho` in [``\\Omega\\cdot {\\rm m}``], thickness `d` in
    [``{\\rm m}``], and critical temperature `Tc` in [``{\\rm K}``].

    If `Tc` is zero, then the material is assumed to be a normal metal.
    """
    function Material(n::Float64, rho::Float64, d::Float64, Tc::Float64)
        vf = hbar * (3 * pi * n)^(1 / 3) / me
        l = me * vf / (n * e^2 * rho)
        D = vf * l / 3
        N0 = 1 / (2 * rho * e^2 * D)
        return new(n, rho, d, D, vf, sqrt(hbar * D / (2 * kB * Tc)), N0, Tc)
    end
end

"""
Struct for storing properties of a stackup
"""
struct StackupParameters
    # all units normalized to xi, Tc of layer with highest Tc
    l::Vector{Float64} # dimensionless thickness of layers (in xi)
    l_tot::Float64 # total thickness of all layers (in xi)
    l_cumsum::Vector{Float64} # combined thickness of previous layers (in xi)
    Dr::Vector{Float64} # dimensionless ratio of diffusivity for each layer
    Nr::Vector{Float64} # dimensionless ratio of single-spin electron DOS at fermi level in normal state for each layer
    Tr::Any # dimensionless ratio of critical temperatures for each layer at each chebyshev gridpoint
    layers::Vector{Material}
    gamma::Vector{Float64}
    num_layer::Int
    @doc """
        function StackupParameters(
            layers::Vector{Material},
            gamma::Vector{Float64},
        )::StackupParameters

    Creates a new instance with materials in `layers` vector with interfacial
    transparency specified by `gamma` vector. `gamma = 0` is a perfectly
    transparent boundary, and as `gamma` approaches infinity, the boundary
    becomes more insulating (weakend proximity effect).
    """
    function StackupParameters(layers::Vector{Material}, gamma::Vector{Float64})
        ref_layer = layers[argmax(layer.Tc for layer in layers)]
        l = Vector{Float64}(undef, size(layers, 1))
        l_cumsum = similar(l)
        l_tot = 0.0
        Dr = similar(l)
        Nr = similar(l)
        for (li, layer) in enumerate(layers)
            l_cumsum[li] = l_tot
            l[li] = layer.d / ref_layer.xi
            l_tot += l[li]
            delta_Tr = layer.Tc / ref_layer.Tc
            Dr[li] = layer.D / ref_layer.D
            Nr[li] = layer.N0 / ref_layer.N0
        end
        delta_Tr = Vector{Float64}(undef, size(layers, 1) - 1)
        for li = 1:size(delta_Tr, 1)
            delta_Tr[li] = (layers[li+1].Tc - layers[li].Tc) ./ ref_layer.Tc
        end
        Tr =
            x ->
                layers[1].Tc / ref_layer.Tc + sum(
                    0.5 * delta_Tr[li] * (1 + tanh(2 * (x - l_cumsum[li] - l[li]))) for
                    li = 1:size(delta_Tr, 1)
                )
        return new(l, l_tot, l_cumsum, Dr, Nr, Tr, layers, gamma, size(layers, 1))
    end
end

"""
Struct for configuring solver options
"""
struct SolverParameters
    N_grid::Int # number of gridpoints
    N_energy::Int # total number of energies to solve at
    use_spectral::Bool # if true, use spectral representation for spatial dimension

    pJFNK::JFNKParameters # parameters for matrix free newton solver

    complex_theta::Bool # if true, treat theta as complex and use imaginary energy
    energies::Vector{Float64} # list of energies. unitspaced if use_energy_quadrature is false, otherwise quadrature points
    matsubara_weights::Vector{Float64} # list of weights for Matsubara sum

    neumann::Array{Vector{Float64}} # derivative of nth Chebyshev T polynomial at endpoints (N_grid)
    dirichlet::Array{Vector{Float64}} # evaluation of nth Chebyshev T polynomial at endpoints (N_grid)

    x_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [-1,1] for N_grid points
    D1::SparseMatrixCSC{Float64,Int} # Ultraspherical differentiation matrix
    D2::SparseMatrixCSC{Float64,Int} # Ultraspherical laplacian (D1*D1)
    S1S0::SparseMatrixCSC{Float64,Int} # Chebyshev T (U0) -> Ultraspherical 2 (U2) conversion matrix
    # separate DCT plans for theta and delta since delta is always real, but theta can be complex
    x_dct_plan_delta::FFTW.Plan # FFT plan for DCT-1 on spatial coordinates (length N_grid)
    x_dct_plan_theta::FFTW.Plan # FFT plan for DCT-1 on spatial coordinates (length N_grid)
    @doc """
        function SolverParameters(
            N_grid::Int,
            pJFNK::JFNKParameters,
            energies::Vector{Float64},
            use_spectral::Bool,
        )::SolverParameters

    Constructor for quasiparticle energy solver.
    Specify desired energies ``E`` to solve over with `energies`.

    Spatial discretization is configured with `N_grid` and `use_spectral`
    options, which set the coarseness and discretization method.
    If `use_spectral` is `true`, then uses ultrasperical spectral
    discretization, otherwise uses a 2nd-order finite-difference scheme.
    """
    function SolverParameters(
        N_grid::Int,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        use_spectral::Bool,
    )
        return SolverParameters(
            N_grid,
            length(energies),
            pJFNK,
            energies,
            [0.0],
            true,
            use_spectral,
        )
    end
    @doc """
        function SolverParameters(
            N_grid::Int,
            N_energy::Int,
            pJFNK::JFNKParameters,
            use_spectral::Bool,
            use_energy_quadrature::Bool,
        )

    Constructor for Matsubara self-consistent solver. If `use_quadrature_rule`
    is `true`, then Matsubara sum will be approximated with Monien discrete
    Gauss quadrature. If `false`, then a unit-spaced sum will be used with
    a cutoff of `N_energy`.

    Spatial discretization is configured with `N_grid` and `use_spectral`
    options, which set the coarseness and discretization method.
    If `use_spectral` is `true`, then uses ultrasperical spectral
    discretization, otherwise uses a 2nd-order finite-difference scheme.
    """
    function SolverParameters(
        N_grid::Int,
        N_energy::Int,
        pJFNK::JFNKParameters,
        use_spectral::Bool,
        use_energy_quadrature::Bool,
    )
        if use_energy_quadrature
            energies, matsubara_weights = monien_general(N_energy)
        else
            matsubara_weights = ones(N_energy)
            energies = collect(range(1, N_energy, N_energy))
        end
        return SolverParameters(
            N_grid,
            N_energy,
            pJFNK,
            energies,
            matsubara_weights,
            false,
            use_spectral,
        )
    end
    # general constructor
    function SolverParameters(
        N_grid::Int,
        N_energy::Int,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        matsubara_weights::Vector{Float64},
        complex_theta::Bool,
        use_spectral::Bool,
    )
        u = rand(Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCTxDelta = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        u = rand(complex_theta ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCTxTheta = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        # boundary conditions
        neumann = [(-1) .^ (1:N_grid) .* (0:N_grid-1) .^ 2, (0:N_grid-1) .^ 2]
        dirichlet = [(-1) .^ (0:N_grid-1), ones(N_grid)]
        return new(
            N_grid,
            N_energy,
            use_spectral,
            pJFNK,
            complex_theta,
            energies,
            matsubara_weights,
            neumann,
            dirichlet,
            int_ChebyTn(N_grid),
            diff(N_grid, 1),
            diff(N_grid, 2),
            sconv(N_grid, 1) * sconv(N_grid, 0),
            pDCTxDelta,
            pDCTxTheta,
        )
    end
end
