# structs for configuring materials, stackups, and solver

"""
Struct for storing material properties
"""
struct Material
    N::Float64 # single-spin electron density of states at fermi level in normal state in 1/J/m^3
    D::Float64 # diffusivity in m^2/s
    d::Float64 # thickness in m
    a2F::Vector{Float64} # Eliashberg spectral function (unitless) at frequencies omega
    omega::Vector{Float64} # frequencies omega at which Eliashberg spectral function is sampled in Hz
    @doc """
        function Material(
            n::Float64,
            rho::Float64,
            d::Float64,
            a2F::Vector{Float64},
            omega::Vector{Float64},
        )::Material

    Creates a new material with carrier density `n` in [``{\\rm m}^{-3}``],
    resistivity `rho` in [``\\Omega\\cdot {\\rm m}``], thickness `d` in
    [``{\\rm m}``], and Eliashberg spectral function ``\\alpha^2F(\\omega)``
    with angular frequency ``\\omega`` in [Hz].

    If `a2F` is zero, then material is a normal metal.
    """
    function Material(
        n::Float64,
        rho::Float64,
        d::Float64,
        a2F::Vector{Float64},
        omega::Vector{Float64},
    )
        vf = hbar * (3 * pi * n)^(1 / 3) / me
        l = me * vf / (n * e^2 * rho)
        D = vf * l / 3
        N = 1 / (2 * rho * e^2 * D)

        # solve Eliashberg equations to get Tc
        return new(N, D, d, a2F, omega)
    end
end

"""
Struct for storing properties of a stackup
"""
struct StackupParameters
    #return new(N, D, d, sqrt(hbar * D / (2 * kB * Tc)), N0, Tc, lambda0)
    # all units normalized to xi, Tc of layer with highest Tc
    l::Vector{Float64} # dimensionless thickness of layers (in xi)
    l_tot::Float64 # total thickness of all layers (in xi)
    Dr::Vector{Float64} # dimensionless ratio of diffusivity for each layer
    Nr::Vector{Float64} # dimensionless ratio of single-spin electron DOS at fermi level in normal state for each layer
    Tr::Vector{Float64} # dimensionless ratio of critical temperatures for each layer
    layers::Vector{Material}
    gamma::Vector{Float64}
    is_N::Vector{Bool}
    N_N::Int
    N_S::Int
    N_layer::Int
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
        l_tot = 0.0
        Dr = similar(l)
        Nr = similar(l)
        Tr = similar(l)
        is_N = Vector{Bool}(undef, size(layers, 1))
        num_N = 0
        num_S = 0
        for (li, layer) in enumerate(layers)
            l[li] = layer.d / ref_layer.xi
            l_tot += l[li]
            Dr[li] = layer.D / ref_layer.D
            Nr[li] = layer.N0 / ref_layer.N0
            Tr[li] = layer.Tc / ref_layer.Tc
            is_N[li] = layer.Tc == 0
            num_N += layer.Tc == 0
            num_S += layer.Tc != 0
        end
        return new(l, l_tot, Dr, Nr, Tr, layers, gamma, is_N, num_N, num_S, size(layers, 1))
    end
end

"""
Struct for configuring solver options
"""
struct SolverParameters
    N_grid::Int # number of gridpoints
    N_matsubara::Int # total number of matsubara points to solve at
    use_spectral::Bool # if true, use spectral representation for spatial dimension

    pJFNK::JFNKParameters # parameters for matrix free newton solver

    matsubara_indices::Vector{Float64} # list of matsubara indices. unitspaced if use_energy_quadrature is false, otherwise quadrature points
    matsubara_weights::Vector{Float64} # list of weights for Matsubara sum

    neumann::Array{Vector{Float64}} # derivative of nth Chebyshev T polynomial at endpoints (N_grid)
    dirichlet::Array{Vector{Float64}} # evaluation of nth Chebyshev T polynomial at endpoints (N_grid)

    x_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [-1,1] for N_grid points
    D1::SparseMatrixCSC{Float64,Int} # Ultraspherical differentiation matrix
    D2::SparseMatrixCSC{Float64,Int} # Ultraspherical laplacian (D1*D1)
    S1S0::SparseMatrixCSC{Float64,Int} # Chebyshev T (U0) -> Ultraspherical 2 (U2) conversion matrix
    dct_plan::FFTW.Plan # FFT plan for DCT-1 on spatial coordinates (length N_grid)
    @doc """
        function SolverParameters(
            N_grid::Int,
            N_matsubara::Int,
            pJFNK::JFNKParameters,
            use_spectral::Bool,
            use_energy_quadrature::Bool,
        )

    Constructor for Matsubara self-consistent solver. If `use_quadrature_rule`
    is `true`, then Matsubara sum will be approximated with Monien discrete
    Gauss quadrature. If `false`, then a unit-spaced sum will be used with
    a cutoff of `N_matsubara`.

    Spatial discretization is configured with `N_grid` and `use_spectral`
    options, which set the coarseness and discretization method.
    If `use_spectral` is `true`, then uses ultrasperical spectral
    discretization, otherwise uses a 2nd-order finite-difference scheme.
    """
    function SolverParameters(
        N_grid::Int,
        N_matsubara::Int,
        pJFNK::JFNKParameters,
        use_spectral::Bool,
        use_energy_quadrature::Bool,
    )
        if use_energy_quadrature
            matsubara_indices, matsubara_weights = monien_general(N_matsubara)
        else
            matsubara_weights = ones(N_matsubara)
            matsubara_indices = collect(range(1, N_matsubara, N_matsubara))
        end
        return SolverParameters(
            N_grid,
            N_matsubara,
            pJFNK,
            matsubara_indices,
            matsubara_weights,
            use_spectral,
        )
    end
    # general constructor
    function SolverParameters(
        N_grid::Int,
        N_matsubara::Int,
        pJFNK::JFNKParameters,
        matsubara_indices::Vector{Float64},
        matsubara_weights::Vector{Float64},
        use_spectral::Bool,
    )
        u = rand(Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCTx = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        # boundary conditions
        neumann = [(-1) .^ (1:N_grid) .* (0:N_grid-1) .^ 2, (0:N_grid-1) .^ 2]
        dirichlet = [(-1) .^ (0:N_grid-1), ones(N_grid)]
        return new(
            N_grid,
            N_matsubara,
            use_spectral,
            pJFNK,
            matsubara_indices,
            matsubara_weights,
            neumann,
            dirichlet,
            int_ChebyTn(N_grid),
            diff(N_grid, 1),
            diff(N_grid, 2),
            sconv(N_grid, 1) * sconv(N_grid, 0),
            pDCTx,
        )
    end
end
