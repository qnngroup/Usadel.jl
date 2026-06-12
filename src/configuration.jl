# Usadel.jl
# Copyright (C) 2025  Reed Foster
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Struct for storing material properties

# Fields

  - `n::Float64` - carrier density [``{\\rm m}^{-3}``]
  - `rho::Float64` - resitivity [``\\Omega\\cdot {\\rm m}``]
  - `d::Float64` - thickness [``{\\rm m}``]
  - `D::Float64` - diffusivity [``{\\rm m}^2\\cdot {\\rm s}^{-1}``]
  - `vf::Float64` - fermi velocity [``{\\rm m}\\cdot {\\rm s}^{-1}``]
  - `xi::Float64` - coherence length [``{\\rm m}``]
  - `N0::Float64` - single-spin electron density of states at fermi level in normal state [``{\\rm J}^{-1}\\cdot{\\rm m}^{-3}``]
  - `Tc::Float64` - critical temperature [``{\\rm K}``]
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

all units normalized to ``\\xi``, ``D``, ``T_c`` of layer with highest ``T_c``.

# Fields

  - `l::Vector{Float64}` - dimensionless thickness of layers [``\\xi``]
  - `l_tot::Float64` - total thickness of all layers [``\\xi``]
  - `Dr::Vector{Float64}` - dimensionless ratio of diffusivity ``D`` for each layer
  - `Nr::Vector{Float64}` - dimensionless ratio of single-spin electron DOS ``N`` at fermi level in normal state for each layer
  - `Tr::Vector{Float64}` - dimensionless ratio of critical temperatures ``T_c`` for each layer
  - `layers::Vector{Material}` - each `Material`
  - `gamma::Vector{Float64}` - unitless boundary transparency for each interface, equal to ``8\\pi\\sigma\\mathcal{R}_q/k_{F}^2``.
  - `Z::Vector{Float64}` - [Blonder-Tinkham-Klapwijk](https://doi.org/10.1103/PhysRevB.25.4515) parameter characterizing height of energy barrier between layers.
  - `kf_ratio::Vector{Float64}` - ratio of ``k_F`` between layers, at most unity.
    Normalized to mean Fermi velocity on either side of interface.
  - `is_N::Vector{Bool}` - whether or not each layer is a normal metal (``T_c = 0``)
  - `num_N::Int` - number of N layers
  - `num_S::Int` - number of S layers
  - `num_layer::Int` - number of layers
  - `jdir::Symbol` - direction of current flow `:normal` or `:inplane`
"""
struct StackupParameters
    # all units normalized to xi, Tc of layer with highest Tc
    l::Vector{Float64}
    l_tot::Float64
    Dr::Vector{Float64}
    Nr::Vector{Float64}
    Tr::Vector{Float64}
    layers::Vector{Material}
    gamma::Vector{Float64}
    Z::Vector{Float64}
    kf_ratio::Vector{Float64}
    is_N::Vector{Bool}
    num_N::Int
    num_S::Int
    num_layer::Int
    jdir::Symbol
    @doc """
        function StackupParameters(
            layer::Material,
            jdir::Symbol,
        )::StackupParameters

    Creates a new stackup with a single layer specified by the
    `::Material` `layer`.
    """
    function StackupParameters(layer::Material, jdir::Symbol)
        return StackupParameters([layer], [0.0], jdir)
    end

    @doc """
        function StackupParameters(
            layers::Vector{Material},
            jdir::Symbol,
        )::StackupParameters

    Creates a new instance with materials in `layers` vector with zero interfacial
    energy barrier (corresponding to `U_0 = 0`).

    `jdir` sets the direction of current flow relative to the interfaces between
    layers, either `:inplane` (for a bilayer) or `:normal` (for a junction).
    """
    function StackupParameters(layers::Vector{Material}, jdir::Symbol)
        return StackupParameters(layers, repeat([0.0], size(layers, 1)), jdir)
    end

    @doc """
        function StackupParameters(
            layers::Vector{Material},
            U_0::Vector{Float64},
            jdir::Symbol,
        )::StackupParameters

    Creates a new instance with materials in `layers` vector with interfacial
    energy barrier(s) specified by the `U_0` vector. `U_0` is in units of J*m
    and is the product of the potential barrier height and thickness.
    For a perfect interface, set `U_0 = 0`.

    `jdir` sets the direction of current flow relative to the interfaces between
    layers, either `:inplane` (for a bilayer) or `:normal` (for a junction).
    """
    function StackupParameters(layers::Vector{Material}, U_0::Vector{Float64}, jdir::Symbol)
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
            if isinf(layer.d) & (li != 1) & (li != size(layers, 1))
                error("infinite-thickness layer only allowed at ends of structure")
            end
            if isinf(layer.d) & (size(layers, 1) == 1)
                error("single layer of infinite thickness not yet supported")
            end
            l[li] = layer.d / ref_layer.xi
            l_tot += l[li]
            Dr[li] = layer.D / ref_layer.D
            Nr[li] = layer.N0 / ref_layer.N0
            Tr[li] = layer.Tc / ref_layer.Tc
            is_N[li] = layer.Tc == 0
            num_N += layer.Tc == 0
            num_S += layer.Tc != 0
        end
        Gq = 2 * e^2 / (2 * pi * hbar) # conductance quantum
        # calculate Z, gamma, kf_ratio
        Z = Vector{Float64}(undef, size(layers, 1)-1)
        gamma = Vector{Float64}(undef, size(layers, 1)-1)
        kf_ratio = Vector{Float64}(undef, size(layers, 1)-1)
        for (li, layer) in enumerate(layers)
            if li > size(layers, 1) - 1
                continue
            end
            Z[li] = U_0[li]/(hbar * sqrt(layers[li].vf * layers[li+1].vf))
            kf_ratio[li] = layers[li].vf/layers[li+1].vf
            if kf_ratio[li] > 1
                kf_ratio[li] = 1/kf_ratio[li]
            end
            kf1 = me * layers[li].vf / hbar
            kf2 = me * layers[li+1].vf / hbar
            gamma[li] = 8 * pi / (Gq * layers[li].rho * kf1 * kf2 * ref_layer.xi)
        end
        return new(
            l,
            l_tot,
            Dr,
            Nr,
            Tr,
            layers,
            gamma,
            Z,
            kf_ratio,
            is_N,
            num_N,
            num_S,
            size(layers, 1),
            jdir,
        )
    end
end

"""
    function _unit_space_setup(
        N_energy::Int,
    )::Tuple{Vector{Float64}, Vector{Float64}}

Set up unit-spaced "quadrature" for naive truncated Matsubara sum.
"""

function _unit_space_setup(N_energy::Int)::Tuple{Vector{Float64},Vector{Float64}}
    matsubara_weights = ones(N_energy)
    energies = collect(range(1, N_energy, N_energy))
    return energies, matsubara_weights
end

"""
    function _exp_prune_setup(
        N_energy::Int,
    )::Tuple{Vector{Float64}, Vector{Float64}}

Set up exponentially-pruned Matsubara quadrature. Weighting is
determined heuristically to roughly match Monien weights/abscissae.
"""
function _exp_prune_setup(
    N_energy::Int,
    N_max::Float64,
)::Tuple{Vector{Float64},Vector{Float64}}
    energies = ones(N_energy)
    matsubara_weights = ones(N_energy)
    for i = 2:N_energy
        dN = Int(round(exp((i - 1) / N_max)))
        energies[i] = energies[i-1] + dN
        if i + 1 <= N_energy
            matsubara_weights[i+1] = dN^1.5
        end
    end
    return energies, matsubara_weights
end

"""
    function _sparse_ir_est_accuracy(
        N_energy::Int,
        accuracy_init::Float64,
    )::Tuple{SparseIR.FiniteTempBasis{Fermionic},Float64}

Estimate required accuracy for N-point basis. This is required
to do a fair comparison between SparseIR sparse Matsubara sampling
and other imaginary axis techniques.
"""
function _sparse_ir_est_accuracy(
    N_energy::Int,
    accuracy_init::Float64,
)::Tuple{SparseIR.FiniteTempBasis{Fermionic},Float64}
    # search for required accuracy to get N points
    # runtime should be dominated by the final basis calculation
    accuracy = accuracy_init
    k = 1
    beta = 1
    # heuristic
    wmax = 10 * N_energy^2
    local ir_basis
    while k < 20
        ir_basis = SparseIR.FiniteTempBasis{Fermionic}(
            beta,
            wmax,
            accuracy;
            max_size = 2 * N_energy,
        )
        if size(ir_basis.u, 1) < 2 * N_energy
            accuracy /= 10
        else
            break
        end
        k = k + 1
    end
    if size(ir_basis.u, 1) < 2 * N_energy
        error("failed to construct ir_basis with enough terms, got $(ir_basis)")
    end
    return ir_basis, accuracy
end

"""
    function _sparse_ir_setup(
        sparse_ir::SparseIR.FiniteTempBasis{Fermionic},
    )::Tuple{SparseIR.MatsubaraSampling, Vector{Float64}, Vector{Float64}}

Set up Sparse-IR quadrature. Uses orthogonal polynomial representation
on imaginary axis. Must call [`_sparse_ir_est_accuracy`](@ref) first
to get `sparse_ir` basis.
"""
function _sparse_ir_setup(
    ir_basis::SparseIR.FiniteTempBasis{Fermionic},
)::Tuple{SparseIR.MatsubaraSampling,Vector{Float64},Vector{Float64}}
    beta = 1
    matsubara_sampling = SparseIR.MatsubaraSampling(ir_basis; positive_only = true)
    energies = (Int.(matsubara_sampling.sampling_points) .+ 1) / 2
    matsubara_weights = beta / 2 * ir_basis.u.(0)
    return matsubara_sampling, energies, matsubara_weights
end

"""
    function _tn_quadrature_setup(
        N_angle::Int
    )::Tuple{Vector{Float64}, Vector{Float64}}

Set up quadrature rule for performing angular average in Tanaka Nazarov boundary condition.
Since integrand is symmetric with respect to ``\\phi = 0``, we can construct a quadrature
rule for twice as many points and only use half of them to get higher accuracy than just naively rescaling the interval ``[-1,1]`` to ``[-pi/2, pi/2]``.
Map half of Gauss-Legendre quadrature interval ``[0,1]`` to ``[0, pi/2]`` and
scale weights accordingly.
"""
function _tn_quadrature_setup(N_angle::Int)::Tuple{Vector{Float64},Vector{Float64}}
    x, w = gausslegendre(2 * N_angle + 1)
    tn_angles = x[(N_angle+1):end] * (pi / 2)
    tn_weights = w[(N_angle+1):end] * (pi / 2)
    # divide center weight by 2
    tn_weights[1] /= 2
    return tn_weights, tn_angles
end

"""
Struct for configuring solver options

# Fields

  - `N_grid::Int` - number of gridpoints
  - `N_energy::Int` - total number of energies to solve at
  - `N_angle::Int` - number of quadrature points for Tanaka Nazarov boundary condition angular average
  - `use_spectral::Bool` - if true, use spectral representation for spatial dimension
  - `pJFNK::JFNKParameters` - parameters for matrix free newton solver
  - `realaxis::Bool` - if true, treat theta as complex and use imaginary energy
  - `energies::Vector{Float64}` - list of energies. unitspaced if `use_energy_quadrature` is false, otherwise quadrature points
  - `matsubara_weights::Vector{Float64}` - list of weights for Matsubara sum
  - `sum_type::Symbol` - `:monien`, `:monieneven`, `:monienfrac`, `:unitspace`, `:expprune`, or `:sparseir`
  - `tn_weights::Vector{Float64}` - clenshaw curtis weights, rescaled based on coordinate mapping
  - `tn_angles::Vector{Float64}` - clenshaw curtis abscissae, mapped from [-1,1] to [0, pi/2]
  - `matsubara_sampling::Union{SparseIR.MatsubaraSampling,Int}` - sampling for sparseir quadrature. Union type to make it easy to define for other quadrature methods.
  - `neumann::Array{Vector{Float64}}` - derivative of nth Chebyshev T polynomial at endpoints.
  - `dirichlet::Array{Vector{Float64}}` - evaluation of nth Chebyshev T polynomial at endpoints.
  - `bc_idx::Tuple{Int,Int} ` - indices for boundary conditions (last two rows of each submatrix for ultraspherical, first and last for finite difference)
  - `x_int_Tn::Array{Float64}` - integral of nth Chebyshev T polynomial from ``[-1,1]`` for `N_grid` points
  - `D1::SparseMatrixCSC{Float64,Int}` - Ultraspherical differentiation matrix
  - `D1rc::SparseMatrixCSC{Float64,Int}` - D1 with chain rule for Rational Chebyshev coordinate remapping
  - `D2::SparseMatrixCSC{Float64,Int}` - Ultraspherical laplacian
  - `D2rc::SparseMatrixCSC{Float64,Int}` - D2 with chain rule for Rational Chebyshev coordinate remapping
  - `S0::SparseMatrixCSC{Float64,Int}` - Chebyshev T (C0) -> Ultraspherical 1 (C1) conversion matrix
  - `S1::SparseMatrixCSC{Float64,Int}` - Ultraspherical 1 (C1) -> Ultraspherical 2 (C2) conversion matrix
  - `S1S0::SparseMatrixCSC{Float64,Int}` - Chebyshev T (C0) -> Ultraspherical 2 (C2) conversion matrix
  - `luS0::SparseArrays.UMFPACK.UmfpackLU{Float64,Int64}` - LU factors of S0
  - `luS1::SparseArrays.UMFPACK.UmfpackLU{Float64,Int64}` - LU factors of S1
  - `luS1S0::SparseArrays.UMFPACK.UmfpackLU{Float64,Int64}` - LU factors of S1S0
  - `dct_g2c::Union{FFTW.Plan,Int}` - FFT plan for DCT-II on spatial coordinates (length `N_grid`). Union to allow reuse of code for finite-difference
  - `dct_c2g::Union{FFTW.Plan,Int}` - FFT plan for DCT-III on spatial coordinates (length `N_grid`). Union to allow reuse of code for finite-difference
"""
struct SolverParameters
    N_grid::Int # number of gridpoints
    N_energy::Int # total number of energies to solve at
    N_angle::Int # number of quadrature points for tanaka nazarov angle average
    use_spectral::Bool # if true, use spectral representation for spatial dimension

    pJFNK::JFNKParameters # parameters for matrix free newton solver

    realaxis::Bool # if true, treat theta as complex and use imaginary energy
    energies::Vector{Float64} # list of energies. unitspaced if use_energy_quadrature is false, otherwise quadrature points
    matsubara_weights::Vector{Float64} # list of weights for Matsubara sum
    sum_type::Symbol # :monien, :monieneven, :monienfrac, :unitspace, :expprune, or :sparseir
    # tanaka nazarov boundary conditions, clenshaw curtis quadrature
    tn_weights::Vector{Float64} # clenshaw curtis weights, rescaled based on coordinate mapping
    tn_angles::Vector{Float64} # clenshaw curtis abscissae, mapped from [-1,1] to [0, pi/2]
    # sampling for sparseir quadrature
    # Union type to make it easy to define for other quadrature methods
    matsubara_sampling::Union{SparseIR.MatsubaraSampling,Int}

    neumann::Array{Vector{Float64}} # derivative of nth Chebyshev T polynomial at endpoints (N_grid)
    dirichlet::Array{Vector{Float64}} # evaluation of nth Chebyshev T polynomial at endpoints (N_grid)

    bc_idx::Tuple{Int,Int}  # indices for boundary conditions (last two rows
    # of each submatrix for ultraspherical, first and
    # last for finite difference)

    x_int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial from [-1,1] for N_grid points
    D1::SparseMatrixCSC{Float64,Int} # Ultraspherical differentiation matrix
    D1rc::SparseMatrixCSC{Float64,Int} # D1 with chain rule for Rational Chebyshev coordinate remapping
    D2::SparseMatrixCSC{Float64,Int} # Ultraspherical laplacian
    D2rc::SparseMatrixCSC{Float64,Int} # D2 with chain rule for Rational Chebyshev coordinate remapping
    S0::SparseMatrixCSC{Float64,Int} # Chebyshev T (C0) -> Ultraspherical 1 (C1) conversion matrix
    S1::SparseMatrixCSC{Float64,Int} # Ultraspherical 1 (C1) -> Ultraspherical 2 (C2) conversion matrix
    S1S0::SparseMatrixCSC{Float64,Int} # Chebyshev T (C0) -> Ultraspherical 2 (C2) conversion matrix
    luS0::SparseArrays.UMFPACK.UmfpackLU{Float64,Int64} # LU factors of S0
    luS1::SparseArrays.UMFPACK.UmfpackLU{Float64,Int64} # LU factors of S1
    luS1S0::SparseArrays.UMFPACK.UmfpackLU{Float64,Int64} # LU factors of S1S0
    # separate DCT plans for grid<->coeff transforms. They're identical on extrema grid,
    # but for roots grid it's necessary to distinguish them. Type is overloaded to allow
    # same code to run for ultraspherical finite basis and finite difference discretizations
    dct_g2c::Union{FFTW.Plan,Int} # FFT plan for DCT-II on spatial coordinates (length N_grid)
    dct_c2g::Union{FFTW.Plan,Int} # FFT plan for DCT-III on spatial coordinates (length N_grid)
    @doc """
        function SolverParameters(
            pSolver::SolverParameters,
            energies::Vector{Float64},
        )::SolverParameters

    Constructor for real-frequency solver.
    Specify desired energies ``E`` to solve over with `energies`.

    Uses settings of existing solver `pSolver`

    """
    function SolverParameters(pSolver::SolverParameters, energies::Vector{Float64})
        dct_g2c = pSolver.dct_g2c
        dct_c2g = pSolver.dct_c2g
        if (!pSolver.realaxis) & (pSolver.use_spectral)
            u = rand(ComplexF64, pSolver.N_grid)
            # https://www.fftw.org/fftw3_doc/Planner-Flags.html
            dct_g2c = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)
            dct_c2g = FFTW.plan_r2r!(u, FFTW.REDFT01, 1, flags = FFTW.EXHAUSTIVE)
        end
        return new(
            pSolver.N_grid,
            length(energies),
            pSolver.N_angle,
            pSolver.use_spectral,
            pSolver.pJFNK,
            true,
            energies,
            pSolver.matsubara_weights,
            pSolver.sum_type,
            pSolver.tn_weights,
            pSolver.tn_angles,
            pSolver.matsubara_sampling,
            pSolver.neumann,
            pSolver.dirichlet,
            pSolver.bc_idx,
            pSolver.x_int_Tn,
            pSolver.D1,
            pSolver.D1rc,
            pSolver.D2,
            pSolver.D2rc,
            pSolver.S0,
            pSolver.S1,
            pSolver.S1S0,
            pSolver.luS0,
            pSolver.luS1,
            pSolver.luS1S0,
            dct_g2c,
            dct_c2g,
        )
    end
    @doc """
        function SolverParameters(
            N_grid::Int,
            N_energy::Int,
            N_angle::Int,
            pJFNK::JFNKParameters,
            discretization::Symbol,
            quadrature::Symbol,
        )

    Constructor for Matsubara self-consistent solver. If `quadrature` is either
    `:monien`, `:monieneven`, or `:monienfrac`, then Matsubara sum will be
    approximated with Monien discrete Gauss quadrature using the
    [2009 technique](https://doi.org/10.1090/S0025-5718-09-02289-3)
    that works only for summands with asymptotic expansions in even powers of
    ``n^{-1}`` for `:monieneven`, or the more general
    [2016 technique](https://doi.org/10.4171/owr/2015/32) for summands
    that can be expanded in integer powers of ``n^{-1}``. See [`monien_general`](@ref)
    for more details. If `quadrature` is `:unitspace`, then use a evenly-spaced sum
    with a cutoff of `N_energy`. For `quadrature = :expprune`, uses exponential pruning
    like that of EPW 

    Spatial discretization is configured with `N_grid` and `discretization`
    options, which set the coarseness and discretization method.
    If `discretization` is `:ultraspherical`, then uses ultrasperical spectral
    discretization. If `discretization` is `:finitedifference`, then uses finite
    difference scheme instead.
    """
    function SolverParameters(
        N_grid::Int,
        N_energy::Int,
        N_angle::Int,
        pJFNK::JFNKParameters,
        discretization::Symbol,
        quadrature::Symbol,
    )
        matsubara_sampling = 1
        if quadrature == :monienfrac
            energies, matsubara_weights = monien_general(N_energy, 1.5, 0.5)
        elseif quadrature == :monien
            energies, matsubara_weights = monien_general(N_energy, 2.0, 1.0)
        elseif quadrature == :monieneven
            energies, matsubara_weights = monien_general(N_energy, 2.0, 2.0)
        elseif quadrature == :unitspace
            energies, matsubara_weights = _unit_space_setup(N_energy)
        elseif quadrature == :expprune
            N_max = monien_general(max(1, Int(round(log(N_energy)))), 2.0, 1.0)[1][end]
            energies, matsubara_weights = _exp_prune_setup(N_energy, N_max)
        elseif quadrature == :sparseir
            ir_basis, _ = _sparse_ir_est_accuracy(N_energy, 1e-2)
            matsubara_sampling, energies, matsubara_weights = _sparse_ir_setup(ir_basis)
        else
            throw(
                ArgumentError(
                    "invalid quadrature: $quadrature, please choose " *
                    "one of :monien, :monieneven, :monienfrac, " *
                    ":unitspace, :expprune, or :sparseir",
                ),
            )
        end
        return SolverParameters(
            N_grid,
            N_energy,
            N_angle,
            pJFNK,
            energies,
            matsubara_sampling,
            matsubara_weights,
            quadrature,
            false,
            discretization,
        )
    end
    # general constructor
    function SolverParameters(
        N_grid::Int,
        N_energy::Int,
        N_angle::Int,
        pJFNK::JFNKParameters,
        energies::Vector{Float64},
        matsubara_sampling::Union{SparseIR.MatsubaraSampling,Int},
        matsubara_weights::Vector{Float64},
        sum_type::Symbol,
        realaxis::Bool,
        discretization::Symbol,
    )
        if (discretization == :ultraspherical) | (discretization == :finitedifference)
            use_spectral = discretization == :ultraspherical ? true : false
        else
            throw(ArgumentError("invalid discretization: $discretization"))
        end
        tn_weights, tn_angles = _tn_quadrature_setup(N_angle)
        # define operators for ultraspherical spectral method
        if use_spectral
            u = rand(realaxis ? ComplexF64 : Float64, N_grid)
            # https://www.fftw.org/fftw3_doc/Planner-Flags.html
            pDCTg2c = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)
            pDCTc2g = FFTW.plan_r2r!(u, FFTW.REDFT01, 1, flags = FFTW.EXHAUSTIVE)
            # boundary conditions based on evaluating Chebyshev polynomials and their
            # first derivative at +/-1
            neumann = [(-1) .^ (1:N_grid) .* (0:(N_grid-1)) .^ 2, (0:(N_grid-1)) .^ 2]
            dirichlet = [(-1) .^ (0:(N_grid-1)), ones(N_grid)]
            # derivative operators
            D1 = diff(N_grid, 1)
            D2 = diff(N_grid, 2)
            # conversion operators
            S0 = sconv(N_grid, 0)
            S1 = sconv(N_grid, 1)
            S1S0 = S1 * S0
            # multiplication operators for Rational Chebyshev coordinate transformation
            # here we assume L = 1 for x = (z-L)/(z+L) mapping, which should be reasonable
            # since z is normalized in units of xi, so the unknowns should vary over that
            # length scale.
            x_n = chebyshev_nodes(N_grid)
            md4 = 0.25(x_n .- 1) .^ 4
            md3 = 0.5(x_n .- 1) .^ 3
            md2 = 0.5(x_n .- 1) .^ 2
            chebyshev_coeffs!(md4, pDCTg2c)
            chebyshev_coeffs!(md3, pDCTg2c)
            chebyshev_coeffs!(md2, pDCTg2c)
            D1rc = mult(md2, 3, 1) * diff(N_grid, 1)
            D2rc =
                mult(md4, 5, 2) * diff(N_grid, 2) +
                sconv(N_grid, 1) * mult(md3, 4, 1) * diff(N_grid, 1)
            # boundary condition indices
            bc_idx = (N_grid - 1, N_grid)
        else
            # chebyshev_coeffs! and chebyshev_values! use type dispatch to either compute
            # a Chebyshev transform or do nothing. When the second argument is of type FFTW.Plan,
            # a transform is performed. When it is of type SparseMatrixCSC, nothing is done.
            # This allows the same code to operate on both finite basis and finite difference
            # representation.
            pDCTg2c = 1
            pDCTc2g = 1
            # forward and backward finite difference formulas
            # https://en.wikipedia.org/wiki/Finite_difference_coefficient
            neumann =
                (N_grid - 1) / 2 .*
                [[-1.5; 2; -0.5; zeros(N_grid - 3)], [zeros(N_grid - 3); 0.5; -2; 1.5]]
            # divide by 2 to match scaling of Neumann operator for Chebyshev basis
            dirichlet = [[1; zeros(N_grid - 1)], [zeros(N_grid - 1); 1]]
            # derivative operators
            D1 =
                (N_grid - 1) / 2 .* spdiagm(
                    N_grid,
                    N_grid,
                    -1 => -0.5 * ones(N_grid - 1),
                    1 => 0.5 * ones(N_grid - 1),
                )
            # add extra rows at top and bottom with neumann operators
            # these get overwritten by the boundary conditions in most cases,
            # but in the nonlinear diffusion equation for chi, this is important
            # so that repeated application of D1 is still accurate.
            D1[1, 1:3] = (N_grid - 1) / 2 .* [-1.5; 2; -0.5]
            D1[end, (end-2):end] = (N_grid - 1) / 2 .* [0.5; -2; 1.5]
            D2 =
                ((N_grid - 1) / 2)^2 .* spdiagm(
                    N_grid,
                    N_grid,
                    -1 => ones(N_grid - 1),
                    0 => -2 * ones(N_grid),
                    1 => ones(N_grid - 1),
                )
            # add extra rows at top and bottom with second derivative boundary operators
            # this is not particularly useful actually so probably could be removed.
            D2[1, 1:4] = ((N_grid - 1) / 2)^2 .* [2; -5; 4; -1]
            D2[end, (end-3):end] = ((N_grid - 1) / 2)^2 .* [-1; 4; -5; 2]
            # conversion operators (don't do anything for finite difference)
            S0 = sparse(1.0I, N_grid, N_grid)
            S1 = sparse(1.0I, N_grid, N_grid)
            S1S0 = sparse(1.0I, N_grid, N_grid)
            # multiplication operators for Rational Chebyshev coordinate transformation
            # finite difference solver doesn't support infinte-thickness layers, so this doesn't matter
            D1rc = D1
            D2rc = D2
            # boundary condition indices
            bc_idx = (1, N_grid)
        end
        return new(
            N_grid,
            N_energy,
            N_angle,
            use_spectral,
            pJFNK,
            realaxis,
            energies,
            matsubara_weights,
            sum_type,
            tn_weights,
            tn_angles,
            matsubara_sampling,
            neumann,
            dirichlet,
            bc_idx,
            int_ChebyTn(N_grid),
            D1,
            D1rc,
            D2,
            D2rc,
            S0,
            S1,
            S1S0,
            lu(S0),
            lu(S1),
            lu(S1S0),
            pDCTg2c,
            pDCTc2g,
        )
    end
end
