__precompile__(true)

module Usadel

using ProgressMeter
using FFTW
using LinearAlgebra
using SparseArrays
using ArnoldiMethod
using Trapz
using Polynomials
using AMRVW

# fundamental constants
const kB = 1.381e-23 # J/K
const hbar = 1.054571817e-34 # J*s
const e = 1.602e-19 # C
const me = 9.1093e-31 # kg

include("numerics.jl")
include("configuration.jl")
include("usadelequations.jl")
include("solver.jl")

export Material
export IterativeParameters
export JFNKParameters
export StackupParameters
export SolverParameters

export chebyshev_extrema
export chebyshev_roots
export split_thetahat
export split_deltahat
export split_uhat
export generate_uhat!
export solve_usadel_simultaneous
export solve_theta_quasiparticle_energies
export calculate_current

# plotting methods (defined in ext/UsadelPlot.jl)
function plot_theta!() end
function plot_d2_theta!() end
function plot_dos!() end
function plot_iq!() end
export plot_theta!
export plot_d2_theta!
export plot_dos!
export plot_iq!

end
