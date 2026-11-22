using Usadel
using Plots
gr()
using LaTeXStrings

using SparseArrays

# benchmarking
using LinearAlgebra
using BenchmarkTools
using ProgressMeter

using SparseIR

using FastGaussQuadrature

# saving
using JLD2
using Dates

using Plots.PlotMeasures

include("utilities.jl")
include("benchmark_methods.jl")
include("benchmark_setup.jl")
include("benchmark_combined.jl")
include("quadrature_distribution.jl")
include("chebyshev_convergence.jl")
include("main_fig.jl")
include("spectral_memory.jl")
include("temperature.jl")
include("intro_fig.jl")
include("appendix_fig.jl")
include("clem_fig.jl")
include("tagirov_garcia_transparency.jl")
