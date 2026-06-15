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

__precompile__(true)

module Usadel

using ProgressMeter
using FFTW
using LinearAlgebra
using SparseArrays
using FastGaussQuadrature
using Trapz
using Polynomials
using SparseIR

# fundamental constants
const kB = 1.380649e-23 # J/K
const hbar = 1.054571817e-34 # J*s
const e = 1.602176634e-19 # C
const me = 9.1093837139e-31 # kg

include("numerics.jl")
include("monien.jl")
include("configuration.jl")
include("usadelequations.jl")
include("preconditioner.jl")
include("solverutil.jl")
include("solver.jl")

export Material
export IterativeParameters
export JFNKParameters
export StackupParameters
export SolverParameters

export chebyshev_nodes
export chebyshev_values!
export chebyshev_coeffs!
export split_thetahat
export split_deltahat
export split_uhat
export generate_uhat!
export solve_usadel_matsubara
export solve_usadel_realaxis
export calculate_current

# plotting methods (defined in ext/UsadelPlot.jl)
function plot_f_uhat!() end
function plot_def_f_theta() end
function plot_def_f_chi() end
function plot_def_f_delta() end
function plot_def_f_phi() end
function plot_def_f_phase_diff() end
function plot_def_f_dos() end
function plot_def_f_pairpot() end
function plot_def_f_matsubara_summand() end
function plot_def_f_j_energy() end
function plot_def_f_j_total() end
function plot_jq!() end
function plot_jdphi!() end
function color_energies() end
function color_coordinates() end
function plot_theta_reax() end
export plot_f_uhat!
export plot_def_f_theta
export plot_def_f_chi
export plot_def_f_delta
export plot_def_f_phi
export plot_def_f_phase_diff
export plot_def_f_dos
export plot_def_f_pairpot
export plot_def_f_matsubara_summand
export plot_def_f_j_energy
export plot_def_f_j_total
export plot_jq!
export plot_jdphi!
export color_energies
export color_coordinates
export plot_theta_reax

end
