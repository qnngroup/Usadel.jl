using Test
using Plots
using LaTeXStrings

@testset verbose = true "UsadelBilayer" begin
    include("numerics.jl")
    include("bcs.jl")
    sleep(5)
end
