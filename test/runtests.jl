using Test

@testset verbose = true "Usadel" begin
    include("numerics.jl")
    include("usadelequations.jl")
    include("solver.jl")
    include(joinpath(@__DIR__, "..", "examples", "quickstart.jl"))
    include(joinpath(@__DIR__, "..", "examples", "vortex.jl"))
    #include("plot.jl")
end
