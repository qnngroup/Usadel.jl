using Test

@testset verbose = true "Usadel" begin
    include("numerics.jl")
    include("solver.jl")
    #include("plot.jl")
end
