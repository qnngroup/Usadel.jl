using Test

@testset verbose = true "Usadel" begin
    #include("numerics.jl")
    #include("usadelequations.jl")
    include("solver.jl")
    #include("plot.jl")
end
