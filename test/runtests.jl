using Test

docs = ["quickstart.jl", "vortex.jl", "jj.jl"]

@testset verbose = true "Usadel" begin
    include("numerics.jl")
    include("usadelequations.jl")
    include("solver.jl")
    @testset verbose = true "docs" begin
        for doc in docs
            @testset verbose = true "$doc" begin
                include(joinpath(@__DIR__, "..", "examples", doc))
            end
        end
    end
    #include("plot.jl")
end
