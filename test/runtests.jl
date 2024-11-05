using Test

@testset verbose = true "Usadel" begin
    include("numerics.jl")
    include("bcs.jl")
    include("sn.jl")
end
