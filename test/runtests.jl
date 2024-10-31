using Test

@testset verbose = true "UsadelBilayer" begin
    #include("numerics.jl")
    #include("bcs.jl")
    include("sn.jl")
end
