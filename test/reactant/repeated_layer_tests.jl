include("../shared_testsetup.jl")
include("../reactant_testsetup.jl")

using Reactant, Lux, Random

@testset "Reactant: RepeatedLayer" begin
    rng = StableRNG(12345)

    @testset "$(mode)" for (mode, atype, dev, ongpu) in MODES
        dev = reactant_device(; force=true)
        Reactant.set_default_backend(ongpu ? "gpu" : "cpu")

        block = Parallel(+, Dense(4 => 4, tanh), Dense(4 => 4))
        model = RepeatedLayer(block; repeats=8, input_injection=true)
        ps, st = Lux.setup(rng, model)
        ps_ra, st_ra = dev((ps, st))

        x = randn(rng, Float32, 4, 3)
        x_ra = dev(x)

        y_ra, _ = @jit model(x_ra, ps_ra, st_ra)
        y, _ = model(x, ps, st)

        @test Array(y_ra) ≈ y atol = 1.0e-4 rtol = 1.0e-2

        hlo = repr(@code_hlo model(x_ra, ps_ra, st_ra))
        @test contains(hlo, "stablehlo.while")
        @test count("stablehlo.tanh", hlo) == 1

        @testset "Shape-changing input_injection" begin
            block_sc = Parallel(vcat, NoOpLayer(), NoOpLayer())
            model_sc = RepeatedLayer(block_sc; repeats=4, input_injection=true)
            ps_sc, st_sc = Lux.setup(rng, model_sc)
            ps_sc_ra, st_sc_ra = dev((ps_sc, st_sc))

            y_sc_ra, _ = @jit model_sc(x_ra, ps_sc_ra, st_sc_ra)
            y_sc, _ = model_sc(x, ps_sc, st_sc)

            @test Array(y_sc_ra) ≈ y_sc atol = 1.0e-4 rtol = 1.0e-2
        end
    end
end
