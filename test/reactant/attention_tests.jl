include("../shared_testsetup.jl")
include("../reactant_testsetup.jl")

using Reactant, Lux, NNlib, Random
using LuxTestUtils: check_approx

@testset "Reactant MultiHeadAttention" begin
    rng = Random.default_rng()

    @testset "$mode" for (mode, aType, dev, ongpu) in MODES
        if ongpu
            Reactant.set_default_backend("gpu")
        else
            Reactant.set_default_backend("cpu")
        end

        dev = reactant_device(; force=true)
        cdev = cpu_device()

        mha = MultiHeadAttention(4 => 10 => 5; nheads=5)

        q = rand(Float32, (4, 3, 5))
        q_ra = dev(q)
        k = rand(Float32, (4, 3, 5))
        k_ra = dev(k)
        v = rand(Float32, (4, 3, 5))
        v_ra = dev(v)

        ps, st = Lux.setup(rng, mha)
        ps_ra, st_ra = dev((ps, st))

        (y_ra, α_ra), stₙ_ra = @jit mha((q_ra, k_ra, v_ra), ps_ra, st_ra)
        (y, α), stₙ = mha((q, k, v), ps, st)

        @test Array(y_ra) ≈ y atol = 1.0e-2 rtol = 1.0e-2
        @test Array(α_ra) ≈ α atol = 1.0e-2 rtol = 1.0e-2

        @testset "gradient" begin
            (∂q_fd, ∂k_fd, ∂v_fd), ∂ps_fd = ∇sumabs2_reactant_fd(
                mha, (q_ra, k_ra, v_ra), ps_ra, st_ra
            )
            (∂q_ra, ∂k_ra, ∂v_ra), ∂ps_ra = ∇sumabs2_reactant(
                mha, (q_ra, k_ra, v_ra), ps_ra, st_ra
            )
            @test ∂q_ra ≈ ∂q_fd atol = 1.0e-2 rtol = 1.0e-2
            @test ∂k_ra ≈ ∂k_fd atol = 1.0e-2 rtol = 1.0e-2
            @test ∂v_ra ≈ ∂v_fd atol = 1.0e-2 rtol = 1.0e-2
            @test check_approx(∂ps_ra, ∂ps_fd; atol=1.0e-2, rtol=1.0e-2)
        end

        @testset "return_attention_weights=false" begin
            mha_nw = MultiHeadAttention(4 => 10 => 5; nheads=5, return_attention_weights=false)
            ps_nw, st_nw = Lux.setup(rng, mha_nw)
            ps_nw_ra, st_nw_ra = dev((ps_nw, st_nw))

            (y_nw_ra, α_nw_ra), _ = @jit mha_nw((q_ra, k_ra, v_ra), ps_nw_ra, st_nw_ra)
            @test α_nw_ra === nothing
            @test Array(y_nw_ra) ≈ Array(y_ra) atol = 1.0e-2 rtol = 1.0e-2

            hlo = repr(@code_hlo optimize = false mha_nw((q_ra, k_ra, v_ra), ps_nw_ra, st_nw_ra))
            @test occursin("enzymexla.ml.attention", hlo)
        end

        for raw in (false, true)
            @testset "attention_dropout RNG (return_attention_weights=$raw)" begin
                mha_d = MultiHeadAttention(
                    8;
                    nheads=2,
                    attention_dropout_probability=0.2f0,
                    return_attention_weights=raw,
                )
                ps_d, st_d = Lux.setup(rng, mha_d)
                q_d = randn(rng, Float32, 8, 5, 2)
                ps_d_ra, st_d_ra, q_d_ra = dev((ps_d, st_d, q_d))

                (y1_ra, _), st_d1_ra = @jit mha_d(q_d_ra, ps_d_ra, st_d_ra)
                (y2_ra, _), st_d2_ra = @jit mha_d(q_d_ra, ps_d_ra, st_d1_ra)
                @test st_d1_ra.attention_dropout.rng != st_d_ra.attention_dropout.rng
                @test st_d2_ra.attention_dropout.rng != st_d1_ra.attention_dropout.rng
                @test !(Array(y1_ra) ≈ Array(y2_ra))

                st_d_test_ra = Lux.testmode(st_d_ra)
                (yt1_ra, _), st_d_test1_ra = @jit mha_d(q_d_ra, ps_d_ra, st_d_test_ra)
                (yt2_ra, _), _ = @jit mha_d(q_d_ra, ps_d_ra, st_d_test1_ra)
                @test Array(yt1_ra) ≈ Array(yt2_ra)
            end
        end
    end
end
