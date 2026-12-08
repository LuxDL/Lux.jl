using NNlib

include("../shared_testsetup.jl")

@testset "MultiHeadAttention" begin
    rng = StableRNG(12345)

    function loss(model, x, ps, st)
        y, α = first(model(x, ps, st))
        return sum(abs2, y) + sum(abs2, α)
    end

    @testset "$mode" for (mode, aType, dev, ongpu) in MODES
        dim, nheads, batch_size, len = 4, 2, 5, 3

        mha = MultiHeadAttention(dim; nheads)

        q = rand(Float32, (dim, len, batch_size)) |> aType
        k = rand(Float32, (dim, len, batch_size)) |> aType
        v = rand(Float32, (dim, len, batch_size)) |> aType

        ps, st = Lux.setup(rng, mha) |> dev

        (y, α), stₙ = mha((q, k, v), ps, st)
        @test y isa aType{Float32,3}
        @test size(y) == (dim, len, batch_size)
        @test α isa aType{Float32,4}
        @test size(α) == (len, len, nheads, batch_size)

        # check that stₙ has all the fields that st has
        @test mha((q, k, v), ps, stₙ)[1][1] ≈ y

        @testset "self-attention" begin
            (y1, α1), stₙ = mha(q, ps, st)
            (y2, α2), stₙ = mha((q, q, q), ps, stₙ)
            @test y1 ≈ y2
            @test α1 ≈ α2
        end

        @testset "key and value are the same" begin
            (y1, α1), stₙ = mha((q, k, k), ps, st)
            (y2, α2), stₙ = mha((q, k), ps, stₙ)
            @test y1 ≈ y2
            @test α1 ≈ α2
        end

        @testset "change dims" begin
            dims = 4 => 10 => 5
            nhead = 5
            mha2 = MultiHeadAttention(dims; nheads)
            ps2, st2 = Lux.setup(rng, mha2) |> dev
            (y2, _), st2ₙ = mha2((q, k, v), ps2, st2)
            @test size(y2) == (dims.second.second, len, batch_size)
        end

        @testset "mask" begin
            mask = NNlib.make_causal_mask(q)
            (y, α), stₙ = mha((q, q, q, mask), ps, st)
            @test all(α[2, 1, :, :] .== 0)
            @test α[:, :, 1, 1] ≈ triu(α[:, :, 1, 1])
        end

        @testset "return_attention_weights=false" begin
            mha_nw = MultiHeadAttention(dim; nheads, return_attention_weights=false)
            ps_nw, st_nw = Lux.setup(rng, mha_nw) |> dev
            (y_nw, α_nw), _ = mha_nw((q, k, v), ps_nw, st_nw)
            @test α_nw === nothing
            @test size(y_nw) == (dim, len, batch_size)
        end

        for raw in (false, true)
            @testset "attention_dropout RNG (return_attention_weights=$raw)" begin
                mha_d = MultiHeadAttention(
                    8;
                    nheads=2,
                    attention_dropout_probability=0.2f0,
                    return_attention_weights=raw,
                )
                ps_d, st_d = Lux.setup(rng, mha_d) |> dev
                q_d = randn(rng, Float32, 8, 5, 2) |> aType
                (y1, _), st_d1 = mha_d(q_d, ps_d, st_d)
                (y2, _), st_d2 = mha_d(q_d, ps_d, st_d1)
                @test st_d1.attention_dropout.rng != st_d.attention_dropout.rng
                @test st_d2.attention_dropout.rng != st_d1.attention_dropout.rng
                @test !(y1 ≈ y2)

                st_d_test = Lux.testmode(st_d)
                (yt1, _), st_d_test1 = mha_d(q_d, ps_d, st_d_test)
                (yt2, _), _ = mha_d(q_d, ps_d, st_d_test1)
                @test yt1 ≈ yt2
            end
        end

        @test_gradients(loss, mha, (q, k, v), ps, st; atol=1.0f-3, rtol=1.0f-3)
    end
end
