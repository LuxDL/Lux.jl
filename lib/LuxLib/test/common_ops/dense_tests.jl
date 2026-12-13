include("../shared_testsetup.jl")

using LuxLib, LuxTestUtils, Random, Test, Zygote, NNlib, StableRNGs
using StaticArrays, JLArrays, ForwardDiff, Enzyme

anonact = x -> x^3

sumabs2dense(args...) = sum(abs2, fused_dense_bias_activation(args...))

function run_dense_testing(Tw, Tx, M, N, hasbias, activation, aType, mode, ongpu)
    rng = StableRNG(1234)

    bias = hasbias ? aType(randn(rng, Tw, M)) : nothing
    w = aType(randn(rng, Tw, M, N))
    x = aType(randn(rng, Tx, N, 3))

    if activation === tanh_fast || activation === tanh || activation === gelu
        bias = bias === nothing ? nothing : (bias .* eltype(bias)(0.001))
        w = w .* eltype(w)(0.001)
        x = x .* eltype(x)(0.001)
    end

    y = fused_dense_bias_activation(activation, w, x, bias)
    y_generic = bias === nothing ? activation.(w * x) : activation.(w * x .+ bias)

    @test y ≈ y_generic
    @test eltype(y) == promote_type(Tw, Tx)

    @test @inferred(fused_dense_bias_activation(activation, w, x, bias)) isa Any
    @jet fused_dense_bias_activation(activation, w, x, bias)

    atol = 1.0f-3
    rtol = 1.0f-3

    @test_gradients(sumabs2dense, activation, w, x, bias; atol, rtol)
end

const ALL_TEST_CONFIGS = vcat(
    [
        ((Float32, Float32), 4, 4, hasbias, act) for hasbias in (true, false),
        act in (identity, tanh, sigmoid_fast, relu)
    ][:],
    [
        ((Float32, Float32), 32, 32, true, relu),
        ((Float32, Float32), 32, 32, false, tanh),
        ((Float32, Float32), 4, 32, true, sigmoid_fast),
        ((Float32, Float32), 32, 4, false, identity),
    ],
    [
        ((Float64, Float64), 4, 4, true, identity),
        ((Float64, Float64), 4, 4, false, relu),
        ((Float64, Float64), 32, 32, true, tanh),
        ((Float64, Float64), 32, 4, false, sigmoid_fast),
    ],
)

@testset "Fused Dense" begin
    @testset "$mode" for (mode, aType, ongpu, fp64) in MODES
        @testset "eltype $Tw x $Tx, size $M x $N, bias $hasbias, activation $activation" for (
            (Tx, Tw), M, N, hasbias, activation
        ) in ALL_TEST_CONFIGS
            !fp64 && (Tx == Float64 || Tw == Float64) && continue
            run_dense_testing(Tw, Tx, M, N, hasbias, activation, aType, mode, ongpu)
        end
    end
end

@testset "Fused Dense: StaticArrays" begin
    x = @SArray rand(2, 4)
    weight = @SArray rand(3, 2)
    bias = @SArray rand(3)

    @test @inferred(fused_dense_bias_activation(relu, weight, x, bias)) isa SArray
end

@testset "Fused Dense: CPU No Scalar Indexing" begin
    x = JLArray(rand(Float32, 2, 4))
    weight = JLArray(rand(Float32, 3, 2))
    bias = JLArray(rand(Float32, 3))

    @test @inferred(fused_dense_bias_activation(relu, weight, x, bias)) isa JLArray
    @test LuxLib.internal_operation_mode(x) isa LuxLib.GenericBroadcastOp
end

function _allocation_count(f::F, args...) where {F}
    f(args...)
    # Large arrays can have different allocator padding for the same dimensions.
    return @allocations f(args...)
end

@testset "`LuxLib.Impl.matmul(add)` allocations" begin
    if BACKEND_GROUP == "all" || BACKEND_GROUP == "cpu"
        @testset "size $N" for N in (1, 4, 32, 256, 1024)
            x = rand(Float32, N, N)

            @test _allocation_count(LuxLib.Impl.matmul, x, x) ≤ _allocation_count(*, x, x)

            bias = rand(Float32, N)

            @test _allocation_count(LuxLib.Impl.matmuladd, x, x, bias) ≤
                _allocation_count(muladd, x, x, bias)
        end
    end
end

@testset "Enzyme.Forward patch: dense" begin
    if LuxTestUtils.ENZYME_TESTING_ENABLED[]
        x = rand(Float32, 2, 2)

        f(x) = sum(abs2, LuxLib.Impl.matmul(x, x))

        @test only(Enzyme.gradient(Forward, f, x)) ≈ ForwardDiff.gradient(f, x)
    end
end

@testset "Enzyme rules for fused dense" begin
    if LuxTestUtils.ENZYME_TESTING_ENABLED[]
        # These are mostly for testing the CUDA rules since we don't enable the CUDA tests
        # in LuxTestUtils currently
        function fused_dense!(y, act, weight, x, b)
            op = LuxLib.internal_operation_mode((y, weight, x, b))
            LuxLib.Impl.fused_dense!(y, op, act, weight, x, b)
            return nothing
        end

        function matmuladd!(C, A, B, bias)
            op = LuxLib.internal_operation_mode((C, A, B, bias))
            LuxLib.Impl.matmuladd!(C, op, A, B, bias)
            return nothing
        end

        rng = StableRNG(1234)

        ALL_ACTS = [
            identity,
            tanh,
            tanh_fast,
            sigmoid,
            sigmoid_fast,
            relu,
            gelu,
            x -> x^3,
            x -> gelu(x),
        ]

        @testset "$mode" for (mode, aType, ongpu) in MODES
            # XXX: Enzyme 0.13 has a regression with cuda support
            mode ∈ ("cpu",) || continue

            y = aType(zeros(Float32, 2, 2))
            weight = aType(randn(rng, Float32, 2, 2))
            x = aType(randn(rng, Float32, 2, 2))
            @testset for (act, hasbias) in Iterators.product(ALL_ACTS, (true, false))
                b = hasbias ? aType(randn(rng, Float32, 2)) : nothing

                dy = aType(randn(rng, Float32, 2, 2))

                dweight = aType(zeros(Float32, 2, 2))
                dx = aType(zeros(Float32, 2, 2))
                db = hasbias ? aType(zeros(Float32, 2)) : nothing

                b_enz = hasbias ? Duplicated(b, db) : Const(b)

                Enzyme.autodiff(
                    Reverse,
                    fused_dense!,
                    Duplicated(y, copy(dy)),
                    Const(act),
                    Duplicated(weight, dweight),
                    Duplicated(x, dx),
                    b_enz,
                )

                if LuxTestUtils.ZYGOTE_TESTING_ENABLED[]
                    _, pb_f = Zygote.pullback(
                        fused_dense_bias_activation, act, weight, x, b
                    )
                    _, dweight_zyg, dx_zyg, db_zyg = pb_f(dy)

                    @test dweight ≈ dweight_zyg atol = 1.0e-3 rtol = 1.0e-3
                    @test dx ≈ dx_zyg atol = 1.0e-3 rtol = 1.0e-3
                    if hasbias
                        @test db ≈ db_zyg atol = 1.0e-3 rtol = 1.0e-3
                    end
                end

                (act === identity && hasbias) || continue

                if LuxTestUtils.ZYGOTE_TESTING_ENABLED[]
                    dweight .= 0
                    dx .= 0
                    db .= 0
                    Enzyme.autodiff(
                        Reverse,
                        matmuladd!,
                        Duplicated(y, copy(dy)),
                        Duplicated(weight, dweight),
                        Duplicated(x, dx),
                        b_enz,
                    )

                    _, pb_f = Zygote.pullback(LuxLib.Impl.matmuladd, weight, x, b)
                    dweight_zyg, dx_zyg, db_zyg = pb_f(dy)

                    @test dweight ≈ dweight_zyg atol = 1.0e-3 rtol = 1.0e-3
                    @test dx ≈ dx_zyg atol = 1.0e-3 rtol = 1.0e-3
                    @test db ≈ db_zyg atol = 1.0e-3 rtol = 1.0e-3
                end
            end
        end
    end
end
