using Enzyme

include("../shared_testsetup.jl")

@testset "LayerNorm" begin
    rng = StableRNG(12345)

    ln_grad_configs = (
        ((3, 3, 3), true, identity),
        ((3, 3, 3), false, sigmoid),
        ((1, 3, 1), true, tanh),
        ((1, 3, 1), false, identity),
        ((3, 1, 3), true, sigmoid),
        ((3, 1, 3), false, tanh),
    )

    @testset "$mode" for (mode, aType, dev, ongpu) in MODES
        x = aType(randn(rng, Float32, 3, 3, 3, 2))

        @testset for bshape in ((3, 3, 3), (1, 3, 1), (3, 1, 3)),
            affine in (true, false),
            act in (identity, sigmoid, tanh)

            ln = LayerNorm(bshape, act; affine)
            display(ln)
            ps, st = dev(Lux.setup(rng, ln))

            y, st_ = ln(x, ps, Lux.testmode(st))
            if act === identity
                @test mean(y) ≈ 0 atol = 1.0f-3
                @test std(y) ≈ 1 atol = 1.0f-2
            else
                @test size(y) == size(x)
            end

            if (bshape, affine, act) in ln_grad_configs
                @jet ln(x, ps, Lux.testmode(st))
                @test_gradients(
                    sumabs2first,
                    ln,
                    x,
                    ps,
                    st;
                    atol=1.0f-3,
                    rtol=1.0f-3,
                    skip_backends=[AutoFiniteDiff()]
                )
            end
        end
    end
end

@testset "LayerNorm: per-sample dims and batch independence (#1918)" begin
    rng = StableRNG(12345)

    @testset "$mode" for (mode, aType, dev, ongpu) in MODES
        @testset "2D input with dims=1" begin
            x_cpu = randn(rng, Float32, 4, 6)
            x_pert_cpu = copy(x_cpu)
            x_pert_cpu[:, 1] .+= 10.0f0

            ln = LayerNorm((4,), identity; dims=1)
            ps, st = dev(Lux.setup(rng, ln))

            y1 = cpu_device()(first(ln(aType(x_cpu), ps, st)))
            y2 = cpu_device()(first(ln(aType(x_pert_cpu), ps, st)))

            @test all(isapprox.(mean(y1; dims=1), 0.0f0; atol=1.0f-3))
            @test all(isapprox.(std(y1; dims=1, corrected=false), 1.0f0; atol=1.0f-2))
            @test y1[:, 2:end] ≈ y2[:, 2:end]
        end

        @testset "4D input with dims=(1, 2, 3)" begin
            x_cpu = randn(rng, Float32, 3, 3, 3, 4)
            x_pert_cpu = copy(x_cpu)
            x_pert_cpu[:, :, :, 1] .+= 10.0f0

            ln = LayerNorm((3, 3, 3), identity; dims=(1, 2, 3))
            ps, st = dev(Lux.setup(rng, ln))

            y1 = cpu_device()(first(ln(aType(x_cpu), ps, st)))
            y2 = cpu_device()(first(ln(aType(x_pert_cpu), ps, st)))

            @test all(isapprox.(mean(y1; dims=(1, 2, 3)), 0.0f0; atol=1.0f-3))
            @test all(
                isapprox.(std(y1; dims=(1, 2, 3), corrected=false), 1.0f0; atol=1.0f-2)
            )
            @test y1[:, :, :, 2:end] ≈ y2[:, :, :, 2:end]
        end

        @testset "batched_jacobian consistency with dims=1" begin
            model = Chain(Dense(2 => 8), LayerNorm((8,), tanh; dims=1), Dense(8 => 2))
            ps, st = dev(Lux.setup(rng, model))
            ps = dev(ComponentArray(cpu_device()(ps)))

            B = 8
            x = aType(randn(rng, Float32, 2, B))
            e₁ = aType(repeat(Float32[1, 0], 1, B))
            e₂ = aType(repeat(Float32[0, 1], 1, B))

            function loss_bjac(p, x_)
                smodel = StatefulLuxLayer(model, p, st)
                J = batched_jacobian(smodel, AutoForwardDiff(), x_)
                return sum(J[1, 1, :] .+ J[2, 2, :])
            end

            function loss_jvp(p, x_)
                smodel = StatefulLuxLayer(model, p, st)
                ∂₁ = jacobian_vector_product(smodel, AutoForwardDiff(), x_, e₁)
                ∂₂ = jacobian_vector_product(smodel, AutoForwardDiff(), x_, e₂)
                return sum(∂₁[1, :] .+ ∂₂[2, :])
            end

            g_p_bjac, g_x_bjac = allow_unstable() do
                Zygote.gradient(loss_bjac, ps, x)
            end
            g_p_jvp, g_x_jvp = allow_unstable() do
                Zygote.gradient(loss_jvp, ps, x)
            end

            @test check_approx(g_p_bjac, g_p_jvp; atol=1.0e-3, rtol=1.0e-3)
            @test g_x_bjac ≈ g_x_jvp atol = 1.0e-3 rtol = 1.0e-3
        end
    end
end

@testset "InstanceNorm" begin
    rng = StableRNG(12345)

    in_grad_configs = (
        (4, true, true, identity),
        (4, false, false, sigmoid),
        (3, true, false, tanh),
        (3, false, true, identity),
        (5, true, true, sigmoid),
        (5, false, false, tanh),
    )

    @testset "$mode" for (mode, aType, dev, ongpu) in MODES
        @testset "ndims(x) = $(ndims(x))" for x in (
            randn(rng, Float32, 3, 3, 3, 2),
            randn(rng, Float32, 3, 3, 2),
            randn(rng, Float32, 3, 3, 3, 3, 2),
        )
            x = aType(x)
            @testset for affine in (true, false),
                track_stats in (true, false),
                act in (identity, sigmoid, tanh)

                layer = InstanceNorm(3, act; affine, track_stats)
                display(layer)
                ps, st = dev(Lux.setup(rng, layer))

                y, st_ = layer(x, ps, Lux.testmode(st))
                @test size(y) == size(x)

                if (ndims(x), affine, track_stats, act) in in_grad_configs
                    @jet layer(x, ps, Lux.testmode(st))
                    @test_gradients(
                        sumabs2first,
                        layer,
                        x,
                        ps,
                        st;
                        atol=1.0f-3,
                        rtol=1.0f-3,
                        skip_backends=[AutoFiniteDiff()]
                    )
                end
            end
        end
    end
end
