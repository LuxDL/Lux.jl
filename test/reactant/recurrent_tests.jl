include("../shared_testsetup.jl")
include("../reactant_testsetup.jl")

using Reactant, Lux, Random, Logging
using LuxTestUtils: check_approx

@testset "Recurrent Layers" begin
    # StableRNG uses UInt128 for seed that is not supported by Reactant inside loops
    rng = Random.Xoshiro(1234)

    @testset "$(mode)" for (mode, atype, dev, ongpu) in MODES
        if ongpu
            Reactant.set_default_backend("gpu")
        else
            Reactant.set_default_backend("cpu")
        end

        dev = reactant_device(; force=true)

        cell_configs = (
            (RNNCell, (BatchLastIndex(),), (false,)),
            (LSTMCell, (BatchLastIndex(), TimeLastIndex()), (true, false)),
            (GRUCell, (TimeLastIndex(),), (false,)),
        )

        @testset for (cell, orderings, mincuts) in cell_configs
            @testset for ordering in orderings
                model = Recurrence(cell(4 => 4); ordering)
                ps, st = Lux.setup(rng, model)
                ps_ra, st_ra = dev((ps, st))
                if ordering isa TimeLastIndex
                    x = rand(rng, Float32, 4, 12, 16)
                else
                    x = rand(rng, Float32, 4, 16, 12)
                end
                x_ra = dev(x)

                y_ra, _ = @jit model(x_ra, ps_ra, st_ra)
                y, _ = model(x, ps, st)

                @test y_ra ≈ y atol = 1.0e-2 rtol = 1.0e-2

                @testset "Efficient Codegen" begin
                    hlo = @code_hlo model(x_ra, ps_ra, st_ra)
                    @test contains(repr(hlo), "stablehlo.while")
                    # ensure dead args elimination is working for while loop
                    @test !contains(repr(hlo), "stablehlo.dynamic_update_slice")
                end

                @testset "gradient" begin
                    ∂x_fd, ∂ps_fd = ∇sumabs2_reactant_fd(model, x_ra, ps_ra, st_ra)
                    @testset for mincut in mincuts, checkpointing in (false,)
                        model_ = Recurrence(cell(4 => 4); ordering, mincut, checkpointing)
                        ∂x_ra, ∂ps_ra = ∇sumabs2_reactant(model_, x_ra, ps_ra, st_ra)
                        @test ∂x_ra ≈ ∂x_fd atol = 1.0e-2 rtol = 1.0e-2
                        @test check_approx(∂ps_ra, ∂ps_fd; atol=1.0e-2, rtol=1.0e-2)
                    end
                end

                model2 = Recurrence(cell(4 => 4); ordering, return_sequence=true)
                sequence_ra, st_ra = @jit model2(x_ra, ps_ra, st_ra)
                @test sequence_ra[end] ≈ y atol = 1.0e-2 rtol = 1.0e-2
                @test length(sequence_ra) == 16

                @testset "Efficient Codegen" begin
                    hlo = @code_hlo model2(x_ra, ps_ra, st_ra)
                    @test contains(repr(hlo), "stablehlo.while")
                    @test contains(repr(hlo), "stablehlo.dynamic_update_slice")
                end
            end
        end

        @testset "Stacked Recurrence" begin
            model = Chain(
                Recurrence(LSTMCell(4 => 4); return_sequence=true),
                Recurrence(LSTMCell(4 => 4)),
            )
            ps, st = Lux.setup(rng, model)
            ps_ra, st_ra = dev((ps, st))
            x = rand(rng, Float32, 4, 16, 12)
            x_ra = dev(x)

            y_ra, _ = @jit model(x_ra, ps_ra, st_ra)
            y, _ = model(x, ps, st)

            @test Array(y_ra) ≈ y atol = 1.0e-2 rtol = 1.0e-2

            hlo = repr(@code_hlo model(x_ra, ps_ra, st_ra))
            @test count("stablehlo.while", hlo) == 2
        end

        @testset "BidirectionalRNN" begin
            @testset for ordering in (BatchLastIndex(), TimeLastIndex())
                model = BidirectionalRNN(LSTMCell(4 => 4); ordering)
                ps, st = Lux.setup(rng, model)
                ps_ra, st_ra = dev((ps, st))
                x = if ordering isa TimeLastIndex
                    rand(rng, Float32, 4, 12, 16)
                else
                    rand(rng, Float32, 4, 16, 12)
                end
                x_ra = dev(x)

                y_ra, _ = @jit model(x_ra, ps_ra, st_ra)
                y, _ = model(x, ps, st)

                @test Array(parent(y_ra)) ≈ stack(y) atol = 1.0e-2 rtol = 1.0e-2

                hlo = repr(@code_hlo model(x_ra, ps_ra, st_ra))
                @test count("stablehlo.while", hlo) == 2
                @test count("stablehlo.concatenate", hlo) <= 1
            end
        end

        @testset "Unbatched feature vector sequences" begin
            @testset for cell in (
                    RNNCell(4 => 3),
                    LSTMCell(4 => 3),
                    GRUCell(4 => 3),
                    Lux.Experimental.DebugLayer(RNNCell(4 => 3); nan_check=:none),
                ),
                rs in (false, true)

                model = Recurrence(cell; return_sequence=rs)
                ps, st = Lux.setup(rng, model)
                ps_ra, st_ra = dev((ps, st))

                x_vec = [randn(rng, Float32, 4) for _ in 1:6]
                x_vec_ra = dev.(x_vec)
                y_cpu, _ = Logging.with_logger(Logging.NullLogger()) do
                    model(x_vec, ps, st)
                end
                y_ra, _ = Logging.with_logger(Logging.NullLogger()) do
                    @jit model(x_vec_ra, ps_ra, st_ra)
                end
                if rs
                    @test Array(parent(y_ra)) ≈ stack(y_cpu) atol = 1.0e-3 rtol = 1.0e-3
                else
                    @test Array(y_ra) ≈ y_cpu atol = 1.0e-3 rtol = 1.0e-3
                end

                x_mat = randn(rng, Float32, 4, 6)
                x_mat_ra = dev(x_mat)
                ym_cpu, _ = Logging.with_logger(Logging.NullLogger()) do
                    model(x_mat, ps, st)
                end
                ym_ra, _ = Logging.with_logger(Logging.NullLogger()) do
                    @jit model(x_mat_ra, ps_ra, st_ra)
                end
                if rs
                    @test Array(parent(ym_ra)) ≈ stack(ym_cpu) atol = 1.0e-3 rtol = 1.0e-3
                else
                    @test Array(ym_ra) ≈ ym_cpu atol = 1.0e-3 rtol = 1.0e-3
                end
            end
        end

        @testset "RNG state preservation with random init_state" begin
            @testset for cell in (RNNCell, LSTMCell, GRUCell)
                model = Recurrence(cell(4 => 4; init_state=Lux.randn32))
                ps, st = Lux.setup(rng, model)
                ps_ra, st_ra = dev((ps, st))
                x = randn(rng, Float32, 4, 6, 3)
                x_ra = dev(x)

                # Test via slice sequence input (as well as array input)
                y1_ra, st1_ra = @jit model(eachslice(x_ra; dims=2), ps_ra, st_ra)
                y2_ra, _ = @jit model(eachslice(x_ra; dims=2), ps_ra, st1_ra)
                @test !(Array(y1_ra) ≈ Array(y2_ra))
            end
        end
    end
end
