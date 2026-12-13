using Lux, Random, Reactant, Test
using Lux.Experimental:
    QuantizationConfig,
    StaticQuantParams,
    FakeQuantize,
    QATLayer,
    QuantizedDense,
    QuantizedConv,
    compute_quant_params,
    prepare_qat,
    convert_from_qat
using Lux.MLDataDevices: reactant_device

const Optimisers = Lux.Optimisers
const Enzyme = Reactant.Enzyme

function available_reactant_backends()
    backends = ["cpu"]
    try
        Reactant.set_default_backend("gpu")
        if !isempty(Reactant.devices())
            push!(backends, "gpu")
        end
    catch
    end
    return backends
end

@testset "Quantization-Aware Training (QAT)" begin
    rng = MersenneTwister(54321)

    @testset "FakeQuantize CPU & QATLayer construction" begin
        fq_default = FakeQuantize()
        ps_fq, st_fq = Lux.setup(rng, fq_default)
        @test ps_fq == NamedTuple()
        @test st_fq.quant_params == StaticQuantParams(1.0, 0)

        x = Float32[-1.5 -0.35 0.24 1.2; -0.8 0.7 -0.1 0.5]
        fq_cal, ps_cal, st_cal = FakeQuantize(
            x; config=QuantizationConfig(; bits=4, symmetric=true, granularity=:per_tensor)
        )
        @test ps_cal == NamedTuple()
        @test st_cal.quant_params isa StaticQuantParams
        y_cal, _ = fq_cal(x, ps_cal, st_cal)
        @test size(y_cal) == size(x)

        # QATLayer keeps shadow parameters identical to wrapped float layer
        dense = Dense(8 => 4, relu)
        ps_d, st_d = Lux.setup(rng, dense)
        qat_d, qat_ps, qat_st = QATLayer(
            dense, ps_d, st_d; weight_config=QuantizationConfig(; bits=8, granularity=:per_axis)
        )
        @test qat_ps === ps_d
        @test keys(qat_ps) == keys(ps_d)
        @test qat_st.weight_quant_params isa StaticQuantParams
        @test qat_st.activation_quant_params === nothing
        @test Lux.parameterlength(qat_d) == Lux.parameterlength(dense)
        @test Lux.outputsize(qat_d, randn(rng, Float32, 8, 3), rng) == (4,)

        # QATLayer direct setup
        qat_d2 = QATLayer(
            dense;
            weight_config=QuantizationConfig(; bits=4, granularity=:groupwise, group_size=4),
            activation_config=QuantizationConfig(; bits=8, symmetric=false),
        )
        ps_d2, st_d2 = Lux.setup(rng, qat_d2)
        @test keys(ps_d2) == (:weight, :bias)
        @test st_d2.weight_quant_params isa NamedTuple{(:scale, :zero_point)}
        @test size(st_d2.weight_quant_params.scale) == (4, 2)
        @test st_d2.activation_quant_params isa StaticQuantParams
    end

    backends = available_reactant_backends()
    @testset "Reactant backend: $backend" for backend in backends
        Reactant.set_default_backend(backend)
        dev = reactant_device(; force=true)

        Reactant.with_config(;
            dot_general_precision=Reactant.PrecisionConfig.HIGHEST,
            convolution_precision=Reactant.PrecisionConfig.HIGHEST,
        ) do
            @testset "FakeQuantize primal parity & Clipped-STE gradients" begin
                # 1. Per-tensor INT4 & INT8 (symmetric & asymmetric)
                for (bits, symmetric, signed, ste) in [
                    (4, true, true, true),
                    (4, false, true, true),
                    (4, false, false, true),
                    (8, true, true, true),
                    (8, false, true, true),
                    (8, false, false, true),
                    (4, true, true, false),
                ]
                    cfg = QuantizationConfig(; bits, signed, symmetric, granularity=:per_tensor)
                    fq = FakeQuantize(cfg; ste)
                    scale = 0.1
                    zp = symmetric ? 0 : (signed ? 2 : 3)
                    st = (; quant_params=StaticQuantParams(scale, zp))
                    ps = NamedTuple()

                    # Strictly interior and strictly exterior points for unambiguous Clipped-STE
                    x_test = if bits == 8
                        signed ? Float32[-15.0 -0.34 0.24 15.0; -20.0 0.12 -0.18 20.0] :
                        Float32[-2.0 0.34 5.24 30.0; -1.0 1.12 10.18 35.0]
                    else
                        signed ? Float32[-2.5 -0.34 0.24 2.5; -3.0 0.12 -0.18 3.0] :
                        Float32[-1.0 0.14 0.84 2.5; -0.8 0.32 0.98 3.0]
                    end
                    y_cpu, _ = fq(x_test, ps, st)

                    x_ra = dev(x_test)
                    ps_ra, st_ra = dev((ps, st))
                    y_ra, _ = @jit fq(x_ra, ps_ra, st_ra)
                    @test Array(y_ra) ≈ y_cpu atol = 1.0e-5 rtol = 1.0e-5

                    if ste
                        qmin, qmax = Lux.Experimental._quant_range(cfg.bits, cfg.signed)
                        qmin_f = Float32((qmin - zp) * scale)
                        qmax_f = Float32((qmax - zp) * scale)
                        expected_grad = Float32.((x_test .> qmin_f) .& (x_test .< qmax_f))

                        loss_fn(z) = sum(first(fq(z, ps_ra, st_ra)))
                        grad_rev = @jit Enzyme.gradient(Enzyme.Reverse, loss_fn, x_ra)
                        @test Array(grad_rev[1]) ≈ expected_grad atol = 1.0e-5
                    end
                end

                # 2. Per-axis INT4 & INT8 (asymmetric & symmetric)
                for (bits, symmetric) in ((4, false), (8, true))
                    cfg_pa = QuantizationConfig(; bits, symmetric, granularity=:per_axis, axis=1)
                    fq_pa = FakeQuantize(cfg_pa; ste=true)
                    scales = [0.1, 0.2]
                    zps = symmetric ? [0, 0] : [2, -1]
                    st_pa = (; quant_params=StaticQuantParams(scales, zps))
                    ps_pa = NamedTuple()

                    x_pa = bits == 4 ?
                        Float32[-1.2 -0.33 0.75; -1.6 1.15 2.0] :
                        Float32[-15.0 -0.33 15.0; -30.0 1.15 30.0]
                    y_pa_cpu, _ = fq_pa(x_pa, ps_pa, st_pa)

                    x_pa_ra = dev(x_pa)
                    ps_pa_ra, st_pa_ra = dev((ps_pa, st_pa))
                    y_pa_ra, _ = @jit fq_pa(x_pa_ra, ps_pa_ra, st_pa_ra)
                    @test Array(y_pa_ra) ≈ y_pa_cpu atol = 1.0e-5 rtol = 1.0e-5

                    qmin, qmax = Lux.Experimental._quant_range(cfg_pa.bits, cfg_pa.signed)
                    qmin_pa = Float32.((qmin .- zps) .* scales)
                    qmax_pa = Float32.((qmax .- zps) .* scales)
                    expected_grad_pa = Float32.((x_pa .> qmin_pa) .& (x_pa .< qmax_pa))

                    loss_pa(z) = sum(first(fq_pa(z, ps_pa_ra, st_pa_ra)))
                    grad_pa = @jit Enzyme.gradient(Enzyme.Reverse, loss_pa, x_pa_ra)
                    @test Array(grad_pa[1]) ≈ expected_grad_pa atol = 1.0e-5
                end

                # 3. Group-wise INT4 & INT8 (symmetric & asymmetric)
                for (bits, symmetric) in ((4, true), (4, false), (8, true), (8, false))
                    cfg_gw = QuantizationConfig(;
                        bits, symmetric, granularity=:groupwise, group_size=4, axis=2
                    )
                    fq_gw = FakeQuantize(cfg_gw; ste=true)
                    scales_gw = Float32[0.1 0.2; 0.15 0.05]
                    storageT = Lux.Experimental._storage_eltype(cfg_gw)
                    zps_gw = symmetric ? zeros(storageT, 2, 2) : storageT[1 -1; 2 0]
                    st_gw = (; quant_params=(; scale=scales_gw, zero_point=zps_gw))
                    ps_gw = NamedTuple()

                    # 2 x 8 matrix: cols 1:4 in group 1, cols 5:8 in group 2
                    x_gw = bits == 4 ?
                        Float32[
                            -1.5 -0.25 0.35 1.5 -2.0 -0.45 0.65 2.0
                            -2.0 -0.15 0.45 2.0 -1.0 -0.11 0.14 1.0
                        ] :
                        Float32[
                            -15.0 -0.25 0.35 15.0 -30.0 -0.45 0.65 30.0
                            -25.0 -0.15 0.45 25.0 -10.0 -0.11 0.14 10.0
                        ]
                    y_gw_cpu, _ = fq_gw(x_gw, ps_gw, st_gw)

                    x_gw_ra = dev(x_gw)
                    ps_gw_ra, st_gw_ra = dev((ps_gw, st_gw))
                    y_gw_ra, _ = @jit fq_gw(x_gw_ra, ps_gw_ra, st_gw_ra)
                    @test Array(y_gw_ra) ≈ y_gw_cpu atol = 1.0e-4 rtol = 1.0e-4

                    # Check Clipped-STE gradient for groupwise
                    qmin, qmax = Lux.Experimental._quant_range(cfg_gw.bits, cfg_gw.signed)
                    s_exp = repeat(scales_gw; inner=(1, 4))
                    zp_exp = repeat(Float32.(zps_gw); inner=(1, 4))
                    qmin_exp = (Float32(qmin) .- zp_exp) .* s_exp
                    qmax_exp = (Float32(qmax) .- zp_exp) .* s_exp
                    expected_grad_gw = Float32.((x_gw .> qmin_exp) .& (x_gw .< qmax_exp))

                    loss_gw(z) = sum(first(fq_gw(z, ps_gw_ra, st_gw_ra)))
                    grad_gw = @jit Enzyme.gradient(Enzyme.Reverse, loss_gw, x_gw_ra)
                    @test Array(grad_gw[1]) ≈ expected_grad_gw atol = 1.0e-5
                end
            end

            @testset "QATLayer forward & gradient check (Dense & Conv)" begin
                dense = Dense(8 => 4, relu)
                ps_d, st_d = Lux.setup(rng, dense)
                x_d = randn(rng, Float32, 8, 5)
                act_cfg = QuantizationConfig(; bits=8, symmetric=false, granularity=:per_tensor)
                act_s, act_zp = compute_quant_params(x_d, act_cfg)

                for (name, wcfg, acfg, as, azp) in [
                    ("Dense INT8 per-tensor", QuantizationConfig(; bits=8, granularity=:per_tensor), nothing, nothing, nothing),
                    ("Dense INT8 per-axis", QuantizationConfig(; bits=8, granularity=:per_axis), nothing, nothing, nothing),
                    ("Dense INT4 per-tensor", QuantizationConfig(; bits=4, granularity=:per_tensor), nothing, nothing, nothing),
                    ("Dense INT4 per-axis", QuantizationConfig(; bits=4, granularity=:per_axis), nothing, nothing, nothing),
                    ("Dense INT4 groupwise", QuantizationConfig(; bits=4, granularity=:groupwise, group_size=4), nothing, nothing, nothing),
                    ("Dense W8A8", QuantizationConfig(; bits=8, granularity=:per_axis), act_cfg, act_s, act_zp),
                ]
                    @testset "$name" begin
                        qat_d, qat_ps, qat_st = QATLayer(
                            dense, ps_d, st_d;
                            weight_config=wcfg,
                            activation_config=acfg,
                            activation_scale=as,
                            activation_zero_point=azp,
                        )
                        y_cpu, _ = qat_d(x_d, qat_ps, qat_st)
                        x_ra, qat_ps_ra, qat_st_ra = dev((x_d, qat_ps, qat_st))
                        y_ra, _ = @jit qat_d(x_ra, qat_ps_ra, qat_st_ra)
                        @test Array(y_ra) ≈ y_cpu atol = 1.0e-4 rtol = 1.0e-4

                        ts = Lux.Training.TrainState(qat_d, qat_ps_ra, qat_st_ra, Optimisers.Descent(0.01f0))
                        y_target = dev(randn(rng, Float32, 4, 5))
                        grads, loss, _, _ = Lux.Training.compute_gradients(
                            Lux.AutoEnzyme(), Lux.MSELoss(), (x_ra, y_target), ts
                        )
                        @test isfinite(Float32(loss))
                        @test !all(iszero, Array(grads.weight))
                        @test !all(iszero, Array(grads.bias))

                        if acfg !== nothing
                            qd_conv, qps_conv, qst_conv = convert_from_qat(
                                qat_d, qat_ps_ra, qat_st_ra
                            )
                            @test qd_conv isa QuantizedDense
                            @test qd_conv.activation_config == acfg
                            @test qst_conv.activation_params == StaticQuantParams(as, azp)
                            y_conv_ra, _ = @jit qd_conv(x_ra, dev(qps_conv), dev(qst_conv))
                            @test Array(y_conv_ra) ≈ Array(y_ra) atol = 1.0e-4 rtol = 1.0e-4
                        end
                    end
                end

                conv = Conv((3, 3), 2 => 4, relu; pad=1)
                ps_c, st_c = Lux.setup(rng, conv)
                x_c = randn(rng, Float32, 4, 4, 2, 2)
                y_c_target = randn(rng, Float32, 4, 4, 4, 2)

                for (name, wcfg) in [
                    ("Conv INT8 per-tensor", QuantizationConfig(; bits=8, granularity=:per_tensor)),
                    ("Conv INT8 per-axis", QuantizationConfig(; bits=8, granularity=:per_axis)),
                ]
                    @testset "$name" begin
                        qat_c, qat_ps_c, qat_st_c = QATLayer(
                            conv, ps_c, st_c; weight_config=wcfg
                        )
                        y_c_cpu, _ = qat_c(x_c, qat_ps_c, qat_st_c)
                        x_c_ra, qat_ps_c_ra, qat_st_c_ra = dev((x_c, qat_ps_c, qat_st_c))
                        y_c_ra, _ = @jit qat_c(x_c_ra, qat_ps_c_ra, qat_st_c_ra)
                        @test Array(y_c_ra) ≈ y_c_cpu atol = 1.0e-4 rtol = 1.0e-4

                        ts_c = Lux.Training.TrainState(
                            qat_c, qat_ps_c_ra, qat_st_c_ra, Optimisers.Descent(0.01f0)
                        )
                        grads_c, loss_c, _, _ = Lux.Training.compute_gradients(
                            Lux.AutoEnzyme(), Lux.MSELoss(), (x_c_ra, dev(y_c_target)), ts_c
                        )
                        @test isfinite(Float32(loss_c))
                        @test !all(iszero, Array(grads_c.weight))
                        @test !all(iszero, Array(grads_c.bias))
                    end
                end
            end

            @testset "End-to-end QAT training loop & convert_from_qat" begin
                # 1. MLP QAT: INT8 per-axis & INT4 groupwise
                mlp = Chain(Dense(8 => 16, relu), Dense(16 => 4))
                x_mlp = randn(rng, Float32, 8, 16)
                y_mlp_target = randn(rng, Float32, 4, 16)

                for (name, wcfg, opt, tol_q) in [
                    (
                        "MLP INT8 per-axis",
                        QuantizationConfig(; bits=8, granularity=:per_axis),
                        Optimisers.Adam(0.01f0),
                        5.0e-2,
                    ),
                    (
                        "MLP INT4 groupwise (gs=4)",
                        QuantizationConfig(; bits=4, granularity=:groupwise, group_size=4),
                        Optimisers.Descent(0.02f0),
                        1.0f0,
                    ),
                ]
                    @testset "$name" begin
                        ps_m, st_m = Lux.setup(MersenneTwister(11), mlp)
                        qat_mlp, qat_ps, qat_st = prepare_qat(
                            mlp, ps_m, st_m; weight_config=wcfg
                        )
                        @test qat_mlp.layers.layer_1 isa QATLayer
                        @test qat_mlp.layers.layer_2 isa QATLayer

                        qat_ps_ra, qat_st_ra = dev((qat_ps, qat_st))
                        x_ra, y_ra = dev((x_mlp, y_mlp_target))
                        w1_init = copy(Array(qat_ps_ra.layer_1.weight))

                        ts = Lux.Training.TrainState(qat_mlp, qat_ps_ra, qat_st_ra, opt)
                        losses = Float32[]
                        for _ in 1:15
                            _, loss, _, ts = Lux.Training.single_train_step(
                                Lux.AutoEnzyme(), Lux.MSELoss(), (x_ra, y_ra), ts
                            )
                            push!(losses, Float32(loss))
                        end

                        @test losses[end] < losses[1]
                        @test !(Array(ts.parameters.layer_1.weight) ≈ w1_init)

                        # Compare QAT model output vs converted Quantized model output
                        y_qat_ra, _ = @jit qat_mlp(x_ra, ts.parameters, ts.states)
                        qmodel, qps, qst = convert_from_qat(
                            qat_mlp, ts.parameters, ts.states
                        )
                        @test qmodel.layers.layer_1 isa QuantizedDense
                        @test qmodel.layers.layer_2 isa QuantizedDense

                        qps_ra, qst_ra = dev((qps, qst))
                        compiled_q = Reactant.@compile qmodel(x_ra, qps_ra, qst_ra)
                        y_q_ra, _ = compiled_q(x_ra, qps_ra, qst_ra)
                        @test Array(y_q_ra) ≈ Array(y_qat_ra) atol = tol_q rtol = 0.25
                    end
                end

                # 2. CNN QAT: INT8 per-axis
                @testset "CNN INT8 per-axis" begin
                    cnn = Chain(Conv((3, 3), 2 => 4, relu), FlattenLayer(), Dense(16 => 2))
                    ps_c, st_c = Lux.setup(MersenneTwister(22), cnn)
                    x_cnn = randn(rng, Float32, 4, 4, 2, 8)
                    y_cnn_target = randn(rng, Float32, 2, 8)

                    qat_cnn, qat_ps_c, qat_st_c = prepare_qat(
                        cnn,
                        ps_c,
                        st_c;
                        weight_config=QuantizationConfig(; bits=8, granularity=:per_axis),
                    )
                    @test qat_cnn.layers.layer_1 isa QATLayer
                    @test qat_cnn.layers.layer_2 isa FlattenLayer
                    @test qat_cnn.layers.layer_3 isa QATLayer

                    qat_ps_c_ra, qat_st_c_ra = dev((qat_ps_c, qat_st_c))
                    x_cnn_ra, y_cnn_ra = dev((x_cnn, y_cnn_target))
                    w_conv_init = copy(Array(qat_ps_c_ra.layer_1.weight))

                    ts_cnn = Lux.Training.TrainState(
                        qat_cnn, qat_ps_c_ra, qat_st_c_ra, Optimisers.Adam(0.01f0)
                    )
                    losses_cnn = Float32[]
                    for _ in 1:15
                        _, loss, _, ts_cnn = Lux.Training.single_train_step(
                            Lux.AutoEnzyme(), Lux.MSELoss(), (x_cnn_ra, y_cnn_ra), ts_cnn
                        )
                        push!(losses_cnn, Float32(loss))
                    end

                    @test losses_cnn[end] < losses_cnn[1]
                    @test !(Array(ts_cnn.parameters.layer_1.weight) ≈ w_conv_init)

                    y_qat_cnn_ra, _ = @jit qat_cnn(
                        x_cnn_ra, ts_cnn.parameters, ts_cnn.states
                    )
                    qcnn, qps_cnn, qst_cnn = convert_from_qat(
                        qat_cnn, ts_cnn.parameters, ts_cnn.states
                    )
                    @test qcnn.layers.layer_1 isa QuantizedConv
                    @test qcnn.layers.layer_2 isa FlattenLayer
                    @test qcnn.layers.layer_3 isa QuantizedDense

                    qps_cnn_ra, qst_cnn_ra = dev((qps_cnn, qst_cnn))
                    compiled_qcnn = Reactant.@compile qcnn(x_cnn_ra, qps_cnn_ra, qst_cnn_ra)
                    y_qcnn_ra, _ = compiled_qcnn(x_cnn_ra, qps_cnn_ra, qst_cnn_ra)
                    @test Array(y_qcnn_ra) ≈ Array(y_qat_cnn_ra) atol = 5.0e-2 rtol = 0.2
                end

                # Filter predicate test for prepare_qat
                cnn_f = Chain(Conv((3, 3), 2 => 4, relu), FlattenLayer(), Dense(16 => 2))
                ps_f, st_f = Lux.setup(rng, cnn_f)
                qat_conv_only, _, _ = prepare_qat(
                    cnn_f, ps_f, st_f; filter=(l, kp) -> l isa Conv
                )
                @test qat_conv_only.layers.layer_1 isa QATLayer
                @test qat_conv_only.layers.layer_3 isa Dense
            end
        end
    end
end
