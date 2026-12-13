using Lux, Random, Reactant, Test
using Lux.Experimental:
    QuantizationConfig,
    StaticQuantParams,
    QuantizedDense,
    QuantizedConv,
    compute_quant_params,
    quantize_array,
    dequantize_array,
    quantize_model
using Lux.MLDataDevices: ReactantDevice, get_device_type, reactant_device

function available_reactant_backends()
    backends = ["cpu"]
    try
        Reactant.set_default_backend("gpu")
        # Trigger device lookup to verify a functional GPU backend exists
        if !isempty(Reactant.devices())
            push!(backends, "gpu")
        end
    catch
    end
    return backends
end

@testset "Quantization Core & PTQ" begin
    rng = MersenneTwister(12345)

    @testset "QuantizationConfig validation" begin
        cfg_default = QuantizationConfig()
        @test cfg_default.bits == 8
        @test cfg_default.signed == true
        @test cfg_default.symmetric == true
        @test cfg_default.granularity === :per_tensor
        @test cfg_default.group_size === nothing
        @test cfg_default.axis === nothing

        @test_throws ArgumentError QuantizationConfig(; bits=3)
        @test_throws ArgumentError QuantizationConfig(; granularity=:invalid)
        @test_throws ArgumentError QuantizationConfig(; granularity=:groupwise)
        @test_throws ArgumentError QuantizationConfig(;
            granularity=:groupwise, group_size=0
        )
        @test_throws ArgumentError QuantizationConfig(; axis=0)
    end

    @testset "compute_quant_params / quantize_array / dequantize_array" begin
        w = Float32[0.4 * sin(0.3 * i + 0.7 * j) for i in 1:8, j in 1:64]

        # Clamping tiny scales
        w_zero = zeros(Float32, 4, 4)
        s0, zp0 = compute_quant_params(w_zero, QuantizationConfig())
        @test s0 == Float64(eps(Float32))
        @test zp0 == 0

        for bits in (8, 4), symmetric in (true, false)
            # Per-tensor
            cfg_pt = QuantizationConfig(; bits, symmetric, granularity=:per_tensor)
            s_pt, zp_pt = compute_quant_params(w, cfg_pt)
            @test s_pt isa Float64 && s_pt > 0
            @test zp_pt isa Int64
            symmetric && @test zp_pt == 0
            qw_pt = quantize_array(w, s_pt, zp_pt, cfg_pt)
            @test qw_pt isa Array{Int8,2}
            dq_pt = dequantize_array(qw_pt, s_pt, zp_pt, cfg_pt)
            @test eltype(dq_pt) == Float32
            @test maximum(abs.(dq_pt .- w)) <= Float32(s_pt) + 1.0f-5

            # Per-axis
            cfg_pa = QuantizationConfig(;
                bits, symmetric, granularity=:per_axis, axis=1
            )
            s_pa, zp_pa = compute_quant_params(w, cfg_pa)
            @test s_pa isa Vector{Float64} && length(s_pa) == 8
            @test zp_pa isa Vector{Int64} && length(zp_pa) == 8
            symmetric && @test all(iszero, zp_pa)
            qw_pa = quantize_array(w, s_pa, zp_pa, cfg_pa)
            @test qw_pa isa Array{Int8,2}
            dq_pa = dequantize_array(qw_pa, s_pa, zp_pa, cfg_pa)
            @test maximum(abs.(dq_pa .- w)) <= Float32(maximum(s_pa)) + 1.0f-5
        end

        # Group-wise (group_size = 16 and 32)
        for bits in (8, 4), gs in (16, 32), symmetric in (true, false)
            cfg_gw = QuantizationConfig(;
                bits, symmetric, granularity=:groupwise, group_size=gs, axis=2
            )
            s_gw, zp_gw = compute_quant_params(w, cfg_gw)
            @test s_gw isa Array{Float32,2}
            @test zp_gw isa Array{Int8,2}
            @test size(s_gw) == (8, div(64, gs))
            @test size(zp_gw) == (8, div(64, gs))
            symmetric && @test all(iszero, zp_gw)
            qw_gw = quantize_array(w, s_gw, zp_gw, cfg_gw)
            @test qw_gw isa Array{Int8,2}
            dq_gw = dequantize_array(qw_gw, s_gw, zp_gw, cfg_gw)
            @test maximum(abs.(dq_gw .- w)) <= maximum(s_gw) + 1.0f-5
        end
    end

    backends = available_reactant_backends()
    @testset "Reactant backend: $backend" for backend in backends
        Reactant.set_default_backend(backend)
        dev = reactant_device(; force=true)

        Reactant.with_config(;
            dot_general_precision=Reactant.PrecisionConfig.HIGHEST,
            convolution_precision=Reactant.PrecisionConfig.HIGHEST,
        ) do

        @testset "QuantizedDense" begin
            dense = Dense(64 => 16, relu)
            ps, st = Lux.setup(rng, dense)
            x = randn(rng, Float32, 64, 5)
            y_float, _ = dense(x, ps, st)
            x_ra = dev(x)

            # 1. INT8 per-tensor & per-axis (weight-only & W8A8)
            act_cfg_i8 = QuantizationConfig(; bits=8, symmetric=false, granularity=:per_tensor)
            act_s_i8, act_zp_i8 = compute_quant_params(x, act_cfg_i8)

            for (name, wcfg, acfg, as, azp, tol_float) in [
                ("INT8 per-tensor weight-only", QuantizationConfig(; bits=8, granularity=:per_tensor), nothing, nothing, nothing, 0.1),
                ("INT8 per-axis weight-only", QuantizationConfig(; bits=8, granularity=:per_axis), nothing, nothing, nothing, 0.1),
                ("INT8 asymmetric per-tensor weight-only", QuantizationConfig(; bits=8, symmetric=false, granularity=:per_tensor), nothing, nothing, nothing, 0.1),
                ("INT8 per-tensor W8A8", QuantizationConfig(; bits=8, granularity=:per_tensor), act_cfg_i8, act_s_i8, act_zp_i8, 0.15),
                ("INT8 per-axis W8A8", QuantizationConfig(; bits=8, granularity=:per_axis), act_cfg_i8, act_s_i8, act_zp_i8, 0.15),
                ("INT4 per-tensor weight-only", QuantizationConfig(; bits=4, granularity=:per_tensor), nothing, nothing, nothing, 0.8),
                ("INT4 per-axis weight-only", QuantizationConfig(; bits=4, granularity=:per_axis), nothing, nothing, nothing, 0.6),
                ("INT4 groupwise (gs=32) weight-only", QuantizationConfig(; bits=4, granularity=:groupwise, group_size=32), nothing, nothing, nothing, 0.6),
                ("INT4 groupwise (gs=32) asymmetric", QuantizationConfig(; bits=4, symmetric=false, granularity=:groupwise, group_size=32), nothing, nothing, nothing, 0.6),
            ]
                @testset "$name" begin
                    qdense, qps, qst = QuantizedDense(
                        dense, ps, st;
                        weight_config=wcfg,
                        activation_config=acfg,
                        activation_scale=as,
                        activation_zero_point=azp,
                    )
                    y_cpu, _ = qdense(x, qps, qst)
                    qps_ra, qst_ra = dev((qps, qst))

                    @test get_device_type(qps_ra) <: ReactantDevice
                    if wcfg.granularity === :groupwise
                        @test qst_ra.weight_scale isa Reactant.ConcreteRArray
                        @test qst_ra.weight_zero_point isa Reactant.ConcreteRArray
                    else
                        @test qst_ra.weight_params isa StaticQuantParams
                    end

                    compiled = Reactant.@compile qdense(x_ra, qps_ra, qst_ra)
                    y_ra, _ = compiled(x_ra, qps_ra, qst_ra)

                    @test Array(y_ra) ≈ y_cpu atol = 1.0e-4 rtol = 1.0e-4
                    @test Array(y_ra) ≈ y_float atol = tol_float rtol = 0.2
                end
            end

            # 3D input to QuantizedDense
            x3 = randn(rng, Float32, 64, 3, 2)
            x3_ra = dev(x3)
            qd_3d, qps_3d, qst_3d = QuantizedDense(
                dense, ps, st; weight_config=QuantizationConfig(; bits=8, granularity=:per_axis)
            )
            y3_cpu, _ = qd_3d(x3, qps_3d, qst_3d)
            qps_3d_ra, qst_3d_ra = dev((qps_3d, qst_3d))
            y3_ra, _ = @jit qd_3d(x3_ra, qps_3d_ra, qst_3d_ra)
            @test Array(y3_ra) ≈ y3_cpu atol = 1.0e-4 rtol = 1.0e-4

            # Direct QuantizedDense construction + Lux.setup
            qd_direct = QuantizedDense(
                32 => 16, relu; weight_config=QuantizationConfig(; bits=8, granularity=:per_axis)
            )
            qps_d, qst_d = Lux.setup(rng, qd_direct)
            xd = randn(rng, Float32, 32, 4)
            yd_cpu, _ = qd_direct(xd, qps_d, qst_d)
            yd_ra, _ = @jit qd_direct(dev(xd), dev(qps_d), dev(qst_d))
            @test Array(yd_ra) ≈ yd_cpu atol = 1.0e-4 rtol = 1.0e-4

            # Verify W8A8 lowers to integer dot_general
            qd_w8a8, qps_w8a8, qst_w8a8 = QuantizedDense(
                dense, ps, st;
                weight_config=QuantizationConfig(; bits=8, granularity=:per_axis),
                activation_config=act_cfg_i8,
                activation_scale=act_s_i8,
                activation_zero_point=act_zp_i8,
            )
            hlo_w8a8 = @code_hlo optimize=true qd_w8a8(x_ra, dev(qps_w8a8), dev(qst_w8a8))
            @test contains(repr(hlo_w8a8), "xi8") && contains(repr(hlo_w8a8), "stablehlo.dot_general")
        end

        @testset "QuantizedConv" begin
            conv = Conv((3, 3), 4 => 8, relu; stride=1, pad=1)
            ps, st = Lux.setup(rng, conv)
            x = randn(rng, Float32, 8, 8, 4, 2)
            y_float, _ = conv(x, ps, st)
            x_ra = dev(x)

            act_cfg_i8 = QuantizationConfig(; bits=8, symmetric=false, granularity=:per_tensor)
            act_s_i8, act_zp_i8 = compute_quant_params(x, act_cfg_i8)

            for (name, wcfg, acfg, as, azp, tol_float) in [
                ("Conv INT8 per-tensor weight-only", QuantizationConfig(; bits=8, granularity=:per_tensor), nothing, nothing, nothing, 0.1),
                ("Conv INT8 per-axis weight-only", QuantizationConfig(; bits=8, granularity=:per_axis), nothing, nothing, nothing, 0.1),
                ("Conv INT8 per-axis W8A8", QuantizationConfig(; bits=8, granularity=:per_axis), act_cfg_i8, act_s_i8, act_zp_i8, 0.15),
                ("Conv INT4 per-axis weight-only", QuantizationConfig(; bits=4, granularity=:per_axis), nothing, nothing, nothing, 0.6),
            ]
                @testset "$name" begin
                    qconv, qps, qst = QuantizedConv(
                        conv, ps, st;
                        weight_config=wcfg,
                        activation_config=acfg,
                        activation_scale=as,
                        activation_zero_point=azp,
                    )
                    y_cpu, _ = qconv(x, qps, qst)
                    qps_ra, qst_ra = dev((qps, qst))

                    compiled = Reactant.@compile qconv(x_ra, qps_ra, qst_ra)
                    y_ra, _ = compiled(x_ra, qps_ra, qst_ra)

                    @test Array(y_ra) ≈ y_cpu atol = 1.0e-4 rtol = 1.0e-4
                    @test Array(y_ra) ≈ y_float atol = tol_float rtol = 0.2
                end
            end

            # Cross-correlation = true
            conv_cc = Conv((3, 3), 4 => 6, tanh; cross_correlation=true)
            ps_cc, st_cc = Lux.setup(rng, conv_cc)
            qconv_cc, qps_cc, qst_cc = QuantizedConv(
                conv_cc, ps_cc, st_cc;
                weight_config=QuantizationConfig(; bits=8, granularity=:per_axis),
            )
            y_cc_cpu, _ = qconv_cc(x, qps_cc, qst_cc)
            qps_cc_ra, qst_cc_ra = dev((qps_cc, qst_cc))
            y_cc_ra, _ = @jit qconv_cc(x_ra, qps_cc_ra, qst_cc_ra)
            @test Array(y_cc_ra) ≈ y_cc_cpu atol = 1.0e-4 rtol = 1.0e-4

            # Direct QuantizedConv construction + Lux.setup
            qc_direct = QuantizedConv(
                (3, 3), 4 => 8, relu; pad=1,
                weight_config=QuantizationConfig(; bits=8, granularity=:per_axis),
            )
            qps_cd, qst_cd = Lux.setup(rng, qc_direct)
            y_cd_cpu, _ = qc_direct(x, qps_cd, qst_cd)
            y_cd_ra, _ = @jit qc_direct(x_ra, dev(qps_cd), dev(qst_cd))
            @test Array(y_cd_ra) ≈ y_cd_cpu atol = 1.0e-4 rtol = 1.0e-4
        end

        @testset "quantize_model end-to-end" begin
            # MLP
            mlp = Chain(Dense(32 => 64, relu), Dense(64 => 16))
            ps_mlp, st_mlp = Lux.setup(rng, mlp)
            x_mlp = randn(rng, Float32, 32, 4)
            y_mlp_float, _ = mlp(x_mlp, ps_mlp, st_mlp)

            for wcfg in (
                QuantizationConfig(; bits=8, granularity=:per_axis),
                QuantizationConfig(; bits=4, granularity=:groupwise, group_size=32),
            )
                qmlp, qps_mlp, qst_mlp = quantize_model(mlp, ps_mlp, st_mlp; weight_config=wcfg)
                @test qmlp.layers.layer_1 isa QuantizedDense
                @test qmlp.layers.layer_2 isa QuantizedDense

                y_mlp_cpu, _ = qmlp(x_mlp, qps_mlp, qst_mlp)
                x_mlp_ra = dev(x_mlp)
                qps_mlp_ra, qst_mlp_ra = dev((qps_mlp, qst_mlp))
                compiled_mlp = Reactant.@compile qmlp(x_mlp_ra, qps_mlp_ra, qst_mlp_ra)
                y_mlp_ra, _ = compiled_mlp(x_mlp_ra, qps_mlp_ra, qst_mlp_ra)

                @test Array(y_mlp_ra) ≈ y_mlp_cpu atol = 1.0e-4 rtol = 1.0e-4
                @test Array(y_mlp_ra) ≈ y_mlp_float atol = (wcfg.bits == 8 ? 0.1 : 0.8) rtol = 0.25
            end

            # CNN
            cnn = Chain(
                Conv((3, 3), 4 => 8, relu; pad=1),
                FlattenLayer(),
                Dense(8 * 8 * 8 => 4),
            )
            ps_cnn, st_cnn = Lux.setup(rng, cnn)
            x_cnn = randn(rng, Float32, 8, 8, 4, 2)
            y_cnn_float, _ = cnn(x_cnn, ps_cnn, st_cnn)

            qcnn, qps_cnn, qst_cnn = quantize_model(
                cnn,
                ps_cnn,
                st_cnn;
                weight_config=QuantizationConfig(; bits=8, granularity=:per_axis),
            )
            @test qcnn.layers.layer_1 isa QuantizedConv
            @test qcnn.layers.layer_2 isa FlattenLayer
            @test qcnn.layers.layer_3 isa QuantizedDense

            y_cnn_cpu, _ = qcnn(x_cnn, qps_cnn, qst_cnn)
            x_cnn_ra = dev(x_cnn)
            qps_cnn_ra, qst_cnn_ra = dev((qps_cnn, qst_cnn))
            compiled_cnn = Reactant.@compile qcnn(x_cnn_ra, qps_cnn_ra, qst_cnn_ra)
            y_cnn_ra, _ = compiled_cnn(x_cnn_ra, qps_cnn_ra, qst_cnn_ra)

            @test Array(y_cnn_ra) ≈ y_cnn_cpu atol = 1.0e-4 rtol = 1.0e-4
            @test Array(y_cnn_ra) ≈ y_cnn_float atol = 0.2 rtol = 0.25

            # Filter predicate test
            qcnn_conv_only, _, _ = quantize_model(
                cnn,
                ps_cnn,
                st_cnn;
                filter=(l, kp) -> l isa Conv,
            )
            @test qcnn_conv_only.layers.layer_1 isa QuantizedConv
            @test qcnn_conv_only.layers.layer_3 isa Dense
        end
        end
    end
end
