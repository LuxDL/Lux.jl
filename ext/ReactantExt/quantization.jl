# StaticQuantParams tracing: treat as static compile-time metadata on CPU
function Reactant.make_tracer(
    seen,
    @nospecialize(sqp::Lux.Experimental.StaticQuantParams),
    @nospecialize(path),
    mode;
    kwargs...,
)
    if mode == Reactant.TracedToTypes
        push!(path, sqp)
        return nothing
    end
    return sqp
end

function Reactant.traced_type_inner(
    @nospecialize(T::Type{<:Lux.Experimental.StaticQuantParams}),
    seen,
    @nospecialize(mode::Reactant.TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime),
)
    return T
end

function _broadcast_param_to(
    val::Real, target_shape::Vector{Int}, axis::Nothing, ::Type{T}
) where {T}
    return Reactant.Ops.fill(T(val), target_shape)
end

function _broadcast_param_to(
    val::AbstractVector, target_shape::Vector{Int}, axis::Int, ::Type{T}
) where {T}
    return Reactant.Ops.broadcast_in_dim(
        Reactant.Ops.constant(T.(val)), [axis], target_shape
    )
end

function _dequantize_weight_traced(
    qw::TracedRArray{QT,N}, scale, zero_point, axis::Union{Nothing,Int}
) where {QT<:Integer,N}
    q_shape = collect(Int, size(qw))
    qf = convert(TracedRArray{Float32,N}, qw)
    if !all(iszero, zero_point)
        zp_b = _broadcast_param_to(zero_point, q_shape, axis, Float32)
        qf = Reactant.Ops.subtract(qf, zp_b)
    end
    s_b = _broadcast_param_to(scale, q_shape, axis, Float32)
    return Reactant.Ops.multiply(qf, s_b)
end

function _lift_quantized_weight(
    qw::TracedRArray{QT,N},
    scale,
    zero_point,
    cfg::Lux.Experimental.QuantizationConfig,
    axis::Union{Nothing,Int},
) where {QT<:Integer,N}
    expected_storage = cfg.signed ? Int8 : UInt8
    if cfg.bits == 8 && QT === expected_storage
        quant_ty = Reactant.Ops._build_uniform_quant_type(;
            scale,
            zero_point,
            bits=8,
            signed=cfg.signed,
            axis,
            axis_size=axis === nothing ? nothing : size(qw, axis),
            expressed_type=Float32,
        )
        res_ty = Reactant.MLIR.IR.TensorType(collect(Int, size(qw)), quant_ty)
        res = Reactant.MLIR.IR.result(
            Reactant.MLIR.Dialects.stablehlo.bitcast_convert(qw.mlir_data; result_0=res_ty),
            1,
        )
        return TracedRArray{QT,N}((), res, size(qw))
    end
    # 4-bit weights are stored in Int8 containers; dequantize and emit uniform_quantize
    # with !quant.uniform<i4/u4:f32, ...> so StableHLO lowering sees exact 4-bit type.
    w_dq = _dequantize_weight_traced(qw, scale, zero_point, axis)
    return Reactant.Ops.uniform_quantize(
        w_dq;
        scale,
        zero_point,
        bits=cfg.bits,
        signed=cfg.signed,
        axis,
        expressed_type=Float32,
    )
end

function _maybe_fake_quantize_input(
    x::TracedRArray{T,N},
    act_cfg::Nothing,
    st::NamedTuple,
    default_axis::Int,
) where {T,N}
    return x
end

function _maybe_fake_quantize_input(
    x::TracedRArray{T,N},
    act_cfg::Lux.Experimental.QuantizationConfig,
    st::NamedTuple,
    default_axis::Int,
) where {T,N}
    act_s, act_zp = st.activation_params.scale, st.activation_params.zero_point
    act_axis = act_cfg.granularity === :per_tensor ? nothing : something(act_cfg.axis, default_axis)
    xq = Reactant.Ops.uniform_quantize(
        x;
        scale=act_s,
        zero_point=act_zp,
        bits=act_cfg.bits,
        signed=act_cfg.signed,
        axis=act_axis,
        expressed_type=Float32,
    )
    return Reactant.Ops.uniform_dequantize(xq; result_type=T)
end

function Lux.Experimental._quantized_dense_apply(
    l::Lux.Experimental.QuantizedDense, x::AnyTracedRArray, ps, st::NamedTuple
)
    x_mat = ReactantCore.materialize_traced_array(
        Lux.make_abstract_matrix(ReactantCore.materialize_traced_array(x))
    )
    x_f32 = Reactant.unwrapped_eltype(x_mat) === Float32 ? x_mat :
        convert(TracedRArray{Float32,2}, x_mat)
    qw = ReactantCore.materialize_traced_array(ps.qweight)
    ax = Lux.Experimental._dense_weight_axis(l.weight_config)
    w_scale, w_zp = Lux.Experimental._extract_weight_params(l, st)

    z_mat = if l.weight_config.granularity === :groupwise
        w_dq = Reactant.Ops.group_dequantize(
            qw,
            ReactantCore.materialize_traced_array(w_scale),
            ReactantCore.materialize_traced_array(w_zp);
            axis=ax,
            group_size=l.weight_config.group_size,
            output_type=Float32,
        )
        x_in = _maybe_fake_quantize_input(x_f32, l.activation_config, st, 1)
        Reactant.Ops.dot_general(w_dq, x_in; contracting_dimensions=([2], [1]))
    else
        w_axis = l.weight_config.granularity === :per_tensor ? nothing : ax
        if all(iszero, w_zp)
            wq = _lift_quantized_weight(qw, w_scale, w_zp, l.weight_config, w_axis)
            if l.activation_config === nothing
                z_t = Reactant.Ops.dot_general(
                    x_f32, wq; contracting_dimensions=([1], [2])
                )
                permutedims(z_t, (2, 1))
            else
                act_s, act_zp = st.activation_params.scale, st.activation_params.zero_point
                act_axis = l.activation_config.granularity === :per_tensor ? nothing :
                    something(l.activation_config.axis, 1)
                if act_axis === nothing && (w_axis === nothing || w_axis == 1)
                    xq = Reactant.Ops.uniform_quantize(
                        x_f32;
                        scale=act_s,
                        zero_point=act_zp,
                        bits=l.activation_config.bits,
                        signed=l.activation_config.signed,
                        axis=nothing,
                        expressed_type=Float32,
                    )
                    out_ty = if w_axis === nothing
                        Reactant.MLIR.IR.UniformQuantizedType(
                            Reactant.MLIR.IR.IntegerType(32),
                            Reactant.MLIR.IR.Type(Float32),
                            Float64(act_s) * Float64(w_scale),
                            0,
                        )
                    else
                        Reactant.Ops._build_uniform_quant_type(;
                            scale=Float64(act_s) .* Float64.(w_scale),
                            zero_point=0,
                            bits=32,
                            signed=true,
                            axis=2,
                            axis_size=Int(l.out_dims),
                            expressed_type=Float32,
                        )
                    end
                    z_q = Reactant.Ops.dot_general(
                        xq, wq; contracting_dimensions=([1], [2]), output_type=out_ty
                    )
                    z_t = Reactant.Ops.uniform_dequantize(z_q; result_type=Float32)
                    permutedims(z_t, (2, 1))
                else
                    x_qdq = _maybe_fake_quantize_input(x_f32, l.activation_config, st, 1)
                    z_t = Reactant.Ops.dot_general(
                        x_qdq, wq; contracting_dimensions=([1], [2])
                    )
                    permutedims(z_t, (2, 1))
                end
            end
        else
            w_dq = _dequantize_weight_traced(qw, w_scale, w_zp, w_axis)
            x_in = _maybe_fake_quantize_input(x_f32, l.activation_config, st, 1)
            Reactant.Ops.dot_general(w_dq, x_in; contracting_dimensions=([2], [1]))
        end
    end

    bias = Lux.safe_getproperty(ps, Val(:bias))
    σ = NNlib.fast_act(l.activation, x)
    out_mat = LuxLib.bias_activation(σ, z_mat, bias)
    return Lux.matrix_to_array(out_mat, x)
end

function Lux.Experimental._quantized_conv_apply(
    l::Lux.Experimental.QuantizedConv, x::AnyTracedRArray, ps, st::NamedTuple
)
    x_in = ReactantCore.materialize_traced_array(x)
    N = ndims(x_in)
    x_f32 = Reactant.unwrapped_eltype(x_in) === Float32 ? x_in :
        convert(TracedRArray{Float32,N}, x_in)
    qw = ReactantCore.materialize_traced_array(ps.qweight)

    cdims = Lux.construct_crosscor_convdims(
        l.cross_correlation,
        NNlib.DenseConvDims(
            x_f32, qw; stride=l.stride, padding=l.pad, dilation=l.dilation, groups=l.groups
        ),
    )
    if !NNlib.flipkernel(cdims)
        qw = @opcall reverse(qw; dimensions=collect(Int64, 1:(N - 2)))
    end

    out_size = Int64[NNlib.output_size(cdims)..., Int64(l.out_chs), Int64(size(x_f32, N))]
    padding = reshape(collect(Int64, NNlib.padding(cdims)), 2, :)
    window_strides = collect(Int64, NNlib.stride(cdims))
    rhs_dilation = collect(Int64, NNlib.dilation(cdims))
    feature_group_count = Int64(NNlib.groupcount(cdims))
    input_spatial_dims = collect(Int64, 1:(N - 2))
    kernel_spatial_dims = collect(Int64, 1:(N - 2))
    output_spatial_dims = collect(Int64, 1:(N - 2))

    conv_kwargs = (;
        window_strides,
        input_batch_dim=Int64(N),
        input_feature_dim=Int64(N - 1),
        input_spatial_dims,
        kernel_input_dim=Int64(N - 1),
        kernel_output_dim=Int64(N),
        kernel_spatial_dims,
        output_batch_dim=Int64(N),
        output_feature_dim=Int64(N - 1),
        output_spatial_dims,
        padding,
        rhs_dilation,
        feature_group_count,
        batch_group_count=Int64(1),
    )

    ax = Lux.Experimental._conv_weight_axis(l.weight_config, N)
    w_scale, w_zp = Lux.Experimental._extract_weight_params(l, st)

    y_conv = if l.weight_config.granularity === :groupwise
        w_dq = Reactant.Ops.group_dequantize(
            qw,
            ReactantCore.materialize_traced_array(w_scale),
            ReactantCore.materialize_traced_array(w_zp);
            axis=ax,
            group_size=l.weight_config.group_size,
            output_type=Float32,
        )
        x_act = _maybe_fake_quantize_input(x_f32, l.activation_config, st, N - 1)
        Reactant.Ops.convolution(out_size, x_act, w_dq; conv_kwargs...)
    else
        w_axis = l.weight_config.granularity === :per_tensor ? nothing : ax
        if all(iszero, w_zp)
            wq = _lift_quantized_weight(qw, w_scale, w_zp, l.weight_config, w_axis)
            if l.activation_config === nothing
                Reactant.Ops.convolution(out_size, x_f32, wq; conv_kwargs...)
            else
                act_s, act_zp = st.activation_params.scale, st.activation_params.zero_point
                act_axis = l.activation_config.granularity === :per_tensor ? nothing :
                    something(l.activation_config.axis, N - 1)
                if act_axis === nothing && (w_axis === nothing || w_axis == N)
                    xq = Reactant.Ops.uniform_quantize(
                        x_f32;
                        scale=act_s,
                        zero_point=act_zp,
                        bits=l.activation_config.bits,
                        signed=l.activation_config.signed,
                        axis=nothing,
                        expressed_type=Float32,
                    )
                    out_ty = if w_axis === nothing
                        Reactant.MLIR.IR.UniformQuantizedType(
                            Reactant.MLIR.IR.IntegerType(32),
                            Reactant.MLIR.IR.Type(Float32),
                            Float64(act_s) * Float64(w_scale),
                            0,
                        )
                    else
                        Reactant.Ops._build_uniform_quant_type(;
                            scale=Float64(act_s) .* Float64.(w_scale),
                            zero_point=0,
                            bits=32,
                            signed=true,
                            axis=N - 1,
                            axis_size=Int(l.out_chs),
                            expressed_type=Float32,
                        )
                    end
                    y_q = Reactant.Ops.convolution(
                        out_size, xq, wq; conv_kwargs..., output_type=out_ty
                    )
                    Reactant.Ops.uniform_dequantize(y_q; result_type=Float32)
                else
                    x_act = _maybe_fake_quantize_input(x_f32, l.activation_config, st, N - 1)
                    Reactant.Ops.convolution(out_size, x_act, wq; conv_kwargs...)
                end
            end
        else
            w_dq = _dequantize_weight_traced(qw, w_scale, w_zp, w_axis)
            x_act = _maybe_fake_quantize_input(x_f32, l.activation_config, st, N - 1)
            Reactant.Ops.convolution(out_size, x_act, w_dq; conv_kwargs...)
        end
    end

    bias = Lux.safe_getproperty(ps, Val(:bias))
    σ = NNlib.fast_act(l.activation, x_in)
    return LuxLib.bias_activation(σ, y_conv, bias)
end

function Lux.Experimental._fake_quantize_apply(
    x::AnyTracedRArray,
    quant_params,
    cfg::Lux.Experimental.QuantizationConfig,
    ste::Bool,
    axis::Union{Nothing,Int},
)
    x_mat = ReactantCore.materialize_traced_array(x)
    T = Reactant.unwrapped_eltype(x_mat)
    scale, zero_point = Lux.Experimental._extract_qp(quant_params)

    if cfg.granularity === :groupwise
        ax = something(axis, cfg.axis, 1)
        gs = cfg.group_size::Int
        x_shape = collect(Int, size(x_mat))
        N = length(x_shape)
        @assert 1 <= ax <= N "axis ($ax) must be in 1:$N"
        @assert x_shape[ax] % gs == 0 "dimension $ax of size $(x_shape[ax]) must be divisible by group_size=$gs"
        n_groups = div(x_shape[ax], gs)
        grouped_shape = Int[
            x_shape[1:(ax - 1)]..., gs, n_groups, x_shape[(ax + 1):end]...
        ]
        bcast_dims = Int[1:(ax - 1)..., (ax + 1):(N + 1)...]

        s_traced = scale isa AnyTracedRArray ?
            ReactantCore.materialize_traced_array(scale) :
            Reactant.Ops.constant(T.(scale))
        if Reactant.unwrapped_eltype(s_traced) !== T
            s_traced = convert(TracedRArray{T,ndims(s_traced)}, s_traced)
        end
        s_b = Reactant.Ops.broadcast_in_dim(s_traced, bcast_dims, grouped_shape)

        qmin_i, qmax_i = Lux.Experimental._quant_range(cfg.bits, cfg.signed)
        qmin_fill = Reactant.Ops.fill(T(qmin_i), grouped_shape)
        qmax_fill = Reactant.Ops.fill(T(qmax_i), grouped_shape)

        zp_traced = if zero_point === nothing
            nothing
        else
            zp_raw = zero_point isa AnyTracedRArray ?
                ReactantCore.materialize_traced_array(zero_point) :
                Reactant.Ops.constant(T.(zero_point))
            Reactant.unwrapped_eltype(zp_raw) === T ? zp_raw :
                convert(TracedRArray{T,ndims(zp_raw)}, zp_raw)
        end

        qmin_g, qmax_g = if zp_traced === nothing
            (
                Reactant.Ops.multiply(qmin_fill, s_b),
                Reactant.Ops.multiply(qmax_fill, s_b),
            )
        else
            zp_b = Reactant.Ops.broadcast_in_dim(zp_traced, bcast_dims, grouped_shape)
            (
                Reactant.Ops.multiply(Reactant.Ops.subtract(qmin_fill, zp_b), s_b),
                Reactant.Ops.multiply(Reactant.Ops.subtract(qmax_fill, zp_b), s_b),
            )
        end

        qmin_arr = Reactant.Ops.reshape(qmin_g, x_shape)
        qmax_arr = Reactant.Ops.reshape(qmax_g, x_shape)
        x_c = Reactant.Ops.clamp(qmin_arr, x_mat, qmax_arr)

        q = Reactant.Ops.group_quantize(
            x_c,
            s_traced,
            zp_traced;
            axis=ax,
            group_size=gs,
            bits=cfg.bits,
            signed=cfg.signed,
        )
        x_q = Reactant.Ops.group_dequantize(
            q,
            s_traced,
            zp_traced;
            axis=ax,
            group_size=gs,
            output_type=T,
        )
        if ste
            delta = Reactant.Ops.subtract(x_q, x_c)
            return Reactant.Ops.add(x_c, Reactant.Ops.ignore_derivatives(delta))
        end
        return x_q
    end

    ax = cfg.granularity === :per_tensor ? nothing : something(axis, cfg.axis, 1)
    return Reactant.Ops.fake_quantize(
        x_mat;
        scale=scale,
        zero_point=zero_point,
        bits=cfg.bits,
        signed=cfg.signed,
        axis=ax,
        ste=ste,
    )
end
