@doc doc"""
    QuantizationConfig(;
        bits::Int=8,
        signed::Bool=true,
        symmetric::Bool=true,
        granularity::Symbol=:per_tensor,
        group_size::Union{Nothing,Int}=nothing,
        axis::Union{Nothing,Int}=nothing,
    )

Configuration for uniform post-training quantization of weights and activations.

## Fields

  - `bits`: Bit-width for quantization (`4` or `8`). Defaults to `8`.
  - `signed`: Whether to use signed integer storage (`true`) or unsigned (`false`).
    Defaults to `true`.
  - `symmetric`: Whether to use symmetric quantization (`zero_point = 0`, absmax scaling)
    or asymmetric min-max quantization. Defaults to `true`.
  - `granularity`: Quantization granularity, one of `:per_tensor`, `:per_axis`, or
    `:groupwise`. Defaults to `:per_tensor`.
  - `group_size`: Number of elements per group when `granularity == :groupwise`.
    Must be a positive integer when `granularity == :groupwise`.
  - `axis`: Optional dimension override for `:per_axis` or `:groupwise` quantization.
    When `nothing`, defaults to `1` for [`QuantizedDense`](@ref) per-axis weights, `2` for
    [`QuantizedDense`](@ref) group-wise weights, and `ndims(w)` for [`QuantizedConv`](@ref)
    weights.
"""
struct QuantizationConfig
    bits::Int
    signed::Bool
    symmetric::Bool
    granularity::Symbol
    group_size::Union{Nothing,Int}
    axis::Union{Nothing,Int}

    function QuantizationConfig(
        bits::Int,
        signed::Bool,
        symmetric::Bool,
        granularity::Symbol,
        group_size::Union{Nothing,Int},
        axis::Union{Nothing,Int},
    )
        bits in (4, 8) || throw(ArgumentError("`bits` must be 4 or 8, got $(bits)."))
        granularity in (:per_tensor, :per_axis, :groupwise) || throw(
            ArgumentError(
                "`granularity` must be `:per_tensor`, `:per_axis`, or `:groupwise`, got \
                 $(repr(granularity)).",
            ),
        )
        if granularity === :groupwise
            (group_size !== nothing && group_size > 0) || throw(
                ArgumentError(
                    "`group_size` must be a positive `Int` when `granularity == :groupwise`, \
                     got $(repr(group_size)).",
                ),
            )
        elseif group_size !== nothing && group_size <= 0
            throw(ArgumentError("`group_size` must be positive, got $(group_size)."))
        end
        if axis !== nothing && axis <= 0
            throw(ArgumentError("`axis` must be a positive integer, got $(axis)."))
        end
        return new(bits, signed, symmetric, granularity, group_size, axis)
    end
end

function QuantizationConfig(;
    bits::Int=8,
    signed::Bool=true,
    symmetric::Bool=true,
    granularity::Symbol=:per_tensor,
    group_size::Union{Nothing,Int}=nothing,
    axis::Union{Nothing,Int}=nothing,
)
    return QuantizationConfig(bits, signed, symmetric, granularity, group_size, axis)
end

@doc doc"""
    StaticQuantParams(scale, zero_point)

Lightweight wrapper holding compile-time quantization `scale` (`Float64` or
`Vector{Float64}`) and `zero_point` (`Int64` or `Vector{Int64}`).

When transferred with `MLDataDevices` or traced with `Reactant`, `StaticQuantParams` is
preserved on CPU as static Julia metadata so that Reactant's StableHLO quantization ops
receive exact compile-time scale and zero-point attributes.
"""
struct StaticQuantParams{S<:Union{Float64,Vector{Float64}},Z<:Union{Int64,Vector{Int64}}}
    scale::S
    zero_point::Z
end

function StaticQuantParams(scale::Real, zero_point::Integer)
    return StaticQuantParams{Float64,Int64}(Float64(scale), Int64(zero_point))
end

function StaticQuantParams(
    scale::AbstractVector{<:Real}, zero_point::AbstractVector{<:Integer}
)
    length(scale) == length(zero_point) || throw(
        DimensionMismatch(
            "Length of `scale` ($(length(scale))) must match length of `zero_point` \
             ($(length(zero_point))).",
        ),
    )
    return StaticQuantParams{Vector{Float64},Vector{Int64}}(
        Float64[Float64(s) for s in scale], Int64[Int64(zp) for zp in zero_point]
    )
end

function StaticQuantParams(scale::AbstractVector{<:Real}, zero_point::Integer)
    return StaticQuantParams(scale, fill(Int64(zero_point), length(scale)))
end

function StaticQuantParams(scale::Real, zero_point::AbstractVector{<:Integer})
    return StaticQuantParams(fill(Float64(scale), length(zero_point)), zero_point)
end

function Base.:(==)(a::StaticQuantParams, b::StaticQuantParams)
    return a.scale == b.scale && a.zero_point == b.zero_point
end

function Base.hash(a::StaticQuantParams, h::UInt)
    return hash(a.scale, hash(a.zero_point, hash(:StaticQuantParams, h)))
end

Functors.isleaf(::StaticQuantParams) = true
MLDataDevices.isleaf(::StaticQuantParams) = true
Adapt.adapt_storage(::MLDataDevices.AbstractDevice, sqp::StaticQuantParams) = sqp

function _quant_range(bits::Int, signed::Bool)
    if signed
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    end
    return 0, (1 << bits) - 1
end

_storage_eltype(cfg::QuantizationConfig) = (cfg.bits == 8 && !cfg.signed) ? UInt8 : Int8

@inline function _dense_weight_axis(cfg::QuantizationConfig)
    cfg.axis !== nothing && return cfg.axis
    return cfg.granularity === :groupwise ? 2 : 1
end

@inline function _conv_weight_axis(cfg::QuantizationConfig, nd::Int)
    return something(cfg.axis, nd)
end

@doc doc"""
    compute_quant_params(w::AbstractArray, cfg::QuantizationConfig; axis=nothing)

Compute `(scale, zero_point)` quantization parameters for array `w` according to `cfg`.

  - For `:per_tensor`: returns `(scale::Float64, zero_point::Int64)`.
  - For `:per_axis`: returns `(scale::Vector{Float64}, zero_point::Vector{Int64})`.
  - For `:groupwise`: returns `(scale::Array{Float32}, zero_point::Array{Int8})` (or
    `Array{UInt8}` for unsigned 8-bit) with `size(scale, ax) == div(size(w, ax), group_size)`.
"""
function compute_quant_params(
    w::AbstractArray, cfg::QuantizationConfig; axis::Optional{Int}=nothing
)
    qmin, qmax = _quant_range(cfg.bits, cfg.signed)
    min_scale = Float64(eps(Float32))

    if cfg.granularity === :per_tensor
        if cfg.symmetric
            absmax = Float64(maximum(abs, w))
            scale = max(absmax / qmax, min_scale)
            return scale, Int64(0)
        else
            wmin = min(0.0, Float64(minimum(w)))
            wmax = max(0.0, Float64(maximum(w)))
            scale = max((wmax - wmin) / (qmax - qmin), min_scale)
            zp = clamp(round(Int64, qmin - wmin / scale), Int64(qmin), Int64(qmax))
            return scale, zp
        end
    elseif cfg.granularity === :per_axis
        ax = something(axis, cfg.axis, 1)
        1 <= ax <= ndims(w) || throw(
            ArgumentError("`axis` ($(ax)) must be in 1:$(ndims(w)) for array of size $(size(w)).")
        )
        reduce_dims = Tuple(d for d in 1:ndims(w) if d != ax)
        if cfg.symmetric
            absmax = isempty(reduce_dims) ? Float64.(abs.(w)) :
                vec(Float64.(maximum(abs, w; dims=reduce_dims)))
            scale = max.(absmax ./ qmax, min_scale)
            zp = zeros(Int64, length(scale))
            return scale, zp
        else
            wmin = isempty(reduce_dims) ? min.(0.0, Float64.(w)) :
                min.(0.0, vec(Float64.(minimum(w; dims=reduce_dims))))
            wmax = isempty(reduce_dims) ? max.(0.0, Float64.(w)) :
                max.(0.0, vec(Float64.(maximum(w; dims=reduce_dims))))
            scale = max.((wmax .- wmin) ./ (qmax - qmin), min_scale)
            zp = clamp.(round.(Int64, qmin .- wmin ./ scale), Int64(qmin), Int64(qmax))
            return scale, zp
        end
    else
        ax = something(axis, cfg.axis, 1)
        1 <= ax <= ndims(w) || throw(
            ArgumentError("`axis` ($(ax)) must be in 1:$(ndims(w)) for array of size $(size(w)).")
        )
        gs = cfg.group_size::Int
        size(w, ax) % gs == 0 || throw(
            DimensionMismatch(
                "Dimension $(ax) of size $(size(w, ax)) must be divisible by `group_size=$(gs)`."
            ),
        )
        n_groups = div(size(w, ax), gs)
        gshape = (size(w)[1:(ax - 1)]..., gs, n_groups, size(w)[(ax + 1):end]...)
        out_shape = (size(w)[1:(ax - 1)]..., n_groups, size(w)[(ax + 1):end]...)
        wg = reshape(w, gshape)
        storageT = _storage_eltype(cfg)

        if cfg.symmetric
            absmax = Float64.(dropdims(maximum(abs, wg; dims=ax); dims=ax))
            scale = Float32.(max.(absmax ./ qmax, Float64(eps(Float32))))
            zp = zeros(storageT, out_shape)
            return reshape(scale, out_shape), zp
        else
            wmin = min.(0.0, Float64.(dropdims(minimum(wg; dims=ax); dims=ax)))
            wmax = max.(0.0, Float64.(dropdims(maximum(wg; dims=ax); dims=ax)))
            scale_f64 = max.((wmax .- wmin) ./ (qmax - qmin), min_scale)
            zp = storageT.(clamp.(round.(Int, qmin .- wmin ./ scale_f64), qmin, qmax))
            return reshape(Float32.(scale_f64), out_shape), reshape(zp, out_shape)
        end
    end
end

@doc doc"""
    quantize_array(w::AbstractArray, scale, zero_point, cfg::QuantizationConfig; axis=nothing)

Quantize floating-point array `w` using `scale`, `zero_point`, and `cfg`.
Returns `Array{Int8}` (or `Array{UInt8}` when `cfg.bits == 8 && !cfg.signed`).
"""
function quantize_array(
    w::AbstractArray, scale, zero_point, cfg::QuantizationConfig; axis::Optional{Int}=nothing
)
    qmin, qmax = _quant_range(cfg.bits, cfg.signed)
    storageT = _storage_eltype(cfg)
    wf = Float32.(w)

    if cfg.granularity === :per_tensor
        s = Float32(scale)
        zp = Int32(zero_point)
        q = clamp.(round.(Int32, wf ./ s) .+ zp, Int32(qmin), Int32(qmax))
        return storageT.(q)
    elseif cfg.granularity === :per_axis
        ax = something(axis, cfg.axis, 1)
        1 <= ax <= ndims(w) || throw(
            ArgumentError("`axis` ($(ax)) must be in 1:$(ndims(w)) for array of size $(size(w)).")
        )
        bshape = ntuple(d -> d == ax ? size(w, ax) : 1, ndims(w))
        s = reshape(Float32.(scale isa Real ? fill(scale, size(w, ax)) : scale), bshape)
        zp = reshape(
            Int32.(zero_point isa Integer ? fill(zero_point, size(w, ax)) : zero_point),
            bshape,
        )
        q = clamp.(round.(Int32, wf ./ s) .+ zp, Int32(qmin), Int32(qmax))
        return storageT.(q)
    else
        ax = something(axis, cfg.axis, 1)
        1 <= ax <= ndims(w) || throw(
            ArgumentError("`axis` ($(ax)) must be in 1:$(ndims(w)) for array of size $(size(w)).")
        )
        gs = cfg.group_size::Int
        size(w, ax) % gs == 0 || throw(
            DimensionMismatch(
                "Dimension $(ax) of size $(size(w, ax)) must be divisible by `group_size=$(gs)`."
            ),
        )
        n_groups = div(size(w, ax), gs)
        gshape = (size(w)[1:(ax - 1)]..., gs, n_groups, size(w)[(ax + 1):end]...)
        sshape = (size(w)[1:(ax - 1)]..., 1, n_groups, size(w)[(ax + 1):end]...)
        wg = reshape(wf, gshape)
        sg = reshape(Float32.(scale), sshape)
        scaled = wg ./ sg
        if zero_point !== nothing
            scaled = scaled .+ reshape(Float32.(zero_point), sshape)
        end
        q = clamp.(round.(Int32, scaled), Int32(qmin), Int32(qmax))
        return reshape(storageT.(q), size(w))
    end
end

@doc doc"""
    dequantize_array(
        qw::AbstractArray{<:Integer},
        scale,
        zero_point,
        cfg::QuantizationConfig;
        axis=nothing,
        output_type=Float32,
    )

Dequantize integer array `qw` on CPU using `scale`, `zero_point`, and `cfg`.
"""
function dequantize_array(
    qw::AbstractArray{<:Integer},
    scale,
    zero_point,
    cfg::QuantizationConfig;
    axis::Optional{Int}=nothing,
    output_type::Type{T}=Float32,
) where {T<:AbstractFloat}
    if cfg.granularity === :per_tensor
        s = T(scale)
        zp = Int32(zero_point)
        return T.((T.(Int32.(qw) .- zp)) .* s)
    elseif cfg.granularity === :per_axis
        ax = something(axis, cfg.axis, 1)
        1 <= ax <= ndims(qw) || throw(
            ArgumentError(
                "`axis` ($(ax)) must be in 1:$(ndims(qw)) for array of size $(size(qw))."
            ),
        )
        bshape = ntuple(d -> d == ax ? size(qw, ax) : 1, ndims(qw))
        s = reshape(T.(scale isa Real ? fill(scale, size(qw, ax)) : scale), bshape)
        zp = reshape(
            Int32.(zero_point isa Integer ? fill(zero_point, size(qw, ax)) : zero_point),
            bshape,
        )
        return T.((T.(Int32.(qw) .- zp)) .* s)
    else
        ax = something(axis, cfg.axis, 1)
        1 <= ax <= ndims(qw) || throw(
            ArgumentError(
                "`axis` ($(ax)) must be in 1:$(ndims(qw)) for array of size $(size(qw))."
            ),
        )
        gs = cfg.group_size::Int
        size(qw, ax) % gs == 0 || throw(
            DimensionMismatch(
                "Dimension $(ax) of size $(size(qw, ax)) must be divisible by `group_size=$(gs)`."
            ),
        )
        n_groups = div(size(qw, ax), gs)
        gshape = (size(qw)[1:(ax - 1)]..., gs, n_groups, size(qw)[(ax + 1):end]...)
        sshape = (size(qw)[1:(ax - 1)]..., 1, n_groups, size(qw)[(ax + 1):end]...)
        qg = reshape(T.(qw), gshape)
        if zero_point !== nothing
            qg = qg .- reshape(T.(zero_point), sshape)
        end
        sg = reshape(T.(scale), sshape)
        return reshape(T.(qg .* sg), size(qw))
    end
end

function _init_quant_states(
    cfg::QuantizationConfig, dims::NTuple{N,Int}, ax::Int
) where {N}
    if cfg.granularity === :per_tensor
        return (; weight_params=StaticQuantParams(1.0, Int64(0)))
    elseif cfg.granularity === :per_axis
        len = dims[ax]
        return (; weight_params=StaticQuantParams(ones(Float64, len), zeros(Int64, len)))
    else
        gs = cfg.group_size::Int
        dims[ax] % gs == 0 || throw(
            DimensionMismatch(
                "Dimension $(ax) of size $(dims[ax]) must be divisible by `group_size=$(gs)`."
            ),
        )
        n_groups = div(dims[ax], gs)
        s_shape = (dims[1:(ax - 1)]..., n_groups, dims[(ax + 1):end]...)
        storageT = _storage_eltype(cfg)
        return (;
            weight_scale=ones(Float32, s_shape),
            weight_zero_point=zeros(storageT, s_shape),
        )
    end
end

function _build_quant_states(
    w_scale,
    w_zp,
    weight_config::QuantizationConfig,
    activation_config::Optional{QuantizationConfig},
    activation_scale,
    activation_zero_point,
    act_axis_len::Int,
)
    st = if weight_config.granularity === :groupwise
        (; weight_scale=w_scale, weight_zero_point=w_zp)
    else
        (; weight_params=StaticQuantParams(w_scale, w_zp))
    end
    if activation_config !== nothing
        act_s = if activation_scale !== nothing
            activation_scale
        elseif activation_config.granularity === :per_axis
            ones(Float64, act_axis_len)
        else
            1.0
        end
        act_zp = if activation_zero_point !== nothing
            activation_zero_point
        elseif activation_config.granularity === :per_axis
            zeros(Int64, act_axis_len)
        else
            0
        end
        st = merge(st, (; activation_params=StaticQuantParams(act_s, act_zp)))
    end
    return st
end

function _extract_weight_params(l, st::NamedTuple)
    if l.weight_config.granularity === :groupwise
        return st.weight_scale, st.weight_zero_point
    end
    return st.weight_params.scale, st.weight_params.zero_point
end

@doc doc"""
    QuantizedDense(
        in_dims => out_dims,
        activation=identity;
        use_bias=True(),
        weight_config=QuantizationConfig(),
        activation_config=nothing,
    )
    QuantizedDense(
        layer::Dense,
        ps,
        st;
        weight_config=QuantizationConfig(),
        activation_config=nothing,
        activation_scale=nothing,
        activation_zero_point=nothing,
    )

Quantized fully connected layer storing integer-quantized weights (`qweight`) in `ps`
and quantization parameters in `st`.

When converting an existing `Dense` layer with `(layer, ps, st)`, returns `(qlayer, qps, qst)`.
"""
@concrete struct QuantizedDense <: AbstractLuxLayer
    activation
    in_dims <: IntegerType
    out_dims <: IntegerType
    use_bias <: StaticBool
    weight_config::QuantizationConfig
    activation_config::Optional{QuantizationConfig}
end

function QuantizedDense(
    mapping::Pair{<:IntegerType,<:IntegerType},
    activation=identity;
    kwargs...,
)
    return QuantizedDense(first(mapping), last(mapping), activation; kwargs...)
end

function QuantizedDense(
    in_dims::IntegerType,
    out_dims::IntegerType,
    activation=identity;
    use_bias::BoolType=True(),
    weight_config::QuantizationConfig=QuantizationConfig(),
    activation_config::Optional{QuantizationConfig}=nothing,
)
    return QuantizedDense(
        activation, in_dims, out_dims, static(use_bias), weight_config, activation_config
    )
end

function QuantizedDense(
    layer::Dense,
    ps,
    st;
    weight_config::QuantizationConfig=QuantizationConfig(),
    activation_config::Optional{QuantizationConfig}=nothing,
    activation_scale=nothing,
    activation_zero_point=nothing,
)
    ax = _dense_weight_axis(weight_config)
    w_cpu = Array(ps.weight)
    w_scale, w_zp = compute_quant_params(w_cpu, weight_config; axis=ax)
    qweight = quantize_array(w_cpu, w_scale, w_zp, weight_config; axis=ax)
    qps = has_bias(layer) ? (; qweight, bias=copy(Array(ps.bias))) : (; qweight)
    qst = _build_quant_states(
        w_scale,
        w_zp,
        weight_config,
        activation_config,
        activation_scale,
        activation_zero_point,
        Int(layer.in_dims),
    )
    qlayer = QuantizedDense(
        layer.activation,
        layer.in_dims,
        layer.out_dims,
        layer.use_bias,
        weight_config,
        activation_config,
    )
    return qlayer, qps, qst
end

function LuxCore.initialparameters(rng::AbstractRNG, l::QuantizedDense)
    w = kaiming_uniform(
        rng,
        Float32,
        l.out_dims,
        l.in_dims;
        gain=Utils.calculate_gain(l.activation, √5.0f0),
    )
    ax = _dense_weight_axis(l.weight_config)
    scale, zp = compute_quant_params(w, l.weight_config; axis=ax)
    qweight = quantize_array(w, scale, zp, l.weight_config; axis=ax)
    has_bias(l) || return (; qweight)
    return (; qweight, bias=init_linear_bias(rng, nothing, l.in_dims, l.out_dims))
end

function LuxCore.initialstates(::AbstractRNG, l::QuantizedDense)
    ax = _dense_weight_axis(l.weight_config)
    st = _init_quant_states(l.weight_config, (Int(l.out_dims), Int(l.in_dims)), ax)
    if l.activation_config !== nothing
        act_s = l.activation_config.granularity === :per_axis ?
            ones(Float64, Int(l.in_dims)) : 1.0
        act_zp = l.activation_config.granularity === :per_axis ?
            zeros(Int64, Int(l.in_dims)) : 0
        st = merge(st, (; activation_params=StaticQuantParams(act_s, act_zp)))
    end
    return st
end

function LuxCore.parameterlength(l::QuantizedDense)
    return l.out_dims * l.in_dims + has_bias(l) * l.out_dims
end

function LuxCore.outputsize(l::QuantizedDense, x::AbstractArray, ::AbstractRNG)
    return (l.out_dims, size(x)[2:(end - 1)]...)
end

function Base.show(io::IO, d::QuantizedDense)
    print(io, "QuantizedDense($(d.in_dims) => $(d.out_dims)")
    (d.activation == identity) || print(io, ", $(d.activation)")
    has_bias(d) || print(io, ", use_bias=false")
    print(io, ", wbits=$(d.weight_config.bits)")
    d.activation_config !== nothing && print(io, ", abits=$(d.activation_config.bits)")
    return print(io, ")")
end

function _quantized_dense_apply(l::QuantizedDense, x::AbstractArray, ps, st::NamedTuple)
    out_T = eltype(x) <: AbstractFloat ? eltype(x) : Float32
    ax = _dense_weight_axis(l.weight_config)
    w_scale, w_zp = _extract_weight_params(l, st)
    w_dq = dequantize_array(
        ps.qweight, w_scale, w_zp, l.weight_config; axis=ax, output_type=out_T
    )
    x_in = if l.activation_config !== nothing
        act_ax = something(l.activation_config.axis, 1)
        act_s, act_zp = st.activation_params.scale, st.activation_params.zero_point
        qx = quantize_array(x, act_s, act_zp, l.activation_config; axis=act_ax)
        dequantize_array(
            qx, act_s, act_zp, l.activation_config; axis=act_ax, output_type=out_T
        )
    else
        x
    end
    bias = safe_getproperty(ps, Val(:bias))
    σ = NNlib.fast_act(l.activation, x_in)
    return matrix_to_array(
        fused_dense_bias_activation(σ, w_dq, make_abstract_matrix(x_in), bias), x_in
    )
end

@trace function (l::QuantizedDense)(x::AbstractArray, ps, st::NamedTuple)
    return _quantized_dense_apply(l, x, ps, st), st
end

@doc doc"""
    QuantizedConv(
        k::Tuple{Vararg{IntegerType}},
        (in_chs => out_chs)::Pair{<:IntegerType,<:IntegerType},
        activation=identity;
        stride=1,
        pad=0,
        dilation=1,
        groups=1,
        use_bias=True(),
        cross_correlation=False(),
        weight_config=QuantizationConfig(),
        activation_config=nothing,
    )
    QuantizedConv(
        layer::Conv,
        ps,
        st;
        weight_config=QuantizationConfig(),
        activation_config=nothing,
        activation_scale=nothing,
        activation_zero_point=nothing,
    )

Quantized convolutional layer mirroring [`Conv`](@ref), storing integer-quantized weights
(`qweight`) in `ps` and quantization parameters in `st`.

When converting an existing `Conv` layer with `(layer, ps, st)`, returns `(qlayer, qps, qst)`.
"""
@concrete struct QuantizedConv <: AbstractLuxLayer
    activation
    in_chs <: IntegerType
    out_chs <: IntegerType
    kernel_size <: Tuple{Vararg{IntegerType}}
    stride <: Tuple{Vararg{IntegerType}}
    pad <: Tuple{Vararg{IntegerType}}
    dilation <: Tuple{Vararg{IntegerType}}
    groups <: IntegerType
    use_bias <: StaticBool
    cross_correlation <: StaticBool
    weight_config::QuantizationConfig
    activation_config::Optional{QuantizationConfig}
end

function QuantizedConv(
    k::Tuple{Vararg{IntegerType}},
    ch::Pair{<:IntegerType,<:IntegerType},
    activation=identity;
    stride=1,
    pad=0,
    dilation=1,
    groups=1,
    use_bias::BoolType=True(),
    cross_correlation::BoolType=False(),
    weight_config::QuantizationConfig=QuantizationConfig(),
    activation_config::Optional{QuantizationConfig}=nothing,
)
    stride = Utils.expand(Val(length(k)), stride)
    dilation = Utils.expand(Val(length(k)), dilation)
    pad = Lux.calc_padding(pad, k, dilation, stride)

    ch[1] % groups == 0 ||
        throw(DimensionMismatch("Input channel dimension must be divisible by groups."))
    ch[2] % groups == 0 ||
        throw(DimensionMismatch("Output channel dimension must be divisible by groups."))
    @assert allequal(length, (stride, dilation, k))

    return QuantizedConv(
        activation,
        first(ch),
        last(ch),
        k,
        stride,
        pad,
        dilation,
        groups,
        static(use_bias),
        static(cross_correlation),
        weight_config,
        activation_config,
    )
end

function QuantizedConv(
    layer::Conv,
    ps,
    st;
    weight_config::QuantizationConfig=QuantizationConfig(),
    activation_config::Optional{QuantizationConfig}=nothing,
    activation_scale=nothing,
    activation_zero_point=nothing,
)
    w_cpu = Array(ps.weight)
    ax = _conv_weight_axis(weight_config, ndims(w_cpu))
    w_scale, w_zp = compute_quant_params(w_cpu, weight_config; axis=ax)
    qweight = quantize_array(w_cpu, w_scale, w_zp, weight_config; axis=ax)
    qps = has_bias(layer) ? (; qweight, bias=copy(Array(ps.bias))) : (; qweight)
    qst = _build_quant_states(
        w_scale,
        w_zp,
        weight_config,
        activation_config,
        activation_scale,
        activation_zero_point,
        Int(layer.in_chs),
    )
    qlayer = QuantizedConv(
        layer.activation,
        layer.in_chs,
        layer.out_chs,
        layer.kernel_size,
        layer.stride,
        layer.pad,
        layer.dilation,
        layer.groups,
        layer.use_bias,
        layer.cross_correlation,
        weight_config,
        activation_config,
    )
    return qlayer, qps, qst
end

function LuxCore.initialparameters(rng::AbstractRNG, c::QuantizedConv)
    w = init_conv_weight(
        rng, nothing, c.kernel_size, c.in_chs, c.out_chs, c.groups, c.activation
    )
    ax = _conv_weight_axis(c.weight_config, ndims(w))
    scale, zp = compute_quant_params(w, c.weight_config; axis=ax)
    qweight = quantize_array(w, scale, zp, c.weight_config; axis=ax)
    has_bias(c) || return (; qweight)
    return (;
        qweight,
        bias=init_conv_bias(rng, nothing, c.kernel_size, c.in_chs, c.out_chs, c.groups),
    )
end

function LuxCore.initialstates(::AbstractRNG, c::QuantizedConv)
    w_dims = (c.kernel_size..., Int(c.in_chs ÷ c.groups), Int(c.out_chs))
    ax = _conv_weight_axis(c.weight_config, length(w_dims))
    st = _init_quant_states(c.weight_config, w_dims, ax)
    if c.activation_config !== nothing
        act_s = c.activation_config.granularity === :per_axis ?
            ones(Float64, Int(c.in_chs)) : 1.0
        act_zp = c.activation_config.granularity === :per_axis ?
            zeros(Int64, Int(c.in_chs)) : 0
        st = merge(st, (; activation_params=StaticQuantParams(act_s, act_zp)))
    end
    return st
end

function LuxCore.parameterlength(c::QuantizedConv)
    return prod(c.kernel_size) * c.in_chs * c.out_chs ÷ c.groups + has_bias(c) * c.out_chs
end

function Base.show(io::IO, l::QuantizedConv)
    print(io, "QuantizedConv(", l.kernel_size)
    print(io, ", ", l.in_chs, " => ", l.out_chs)
    l.activation == identity || print(io, ", ", l.activation)
    has_bias(l) || print(io, ", use_bias=false")
    known(l.cross_correlation) && print(io, ", cross_correlation=true")
    print(io, ", wbits=$(l.weight_config.bits)")
    l.activation_config !== nothing && print(io, ", abits=$(l.activation_config.bits)")
    return print(io, ")")
end

function _quantized_conv_apply(l::QuantizedConv, x::AbstractArray, ps, st::NamedTuple)
    out_T = eltype(x) <: AbstractFloat ? eltype(x) : Float32
    ax = _conv_weight_axis(l.weight_config, ndims(ps.qweight))
    w_scale, w_zp = _extract_weight_params(l, st)
    w_dq = dequantize_array(
        ps.qweight, w_scale, w_zp, l.weight_config; axis=ax, output_type=out_T
    )
    x_in = if l.activation_config !== nothing
        act_ax = something(l.activation_config.axis, ndims(x) - 1)
        act_s, act_zp = st.activation_params.scale, st.activation_params.zero_point
        qx = quantize_array(x, act_s, act_zp, l.activation_config; axis=act_ax)
        dequantize_array(
            qx, act_s, act_zp, l.activation_config; axis=act_ax, output_type=out_T
        )
    else
        x
    end
    cdims = construct_crosscor_convdims(
        l.cross_correlation,
        DenseConvDims(x_in, w_dq; l.stride, padding=l.pad, l.dilation, l.groups),
    )
    bias = safe_getproperty(ps, Val(:bias))
    σ = NNlib.fast_act(l.activation, x_in)
    return fused_conv_bias_activation(σ, w_dq, x_in, bias, cdims)
end

@trace function (l::QuantizedConv)(x::AbstractArray, ps, st::NamedTuple)
    return _quantized_conv_apply(l, x, ps, st), st
end

@doc doc"""
    quantize_model(
        model,
        ps,
        st;
        weight_config=QuantizationConfig(),
        activation_config=nothing,
        filter=(l, kp) -> l isa Union{Dense,Conv},
    )

Walk `model` with [`layer_map`](@ref) and replace matching `Dense` and `Conv` layers with
[`QuantizedDense`](@ref) and [`QuantizedConv`](@ref), returning `(qmodel, qps, qst)`.
"""
function quantize_model(
    model::AbstractLuxLayer,
    ps,
    st::NamedTuple;
    weight_config::QuantizationConfig=QuantizationConfig(),
    activation_config::Optional{QuantizationConfig}=nothing,
    filter::F=(l, kp) -> l isa Union{Dense,Conv},
) where {F}
    return layer_map(model, ps, st) do layer, ps_, st_, kp
        filter(layer, kp) || return layer, ps_, st_
        if layer isa Dense
            return QuantizedDense(layer, ps_, st_; weight_config, activation_config)
        elseif layer isa Conv
            return QuantizedConv(layer, ps_, st_; weight_config, activation_config)
        end
        return layer, ps_, st_
    end
end
