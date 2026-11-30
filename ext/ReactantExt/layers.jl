# Recurrent Layers
function _recurrence_reactant_unrolled(
    r::Lux.Recurrence, x::AnyTracedRArray, ::Val{d}, ps, st::NamedTuple
) where {d}
    N = size(x, d)
    front_idxs = ntuple(Returns(Colon()), d - 1)
    back_idxs = ntuple(Returns(Colon()), ndims(x) - d)
    (out, carry), st = LuxCore.apply(r.cell, x[front_idxs..., 1, back_idxs...], ps, st)
    if r.return_sequence isa False
        for i in 2:N
            (out, carry), st = LuxCore.apply(
                r.cell, (x[front_idxs..., i, back_idxs...], carry), ps, st
            )
        end
        return out, st
    else
        outs = Vector{typeof(out)}(undef, N)
        outs[1] = out
        for i in 2:N
            (out, carry), st = LuxCore.apply(
                r.cell, (x[front_idxs..., i, back_idxs...], carry), ps, st
            )
            outs[i] = out
        end
        return outs, st
    end
end

function _recurrence_reactant(
    r::Lux.Recurrence, x::AnyTracedRArray, ::Val{d}, ps, st::NamedTuple
) where {d}
    if ndims(x) == 2
        x3, d3 = if d == 2
            ReactantCore.materialize_traced_array(reshape(x, size(x, 1), 1, size(x, 2))), Val(3)
        else
            ReactantCore.materialize_traced_array(reshape(x, size(x, 1), size(x, 2), 1)), Val(1)
        end
        res, st = _recurrence_reactant(r, x3, d3, ps, st)
        if r.return_sequence isa False
            return (
                ReactantCore.materialize_traced_array(
                    reshape(res, size(res, 1), size(res)[3:end]...)
                ),
                st,
            )
        else
            p = res isa Base.Slices ? parent(res) : stack(res)
            p_unbatched = ReactantCore.materialize_traced_array(
                reshape(p, size(p, 1), size(p)[3:end]...)
            )
            return eachslice(p_unbatched; dims=ndims(p_unbatched)), st
        end
    end

    N = size(x, d)
    front_idxs = ntuple(Returns(Colon()), d - 1)
    back_idxs = ntuple(Returns(Colon()), ndims(x) - d)

    # execute the first step to get the types
    tmp = x[front_idxs..., 1, back_idxs...]
    if !applicable(init_recurrent_state, r.cell, tmp, ps, st)
        return _recurrence_reactant_unrolled(r, x, Val(d), ps, st)
    end

    carry, st = init_recurrent_state(r.cell, tmp, ps, st)
    (tmp_result, _), _ = r.cell((tmp, carry), ps, st)

    idxs = ntuple(Returns(Colon()), ndims(tmp_result))

    if r.return_sequence isa False
        final_result = similar(tmp_result)
        @trace checkpointing = r.checkpointing mincut = r.mincut for i in 1:N
            (out, carry), st = r.cell((x[front_idxs..., i, back_idxs...], carry), ps, st)
            final_result[idxs...] = out
        end
        return final_result, st
    else
        sequence = similar(tmp_result, size(tmp_result)..., N)
        @trace checkpointing = r.checkpointing mincut = r.mincut for i in 1:N
            (out, carry), st = r.cell((x[front_idxs..., i, back_idxs...], carry), ps, st)
            sequence[idxs..., i] = out
        end
        return eachslice(sequence; dims=ndims(sequence)), st
    end
end

function _time_dimension(::Val{N}, ::Lux.BatchLastIndex) where {N}
    return N == 2 ? Val(N) : Val(N - 1)
end
_time_dimension(::Val{N}, ::Lux.TimeLastIndex) where {N} = Val(N)

function (r::Lux.Recurrence)(x::AnyTracedRArray, ps, st::NamedTuple)
    return _recurrence_reactant(r, x, _time_dimension(Val(ndims(x)), r.ordering), ps, st)
end

_sliced_dim(x::Base.Slices) = findfirst(l -> !(l isa Colon), x.slicemap)

for R in (False, True)
    @eval function (r::Lux.Recurrence{$R})(
        x::Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1}, ps, st::NamedTuple
    )
        if isempty(x)
            return invoke(r, Tuple{AbstractVector,typeof(ps),typeof(st)}, x, ps, st)
        end
        d = _sliced_dim(x)
        return _recurrence_reactant(r, parent(x), Val(d), ps, st)
    end

    @eval function (r::Lux.Recurrence{$R})(
        x::AbstractVector{<:AnyTracedRArray}, ps, st::NamedTuple
    )
        if isempty(x) || !allequal(size, x) || ndims(first(x)) == 0
            return invoke(r, Tuple{AbstractVector,typeof(ps),typeof(st)}, x, ps, st)
        end
        p = stack(x)
        return _recurrence_reactant(r, p, Val(ndims(p)), ps, st)
    end
end

for T in (
    Lux.ReverseSequence{Nothing},
    Lux.ReverseSequence{<:Lux.AbstractTimeSeriesDataBatchOrdering},
)
    @eval function (r::$T)(
        x::Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1}, _, st::NamedTuple
    )
        d = _sliced_dim(x)
        return eachslice(reverse(parent(x); dims=d); dims=d), st
    end
end

_merge_bidirectional_slices(::Nothing, fwd_out, bwd_out) = (fwd_out, bwd_out)

function _merge_bidirectional_slices(
    conn::Broadcast.BroadcastFunction,
    fwd_out::Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1},
    bwd_out::Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1},
)
    d = _sliced_dim(fwd_out)
    if d == _sliced_dim(bwd_out)
        f = conn.f
        if f === vcat && d > 1
            return eachslice(cat(parent(fwd_out), parent(bwd_out); dims=1); dims=d)
        elseif f === hcat && d > 2
            return eachslice(cat(parent(fwd_out), parent(bwd_out); dims=2); dims=d)
        elseif (f === +) || (f === -)
            return eachslice(f.(parent(fwd_out), parent(bwd_out)); dims=d)
        end
    end
    return conn(fwd_out, bwd_out)
end

_merge_bidirectional_slices(conn, fwd_out, bwd_out) = conn(fwd_out, bwd_out)

function (b::Lux.BidirectionalRNN)(
    x::Union{AnyTracedRArray,Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1}},
    ps,
    st::NamedTuple,
)
    layers = b.model.layers
    fwd_out, st_fwd = LuxCore.apply(layers.forward_rnn, x, ps.forward_rnn, st.forward_rnn)
    bwd_out, st_bwd = LuxCore.apply(
        layers.backward_rnn, x, ps.backward_rnn, st.backward_rnn
    )
    st_new = (; forward_rnn=st_fwd, backward_rnn=st_bwd)
    out = _merge_bidirectional_slices(b.model.connection, fwd_out, bwd_out)
    return out, st_new
end

function _compatible_loop_value(a::AnyTracedRArray, b::AnyTracedRArray)
    return size(a) == size(b) &&
           Reactant.unwrapped_eltype(a) == Reactant.unwrapped_eltype(b)
end
function _compatible_loop_value(a::NamedTuple{K}, b::NamedTuple{K}) where {K}
    return all(k -> _compatible_loop_value(getfield(a, k), getfield(b, k)), K)
end
function _compatible_loop_value(a::Tuple, b::Tuple)
    length(a) == length(b) || return false
    return all(i -> _compatible_loop_value(a[i], b[i]), eachindex(a))
end
_compatible_loop_value(a, b) = typeof(a) === typeof(b)

# Container Layers
function Lux.repeatedlayer(
    ::Lux.RepeatedLayer{N,True}, model, x::AnyTracedRArray, ps, st
) where {N}
    n = known(N)
    n <= 0 && return x, st
    n == 1 && return LuxCore.apply(model, (x, x), ps, st)
    y1, st1 = LuxCore.apply(model, (x, x), ps, st)
    if _compatible_loop_value(y1, x) && _compatible_loop_value(st1, st)
        y = copy(x)
        @trace for _ in 1:n
            y, st = LuxCore.apply(model, (y, x), ps, st)
        end
        return y, st
    end
    y, st = y1, st1
    for _ in 2:n
        y, st = LuxCore.apply(model, (y, x), ps, st)
    end
    return y, st
end
