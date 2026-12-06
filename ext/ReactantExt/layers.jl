# Recurrent Layers
function (r::Lux.Recurrence)(x::AnyTracedRArray, ps, st::NamedTuple)
    N = time_dimension_size(x, r.ordering)

    # execute the first step to get the types
    tmp = get_time_dimension(x, 1, r.ordering)
    carry, st = init_recurrent_state(r.cell, tmp, ps, st)
    (tmp_result, _), _ = r.cell((tmp, carry), ps, st)

    idxs = ntuple(Returns(Colon()), ndims(tmp_result))

    if r.return_sequence isa False
        final_result = similar(tmp_result)
        @trace checkpointing = r.checkpointing mincut = r.mincut for i in 1:N
            (out, carry), st = r.cell((get_time_dimension(x, i, r.ordering), carry), ps, st)
            final_result[idxs...] = out
        end
        return final_result, st
    else
        sequence = similar(tmp_result, size(tmp_result)..., N)
        @trace checkpointing = r.checkpointing mincut = r.mincut for i in 1:N
            (out, carry), st = r.cell((get_time_dimension(x, i, r.ordering), carry), ps, st)
            sequence[idxs..., i] = out
        end
        return eachslice(sequence; dims=ndims(sequence)), st
    end
end

_sliced_dim(x::Base.Slices) = findfirst(l -> !(l isa Colon), x.slicemap)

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
