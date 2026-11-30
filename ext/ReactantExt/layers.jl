# Recurrent Layers
function _recurrence_reactant(
    r::Lux.Recurrence, x::AnyTracedRArray, ::Val{d}, ps, st::NamedTuple
) where {d}
    N = size(x, d)
    front_idxs = ntuple(Returns(Colon()), d - 1)
    back_idxs = ntuple(Returns(Colon()), ndims(x) - d)

    # execute the first step to get the types
    tmp = x[front_idxs..., 1, back_idxs...]
    carry, _ = init_recurrent_state(r.cell, tmp, ps, st)
    (tmp_result, _), _ = r.cell(tmp, ps, st)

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
        d = _sliced_dim(x)
        return _recurrence_reactant(r, parent(x), Val(d), ps, st)
    end

    @eval function (r::Lux.Recurrence{$R})(
        x::AbstractVector{<:AnyTracedRArray}, ps, st::NamedTuple
    )
        p = stack(x)
        return _recurrence_reactant(r, p, Val(ndims(p)), ps, st)
    end
end

function (r::Lux.ReverseSequence{Nothing})(
    x::Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1}, _, st::NamedTuple
)
    d = _sliced_dim(x)
    return eachslice(reverse(parent(x); dims=d); dims=d), st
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
    fwd_out, st_fwd = Lux.apply(layers.forward_rnn, x, ps.forward_rnn, st.forward_rnn)
    bwd_out, st_bwd = Lux.apply(layers.backward_rnn, x, ps.backward_rnn, st.backward_rnn)
    st_new = (; forward_rnn=st_fwd, backward_rnn=st_bwd)
    out = _merge_bidirectional_slices(b.model.connection, fwd_out, bwd_out)
    return out, st_new
end

# Container Layers
function Lux.repeatedlayer(
    ::Lux.RepeatedLayer{N,True}, model, x::AnyTracedRArray, ps, st
) where {N}
    n = Lux.known(N)
    n <= 0 && return x, st
    n == 1 && return Lux.apply(model, (x, x), ps, st)
    y = copy(x)
    @trace for _ in 1:n
        y, st = Lux.apply(model, (y, x), ps, st)
    end
    return y, st
end
