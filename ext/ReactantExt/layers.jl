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

for R in (False, True)
    @eval function (r::Lux.Recurrence{$R})(
        x::Base.Slices{<:AnyTracedRArray,<:Any,<:Any,<:Any,1}, ps, st::NamedTuple
    )
        d = findfirst(l -> !(l isa Colon), x.slicemap)
        return _recurrence_reactant(r, parent(x), Val(d), ps, st)
    end

    @eval function (r::Lux.Recurrence{$R})(
        x::AbstractVector{<:AnyTracedRArray}, ps, st::NamedTuple
    )
        p = stack(x)
        return _recurrence_reactant(r, p, Val(ndims(p)), ps, st)
    end
end
