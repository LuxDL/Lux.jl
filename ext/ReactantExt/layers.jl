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
