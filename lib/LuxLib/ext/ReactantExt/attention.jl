function Impl.make_causal_mask(::AnyTracedRArray, x_len::Integer, y_len::Integer)
    xl, yl = Int(x_len), Int(y_len)
    k = Int32(min(0, yl - xl))
    row_idx = @opcall iota(Int32, [xl, yl]; iota_dimension=1)
    col_idx = @opcall iota(Int32, [xl, yl]; iota_dimension=2)
    if !iszero(k)
        row_idx = @opcall add(row_idx, @opcall(fill(k, [xl, yl])))
    end
    return @opcall compare(col_idx, row_idx; comparison_direction="GE")
end
