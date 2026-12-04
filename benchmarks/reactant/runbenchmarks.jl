using Dates: Dates
using Enzyme: Enzyme, Active, Const, Duplicated
using Lux:
           Lux,
           BidirectionalRNN,
           Chain,
           Dense,
           GroupNorm,
           LSTMCell,
           LayerNorm,
           NoOpLayer,
           Parallel,
           Recurrence,
           RepeatedLayer,
           TimeLastIndex,
           reactant_device,
           relu
using LuxLib: LuxLib
using Random: Random
using Reactant: Reactant, @code_hlo, @compile
using Statistics: Statistics

const WARMUPS = 5
const TIMED_RUNS = 30

# --- CLI Argument Parsing ---

function parse_args(args::Vector{String})
    label = "baseline"
    output = nothing
    only = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--label"
            i += 1
            i <= length(args) || error("Missing value for --label")
            label = args[i]
        elseif startswith(arg, "--label=")
            label = split(arg, "="; limit=2)[2]
        elseif arg == "--output"
            i += 1
            i <= length(args) || error("Missing value for --output")
            output = args[i]
        elseif startswith(arg, "--output=")
            output = split(arg, "="; limit=2)[2]
        elseif arg == "--only"
            i += 1
            i <= length(args) || error("Missing value for --only")
            only = Set(strip.(split(args[i], ",")))
        elseif startswith(arg, "--only=")
            only = Set(strip.(split(split(arg, "="; limit=2)[2], ",")))
        elseif arg == "-h" || arg == "--help"
            println(
                """
                Usage: julia --project=benchmarks/reactant benchmarks/reactant/runbenchmarks.jl [options]

                Options:
                  --label <name>                 Label for this benchmark run (default: "baseline")
                  --output <json_path>           Output JSON path (default: benchmarks/reactant/results/<label>.json)
                  --only <comma_separated_names> Run only specified workloads
                  -h, --help                     Show this help message
                """,
            )
            exit(0)
        else
            error("Unknown argument: $(arg)")
        end
        i += 1
    end
    if output === nothing
        output = joinpath(@__DIR__, "results", "$(label).json")
    end
    return (; label, output, only)
end

# --- Minimal Stdlib JSON Writer ---

function write_json_string(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\b'
            print(io, "\\b")
        elseif c == '\f'
            print(io, "\\f")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif codepoint(c) < 0x20
            print(io, "\\u", lpad(string(codepoint(c); base=16), 4, '0'))
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function write_json(io::IO, val, indent::Int=0)
    if val === nothing
        print(io, "null")
    elseif val isa Bool
        print(io, val ? "true" : "false")
    elseif val isa Integer
        print(io, val)
    elseif val isa AbstractFloat
        if isnan(val) || isinf(val)
            print(io, "null")
        else
            print(io, val)
        end
    elseif val isa AbstractString || val isa Symbol
        write_json_string(io, string(val))
    elseif val isa AbstractVector
        if isempty(val)
            print(io, "[]")
        else
            println(io, "[")
            for (idx, item) in enumerate(val)
                print(io, "  "^(indent + 1))
                write_json(io, item, indent + 1)
                println(io, idx < length(val) ? "," : "")
            end
            print(io, "  "^indent, "]")
        end
    elseif val isa AbstractDict || val isa NamedTuple
        pairs_iter = val isa NamedTuple ? pairs(val) : collect(pairs(val))
        if isempty(pairs_iter)
            print(io, "{}")
        else
            println(io, "{")
            n = length(pairs_iter)
            for (idx, (k, v)) in enumerate(pairs_iter)
                print(io, "  "^(indent + 1))
                write_json_string(io, string(k))
                print(io, ": ")
                write_json(io, v, indent + 1)
                println(io, idx < n ? "," : "")
            end
            print(io, "  "^indent, "}")
        end
    else
        error("Unsupported JSON value type: $(typeof(val))")
    end
end

# --- Loss & Gradient Wrappers ---

_loss_fn(y::AbstractVector) = sum(z -> sum(abs2, z), y)
_loss_fn(y) = sum(abs2, y)

function layer_loss(model, ps, st, x)
    y, _ = model(x, ps, st)
    return _loss_fn(y)
end

function layer_grad!(dps, model, ps, st, x)
    Enzyme.make_zero!(dps)
    Enzyme.autodiff(
        Enzyme.set_abi(Enzyme.Reverse, Reactant.ReactantABI),
        Const(layer_loss),
        Active,
        Const(model),
        Duplicated(ps, dps),
        Const(st),
        Const(x)
    )
    return dps
end

function sdpa_fwd(q, k, v)
    return LuxLib.scaled_dot_product_attention(q, k, v; is_causal=true, token_dim=3)
end

function sdpa_loss(q, k, v)
    y, _ = sdpa_fwd(q, k, v)
    return sum(abs2, y)
end

function sdpa_grad!(dq, dk, dv, q, k, v)
    Enzyme.make_zero!(dq)
    Enzyme.make_zero!(dk)
    Enzyme.make_zero!(dv)
    Enzyme.autodiff(
        Enzyme.set_abi(Enzyme.Reverse, Reactant.ReactantABI),
        Const(sdpa_loss),
        Active,
        Duplicated(q, dq),
        Duplicated(k, dk),
        Duplicated(v, dv)
    )
    return dq, dk, dv
end

# --- Benchmarking Helpers ---

count_hlo_lines(hlo) = length(split(chomp(repr(hlo)), '\n'))

function time_compiled_fn(fn, args...; warmups::Int=WARMUPS, runs::Int=TIMED_RUNS)
    for _ in 1:warmups
        fn(args...)
    end
    times_ns = Vector{UInt64}(undef, runs)
    for i in 1:runs
        t0 = time_ns()
        fn(args...)
        times_ns[i] = time_ns() - t0
    end
    return round(Statistics.median(times_ns) / 1.0e6; digits=4)
end

function benchmark_sdpa(name::String, shape::NTuple{4, Int}, dev, rng)
    q = dev(randn(rng, Float32, shape...))
    k = dev(randn(rng, Float32, shape...))
    v = dev(randn(rng, Float32, shape...))
    dq = Enzyme.make_zero(q)
    dk = Enzyme.make_zero(k)
    dv = Enzyme.make_zero(v)

    fwd_hlo_lines = count_hlo_lines(@code_hlo sdpa_fwd(q, k, v))
    t0 = time_ns()
    fwd_fn = @compile sync=true sdpa_fwd(q, k, v)
    fwd_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    fwd_median_ms = time_compiled_fn(fwd_fn, q, k, v)

    grad_hlo_lines = count_hlo_lines(@code_hlo sdpa_grad!(dq, dk, dv, q, k, v))
    t0 = time_ns()
    grad_fn = @compile sync=true sdpa_grad!(dq, dk, dv, q, k, v)
    grad_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    grad_median_ms = time_compiled_fn(grad_fn, dq, dk, dv, q, k, v)

    return (;
        name,
        fwd_hlo_lines,
        grad_hlo_lines,
        fwd_compile_s,
        grad_compile_s,
        fwd_median_ms,
        grad_median_ms
    )
end

function benchmark_lux_layer(name::String, model, x_shape::Tuple, dev, rng)
    ps, st = dev(Lux.setup(rng, model))
    dps = Enzyme.make_zero(ps)
    x = dev(randn(rng, Float32, x_shape...))

    fwd_hlo_lines = count_hlo_lines(@code_hlo model(x, ps, st))
    t0 = time_ns()
    fwd_fn = @compile sync=true model(x, ps, st)
    fwd_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    fwd_median_ms = time_compiled_fn(fwd_fn, x, ps, st)

    grad_hlo_lines = count_hlo_lines(@code_hlo layer_grad!(dps, model, ps, st, x))
    t0 = time_ns()
    grad_fn = @compile sync=true layer_grad!(dps, model, ps, st, x)
    grad_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    grad_median_ms = time_compiled_fn(grad_fn, dps, model, ps, st, x)

    return (;
        name,
        fwd_hlo_lines,
        grad_hlo_lines,
        fwd_compile_s,
        grad_compile_s,
        fwd_median_ms,
        grad_median_ms
    )
end

# --- Workload Registry ---

function build_workloads()
    return [
        ("causal_sdpa_256",
            (dev, rng) -> benchmark_sdpa("causal_sdpa_256", (64, 8, 256, 8), dev, rng)),
        ("causal_sdpa_512",
            (dev, rng) -> benchmark_sdpa("causal_sdpa_512", (64, 8, 512, 8), dev, rng)),
        (
            "stacked_lstm_64",
            (dev, rng) -> benchmark_lux_layer(
                "stacked_lstm_64",
                Chain(
                    Recurrence(
                        LSTMCell(64 => 64); return_sequence=true, ordering=TimeLastIndex()),
                    Recurrence(LSTMCell(64 => 64); return_sequence=false,
                        ordering=TimeLastIndex())
                ),
                (64, 64, 16),
                dev,
                rng
            )
        ),
        (
            "bidir_lstm_64",
            (dev, rng) -> benchmark_lux_layer(
                "bidir_lstm_64",
                BidirectionalRNN(LSTMCell(64 => 64); ordering=TimeLastIndex()),
                (64, 64, 16),
                dev,
                rng
            )
        ),
        (
            "single_lstm_64",
            (dev, rng) -> benchmark_lux_layer(
                "single_lstm_64",
                Recurrence(
                    LSTMCell(64 => 64); return_sequence=false, ordering=TimeLastIndex()),
                (64, 64, 16),
                dev,
                rng
            )
        ),
        (
            "repeated_layer_32",
            (dev, rng) -> benchmark_lux_layer(
                "repeated_layer_32",
                RepeatedLayer(
                    Parallel(+, Dense(64 => 64, relu), NoOpLayer());
                    repeats=32,
                    input_injection=true
                ),
                (64, 32),
                dev,
                rng
            )
        ),
        (
            "layernorm_512",
            (dev, rng) -> benchmark_lux_layer(
                "layernorm_512", LayerNorm((512,)), (512, 128, 16), dev, rng)
        ),
        (
            "groupnorm_64",
            (dev, rng) -> benchmark_lux_layer(
                "groupnorm_64", GroupNorm(64, 8, relu), (32, 32, 64, 16), dev, rng)
        )
    ]
end

function get_git_commit()
    repo_root = dirname(dirname(@__DIR__))
    try
        return strip(read(`git -C $(repo_root) rev-parse --short HEAD`, String))
    catch
        return "unknown"
    end
end

function print_table(results)
    println()
    println(
        rpad("Workload", 20),
        " | ",
        lpad("Fwd HLO", 8),
        " | ",
        lpad("Grad HLO", 9),
        " | ",
        lpad("Fwd Comp(s)", 11),
        " | ",
        lpad("Grad Comp(s)", 12),
        " | ",
        lpad("Fwd Med(ms)", 11),
        " | ",
        lpad("Grad Med(ms)", 12)
    )
    println("-"^98)
    for r in results
        println(
            rpad(r.name, 20),
            " | ",
            lpad(string(r.fwd_hlo_lines), 8),
            " | ",
            lpad(string(r.grad_hlo_lines), 9),
            " | ",
            lpad(string(r.fwd_compile_s), 11),
            " | ",
            lpad(string(r.grad_compile_s), 12),
            " | ",
            lpad(string(r.fwd_median_ms), 11),
            " | ",
            lpad(string(r.grad_median_ms), 12)
        )
    end
    println()
end

function main()
    opts = parse_args(ARGS)
    workloads = build_workloads()

    if opts.only !== nothing
        known = Set(first.(workloads))
        unknown = setdiff(opts.only, known)
        isempty(unknown) ||
            error("Unknown workload(s): $(join(sort!(collect(unknown)), ", "))")
        workloads = filter(w -> w[1] in opts.only, workloads)
    end

    backend = try
        Reactant.set_default_backend("gpu")
        "gpu"
    catch err
        @warn "Failed to initialize GPU backend; falling back to CPU" exception=err
        Reactant.set_default_backend("cpu")
        "cpu"
    end

    dev = reactant_device(; force=true)
    rng = Random.Xoshiro(1234)
    git_commit = get_git_commit()

    @info "Running Reactant/XLA benchmarks" label=opts.label backend git_commit output=opts.output workloads=first.(workloads)

    results = NamedTuple[]
    for (name, runner) in workloads
        @info "Benchmarking $(name)..."
        res = runner(dev, rng)
        push!(results, res)
        @info "Completed $(name)" fwd_hlo_lines=res.fwd_hlo_lines grad_hlo_lines=res.grad_hlo_lines fwd_compile_s=res.fwd_compile_s grad_compile_s=res.grad_compile_s fwd_median_ms=res.fwd_median_ms grad_median_ms=res.grad_median_ms
    end

    print_table(results)

    payload = (;
        label=opts.label,
        git_commit,
        backend,
        julia_version=string(VERSION),
        timestamp=Dates.format(
            Dates.now(Dates.UTC), Dates.dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        warmups=WARMUPS,
        runs=TIMED_RUNS,
        results
    )

    mkpath(dirname(abspath(opts.output)))
    open(opts.output, "w") do io
        write_json(io, payload)
        println(io)
    end
    @info "Saved benchmark results to $(opts.output)"
end

main()
