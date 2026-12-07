using Dates: Dates
using Enzyme: Enzyme, Active, Const, Duplicated
using Lux:
           Lux,
           BidirectionalRNN,
           GroupNorm,
           InstanceNorm,
           LSTMCell,
           LayerNorm,
           Recurrence,
           TimeLastIndex,
           reactant_device,
           relu
using LuxLib: LuxLib
using Random: Random
using Reactant: Reactant, @code_hlo, @compile
using Statistics: Statistics

const WARMUPS = 50
const TIMED_RUNS = 200

# --- CLI Argument Parsing ---

function parse_args(args::Vector{String})
    label = "baseline"
    output = nothing
    only = nothing
    warmups = WARMUPS
    runs = TIMED_RUNS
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
        elseif arg == "--warmups"
            i += 1
            i <= length(args) || error("Missing value for --warmups")
            warmups = parse(Int, args[i])
        elseif startswith(arg, "--warmups=")
            warmups = parse(Int, split(arg, "="; limit=2)[2])
        elseif arg == "--runs"
            i += 1
            i <= length(args) || error("Missing value for --runs")
            runs = parse(Int, args[i])
        elseif startswith(arg, "--runs=")
            runs = parse(Int, split(arg, "="; limit=2)[2])
        elseif arg == "-h" || arg == "--help"
            println(
                """
                Usage: julia --project=benchmarks/reactant benchmarks/reactant/runbenchmarks.jl [options]

                Options:
                  --label <name>                 Label for this benchmark run (default: "baseline")
                  --output <json_path>           Output JSON path (default: benchmarks/reactant/results/<label>.json)
                  --only <comma_separated_names> Run only specified workloads
                  --warmups <int>                Warmup iterations (default: $(WARMUPS))
                  --runs <int>                   Timed iterations (default: $(TIMED_RUNS))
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
    return (; label, output, only, warmups, runs)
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

function layer_grad!(dps, dx, model, ps, st, x)
    Enzyme.make_zero!(dps)
    Enzyme.make_zero!(dx)
    Enzyme.autodiff(
        Enzyme.set_abi(Enzyme.Reverse, Reactant.ReactantABI),
        Const(layer_loss),
        Active,
        Const(model),
        Duplicated(ps, dps),
        Const(st),
        Duplicated(x, dx)
    )
    return dps, dx
end

causal_mask_fwd(x, len::Int) = LuxLib.Impl.make_causal_mask(x, len, len)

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
    return (;
        median_ms=round(Statistics.median(times_ns) / 1.0e6; digits=4),
        min_ms=round(minimum(times_ns) / 1.0e6; digits=4)
    )
end

function benchmark_causal_mask(
        name::String, len::Int, dev; warmups::Int=WARMUPS, runs::Int=TIMED_RUNS
)
    x = dev(zeros(Float32, len, len))

    fwd_hlo_lines = count_hlo_lines(@code_hlo causal_mask_fwd(x, len))
    t0 = time_ns()
    fwd_fn = @compile sync=true causal_mask_fwd(x, len)
    fwd_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    fwd_stats = time_compiled_fn(fwd_fn, x, len; warmups, runs)

    return (;
        name,
        fwd_hlo_lines,
        grad_hlo_lines=nothing,
        fwd_compile_s,
        grad_compile_s=nothing,
        fwd_median_ms=fwd_stats.median_ms,
        fwd_min_ms=fwd_stats.min_ms,
        grad_median_ms=nothing,
        grad_min_ms=nothing
    )
end

function benchmark_lux_layer(
        name::String, model, x_shape::Tuple, dev, rng; warmups::Int=WARMUPS, runs::Int=TIMED_RUNS
)
    ps, st = dev(Lux.setup(rng, model))
    dps = Enzyme.make_zero(ps)
    x = dev(randn(rng, Float32, x_shape...))
    dx = Enzyme.make_zero(x)

    fwd_hlo_lines = count_hlo_lines(@code_hlo model(x, ps, st))
    t0 = time_ns()
    fwd_fn = @compile sync=true model(x, ps, st)
    fwd_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    fwd_stats = time_compiled_fn(fwd_fn, x, ps, st; warmups, runs)

    grad_hlo_lines = count_hlo_lines(@code_hlo layer_grad!(dps, dx, model, ps, st, x))
    t0 = time_ns()
    grad_fn = @compile sync=true layer_grad!(dps, dx, model, ps, st, x)
    grad_compile_s = round((time_ns() - t0) / 1.0e9; digits=4)
    grad_stats = time_compiled_fn(grad_fn, dps, dx, model, ps, st, x; warmups, runs)

    return (;
        name,
        fwd_hlo_lines,
        grad_hlo_lines,
        fwd_compile_s,
        grad_compile_s,
        fwd_median_ms=fwd_stats.median_ms,
        fwd_min_ms=fwd_stats.min_ms,
        grad_median_ms=grad_stats.median_ms,
        grad_min_ms=grad_stats.min_ms
    )
end

# --- Workload Registry ---

function build_workloads()
    return [
        (
            "make_causal_mask_512",
            (dev, rng; warmups, runs) -> benchmark_causal_mask(
                "make_causal_mask_512", 512, dev; warmups, runs
            )
        ),
        (
            "bidir_lstm_64",
            (dev, rng; warmups, runs) -> benchmark_lux_layer(
                "bidir_lstm_64",
                BidirectionalRNN(LSTMCell(64 => 64); ordering=TimeLastIndex()),
                (64, 64, 16),
                dev,
                rng;
                warmups,
                runs
            )
        ),
        (
            "single_lstm_64",
            (dev, rng; warmups, runs) -> benchmark_lux_layer(
                "single_lstm_64",
                Recurrence(
                    LSTMCell(64 => 64); return_sequence=false, ordering=TimeLastIndex()),
                (64, 64, 16),
                dev,
                rng;
                warmups,
                runs
            )
        ),
        (
            "layernorm_512",
            (dev, rng; warmups, runs) -> benchmark_lux_layer(
                "layernorm_512",
                LayerNorm((512,)),
                (512, 128, 16),
                dev,
                rng;
                warmups,
                runs
            )
        ),
        (
            "layernorm_512_d1",
            (dev, rng; warmups, runs) -> benchmark_lux_layer(
                "layernorm_512_d1",
                LayerNorm((512,); dims=(1,)),
                (512, 128, 16),
                dev,
                rng;
                warmups,
                runs
            )
        ),
        (
            "groupnorm_64",
            (dev, rng; warmups, runs) -> benchmark_lux_layer(
                "groupnorm_64",
                GroupNorm(64, 8, relu),
                (32, 32, 64, 16),
                dev,
                rng;
                warmups,
                runs
            )
        ),
        (
            "instancenorm_64",
            (dev, rng; warmups, runs) -> benchmark_lux_layer(
                "instancenorm_64",
                InstanceNorm(64, relu),
                (32, 32, 64, 16),
                dev,
                rng;
                warmups,
                runs
            )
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

fmt_val(x) = x === nothing ? "-" : string(x)

function print_table(results)
    println()
    println(
        rpad("Workload", 22),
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
        lpad("Fwd Min(ms)", 11),
        " | ",
        lpad("Grad Med(ms)", 12),
        " | ",
        lpad("Grad Min(ms)", 12)
    )
    println("-"^128)
    for r in results
        println(
            rpad(r.name, 22),
            " | ",
            lpad(fmt_val(r.fwd_hlo_lines), 8),
            " | ",
            lpad(fmt_val(r.grad_hlo_lines), 9),
            " | ",
            lpad(fmt_val(r.fwd_compile_s), 11),
            " | ",
            lpad(fmt_val(r.grad_compile_s), 12),
            " | ",
            lpad(fmt_val(r.fwd_median_ms), 11),
            " | ",
            lpad(fmt_val(r.fwd_min_ms), 11),
            " | ",
            lpad(fmt_val(r.grad_median_ms), 12),
            " | ",
            lpad(fmt_val(r.grad_min_ms), 12)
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

    @info "Running Reactant/XLA benchmarks" label=opts.label backend git_commit warmups=opts.warmups runs=opts.runs output=opts.output workloads=first.(workloads)

    results = NamedTuple[]
    for (name, runner) in workloads
        @info "Benchmarking $(name)..."
        res = runner(dev, rng; warmups=opts.warmups, runs=opts.runs)
        push!(results, res)
        @info "Completed $(name)" fwd_hlo_lines=res.fwd_hlo_lines grad_hlo_lines=res.grad_hlo_lines fwd_compile_s=res.fwd_compile_s grad_compile_s=res.grad_compile_s fwd_median_ms=res.fwd_median_ms fwd_min_ms=res.fwd_min_ms grad_median_ms=res.grad_median_ms grad_min_ms=res.grad_min_ms
    end

    print_table(results)

    payload = (;
        label=opts.label,
        git_commit,
        backend,
        julia_version=string(VERSION),
        timestamp=Dates.format(
            Dates.now(Dates.UTC), Dates.dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        warmups=opts.warmups,
        runs=opts.runs,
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
