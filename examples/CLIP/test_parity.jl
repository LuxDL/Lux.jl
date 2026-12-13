using LinearAlgebra, Lux, Printf, Random, Reactant, Reactant_jll, SafeTensors, Test
using Lux: Optimisers

const EXPECTED_LIB_PREFIX = "/mnt/avik-pal/lux-reactant-dev/Reactant.jl/deps/ReactantExtra/bazel-bin/"
@info "Environment check" libReactantExtra_path = Reactant_jll.libReactantExtra_path pkgdir_Reactant = pkgdir(
    Reactant
)
@assert startswith(abspath(Reactant_jll.libReactantExtra_path), EXPECTED_LIB_PREFIX)

include(joinpath(@__DIR__, "main.jl"))

function tree_max_diffs(a, b, prefix="")
    diffs = Tuple{String,Float32,Float32}[]
    if a isa NamedTuple && b isa NamedTuple
        for k in keys(a)
            append!(
                diffs,
                tree_max_diffs(
                    getfield(a, k),
                    getfield(b, k),
                    isempty(prefix) ? String(k) : "$(prefix).$(k)",
                ),
            )
        end
    elseif a isa AbstractArray && b isa AbstractArray
        aa = Array{Float32}(a)
        bb = Array{Float32}(b)
        @assert size(aa) == size(bb) "Shape mismatch at $(prefix): $(size(aa)) vs $(size(bb))"
        abs_diff = maximum(abs.(aa .- bb))
        rel_diff = maximum(abs.(aa .- bb) ./ max.(abs.(bb), 1.0f-6))
        push!(diffs, (prefix, abs_diff, rel_diff))
    end
    return diffs
end

function run_validation_tests(param_dict::AbstractDict, small_cfg::CLIPConfig)
    @testset "Config, CLI & Weight Loader Validation" begin
        # Invalid CLIPVisionConfig
        @test_throws ArgumentError CLIPVisionConfig(; image_size=17, patch_size=8)
        @test_throws ArgumentError CLIPVisionConfig(; image_size=0, patch_size=8)
        @test_throws ArgumentError CLIPVisionConfig(; image_size=32, patch_size=-8)
        @test_throws ArgumentError CLIPVisionConfig(; num_channels=0)
        @test_throws ArgumentError CLIPVisionConfig(; hidden_size=0, num_attention_heads=4)
        @test_throws ArgumentError CLIPVisionConfig(; hidden_size=30, num_attention_heads=4)
        @test_throws ArgumentError CLIPVisionConfig(; intermediate_size=0)
        @test_throws ArgumentError CLIPVisionConfig(; num_hidden_layers=0)
        @test_throws ArgumentError CLIPVisionConfig(; num_attention_heads=0)
        @test_throws ArgumentError CLIPVisionConfig(; layer_norm_eps=0.0f0)
        @test_throws ArgumentError CLIPVisionConfig(; layer_norm_eps=NaN32)

        # Invalid CLIPTextConfig
        @test_throws ArgumentError CLIPTextConfig(; vocab_size=0)
        @test_throws ArgumentError CLIPTextConfig(; vocab_size=-10)
        @test_throws ArgumentError CLIPTextConfig(; max_position_embeddings=0)
        @test_throws ArgumentError CLIPTextConfig(; hidden_size=-4, num_attention_heads=4)
        @test_throws ArgumentError CLIPTextConfig(; hidden_size=30, num_attention_heads=4)
        @test_throws ArgumentError CLIPTextConfig(; intermediate_size=0)
        @test_throws ArgumentError CLIPTextConfig(; num_hidden_layers=0)
        @test_throws ArgumentError CLIPTextConfig(; num_attention_heads=0)
        @test_throws ArgumentError CLIPTextConfig(; layer_norm_eps=-1.0f-5)
        @test_throws ArgumentError CLIPTextConfig(; layer_norm_eps=Inf32)
        @test_throws ArgumentError CLIPTextConfig(; eos_token_id=-1)

        # Invalid CLIPConfig & CLI args
        @test_throws ArgumentError CLIPConfig(; projection_dim=0)
        @test_throws ArgumentError CLIPConfig(; logit_scale_init_value=NaN32)
        @test_throws ArgumentError CLIPConfig(; logit_scale_init_value=Inf32)
        @test_throws ArgumentError parse_cli_args(["--batch-size", "0"])
        @test_throws ArgumentError parse_cli_args(["--batch-size", "-2"])
        @test_throws ArgumentError parse_cli_args(["--steps", "-1"])
        @test_throws ArgumentError parse_cli_args(["--lr", "0"])
        @test_throws ArgumentError parse_cli_args(["--lr", "NaN"])
        @test_throws ArgumentError main(; batch_size=0)
        @test_throws ArgumentError main(; steps=-1)
        @test_throws ArgumentError main(; lr=-1.0f-4)

        # Mismatched weight shapes vs config
        mismatched_proj_cfg = small_clip_config(;
            image_size=small_cfg.vision_config.image_size,
            patch_size=small_cfg.vision_config.patch_size,
            vision_width=small_cfg.vision_config.hidden_size,
            vision_layers=small_cfg.vision_config.num_hidden_layers,
            vision_heads=small_cfg.vision_config.num_attention_heads,
            vision_mlp_dim=small_cfg.vision_config.intermediate_size,
            vocab_size=small_cfg.text_config.vocab_size,
            max_position_embeddings=small_cfg.text_config.max_position_embeddings,
            text_width=small_cfg.text_config.hidden_size,
            text_layers=small_cfg.text_config.num_hidden_layers,
            text_heads=small_cfg.text_config.num_attention_heads,
            text_mlp_dim=small_cfg.text_config.intermediate_size,
            projection_dim=small_cfg.projection_dim + 4,
        )
        @test_throws DimensionMismatch load_hf_clip_weights(param_dict, mismatched_proj_cfg)

        mismatched_patch_cfg = small_clip_config(;
            image_size=small_cfg.vision_config.image_size,
            patch_size=small_cfg.vision_config.patch_size ÷ 2,
            vision_width=small_cfg.vision_config.hidden_size,
            vision_layers=small_cfg.vision_config.num_hidden_layers,
            vision_heads=small_cfg.vision_config.num_attention_heads,
            vision_mlp_dim=small_cfg.vision_config.intermediate_size,
            vocab_size=small_cfg.text_config.vocab_size,
            max_position_embeddings=small_cfg.text_config.max_position_embeddings,
            text_width=small_cfg.text_config.hidden_size,
            text_layers=small_cfg.text_config.num_hidden_layers,
            text_heads=small_cfg.text_config.num_attention_heads,
            text_mlp_dim=small_cfg.text_config.intermediate_size,
            projection_dim=small_cfg.projection_dim,
        )
        @test_throws DimensionMismatch load_hf_clip_weights(
            param_dict, mismatched_patch_cfg
        )

        bad_scale = copy(param_dict)
        bad_scale["logit_scale"] = Float32[1.0, 2.0]
        @test_throws DimensionMismatch load_hf_clip_weights(bad_scale, small_cfg)
    end
    return nothing
end

function run_small_parity_tests(rdev)
    python_bin = "/home/avik-pal/miniconda3/envs/torch-testing/bin/python"
    py_script = joinpath(@__DIR__, "verify_pytorch.py")
    tmp_dir = get(ENV, "TMPDIR", "/mnt/avik-pal/lux-reactant-dev/tmp")
    mkpath(tmp_dir)
    st_path = joinpath(tmp_dir, "clip_parity.safetensors")

    @info "Running PyTorch reference exporter..."
    run(`$python_bin $py_script --out $st_path --seed 42 --batch-size 4 --seq-len 16`)
    raw = SafeTensors.load_safetensors(st_path)

    cfg = small_clip_config(;
        image_size=Int(collect(raw["meta.image_size"])[]),
        patch_size=Int(collect(raw["meta.patch_size"])[]),
        vision_width=Int(collect(raw["meta.vision_width"])[]),
        vision_layers=Int(collect(raw["meta.vision_layers"])[]),
        vision_heads=Int(collect(raw["meta.vision_heads"])[]),
        vision_mlp_dim=Int(collect(raw["meta.vision_mlp_dim"])[]),
        vocab_size=Int(collect(raw["meta.vocab_size"])[]),
        max_position_embeddings=Int(collect(raw["meta.max_position_embeddings"])[]),
        text_width=Int(collect(raw["meta.text_width"])[]),
        text_layers=Int(collect(raw["meta.text_layers"])[]),
        text_heads=Int(collect(raw["meta.text_heads"])[]),
        text_mlp_dim=Int(collect(raw["meta.text_mlp_dim"])[]),
        projection_dim=Int(collect(raw["meta.projection_dim"])[]),
        logit_scale_init_value=Float32(collect(raw["meta.logit_scale_init_value"])[]),
    )

    param_dict = Dict{String,Any}()
    grad_dict = Dict{String,Any}()
    for (k, v) in raw
        if startswith(k, "param.")
            param_dict[k[7:end]] = v
        elseif startswith(k, "grad.")
            grad_dict[k[6:end]] = v
        end
    end

    run_validation_tests(param_dict, cfg)

    model = CLIPModel(cfg)
    _, st_cpu = Lux.setup(Random.Xoshiro(0), model)
    ps_cpu = load_hf_clip_weights(param_dict, cfg)
    ref_grads = load_hf_clip_weights(grad_dict, cfg)

    px_pt = collect(raw["input.pixel_values"])
    ids_pt = collect(raw["input.input_ids"])
    pixel_values = Float32.(permutedims(px_pt, (4, 3, 2, 1)))
    input_ids = Int32.(permutedims(ids_pt, (2, 1))) .+ Int32(1)
    inputs_cpu = (; pixel_values, input_ids)

    ref_image_embeds = Float32.(permutedims(collect(raw["output.image_embeds"]), (2, 1)))
    ref_text_embeds = Float32.(permutedims(collect(raw["output.text_embeds"]), (2, 1)))
    ref_logits_per_image = Float32.(collect(raw["output.logits_per_image"]))
    ref_logits_per_text = Float32.(collect(raw["output.logits_per_text"]))
    ref_loss = Float32(collect(raw["output.loss"])[])

    ps_ra = ps_cpu |> rdev
    st_ra = Lux.testmode(st_cpu) |> rdev
    inputs_ra = inputs_cpu |> rdev

    @info "Inspecting @code_hlo for CLIPModel forward..."
    hlo_str = sprint(show, Reactant.@code_hlo model(inputs_ra, ps_ra, st_ra))
    @assert occursin("stablehlo.", hlo_str) "Expected stablehlo ops in @code_hlo output!"
    @info "@code_hlo verified" length_lines = length(split(hlo_str, '\n'))
    flush(stdout)

    # 1. Strict FP32 Forward & Loss Parity (PrecisionConfig.HIGHEST)
    @info "Testing strict FP32 forward & loss parity (PrecisionConfig.HIGHEST)..."
    flush(stdout)
    out_hi, loss_hi = Reactant.with_config(;
        dot_general_precision=PrecisionConfig.HIGHEST,
        convolution_precision=PrecisionConfig.HIGHEST,
    ) do
        compiled_fwd = Reactant.@compile sync = true model(inputs_ra, ps_ra, st_ra)
        out_ra, _ = compiled_fwd(inputs_ra, ps_ra, st_ra)
        compiled_loss = Reactant.@compile sync = true clip_contrastive_loss(
            model, ps_ra, st_ra, inputs_ra
        )
        loss_ra, _, _ = compiled_loss(model, ps_ra, st_ra, inputs_ra)
        compiled_fwd = nothing
        compiled_loss = nothing
        return out_ra, loss_ra
    end

    img_diff_hi = maximum(abs.(Array(out_hi.image_embeds) .- ref_image_embeds))
    txt_diff_hi = maximum(abs.(Array(out_hi.text_embeds) .- ref_text_embeds))
    lpi_diff_hi = maximum(abs.(Array(out_hi.logits_per_image) .- ref_logits_per_image))
    lpt_diff_hi = maximum(abs.(Array(out_hi.logits_per_text) .- ref_logits_per_text))
    loss_diff_hi = abs(Float32(loss_hi) - ref_loss)
    out_hi = nothing
    loss_hi = nothing

    @printf(
        "[HIGHEST_FP32] Forward max abs diffs: image_embeds=%.3e, text_embeds=%.3e, logits_per_image=%.3e, logits_per_text=%.3e, loss=%.3e (lux=%.6f vs pt=%.6f)\n",
        img_diff_hi,
        txt_diff_hi,
        lpi_diff_hi,
        lpt_diff_hi,
        loss_diff_hi,
        Float32(loss_diff_hi + ref_loss),
        ref_loss
    )
    flush(stdout)

    @testset "Forward & Loss Parity (HIGHEST_FP32)" begin
        @test img_diff_hi < 1.0f-5
        @test txt_diff_hi < 1.0f-5
        @test lpi_diff_hi < 1.0f-5
        @test lpt_diff_hi < 1.0f-5
        @test loss_diff_hi < 1.0f-5
    end

    # 2. Reverse-mode AD Parity via AutoReactant() (uses Lux's default precision config)
    @info "Testing AutoReactant() reverse-mode AD & single_train_step! parity..."
    flush(stdout)
    orig_logit_scale = Array(ps_ra.logit_scale)[]
    ts = Lux.Training.TrainState(model, ps_ra, st_ra, Optimisers.AdamW(1.0f-3))
    grads_ra, loss_ad, _, _ = Lux.Training.compute_gradients(
        AutoReactant(), clip_contrastive_loss, inputs_ra, ts; sync=true
    )
    _, step_loss_ra, _, ts_step = Lux.Training.single_train_step!(
        AutoReactant(), clip_contrastive_loss, inputs_ra, ts; sync=true
    )

    grad_diffs = tree_max_diffs(grads_ra, ref_grads)
    worst_name, worst_abs, worst_rel = grad_diffs[argmax(getindex.(grad_diffs, 2))]
    loss_diff_ad = abs(Float32(loss_ad) - ref_loss)
    @printf(
        "[AutoReactant] loss diff=%.3e (lux=%.6f vs pt=%.6f); %d param tensors: worst abs diff=%.3e (rel=%.3e) at %s\n",
        loss_diff_ad,
        Float32(loss_ad),
        ref_loss,
        length(grad_diffs),
        worst_abs,
        worst_rel,
        worst_name
    )
    flush(stdout)

    @testset "AutoReactant() Gradient & TrainStep Parity" begin
        @test loss_diff_ad < 2.0f-3
        @test isapprox(Float32(step_loss_ra), Float32(loss_ad); atol=1.0f-5)
        for (gname, adiff, rdiff) in grad_diffs
            @test adiff < 5.0f-3 || rdiff < 5.0f-3
        end
        @test Array(ts_step.parameters.logit_scale)[] != orig_logit_scale
    end

    ps_ra = nothing
    st_ra = nothing
    inputs_ra = nothing
    ts = nothing
    grads_ra = nothing
    loss_ad = nothing
    step_loss_ra = nothing
    ts_step = nothing
    return nothing
end

function run_vit_b32_smoke_test(rdev)
    # 3. ViT-B/32 CUDA compilation + forward + 1 AutoReactant() training step (B=2)
    @info "Verifying ViT-B/32 forward + 1 AutoReactant() training step (B=2) on CUDA..."
    flush(stdout)
    vit_cfg = vit_b32_config()
    vit_model = CLIPModel(vit_cfg)
    rng = Random.Xoshiro(123)
    ps_vit, st_vit = Lux.setup(rng, vit_model)
    ps_vit_ra = ps_vit |> rdev
    st_vit_ra = Lux.testmode(st_vit) |> rdev
    batch_vit_ra = make_synthetic_batch(rng, vit_cfg, 2) |> rdev

    vit_hlo = sprint(show, Reactant.@code_hlo vit_model(batch_vit_ra, ps_vit_ra, st_vit_ra))
    @assert occursin("stablehlo.", vit_hlo)
    compiled_vit = Reactant.@compile sync = true vit_model(
        batch_vit_ra, ps_vit_ra, st_vit_ra
    )
    vit_out, _ = compiled_vit(batch_vit_ra, ps_vit_ra, st_vit_ra)
    vit_logits = Array(vit_out.logits_per_image)
    @assert size(vit_logits) == (2, 2) && all(isfinite, vit_logits)
    compiled_vit = nothing
    vit_out = nothing
    GC.gc(true)

    # Use Descent (SGD) and B=2 for ViT-B/32 training step so peak VRAM stays < 2.2 GiB/GPU
    orig_vit_logit_scale = Array(ps_vit_ra.logit_scale)[]
    ts_vit = Lux.Training.TrainState(
        vit_model, ps_vit_ra, st_vit_ra, Optimisers.Descent(1.0f-4)
    )
    _, vit_loss, _, ts_vit2 = Lux.Training.single_train_step!(
        AutoReactant(),
        clip_contrastive_loss,
        batch_vit_ra,
        ts_vit;
        return_gradients=false,
        sync=true,
    )
    vit_loss_val = Float32(vit_loss)
    updated_logit_scale = Array(ts_vit2.parameters.logit_scale)[]

    pid = getpid()
    gpu_mem = try
        read(
            `nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader`,
            String,
        )
    catch
        "unavailable"
    end
    @printf(
        "ViT-B/32 (B=2, params=%d) OK: logits=%s, train loss=%.6f (pid=%d)\nGPU compute apps:\n%s\n",
        Lux.parameterlength(vit_model),
        string(size(vit_logits)),
        vit_loss_val,
        pid,
        gpu_mem
    )
    flush(stdout)
    @testset "ViT-B/32 CUDA Forward & Training" begin
        @test isfinite(vit_loss_val)
        @test updated_logit_scale != orig_vit_logit_scale
    end
    return nothing
end

function run_parity_suite()
    rdev = reactant_device(; force=true)
    run_small_parity_tests(rdev)
    GC.gc(true)
    run_vit_b32_smoke_test(rdev)
    return nothing
end

run_parity_suite()
