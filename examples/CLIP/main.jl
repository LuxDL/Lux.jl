# # Contrastive Language-Image Pre-Training (CLIP)

# [Lux.jl](https://github.com/LuxDL/Lux.jl) implementation of Contrastive Language-Image
# Pre-Training ([CLIP](https://arxiv.org/abs/2103.00020)) compiled with
# [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), following the
# [OpenAI CLIP / MLX-Examples](https://github.com/ml-explore/mlx-examples/tree/main/clip)
# architecture.

# ## Package Imports

using LinearAlgebra, Lux, Printf, Random, Reactant, Statistics
using Lux: @concrete, NNlib, Optimisers

# ## CLIP Configuration

@kwdef struct CLIPVisionConfig
    image_size::Int = 224
    patch_size::Int = 32
    num_channels::Int = 3
    hidden_size::Int = 768
    intermediate_size::Int = 3072
    num_hidden_layers::Int = 12
    num_attention_heads::Int = 12
    layer_norm_eps::Float32 = 1.0f-5

    function CLIPVisionConfig(
        image_size,
        patch_size,
        num_channels,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        layer_norm_eps,
    )
        image_size > 0 || throw(ArgumentError("image_size must be > 0, got $(image_size)"))
        patch_size > 0 || throw(ArgumentError("patch_size must be > 0, got $(patch_size)"))
        image_size % patch_size == 0 || throw(
            ArgumentError(
                "image_size ($(image_size)) must be divisible by patch_size ($(patch_size))",
            ),
        )
        num_channels > 0 ||
            throw(ArgumentError("num_channels must be > 0, got $(num_channels)"))
        hidden_size > 0 ||
            throw(ArgumentError("hidden_size must be > 0, got $(hidden_size)"))
        intermediate_size > 0 ||
            throw(ArgumentError("intermediate_size must be > 0, got $(intermediate_size)"))
        num_hidden_layers > 0 ||
            throw(ArgumentError("num_hidden_layers must be > 0, got $(num_hidden_layers)"))
        num_attention_heads > 0 || throw(
            ArgumentError("num_attention_heads must be > 0, got $(num_attention_heads)")
        )
        hidden_size % num_attention_heads == 0 || throw(
            ArgumentError(
                "hidden_size ($(hidden_size)) must be divisible by num_attention_heads ($(num_attention_heads))",
            ),
        )
        eps_val = Float32(layer_norm_eps)
        (eps_val > 0 && isfinite(eps_val)) || throw(
            ArgumentError(
                "layer_norm_eps must be positive and finite, got $(layer_norm_eps)"
            ),
        )
        return new(
            image_size,
            patch_size,
            num_channels,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            eps_val,
        )
    end
end

@kwdef struct CLIPTextConfig
    vocab_size::Int = 49408
    max_position_embeddings::Int = 77
    hidden_size::Int = 512
    intermediate_size::Int = 2048
    num_hidden_layers::Int = 12
    num_attention_heads::Int = 8
    layer_norm_eps::Float32 = 1.0f-5
    eos_token_id::Int = 2

    function CLIPTextConfig(
        vocab_size,
        max_position_embeddings,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        layer_norm_eps,
        eos_token_id,
    )
        vocab_size > 0 || throw(ArgumentError("vocab_size must be > 0, got $(vocab_size)"))
        max_position_embeddings > 0 || throw(
            ArgumentError(
                "max_position_embeddings must be > 0, got $(max_position_embeddings)"
            ),
        )
        hidden_size > 0 ||
            throw(ArgumentError("hidden_size must be > 0, got $(hidden_size)"))
        intermediate_size > 0 ||
            throw(ArgumentError("intermediate_size must be > 0, got $(intermediate_size)"))
        num_hidden_layers > 0 ||
            throw(ArgumentError("num_hidden_layers must be > 0, got $(num_hidden_layers)"))
        num_attention_heads > 0 || throw(
            ArgumentError("num_attention_heads must be > 0, got $(num_attention_heads)")
        )
        hidden_size % num_attention_heads == 0 || throw(
            ArgumentError(
                "hidden_size ($(hidden_size)) must be divisible by num_attention_heads ($(num_attention_heads))",
            ),
        )
        eps_val = Float32(layer_norm_eps)
        (eps_val > 0 && isfinite(eps_val)) || throw(
            ArgumentError(
                "layer_norm_eps must be positive and finite, got $(layer_norm_eps)"
            ),
        )
        eos_token_id >= 0 ||
            throw(ArgumentError("eos_token_id must be >= 0, got $(eos_token_id)"))
        return new(
            vocab_size,
            max_position_embeddings,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            eps_val,
            eos_token_id,
        )
    end
end

@kwdef struct CLIPConfig
    vision_config::CLIPVisionConfig = CLIPVisionConfig()
    text_config::CLIPTextConfig = CLIPTextConfig()
    projection_dim::Int = 512
    logit_scale_init_value::Float32 = 2.6592f0

    function CLIPConfig(vision_config, text_config, projection_dim, logit_scale_init_value)
        projection_dim > 0 ||
            throw(ArgumentError("projection_dim must be > 0, got $(projection_dim)"))
        logit_scale_val = Float32(logit_scale_init_value)
        (isfinite(logit_scale_init_value) && isfinite(logit_scale_val)) || throw(
            ArgumentError(
                "logit_scale_init_value must be finite, got $(logit_scale_init_value)"
            ),
        )
        return new(vision_config, text_config, projection_dim, logit_scale_val)
    end
end

function vit_b32_config(; kwargs...)
    return CLIPConfig(; kwargs...)
end

function small_clip_config(;
    image_size::Int=32,
    patch_size::Int=8,
    vision_width::Int=32,
    vision_layers::Int=2,
    vision_heads::Int=4,
    vision_mlp_dim::Int=64,
    vocab_size::Int=128,
    max_position_embeddings::Int=16,
    text_width::Int=32,
    text_layers::Int=2,
    text_heads::Int=4,
    text_mlp_dim::Int=64,
    projection_dim::Int=24,
    logit_scale_init_value::Float32=2.6592f0,
)
    return CLIPConfig(;
        vision_config=CLIPVisionConfig(;
            image_size,
            patch_size,
            hidden_size=vision_width,
            intermediate_size=vision_mlp_dim,
            num_hidden_layers=vision_layers,
            num_attention_heads=vision_heads,
        ),
        text_config=CLIPTextConfig(;
            vocab_size,
            max_position_embeddings,
            hidden_size=text_width,
            intermediate_size=text_mlp_dim,
            num_hidden_layers=text_layers,
            num_attention_heads=text_heads,
        ),
        projection_dim,
        logit_scale_init_value,
    )
end

# ## Model Components

# CLIP uses QuickGELU activation: $x \cdot \sigma(1.702 x)$.

quick_gelu(x) = NNlib.quick_gelu(x)

function l2_normalize(x::AbstractArray{T}; dims::Int=1) where {T}
    eps_val = T(1.0f-12)
    return x ./ sqrt.(sum(abs2, x; dims) .+ eps_val)
end

# ### Vision Embeddings

# `ClipVisionEmbeddings` embeds input images of shape `(W, H, C, B)` into patch tokens,
# prepends a learned `[CLS]` token, and adds learned positional embeddings. Note that
# `cross_correlation=true` disables kernel flipping so `Lux.Conv` matches PyTorch `Conv2d`.

@concrete struct ClipVisionEmbeddings <:
                 AbstractLuxContainerLayer{(:patch_embedding, :position_embedding)}
    patch_embedding
    position_embedding
    hidden_size::Int
    num_positions::Int
end

function ClipVisionEmbeddings(cfg::CLIPVisionConfig)
    grid_size = cfg.image_size ÷ cfg.patch_size
    num_positions = grid_size * grid_size + 1
    patch_embedding = Conv(
        (cfg.patch_size, cfg.patch_size),
        cfg.num_channels => cfg.hidden_size;
        stride=cfg.patch_size,
        use_bias=false,
        cross_correlation=true,
    )
    position_embedding = Embedding(num_positions => cfg.hidden_size)
    return ClipVisionEmbeddings(
        patch_embedding, position_embedding, cfg.hidden_size, num_positions
    )
end

function Lux.initialparameters(rng::AbstractRNG, m::ClipVisionEmbeddings)
    scale = Float32(1 / sqrt(m.hidden_size))
    return (;
        class_embedding=randn32(rng, m.hidden_size) .* scale,
        patch_embedding=Lux.initialparameters(rng, m.patch_embedding),
        position_embedding=Lux.initialparameters(rng, m.position_embedding),
    )
end

function Lux.parameterlength(m::ClipVisionEmbeddings)
    return m.hidden_size +
           Lux.parameterlength(m.patch_embedding) +
           Lux.parameterlength(m.position_embedding)
end

function (m::ClipVisionEmbeddings)(pixel_values::AbstractArray{T,4}, ps, st) where {T}
    batch_size = size(pixel_values, 4)
    patches, st_patch = m.patch_embedding(
        pixel_values, ps.patch_embedding, st.patch_embedding
    )
    patch_embeds = reshape(permutedims(patches, (3, 1, 2, 4)), m.hidden_size, :, batch_size)
    cls_tokens = repeat(reshape(ps.class_embedding, m.hidden_size, 1, 1), 1, 1, batch_size)
    embeddings = cat(cls_tokens, patch_embeds; dims=Val(2))
    pos_embeds = reshape(ps.position_embedding.weight, m.hidden_size, m.num_positions, 1)
    return embeddings .+ pos_embeds,
    (; patch_embedding=st_patch, position_embedding=st.position_embedding)
end

# ### Text Embeddings

# `ClipTextEmbeddings` maps 1-based token IDs `(L, B)` to token embeddings and adds sliced
# learned positional embeddings.

@concrete struct ClipTextEmbeddings <:
                 AbstractLuxContainerLayer{(:token_embedding, :position_embedding)}
    token_embedding
    position_embedding
    hidden_size::Int
end

function ClipTextEmbeddings(cfg::CLIPTextConfig)
    token_embedding = Embedding(cfg.vocab_size => cfg.hidden_size)
    position_embedding = Embedding(cfg.max_position_embeddings => cfg.hidden_size)
    return ClipTextEmbeddings(token_embedding, position_embedding, cfg.hidden_size)
end

function (m::ClipTextEmbeddings)(input_ids::AbstractMatrix, ps, st)
    seq_len = size(input_ids, 1)
    tok_embeds, st_tok = m.token_embedding(
        input_ids, ps.token_embedding, st.token_embedding
    )
    pos_slice = @view ps.position_embedding.weight[:, 1:seq_len]
    pos_embeds = reshape(pos_slice, m.hidden_size, seq_len, 1)
    return tok_embeds .+ pos_embeds,
    (; token_embedding=st_tok, position_embedding=st.position_embedding)
end

# ### Transformer Encoder Layer

# Pre-LN transformer block using `LayerNorm((width,); dims=1)` so normalization occurs
# strictly across the feature dimension, and `MultiHeadAttention` with biases enabled on all
# four projections.

@concrete struct ClipEncoderLayer <:
                 AbstractLuxContainerLayer{(:self_attn, :layer_norm1, :mlp, :layer_norm2)}
    self_attn
    layer_norm1
    mlp
    layer_norm2
end

function ClipEncoderLayer(
    hidden_size::Int,
    intermediate_size::Int,
    num_attention_heads::Int;
    layer_norm_eps::Float32=1.0f-5,
    is_causal::Bool=false,
)
    self_attn = MultiHeadAttention(
        hidden_size;
        nheads=num_attention_heads,
        dense_kwargs=(; use_bias=true),
        is_causal,
        return_attention_weights=false,
    )
    layer_norm1 = LayerNorm((hidden_size,); epsilon=layer_norm_eps, dims=1)
    mlp = Chain(;
        fc1=Dense(hidden_size => intermediate_size, quick_gelu),
        fc2=Dense(intermediate_size => hidden_size),
    )
    layer_norm2 = LayerNorm((hidden_size,); epsilon=layer_norm_eps, dims=1)
    return ClipEncoderLayer(self_attn, layer_norm1, mlp, layer_norm2)
end

function (m::ClipEncoderLayer)(hidden_states::AbstractArray{T,3}, ps, st) where {T}
    residual = hidden_states
    normed1, st_ln1 = m.layer_norm1(hidden_states, ps.layer_norm1, st.layer_norm1)
    (attn_out, _), st_attn = m.self_attn(normed1, ps.self_attn, st.self_attn)
    hidden_states = residual .+ attn_out

    residual = hidden_states
    normed2, st_ln2 = m.layer_norm2(hidden_states, ps.layer_norm2, st.layer_norm2)
    mlp_out, st_mlp = m.mlp(normed2, ps.mlp, st.mlp)
    hidden_states = residual .+ mlp_out

    return hidden_states,
    (; self_attn=st_attn, layer_norm1=st_ln1, mlp=st_mlp, layer_norm2=st_ln2)
end

# ### Vision & Text Encoders

@concrete struct ClipVisionModel <: AbstractLuxContainerLayer{(
    :embeddings, :pre_layernorm, :encoder, :post_layernorm
)}
    embeddings
    pre_layernorm
    encoder
    post_layernorm
end

function ClipVisionModel(cfg::CLIPVisionConfig)
    embeddings = ClipVisionEmbeddings(cfg)
    pre_layernorm = LayerNorm((cfg.hidden_size,); epsilon=cfg.layer_norm_eps, dims=1)
    layers = [
        ClipEncoderLayer(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads;
            layer_norm_eps=cfg.layer_norm_eps,
            is_causal=false,
        ) for _ in 1:(cfg.num_hidden_layers)
    ]
    encoder = Chain(layers...)
    post_layernorm = LayerNorm((cfg.hidden_size,); epsilon=cfg.layer_norm_eps, dims=1)
    return ClipVisionModel(embeddings, pre_layernorm, encoder, post_layernorm)
end

function (m::ClipVisionModel)(pixel_values::AbstractArray{T,4}, ps, st) where {T}
    hidden_states, st_emb = m.embeddings(pixel_values, ps.embeddings, st.embeddings)
    hidden_states, st_pre = m.pre_layernorm(
        hidden_states, ps.pre_layernorm, st.pre_layernorm
    )
    last_hidden_state, st_enc = m.encoder(hidden_states, ps.encoder, st.encoder)
    pooled_input = last_hidden_state[:, 1, :]
    pooler_output, st_post = m.post_layernorm(
        pooled_input, ps.post_layernorm, st.post_layernorm
    )
    return (; last_hidden_state, pooler_output),
    (; embeddings=st_emb, pre_layernorm=st_pre, encoder=st_enc, post_layernorm=st_post)
end

@concrete struct ClipTextModel <:
                 AbstractLuxContainerLayer{(:embeddings, :encoder, :final_layer_norm)}
    embeddings
    encoder
    final_layer_norm
end

function ClipTextModel(cfg::CLIPTextConfig)
    embeddings = ClipTextEmbeddings(cfg)
    layers = [
        ClipEncoderLayer(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads;
            layer_norm_eps=cfg.layer_norm_eps,
            is_causal=true,
        ) for _ in 1:(cfg.num_hidden_layers)
    ]
    encoder = Chain(layers...)
    final_layer_norm = LayerNorm((cfg.hidden_size,); epsilon=cfg.layer_norm_eps, dims=1)
    return ClipTextModel(embeddings, encoder, final_layer_norm)
end

function (m::ClipTextModel)(input_ids::AbstractMatrix, ps, st)
    hidden_states, st_emb = m.embeddings(input_ids, ps.embeddings, st.embeddings)
    hidden_states, st_enc = m.encoder(hidden_states, ps.encoder, st.encoder)
    last_hidden_state, st_norm = m.final_layer_norm(
        hidden_states, ps.final_layer_norm, st.final_layer_norm
    )
    # `argmax(input_ids; dims=1)` yields `CartesianIndex` on CPU Arrays and linear
    # `Int64` indices on Reactant `TracedRArray`. Using a 1-hot mask with
    # `NNlib.batched_mul` avoids `gather`/`scatter` ops during traced AD.
    L, B = size(input_ids)
    eot_idx = argmax(input_ids; dims=1)
    lin_idx = if eot_idx isa AbstractArray{<:CartesianIndex}
        vec(LinearIndices(input_ids)[eot_idx])
    else
        vec(eot_idx)
    end
    mask = eltype(last_hidden_state).(reshape(1:(L * B), L, B) .== reshape(lin_idx, 1, B))
    pooler_output = reshape(
        NNlib.batched_mul(last_hidden_state, reshape(mask, L, 1, B)),
        size(last_hidden_state, 1),
        B,
    )
    return (; last_hidden_state, pooler_output),
    (; embeddings=st_emb, encoder=st_enc, final_layer_norm=st_norm)
end

# ### Full Dual-Tower `CLIPModel`

@concrete struct CLIPModel <: AbstractLuxContainerLayer{(
    :vision_model, :text_model, :visual_projection, :text_projection
)}
    vision_model
    text_model
    visual_projection
    text_projection
    logit_scale_init_value::Float32
end

function CLIPModel(cfg::CLIPConfig=CLIPConfig())
    vision_model = ClipVisionModel(cfg.vision_config)
    text_model = ClipTextModel(cfg.text_config)
    visual_projection = Dense(
        cfg.vision_config.hidden_size => cfg.projection_dim; use_bias=false
    )
    text_projection = Dense(
        cfg.text_config.hidden_size => cfg.projection_dim; use_bias=false
    )
    return CLIPModel(
        vision_model,
        text_model,
        visual_projection,
        text_projection,
        cfg.logit_scale_init_value,
    )
end

function Lux.initialparameters(rng::AbstractRNG, m::CLIPModel)
    return (;
        vision_model=Lux.initialparameters(rng, m.vision_model),
        text_model=Lux.initialparameters(rng, m.text_model),
        visual_projection=Lux.initialparameters(rng, m.visual_projection),
        text_projection=Lux.initialparameters(rng, m.text_projection),
        logit_scale=fill(m.logit_scale_init_value),
    )
end

function Lux.parameterlength(m::CLIPModel)
    return Lux.parameterlength(m.vision_model) +
           Lux.parameterlength(m.text_model) +
           Lux.parameterlength(m.visual_projection) +
           Lux.parameterlength(m.text_projection) +
           1
end

function (m::CLIPModel)(inputs::Tuple, ps, st)
    return m((; pixel_values=inputs[1], input_ids=inputs[2]), ps, st)
end

function (m::CLIPModel)(inputs::NamedTuple, ps, st)
    vision_outputs, st_vis = m.vision_model(
        inputs.pixel_values, ps.vision_model, st.vision_model
    )
    text_outputs, st_txt = m.text_model(inputs.input_ids, ps.text_model, st.text_model)

    image_embeds, st_vp = m.visual_projection(
        vision_outputs.pooler_output, ps.visual_projection, st.visual_projection
    )
    text_embeds, st_tp = m.text_projection(
        text_outputs.pooler_output, ps.text_projection, st.text_projection
    )

    image_embeds = l2_normalize(image_embeds; dims=1)
    text_embeds = l2_normalize(text_embeds; dims=1)

    logit_scale = exp.(reshape(ps.logit_scale, 1, 1))
    logits_per_text = logit_scale .* (transpose(text_embeds) * image_embeds)
    logits_per_image = transpose(logits_per_text)

    output = (;
        logits_per_image,
        logits_per_text,
        text_embeds,
        image_embeds,
        text_model_output=text_outputs,
        vision_model_output=vision_outputs,
    )
    st_new = (;
        vision_model=st_vis,
        text_model=st_txt,
        visual_projection=st_vp,
        text_projection=st_tp,
    )
    return output, st_new
end

# ## Symmetric Contrastive Loss

const CLIP_CE_LOSS = CrossEntropyLoss(; logits=Val(true), dims=2)

function clip_contrastive_loss(model::CLIPModel, ps, st, inputs)
    outputs, st_new = model(inputs, ps, st)
    logits_per_image = outputs.logits_per_image
    logits_per_text = outputs.logits_per_text
    batch_size = size(logits_per_image, 1)
    targets = if hasproperty(inputs, :targets)
        inputs.targets
    else
        eltype(logits_per_image).(reshape(1:batch_size, :, 1) .== reshape(1:batch_size, 1, :))
    end
    image_loss = CLIP_CE_LOSS(logits_per_image, targets)
    text_loss = CLIP_CE_LOSS(logits_per_text, targets)
    loss = (image_loss + text_loss) / eltype(logits_per_image)(2)
    return loss,
    st_new,
    (;
        logits_per_image,
        logits_per_text,
        image_embeds=outputs.image_embeds,
        text_embeds=outputs.text_embeds,
    )
end

# ## HuggingFace SafeTensors Weight Loading

function _check_weight_shape(arr::AbstractArray, expected::Tuple, name::String)
    if size(arr) != expected
        throw(
            DimensionMismatch(
                "Weight '$(name)' has shape $(size(arr)), expected $(expected)"
            ),
        )
    end
    return arr
end

function _load_layernorm_params(weights::AbstractDict, prefix::String, hidden_size::Int)
    w = _check_weight_shape(
        collect(weights["$(prefix).weight"]), (hidden_size,), "$(prefix).weight"
    )
    b = _check_weight_shape(
        collect(weights["$(prefix).bias"]), (hidden_size,), "$(prefix).bias"
    )
    return (; scale=Float32.(reshape(w, :, 1)), bias=Float32.(reshape(b, :, 1)))
end

function _load_linear_params(
    weights::AbstractDict, prefix::String, out_dim::Int, in_dim::Int; use_bias::Bool=true
)
    w =
        Float32.(
            _check_weight_shape(
                collect(weights["$(prefix).weight"]), (out_dim, in_dim), "$(prefix).weight"
            )
        )
    if use_bias
        b =
            Float32.(
                _check_weight_shape(
                    collect(weights["$(prefix).bias"]), (out_dim,), "$(prefix).bias"
                )
            )
        return (; weight=w, bias=b)
    end
    return (; weight=w)
end

function _load_encoder_layers(
    weights::AbstractDict,
    prefix::String,
    num_layers::Int,
    hidden_size::Int,
    intermediate_size::Int,
)
    layer_pairs = ntuple(num_layers) do i
        idx = i - 1
        lp = "$(prefix).$(idx)"
        layer_ps = (;
            self_attn=(;
                q_proj=_load_linear_params(
                    weights, "$(lp).self_attn.q_proj", hidden_size, hidden_size
                ),
                k_proj=_load_linear_params(
                    weights, "$(lp).self_attn.k_proj", hidden_size, hidden_size
                ),
                v_proj=_load_linear_params(
                    weights, "$(lp).self_attn.v_proj", hidden_size, hidden_size
                ),
                attention_dropout=NamedTuple(),
                out_proj=_load_linear_params(
                    weights, "$(lp).self_attn.out_proj", hidden_size, hidden_size
                ),
            ),
            layer_norm1=_load_layernorm_params(weights, "$(lp).layer_norm1", hidden_size),
            mlp=(;
                fc1=_load_linear_params(
                    weights, "$(lp).mlp.fc1", intermediate_size, hidden_size
                ),
                fc2=_load_linear_params(
                    weights, "$(lp).mlp.fc2", hidden_size, intermediate_size
                ),
            ),
            layer_norm2=_load_layernorm_params(weights, "$(lp).layer_norm2", hidden_size),
        )
        return Symbol("layer_", i) => layer_ps
    end
    return NamedTuple(layer_pairs)
end

function load_hf_clip_weights(
    weights::AbstractDict{<:AbstractString}, cfg::CLIPConfig=CLIPConfig()
)
    vc = cfg.vision_config
    tc = cfg.text_config
    v_grid = vc.image_size ÷ vc.patch_size
    v_num_positions = v_grid * v_grid + 1

    pre_ln_prefix = if haskey(weights, "vision_model.pre_layrnorm.weight")
        "vision_model.pre_layrnorm"
    else
        "vision_model.pre_layernorm"
    end

    cls_emb =
        Float32.(
            _check_weight_shape(
                collect(weights["vision_model.embeddings.class_embedding"]),
                (vc.hidden_size,),
                "vision_model.embeddings.class_embedding",
            )
        )
    patch_w = _check_weight_shape(
        collect(weights["vision_model.embeddings.patch_embedding.weight"]),
        (vc.hidden_size, vc.num_channels, vc.patch_size, vc.patch_size),
        "vision_model.embeddings.patch_embedding.weight",
    )
    vpos_w = _check_weight_shape(
        collect(weights["vision_model.embeddings.position_embedding.weight"]),
        (v_num_positions, vc.hidden_size),
        "vision_model.embeddings.position_embedding.weight",
    )

    vision_ps = (;
        embeddings=(;
            class_embedding=cls_emb,
            patch_embedding=(; weight=Float32.(permutedims(patch_w, (4, 3, 2, 1)))),
            position_embedding=(; weight=Float32.(permutedims(vpos_w, (2, 1)))),
        ),
        pre_layernorm=_load_layernorm_params(weights, pre_ln_prefix, vc.hidden_size),
        encoder=_load_encoder_layers(
            weights,
            "vision_model.encoder.layers",
            vc.num_hidden_layers,
            vc.hidden_size,
            vc.intermediate_size,
        ),
        post_layernorm=_load_layernorm_params(
            weights, "vision_model.post_layernorm", vc.hidden_size
        ),
    )

    tok_w = _check_weight_shape(
        collect(weights["text_model.embeddings.token_embedding.weight"]),
        (tc.vocab_size, tc.hidden_size),
        "text_model.embeddings.token_embedding.weight",
    )
    tpos_w = _check_weight_shape(
        collect(weights["text_model.embeddings.position_embedding.weight"]),
        (tc.max_position_embeddings, tc.hidden_size),
        "text_model.embeddings.position_embedding.weight",
    )

    text_ps = (;
        embeddings=(;
            token_embedding=(; weight=Float32.(permutedims(tok_w, (2, 1)))),
            position_embedding=(; weight=Float32.(permutedims(tpos_w, (2, 1)))),
        ),
        encoder=_load_encoder_layers(
            weights,
            "text_model.encoder.layers",
            tc.num_hidden_layers,
            tc.hidden_size,
            tc.intermediate_size,
        ),
        final_layer_norm=_load_layernorm_params(
            weights, "text_model.final_layer_norm", tc.hidden_size
        ),
    )

    logit_scale_arr = collect(weights["logit_scale"])
    if !(ndims(logit_scale_arr) == 0 || size(logit_scale_arr) == (1,))
        throw(
            DimensionMismatch(
                "Weight 'logit_scale' has shape $(size(logit_scale_arr)), expected () or (1,)",
            ),
        )
    end

    return (;
        vision_model=vision_ps,
        text_model=text_ps,
        visual_projection=_load_linear_params(
            weights, "visual_projection", cfg.projection_dim, vc.hidden_size; use_bias=false
        ),
        text_projection=_load_linear_params(
            weights, "text_projection", cfg.projection_dim, tc.hidden_size; use_bias=false
        ),
        logit_scale=fill(Float32(logit_scale_arr[])),
    )
end

function load_hf_clip_weights(path::AbstractString, cfg::CLIPConfig=CLIPConfig())
    safetensors_mod = Base.require(
        Base.PkgId(Base.UUID("eeda0dda-7046-4914-a807-2495fc7abb89"), "SafeTensors")
    )
    weights = safetensors_mod.load_safetensors(path)
    return load_hf_clip_weights(weights, cfg)
end

# ## Synthetic Data & Training Demo

function make_synthetic_batch(
    rng::AbstractRNG, cfg::CLIPConfig, batch_size::Int; seq_len::Int=0
)
    img_sz = cfg.vision_config.image_size
    n_ch = cfg.vision_config.num_channels
    ctx_len = seq_len > 0 ? seq_len : cfg.text_config.max_position_embeddings
    vocab = cfg.text_config.vocab_size

    pixel_values = randn(rng, Float32, img_sz, img_sz, n_ch, batch_size)
    input_ids = rand(rng, Int32(1):Int32(vocab - 1), ctx_len, batch_size)
    for b in 1:batch_size
        eot_pos = mod1(b + 2, ctx_len)
        input_ids[eot_pos, b] = Int32(vocab)
    end
    return (; pixel_values, input_ids)
end

function _validate_run_args(batch_size::Int, steps::Int, lr::Real)
    batch_size > 0 || throw(ArgumentError("batch_size must be > 0, got $(batch_size)"))
    steps >= 0 || throw(ArgumentError("steps must be >= 0, got $(steps)"))
    lr_f32 = Float32(lr)
    (lr > 0 && isfinite(lr) && lr_f32 > 0 && isfinite(lr_f32)) ||
        throw(ArgumentError("lr must be positive and finite, got $(lr)"))
    return nothing
end

function parse_cli_args(args::Vector{String})
    config_name = "small"
    batch_size = 4
    steps = 3
    lr = 1.0f-4
    seed = 0
    weights_path = ""
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--config" && i < length(args)
            config_name = args[i + 1]
            i += 2
        elseif arg == "--batch-size" && i < length(args)
            batch_size = parse(Int, args[i + 1])
            i += 2
        elseif arg == "--steps" && i < length(args)
            steps = parse(Int, args[i + 1])
            i += 2
        elseif arg == "--lr" && i < length(args)
            lr = parse(Float32, args[i + 1])
            i += 2
        elseif arg == "--seed" && i < length(args)
            seed = parse(Int, args[i + 1])
            i += 2
        elseif arg == "--weights" && i < length(args)
            weights_path = args[i + 1]
            i += 2
        else
            error("Unknown or incomplete argument: $(arg)")
        end
    end
    _validate_run_args(batch_size, steps, lr)
    return (; config_name, batch_size, steps, lr, seed, weights_path)
end

function main(;
    config_name::String="small",
    batch_size::Int=4,
    steps::Int=3,
    lr::Float32=1.0f-4,
    seed::Int=0,
    weights_path::String="",
)
    _validate_run_args(batch_size, steps, lr)
    rng = Random.Xoshiro(seed)
    cfg = if config_name == "vit-b32"
        vit_b32_config()
    elseif config_name == "small"
        small_clip_config()
    else
        error("Unsupported config '$(config_name)'. Use 'small' or 'vit-b32'.")
    end

    model = CLIPModel(cfg)
    ps_cpu, st_cpu = Lux.setup(rng, model)
    if !isempty(weights_path)
        ps_cpu = load_hf_clip_weights(weights_path, cfg)
    end

    rdev = reactant_device(; force=true)
    ps = ps_cpu |> rdev
    st = st_cpu |> rdev

    batch = make_synthetic_batch(rng, cfg, batch_size) |> rdev

    @printf(
        "Compiling CLIP (%s, params=%d, batch_size=%d) on %s...\n",
        config_name,
        Lux.parameterlength(model),
        batch_size,
        string(rdev)
    )

    compiled_fwd = Reactant.@compile sync = true model(batch, ps, Lux.testmode(st))
    outputs, _ = compiled_fwd(batch, ps, Lux.testmode(st))
    logits_host = Array(outputs.logits_per_image)
    @printf(
        "Forward OK: logits_per_image shape=%s, finite=%s\n",
        string(size(logits_host)),
        string(all(isfinite, logits_host))
    )

    opt = Optimisers.AdamW(lr)
    ts = Lux.Training.TrainState(model, ps, st, opt)
    for step in 1:steps
        _, loss, _, ts = Lux.Training.single_train_step!(
            AutoReactant(),
            clip_contrastive_loss,
            batch,
            ts;
            return_gradients=false,
            sync=true,
        )
        @printf("Step %d/%d: contrastive loss = %.6f\n", step, steps, Float32(loss))
    end
    return ts
end

if abspath(PROGRAM_FILE) == @__FILE__
    opts = parse_cli_args(ARGS)
    main(;
        opts.config_name, opts.batch_size, opts.steps, opts.lr, opts.seed, opts.weights_path
    )
end
