#!/usr/bin/env python3
"""PyTorch reference CLIP model & gradient exporter (NO numpy dependency)."""

import argparse
import ctypes
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import safetensors


def save_safetensors_no_numpy(tensors: dict[str, torch.Tensor], path: str) -> None:
    dtype_map = {
        torch.float32: "F32",
        torch.float64: "F64",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.bool: "BOOL",
    }
    payload = {}
    keepalive = []
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        ptr = t.data_ptr()
        if nbytes == 0 or ptr == 0:
            raw = b""
        else:
            raw = bytes((ctypes.c_ubyte * nbytes).from_address(ptr))
        keepalive.append(t)
        payload[k] = {
            "dtype": str(t.dtype).split(".")[-1],
            "shape": list(t.shape),
            "data": raw,
        }
    safetensors.serialize_file(payload, path)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class CLIPAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, is_causal: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.is_causal = is_causal

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, tgt_len, embed_dim = hidden_states.size()
        q = (
            self.q_proj(hidden_states)
            .view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if self.is_causal:
            causal_mask = torch.triu(
                torch.full(
                    (tgt_len, tgt_len),
                    float("-inf"),
                    dtype=attn_weights.dtype,
                    device=attn_weights.device,
                ),
                diagonal=1,
            )
            attn_weights = attn_weights + causal_mask.unsqueeze(0).unsqueeze(0)

        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, v)
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        )
        return self.out_proj(attn_output)


class CLIPMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.activation_fn = QuickGELU()
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(x)))


class CLIPEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        layer_norm_eps: float = 1e-5,
        is_causal: bool = False,
    ):
        super().__init__()
        self.self_attn = CLIPAttention(hidden_size, num_heads, is_causal=is_causal)
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = CLIPMLP(hidden_size, intermediate_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class CLIPVisionEmbeddings(nn.Module):
    def __init__(
        self, image_size: int, patch_size: int, num_channels: int, hidden_size: int
    ):
        super().__init__()
        self.embed_dim = hidden_size
        self.class_embedding = nn.Parameter(
            torch.randn(hidden_size) / math.sqrt(hidden_size)
        )
        self.patch_embedding = nn.Conv2d(
            num_channels, hidden_size, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.num_patches = (image_size // patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        bsz = pixel_values.shape[0]
        patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        class_embeds = self.class_embedding.expand(bsz, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        pos_ids = torch.arange(self.num_positions, device=pixel_values.device)
        embeddings = embeddings + self.position_embedding(pos_ids).unsqueeze(0)
        return embeddings


class CLIPVisionTransformer(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        num_channels: int,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        layer_norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(
            image_size, patch_size, num_channels, hidden_size
        )
        self.pre_layrnorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [
                CLIPEncoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_heads,
                    layer_norm_eps=layer_norm_eps,
                    is_causal=False,
                )
                for _ in range(num_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values)
        hidden_states = self.pre_layrnorm(hidden_states)
        for layer in self.encoder.layers:
            hidden_states = layer(hidden_states)
        pooled_output = self.post_layernorm(hidden_states[:, 0, :])
        return pooled_output


class CLIPTextEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, max_position_embeddings: int, hidden_size: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_position_embeddings, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(seq_len, device=input_ids.device)
        return self.token_embedding(input_ids) + self.position_embedding(pos_ids).unsqueeze(0)


class CLIPTextTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_position_embeddings: int,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        layer_norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.embeddings = CLIPTextEmbeddings(
            vocab_size, max_position_embeddings, hidden_size
        )
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [
                CLIPEncoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_heads,
                    layer_norm_eps=layer_norm_eps,
                    is_causal=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(input_ids)
        for layer in self.encoder.layers:
            hidden_states = layer(hidden_states)
        last_hidden_state = self.final_layer_norm(hidden_states)
        eot_indices = input_ids.argmax(dim=-1)
        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
            eot_indices,
        ]
        return pooled_output


class CLIPModel(nn.Module):
    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        num_channels: int = 3,
        vision_width: int = 32,
        vision_mlp_dim: int = 64,
        vision_layers: int = 2,
        vision_heads: int = 4,
        vocab_size: int = 128,
        max_position_embeddings: int = 16,
        text_width: int = 32,
        text_mlp_dim: int = 64,
        text_layers: int = 2,
        text_heads: int = 4,
        projection_dim: int = 24,
        logit_scale_init_value: float = 2.6592,
    ):
        super().__init__()
        self.vision_model = CLIPVisionTransformer(
            image_size,
            patch_size,
            num_channels,
            vision_width,
            vision_mlp_dim,
            vision_layers,
            vision_heads,
        )
        self.text_model = CLIPTextTransformer(
            vocab_size,
            max_position_embeddings,
            text_width,
            text_mlp_dim,
            text_layers,
            text_heads,
        )
        self.visual_projection = nn.Linear(vision_width, projection_dim, bias=False)
        self.text_projection = nn.Linear(text_width, projection_dim, bias=False)
        self.logit_scale = nn.Parameter(
            torch.tensor(logit_scale_init_value, dtype=torch.float32)
        )

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor):
        vision_pool = self.vision_model(pixel_values)
        text_pool = self.text_model(input_ids)

        image_embeds = self.visual_projection(vision_pool)
        text_embeds = self.text_projection(text_pool)

        image_embeds = image_embeds / torch.linalg.vector_norm(
            image_embeds, ord=2, dim=-1, keepdim=True
        )
        text_embeds = text_embeds / torch.linalg.vector_norm(
            text_embeds, ord=2, dim=-1, keepdim=True
        )

        logit_scale = self.logit_scale.exp()
        logits_per_text = torch.matmul(text_embeds, image_embeds.t()) * logit_scale
        logits_per_image = logits_per_text.t()

        labels = torch.arange(logits_per_text.shape[0], device=logits_per_text.device)
        loss = (
            F.cross_entropy(logits_per_text, labels)
            + F.cross_entropy(logits_per_image, labels)
        ) / 2.0
        return image_embeds, text_embeds, logits_per_image, logits_per_text, loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output .safetensors path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=16)
    args = parser.parse_args()

    # Use strict IEEE-754 float32 on CPU for exact PyTorch reference
    torch.manual_seed(args.seed)
    cfg = dict(
        image_size=32,
        patch_size=8,
        num_channels=3,
        vision_width=32,
        vision_mlp_dim=64,
        vision_layers=2,
        vision_heads=4,
        vocab_size=128,
        max_position_embeddings=16,
        text_width=32,
        text_mlp_dim=64,
        text_layers=2,
        text_heads=4,
        projection_dim=24,
        logit_scale_init_value=2.6592,
    )
    model = CLIPModel(**cfg).to(dtype=torch.float32)
    model.eval()

    bsz = args.batch_size
    seq_len = args.seq_len
    pixel_values = torch.randn(bsz, 3, cfg["image_size"], cfg["image_size"], dtype=torch.float32)
    input_ids = torch.randint(0, cfg["vocab_size"] - 1, (bsz, seq_len), dtype=torch.int64)
    for b in range(bsz):
        eot_pos = (b * 3 + 5) % seq_len
        input_ids[b, eot_pos] = cfg["vocab_size"] - 1

    model.zero_grad()
    image_embeds, text_embeds, logits_per_image, logits_per_text, loss = model(
        pixel_values, input_ids
    )
    loss.backward()

    export = {}
    for k, v in cfg.items():
        if isinstance(v, float):
            export[f"meta.{k}"] = torch.tensor(v, dtype=torch.float32)
        else:
            export[f"meta.{k}"] = torch.tensor(v, dtype=torch.int64)

    for name, param in model.named_parameters():
        export[f"param.{name}"] = param.data
        assert param.grad is not None, f"Missing gradient for {name}"
        export[f"grad.{name}"] = param.grad

    export["input.pixel_values"] = pixel_values
    export["input.input_ids"] = input_ids
    export["output.image_embeds"] = image_embeds
    export["output.text_embeds"] = text_embeds
    export["output.logits_per_image"] = logits_per_image
    export["output.logits_per_text"] = logits_per_text
    export["output.loss"] = loss

    save_safetensors_no_numpy(export, args.out)
    print(f"Exported {len(export)} tensors to {args.out}; loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
