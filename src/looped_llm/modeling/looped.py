"""Core Looped Transformer wrapper (`v1`, no KV cache).

Decomposes a standard Hugging Face decoder-only causal LM (such as Qwen3 or
Llama/SmolLM2) into:
    Prelude (once) -> Shared Core (looped T times) -> Coda (once) -> Norm + LM Head
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from looped_llm.modeling.early_exit import (
    EarlyExitConfig,
    ExitStats,
    compute_halt_metric,
    should_halt,
)
from looped_llm.modeling.kv_cache import CacheMode, LoopKVCache
from looped_llm.modeling.stabilizers import LoopStabilizers, StabilizerConfig

CoreInitStrategy = Literal["middle_slice", "average_buckets"]


@dataclass
class LoopedConfig:
    """Configuration controlling how a pretrained LLM is split and looped."""

    prelude_layers: int = 12
    core_layers: int = 4
    coda_layers: int = 12
    num_loops: int = 1
    core_init: CoreInitStrategy = "middle_slice"

    def effective_depth(self, num_loops: int | None = None) -> int:
        loops = self.num_loops if num_loops is None else num_loops
        return self.prelude_layers + loops * self.core_layers + self.coda_layers


@dataclass
class LoopedOutput:
    """Output container matching Hugging Face `.logits` and `.past_key_values` conventions."""

    logits: torch.Tensor
    loop_states: list[torch.Tensor] | None = None
    num_loops: int = 1
    past_key_values: LoopKVCache | None = None


def _build_4d_causal_mask(
    attention_mask: torch.Tensor | None,
    seq_len: int,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    past_len: int = 0,
) -> torch.Tensor | None:
    """Build an additive 4D causal + padding attention mask `(B, 1, Q, K)`.

    Supports both prefill (`past_len = 0`, `K = Q`) and KV-cached decode/chunked
    prefill (`past_len > 0`, `K = past_len + Q`).
    """
    if seq_len <= 1 and attention_mask is None:
        return None

    total_len = past_len + seq_len
    min_val = torch.finfo(dtype).min

    q_idx = torch.arange(past_len, total_len, device=device)[:, None]
    k_idx = torch.arange(0, total_len, device=device)[None, :]
    causal_blocked = k_idx > q_idx  # (Q, K): mask future keys only

    mask_4d = torch.zeros((batch_size, 1, seq_len, total_len), dtype=dtype, device=device)
    mask_4d = mask_4d.masked_fill(causal_blocked.unsqueeze(0).unsqueeze(0), min_val)

    if attention_mask is not None:
        # attention_mask has shape (B, total_len): 1 for valid tokens, 0 for padding.
        pad_mask = attention_mask[:, None, None, :] == 0
        mask_4d = mask_4d.masked_fill(pad_mask, min_val)
        # Keep self-position unmasked on padded query rows so softmax never sees all -inf.
        self_diag = (k_idx == q_idx).unsqueeze(0).unsqueeze(0)
        mask_4d = mask_4d.masked_fill(self_diag, 0.0)

    return mask_4d


def _compute_position_ids(
    attention_mask: torch.Tensor | None,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute 2D `position_ids` `(B, L)`, respecting padding if `attention_mask` is given."""
    if attention_mask is None:
        return torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
    pos = attention_mask.long().cumsum(dim=-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


def _extract_hidden_states(layer_out: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Handle both tensor outputs (transformers 5.x) and tuple outputs (4.x)."""
    return layer_out[0] if isinstance(layer_out, tuple) else layer_out


def _average_layer_bucket(layers: list[nn.Module]) -> nn.Module:
    """Create one decoder layer whose parameters equal the mean of `layers`."""
    template = copy.deepcopy(layers[0])
    if len(layers) == 1:
        return template

    avg_state: dict[str, torch.Tensor] = {}
    state_dicts = [layer.state_dict() for layer in layers]
    for key, ref_tensor in state_dicts[0].items():
        if ref_tensor.is_floating_point():
            stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
            avg_state[key] = stacked.mean(dim=0).to(dtype=ref_tensor.dtype)
        else:
            avg_state[key] = ref_tensor.clone()

    template.load_state_dict(avg_state)
    return template


class LoopedCausalLM(nn.Module):
    """Depth-recurrent causal LM built by upcycling a pretrained Hugging Face decoder."""

    def __init__(
        self,
        config: object,
        embed_tokens: nn.Module,
        rotary_emb: nn.Module,
        prelude: nn.ModuleList,
        shared_core: nn.ModuleList,
        coda: nn.ModuleList,
        norm: nn.Module,
        lm_head: nn.Module,
        loop_config: LoopedConfig,
        stabilizers: LoopStabilizers | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = embed_tokens
        self.rotary_emb = rotary_emb
        self.prelude = prelude
        self.shared_core = shared_core
        self.coda = coda
        self.norm = norm
        self.lm_head = lm_head
        self.loop_config = loop_config
        self.stabilizers = stabilizers

    @classmethod
    def from_pretrained_model(
        cls,
        base_model: PreTrainedModel,
        loop_config: LoopedConfig,
        copy_weights: bool = True,
        stabilizer_config: StabilizerConfig | None = None,
    ) -> LoopedCausalLM:
        """Convert a loaded HF model (`Qwen3ForCausalLM`, `LlamaForCausalLM`, etc.) into a looped model."""
        backbone = getattr(base_model, "model", None)
        if backbone is None or not hasattr(backbone, "layers"):
            raise TypeError(
                f"Unsupported model structure {type(base_model).__name__}: expected `.model.layers`."
            )

        all_layers = list(backbone.layers)
        total_layers = len(all_layers)
        p = loop_config.prelude_layers
        m = loop_config.core_layers
        c = loop_config.coda_layers

        if p < 0 or m <= 0 or c < 0:
            raise ValueError("Layer counts must satisfy prelude >= 0, core > 0, coda >= 0.")
        if p + m + c > total_layers:
            raise ValueError(
                f"Split ({p} + {m} + {c} = {p + m + c}) exceeds base model layers ({total_layers})."
            )
        if loop_config.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loop_config.num_loops}.")

        maybe_copy = copy.deepcopy if copy_weights else (lambda mod: mod)

        prelude_layers = nn.ModuleList([maybe_copy(layer) for layer in all_layers[:p]])
        coda_layers = nn.ModuleList(
            [maybe_copy(layer) for layer in all_layers[total_layers - c :]] if c > 0 else []
        )

        middle_pool = all_layers[p : total_layers - c]
        if loop_config.core_init == "middle_slice":
            offset = (len(middle_pool) - m) // 2
            selected = middle_pool[offset : offset + m]
            core_layers = nn.ModuleList([maybe_copy(layer) for layer in selected])
        elif loop_config.core_init == "average_buckets":
            bucket_size = len(middle_pool) / m
            core_list: list[nn.Module] = []
            for idx in range(m):
                start = int(round(idx * bucket_size))
                end = int(round((idx + 1) * bucket_size))
                end = max(end, start + 1)
                core_list.append(_average_layer_bucket(middle_pool[start:end]))
            core_layers = nn.ModuleList(core_list)
        else:
            raise ValueError(f"Unknown core_init strategy: {loop_config.core_init!r}")

        stabilizers: LoopStabilizers | None = None
        if stabilizer_config is not None:
            hidden_size = int(getattr(base_model.config, "hidden_size"))
            target_device = next(backbone.embed_tokens.parameters()).device
            # Keep tiny stabilizer weights in fp32 for stable optimizer updates;
            # forward casts them to activation dtype automatically.
            stabilizers = LoopStabilizers(hidden_size=hidden_size, config=stabilizer_config).to(
                device=target_device, dtype=torch.float32
            )

        return cls(
            config=base_model.config,
            embed_tokens=maybe_copy(backbone.embed_tokens),
            rotary_emb=maybe_copy(backbone.rotary_emb),
            prelude=prelude_layers,
            shared_core=core_layers,
            coda=coda_layers,
            norm=maybe_copy(backbone.norm),
            lm_head=maybe_copy(base_model.lm_head),
            loop_config=loop_config,
            stabilizers=stabilizers,
        )

    def _run_layers(
        self,
        layers: nn.ModuleList,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_position: torch.Tensor,
        kv_cache: LoopKVCache | None = None,
        section: str = "",
        loop_step: int = 0,
    ) -> torch.Tensor:
        use_cache = kv_cache is not None
        for idx, layer in enumerate(layers):
            layer_kwargs: dict[str, object] = {
                "attention_mask": causal_mask,
                "position_ids": position_ids,
                "position_embeddings": position_embeddings,
                "cache_position": cache_position,
                "use_cache": use_cache,
            }
            if kv_cache is not None:
                layer_kwargs["past_key_values"] = kv_cache.get_slot(section, idx, loop_step)
            out = layer(hidden_states, **layer_kwargs)
            hidden_states = _extract_hidden_states(out)
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_loop_states: bool = False,
        use_cache: bool = False,
        past_key_values: LoopKVCache | None = None,
        cache_mode: CacheMode = "exact",
        early_exit: EarlyExitConfig | None = None,
        exit_stats: ExitStats | None = None,
    ) -> LoopedOutput:
        """Run Prelude -> Shared Core x T -> Coda with optional KV cache and early exit."""
        if early_exit is not None:
            if num_loops is not None and num_loops != early_exit.max_loops:
                raise ValueError(
                    f"num_loops ({num_loops}) conflicts with early_exit.max_loops ({early_exit.max_loops})."
                )
            loops = early_exit.max_loops
        else:
            loops = self.loop_config.num_loops if num_loops is None else num_loops
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}.")

        kv_cache: LoopKVCache | None = None
        if use_cache or past_key_values is not None:
            kv_cache = past_key_values if past_key_values is not None else LoopKVCache(mode=cache_mode)

        past_len = kv_cache.get_seq_length() if kv_cache is not None else 0
        batch_size, query_len = input_ids.shape
        total_len = past_len + query_len
        device = input_ids.device

        if early_exit is not None and batch_size != 1:
            raise ValueError(
                f"early_exit currently requires batch_size=1, got batch_size={batch_size}."
            )
        can_halt = early_exit is not None and (query_len == 1 or early_exit.halt_during_prefill)

        hidden_states = self.embed_tokens(input_ids)
        cache_position = torch.arange(past_len, total_len, dtype=torch.long, device=device)
        if attention_mask is None:
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
        else:
            full_pos = _compute_position_ids(attention_mask, total_len, batch_size, device)
            position_ids = full_pos[:, -query_len:]

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        causal_mask = _build_4d_causal_mask(
            attention_mask=attention_mask,
            seq_len=query_len,
            batch_size=batch_size,
            dtype=hidden_states.dtype,
            device=device,
            past_len=past_len,
        )

        # 1. Prelude (entry layers)
        hidden_states = self._run_layers(
            self.prelude,
            hidden_states,
            causal_mask,
            position_ids,
            position_embeddings,
            cache_position,
            kv_cache=kv_cache,
            section="prelude",
            loop_step=0,
        )
        h_prelude = hidden_states

        loop_states: list[torch.Tensor] | None = [hidden_states] if return_loop_states else None

        # 2. Shared Core executed up to T times (with optional v2 stabilizers, KV cache, v4 early exit)
        actual_loops = 0
        halt_metric: float | None = None
        for step_idx in range(loops):
            h_prev = hidden_states
            h_in = (
                self.stabilizers.prepare_input(h_prev, h_prelude, step_idx)
                if self.stabilizers is not None
                else h_prev
            )
            h_core = self._run_layers(
                self.shared_core,
                h_in,
                causal_mask,
                position_ids,
                position_embeddings,
                cache_position,
                kv_cache=kv_cache,
                section="core",
                loop_step=step_idx,
            )
            hidden_states = (
                self.stabilizers.apply_gate(h_prev, h_core, step_idx)
                if self.stabilizers is not None
                else h_core
            )
            if loop_states is not None:
                loop_states.append(hidden_states)

            actual_loops = step_idx + 1
            if can_halt and early_exit is not None and actual_loops >= early_exit.min_loops:
                if actual_loops < loops:
                    halt_metric = compute_halt_metric(
                        early_exit.rule,
                        h_prev,
                        hidden_states,
                        norm=self.norm,
                        lm_head=self.lm_head,
                    )
                    if should_halt(early_exit.rule, halt_metric, early_exit.threshold):
                        if kv_cache is not None:
                            kv_cache.carry_over_core(
                                from_step=step_idx,
                                to_steps=range(step_idx + 1, loops),
                                num_tokens=query_len,
                            )
                        break
                elif early_exit.rule == "rel_delta" and exit_stats is not None:
                    # Cheap diagnostic metric on final loop (skip expensive lm_head for entropy/max_prob).
                    halt_metric = compute_halt_metric(early_exit.rule, h_prev, hidden_states)

        if can_halt and exit_stats is not None:
            exit_stats.record(actual_loops, halt_metric)

        # 3. Coda (exit layers) + head
        hidden_states = self._run_layers(
            self.coda,
            hidden_states,
            causal_mask,
            position_ids,
            position_embeddings,
            cache_position,
            kv_cache=kv_cache,
            section="coda",
            loop_step=0,
        )
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        return LoopedOutput(
            logits=logits,
            loop_states=loop_states,
            num_loops=actual_loops,
            past_key_values=kv_cache,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
        num_loops: int | None = None,
        pad_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        use_cache: bool = True,
        cache_mode: CacheMode = "exact",
        early_exit: EarlyExitConfig | None = None,
        exit_stats: ExitStats | None = None,
    ) -> torch.Tensor:
        """Autoregressive decoding with optional loop-indexed KV cache (`v3`) and early exit (`v4`)."""
        generated = input_ids.clone()
        cur_mask = attention_mask.clone() if attention_mask is not None else None

        eos_ids: set[int] = set()
        if isinstance(eos_token_id, int):
            eos_ids.add(eos_token_id)
        elif eos_token_id is not None:
            eos_ids.update(int(x) for x in eos_token_id)
        else:
            cfg_eos = getattr(self.config, "eos_token_id", None)
            if isinstance(cfg_eos, int):
                eos_ids.add(cfg_eos)
            elif isinstance(cfg_eos, (list, tuple)):
                eos_ids.update(int(x) for x in cfg_eos)

        finished = torch.zeros(generated.size(0), dtype=torch.bool, device=generated.device)
        fill_token = pad_token_id if pad_token_id is not None else (next(iter(eos_ids), 0))
        past: LoopKVCache | None = None

        for step in range(max_new_tokens):
            if use_cache:
                step_input = generated if step == 0 else generated[:, -1:]
                out = self.forward(
                    step_input,
                    attention_mask=cur_mask,
                    num_loops=num_loops,
                    use_cache=True,
                    past_key_values=past,
                    cache_mode=cache_mode,
                    early_exit=early_exit,
                    exit_stats=exit_stats,
                )
                past = out.past_key_values
            else:
                out = self.forward(
                    generated,
                    attention_mask=cur_mask,
                    num_loops=num_loops,
                    use_cache=False,
                    early_exit=early_exit,
                    exit_stats=exit_stats,
                )

            next_logits = out.logits[:, -1, :].float()

            if do_sample and temperature > 0.0:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)

            if eos_ids:
                next_tok = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_tok, fill_token),
                    next_tok,
                )

            generated = torch.cat([generated, next_tok], dim=1)
            if cur_mask is not None:
                ones = torch.ones((cur_mask.size(0), 1), dtype=cur_mask.dtype, device=cur_mask.device)
                cur_mask = torch.cat([cur_mask, ones], dim=1)

            if eos_ids:
                for eid in eos_ids:
                    finished = finished | (next_tok.squeeze(1) == eid)
                if bool(finished.all().item()):
                    break

        return generated
