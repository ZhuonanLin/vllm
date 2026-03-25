# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeAlias

import torch

from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike

LogitsProcessor: TypeAlias = (
    Callable[[list[int], torch.Tensor], torch.Tensor]
    | Callable[[list[int], list[int], torch.Tensor], torch.Tensor]
)
"""LogitsProcessor is a function that takes a list
of previously generated tokens, the logits tensor
for the next token and, optionally, prompt tokens as a
first argument, and returns a modified tensor of logits
to sample from."""


logger = init_logger(__name__)

TRIE_CONSTRAINT_EXTRA_ARG_KEY = "trie_constraint"
TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY = "trie_key"
_TRIE_CONSTRAINT_CACHE: dict[str, Any] = {}
_TRIE_CONSTRAINT_CACHE_LOCK = threading.Lock()


def _trie_constraint_debug_enabled() -> bool:
    debug_value = os.environ.get("VLLM_TRIE_CONSTRAINT_DEBUG", "")
    return debug_value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class TrieConstraintConfig:
    """Configuration for trie-constrained decoding in vLLM."""

    start_id: int
    end_id: int
    prompt_len: int | None = None
    eos_token_id: int | None = None
    max_sid_len: int | None = None
    force_end_on_dead_end: bool = True
    forced_prefix_ids: list[int] = field(default_factory=list)
    on_forced_prefix_mismatch: str = "eos"


@dataclass(frozen=True)
class TrieConstraintSpec:
    """Request payload for trie-constrained decoding."""

    trie: Any | None
    config: TrieConstraintConfig
    trie_key: str | None = None


def _serialize_trie_constraint_config(
    config: TrieConstraintConfig,
) -> dict[str, Any]:
    return {
        "start_id": config.start_id,
        "end_id": config.end_id,
        "prompt_len": config.prompt_len,
        "eos_token_id": config.eos_token_id,
        "max_sid_len": config.max_sid_len,
        "force_end_on_dead_end": config.force_end_on_dead_end,
        "forced_prefix_ids": list(config.forced_prefix_ids),
        "on_forced_prefix_mismatch": config.on_forced_prefix_mismatch,
    }


def _serialize_trie_constraint_spec(
    trie: Any | None,
    config: TrieConstraintConfig,
    trie_key: str | None = None,
) -> dict[str, Any]:
    spec = {
        "config": _serialize_trie_constraint_config(config),
    }
    if trie is not None:
        spec["trie"] = trie
    if trie_key is not None:
        spec[TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY] = trie_key
    return spec


class SerializedTrieConstraint:
    """Trie adapter backed by a plain nested mapping."""

    def __init__(self, payload: Mapping[str, Any]):
        self.root = payload["root"]
        self.max_path_len = self._compute_max_path_len(self.root)

    @staticmethod
    def _compute_max_path_len(node: Mapping[str, Any]) -> int:
        children = node.get("children", {})
        if not children:
            return 0
        return 1 + max(
            SerializedTrieConstraint._compute_max_path_len(child)
            for child in children.values()
        )

    def get_allowed_tokens(self, prefix: list[int]) -> list[int]:
        node = self.root
        for token_id in prefix:
            children = node.get("children", {})
            node = children.get(token_id)
            if node is None:
                return []
        return list(node.get("children", {}).keys())


def _register_trie_constraint(trie_key: str, trie: Any) -> Any:
    if not trie_key:
        raise ValueError("trie constraint trie_key must be a non-empty string")
    with _TRIE_CONSTRAINT_CACHE_LOCK:
        cached_trie = _TRIE_CONSTRAINT_CACHE.get(trie_key)
        if cached_trie is not None:
            return cached_trie
        _TRIE_CONSTRAINT_CACHE[trie_key] = trie
        return trie


def register_trie_constraint(trie_key: str, trie: Any) -> str:
    resolved_trie = _resolve_trie_constraint_trie(trie)
    _register_trie_constraint(trie_key, resolved_trie)
    return trie_key


class TrieConstraint:
    """Applies forced-prefix and START...END trie constraints to request logits."""

    def __init__(self, trie: Any, config: TrieConstraintConfig):
        self.trie = trie
        self.cfg = config
        self._resolved_prompt_len = config.prompt_len
        self._resolved_max_sid_len = self._resolve_max_sid_len(trie, config)
        self._idx_cache: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
        self._logged_first_call = False

    @staticmethod
    def _resolve_max_sid_len(trie: Any, config: TrieConstraintConfig) -> int | None:
        if config.max_sid_len is not None:
            return config.max_sid_len
        trie_max_path_len = getattr(trie, "max_path_len", None)
        if isinstance(trie_max_path_len, int) and trie_max_path_len > 0:
            return trie_max_path_len
        return None

    def _resolve_prompt_len(self, prompt_token_ids: Sequence[int]) -> int:
        prompt_len = self._resolved_prompt_len
        if prompt_len is None:
            prompt_len = len(prompt_token_ids)
            self._resolved_prompt_len = prompt_len
        return prompt_len

    def _get_generated_tokens(
        self,
        prompt_token_ids: Sequence[int],
        output_token_ids: Sequence[int],
    ) -> list[int]:
        full_seq = [*prompt_token_ids, *output_token_ids]
        prompt_len = min(self._resolve_prompt_len(prompt_token_ids), len(full_seq))
        return full_seq[prompt_len:]

    def _forced_prefix_next_allowed(
        self,
        generated_tokens: Sequence[int],
    ) -> list[int] | None:
        forced = self.cfg.forced_prefix_ids
        if not forced:
            return None

        num_generated = len(generated_tokens)
        if num_generated >= len(forced):
            if list(generated_tokens[: len(forced)]) != forced:
                return self._handle_forced_prefix_mismatch()
            return None

        if num_generated > 0 and list(generated_tokens) != forced[:num_generated]:
            return self._handle_forced_prefix_mismatch()

        return [forced[num_generated]]

    def _handle_forced_prefix_mismatch(self) -> list[int] | None:
        if (
            self.cfg.on_forced_prefix_mismatch == "eos"
            and self.cfg.eos_token_id is not None
        ):
            return [self.cfg.eos_token_id]
        return None

    def _extract_active_prefix(
        self,
        generated_tokens: Sequence[int],
    ) -> list[int] | None:
        if not generated_tokens:
            return None

        start_idx = -1
        for idx, token_id in enumerate(generated_tokens):
            if token_id == self.cfg.start_id:
                start_idx = idx

        if start_idx < 0:
            return None

        if self.cfg.end_id in generated_tokens[start_idx + 1 :]:
            return None

        return list(generated_tokens[start_idx + 1 :])

    def get_allowed_next_tokens(self, prefix: Sequence[int]) -> list[int]:
        if self._resolved_max_sid_len is not None and len(prefix) >= self._resolved_max_sid_len:
            return [self.cfg.end_id]

        allowed = list(self.trie.get_allowed_tokens(list(prefix)))
        if not allowed and self.cfg.force_end_on_dead_end:
            return [self.cfg.end_id]
        return allowed

    def get_completion_suffix(
        self,
        prompt_token_ids: Sequence[int],
        output_token_ids: Sequence[int],
    ) -> list[int] | None:
        generated_tokens = self._get_generated_tokens(
            prompt_token_ids,
            output_token_ids,
        )
        if self._forced_prefix_next_allowed(generated_tokens) is not None:
            return None

        prefix = self._extract_active_prefix(generated_tokens)
        if prefix is None:
            return None

        if self._resolved_max_sid_len is not None and len(prefix) >= self._resolved_max_sid_len:
            return [self.cfg.end_id]

        allowed = list(self.trie.get_allowed_tokens(list(prefix)))
        if not allowed and self.cfg.force_end_on_dead_end:
            return [self.cfg.end_id]
        return None

    def _get_idx_tensor(
        self,
        allowed: Sequence[int],
        device: torch.device,
    ) -> torch.Tensor:
        allowed_tuple = tuple(allowed)
        key = (str(device), allowed_tuple)
        idx = self._idx_cache.get(key)
        if idx is None:
            idx = torch.tensor(allowed_tuple, device=device, dtype=torch.long)
            self._idx_cache[key] = idx
        return idx

    def _mask_row_inplace_keep_allowed(
        self,
        row: torch.Tensor,
        allowed: Sequence[int],
    ) -> None:
        if not allowed:
            return

        idx = self._get_idx_tensor(allowed, row.device)
        allowed_vals = row.index_select(0, idx)
        row.fill_(float("-inf"))
        row.index_copy_(0, idx, allowed_vals)

    @staticmethod
    def _force_single_token(row: torch.Tensor, token_id: int) -> None:
        row.fill_(float("-inf"))
        row[token_id] = 0.0

    def __call__(
        self,
        prompt_token_ids: Sequence[int],
        output_token_ids: Sequence[int],
        logits: torch.FloatTensor,
    ) -> torch.Tensor:
        full_seq = [*prompt_token_ids, *output_token_ids]
        generated_tokens = self._get_generated_tokens(
            prompt_token_ids,
            output_token_ids,
        )

        if _trie_constraint_debug_enabled() and not self._logged_first_call:
            self._logged_first_call = True
            logger.info(
                "Trie constraint activated: prompt_len=%d generated_tokens=%d "
                "forced_prefix_len=%d max_sid_len=%s trie_type=%s",
                self._resolve_prompt_len(prompt_token_ids),
                len(generated_tokens),
                len(self.cfg.forced_prefix_ids),
                self._resolved_max_sid_len,
                type(self.trie).__name__,
            )

        forced_next = self._forced_prefix_next_allowed(generated_tokens)
        if forced_next is not None:
            self._force_single_token(logits, forced_next[0])
            return logits

        if not full_seq:
            return logits

        if self.cfg.eos_token_id is not None and full_seq[-1] == self.cfg.end_id:
            self._force_single_token(logits, self.cfg.eos_token_id)
            return logits

        prefix = self._extract_active_prefix(generated_tokens)
        if prefix is None:
            return logits

        allowed = self.get_allowed_next_tokens(prefix)
        if not allowed:
            return logits

        self._mask_row_inplace_keep_allowed(logits, allowed)
        return logits


def _coerce_trie_constraint_config(
    config: TrieConstraintConfig | Mapping[str, Any],
) -> TrieConstraintConfig:
    if isinstance(config, TrieConstraintConfig):
        cfg = config
    elif isinstance(config, Mapping):
        cfg = TrieConstraintConfig(**dict(config))
    else:
        raise TypeError(
            "trie constraint config must be a TrieConstraintConfig or mapping"
        )

    if cfg.prompt_len is not None and cfg.prompt_len < 0:
        raise ValueError("trie constraint prompt_len must be >= 0")
    if cfg.max_sid_len is not None and cfg.max_sid_len < 0:
        raise ValueError("trie constraint max_sid_len must be >= 0")
    if cfg.on_forced_prefix_mismatch not in {"eos", "none"}:
        raise ValueError(
            "trie constraint on_forced_prefix_mismatch must be 'eos' or 'none'"
        )
    return cfg


def _resolve_trie_constraint_trie(trie: Any) -> Any:
    if isinstance(trie, Mapping):
        trie_type = trie.get("trie_type")
        if trie_type == "semantic_token_trie":
            trie = SerializedTrieConstraint(trie)

    get_allowed_tokens = getattr(trie, "get_allowed_tokens", None)
    if not callable(get_allowed_tokens):
        raise ValueError(
            "trie constraint trie must provide a callable get_allowed_tokens(prefix)"
        )
    return trie


def _coerce_trie_constraint_spec(
    spec: TrieConstraintSpec | Mapping[str, Any],
) -> TrieConstraintSpec:
    if isinstance(spec, TrieConstraintSpec):
        trie_spec = spec
    elif isinstance(spec, Mapping):
        spec_dict = dict(spec)
        trie = spec_dict.pop("trie", None)
        trie_key = spec_dict.pop(TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY, None)
        if "config" in spec_dict:
            config_value = spec_dict.pop("config")
            if spec_dict:
                raise ValueError(
                    "trie constraint mapping must use either flat config fields "
                    "or a single config object"
                )
            config = _coerce_trie_constraint_config(config_value)
        else:
            config = _coerce_trie_constraint_config(spec_dict)
        trie_spec = TrieConstraintSpec(trie=trie, config=config, trie_key=trie_key)
    else:
        raise TypeError(
            "trie constraint spec must be a TrieConstraintSpec or mapping"
        )

    trie = trie_spec.trie
    if trie_spec.trie_key is not None:
        with _TRIE_CONSTRAINT_CACHE_LOCK:
            cached_trie = _TRIE_CONSTRAINT_CACHE.get(trie_spec.trie_key)
        if cached_trie is not None:
            trie = cached_trie
        elif trie is not None:
            trie = _register_trie_constraint(
                trie_spec.trie_key,
                _resolve_trie_constraint_trie(trie),
            )

    if trie is None:
        raise ValueError(
            "trie constraint spec requires a trie instance or cached trie_key"
        )

    return TrieConstraintSpec(
        trie=_resolve_trie_constraint_trie(trie),
        config=trie_spec.config,
        trie_key=trie_spec.trie_key,
    )


def _get_trie_constraint_spec(
    extra_args: Mapping[str, Any] | None,
) -> TrieConstraintSpec | None:
    if not extra_args:
        return None

    spec = extra_args.get(TRIE_CONSTRAINT_EXTRA_ARG_KEY)
    if spec is None:
        return None
    return _coerce_trie_constraint_spec(spec)


def validate_trie_constraint_extra_args(extra_args: Mapping[str, Any] | None) -> None:
    _get_trie_constraint_spec(extra_args)


def make_trie_logits_processor(
    trie: Any,
    config: TrieConstraintConfig,
) -> LogitsProcessor:
    return TrieConstraint(
        trie=trie,
        config=_coerce_trie_constraint_config(config),
    ).__call__


def get_trie_logits_processor(
    extra_args: Mapping[str, Any] | None,
) -> LogitsProcessor | None:
    spec = _get_trie_constraint_spec(extra_args)
    if spec is None:
        return None
    if _trie_constraint_debug_enabled():
        logger.info(
            "Creating trie logits processor: prompt_len=%s forced_prefix_len=%d "
            "max_sid_len=%s trie_type=%s",
            spec.config.prompt_len,
            len(spec.config.forced_prefix_ids),
            getattr(spec.trie, "max_path_len", None)
            if spec.config.max_sid_len is None
            else spec.config.max_sid_len,
            type(spec.trie).__name__,
        )
    return make_trie_logits_processor(spec.trie, spec.config)


def build_trie_constraint_extra_args(
    trie: Any | None,
    config: TrieConstraintConfig | Mapping[str, Any],
    *,
    trie_key: str | None = None,
) -> dict[str, Any]:
    if trie is None and trie_key is None:
        raise ValueError(
            "trie constraint extra_args require a trie instance or trie_key"
        )
    cfg = _coerce_trie_constraint_config(config)
    if trie is not None and trie_key is not None:
        register_trie_constraint(trie_key, trie)
    return {
        TRIE_CONSTRAINT_EXTRA_ARG_KEY: _serialize_trie_constraint_spec(
            trie=trie,
            config=cfg,
            trie_key=trie_key,
        )
    }


def with_trie_constraint_prompt_len(
    extra_args: Mapping[str, Any] | None,
    prompt_len: int,
) -> dict[str, Any] | None:
    if extra_args is None:
        return None
    if prompt_len < 0:
        raise ValueError("beam-search prompt_len must be >= 0")

    raw_spec = extra_args.get(TRIE_CONSTRAINT_EXTRA_ARG_KEY)
    spec = _get_trie_constraint_spec(extra_args)
    if spec is None or spec.config.prompt_len is not None:
        return dict(extra_args)

    trie = spec.trie if spec.trie_key is None else None
    trie_key = spec.trie_key
    if isinstance(raw_spec, Mapping) and "trie" in raw_spec:
        trie = raw_spec["trie"]
    if isinstance(raw_spec, Mapping):
        trie_key = raw_spec.get(TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY, trie_key)

    patched_extra_args = dict(extra_args)
    patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY] = _serialize_trie_constraint_spec(
        trie=trie,
        config=replace(spec.config, prompt_len=prompt_len),
        trie_key=trie_key,
    )
    return patched_extra_args


def get_trie_constraint_forced_prefix_ids(
    extra_args: Mapping[str, Any] | None,
) -> list[int]:
    spec = _get_trie_constraint_spec(extra_args)
    if spec is None:
        return []
    return list(spec.config.forced_prefix_ids)


def with_trie_constraint_forced_prefix_consumed(
    extra_args: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if extra_args is None:
        return None

    raw_spec = extra_args.get(TRIE_CONSTRAINT_EXTRA_ARG_KEY)
    spec = _get_trie_constraint_spec(extra_args)
    if spec is None or not spec.config.forced_prefix_ids:
        return dict(extra_args)

    trie = spec.trie if spec.trie_key is None else None
    trie_key = spec.trie_key
    if isinstance(raw_spec, Mapping) and "trie" in raw_spec:
        trie = raw_spec["trie"]
    if isinstance(raw_spec, Mapping):
        trie_key = raw_spec.get(TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY, trie_key)

    patched_extra_args = dict(extra_args)
    patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY] = _serialize_trie_constraint_spec(
        trie=trie,
        config=replace(spec.config, forced_prefix_ids=[]),
        trie_key=trie_key,
    )
    return patched_extra_args


def get_trie_constraint_completion_suffix(
    extra_args: Mapping[str, Any] | None,
    prompt_token_ids: Sequence[int],
    output_token_ids: Sequence[int],
) -> list[int] | None:
    spec = _get_trie_constraint_spec(extra_args)
    if spec is None:
        return None
    constraint = TrieConstraint(spec.trie, spec.config)
    return constraint.get_completion_suffix(prompt_token_ids, output_token_ids)


def get_trie_constraint_max_generation_tokens(
    extra_args: Mapping[str, Any] | None,
    *,
    include_forced_prefix: bool = True,
) -> int | None:
    spec = _get_trie_constraint_spec(extra_args)
    if spec is None:
        return None

    max_sid_len = spec.config.max_sid_len
    if max_sid_len is None:
        trie_max_path_len = getattr(spec.trie, "max_path_len", None)
        if isinstance(trie_max_path_len, int) and trie_max_path_len > 0:
            max_sid_len = trie_max_path_len

    if max_sid_len is None:
        return None

    # Search steps are bounded by forced prefix + constrained SID body.
    # Terminal sid_end is appended synthetically once the trie is exhausted.
    total = max_sid_len
    if include_forced_prefix:
        total += len(spec.config.forced_prefix_ids)
    return total


def get_bad_words_logits_processors(
    bad_words: list[str], tokenizer: TokenizerLike
) -> list[LogitsProcessor]:
    bad_words_ids: list[list[int]] = list()

    for bad_word in bad_words:
        # To prohibit words both at the beginning
        # and in the middle of text
        # (related to add_prefix_space tokenizer parameter)
        for add_prefix_space in [False, True]:
            prefix = " " if add_prefix_space else ""
            prompt = prefix + bad_word.lstrip()

            prompt_token_ids = tokenizer.encode(text=prompt, add_special_tokens=False)

            # If no space at the beginning
            # or if prefix space produces a new word token
            if (not add_prefix_space) or (
                add_prefix_space
                and prompt_token_ids[0] != bad_words_ids[-1][0]
                and len(prompt_token_ids) == len(bad_words_ids[-1])
            ):
                bad_words_ids.append(prompt_token_ids)

    return [NoBadWordsLogitsProcessor(bad_words_ids=bad_words_ids)]


class NoBadWordsLogitsProcessor:
    _SMALLEST_LOGIT = float("-inf")
    _NEUTRAL_LOGIT = 0.0

    def __init__(self, bad_words_ids: list[list[int]]):
        self.bad_words_ids = bad_words_ids
        self.word_bias: torch.FloatTensor = None

    def __call__(
        self,
        past_tokens_ids: Sequence[int],
        logits: torch.FloatTensor,
    ) -> torch.Tensor:
        if self.word_bias is None:
            self._init_word_bias(logits=logits)

        last_token_bias = torch.zeros_like(logits)

        for bad_word_ids in self.bad_words_ids:
            if len(bad_word_ids) == 1:  # 1-token words already processed
                continue

            if len(bad_word_ids) > len(past_tokens_ids) + 1:
                continue

            prefix_length = len(bad_word_ids) - 1
            last_token_id = bad_word_ids[-1]
            actual_prefix = past_tokens_ids[-prefix_length:]
            expected_prefix = bad_word_ids[:prefix_length]

            assert len(actual_prefix) == len(expected_prefix)

            is_match = tuple(actual_prefix) == tuple(expected_prefix)
            last_token_bias[last_token_id] += (
                self._SMALLEST_LOGIT if is_match else self._NEUTRAL_LOGIT
            )

        logits = logits + self.word_bias + last_token_bias

        return logits

    def _init_word_bias(self, logits: torch.FloatTensor) -> None:
        # Code based on NoBadWordsLogitsProcessor and SequenceBiasLogitsProcessor  # noqa: E501
        # from https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py

        vocab_size = logits.shape[-1]

        self._check_token_ids_bounds(vocab_size=vocab_size)

        self.word_bias = torch.zeros(
            (vocab_size,), dtype=torch.float, device=logits.device
        )

        for bad_word_ids in self.bad_words_ids:
            if len(bad_word_ids) == 1:
                bad_word_id = bad_word_ids[-1]
                self.word_bias[bad_word_id] = self._SMALLEST_LOGIT

    def _check_token_ids_bounds(self, vocab_size: int) -> None:
        invalid_token_ids = []

        for bad_word_ids in self.bad_words_ids:
            for token_id in bad_word_ids:
                if token_id < 0 or token_id >= vocab_size:
                    invalid_token_ids.append(token_id)

        if len(invalid_token_ids) > 0:
            raise ValueError(
                f"The model vocabulary size is {vocab_size},"
                f" but the following tokens"
                f" were specified as bad: {invalid_token_ids}."
                f" All token id values should be integers satisfying:"
                f" 0 <= token_id < {vocab_size}."
            )
