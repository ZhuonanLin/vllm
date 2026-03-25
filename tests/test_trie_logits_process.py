import importlib.util
import sys
import types
from pathlib import Path

import torch


def _load_logits_process_module():
    vllm_pkg = sys.modules.get("vllm")
    if vllm_pkg is None:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        sys.modules["vllm"] = vllm_pkg

    tokenizers_mod = sys.modules.get("vllm.tokenizers")
    if tokenizers_mod is None:
        tokenizers_mod = types.ModuleType("vllm.tokenizers")
        tokenizers_mod.TokenizerLike = object
        sys.modules["vllm.tokenizers"] = tokenizers_mod
        vllm_pkg.tokenizers = tokenizers_mod

    logger_mod = sys.modules.get("vllm.logger")
    if logger_mod is None:
        logger_mod = types.ModuleType("vllm.logger")

        class _DummyLogger:
            def info(self, *args, **kwargs):
                return None

        logger_mod.init_logger = lambda name: _DummyLogger()
        sys.modules["vllm.logger"] = logger_mod
        vllm_pkg.logger = logger_mod

    module_name = "test_vllm_logits_process"
    if module_name in sys.modules:
        return sys.modules[module_name]

    module_path = Path(__file__).resolve().parents[1] / "vllm" / "logits_process.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


logits_process = _load_logits_process_module()
TRIE_CONSTRAINT_EXTRA_ARG_KEY = logits_process.TRIE_CONSTRAINT_EXTRA_ARG_KEY
TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY = logits_process.TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY
TrieConstraintConfig = logits_process.TrieConstraintConfig
build_trie_constraint_extra_args = logits_process.build_trie_constraint_extra_args
get_trie_logits_processor = logits_process.get_trie_logits_processor
get_trie_constraint_forced_prefix_ids = (
    logits_process.get_trie_constraint_forced_prefix_ids
)
get_trie_constraint_completion_suffix = (
    logits_process.get_trie_constraint_completion_suffix
)
get_trie_constraint_max_generation_tokens = (
    logits_process.get_trie_constraint_max_generation_tokens
)
with_trie_constraint_forced_prefix_consumed = (
    logits_process.with_trie_constraint_forced_prefix_consumed
)
with_trie_constraint_prompt_len = logits_process.with_trie_constraint_prompt_len
register_trie_constraint = logits_process.register_trie_constraint


class FakeTrie:
    def __init__(self, mapping):
        self.mapping = {
            tuple(prefix): list(tokens) for prefix, tokens in mapping.items()
        }

    def get_allowed_tokens(self, prefix):
        return self.mapping.get(tuple(prefix), [])


def _finite_token_ids(logits: torch.Tensor) -> set[int]:
    return set(torch.nonzero(torch.isfinite(logits), as_tuple=False).view(-1).tolist())


def test_trie_constraint_masks_active_span_tokens():
    trie = FakeTrie({(): [20, 21], (20,): [30]})
    processor = get_trie_logits_processor(
        build_trie_constraint_extra_args(
            trie,
            TrieConstraintConfig(
                start_id=10,
                end_id=11,
                prompt_len=3,
                eos_token_id=99,
            ),
        )
    )

    logits = torch.arange(128, dtype=torch.float32)
    out = processor([100, 101, 102], [10], logits.clone())

    assert _finite_token_ids(out) == {20, 21}
    assert out[20].item() == 20.0
    assert out[21].item() == 21.0


def test_trie_constraint_forces_prefix_and_eos_on_mismatch():
    trie = FakeTrie({(): [20]})
    processor = get_trie_logits_processor(
        build_trie_constraint_extra_args(
            trie,
            TrieConstraintConfig(
                start_id=10,
                end_id=11,
                prompt_len=2,
                eos_token_id=99,
                forced_prefix_ids=[7, 8, 10],
            ),
        )
    )

    logits = torch.arange(128, dtype=torch.float32)

    forced = processor([1, 2], [], logits.clone())
    assert _finite_token_ids(forced) == {7}
    assert forced[7].item() == 0.0

    mismatch = processor([1, 2], [6], logits.clone())
    assert _finite_token_ids(mismatch) == {99}
    assert mismatch[99].item() == 0.0


def test_trie_constraint_dead_end_forces_end_token():
    trie = FakeTrie({})
    processor = get_trie_logits_processor(
        build_trie_constraint_extra_args(
            trie,
            TrieConstraintConfig(
                start_id=10,
                end_id=11,
                prompt_len=2,
                force_end_on_dead_end=True,
            ),
        )
    )

    logits = torch.arange(128, dtype=torch.float32)
    out = processor([1, 2], [10, 42], logits.clone())

    assert _finite_token_ids(out) == {11}
    assert out[11].item() == 11.0


def test_beam_prompt_len_patch_preserves_original_config():
    trie = FakeTrie({(20,): [30]})
    extra_args = build_trie_constraint_extra_args(
        trie,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=None,
        ),
        trie_key="prompt-len-preserve",
    )

    patched_extra_args = with_trie_constraint_prompt_len(extra_args, 3)
    assert extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]["config"]["prompt_len"] is None
    assert (
        patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]["config"]["prompt_len"] == 3
    )
    assert isinstance(patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY], dict)
    assert patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]["trie"] is trie
    assert (
        patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY][
            TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY
        ]
        == "prompt-len-preserve"
    )

    processor = get_trie_logits_processor(patched_extra_args)
    logits = torch.arange(128, dtype=torch.float32)
    out = processor([100, 101, 102, 10, 20], [], logits.clone())

    assert _finite_token_ids(out) == {30}
    assert out[30].item() == 30.0


def test_build_trie_constraint_extra_args_returns_msgpack_safe_mapping():
    trie_payload = {"trie_type": "semantic_token_trie", "root": {"children": {}}}
    extra_args = build_trie_constraint_extra_args(
        trie_payload,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=None,
            forced_prefix_ids=[7, 8, 10],
        ),
        trie_key="msgpack-safe",
    )

    spec = extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]
    assert isinstance(spec, dict)
    assert spec["trie"] == trie_payload
    assert spec[TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY] == "msgpack-safe"
    assert spec["config"] == {
        "start_id": 10,
        "end_id": 11,
        "prompt_len": None,
        "eos_token_id": None,
        "max_sid_len": None,
        "force_end_on_dead_end": True,
        "forced_prefix_ids": [7, 8, 10],
        "on_forced_prefix_mismatch": "eos",
    }


def test_trie_constraint_cache_key_reuses_resolved_serialized_trie():
    trie_payload_a = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {
                        30: {
                            "children": {},
                        }
                    }
                }
            }
        },
    }
    trie_payload_b = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {
                        30: {
                            "children": {},
                        }
                    }
                }
            }
        },
    }
    config = TrieConstraintConfig(
        start_id=10,
        end_id=11,
        prompt_len=2,
    )
    extra_args_a = build_trie_constraint_extra_args(
        trie_payload_a,
        config,
        trie_key="serialized-cache-reuse",
    )
    extra_args_b = build_trie_constraint_extra_args(
        trie_payload_b,
        config,
        trie_key="serialized-cache-reuse",
    )

    spec_a = logits_process._get_trie_constraint_spec(extra_args_a)
    spec_b = logits_process._get_trie_constraint_spec(extra_args_b)

    assert spec_a is not None
    assert spec_b is not None
    assert spec_a.trie is spec_b.trie


def test_key_only_trie_constraint_extra_args_work_after_registration():
    trie_payload = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {},
                }
            }
        },
    }
    register_trie_constraint("key-only-trie", trie_payload)

    processor = get_trie_logits_processor(
        build_trie_constraint_extra_args(
            None,
            TrieConstraintConfig(
                start_id=10,
                end_id=11,
                prompt_len=2,
            ),
            trie_key="key-only-trie",
        )
    )

    logits = torch.arange(128, dtype=torch.float32)
    out = processor([1, 2], [10], logits.clone())

    assert _finite_token_ids(out) == {20}
    assert out[20].item() == 20.0


def test_key_only_prompt_len_patch_keeps_trie_out_of_extra_args():
    trie_payload = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {
                        30: {
                            "children": {},
                        }
                    }
                }
            }
        },
    }
    register_trie_constraint("key-only-prompt-len", trie_payload)
    extra_args = build_trie_constraint_extra_args(
        None,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=None,
        ),
        trie_key="key-only-prompt-len",
    )

    patched_extra_args = with_trie_constraint_prompt_len(extra_args, 2)
    spec = patched_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]

    assert "trie" not in spec
    assert spec[TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY] == "key-only-prompt-len"

    processor = get_trie_logits_processor(patched_extra_args)
    logits = torch.arange(128, dtype=torch.float32)
    out = processor([1, 2], [10, 20], logits.clone())

    assert _finite_token_ids(out) == {30}
    assert out[30].item() == 30.0


def test_key_only_forced_prefix_patch_keeps_trie_out_of_extra_args():
    trie_payload = {"trie_type": "semantic_token_trie", "root": {"children": {}}}
    register_trie_constraint("key-only-forced-prefix", trie_payload)
    extra_args = build_trie_constraint_extra_args(
        None,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=2,
            forced_prefix_ids=[7, 8, 10],
        ),
        trie_key="key-only-forced-prefix",
    )

    consumed_extra_args = with_trie_constraint_forced_prefix_consumed(extra_args)
    spec = consumed_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]

    assert "trie" not in spec
    assert spec[TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY] == "key-only-forced-prefix"
    assert get_trie_constraint_forced_prefix_ids(consumed_extra_args) == []


def test_serialized_trie_inferrs_max_sid_len_when_missing():
    trie_payload = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {
                        30: {
                            "children": {},
                        }
                    }
                }
            }
        },
    }
    processor = get_trie_logits_processor(
        build_trie_constraint_extra_args(
            trie_payload,
            TrieConstraintConfig(
                start_id=10,
                end_id=11,
                prompt_len=2,
            ),
        )
    )

    logits = torch.arange(128, dtype=torch.float32)
    out = processor([1, 2], [10, 20, 30], logits.clone())

    assert _finite_token_ids(out) == {11}
    assert out[11].item() == 11.0


def test_get_trie_constraint_max_generation_tokens_uses_forced_prefix_and_depth():
    trie_payload = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {
                        30: {
                            "children": {
                                40: {
                                    "children": {
                                        50: {
                                            "children": {},
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
    }
    extra_args = build_trie_constraint_extra_args(
        trie_payload,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=2,
            eos_token_id=99,
            forced_prefix_ids=[7, 8, 10],
        ),
    )

    assert get_trie_constraint_max_generation_tokens(extra_args) == 7
    assert (
        get_trie_constraint_max_generation_tokens(
            extra_args,
            include_forced_prefix=False,
        )
        == 4
    )


def test_with_trie_constraint_forced_prefix_consumed_clears_forced_prefix():
    trie_payload = {"trie_type": "semantic_token_trie", "root": {"children": {}}}
    extra_args = build_trie_constraint_extra_args(
        trie_payload,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=2,
            forced_prefix_ids=[7, 8, 10],
        ),
        trie_key="forced-prefix-preserve",
    )

    assert get_trie_constraint_forced_prefix_ids(extra_args) == [7, 8, 10]

    consumed_extra_args = with_trie_constraint_forced_prefix_consumed(extra_args)
    assert get_trie_constraint_forced_prefix_ids(consumed_extra_args) == []
    assert consumed_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY]["trie"] == trie_payload
    assert (
        consumed_extra_args[TRIE_CONSTRAINT_EXTRA_ARG_KEY][
            TRIE_CONSTRAINT_TRIE_KEY_ARG_KEY
        ]
        == "forced-prefix-preserve"
    )


def test_get_trie_constraint_completion_suffix_stops_at_depth_without_extra_step():
    trie_payload = {
        "trie_type": "semantic_token_trie",
        "root": {
            "children": {
                20: {
                    "children": {
                        30: {
                            "children": {
                                40: {
                                    "children": {
                                        50: {
                                            "children": {},
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
    }
    extra_args = build_trie_constraint_extra_args(
        trie_payload,
        TrieConstraintConfig(
            start_id=10,
            end_id=11,
            prompt_len=2,
            forced_prefix_ids=[7, 8, 10],
        ),
    )
    consumed_extra_args = with_trie_constraint_forced_prefix_consumed(extra_args)

    assert get_trie_constraint_completion_suffix(
        consumed_extra_args,
        [1, 2],
        [7, 8, 10, 20, 30, 40],
    ) is None
    assert get_trie_constraint_completion_suffix(
        consumed_extra_args,
        [1, 2],
        [7, 8, 10, 20, 30, 40, 50],
    ) == [11]
