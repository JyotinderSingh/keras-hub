import os
import random
import tempfile
import traceback
from unittest import mock

import keras
import numpy as np
import pytest
from absl.testing import parameterized
from keras.src.backend.common.variables import Variable

from keras_hub.src.models.gpt2.gpt2_backbone import GPT2Backbone
from keras_hub.src.models.gpt2.gpt2_causal_lm import GPT2CausalLM
from keras_hub.src.models.mixtral.mixtral_backbone import MixtralBackbone
from keras_hub.src.models.mixtral.mixtral_causal_lm import MixtralCausalLM
from keras_hub.src.models.mixtral.mixtral_decoder import (
    MixtralTransformerDecoder,
)
from keras_hub.src.models.modern_bert.modern_bert_backbone import (
    ModernBertBackbone,
)
from keras_hub.src.models.modern_bert.modern_bert_layers import (
    ModernBertEncoderLayer,
)
from keras_hub.src.models.qwen.qwen_backbone import QwenBackbone
from keras_hub.src.tests import reference_parity
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_gpt2
from keras_hub.src.utils.transformers import convert_qwen
from keras_hub.src.utils.transformers import preset_loader
from keras_hub.src.utils.transformers import safetensor_utils

GPT2_CONFIG = {
    "vocab_size": 211,
    "n_positions": 64,
    "n_embd": 48,
    "n_layer": 3,
    "n_head": 4,
    # One id for both, as in GPT-2; the default is outside this vocabulary.
    "bos_token_id": 1,
    "eos_token_id": 1,
}
MODERN_BERT_CONFIG = {
    "vocab_size": 211,
    "hidden_size": 48,
    "intermediate_size": 80,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "max_position_embeddings": 64,
    "local_attention": 8,
    "global_attn_every_n_layers": 2,
    "pad_token_id": 0,
    "cls_token_id": 1,
    "sep_token_id": 2,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
# The reasons of known failures in these tests.
QWEN3_EPSILON = (
    "qwen3_decoder.py does not pass `layer_norm_epsilon` to Qwen3Attention, "
    "so the query and key norms keep its 1e-5 default."
)
MISTRAL_FLOAT16 = (
    "convert_mistral rounds every weight to float16, so a float32 "
    "checkpoint does not load exactly."
)


class ReferenceParityTest(TestCase):
    def test_unit_draw_fixed_value(self):
        # Every parity test depends on these values; change them on purpose.
        draw = reference_parity.unit_draw(0, "wte.weight", (2, 3))
        expected = [
            [-1.1977031545881198, 0.8892476811345476, -0.7633708311511904],
            [0.6460901334155383, -0.3194623459182225, 0.1709566494281259],
        ]
        self.assertAllEqual(draw, expected)

    def test_unit_draw_is_keyed(self):
        draw = reference_parity.unit_draw(0, "wte.weight", (100_000,))
        self.assertAllEqual(
            draw, reference_parity.unit_draw(0, "wte.weight", (100_000,))
        )
        other_seed = reference_parity.unit_draw(1, "wte.weight", (100_000,))
        other_key = reference_parity.unit_draw(0, "wpe.weight", (100_000,))
        self.assertFalse(np.array_equal(draw, other_seed))
        self.assertFalse(np.array_equal(draw, other_key))
        # The standard error of both moments is about 0.003.
        self.assertAllClose(draw.mean(), 0.0, atol=0.02)
        self.assertAllClose(draw.std(), 1.0, atol=0.02)

    def test_redraw_rules(self):
        from safetensors.numpy import save_file

        inv_freq = np.array([0.25, 0.5, 1.0, 2.0], dtype="float32")
        tensors = {
            "square.weight": np.zeros((9, 9), dtype="float32"),
            "wide.weight": np.zeros((2, 8), dtype="float32"),
            "dense.bias": np.array([3.0, 4.0, 5.0, 6.0], dtype="float32"),
            "norm.weight": np.ones((4,), dtype="float32"),
            "norm.bias": np.zeros((4,), dtype="float32"),
            "bn.running_mean": np.zeros((4,), dtype="float32"),
            "running_var": np.ones((32,), dtype="float32"),
            "inv_freq": inv_freq,
            "position_ids": np.arange(4, dtype="int64"),
        }
        roles = {
            "square.weight": ("parameter", "Linear", "weight"),
            "wide.weight": ("parameter", "Linear", "weight"),
            "dense.bias": ("parameter", "Linear", "bias"),
            "norm.weight": ("parameter", "LayerNorm", "weight"),
            "norm.bias": ("parameter", "LayerNorm", "bias"),
            "bn.running_mean": ("buffer", "BatchNorm2d", "running_mean"),
            "running_var": ("buffer", "BatchNorm2d", "running_var"),
            "inv_freq": ("buffer", "RotaryEmbedding", "inv_freq"),
            "position_ids": None,
        }

        def draw(key, scale=1.0):
            shape = tensors[key].shape
            return scale * reference_parity.unit_draw(0, key, shape)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.safetensors")
            for init, scale in (("revealing", 1.0), ("low_variance", 0.01)):
                save_file(tensors, path, metadata={"format": "pt"})
                reference_parity.redraw(path, roles, init)
                redrawn, metadata = reference_parity.read_safetensors(path)
                self.assertEqual(metadata, {"format": "pt"})
                self.assertAllClose(
                    redrawn["square.weight"],
                    0.4 * draw("square.weight", scale),
                )
                self.assertAllClose(
                    redrawn["wide.weight"], 0.6 * draw("wide.weight", scale)
                )
                self.assertAllClose(
                    redrawn["dense.bias"], 0.25 * draw("dense.bias", scale)
                )
                # Normalization layers and running stats keep full-size noise.
                self.assertAllClose(
                    redrawn["norm.weight"], 1.0 + 0.25 * draw("norm.weight")
                )
                self.assertAllClose(
                    redrawn["norm.bias"], 0.25 * draw("norm.bias")
                )
                self.assertAllClose(
                    redrawn["bn.running_mean"],
                    0.25 * draw("bn.running_mean"),
                )
                expected_var = 0.5 + np.clip(
                    draw("running_var") / np.sqrt(12.0) + 0.5, 0.0, 1.0
                )
                self.assertAllClose(redrawn["running_var"], expected_var)
                self.assertIn(0.5, redrawn["running_var"])
                self.assertIn(1.5, redrawn["running_var"])
                self.assertAllEqual(redrawn["inv_freq"], inv_freq)
                self.assertAllEqual(redrawn["position_ids"], np.arange(4))

    def test_epsilon_fields(self):
        transformers = pytest.importorskip("transformers")

        def fields(config):
            found = reference_parity.epsilon_fields(config)
            return {path: getattr(*field) for path, field in found.items()}

        self.assertEqual(
            fields(transformers.GPT2Config()), {"layer_norm_epsilon": 1e-5}
        )
        # Sub-configs are searched too.
        self.assertEqual(
            fields(transformers.Gemma3Config()),
            {
                "text_config.rms_norm_eps": 1e-6,
                "vision_config.layer_norm_eps": 1e-6,
            },
        )
        # DistilBERT hard-codes its epsilon.
        self.assertEqual(fields(transformers.DistilBertConfig()), {})

    def test_build_reference_sets_epsilons(self):
        for module in ("torch", "transformers", "safetensors"):
            pytest.importorskip(module)
        with tempfile.TemporaryDirectory() as directory:
            plain = reference_parity.build_reference(
                "GPT2LMHeadModel",
                GPT2_CONFIG,
                os.path.join(directory, "plain"),
                "low_variance",
            )
            model = reference_parity.build_reference(
                "GPT2LMHeadModel",
                GPT2_CONFIG,
                os.path.join(directory, "epsilon"),
                "low_variance",
                epsilon=3e-4,
            )
            tensors = [
                reference_parity.read_safetensors(
                    os.path.join(directory, name, "model.safetensors")
                )[0]
                for name in ("plain", "epsilon")
            ]
        self.assertEqual(plain.config.layer_norm_epsilon, 1e-5)
        # The saved config and every layer norm of the model have it.
        self.assertEqual(model.config.layer_norm_epsilon, 3e-4)
        norms = [m for m in model.modules() if hasattr(m, "eps")]
        self.assertLen(norms, 2 * GPT2_CONFIG["n_layer"] + 1)
        self.assertTrue(all(norm.eps == 3e-4 for norm in norms))
        # The weights are the same draws.
        self.assertEqual(sorted(tensors[0]), sorted(tensors[1]))
        for key, value in tensors[0].items():
            self.assertAllEqual(value, tensors[1][key])

    def test_marker_roles_rejects_mixed_tensor(self):
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))

            def save_pretrained(self, directory):
                from safetensors.numpy import save_file

                save_file(
                    {"weight": np.array([[1.0, 2.0], [1.0, 1.0]], "float32")},
                    os.path.join(directory, "model.safetensors"),
                )

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Cannot tell"):
                reference_parity.marker_roles(TinyModel(), directory)

    def test_marker_roles_uses_state_dict(self):
        import torch
        from safetensors.torch import save_file

        class Child(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("running_mean", torch.zeros(2))

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))
                self.child = Child()
                # Same leaf name as child.running_mean, but non-persistent.
                self.register_buffer(
                    "running_mean", torch.full((2,), -7.0), persistent=False
                )
                self.register_buffer(
                    "position_ids", torch.arange(2, dtype=torch.int64)
                )

            def save_pretrained(self, directory):
                save_file(
                    self.state_dict(),
                    os.path.join(directory, "model.safetensors"),
                )

        model = TinyModel()
        with tempfile.TemporaryDirectory() as directory:
            roles = reference_parity.marker_roles(model, directory)
        self.assertEqual(
            roles,
            {
                "weight": ("parameter", "TinyModel", "weight"),
                "child.running_mean": (
                    "buffer",
                    "Child",
                    "running_mean",
                ),
                "position_ids": None,
            },
        )
        self.assertAllEqual(
            model.running_mean.numpy(), np.full((2,), -7.0, "float32")
        )

    def test_text_inputs(self):
        token_ids, padding_mask = reference_parity.text_inputs(211)
        self.assertEqual(token_ids.shape, (4, 17))
        self.assertTrue(np.all(token_ids >= 5) and np.all(token_ids < 211))
        self.assertAllEqual(token_ids, reference_parity.text_inputs(211)[0])
        valid = [list(np.flatnonzero(row)) for row in padding_mask]
        self.assertEqual(valid[0], list(range(17)))
        self.assertEqual(valid[1], list(range(11)))
        self.assertEqual(valid[2], list(range(6, 17)))
        self.assertEqual(valid[3], [0, 1, 2] + list(range(6, 14)))

    def test_keras_inputs(self):
        token_ids, padding_mask = reference_parity.text_inputs(211)
        backbone = mock.Mock()
        backbone.input = {"token_ids": None, "padding_mask": None}
        inputs = reference_parity.keras_inputs(
            backbone, token_ids, padding_mask
        )
        self.assertEqual(sorted(inputs), ["padding_mask", "token_ids"])
        backbone.input["segment_ids"] = None
        inputs = reference_parity.keras_inputs(
            backbone, token_ids, padding_mask
        )
        self.assertAllEqual(inputs["segment_ids"][0], [0] * 8 + [1] * 9)

    def test_per_position_error(self):
        reference = np.array([[[2.0, 2.0, 2.0, 2.0], [0.01, 0.01, 0.01, 0.01]]])
        delta = np.array([[[0.0, 0.3, 0.0, 0.0], [0.0, 0.0, 0.0, 0.002]]])
        status, error = reference_parity.per_position_error(
            reference + delta, reference
        )
        self.assertEqual(status, "ok")
        # max(0.3 / 2, 0.002 / 0.01): each difference relative to the root
        # mean square of the reference at its position.
        self.assertAllClose(error, 0.2)

    def test_per_position_error_statuses(self):
        error = reference_parity.per_position_error
        reference = np.zeros((2, 3, 4))
        nan = reference.copy()
        nan[0, 1, 2] = np.nan
        inf = reference.copy()
        inf[1, 2, 3] = np.inf
        self.assertEqual(error(np.zeros((2, 3, 5)), reference), ("shape", None))
        self.assertEqual(error(nan, reference), ("nonfinite_keras", None))
        self.assertEqual(error(inf, reference), ("nonfinite_keras", None))
        self.assertEqual(error(reference, nan), ("nonfinite_reference", None))
        # Masked positions are left out, even when they are not finite.
        mask = np.ones((2, 3))
        mask[0, 1] = 0
        self.assertEqual(error(nan, reference, mask), ("ok", 0.0))
        # Where the reference is zero, any other output fails.
        self.assertGreater(error(reference + 1e-9, reference)[1], 1.0)

    def test_check_parity(self):
        check = reference_parity.check_parity
        self.assertIsNone(check({"hidden": ("ok", 1e-5)}))
        self.assertIn(
            "hidden 2.00e-04",
            check({"hidden": ("ok", 2e-4), "logits": ("ok", 0)}),
        )
        # Threshold compares the unrounded value, even if rounded when printed.
        self.assertEqual(
            check({"hidden": ("ok", 1.001e-4)}),
            "per-position error above 1e-04: hidden 1.00e-04",
        )
        self.assertEqual(
            check({"hidden": ("ok", 1.04e-4)}),
            "per-position error above 1e-04: hidden 1.04e-04",
        )
        self.assertIn(
            "logits: NaN or inf in the Keras output",
            check({"hidden": ("ok", 0.0), "logits": ("nonfinite_keras", None)}),
        )

    def test_check_config_accepts(self):
        pytest.importorskip("transformers")
        check = reference_parity.check_config
        self.assertEqual(check("GPT2LMHeadModel", GPT2_CONFIG), [])
        # Equal to the default, but exempt: convert_bert supports only 2.
        config = {"vocab_size": 211, "type_vocab_size": 2, "pad_token_id": 0}
        self.assertEqual(check("BertModel", config), [])

    def test_check_config_rejects_unclassified_fields(self):
        pytest.importorskip("transformers")
        for field, value in (
            ("hidden_act", "gelu"),
            ("attention_dropout", 0.1),
            ("attention_bias", True),
            ("rope_theta", 100.0),
            ("not_a_field", 1),
        ):
            self.assertEqual(
                reference_parity.check_config(
                    "LlamaForCausalLM", {field: value}
                ),
                [
                    f"`{field}` is not a field a parity test may set; ask a "
                    f"maintainer to classify `{field}`."
                ],
            )
        # The helper owns the epsilons.
        self.assertEqual(
            reference_parity.check_config(
                "LlamaForCausalLM", {"rms_norm_eps": 1e-5}
            ),
            [
                "`rms_norm_eps` is set by the helper: the epsilon check sets "
                "every normalization epsilon field to 3e-04, then to 3e-03. "
                "Remove it from `config`."
            ],
        )
        # Each of its values must be far from the default of every epsilon
        # field.
        with mock.patch.object(reference_parity, "EPSILONS", (3e-4, 3e-5)):
            self.assertEqual(
                reference_parity.check_config("GPT2LMHeadModel", GPT2_CONFIG),
                [
                    "`layer_norm_epsilon` defaults to 1e-05, within a factor "
                    "of 10 of 3e-05, a value of the epsilon check; ask a "
                    "maintainer to choose other EPSILONS."
                ],
            )

    def test_check_config_rejects_bad_values(self):
        pytest.importorskip("transformers")
        for field, value, message in (
            ("vocab_size", 16, "`vocab_size=16` is out of bounds"),
            ("vocab_size", 1000, "`vocab_size=1000` is out of bounds"),
            ("n_embd", 128, "`n_embd=128` is out of bounds"),
            ("n_layer", 1, "`n_layer=1` is out of bounds"),
            ("n_layer", 7, "`n_layer=7` is out of bounds"),
            ("n_head", 1, "`n_head=1` is out of bounds"),
            ("n_positions", 16, "`n_positions=16` is out of bounds"),
            ("n_positions", 256, "`n_positions=256` is out of bounds"),
            ("bos_token_id", 5, "`bos_token_id=5` is out of bounds"),
            # A window as long as the inputs would leave it untested.
            ("sliding_window", 4096, "`sliding_window=4096` is out of bounds"),
            ("sliding_window", 17, "`sliding_window=17` is out of bounds"),
            ("n_layer", 3.0, "`n_layer` must be an integer"),
            ("n_layer", True, "`n_layer` must be an integer"),
        ):
            config = dict(GPT2_CONFIG, **{field: value})
            problems = reference_parity.check_config("GPT2LMHeadModel", config)
            self.assertLen(problems, 1)
            self.assertIn(message, problems[0])

    def test_check_config_rejects_head_dim(self):
        pytest.importorskip("transformers")
        config = {
            "hidden_size": 72,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "head_dim": 10,
        }
        check = reference_parity.check_config
        self.assertEqual(check("LlamaForCausalLM", config), [])
        # A converter that computes the head size would pass with 12.
        self.assertEqual(
            check("LlamaForCausalLM", dict(config, head_dim=12)),
            [
                "`head_dim=12` equals `hidden_size // num_attention_heads`; "
                "use another value so that the test shows the converter "
                "reads `head_dim`."
            ],
        )
        self.assertEqual(
            check("LlamaForCausalLM", dict(config, head_dim=1)),
            ["`head_dim=1` is out of bounds: a size field must be at least 4."],
        )

    def test_check_config_rejects_derived_values(self):
        pytest.importorskip("transformers")
        check = reference_parity.check_config
        config = {"hidden_size": 72, "num_attention_heads": 6}
        kv_heads = (
            "`num_key_value_heads` is {}; set it to more than 1 and less than "
            "`num_attention_heads` (6), so that the test runs grouped-query "
            "attention."
        )
        # LlamaConfig sets `num_key_value_heads` to `num_attention_heads`
        # when it is not given.
        self.assertEqual(
            check("LlamaForCausalLM", config), [kv_heads.format(6)]
        )
        self.assertEqual(
            check("LlamaForCausalLM", dict(config, num_key_value_heads=6)),
            [kv_heads.format(6)],
        )
        self.assertEqual(
            check("LlamaForCausalLM", dict(config, num_key_value_heads=2)), []
        )
        # One key/value head is below the bound of a heads field.
        self.assertEqual(
            check("LlamaForCausalLM", dict(config, num_key_value_heads=1)),
            [
                "`num_key_value_heads=1` is out of bounds: a heads field must "
                "be at least 2."
            ],
        )
        # A value that the config class derives must be within bounds too:
        # the head size here, and below the window of ModernBERT, whose
        # `local_attention` is twice `sliding_window`.
        self.assertEqual(
            check(
                "LlamaForCausalLM",
                {
                    "hidden_size": 16,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                },
            ),
            [
                "`head_dim=2` is out of bounds: a size field must be at least "
                "4. LlamaConfig derives it from the fields that the test sets."
            ],
        )
        self.assertEqual(
            check("ModernBertModel", {"sliding_window": 12}),
            [
                "`local_attention=24` is out of bounds: a window field must "
                "be 2 to 16. ModernBertConfig derives it from the fields that "
                "the test sets."
            ],
        )

    def test_check_config_rejects_default_shape(self):
        pytest.importorskip("transformers")
        problems = reference_parity.check_config(
            "LlamaForCausalLM", {"intermediate_size": 11008}
        )
        self.assertEqual(
            problems,
            [
                "`intermediate_size=11008` equals the LlamaConfig default; use "
                "another value so that the test shows the converter reads "
                "`intermediate_size`."
            ],
        )
        self.assertEqual(
            reference_parity.check_config("NotAModel", {}),
            ["`NotAModel` is not a transformers class."],
        )

    def test_check_config_rejects_default_structure(self):
        pytest.importorskip("transformers")
        check = reference_parity.check_config
        # A converter that ignores the top-k of Mixtral would pass with the
        # default of 2, as the Keras backbone defaults to 2 too.
        self.assertEqual(
            check("MixtralForCausalLM", {"num_experts_per_tok": 2}),
            [
                "`num_experts_per_tok=2` equals the MixtralConfig default; "
                "use another value so that the test shows the converter "
                "reads `num_experts_per_tok`."
            ],
        )
        # A field in DEFAULT_FIELDS may keep its default.
        config = {
            "hidden_size": 72,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "decoder_sparse_step": 1,
        }
        self.assertEqual(check("Qwen2MoeForCausalLM", config), [])

    def test_reference_parameter_cap(self):
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
        config = {
            "vocab_size": 512,
            "hidden_size": 96,
            "intermediate_size": 5000,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        }
        self.assertEqual(
            reference_parity.check_config("LlamaForCausalLM", config), []
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "more than 5,000,000"):
                reference_parity.build_reference(
                    "LlamaForCausalLM", config, directory, "revealing"
                )

    def test_check_reasons(self):
        check = reference_parity.check_reasons
        self.assertEqual(check("derived_weights", {"*inv_freq": "RoPE"}), [])
        self.assertEqual(
            check("derived_weights", {"*inv_freq": None, "*bias": " "}),
            [
                "`derived_weights`: `*inv_freq` needs a non-empty reason.",
                "`derived_weights`: `*bias` needs a non-empty reason.",
            ],
        )

    def test_check_known_failures(self):
        check = reference_parity.check_known_failures
        known = {
            "low_variance": (QWEN3_EPSILON, 3e-2),
            "epsilon": (QWEN3_EPSILON, 2e-3),
        }
        self.assertEqual(check(known), [])
        problems = check(
            {
                "unread": ("Not read.", 1.0),
                "revealing": MISTRAL_FLOAT16,
                "low_variance": (" ", 1e-2),
            }
        )
        self.assertLen(problems, 3)
        self.assertIn("`unread` is not a parity check", problems[0])
        for problem in problems[1:]:
            self.assertIn("needs a tuple `(reason, max_error)`", problem)
        # The reason must not be empty.
        self.assertLen(check({"revealing": (" ", 1e-2)}), 1)
        # `max_error` must be above the threshold, finite, and not a bool.
        for bad_max in (
            1e-4,
            True,
            float("inf"),
            float("nan"),
            10**400,
        ):
            self.assertLen(check({"revealing": (MISTRAL_FLOAT16, bad_max)}), 1)
        for bad_container in ([], ["revealing"], False):
            problems = check(bad_container)
            self.assertLen(problems, 1)
            self.assertIn("must be a mapping", problems[0])

    def test_check_patterns(self):
        names = ["h.0.weight", "h.0.bias", "lm_head.weight", "lm_head.bias"]
        unread = ["lm_head.weight", "lm_head.bias"]
        nouns = ("unread tensor", "read")
        check = reference_parity.check_patterns
        self.assertEqual(
            check("ignored", ["lm_head.*"], names, unread, nouns), []
        )
        self.assertEqual(
            check(
                "ignored", ["pooler.*", "h.0.*", "*[!s]"], names, unread, nouns
            ),
            [
                "`ignored`: `pooler.*` matches no unread tensor; remove it.",
                "`ignored`: `h.0.*` matches no unread tensor; remove it.",
                "`ignored`: `*[!s]` also matches `h.0.weight`, which the "
                "converter read; make it specific.",
            ],
        )

    def test_apply_known_failures(self):
        def apply(known_failures, **errors):
            comparisons = {
                check: {"hidden": ("ok", error)}
                for check, error in errors.items()
            }
            return reference_parity.apply_known_failures(
                comparisons, known_failures, ["rms_norm_eps"]
            )

        known = {"low_variance": (QWEN3_EPSILON, 3e-2)}
        # A known failure within its max_error is expected.
        self.assertEqual(
            apply(known, revealing=1e-5, low_variance=1.3e-2),
            (
                [],
                [
                    f"low_variance: {QWEN3_EPSILON}\n  measured: per-position "
                    "error above 1e-04: hidden 1.30e-02 (max_error 0.03)"
                ],
            ),
        )
        # A failure that is not listed is a failure, with a hint.
        failures, expected = apply(known, revealing=2e-4)
        self.assertEqual(expected, [])
        self.assertLen(failures, 1)
        self.assertStartsWith(
            failures[0],
            "revealing: per-position error above 1e-04: hidden 2.00e-04\n  "
            "Weights drawn at full scale: look for a swapped, transposed",
        )
        # A known failure that no longer happens is a failure.
        self.assertEqual(
            apply(known, low_variance=1e-5),
            (
                [
                    "known failure `low_variance` no longer happens; remove it "
                    f"from known_failures (reason was: {QWEN3_EPSILON})"
                ],
                [],
            ),
        )
        # So is one above its max_error: a new defect, or the known one grew.
        failures, _ = apply(known, low_variance=0.5)
        self.assertIn("This is above the max_error 0.03", failures[0])
        self.assertIn("look for a normalization epsilon", failures[0])
        # The epsilon hint shows only when revealing passes or stays within
        # its known failure; when both fail, a wiring bug is more likely.
        revealing_known = {"revealing": (MISTRAL_FLOAT16, 3e-4)}
        failures, _ = apply(revealing_known, revealing=2e-4, low_variance=1)
        self.assertIn("look for a normalization epsilon", failures[0])
        failures, _ = apply({}, revealing=2e-4, low_variance=1)
        self.assertIn("look for a swapped, transposed", failures[0])
        self.assertEqual(
            failures[1],
            "low_variance: per-position error above 1e-04: hidden 1.00e+00\n"
            "  Revealing fails too: one bug usually fails both, so start "
            "there. If the low_variance error is far larger, suspect a "
            "normalization epsilon. Epsilon fields of the reference config: "
            "`rms_norm_eps`.",
        )
        failures, _ = reference_parity.apply_known_failures(
            {"low_variance": {"hidden": ("nonfinite_keras", None)}}, known
        )
        self.assertIn("NaN or inf in the Keras output", failures[0])
        # Even an infinite max_error cannot excuse an invalid comparison.
        failures, expected = reference_parity.apply_known_failures(
            {"revealing": {"hidden": ("shape", None)}},
            {"revealing": (MISTRAL_FLOAT16, float("inf"))},
        )
        self.assertEqual(expected, [])
        self.assertIn("Invalid comparison cannot be excused", failures[0])
        # And one far below it, whose max_error would hide a new defect.
        failures, _ = apply(known, low_variance=1e-3)
        self.assertIn("less than 1/10 of its max_error 0.03", failures[0])
        self.assertIn("the remaining error is another defect", failures[0])
        # A known failure whose check did not run, as after a failed load,
        # is not judged.
        self.assertEqual(apply(known), ([], []))

    @parameterized.named_parameters(
        ("exact_lower_bound", 0.0055, True),
        ("below_lower_bound", float(np.nextafter(0.0055, 0.0)), False),
        ("exact_upper_bound", 0.055, True),
        ("above_upper_bound", float(np.nextafter(0.055, 1.0)), False),
        ("equal_to_threshold", reference_parity.PARITY_THRESHOLD, False),
    )
    def test_apply_known_failures_bounds(self, error, is_expected):
        known = {"revealing": (MISTRAL_FLOAT16, 0.055)}
        failures, expected = reference_parity.apply_known_failures(
            {"revealing": {"hidden": ("ok", error)}}, known
        )
        if is_expected:
            self.assertEqual(failures, [])
            self.assertLen(expected, 1)
        else:
            self.assertEqual(expected, [])
            self.assertLen(failures, 1)
            if error == reference_parity.PARITY_THRESHOLD:
                self.assertIn("no longer happens", failures[0])
            elif error > 0.055:
                self.assertIn("above the max_error 0.055", failures[0])
            else:
                self.assertIn("less than 1/10 of its max_error", failures[0])

    def test_apply_known_failures_mixed_outputs(self):
        known = {"revealing": (MISTRAL_FLOAT16, 0.03)}
        failures, expected = reference_parity.apply_known_failures(
            {"revealing": {"hidden": ("ok", 1e-5), "logits": ("ok", 0.015)}},
            known,
        )
        self.assertEqual(failures, [])
        self.assertLen(expected, 1)
        self.assertIn("logits 1.50e-02", expected[0])
        for bad_status in ("nonfinite_keras", "missing_reference", "shape"):
            failures, expected = reference_parity.apply_known_failures(
                {
                    "revealing": {
                        "hidden": ("ok", 0.015),
                        "logits": (bad_status, None),
                    }
                },
                known,
            )
            self.assertEqual(expected, [])
            self.assertLen(failures, 1)
            self.assertIn("Invalid comparison cannot be excused", failures[0])
        # A known failure of the epsilon check fails the test when the
        # reference config has no epsilon field, as that check never runs.
        failures, _ = reference_parity.apply_known_failures(
            {"revealing": {"hidden": ("ok", 1e-5)}},
            {"epsilon": (QWEN3_EPSILON, 1.0)},
        )
        self.assertEqual(
            failures,
            [
                "known failure `epsilon` is for a check that does not run, as "
                "the reference config has no normalization epsilon field; "
                "remove it"
            ],
        )

    def test_apply_known_failures_epsilon(self):
        def apply(known_failures, **errors):
            comparisons = {
                check: {"hidden": ("ok", error)}
                for check, error in errors.items()
            }
            return reference_parity.apply_known_failures(
                comparisons, known_failures, ["rms_norm_eps"]
            )

        passing = {"revealing": 1e-5, "low_variance": 1e-6}
        # The hint names the epsilon field that the check set, and its
        # values.
        self.assertEqual(
            apply({}, **passing, epsilon=3.19),
            (
                [
                    "epsilon: per-position error above 1e-04: hidden "
                    "3.19e+00\n  The low_variance weights, with `rms_norm_eps` "
                    "of the reference config set to 3e-04, then to 3e-03: "
                    "look at how the converter maps `rms_norm_eps` to the "
                    "backbone, and for an epsilon hard-coded in the backbone "
                    "or its layers."
                ],
                [],
            ),
        )
        # When another check fails too, start there.
        failures, _ = apply({}, **dict(passing, low_variance=1), epsilon=3.19)
        self.assertStartsWith(
            failures[1],
            "epsilon: per-position error above 1e-04: hidden 3.19e+00\n  "
            "Another check fails too: one bug usually fails all of them, so "
            "start there. If the epsilon error is far larger, look at how "
            "the converter maps `rms_norm_eps`",
        )
        # A known failure of the epsilon check follows the same rules. Its
        # entry names the fields set and their value.
        known = {"epsilon": (QWEN3_EPSILON, 1.5e-3)}
        failures, expected = apply(known, **passing, epsilon=7.1e-4)
        self.assertEqual(failures, [])
        self.assertStartsWith(
            expected[0],
            "epsilon (rms_norm_eps set to 3e-04, then to 3e-03): "
            f"{QWEN3_EPSILON}",
        )
        failures, _ = apply(known, **passing, epsilon=1e-5)
        self.assertStartsWith(failures[0], "known failure `epsilon` no longer")
        failures, _ = apply(known, **passing, epsilon=0.5)
        self.assertIn("above the max_error 0.0015", failures[0])
        self.assertIn("look at how the converter maps", failures[0])

    def test_compare_outputs_missing_and_masking(self):
        ones = np.ones((1, 2, 1))
        pooled = np.ones((1, 2))
        mask = np.array([[1, 0]])
        comparison = reference_parity.compare_outputs(
            {"hidden": ones, "logits": ones},
            {"hidden": ones, "pooled": pooled},
            mask,
        )
        self.assertEqual(comparison["pooled"], ("missing_keras", None))
        self.assertEqual(comparison["logits"], ("missing_reference", None))
        self.assertIsNotNone(reference_parity.check_parity(comparison))
        # Empty comparisons fail on missing `hidden`.
        empty = reference_parity.compare_outputs({}, {}, mask)
        self.assertEqual(empty, {"hidden": ("missing_reference", None)})
        self.assertEqual(reference_parity.largest_error({}), float("inf"))
        # Masked positions are ignored for hidden/logits, not for pooled.
        comparison = reference_parity.compare_outputs(
            {
                "hidden": np.array([[[1.0], [99.0]]]),
                "logits": np.array([[[2.0], [99.0]]]),
                "pooled": np.array([[1.0, 2.0]]),
            },
            {"hidden": ones, "logits": ones, "pooled": pooled},
            mask,
        )
        self.assertEqual(
            comparison,
            {
                "hidden": ("ok", 0.0),
                "pooled": ("ok", 1.0),
                "logits": ("ok", 1.0),
            },
        )

    @parameterized.named_parameters(
        ("matches_mask", 2),
        ("differs_from_mask", 3),
    )
    def test_classifier_logits_have_no_sequence_axis(self, num_classes):
        ones = np.ones((1, 2, 1))
        reference_logits = np.ones((1, num_classes))
        keras_logits = reference_logits.copy()
        keras_logits[0, 1] = 2.0
        mask = np.array([[1, 0]])
        comparison = reference_parity.compare_outputs(
            {"hidden": ones, "logits": keras_logits},
            {"hidden": ones, "logits": reference_logits},
            mask,
        )
        self.assertEqual(
            comparison, {"hidden": ("ok", 0.0), "logits": ("ok", 1.0)}
        )

    @parameterized.named_parameters(
        (
            "nonfinite",
            {"hidden": np.array([[[np.nan, 2.0], [3.0, 4.0]]])},
            "invalid comparison",
        ),
        ("shape", {"hidden": np.zeros((1, 2, 3))}, "invalid comparison"),
        ("missing", {}, "invalid comparison"),
        (
            "no_movement",
            {"hidden": np.array([[[1.0, 2.0], [3.0, 4.0]]])},
            "moved hidden by only",
        ),
    )
    def test_check_negative_control_invalid_and_no_movement(
        self, rolled, expected_text
    ):
        original = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32"
        )
        embeddings = keras.Variable(original.copy(), name="embeddings")
        backbone = mock.Mock()
        backbone.token_embedding.embeddings = embeddings
        reference = {"hidden": np.array([[[1.0, 2.0], [3.0, 4.0]]])}
        mask = np.ones((1, 2), dtype="int32")
        seen = []

        def fake_outputs(*args, **kwargs):
            seen.append(np.array(keras.ops.convert_to_numpy(embeddings.value)))
            return rolled

        with mock.patch.object(
            reference_parity, "keras_outputs", side_effect=fake_outputs
        ):
            _, problems = reference_parity.check_negative_control(
                backbone, None, {}, reference, mask
            )
        self.assertLen(seen, 1)
        self.assertAllEqual(seen[0], np.roll(original, 1, axis=0))
        self.assertLen(problems, 1)
        self.assertIn("negative control:", problems[0])
        self.assertIn(expected_text, problems[0])
        self.assertAllEqual(
            keras.ops.convert_to_numpy(embeddings.value), original
        )

    @parameterized.named_parameters(
        ("logits_unmoved", "logits", True, False, "logits"),
        ("pooled_unmoved", "pooled", True, False, "pooled"),
        ("hidden_unmoved", "logits", False, True, "hidden"),
        ("both_moved", "logits", True, True, None),
    )
    def test_check_negative_control_checks_each_output(
        self, second_name, move_hidden, move_second, unmoved_name
    ):
        original = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], "float32")
        embeddings = keras.Variable(original.copy(), name="embeddings")
        backbone = mock.Mock()
        backbone.token_embedding.embeddings = embeddings
        hidden = np.array([[[1.0, 1.0], [2.0, 2.0]]], "float32")
        second = np.array([[1.0, 1.0]], "float32")
        reference = {"hidden": hidden, second_name: second}
        rolled = {
            "hidden": hidden * (2.0 if move_hidden else 1.0),
            second_name: second * (1.5 if move_second else 1.0),
        }
        mask = np.ones((1, 2), dtype="int32")
        with mock.patch.object(
            reference_parity, "keras_outputs", return_value=rolled
        ):
            error, problems = reference_parity.check_negative_control(
                backbone, None, {}, reference, mask
            )
        if unmoved_name is None:
            self.assertEqual(problems, [])
            self.assertAllClose(error, 0.5)
        else:
            self.assertEqual(error, 0.0)
            self.assertLen(problems, 1)
            self.assertIn(f"moved {unmoved_name} by only 0.00e+00", problems[0])

    def test_negative_control_without_token_embedding(self):
        backbone = mock.Mock(token_embedding=None)
        error, problems = reference_parity.check_negative_control(
            backbone, None, {}, {}, None
        )
        self.assertEqual(error, 0.0)
        self.assertEqual(
            problems, ["negative control: backbone has no token embedding."]
        )

    def test_reference_outputs_skips_head_when_not_requested(self):
        import torch

        model = mock.Mock()
        model.base_model.return_value = mock.Mock(
            last_hidden_state=torch.ones((1, 2, 3)),
            pooler_output=None,
        )
        inputs = {
            "token_ids": np.ones((1, 2), dtype="int32"),
            "padding_mask": np.ones((1, 2), dtype="int32"),
        }
        outputs = reference_parity.reference_outputs(
            model, inputs, include_logits=False
        )
        model.assert_not_called()
        self.assertEqual(list(outputs), ["hidden"])
        self.assertAllEqual(outputs["hidden"], np.ones((1, 2, 3)))

    def run_with_errors(self, errors, problems=(), known_failures=None):
        comparisons = {
            check: {"hidden": ("ok", error)} for check, error in errors.items()
        }
        outcome = (
            list(problems),
            comparisons,
            ["converter: convert_gpt2"],
            ["layer_norm_epsilon"],
        )
        with mock.patch.object(
            reference_parity, "run_checks", return_value=outcome
        ):
            self.run_reference_parity_test(
                model_type="gpt2",
                reference_class="GPT2LMHeadModel",
                config=GPT2_CONFIG,
                backbone_cls=GPT2Backbone,
                known_failures=known_failures,
            )

    def test_known_failures_are_strict(self):
        passing = {"revealing": 1e-5, "low_variance": 1e-6, "epsilon": 1e-6}
        failing = dict(passing, low_variance=1.3e-2)
        known = {"low_variance": (QWEN3_EPSILON, 3e-2)}
        self.run_with_errors(passing)
        # The test shows as XFAIL, with the reasons. `pytest.xfail` is
        # patched, so that this test passes under `pytest --runxfail` too.
        xfailed = pytest.xfail.Exception
        with mock.patch.object(pytest, "xfail", side_effect=xfailed) as xfail:
            with self.assertRaises(xfailed):
                self.run_with_errors(failing, known_failures=known)
        self.assertIn(QWEN3_EPSILON, xfail.call_args.args[0])
        # `pytest --runxfail` makes `pytest.xfail` return; the test fails.
        with mock.patch.object(pytest, "xfail") as xfail:
            with self.assertRaisesRegex(AssertionError, "Qwen3Attention"):
                self.run_with_errors(failing, known_failures=known)
        xfail.assert_called_once()
        # The epsilon check is judged like the others.
        with self.assertRaisesRegex(
            AssertionError,
            "epsilon: per-position error above 1e-04: hidden 3.19e\\+00\n"
            "  The low_variance weights, with `layer_norm_epsilon` of the",
        ):
            self.run_with_errors(dict(passing, epsilon=3.19))
        with self.assertRaisesRegex(
            AssertionError, "low_variance: per-position error above 1e-04"
        ) as caught:
            self.run_with_errors(failing)
        message = str(caught.exception)
        self.assertStartsWith(
            message,
            "Reference parity of model_type `gpt2` "
            "(GPT2LMHeadModel against GPT2Backbone):",
        )
        self.assertIn("\nMeasured:\n  converter: convert_gpt2", message)
        with self.assertRaisesRegex(
            AssertionError,
            "known failure `low_variance` no longer happens; remove it",
        ):
            self.run_with_errors(passing, known_failures=known)
        # A new defect cannot hide behind a known failure.
        with self.assertRaisesRegex(AssertionError, "above the max_error"):
            self.run_with_errors(
                dict(passing, low_variance=0.5), known_failures=known
            )
        # Problems are never known failures; list excused ones too.
        with mock.patch.object(pytest, "xfail") as xfail:
            with self.assertRaises(AssertionError) as caught:
                self.run_with_errors(
                    failing, ["negative control: blind"], known_failures=known
                )
        xfail.assert_not_called()
        message = str(caught.exception)
        self.assertIn("negative control: blind", message)
        self.assertIn("Known failures that still fail:", message)
        self.assertIn("low_variance:", message)
        # Missing or unexpected checks fail closed without load problems.
        for bad_errors in ({}, dict(failing, extra=1e-5)):
            with mock.patch.object(pytest, "xfail") as xfail:
                with self.assertRaisesRegex(AssertionError, "expected checks"):
                    self.run_with_errors(bad_errors, known_failures=known)
            xfail.assert_not_called()
        # A load problem with no comparisons shows only the load problem.
        with self.assertRaises(AssertionError) as caught:
            self.run_with_errors({}, ["load: failed"], known_failures=known)
        self.assertIn("load: failed", str(caught.exception))
        self.assertNotIn("expected checks", str(caught.exception))

    def test_bad_arguments_fail_before_running(self):
        with mock.patch.object(reference_parity, "run_checks") as run_checks:
            with self.assertRaisesRegex(AssertionError, "layer_norm_epsilon"):
                self.run_reference_parity_test(
                    model_type="gpt2",
                    reference_class="GPT2LMHeadModel",
                    config=dict(GPT2_CONFIG, layer_norm_epsilon=1e-6),
                    backbone_cls=GPT2Backbone,
                    known_failures={"revealing": ""},
                )
        run_checks.assert_not_called()

    @parameterized.named_parameters(
        ("empty_list", []),
        ("nonempty_list", ["revealing"]),
        ("bool_false", False),
    )
    def test_malformed_known_failures_fail_before_running(self, bad_value):
        with mock.patch.object(reference_parity, "run_checks") as run_checks:
            with self.assertRaisesRegex(AssertionError, "must be a mapping"):
                self.run_reference_parity_test(
                    model_type="gpt2",
                    reference_class="GPT2LMHeadModel",
                    config=GPT2_CONFIG,
                    backbone_cls=GPT2Backbone,
                    known_failures=bad_value,
                )
        run_checks.assert_not_called()

    def test_check_audit(self):
        stored = [
            ("model.safetensors", key)
            for key in ("a.weight", "b.weight", "head.weight")
        ]
        audit = mock.Mock(
            reads={("model.safetensors", "a.weight")},
            failed_reads=[("model.safetensors", "a.gamma")],
            converter="convert_x",
        )
        weights = [
            mock.Mock(path=path, shape=(2,))
            for path in ("a/kernel", "b/kernel", "rope/inv_freq")
        ]
        census = {
            "never_assigned": weights[1:],
            "outside_phases": [],
            "nan_left": [],
        }
        problems = reference_parity.check_audit(
            audit,
            census,
            stored,
            weights,
            {"head.*": "A head."},
            {"rope/*": "Computed."},
        )
        # A failed read, such as a probe for another name, is no problem.
        self.assertEqual(
            problems,
            [
                "unread: 1 of 3 stored tensors were never read by "
                "`convert_x`:\n    b.weight\n  Port them, or list them in "
                "`ignored_reference_tensors` with the reason.",
                "unassigned: 1 of 3 Keras weights were never assigned by the "
                "converter:\n    b/kernel (2,)\n  Port them. A weight that "
                "the model computes from its config instead of loading goes "
                "in `derived_weights`, with the reason.",
            ],
        )

    def test_describe_weights(self):
        weights = [
            mock.Mock(path="rotary_emb/inv_freq", shape=(6,)),
            mock.Mock(path="dense/kernel", shape=(4, 4)),
            mock.Mock(path="rotary_emb/inv_freq", shape=(6,)),
        ]
        # A repeated path gets the index of the weight.
        self.assertEqual(
            reference_parity.describe_weights(weights[1:], weights),
            ["dense/kernel (4, 4)", "rotary_emb/inv_freq (6,) (weights[2])"],
        )

    def test_describe_load_failure(self):
        note = "NaN in the message is the audit's placeholder"
        for message, has_note in (
            ("Got nan in the weights", True),
            ("NaN values", True),
            ("Down for maintenance", False),
        ):
            description = reference_parity.describe_load_failure(
                "Backbone.from_preset", ValueError(message)
            )
            self.assertEqual(note in description, has_note, message)

        def convert_weights():
            raise KeyError("h.0.attn.c_attn.weight")

        class BrokenTask:
            @staticmethod
            def from_preset(directory, preprocessor):
                convert_weights()

        def load():
            reference_parity.load_model("dir", BrokenTask)

        try:
            load()
        except KeyError as e:
            description = reference_parity.describe_load_failure(
                "BrokenTask.from_preset", e
            )
        # The frame that raised is named, with its file and line.
        self.assertIn("raised KeyError: 'h.0.attn.c_attn.weight'", description)
        self.assertIn(f'File "{__file__}", line', description)
        self.assertIn(
            'in convert_weights\n    raise KeyError("h.0', description
        )
        # Keeps the last three frames outside reference_parity.py.
        self.assertIn("in load\n", description)
        self.assertIn("in from_preset", description)
        self.assertIn("in convert_weights", description)
        self.assertNotIn("in test_describe_load_failure", description)
        self.assertNotIn(f'File "{reference_parity.__file__}"', description)

    @parameterized.named_parameters(
        ("explicit_cause", "cause", "Caused by: KeyError: 'root'"),
        (
            "implicit_context",
            "context",
            "During handling of: KeyError: 'root'",
        ),
        ("suppressed_context", "suppressed", None),
    )
    def test_describe_load_failure_exception_chain(self, mode, expected):
        try:
            try:
                raise KeyError("root")
            except KeyError as root:
                if mode == "cause":
                    raise RuntimeError("wrapper") from root
                if mode == "context":
                    raise RuntimeError("wrapper")
                raise RuntimeError("wrapper") from None
        except RuntimeError as e:
            description = reference_parity.describe_load_failure(
                "Backbone.from_preset", e
            )
        self.assertIn("raised RuntimeError: wrapper", description)
        if expected is None:
            self.assertNotIn("root", description)
        else:
            self.assertIn(expected, description)

    def test_misplaced_position_embeddings(self):
        import torch

        real_convert = convert_gpt2.convert_weights

        def roll_positions(backbone, loader, transformers_config):
            real_convert(backbone, loader, transformers_config)
            positions = backbone.position_embedding.position_embeddings
            original = np.array(keras.ops.convert_to_numpy(positions.value))
            positions.assign(np.roll(original, 1, axis=0))

        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        with mock.patch.object(convert_gpt2, "convert_weights", roll_positions):
            with self.assertRaisesRegex(
                AssertionError,
                r"revealing: per-position error above 1e-04: hidden",
            ):
                self.run_reference_parity_test(
                    model_type="gpt2",
                    reference_class="GPT2LMHeadModel",
                    config=GPT2_CONFIG,
                    backbone_cls=GPT2Backbone,
                    task_cls=GPT2CausalLM,
                )
        self.assertEqual(random.getstate(), py_state)
        self.assertEqual(np.random.get_state()[0], np_state[0])
        self.assertAllEqual(np.random.get_state()[1], np_state[1])
        self.assertEqual(np.random.get_state()[2:], np_state[2:])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))

    def test_check_uninstrumented_names_suspects(self):
        error = RuntimeError("A weight has no value.")
        with mock.patch.object(
            reference_parity, "load_model", side_effect=error
        ):
            problems = reference_parity.check_uninstrumented(
                "unused",
                None,
                outputs={},
                inputs={},
                suspects=["inv_freq (6,)"],
            )
        self.assertLen(problems, 1)
        self.assertIn("RuntimeError: A weight has no value.", problems[0])
        self.assertIn("so look at them first:\n    inv_freq (6,)", problems[0])

    def test_load_audit_restores_patches(self):
        def patched():
            return (
                safetensor_utils.safetensors,
                preset_loader.TransformersPresetLoader.__init__,
            )

        originals = patched()
        assign = Variable.assign
        with self.assertRaises(ValueError):
            with reference_parity.LoadAudit():
                for value, original in zip(patched(), originals):
                    self.assertIsNot(value, original)
                raise ValueError()
        self.assertEqual(patched(), originals)
        self.assertIs(Variable.assign, assign)
        # A patch that fails, as after a rename in keras-hub, undoes those
        # made before it.
        with mock.patch.object(preset_loader, "TransformersPresetLoader", None):
            with self.assertRaises(AttributeError):
                with reference_parity.LoadAudit():
                    pass
        self.assertEqual(patched(), originals)

    def test_errors_of_the_load_and_of_the_audit(self):
        arguments = {
            "model_type": "gpt2",
            "reference_class": "GPT2LMHeadModel",
            "config": GPT2_CONFIG,
            "backbone_cls": GPT2Backbone,
            "task_cls": GPT2CausalLM,
        }

        def convert_weights(backbone, loader, transformers_config):
            raise KeyError("h.0.attn.c_attn.weight")

        # What the converter raises is a failed load, shown with its frame.
        with mock.patch.object(
            convert_gpt2, "convert_weights", convert_weights
        ):
            with self.assertRaisesRegex(
                AssertionError,
                r"load: `GPT2CausalLM.from_preset` raised KeyError: "
                r"'h.0.attn.c_attn.weight'\n(.*\n)*.*in convert_weights",
            ):
                self.run_reference_parity_test(**arguments)

        # A bug in the audit is not; it fails with its own traceback, also
        # when it raises inside `from_preset`.
        def snapshot(audit, weights):
            raise RuntimeError("bug in LoadAudit._snapshot")

        with mock.patch.object(
            reference_parity.LoadAudit, "_snapshot", snapshot
        ):
            try:
                self.run_reference_parity_test(**arguments)
            except RuntimeError as e:
                frames = traceback.extract_tb(e.__traceback__)
            else:
                self.fail("The bug in the audit was not raised.")
        # The traceback goes down to the frame that raised.
        self.assertEqual(frames[-1].name, "snapshot")
        for method in ("phase", "finish"):
            error = RuntimeError(f"bug in LoadAudit.{method}")
            with mock.patch.object(
                reference_parity.LoadAudit, method, side_effect=error
            ):
                with self.assertRaisesRegex(RuntimeError, "bug in LoadAudit"):
                    self.run_reference_parity_test(**arguments)

    def test_epsilon_check_sees_an_ignored_epsilon(self):
        for module in ("torch", "transformers", "safetensors"):
            pytest.importorskip(module)
        convert_backbone_config = convert_qwen.convert_backbone_config

        def ignore_epsilon(transformers_config):
            config = convert_backbone_config(transformers_config)
            config.pop("layer_norm_epsilon", None)
            return config

        # QwenBackbone and transformers both default to 1e-6, so only the
        # epsilon check sees that the converter ignores `rms_norm_eps`.
        with mock.patch.object(
            convert_qwen, "convert_backbone_config", ignore_epsilon
        ):
            with self.assertRaises(AssertionError) as context:
                self.run_reference_parity_test(
                    model_type="qwen2",
                    reference_class="Qwen2ForCausalLM",
                    config={
                        "vocab_size": 211,
                        "hidden_size": 72,
                        "intermediate_size": 100,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 6,
                        "num_key_value_heads": 2,
                        "max_position_embeddings": 64,
                    },
                    backbone_cls=QwenBackbone,
                )
        message = str(context.exception)
        self.assertIn("\nepsilon: per-position error above 1e-04", message)
        self.assertIn(
            "with `rms_norm_eps` of the reference config set to 3e-04, then "
            "to 3e-03",
            message,
        )
        # "Measured" lists every load, failed or not, with the epsilon set.
        measured = message[message.index("\nMeasured:") :]
        self.assertIn("\n  revealing: hidden ", measured)
        self.assertIn("\n  low_variance: hidden ", measured)
        self.assertIn("\n  epsilon (rms_norm_eps set to 3e-04): ", measured)
        self.assertIn("\n  epsilon (rms_norm_eps set to 3e-03): ", measured)

    def test_epsilon_check_sees_a_hard_coded_epsilon(self):
        for module in ("torch", "transformers", "safetensors"):
            pytest.importorskip(module)
        build = MixtralTransformerDecoder.build

        def hard_code_epsilon(decoder, decoder_sequence_shape):
            build(decoder, decoder_sequence_shape)
            decoder._feedforward_layernorm.epsilon = 1e-5

        # Only the norm in front of the mixture of experts ignores the
        # epsilon of the config, and keeps Mixtral's 1e-5 default. The small
        # weights make the output of that block second order, so the epsilon
        # check measures only about 7e-4. That is the defect, not noise: it
        # measures 7.05e-4 on all three backends, about 600 times the 1.1e-6
        # that the same config measures without the defect.
        with mock.patch.object(
            MixtralTransformerDecoder, "build", hard_code_epsilon
        ):
            with self.assertRaisesRegex(
                AssertionError, "\nepsilon: per-position error above 1e-04"
            ):
                self.run_reference_parity_test(
                    model_type="mixtral",
                    reference_class="MixtralForCausalLM",
                    config={
                        "vocab_size": 211,
                        "hidden_size": 72,
                        "intermediate_size": 100,
                        "num_hidden_layers": 3,
                        "num_attention_heads": 6,
                        "num_key_value_heads": 2,
                        "max_position_embeddings": 64,
                        "sliding_window": 8,
                        "num_local_experts": 4,
                        "num_experts_per_tok": 3,
                    },
                    backbone_cls=MixtralBackbone,
                    task_cls=MixtralCausalLM,
                )

    def test_epsilon_check_sees_an_epsilon_hard_coded_in_the_layers(self):
        for module in ("torch", "transformers", "safetensors"):
            pytest.importorskip(module)
        init = ModernBertEncoderLayer.__init__

        def hard_code_epsilon(layer, *args, **kwargs):
            init(layer, *args, **dict(kwargs, layer_norm_epsilon=1e-5))

        # Every encoder layer keeps ModernBERT's 1e-5 default; the embedding
        # and final norms get the epsilon of the config. With full-size
        # weights in the embedding norm, the activations are large next to
        # a small epsilon: at 3e-4 alone, the check measured only 6.6e-5.
        with mock.patch.object(
            ModernBertEncoderLayer, "__init__", hard_code_epsilon
        ):
            with self.assertRaisesRegex(
                AssertionError, "\nepsilon: per-position error above 1e-04"
            ):
                self.run_reference_parity_test(
                    model_type="modernbert",
                    reference_class="ModernBertModel",
                    config=MODERN_BERT_CONFIG,
                    backbone_cls=ModernBertBackbone,
                )

    def test_epsilon_check_sees_an_epsilon_hard_coded_in_one_norm(self):
        for module in ("torch", "transformers", "safetensors"):
            pytest.importorskip(module)
        init = ModernBertEncoderLayer.__init__

        def hard_code_mlp_norm_epsilon(layer, *args, **kwargs):
            init(layer, *args, **kwargs)
            layer.mlp_norm.epsilon = 1e-5

        # The weakest catch seen: only the norm in front of each MLP keeps
        # 1e-5. Its output feeds the MLP, which the low_variance weights make
        # second order, so the check measures 2.5e-4 at 3e-3 and under 5e-6
        # at 3e-4. This keeps a change to EPSILONS from losing it silently.
        with mock.patch.object(
            ModernBertEncoderLayer, "__init__", hard_code_mlp_norm_epsilon
        ):
            with self.assertRaisesRegex(
                AssertionError, "\nepsilon: per-position error above 1e-04"
            ):
                self.run_reference_parity_test(
                    model_type="modernbert",
                    reference_class="ModernBertModel",
                    config=MODERN_BERT_CONFIG,
                    backbone_cls=ModernBertBackbone,
                )

    @parameterized.named_parameters(
        (
            "model_type_mismatch",
            "bert",
            GPT2Backbone,
            None,
            "`GPT2Model` saves model_type `gpt2`, not `bert`.",
        ),
        (
            "wrong_backbone_class",
            "gpt2",
            QwenBackbone,
            None,
            "returned GPT2Backbone, expected QwenBackbone.",
        ),
        (
            "missing_logits",
            "gpt2",
            GPT2Backbone,
            GPT2CausalLM,
            "`GPT2Model` has no logits to compare with `GPT2CausalLM`; "
            "save a class with a head.",
        ),
    )
    def test_run_reference_parity_test_argument_errors(
        self, model_type, backbone_cls, task_cls, expected
    ):
        with self.assertRaises(AssertionError) as caught:
            self.run_reference_parity_test(
                model_type=model_type,
                reference_class="GPT2Model",
                config=GPT2_CONFIG,
                backbone_cls=backbone_cls,
                task_cls=task_cls,
            )
        message = str(caught.exception)
        self.assertStartsWith(message, "Reference parity of model_type `")
        self.assertIn(expected, message)
        self.assertNotIn("missing from reference", message)
        self.assertNotIn("swapped", message)
        self.assertNotIn("Measured:", message)
