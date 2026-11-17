"""Reference parity checks for transformers checkpoint converters.

The machinery behind `TestCase.run_reference_parity_test`. A tiny
transformers model is built from a small config, every saved tensor is
redrawn from a keyed random generator, and the checkpoint is loaded through
keras-hub's converter under a load audit that records which stored tensors
were read and which Keras weights were assigned. Both models then run on the
same inputs and their outputs are compared position by position.

torch, transformers and safetensors are imported inside functions, so that
importing this module needs none of them.
"""

import collections.abc
import contextlib
import fnmatch
import functools
import hashlib
import math
import os
import random
import re
import sys
import tempfile
import traceback

import keras
import numpy as np
from keras.src.backend.common.variables import Variable

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.utils.transformers import preset_loader as hf_preset_loader
from keras_hub.src.utils.transformers import safetensor_utils

# Largest per-position error of a correct port, relative to the scale of the
# output (see `per_position_error`). Over the 18 families on three backends,
# on macOS CPUs, the float32 noise of correct ports measured at most 1.1e-5
# under revealing (Mixtral on TensorFlow), 3.0e-6 under low_variance (Gemma)
# and 1.5e-6 under epsilon (SmolLM3). Against a float64 reference, the
# rounding errors of the two sides add up to at most 1.7e-5 under revealing
# (Mixtral), so kernels that round as much keep a margin of 6 times. Qwen3
# and XLM-RoBERTa measure 1.5e-5 and 1.1e-5 under revealing, but not from
# noise: that is what their known epsilon defects leave, the same on every
# backend, and it drops to 2.3e-6 and 1.6e-6 once the defect is fixed.
PARITY_THRESHOLD = 1e-4
# The negative control must move every output by more than this.
NEGATIVE_CONTROL_MIN_ERROR = 1e-2
# "low_variance" scales every draw except those of normalization layers by
# 0.01, which makes a wrong normalization epsilon visible.
INITIALIZATIONS = ("revealing", "low_variance")
# The parity checks: one per initialization, and "epsilon", which takes the
# low_variance draws with every normalization epsilon field of the reference
# config set to each value of EPSILONS in turn, and judges the larger error.
# The low_variance check misses a converter that ignores an epsilon field
# when the transformers default equals the keras-hub default; the epsilon
# check does not.
CHECKS = INITIALIZATIONS + ("epsilon",)
# Set by the helper, never by a test. The epsilon check uses each in turn, as
# no single value sees every wrong epsilon. Each is at least 30 times every
# common default (1e-5, 1e-6, 1e-12). Measured over the 18 families on three
# backends, an epsilon that the converter ignores moves the outputs by 3.2
# (ALBERT) to 230, and a mapped one by at most 1.5e-6 (SmolLM3). The weak
# cases are wrong epsilons in a single kind of norm, seeded:
# - only in Qwen3's query and key norms: 1.1e-2 at 3e-4 but 4.2e-4 at 3e-3;
# - only in ModernBERT's encoder layers: 6.6e-5 at 3e-4 but 6.2e-3 at 3e-3;
# - only in the norm in front of a decoder's feed-forward block: 6.8e-4
#   (Mixtral) to 5.2e-3 at either value;
# - only in ModernBERT's MLP norms, the weakest catch seen: 1.7e-4 to 2.5e-4
#   at 3e-3, under 5e-6 at 3e-4.
# (3e-4, 1e-2) would catch that last case by 3.7 times instead of 1.7, and
# correct ports would measure 1.9e-6; switching means re-measuring every
# epsilon known failure, so revisit it with the threshold after the first
# CI run on Linux.
EPSILONS = (3e-4, 3e-3)
# Where to look first when the outputs differ under a check.
FAILURE_HINTS = {
    "revealing": (
        "Weights drawn at full scale: look for a swapped, transposed or "
        "mis-split tensor, layers in the wrong order, or a computation that "
        "differs from transformers (an activation, an attention scale, mask "
        "or window, a position encoding)."
    ),
    "low_variance": (
        "Small weights, except in normalization layers: look for a "
        "normalization epsilon."
    ),
    "epsilon": (
        "The low_variance weights, with {fields} of the reference config set "
        "to {epsilons}: look at how the converter maps {fields} to the "
        "backbone, and for an epsilon hard-coded in the backbone or its "
        "layers."
    ),
}
# The hint of a low_variance failure when revealing fails too.
BOTH_FAIL_HINT = (
    "Revealing fails too: one bug usually fails both, so start there. If "
    "the low_variance error is far larger, suspect a normalization epsilon."
)
# The hint of an epsilon failure when another check fails too.
EPSILON_ALSO_HINT = (
    "Another check fails too: one bug usually fails all of them, so start "
    "there. If the epsilon error is far larger, look at how the converter "
    "maps {fields}, and for a hard-coded epsilon."
)
# Length of the four input rows, long enough for every padding pattern.
SEQUENCE_LENGTH = 17
# Input ids are drawn from [MIN_TOKEN_ID, vocab_size), so that no special
# token id set in a config appears in the inputs.
MIN_TOKEN_ID = 5
# Seeds the weight draws, the inputs and the Keras initializers.
SEED = 0
# Keeps a parity test cheap enough to run on every pull request.
MAX_REFERENCE_PARAMETERS = 5_000_000
# A second load without the audit must reproduce the audited outputs.
UNINSTRUMENTED_TOLERANCE = 1e-6
# The `max_error` of a known failure may be at most this many times what it
# measures, so that it stays close to the known error. A known failure still
# hides every defect smaller than itself: give a code path that fails its own
# test method, and keep it out of the main test.
MAX_ERROR_SLACK = 10

# Reference config fields a parity test may set, by kind. Any other field (an
# activation, a dropout, a bias switch, a rotary base) needs a maintainer to
# classify it first, because changing it can hide a bug. Epsilon fields are
# set by the helper only, in the epsilon check.
CONFIG_FIELDS = {
    "vocab_size": "vocabulary",
    "hidden_size": "width",
    "n_embd": "width",
    "dim": "width",
    "embedding_size": "width",
    "num_hidden_layers": "layers",
    "n_layer": "layers",
    "n_layers": "layers",
    "num_attention_heads": "heads",
    "n_head": "heads",
    "n_heads": "heads",
    "num_key_value_heads": "heads",
    "max_position_embeddings": "positions",
    "n_positions": "positions",
    "intermediate_size": "size",
    "hidden_dim": "size",
    "head_dim": "size",
    "moe_intermediate_size": "size",
    "shared_expert_intermediate_size": "size",
    "type_vocab_size": "token_types",
    "pad_token_id": "token_id",
    "bos_token_id": "token_id",
    "eos_token_id": "token_id",
    "cls_token_id": "token_id",
    "sep_token_id": "token_id",
    "query_pre_attn_scalar": "structural",
    "sliding_window": "window",
    "local_attention": "window",
    "global_attn_every_n_layers": "structural",
    "num_local_experts": "structural",
    "num_experts": "structural",
    "num_experts_per_tok": "structural",
    "decoder_sparse_step": "structural",
    "num_hidden_groups": "structural",
    "inner_group_num": "structural",
}
# Inclusive bounds by kind of field; `None` means no bound. Six layers fit one
# period of the longest layer pattern: Gemma 3's five sliding window layers
# and one global layer. A size below 4, such as a head size of 1, hides
# transposed and mis-split tensors. An attention window longer than the
# inputs would leave the windowed attention untested.
CONFIG_BOUNDS = {
    "vocabulary": (32, 512),
    "width": (16, 96),
    "layers": (2, 6),
    "heads": (2, None),
    "positions": (SEQUENCE_LENGTH, 128),
    "size": (4, None),
    "token_id": (0, MIN_TOKEN_ID - 1),
    "window": (2, SEQUENCE_LENGTH - 1),
}
# Kinds of field that may keep the reference config default. A shape or
# structural field must differ from it, so that the test shows that the
# converter reads it.
DEFAULT_KINDS = ("token_id", "window")
# Shape and structural fields that may keep their default value, with the
# reason.
DEFAULT_FIELDS = {
    "type_vocab_size": (
        "convert_bert does not map it to `num_segments`, so BERT checkpoints "
        "load only with the default of 2 token types."
    ),
    "decoder_sparse_step": (
        "convert_qwen_moe ports the weights of a dense layer to "
        "`decoder_layer`, not to `decoder_layer.mlp`, so a checkpoint with "
        "a dense layer does not load."
    ),
}

STATUS_TEXT = {
    "shape": "shapes differ",
    "nonfinite_keras": "NaN or inf in the Keras output",
    "nonfinite_reference": "NaN or inf in the reference output",
    "missing_keras": "missing from Keras output",
    "missing_reference": "missing from reference output",
}


def format_epsilons():
    """Formats `EPSILONS`, e.g. as `"3e-04, then to 3e-03"`."""
    return ", then to ".join(f"{epsilon:.0e}" for epsilon in EPSILONS)


def out_of_bounds(field, value):
    """Returns why `value` is out of bounds for `field`, or `None`."""
    kind = CONFIG_FIELDS[field]
    low, high = CONFIG_BOUNDS.get(kind, (None, None))
    if (low is None or value >= low) and (high is None or value <= high):
        return None
    bounds = f"at least {low}" if high is None else f"{low} to {high}"
    if kind == "token_id":
        bounds += f", as the inputs use ids from {MIN_TOKEN_ID} up"
    return (
        f"`{field}={value}` is out of bounds: a {kind.replace('_', ' ')} "
        f"field must be {bounds}."
    )


def check_config(reference_class, config):
    """Returns a list of problems with the reference config of a test.

    The rules apply to the fields given and then to the values that the
    reference uses, which its config class may derive from them (such as
    `head_dim` and `num_key_value_heads`). Epsilon fields belong to the
    epsilon check, and their defaults must be far from every value of
    `EPSILONS`.
    """
    import transformers

    model_class = getattr(transformers, reference_class, None)
    if model_class is None:
        return [f"`{reference_class}` is not a transformers class."]
    config_class = model_class.config_class
    defaults = config_class()
    epsilons = epsilon_fields(defaults)
    problems = []
    for path, (owner, name) in epsilons.items():
        default = getattr(owner, name)
        for epsilon in EPSILONS:
            if epsilon / 10 < default < epsilon * 10:
                # The check would barely see the field ignored.
                problems.append(
                    f"`{path}` defaults to {default:g}, within a factor of 10 "
                    f"of {epsilon:.0e}, a value of the epsilon check; ask a "
                    "maintainer to choose other EPSILONS."
                )
    for field, value in config.items():
        if field in epsilons:
            problems.append(
                f"`{field}` is set by the helper: the epsilon check sets "
                "every normalization epsilon field to "
                f"{format_epsilons()}. Remove it from `config`."
            )
            continue
        kind = CONFIG_FIELDS.get(field)
        if kind is None:
            problems.append(
                f"`{field}` is not a field a parity test may set; ask a "
                f"maintainer to classify `{field}`."
            )
            continue
        if not isinstance(value, int) or isinstance(value, bool):
            problems.append(f"`{field}` must be an integer, got {value!r}.")
            continue
        problem = out_of_bounds(field, value)
        if problem:
            problems.append(problem)
        if (
            kind not in DEFAULT_KINDS
            and field not in DEFAULT_FIELDS
            and getattr(defaults, field, None) == value
        ):
            problems.append(
                f"`{field}={value}` equals the {config_class.__name__} "
                "default; use another value so that the test shows the "
                f"converter reads `{field}`."
            )
    if problems:
        return problems

    reference = config_class(**config)
    for field in CONFIG_FIELDS:
        value = getattr(reference, field, None)
        if field in config or value == getattr(defaults, field, None):
            continue
        problem = isinstance(value, int) and out_of_bounds(field, value)
        if problem:
            problems.append(
                f"{problem} {config_class.__name__} derives it from the "
                "fields that the test sets."
            )
    heads = getattr(reference, "num_attention_heads", None)
    if not isinstance(heads, int):
        return problems
    # With one key/value head, or one per query head, grouping them wrongly
    # changes nothing.
    kv_heads = getattr(reference, "num_key_value_heads", None)
    if isinstance(kv_heads, int) and not 1 < kv_heads < heads:
        problems.append(
            f"`num_key_value_heads` is {kv_heads}; set it to more than 1 and "
            f"less than `num_attention_heads` ({heads}), so that the test "
            "runs grouped-query attention."
        )
    # A converter that computes the head size from the width would pass too.
    width = getattr(reference, "hidden_size", 0)
    if "head_dim" in config and config["head_dim"] == width // heads:
        problems.append(
            f"`head_dim={config['head_dim']}` equals `hidden_size // "
            "num_attention_heads`; use another value so that the test shows "
            "the converter reads `head_dim`."
        )
    return problems


def check_reasons(argument, entries):
    """Returns a list of problems with a `{pattern: reason}` test argument."""
    return [
        f"`{argument}`: `{key}` needs a non-empty reason."
        for key, reason in entries.items()
        if not isinstance(reason, str) or not reason.strip()
    ]


def check_known_failures(known_failures):
    """Returns a list of problems with the `known_failures` of a test."""
    if not isinstance(known_failures, collections.abc.Mapping):
        return [
            "`known_failures` must be a mapping from check name to "
            "`(reason, max_error)`."
        ]
    problems = []
    for check, value in known_failures.items():
        if check not in CHECKS:
            problems.append(
                f"`known_failures`: `{check}` is not a parity check "
                f"({', '.join(CHECKS)}). A stored tensor the converter does "
                "not read goes in `ignored_reference_tensors`, and a weight "
                "that the model computes from its config instead of loading "
                "goes in `derived_weights`, each with the reason; a model "
                "that does not load goes in NOT_YET_COVERED of "
                "reference_parity_coverage_test.py."
            )
        elif not (
            isinstance(value, tuple)
            and len(value) == 2
            and isinstance(value[0], str)
            and value[0].strip()
            and isinstance(value[1], (int, float))
            and not isinstance(value[1], bool)
            and PARITY_THRESHOLD < value[1] <= sys.float_info.max
        ):
            problems.append(
                f"`known_failures`: `{check}` needs a tuple `(reason, "
                "max_error)`: a non-empty reason and a finite upper "
                f"bound above {PARITY_THRESHOLD:.0e}."
            )
    return problems


def matching(names, patterns):
    """Returns the names that match any of the fnmatch `patterns`."""
    return [
        name
        for name in names
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
    ]


def check_patterns(argument, patterns, names, excusable, nouns):
    """Returns a list of problems with the fnmatch patterns of an argument.

    Each pattern must match at least one name of `excusable` and no other
    name of `names`. `nouns` is, e.g., `("unread tensor", "read")`.
    """
    excusable = set(excusable)
    problems = []
    for pattern in patterns:
        matched = matching(names, [pattern])
        used = [name for name in matched if name not in excusable]
        if len(used) == len(matched):
            problems.append(
                f"`{argument}`: `{pattern}` matches no {nouns[0]}; remove it."
            )
        elif used:
            problems.append(
                f"`{argument}`: `{pattern}` also matches `{used[0]}`, which "
                f"the converter {nouns[1]}; make it specific."
            )
    return problems


def apply_known_failures(comparisons, known_failures, fields=()):
    """Judges the parity checks against the known failures of a test.

    `comparisons` maps each check that ran to the comparison of its
    outputs, and `known_failures` maps one to `(reason, max_error)`. A
    known failure is excused only while its largest error is strictly
    above `PARITY_THRESHOLD` and in the inclusive range
    `[max_error / MAX_ERROR_SLACK, max_error]`. This catches a new
    defect larger than the known one, but a smaller defect may be
    masked by the accepted aggregate error. `fields` are the paths
    of the normalization epsilon fields of the reference config, which the
    epsilon check sets; without them, it does not run. That check is judged
    on its largest error over all values of `EPSILONS`.

    Returns:
        A tuple `(failures, expected)` of lists of strings: the failures
        that are not excused, including known failures that are gone or
        whose check cannot run, and the excused known failures.
    """
    names = ", ".join(f"`{field}`" for field in fields)
    failures, expected, failed = [], [], []
    if "epsilon" in known_failures and comparisons and not fields:
        failures.append(
            "known failure `epsilon` is for a check that does not run, as the "
            "reference config has no normalization epsilon field; remove it"
        )
    for check in CHECKS:
        if check not in comparisons:
            continue
        comparison = comparisons[check]
        error = largest_error(comparison)
        hint = FAILURE_HINTS[check]
        if check == "low_variance" and "revealing" in failed:
            hint = BOTH_FAIL_HINT
        elif check == "epsilon" and failed:
            hint = EPSILON_ALSO_HINT
        if check == "epsilon":
            hint = hint.format(fields=names, epsilons=format_epsilons())
        elif check == "low_variance" and fields:
            hint += f" Epsilon fields of the reference config: {names}."
        if check not in known_failures:
            if error > PARITY_THRESHOLD:
                failure = format_parity_failure(comparison)
                failed.append(check)
                failures.append(f"{check}: {failure}\n  {hint}")
            continue
        reason, max_error = known_failures[check]
        if error <= PARITY_THRESHOLD:
            failures.append(
                f"known failure `{check}` no longer happens; remove it from "
                f"known_failures (reason was: {reason})"
            )
            continue
        failure = format_parity_failure(comparison)
        if not math.isfinite(error):
            failed.append(check)
            failures.append(
                f"{check}: {failure}\n  Invalid comparison cannot be excused "
                f"as a known failure (reason was: {reason})\n  {hint}"
            )
        elif error > max_error:
            failed.append(check)
            failures.append(
                f"{check}: {failure}\n  This is above the max_error "
                f"{max_error:g} of its known failure: a new defect, or the "
                f"known one grew (reason was: {reason})\n  {hint}"
            )
        elif error < max_error / MAX_ERROR_SLACK:
            failures.append(
                f"known failure `{check}` shrank to {error:.2e}, less than "
                f"1/{MAX_ERROR_SLACK} of its max_error {max_error:g}: if a "
                "fix landed, the remaining error is another defect; update "
                "the reason and max_error to it, or remove the entry (reason "
                f"was: {reason})"
            )
        else:
            label = check
            if check == "epsilon":
                label += f" ({', '.join(fields)} set to {format_epsilons()})"
            expected.append(
                f"{label}: {reason}\n  measured: {failure} (max_error "
                f"{max_error:g})"
            )
    return failures, expected


def unit_draw(seed, key, shape):
    """Draws zero-mean, unit-variance noise keyed by `seed` and `key`.

    The generator is seeded from the SHA-256 of the key, and each value is
    the sum of four raw 53-bit integers, centred and scaled, so the draw is
    the same on every platform and numpy version.
    """
    digest = hashlib.sha256(f"{int(seed)}\x00{key}".encode("utf-8")).digest()
    generator = np.random.PCG64(int.from_bytes(digest[:16], "little"))
    size = int(np.prod(shape))
    raw = generator.random_raw(4 * size).reshape(4, size)
    raw >>= np.uint64(11)
    total = raw.sum(axis=0, dtype=np.uint64)
    draw = (total.astype("float64") * 2.0**-53 - 2.0) * np.sqrt(3.0)
    return draw.reshape(shape)


def read_safetensors(path):
    """Returns `(tensors, metadata)` of a safetensors file."""
    from safetensors import safe_open

    with safe_open(path, framework="np") as file:
        tensors = {key: file.get_tensor(key) for key in file.keys()}
        return tensors, file.metadata()


def marker_roles(model, directory):
    """Finds where each saved tensor comes from, with one marker save.

    `model` must be disposable: every float parameter and persistent buffer is
    overwritten in place with its own integer code, the model is saved to
    `directory`, and the codes are read back. Tied tensors share a storage and
    so a code. Returns a dict from saved key to
    `(kind, module_class_name, attribute)`, with kind
    `"parameter"` or `"buffer"`, or to `None` for an empty or integer tensor.
    """
    import torch

    state_keys = set(model.state_dict())
    sources, seen = {}, set()
    with torch.no_grad():
        for module_name, module in model.named_modules():
            prefix = f"{module_name}." if module_name else ""
            tensors = [
                ("parameter", name, tensor)
                for name, tensor in module.named_parameters(recurse=False)
            ] + [
                ("buffer", name, tensor)
                for name, tensor in module.named_buffers(recurse=False)
                if prefix + name in state_keys
            ]
            for kind, name, tensor in tensors:
                if (
                    not tensor.dtype.is_floating_point
                    or tensor.numel() == 0
                    or tensor.data_ptr() in seen
                ):
                    continue
                seen.add(tensor.data_ptr())
                code = len(sources) + 1
                sources[code] = (kind, type(module).__name__, name)
                tensor.fill_(code)
        model.save_pretrained(directory)
    marked, _ = read_safetensors(os.path.join(directory, "model.safetensors"))
    roles = {}
    for key, value in marked.items():
        if value.size == 0 or not np.issubdtype(value.dtype, np.floating):
            roles[key] = None
            continue
        first = value.flat[0]
        code = float(first)
        if not np.all(value == first) or code not in sources:
            raise ValueError(
                f"Cannot tell which module the saved tensor `{key}` comes from."
            )
        roles[key] = sources[int(code)]
    return roles


def redraw(path, roles, initialization):
    """Rewrites a safetensors file with keyed random values.

    Matrices get `min(0.6, 1.2 / sqrt(min(shape[0], shape[-1])))` times a
    unit draw. Vectors get their constructed value (if constant, else 0) plus
    0.25 times a unit draw. Under `"low_variance"` every draw is also scaled
    by 0.01, except for the parameters of normalization layers. Running
    statistics are redrawn; other buffers are kept. The metadata, which
    holds the aliases of tied weights, is kept.
    """
    from safetensors.numpy import save_file

    tensors, metadata = read_safetensors(path)
    for key in sorted(tensors):
        value, role = tensors[key], roles[key]
        if role is None:
            continue
        kind, module_class, name = role
        if kind == "buffer":
            if name == "running_var":
                noise = unit_draw(SEED, key, value.shape) / np.sqrt(12.0)
                new_value = 0.5 + np.clip(noise + 0.5, 0.0, 1.0)
            elif name == "running_mean":
                new_value = 0.25 * unit_draw(SEED, key, value.shape)
            else:
                continue
        else:
            scale = 1.0
            if initialization == "low_variance":
                scale = 1.0 if "norm" in module_class.lower() else 0.01
            noise = scale * unit_draw(SEED, key, value.shape)
            if value.ndim >= 2:
                std = 1.2 / np.sqrt(min(value.shape[0], value.shape[-1]))
                new_value = min(0.6, std) * noise
            else:
                flat = value.ravel()
                constant = bool(np.all(flat == flat[0]))
                new_value = (float(flat[0]) if constant else 0.0) + 0.25 * noise
        tensors[key] = np.asarray(new_value).astype(value.dtype)
    save_file(tensors, path, metadata=metadata)


def epsilon_fields(config):
    """Finds the normalization epsilon fields of a transformers config.

    These are the float fields whose name contains "eps", in the config and
    in its sub-configs.

    Returns:
        A dict from the path of each field, such as `"rms_norm_eps"` or
        `"text_config.layer_norm_eps"`, to `(owner, name)`: the config or
        sub-config that holds the field, and its name there.
    """
    import transformers

    fields = {}
    for name, value in sorted(vars(config).items()):
        if isinstance(value, transformers.PretrainedConfig):
            for path, field in epsilon_fields(value).items():
                fields[f"{name}.{path}"] = field
        elif isinstance(value, float) and "eps" in name.lower():
            fields[name] = (config, name)
    return fields


@contextlib.contextmanager
def _seeded_python_random(seed):
    """Seeds Python's `random` module locally and restores its state."""
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def build_reference(
    reference_class, config, directory, initialization, epsilon=None
):
    """Saves a tiny reference model to `directory`; returns it reloaded.

    The model is built from `config`, with every normalization epsilon
    field set to `epsilon` if given, and saved with `save_pretrained`. Its
    weights are redrawn for `initialization`, and it is loaded again in
    float32 with the library default attention implementation.
    """
    import torch
    import transformers

    model_class = getattr(transformers, reference_class)
    reference_config = model_class.config_class(**config)
    if epsilon is not None:
        for owner, name in epsilon_fields(reference_config).values():
            setattr(owner, name, epsilon)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = model_class(reference_config).eval()
        num_parameters = sum(p.numel() for p in model.parameters())
        if num_parameters > MAX_REFERENCE_PARAMETERS:
            raise ValueError(
                f"The reference model has {num_parameters:,} parameters, more "
                f"than {MAX_REFERENCE_PARAMETERS:,}. Use a smaller config."
            )
        model.save_pretrained(directory)
        with tempfile.TemporaryDirectory() as scratch:
            roles = marker_roles(model, scratch)
        del model
        path = os.path.join(directory, "model.safetensors")
        redraw(path, roles, initialization)
        model, info = model_class.from_pretrained(
            directory,
            dtype=torch.float32,
            local_files_only=True,
            output_loading_info=True,
        )
    for name in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info.get(name):
            raise ValueError(
                f"Reloading the reference gave {name}: {sorted(info[name])}"
            )
    return model.eval()


def stored_tensors(directory):
    """Returns `(file name, key)` for every tensor saved in `directory`."""
    return [
        (name, key)
        for name in sorted(os.listdir(directory))
        if name.endswith(".safetensors")
        for key in read_safetensors(os.path.join(directory, name))[0]
    ]


def text_inputs(vocabulary_size):
    """Returns `(token_ids, padding_mask)`, four rows of `SEQUENCE_LENGTH`.

    Row 0 is all valid, row 1 is right-padded, row 2 is left-padded and row
    3 has a hole and right padding.
    """
    rng = np.random.default_rng(SEED)
    shape = (4, SEQUENCE_LENGTH)
    token_ids = rng.integers(MIN_TOKEN_ID, vocabulary_size, size=shape)
    padding_mask = np.ones(shape, dtype="int32")
    padding_mask[1, 11:] = 0
    padding_mask[2, :6] = 0
    padding_mask[3, 3:6] = 0
    padding_mask[3, 14:] = 0
    return token_ids.astype("int32"), padding_mask


def keras_inputs(backbone, token_ids, padding_mask):
    """Returns the inputs of `backbone`, with segment ids if it takes them.

    Segment ids are 0 in the first half of each row and 1 in the second.
    """
    segment_ids = np.zeros_like(token_ids)
    segment_ids[:, SEQUENCE_LENGTH // 2 :] = 1
    inputs = {
        "token_ids": token_ids,
        "padding_mask": padding_mask,
        "segment_ids": segment_ids,
    }
    return {name: inputs[name] for name in backbone.input if name in inputs}


def reference_outputs(model, inputs, include_logits=False):
    """Runs the reference on Keras-style inputs; returns numpy outputs.

    `hidden` is the last hidden state of the base model, `pooled` its pooled
    output if it has one, and `logits` the output of the head when
    `include_logits` is true and the model has a head.
    """
    import torch

    kwargs = {
        "input_ids": torch.tensor(inputs["token_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(
            inputs["padding_mask"], dtype=torch.long
        ),
    }
    if "segment_ids" in inputs:
        kwargs["token_type_ids"] = torch.tensor(
            inputs["segment_ids"], dtype=torch.long
        )
    outputs = {}
    with torch.no_grad():
        base_outputs = model.base_model(**kwargs)
        outputs["hidden"] = base_outputs.last_hidden_state.numpy()
        if getattr(base_outputs, "pooler_output", None) is not None:
            outputs["pooled"] = base_outputs.pooler_output.numpy()
        if include_logits and model.base_model is not model:
            logits = getattr(model(**kwargs), "logits", None)
            if logits is not None:
                outputs["logits"] = logits.numpy()
    return outputs


def keras_outputs(backbone, task, inputs):
    """Runs the Keras models; returns numpy outputs named as the reference."""
    outputs = {}
    backbone_outputs = backbone(inputs, training=False)
    if isinstance(backbone_outputs, dict):
        outputs["hidden"] = backbone_outputs["sequence_output"]
        if "pooled_output" in backbone_outputs:
            outputs["pooled"] = backbone_outputs["pooled_output"]
    else:
        outputs["hidden"] = backbone_outputs
    if task is not None:
        outputs["logits"] = task(inputs, training=False)
    return {k: keras.ops.convert_to_numpy(v) for k, v in outputs.items()}


def per_position_error(keras_output, reference_output, padding_mask=None):
    """Compares two outputs position by position, in float64.

    At each position where `padding_mask` (shape `(batch, positions)`, if
    given) is not 0, the largest absolute difference is divided by the root
    mean square of the reference at that position, so that the error does
    not depend on the scale of the output: the low_variance and epsilon
    checks give small outputs. Where the reference is zero, the output must
    be zero too. The error is the largest of these values.

    Returns:
        A tuple `(status, error)`: `status` is `"ok"`, `"shape"`,
        `"nonfinite_keras"` or `"nonfinite_reference"`, and `error` is a
        float if `status` is `"ok"`, else `None`.
    """
    keras_output = np.asarray(keras_output, dtype="float64")
    reference_output = np.asarray(reference_output, dtype="float64")
    if keras_output.shape != reference_output.shape:
        return "shape", None
    if padding_mask is not None:
        valid = np.asarray(padding_mask).astype(bool)
        keras_output = keras_output[valid]
        reference_output = reference_output[valid]
    if not np.isfinite(reference_output).all():
        return "nonfinite_reference", None
    if not np.isfinite(keras_output).all():
        return "nonfinite_keras", None
    width = reference_output.shape[-1]
    keras_output = keras_output.reshape(-1, width)
    reference_output = reference_output.reshape(-1, width)
    rms = np.sqrt(np.mean(reference_output**2, axis=-1))
    difference = np.abs(keras_output - reference_output).max(axis=-1)
    error = difference / np.maximum(rms, np.finfo("float64").tiny)
    return "ok", float(error.max())


def compare_outputs(keras_outputs, reference_outputs, padding_mask):
    """Returns `{name: (status, error)}` for `hidden` and all outputs."""
    names = dict.fromkeys(("hidden", *reference_outputs, *keras_outputs))
    comparison = {}
    for name in names:
        if name not in reference_outputs:
            comparison[name] = ("missing_reference", None)
        elif name not in keras_outputs:
            comparison[name] = ("missing_keras", None)
        else:
            reference = reference_outputs[name]
            comparison[name] = per_position_error(
                keras_outputs[name],
                reference,
                padding_mask if np.ndim(reference) == 3 else None,
            )
    return comparison


def largest_error(comparison):
    """Returns the largest error of a comparison; inf if empty or invalid."""
    return max(
        (
            error if status == "ok" and math.isfinite(error) else float("inf")
            for status, error in comparison.values()
        ),
        default=float("inf"),
    )


def format_parity_failure(comparison):
    """Formats a failing comparison against `PARITY_THRESHOLD`."""
    return (
        f"per-position error above {PARITY_THRESHOLD:.0e}: "
        f"{format_comparison(comparison)}"
    )


def check_parity(comparison):
    """Returns `None` if all outputs are within the threshold."""
    if largest_error(comparison) <= PARITY_THRESHOLD:
        return None
    return format_parity_failure(comparison)


def format_comparison(comparison):
    """Formats a comparison as, e.g., `"hidden 1.23e-06, logits 3.40e-06"`."""
    return ", ".join(
        f"{name} {error:.2e}"
        if status == "ok"
        else f"{name}: {STATUS_TEXT[status]}"
        for name, (status, error) in comparison.items()
    )


def format_list(items, limit=8):
    """Lists items one per line, indented, at most `limit` of them."""
    lines = [f"    {item}" for item in items[:limit]]
    if len(items) > limit:
        lines.append(f"    ... and {len(items) - limit} more")
    return lines


class _SafetensorsFile:
    """Wraps an open safetensors file and logs the tensors read from it."""

    def __init__(self, file, name, audit):
        self._file = file
        self._name = name
        self._audit = audit

    def __enter__(self):
        self._file.__enter__()
        return self

    def __exit__(self, *exc_info):
        return self._file.__exit__(*exc_info)

    def __getattr__(self, name):
        return getattr(self._file, name)

    def get_tensor(self, key):
        try:
            tensor = self._file.get_tensor(key)
        except Exception:
            self._audit.failed_reads.append((self._name, key))
            raise
        self._audit.reads.add((self._name, key))
        return tensor


class _Safetensors:
    """Stands in for the `safetensors` module seen by `safetensor_utils`."""

    def __init__(self, module, audit):
        self._module = module
        self._audit = audit

    def __getattr__(self, name):
        return getattr(self._module, name)

    def safe_open(self, path, *args, **kwargs):
        file = self._module.safe_open(path, *args, **kwargs)
        return _SafetensorsFile(file, os.path.basename(str(path)), self._audit)


class _Converter:
    """Forwards to a converter module; weight conversions become phases."""

    def __init__(self, module, audit):
        self._module = module
        self._audit = audit

    def __getattr__(self, name):
        attribute = getattr(self._module, name)
        if name in ("convert_weights", "convert_head"):
            return functools.partial(self._audit.run_phase, attribute)
        return attribute


class LoadAudit:
    """Records what a keras-hub load reads from a checkpoint and assigns.

    Use it as a context manager around one `from_preset` call, then call
    `finish(model)` on the loaded model. While active it patches:

    - the `safetensors` module used by `safetensor_utils`, to log each
      tensor read once the read succeeded;
    - the converter that the transformers preset loader picks, so that each
      `convert_weights` and `convert_head` call is a phase: the weights it
      covers are snapshotted and set to NaN, and each `Variable.assign` is
      recorded.

    Every patched name is restored on exit.

    Attributes:
        reads: set of `(file name, key)` read successfully.
        failed_reads: list of `(file name, key)` whose read raised.
        converter: name of the converter module the loader chose.
        error: an exception that the audit's own code raised during the
            load, or `None`. It is a bug of the audit, not of the load.
    """

    def __init__(self):
        self.reads = set()
        self.failed_reads = []
        self.converter = None
        self.error = None
        self._covered = set()
        self._assigned = set()
        self._snapshots = {}
        # Holds every seen variable, so that `id()` values stay unique.
        self._variables = {}
        self._patches = []
        self._assign = Variable.assign

    def __enter__(self):
        try:
            self._patch(
                safetensor_utils,
                "safetensors",
                _Safetensors(safetensor_utils.safetensors, self),
            )
            loader_class = hf_preset_loader.TransformersPresetLoader
            init = self._init(loader_class.__init__)
            self._patch(loader_class, "__init__", init)
        except BaseException:
            # A patch failed, for example after a rename in keras-hub. Undo
            # the patches made before it.
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc_info):
        Variable.assign = self._assign
        for owner, name, original in reversed(self._patches):
            setattr(owner, name, original)

    def _patch(self, owner, name, value):
        original = getattr(owner, name)
        setattr(owner, name, value)
        self._patches.append((owner, name, original))

    @contextlib.contextmanager
    def _own_code(self):
        """Wraps audit code (never keras-hub code); keeps its error."""
        try:
            yield
        except Exception as e:
            self.error = e
            raise

    def _init(self, init):
        def __init__(loader, *args, **kwargs):
            init(loader, *args, **kwargs)
            with self._own_code():
                self.converter = loader.converter.__name__.split(".")[-1]
                loader.converter = _Converter(loader.converter, self)

        return __init__

    def _snapshot(self, weights):
        for weight in weights:
            self._variables[id(weight)] = weight
            value = keras.ops.convert_to_numpy(weight.value)
            self._snapshots[id(weight)] = np.array(value)

    def run_phase(self, convert, model, *args, **kwargs):
        """Runs one weight conversion function of the converter as a phase."""
        with self._own_code():
            self.phase(model)
        try:
            return convert(model, *args, **kwargs)
        finally:
            Variable.assign = self._assign

    def phase(self, model):
        """Starts a phase: covers the weights that no phase covered yet.

        They are snapshotted and set to NaN, and `Variable.assign` records
        each assignment until the phase ends.
        """
        weights = [w for w in model.weights if id(w) not in self._covered]
        self._snapshot(weights)
        for weight in weights:
            if "float" in str(weight.dtype):
                nan = np.full(tuple(weight.shape), np.nan, dtype="float32")
                self._assign(weight, nan)
        self._covered.update(id(w) for w in weights)

        def assign(variable, *args, **kwargs):
            self._assigned.add(id(variable))
            self._variables[id(variable)] = variable
            return self._assign(variable, *args, **kwargs)

        Variable.assign = assign

    def finish(self, model):
        """Restores never-assigned weights and returns the weight census.

        Returns:
            A dict of lists of weights of `model`: `never_assigned` (covered
            by a converter phase but never assigned; restored to their value
            from before the phase), `outside_phases` (covered by no phase),
            and `nan_left` (holding NaN, or unreadable, after the restore).
        """
        census = {"never_assigned": [], "outside_phases": [], "nan_left": []}
        for weight in model.weights:
            if id(weight) not in self._covered:
                census["outside_phases"].append(weight)
            elif id(weight) not in self._assigned:
                census["never_assigned"].append(weight)
                self._assign(weight, self._snapshots[id(weight)])
            if "float" not in str(weight.dtype):
                continue
            try:
                value = keras.ops.convert_to_numpy(weight.value)
            except Exception:
                value = np.nan
            if np.isnan(value).any():
                census["nan_left"].append(weight)
        return census


def load_model(directory, task_cls=None):
    """Loads a checkpoint as a user would; returns `(backbone, task)`."""
    with _seeded_python_random(SEED):
        if task_cls is None:
            return Backbone.from_preset(directory), None
        task = task_cls.from_preset(directory, preprocessor=None)
    return task.backbone, task


def describe_load_failure(load_call, error):
    """Describes an exception raised by `from_preset`.

    Prints the exception chain, with up to the last three frames outside
    this file for each exception.
    """
    import transformers

    lines = []
    prefix = f"load: `{load_call}` raised "
    exc = traceback.TracebackException.from_exception(error, compact=True)
    while exc is not None:
        lines.append(prefix + "".join(exc.format_exception_only()).rstrip())
        frames = [frame for frame in exc.stack if frame.filename != __file__]
        lines += [
            line.rstrip("\n") for line in traceback.format_list(frames[-3:])
        ]
        if exc.__cause__ is not None:
            exc = exc.__cause__
            prefix = "Caused by: "
        elif not exc.__suppress_context__ and exc.__context__ is not None:
            exc = exc.__context__
            prefix = "During handling of: "
        else:
            exc = None
    lines.append(
        "  The checkpoint was written by `save_pretrained` of transformers "
        f"{transformers.__version__}. No check after the load ran."
    )
    if re.search(r"\bnan\b", str(error), flags=re.IGNORECASE):
        lines.append(
            "  NaN in the message is the audit's placeholder for weights the "
            "converter has not assigned yet."
        )
    return "\n".join(lines)


def audited_load(directory, backbone_cls, task_cls):
    """Loads a checkpoint under a `LoadAudit`.

    Returns a tuple `(backbone, task, audit, problem)`. `problem` describes
    an exception raised by `from_preset`, or a load that returned other
    classes than `backbone_cls` and `task_cls`; it is `None` if the load
    worked. An exception of the audit's own code is raised again, with its
    traceback: it is a bug of the test, not of the load.
    """
    load_call = f"{(task_cls or Backbone).__name__}.from_preset"
    with LoadAudit() as audit:
        try:
            backbone, task = load_model(directory, task_cls)
        except Exception as e:
            if audit.error is not None:
                raise
            return None, None, audit, describe_load_failure(load_call, e)
    loaded = (type(backbone), type(task) if task_cls else None)
    wanted = (backbone_cls, task_cls)
    problem = None
    if loaded != wanted:
        problem = (
            f"load: `{load_call}` returned "
            f"{' and '.join(c.__name__ for c in loaded if c)}, expected "
            f"{' and '.join(c.__name__ for c in wanted if c)}."
        )
    return backbone, task, audit, problem


def describe_weights(weights, model_weights):
    """Lists weights by path and shape, with their index if a path repeats."""
    paths = [w.path for w in model_weights]
    index = {id(w): i for i, w in enumerate(model_weights)}
    return [
        f"{w.path} {tuple(w.shape)}"
        + (f" (weights[{index[id(w)]}])" if paths.count(w.path) > 1 else "")
        for w in weights
    ]


def describe_unassigned(never, outside, nan_left, weights):
    """Describes the Keras weights that the load left unset."""
    lines = []
    if never:
        lines.append(
            f"{len(never)} of {len(weights)} Keras weights were never "
            "assigned by the converter:"
        )
        lines += format_list(describe_weights(never, weights))
    if outside:
        lines.append(
            f"{len(outside)} Keras weights were created outside every "
            "converter call, so nothing loaded them:"
        )
        lines += format_list(describe_weights(outside, weights))
    if never or outside:
        lines.append(
            "  Port them. A weight that the model computes from its config "
            "instead of loading goes in `derived_weights`, with the reason."
        )
    if nan_left:
        lines.append(
            f"{len(nan_left)} Keras weights hold NaN or cannot be read after "
            "the load:"
        )
        lines += format_list(describe_weights(nan_left, weights))
    return "unassigned: " + "\n".join(lines)


def describe_audit(audit):
    """Returns notes on the converter of a load and the reads that failed."""
    notes = [f"converter: {audit.converter}"]
    if audit.failed_reads:
        keys = [key for _, key in audit.failed_reads]
        notes.append(
            "reads that failed (a converter may try other names): "
            f"{', '.join(keys)}"
        )
    return notes


def check_audit(
    audit, census, stored, weights, ignored_reference_tensors, derived_weights
):
    """Returns the problems that the audit of a load found.

    These are the stored tensors never read and the Keras weights never
    assigned, except those that `ignored_reference_tensors` and
    `derived_weights` excuse, the weights left holding NaN, and the wrong
    patterns of those two arguments.
    """
    unread = [key for name, key in stored if (name, key) not in audit.reads]
    never, outside = census["never_assigned"], census["outside_phases"]
    unassigned = [w.path for w in never + outside]
    problems = check_patterns(
        "ignored_reference_tensors",
        ignored_reference_tensors,
        [key for _, key in stored],
        unread,
        ("unread tensor", "read"),
    ) + check_patterns(
        "derived_weights",
        derived_weights,
        [w.path for w in weights],
        unassigned,
        ("unassigned weight", "assigned"),
    )
    ignored = matching(unread, ignored_reference_tensors)
    unread = [key for key in unread if key not in ignored]
    derived = matching(unassigned, derived_weights)
    never = [w for w in never if w.path not in derived]
    outside = [w for w in outside if w.path not in derived]
    if unread:
        lines = [
            f"unread: {len(unread)} of {len(stored)} stored tensors were "
            f"never read by `{audit.converter}`:"
        ] + format_list(unread)
        lines.append(
            "  Port them, or list them in `ignored_reference_tensors` with "
            "the reason."
        )
        problems.append("\n".join(lines))
    if never or outside or census["nan_left"]:
        problems.append(
            describe_unassigned(never, outside, census["nan_left"], weights)
        )
    return problems


def check_negative_control(backbone, task, inputs, reference, padding_mask):
    """Rolls the rows of the token embedding by one and compares again.

    Returns `(error, problems)`: the smallest per-output error with the rows
    rolled (or `inf` if the comparison is invalid), and a problem if the
    comparison is invalid or any output is not above
    `NEGATIVE_CONTROL_MIN_ERROR`. If the backbone has no token embedding,
    returns `0.0` and reports the missing layer.
    """
    token_embedding = backbone.token_embedding
    if token_embedding is None:
        return 0.0, ["negative control: backbone has no token embedding."]
    embeddings = token_embedding.embeddings
    original = np.array(keras.ops.convert_to_numpy(embeddings.value))
    embeddings.assign(np.roll(original, 1, axis=0))
    try:
        rolled = keras_outputs(backbone, task, inputs)
    finally:
        embeddings.assign(original)
    comparison = compare_outputs(rolled, reference, padding_mask)
    if not math.isfinite(largest_error(comparison)):
        return float("inf"), [
            f"negative control: invalid comparison after rolling "
            f"`{embeddings.path}`: {format_comparison(comparison)}"
        ]
    name, (_, error) = min(comparison.items(), key=lambda item: item[1][1])
    if error > NEGATIVE_CONTROL_MIN_ERROR:
        return error, []
    return error, [
        f"negative control: rolling the rows of `{embeddings.path}` moved "
        f"{name} by only {error:.2e} (needs more than "
        f"{NEGATIVE_CONTROL_MIN_ERROR:.0e}). The comparison is blind: a bug "
        "in the parity test machinery, not in the model."
    ]


def check_uninstrumented(directory, task_cls, outputs, inputs, suspects):
    """Loads `directory` again with no audit; returns a list of problems.

    The outputs on `inputs` must equal `outputs`, those of the audited load.
    This shows that the audit does not change what the model computes,
    although it sets the weights to NaN before the converter runs and
    restores those that the converter never assigns. `suspects` describes
    the weights that the converter never assigned, which a problem lists.
    """
    try:
        backbone, task = load_model(directory, task_cls)
        plain = keras_outputs(backbone, task, inputs)
    except Exception as e:
        problem = f"failed with {type(e).__name__}: {e}"
    else:
        # Same code on the same inputs: every position must match, NaN
        # included.
        differ = [
            name
            for name, value in outputs.items()
            if plain[name].shape != value.shape
            or not np.allclose(
                plain[name],
                value,
                rtol=0,
                atol=UNINSTRUMENTED_TOLERANCE,
                equal_nan=True,
            )
        ]
        if not differ:
            return []
        problem = (
            f"gives other outputs ({', '.join(differ)}). The audit changed "
            "what the model computes, or the load is not reproducible."
        )
    problem = (
        "uninstrumented load: loading the checkpoint again without the "
        f"audit {problem}"
    )
    if suspects:
        problem += (
            "\n  The converter never assigns these weights, and the audit "
            "restores them, so look at them first:\n"
        ) + "\n".join(format_list(suspects))
    return [problem]


def run_checks(
    model_type,
    reference_class,
    config,
    backbone_cls,
    task_cls,
    ignored_reference_tensors,
    derived_weights,
    directory,
):
    """Runs the parity checks of one `model_type`.

    The arguments are those of `TestCase.run_reference_parity_test`, and
    `directory` is an empty directory for the checkpoints. Returns a tuple
    `(problems, comparisons, notes, fields)`: the failures that no known
    failure can excuse (a failed load, an unread tensor, an unassigned
    weight, a wrong test argument, test machinery that does not work), the
    comparison of the outputs under each check that ran, what was measured,
    and the paths of the normalization epsilon fields of the reference
    config. The epsilon check runs if there is one: it sets them all to each
    value of `EPSILONS` in turn, and its comparison names the outputs with
    the value, as in `"hidden (3e-04)"`.
    """
    problems, comparisons, notes = [], {}, []
    # The checkpoints, each in a folder of its name, as `{name: (check,
    # initialization, epsilon)}`.
    runs = {init: (init, init, None) for init in INITIALIZATIONS}
    references = {
        name: build_reference(
            reference_class, config, os.path.join(directory, name), init
        )
        for name, (_, init, _) in runs.items()
    }
    saved_model_type = references["revealing"].config.model_type
    if saved_model_type != model_type:
        problems.append(
            f"`{reference_class}` saves model_type `{saved_model_type}`, not "
            f"`{model_type}`."
        )
        return problems, comparisons, notes, []
    fields = list(epsilon_fields(references["low_variance"].config))
    if not fields:
        notes.append(
            "epsilon: not run, as the reference config has no normalization "
            "epsilon field"
        )
    else:
        for epsilon in EPSILONS:
            name = f"epsilon_{epsilon:.0e}"
            runs[name] = ("epsilon", "low_variance", epsilon)
            references[name] = build_reference(
                reference_class,
                config,
                os.path.join(directory, name),
                "low_variance",
                epsilon,
            )
    token_ids, padding_mask = text_inputs(
        references["revealing"].config.vocab_size
    )
    # Inputs and outputs of the revealing load, and the weights its
    # converter never assigned, for the load without the audit.
    revealing = None
    controlled = False

    # Every Keras load and call runs on the CPU: on a GPU, JAX and
    # TensorFlow compute float32 matmuls in reduced precision by default.
    with keras.device("cpu"):
        for name, (check, _, epsilon) in runs.items():
            path = os.path.join(directory, name)
            backbone, task, audit, problem = audited_load(
                path, backbone_cls, task_cls
            )
            if problem is not None:
                problems.append(problem)
                # A check is judged on all of its runs, or not at all.
                comparisons.pop(check, None)
                break
            model = backbone if task is None else task
            census = audit.finish(model)
            inputs = keras_inputs(backbone, token_ids, padding_mask)
            reference = reference_outputs(
                references[name], inputs, include_logits=task_cls is not None
            )
            if task_cls is not None and "logits" not in reference:
                problems.append(
                    f"`{reference_class}` has no logits to compare with "
                    f"`{task_cls.__name__}`; save a class with a head."
                )
                return problems, comparisons, notes, fields
            outputs = keras_outputs(backbone, task, inputs)
            if (
                "pooled" not in outputs
                and "pooler.dense.*" in ignored_reference_tensors
            ):
                # MPNet/XLM-RoBERTa intentionally ignore the HF pooler.
                reference.pop("pooled", None)
            comparison = compare_outputs(outputs, reference, padding_mask)
            label = check
            if epsilon is None:
                comparisons[check] = comparison
            else:
                label += f" ({', '.join(fields)} set to {epsilon:.0e})"
                comparisons.setdefault(check, {}).update(
                    (f"{output} ({epsilon:.0e})", result)
                    for output, result in comparison.items()
                )
            if check == "revealing":
                notes += describe_audit(audit)
                problems += check_audit(
                    audit,
                    census,
                    stored_tensors(path),
                    model.weights,
                    ignored_reference_tensors,
                    derived_weights,
                )
                never = census["never_assigned"]
                suspects = describe_weights(never, model.weights)
                revealing = (outputs, inputs, suspects)
            # Every run, passed or failed, so that the epsilon fields and
            # values always show.
            notes.append(f"{label}: {format_comparison(comparison)}")
            if not controlled and largest_error(comparison) <= PARITY_THRESHOLD:
                # Once, under the first run whose parity passed.
                controlled = True
                error, control_problems = check_negative_control(
                    backbone, task, inputs, reference, padding_mask
                )
                notes.append(
                    f"negative control minimum under {label}: {error:.2g}"
                )
                problems += control_problems
        if revealing is not None:
            problems += check_uninstrumented(
                os.path.join(directory, "revealing"), task_cls, *revealing
            )
    if revealing is not None and not controlled:
        notes.append("negative control: not run, as no parity check passed")
    return problems, comparisons, notes, fields
