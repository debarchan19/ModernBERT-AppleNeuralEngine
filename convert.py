import argparse
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch.nn import functional as F

from model import Model, MaskedLMModel
import settings

"""
Convert a ModernBERT HuggingFace model to CoreML.
Supports two modes:
1. Logits mode (default): keep the MLM head for generation/classification.
2. Embeddings mode: drop the head for feature extraction.
"""

torch.set_grad_enabled(False)

# Apply environment settings from .env (if present).
settings.apply_env_settings()

DEFAULT_MODEL_NAME = settings.MODEL_NAME_OR_PATH
DEFAULT_MAX_SEQ_LEN = settings.MAX_SEQ_LEN
DEFAULT_EMBEDDING_DIM = getattr(settings, "EMBEDDING_DIM", 0)
MINIMUM_DEPLOYMENT_TARGET = settings.MINIMUM_DEPLOYMENT_TARGET
COMPUTE_PRECISION = settings.COMPUTE_PRECISION
COMPUTE_UNITS = settings.COMPUTE_UNITS

DEFAULT_IO_DESCRIPTIONS = {
    "input_ids": "Token IDs padded/truncated to max_seq_len (int32).",
    "mask": "Attention mask with large negative values for padded positions (float32).",
    "logits": "Masked language modeling logits over the vocabulary.",
    "hidden_states": "Hidden-state embeddings prior to the output head.",
}
INPUT_OUTPUT_DESCRIPTIONS = getattr(settings, "INPUT_OUTPUT_DESCRIPTIONS", DEFAULT_IO_DESCRIPTIONS)


def parse_args(argv):
    script_name = Path(sys.argv[0]).name or "convert.py"
    parser = argparse.ArgumentParser(
        description="Convert a ModernBERT HuggingFace model to CoreML.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {script_name}\n"
            f"  {script_name} --embeddings\n"
            f"  {script_name} 512\n"
            f"  {script_name} /path/to/model\n"
            f"  {script_name} --embeddings /path/to/model 512\n"
        ),
    )
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Convert the backbone only (no MLM head); outputs hidden states.",
    )
    parser.add_argument(
        "positional",
        nargs="*",
        metavar="args",
        help="Optional model path followed by max sequence length.",
    )
    args = parser.parse_args(argv)

    embeddings_mode = args.embeddings
    model_name_or_path = DEFAULT_MODEL_NAME
    max_seq_len = DEFAULT_MAX_SEQ_LEN

    def parse_seq_len(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError:
            parser.error("max_seq_len must be an integer.")
        if parsed <= 0:
            parser.error("max_seq_len must be a positive integer.")
        return parsed

    positional = args.positional
    if len(positional) == 1:
        token = positional[0]
        if token.isnumeric():
            max_seq_len = parse_seq_len(token)
        else:
            model_name_or_path = token
    elif len(positional) == 2:
        model_name_or_path = positional[0]
        max_seq_len = parse_seq_len(positional[1])
    elif len(positional) > 2:
        parser.error("Too many positional arguments (expected at most model_name_or_path and max_seq_len).")

    return embeddings_mode, model_name_or_path, max_seq_len


def load_model(embeddings_mode: bool, model_name_or_path: str):
    if embeddings_mode:
        print("Loading model (without head for embeddings)...")
        model = Model.from_pretrained(model_name_or_path, head=None).eval()
        output_name = "hidden_states"
    else:
        print("Loading model (with head for logits)...")
        model = MaskedLMModel.from_pretrained(model_name_or_path).eval()
        output_name = "logits"
    return model, output_name


def build_example_inputs(model: Model, max_seq_len: int):
    pad_token_id = getattr(model.config, "pad_token_id", 50283)
    sample_tokens = torch.tensor([50281, 510, 5347, 273, 6181, 310, 50284, 15, 50282], dtype=torch.int32)
    input_ids = torch.full((1, max_seq_len), pad_token_id, dtype=torch.int32)
    seq_len = min(sample_tokens.numel(), max_seq_len)
    input_ids[..., :seq_len] = sample_tokens[..., :seq_len]

    mask = torch.zeros((1, max_seq_len, 1, max_seq_len), dtype=torch.float32)
    mask[:, seq_len:, :, :] = -1e4
    mask[:, :, :, seq_len:] = -1e4
    return input_ids, mask, seq_len


def validate_embeddings_output(model: Model, input_ids: torch.Tensor, mask: torch.Tensor,
                               expected_dim: int, max_seq_len: int):
    print("Testing model output shape...")
    with torch.inference_mode():
        test_output = model(input_ids, mask)
    output_shape = tuple(test_output.shape)
    print(f"Model output shape: {output_shape}")
    print(f"Expected shape: (1, {expected_dim}, 1, {max_seq_len})")
    if expected_dim and test_output.shape[1] != expected_dim:
        raise ValueError(f"Expected embedding dimension {expected_dim}, but got {test_output.shape[1]}")
    print(f"✓ Verified: Output has correct embedding dimension of {test_output.shape[1]}")
    return output_shape


def map_setting(value: str, mapping: dict, setting_name: str):
    try:
        return mapping[value]
    except KeyError as exc:
        valid = ", ".join(sorted(mapping.keys()))
        raise ValueError(f"Unsupported {setting_name} '{value}'. Expected one of: {valid}") from exc


def convert_to_coreml(traced_model: torch.jit.ScriptModule, input_ids: torch.Tensor,
                      mask: torch.Tensor, output_name: str):
    target_map = {
        "macOS14": ct.target.macOS14,
        "macOS13": ct.target.macOS13,
        "iOS16": ct.target.iOS16,
    }
    precision_map = {
        "FLOAT16": ct.precision.FLOAT16,
        "FLOAT32": ct.precision.FLOAT32,
    }
    compute_units_map = {
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
        "ALL": ct.ComputeUnit.ALL,
    }

    target = map_setting(MINIMUM_DEPLOYMENT_TARGET, target_map, "MINIMUM_DEPLOYMENT_TARGET")
    precision = map_setting(COMPUTE_PRECISION, precision_map, "COMPUTE_PRECISION")
    compute_units = map_setting(COMPUTE_UNITS, compute_units_map, "COMPUTE_UNITS")

    return ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(name="input_ids", shape=input_ids.shape, dtype=np.int32),
            ct.TensorType(
                name="mask",
                shape=mask.shape,
                dtype=np.float32,
                default_value=np.zeros(mask.shape, dtype=np.float32),
            ),
        ],
        outputs=[ct.TensorType(name=output_name)],
        minimum_deployment_target=target,
        compute_precision=precision,
        compute_units=compute_units,
    )


def annotate_mlmodel(mlmodel: ct.models.MLModel, mode_str: str, model_name_or_path: str):
    for name in mlmodel.input_description.keys():
        description = INPUT_OUTPUT_DESCRIPTIONS.get(name)
        if description:
            mlmodel.input_description[name] = description
    for name in mlmodel.output_description.keys():
        description = INPUT_OUTPUT_DESCRIPTIONS.get(name)
        if description:
            mlmodel.output_description[name] = description

    mlmodel.user_defined_metadata["Source Model"] = model_name_or_path
    mlmodel.user_defined_metadata["Mode"] = mode_str


def validate_logits_output(model_name_or_path: str, mlmodel: ct.models.MLModel,
                           input_ids: torch.Tensor, mask: torch.Tensor,
                           output_name: str, seq_len: int):
    reference_model = MaskedLMModel.from_pretrained(model_name_or_path).eval()
    with torch.inference_mode():
        torch_out = reference_model(input_ids, mask)

    coreml_inputs = {
        "input_ids": input_ids.numpy(),
        "mask": mask.numpy(),
    }
    coreml_out_np = mlmodel.predict(coreml_inputs)[output_name]
    coreml_out = torch.from_numpy(coreml_out_np)

    coreml_slice = coreml_out[..., :seq_len]
    torch_slice = torch_out[..., :seq_len]
    kl_value = F.kl_div(
        F.log_softmax(coreml_slice, dim=1),
        F.log_softmax(torch_slice, dim=1),
        log_target=True,
        reduction="batchmean",
    )
    print(f"CoreML<>Torch KL divergence: {kl_value.item()}")
    return kl_value.item()


def print_summary_embeddings(model_name_or_path: str, max_seq_len: int, output_filename: Path,
                             embedding_dim: int, output_shape):
    print("\n=== Conversion Summary ===")
    print("Mode: Embeddings (hidden states)")
    print(f"Source model: {model_name_or_path}")
    print(f"Max sequence length: {max_seq_len}")
    print(f"Output file: {output_filename}")
    print(f"Model embedding size: {embedding_dim}")
    print(f"Output shape: {output_shape}")
    print("Output type: Hidden states/embeddings (no head)")


def print_summary_logits(model_name_or_path: str, max_seq_len: int, output_filename: Path,
                         embedding_dim: int, kl_value: float):
    print("\n=== Conversion Summary ===")
    print("Mode: Logits (with MLM head)")
    print(f"Source model: {model_name_or_path}")
    print(f"Max sequence length: {max_seq_len}")
    print(f"Output file: {output_filename}")
    print(f"Model embedding size: {embedding_dim}")
    print("Output type: Logits (with head)")
    print(f"KL divergence: {kl_value}")


def main(argv=None):
    embeddings_mode, model_name_or_path, max_seq_len = parse_args(argv if argv is not None else sys.argv[1:])
    mode_str = "embeddings" if embeddings_mode else "logits"
    print(f"Converting {model_name_or_path} to CoreML ({mode_str} mode)...")

    try:
        model, output_name = load_model(embeddings_mode, model_name_or_path)

        print("Model loaded successfully. Applying rotation...")
        model.rotate()
        print("Rotation applied.")

        input_ids, mask, seq_len = build_example_inputs(model, max_seq_len)
        embedding_dim = getattr(model.config, "hidden_size", 0) or DEFAULT_EMBEDDING_DIM
        if not embedding_dim and hasattr(model, "embeddings"):
            embedding_dim = getattr(model.embeddings.embeddings, "embedding_dim", 0)

        print(f"Tracing model with input_ids shape: {tuple(input_ids.shape)}, mask shape: {tuple(mask.shape)}")

        embeddings_output_shape = None
        if embeddings_mode:
            embeddings_output_shape = validate_embeddings_output(model, input_ids, mask, embedding_dim, max_seq_len)

        traced_model = torch.jit.trace(model, (input_ids, mask))
        print("JIT trace created successfully.")

        print("Converting to CoreML...")
        mlmodel = convert_to_coreml(traced_model, input_ids, mask, output_name)
        print("CoreML conversion completed successfully!")

        annotate_mlmodel(mlmodel, mode_str, model_name_or_path)

        suffix = "embeddings" if embeddings_mode else "logits"
        output_filename = Path(f"ModernBERT-base-{suffix}-{max_seq_len}.mlpackage")
        mlmodel.save(str(output_filename))
        print(f"Model saved as: {output_filename}")

        print("Validating conversion...")
        if embeddings_mode:
            print("✓ Embeddings model validation completed (shape verified during testing)")
            print_summary_embeddings(model_name_or_path, max_seq_len, output_filename, embedding_dim, embeddings_output_shape)
        else:
            kl_value = validate_logits_output(model_name_or_path, mlmodel, input_ids, mask, output_name, seq_len)
            print_summary_logits(model_name_or_path, max_seq_len, output_filename, embedding_dim, kl_value)

        print("Conversion completed successfully!")
    except Exception as exc:
        print(f"Error during conversion: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
