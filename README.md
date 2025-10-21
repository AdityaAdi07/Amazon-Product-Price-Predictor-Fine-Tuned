# Pricer: Fine-tuned LLM for Price Estimation

This project demonstrates a fine-tuned Large Language Model (LLM) designed for estimating prices based on product descriptions or specifications. It leverages the Llama 3.1 8B base model and a PEFT/LoRA adapter for specialized price prediction tasks.

## Project Structure

*   `model_run.py`: The main script for loading the fine-tuned model and performing inference.
*   `adapter_config.json`: Configuration for the PEFT/LoRA adapter.
*   `adapter_model.safetensors`: The weights of the fine-tuned PEFT/LoRA adapter.
*   `special_tokens_map.json`: Special tokens used by the tokenizer.
*   `tokenizer_config.json`: Configuration for the tokenizer.
*   `tokenizer.json`: Tokenizer vocabulary and other settings.
*   `training_args.bin`: Binary file containing training arguments.

## Architecture

This project is built upon a large language model (LLM) architecture, specifically utilizing the **Meta-Llama-3.1-8B** as its base. To adapt this powerful general-purpose model for specialized price estimation tasks, a **Parameter-Efficient Fine-Tuning (PEFT) / Low-Rank Adaptation (LoRA)** approach is employed.

The core components of the architecture include:

*   **Base Model**: Meta-Llama-3.1-8B, a pre-trained causal language model, forms the foundation for understanding and generating text.
*   **PEFT/LoRA Adapter**: A small, trainable adapter layer that is integrated with the base model. This allows for fine-tuning without modifying the vast majority of the base model's parameters, making the process computationally efficient and reducing storage requirements for the fine-tuned model.
*   **4-bit Quantization**: To optimize for GPU memory and inference speed, the base model is loaded using 4-bit quantization. This is achieved via `BitsAndBytesConfig` with the following settings:
    *   `load_in_4bit=True`: Enables 4-bit loading.
    *   `bnb_4bit_use_double_quant=True`: Uses double quantization for improved performance.
    *   `bnb_4bit_compute_dtype=torch.bfloat16`: Specifies `bfloat16` for computation.
    *   `bnb_4bit_quant_type="nf4"`: Utilizes the `nf4` (NormalFloat 4-bit) quantization type.

This architecture allows for efficient deployment of a highly capable model for specific tasks while minimizing resource consumption.

## Fine-Tuning

The project leverages **Parameter-Efficient Fine-Tuning (PEFT)**, specifically **LoRA (Low-Rank Adaptation)**, to specialize the base Llama 3.1 8B model for price estimation. Instead of retraining the entire large model, LoRA injects small, trainable matrices into the transformer architecture. These matrices are then optimized during the fine-tuning process, while the original pre-trained model weights remain frozen.

The fine-tuning process results in a PEFT/LoRA adapter (e.g., `adapter_model.safetensors`) which contains the learned parameters specific to the price estimation task. When the `model_run.py` script executes, this adapter is loaded on top of the quantized base model, effectively "adapting" the base model's capabilities to the desired price prediction domain. This approach ensures that the model can accurately estimate prices based on various product attributes without requiring extensive computational resources for training or inference.

## Getting Started

### Prerequisites

*   Python 3.x
*   `torch`
*   `transformers`
*   `peft`
*   A pre-trained Llama 3.1 8B model (or compatible Hugging Face model) saved locally. The `model_run.py` expects this at `BASE_MODEL`.

### Installation

1.  **Clone the repository** (if applicable).
2.  **Install the required Python packages**:
    ```bash
    pip install torch transformers peft bitsandbytes
    ```
    (Note: `bitsandbytes` is required for 4-bit quantization on GPU.)

### Model Setup

1.  **Base Model**: Ensure you have the Meta-Llama-3.1-8B model (or your chosen base model) downloaded and accessible locally. Update the `BASE_MODEL` variable in `model_run.py` to point to its path. For example:
    ```python
    BASE_MODEL = "/path/to/your/Meta-Llama-3.1-8B"
    ```
2.  **Fine-tuned Adapter**: The `adapter_model.safetensors` file (and other related adapter files) should be in the same directory as `model_run.py` or you should update the `FINETUNED_MODEL` path in `model_run.py`.

## Usage

To run the model and get a price estimation:

1.  **Open `model_run.py`**:
    *   Review the `BASE_MODEL` and `FINETUNED_MODEL` paths.
    *   Adjust the `prompt` variable at the end of the script to your desired query.

2.  **Execute the script**:
     python model_run.py`model_run.py` script includes configurable sections:

*   **`BASE_MODEL`**: Path to the directory containing the base LLM.
*   **`FINETUNED_MODEL`**: Path to the fine-tuned PEFT/LoRA adapter.
*   **`quant_config`**: `BitsAndBytesConfig` for 4-bit quantization, optimized for GPU memory efficiency.
*   **`generate_response` function**: Parameters like `max_tokens` and `temperature` can be adjusted for inference.

## License

 Apache 2.0

## Contributing

Ed-Doner




