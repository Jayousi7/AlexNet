import onnx
import torch
from model import AlexNet


def export_to_onnx():
    # 1. Initialize the model
    model = AlexNet(num_classes=100)

    # Load your trained weights
    model.load_state_dict(torch.load('alexnet_final_weights.pth'))
    model.eval()

    # 2. Create a dummy input matching your exact CIFAR-100 dimensions
    # Shape: (Batch Size, Channels, Height, Width) -> (1, 3, 32, 32)
    dummy_input = torch.randn(1, 3, 32, 32)

    # 3. Export the model
    onnx_file_path = "alexnet.onnx"
    print("Tracing the model and exporting to ONNX...")

    torch.onnx.export(
        model,  # The model being exported
        dummy_input,  # The dummy input to trace the graph
        onnx_file_path,  # Where to save the file
        export_params=True,  # Store the trained weights inside the model file
        opset_version=11,  # The ONNX version (11 is standard and stable)
        do_constant_folding=True,  # Optimizes the graph to make inference faster
        input_names=['input'],  # Names the input layer
        output_names=['output'],  # Names the output layer

        # This allows you to pass different batch sizes later during inference
        # Otherwise, the ONNX model would be permanently locked to a batch size of 1
        dynamic_axes={'input': {0: 'batch_size'},
                      'output': {0: 'batch_size'}}
    )

    # 4. Verify the model using ONNX Checker
    # onnx.checker.check_model returns None if successful, so we use try/except
    onnx_model = onnx.load(onnx_file_path)
    try:
        onnx.checker.check_model(onnx_model)
        print(f"Success! Model perfectly exported and validated at: {onnx_file_path}")
    except onnx.checker.ValidationError as e:
        print(f"The model is invalid: {e}")


if __name__ == '__main__':
    export_to_onnx()