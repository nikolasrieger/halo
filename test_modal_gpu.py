import modal

app = modal.App("halo-gpu-test")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.0",
    "torchvision"
)

@app.function(
    image=image,
    gpu="A10G",  # Small GPU for testing
    timeout=600
)
def test_gpu():
    """Test GPU availability and basic torch operations."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU Available: {torch.cuda.is_available()}")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Simple tensor operation
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)
    z = torch.matmul(x, y)
    print(f"Matrix mult result shape: {z.shape}")
    return f"Test passed on {device}"

@app.local_entrypoint()
def main():
    result = test_gpu.remote()
    print(result)

if __name__ == "__main__":
    main()
