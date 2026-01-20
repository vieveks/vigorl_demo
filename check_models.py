"""
Helper script to check which Qwen VL models are available on HuggingFace.
Run this to find a working model name before running demo_real.py
"""

try:
    from huggingface_hub import list_models
    from transformers import AutoProcessor, AutoModelForCausalLM
except ImportError:
    print("Please install: pip install transformers huggingface_hub")
    exit(1)

def check_model(model_name):
    """Check if a model can be loaded."""
    try:
        print(f"\nChecking {model_name}...")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        print(f"  ✓ Processor loaded")
        # Don't actually load the full model (too slow), just check if it exists
        print(f"  ✓ Model appears to be available")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {str(e)[:150]}")
        return False

def main():
    print("Checking available Qwen VL models...")
    print("=" * 60)
    
    models_to_check = [
        "Qwen/Qwen2-VL-2B-Instruct",
        "Qwen/Qwen2-VL-7B-Instruct",
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen/Qwen-VL",
        "Qwen/Qwen-VL-Chat",
    ]
    
    working_models = []
    for model_name in models_to_check:
        if check_model(model_name):
            working_models.append(model_name)
    
    print("\n" + "=" * 60)
    if working_models:
        print(f"\n✓ Found {len(working_models)} working model(s):")
        for model in working_models:
            print(f"  - {model}")
        print(f"\nYou can use any of these in demo_real.py:")
        print(f"  demo = ViGoRLDemoReal(model_name='{working_models[0]}')")
    else:
        print("\n✗ No working models found.")
        print("This might be due to:")
        print("  1. No internet connection")
        print("  2. HuggingFace authentication required")
        print("  3. Model names have changed")
        print("\nTry visiting https://huggingface.co/models?search=qwen+vl to find current models")

if __name__ == "__main__":
    main()

