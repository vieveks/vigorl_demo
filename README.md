# ViGoRL Demo: Normal vs MCTS Rollout Comparison

This demo illustrates the key difference between normal (greedy) rollouts and MCTS-guided rollouts for visual reasoning, as described in the ViGoRL paper (NeurIPS 2025).

## Paper Reference

**Title:** Grounded Reinforcement Learning for Visual Reasoning
**Authors:** Gabriel Sarch, Snigdha Saha, Naitik Khandelwal, et al.
**Conference:** NeurIPS 2025
**Website:** visually-grounded-rl.github.io

## What This Demo Shows

The demo compares two approaches to visual reasoning:

### 1. Normal Rollout (Greedy Sampling)
- **How it works:** Greedily samples from the VLM at each step
- **Characteristics:**
  - Explores fewer regions (avg 1.44 regions on SAT-2)
  - Minimal visual verification (0.14)
  - No backtracking behavior
  - Often produces abstract, ungrounded reasoning

### 2. MCTS Rollout (Tree Search)
- **How it works:** Uses Monte Carlo Tree Search with UCB exploration
- **Characteristics:**
  - Systematically explores diverse regions (avg 3.5 regions)
  - Includes visual verification (0.39)
  - Enables backtracking (0.47 instances)
  - Generates grounded reasoning anchored to spatial coordinates

## Key Results from the Paper

| Metric | Normal (Base) | MCTS + RL |
|--------|--------------|-----------|
| SAT-2 Accuracy | 46.1% | 62.9% |
| Regions Explored | 1.44 | 3.5 |
| Grounded Subgoals | 0.07 | 1.1 |
| Visual Verification | 0.14 | 0.39 |
| Backtracking | 0.00 | 0.47 |

## Usage

### Basic Usage

```python
from demo import ViGoRLDemo

# Initialize demo
demo = ViGoRLDemo(model_name="Qwen2.5-VL-72B")

# Compare rollouts for an image
results = demo.compare_rollouts(
    image_path="path/to/image.jpg",
    question="Are the baskets next to the wooden spoons?",
    ground_truth="Yes"
)
```

### Running the Demo

```bash
cd vigorl_demo
python demo.py
```

### Expected Output

The demo will show:
1. **Normal Rollout**: Greedy reasoning steps with minimal exploration
2. **MCTS Rollout**: Systematic exploration with multiple regions checked
3. **Comparison Summary**: Statistics showing the differences

Example output:
```
======================================================================
VIGORL DEMO: NORMAL vs MCTS COMPARISON
======================================================================

NORMAL ROLLOUT (Greedy Sampling)
- Reasoning steps: 3
- Unique regions explored: 3
- Final answer: Yes

MCTS ROLLOUT (Tree Search with UCB)
- Reasoning steps: 5
- Unique regions explored: 5
- Final answer: Yes

Key Differences:
- Additional regions explored by MCTS: 2
- MCTS enables visual verification and backtracking
- MCTS generates more diverse reasoning paths
```

## MCTS Configuration

The demo uses the following hyperparameters (from Table A4 in the paper):

```python
mcts_config = {
    'simulations_per_input': 20,
    'max_tree_depth': 10,
    'rollouts_per_node': 2,
    'children_per_expansion': 3,
    'cpuct': 2.0,
    'max_tokens_per_node': 512
}
```

## Understanding Grounded Reasoning

### What is Grounded Reasoning?

Each reasoning step is a tuple: `(text, coordinates)` where:
- `text`: Natural language thought
- `coordinates`: (x, y) location in the image

Example:
```python
ReasoningStep(
    text="I see the name Candice Georgiadis at this location.",
    coordinates=(330, 440)
)
```

### Why Grounding Helps

1. **Visual Attention**: Forces model to examine specific regions
2. **Verification**: Enables checking claims against visual evidence
3. **Backtracking**: Can revisit and revise earlier observations
4. **Interpretability**: Humans can see where the model is "looking"

## Key Insights from the Paper

### Takeaway 1: Current VLMs are Ungrounded
Base VLMs often fail to reference fine-grained image inputs. Their reasoning is largely abstract and ungrounded.

### Takeaway 2: Standard RL Exacerbates Ungrounded Reasoning
RL optimization with task-level rewards increases region exploration slightly but eliminates visual subgoal setting and shows no backtracking.

### Solution: MCTS + Grounding
MCTS generates diverse, visually-grounded reasoning traces that:
- Explore multiple regions systematically
- Include verification and backtracking
- Set grounded subgoals
- Lead to better generalization

## Implementation Notes

- **`demo.py`**: Simplified demonstration with simulated outputs to illustrate the concept
- **`demo_real.py`**: Full implementation with:
  1. ✅ **Actual VLM Integration**: Uses Qwen2.5-VL-3B-Instruct
  2. ✅ **Real MCTS**: Complete UCB tree search implementation
  3. ✅ **Image Processing**: Loads and processes actual images
  4. ✅ **Reward Function**: Trajectory-based reward (can be extended for task-specific rewards)
  5. ⚠️ **Visualization**: Display functionality can be added (see TODO in code)

## Files

- `demo.py`: Main demo script (simulated outputs for demonstration)
- `demo_real.py`: **Real inference demo with Qwen 2.5 VL 3B** (uses actual model)
- `mcts.py`: MCTS implementation
- `requirements.txt`: Python dependencies
- `README.md`: This file

## Real Inference Demo

### Running with Real Model Inference

The `demo_real.py` file provides a full implementation with actual Qwen VL model inference:

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Note:** The `qwen-vl-utils` package is required for proper vision processing with Qwen 2.5 VL models. If you encounter import errors, install it separately:
```bash
pip install qwen-vl-utils
```

2. **Check available models (optional but recommended):**
```bash
python check_models.py
```
This will test which Qwen VL models are available and can be loaded.

3. **Run the real inference demo:**
```bash
cd vigorl_demo
python demo_real.py
```

**Note:** The demo uses `Qwen/Qwen2.5-VL-3B-Instruct` by default. If that doesn't work, it will automatically try alternatives:
- Qwen/Qwen2.5-VL-7B-Instruct
- Qwen/Qwen2-VL-2B-Instruct
- Qwen/Qwen2-VL-7B-Instruct
- Qwen/Qwen-VL
- Qwen/Qwen-VL-Chat

**Important:** For Qwen 2.5 VL models, you need:
- `transformers` version < 4.50.0 (known compatibility issues with newer versions)
- `qwen-vl-utils` package for proper vision processing

If you get a "model not found" error, the code will try alternatives automatically.

### Features of `demo_real.py`

- ✅ **Real Qwen 2.5 VL 3B inference** - Uses actual model calls
- ✅ **Full MCTS implementation** - Complete tree search with UCB
- ✅ **Grounded reasoning parsing** - Extracts coordinates from model outputs
- ✅ **Prompt engineering** - Based on ViGoRL paper format
- ✅ **Comparison metrics** - Detailed statistics and analysis

### Usage Example

```python
from demo_real import ViGoRLDemoReal

# Initialize with real model
demo = ViGoRLDemoReal(
    model_name="Qwen/Qwen2-VL-3B-Instruct",
    load_model=True
)

# Compare rollouts
results = demo.compare_rollouts(
    image_path="example_kitchen.jpg",
    question="Are the baskets next to the wooden spoons?",
    ground_truth="Yes"
)
```

### Model Requirements

- **Model**: Qwen/Qwen2-VL-3B-Instruct (automatically downloaded)
- **GPU**: Recommended (CUDA) but works on CPU
- **Memory**: ~6GB VRAM for 3B model
- **Dependencies**: See `requirements.txt`

## Citation

If you use this demo or the ViGoRL approach, please cite:

```bibtex
@inproceedings{sarch2025vigorl,
  title={Grounded Reinforcement Learning for Visual Reasoning},
  author={Sarch, Gabriel and Saha, Snigdha and Khandelwal, Naitik and Jain, Ayush and Tarr, Michael J. and Kumar, Aviral and Fragkiadaki, Katerina},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## Contact

For questions about the paper or implementation, visit:
- Website: visually-grounded-rl.github.io
- Paper: [NeurIPS 2025]

---

**Note:** This demo shows the conceptual difference between normal and MCTS rollouts. For production use, integrate with actual VLM APIs and implement full MCTS tree search.
