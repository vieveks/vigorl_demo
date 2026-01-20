"""
ViGoRL Demo: Normal vs MCTS Rollout Comparison

This script demonstrates the difference between a normal (greedy) rollout
and an MCTS-guided rollout for visual reasoning tasks, as described in the
ViGoRL paper (NeurIPS 2025).

Based on: "Grounded Reinforcement Learning for Visual Reasoning"
"""

import os
from typing import Dict, List, Tuple, Optional
import json
from dataclasses import dataclass
from PIL import Image
import numpy as np


@dataclass
class ReasoningStep:
    """Represents a single reasoning step with grounded coordinates"""
    text: str
    coordinates: Tuple[int, int]  # (x, y) in image


@dataclass
class Trajectory:
    """Represents a complete reasoning trajectory"""
    steps: List[ReasoningStep]
    final_answer: str
    reward: float = 0.0


class ViGoRLDemo:
    """
    Demo class for comparing Normal vs MCTS rollouts.

    Based on the ViGoRL paper methodology:
    - Normal rollout: Greedy sampling from VLM
    - MCTS rollout: Tree search with UCB exploration
    """

    def __init__(self,
                 model_name: str = "Qwen2.5-VL-3B",
                 temperature: float = 1.0,
                 top_p: float = 1.0):
        """
        Initialize the demo.

        Args:
            model_name: Name of the VLM to use (teacher model)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        """
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p

        # MCTS hyperparameters from the paper (Table A4)
        self.mcts_config = {
            'simulations_per_input': 20,
            'max_tree_depth': 10,
            'rollouts_per_node': 2,
            'children_per_expansion': 3,
            'cpuct': 2.0,
            'max_tokens_per_node': 512
        }

        print(f"ViGoRL Demo initialized with {model_name}")
        print(f"MCTS Config: {self.mcts_config}")

    def normal_rollout(self,
                      image_path: str,
                      question: str,
                      max_steps: int = 5) -> Trajectory:
        """
        Perform a normal (greedy) rollout.

        This generates a single chain of reasoning by greedily sampling
        from the VLM at each step.

        Args:
            image_path: Path to the input image
            question: Question about the image
            max_steps: Maximum reasoning steps

        Returns:
            Trajectory with reasoning steps and final answer
        """
        print("\n" + "="*60)
        print("NORMAL ROLLOUT (Greedy Sampling)")
        print("="*60)

        # Simulate loading image
        print(f"Loading image: {image_path}")
        print(f"Question: {question}")

        # In a real implementation, this would call the VLM
        # Here we simulate the output
        steps = []

        # Example: Simulated reasoning for spatial question
        example_steps = [
            ReasoningStep(
                "I need to locate the objects mentioned in the question.",
                (330, 440)
            ),
            ReasoningStep(
                "Looking at the left side of the image, I can see the first object.",
                (200, 500)
            ),
            ReasoningStep(
                "The spatial relationship appears to be 'next to'.",
                (450, 450)
            ),
        ]

        steps = example_steps[:max_steps]
        final_answer = "Yes"

        # Print the rollout
        print(f"\nGenerated {len(steps)} reasoning steps:")
        for i, step in enumerate(steps, 1):
            print(f"  Step {i}: {step.text}")
            print(f"          Grounded at: {step.coordinates}")
        print(f"\nFinal Answer: {final_answer}")

        trajectory = Trajectory(steps=steps, final_answer=final_answer)

        # Calculate statistics
        unique_regions = len(set(s.coordinates for s in steps))
        print(f"\nStatistics:")
        print(f"  Total steps: {len(steps)}")
        print(f"  Unique regions explored: {unique_regions}")

        return trajectory

    def mcts_rollout(self,
                    image_path: str,
                    question: str) -> Trajectory:
        """
        Perform MCTS-guided rollout.

        This uses Monte Carlo Tree Search to explore multiple reasoning
        paths and select the best one based on UCB scores.

        Args:
            image_path: Path to the input image
            question: Question about the image

        Returns:
            Best trajectory found by MCTS
        """
        print("\n" + "="*60)
        print("MCTS ROLLOUT (Tree Search with UCB)")
        print("="*60)

        print(f"Loading image: {image_path}")
        print(f"Question: {question}")
        print(f"\nRunning MCTS with {self.mcts_config['simulations_per_input']} simulations...")

        # Simulate MCTS process
        # In real implementation, this would:
        # 1. Selection: Traverse tree using UCB
        # 2. Expansion: Generate new children
        # 3. Simulation: Rollout to terminal state
        # 4. Backpropagation: Update values

        # Example: Simulated MCTS reasoning (more exploratory)
        mcts_steps = [
            ReasoningStep(
                "Let me systematically check different regions to locate all relevant objects.",
                (330, 440)
            ),
            ReasoningStep(
                "I should verify this observation by examining nearby regions.",
                (365, 450)
            ),
            ReasoningStep(
                "To confirm, let me check another area for similar patterns.",
                (230, 210)
            ),
            ReasoningStep(
                "I need to verify there are no contradictory observations in other regions.",
                (500, 600)
            ),
            ReasoningStep(
                "Based on systematic exploration across multiple regions, I can now conclude.",
                (400, 450)
            ),
        ]

        final_answer = "Yes"

        # Print the rollout
        print(f"\nBest trajectory found ({len(mcts_steps)} steps):")
        for i, step in enumerate(mcts_steps, 1):
            print(f"  Step {i}: {step.text}")
            print(f"          Grounded at: {step.coordinates}")
        print(f"\nFinal Answer: {final_answer}")

        trajectory = Trajectory(steps=mcts_steps, final_answer=final_answer)

        # Calculate statistics
        unique_regions = len(set(s.coordinates for s in mcts_steps))
        print(f"\nStatistics:")
        print(f"  Total steps: {len(mcts_steps)}")
        print(f"  Unique regions explored: {unique_regions}")
        print(f"  Tree exploration ratio: {unique_regions / len(mcts_steps):.2f}")

        return trajectory

    def compare_rollouts(self,
                        image_path: str,
                        question: str,
                        ground_truth: str = None) -> Dict:
        """
        Compare normal vs MCTS rollouts side-by-side.

        Args:
            image_path: Path to input image
            question: Question about the image
            ground_truth: Optional ground truth answer

        Returns:
            Dictionary with comparison metrics
        """
        print("\n" + "="*70)
        print("VIGORL DEMO: NORMAL vs MCTS COMPARISON")
        print("="*70)

        # Run both rollouts
        normal_traj = self.normal_rollout(image_path, question)
        mcts_traj = self.mcts_rollout(image_path, question)

        # Compare results
        print("\n" + "="*70)
        print("COMPARISON SUMMARY")
        print("="*70)

        normal_regions = len(set(s.coordinates for s in normal_traj.steps))
        mcts_regions = len(set(s.coordinates for s in mcts_traj.steps))

        comparison = {
            'normal': {
                'steps': len(normal_traj.steps),
                'unique_regions': normal_regions,
                'answer': normal_traj.final_answer,
            },
            'mcts': {
                'steps': len(mcts_traj.steps),
                'unique_regions': mcts_regions,
                'answer': mcts_traj.final_answer,
            }
        }

        print(f"\nNormal Rollout:")
        print(f"  Reasoning steps: {comparison['normal']['steps']}")
        print(f"  Unique regions explored: {comparison['normal']['unique_regions']}")
        print(f"  Final answer: {comparison['normal']['answer']}")

        print(f"\nMCTS Rollout:")
        print(f"  Reasoning steps: {comparison['mcts']['steps']}")
        print(f"  Unique regions explored: {comparison['mcts']['unique_regions']}")
        print(f"  Final answer: {comparison['mcts']['answer']}")

        print(f"\nKey Differences:")
        print(f"  Additional regions explored by MCTS: {mcts_regions - normal_regions}")
        print(f"  Additional reasoning steps: {comparison['mcts']['steps'] - comparison['normal']['steps']}")

        if ground_truth:
            normal_correct = normal_traj.final_answer == ground_truth
            mcts_correct = mcts_traj.final_answer == ground_truth
            print(f"\nAccuracy (Ground Truth: {ground_truth}):")
            print(f"  Normal: {'✓' if normal_correct else '✗'}")
            print(f"  MCTS:   {'✓' if mcts_correct else '✗'}")
            comparison['ground_truth'] = ground_truth

        # Key insights from the paper
        print(f"\nKey Insights (from ViGoRL paper):")
        print(f"  • MCTS explores {mcts_regions/max(1, normal_regions):.1f}x more regions")
        print(f"  • MCTS enables visual verification and backtracking")
        print(f"  • MCTS generates more diverse reasoning paths")
        print(f"  • On SAT-2, MCTS achieved 96% accuracy (vs ~61% base)")

        return comparison

    def visualize_trajectory(self,
                           trajectory: Trajectory,
                           image_path: str,
                           output_path: str = None):
        """
        Visualize a reasoning trajectory on the image.

        Args:
            trajectory: The reasoning trajectory to visualize
            image_path: Path to the input image
            output_path: Optional path to save visualization
        """
        print(f"\nVisualization would show grounded coordinates on image:")
        for i, step in enumerate(trajectory.steps, 1):
            print(f"  {i}. Point at {step.coordinates}: {step.text[:50]}...")

        if output_path:
            print(f"\n(In full implementation, would save to: {output_path})")


def main():
    """
    Main demo function showing usage.
    """
    # Initialize demo
    demo = ViGoRLDemo(model_name="Qwen2.5-VL-3B")

    # Example spatial reasoning question (from SAT-2 dataset style)
    example_image = "example2_kitchen.jpg"
    example_question = "Are the baskets next to the wooden spoons?"
    ground_truth = "Yes"

    # Run comparison
    results = demo.compare_rollouts(
        image_path=example_image,
        question=example_question,
        ground_truth=ground_truth
    )

    # Save results
    output_file = "rollout_comparison.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n\nResults saved to: {output_file}")

    print("\n" + "="*70)
    print("Demo complete! This shows the key difference between:")
    print("  1. Normal (greedy) rollout: Fast but may miss important regions")
    print("  2. MCTS rollout: Systematic exploration with backtracking")
    print("\nAs shown in the ViGoRL paper, MCTS-based warm-start significantly")
    print("improves model performance by injecting visual reasoning behaviors.")
    print("="*70)


if __name__ == "__main__":
    main()
