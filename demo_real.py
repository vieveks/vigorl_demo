"""
ViGoRL Demo with Real Inference: Normal vs MCTS Rollout Comparison

This script demonstrates the difference between a normal (greedy) rollout
and an MCTS-guided rollout for visual reasoning tasks using real Qwen 2.5 VL 3B inference.

Based on: "Grounded Reinforcement Learning for Visual Reasoning" (NeurIPS 2025)
"""

import os
import re
import json
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from PIL import Image
import numpy as np

try:
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
    # Try to import Qwen2.5-VL specific class
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
        QWEN_VL_AVAILABLE = True
    except ImportError:
        QWEN_VL_AVAILABLE = False
        Qwen2_5_VLForConditionalGeneration = None
    
    # Try to import qwen_vl_utils
    try:
        from qwen_vl_utils import process_vision_info
        QWEN_VL_UTILS_AVAILABLE = True
    except ImportError:
        QWEN_VL_UTILS_AVAILABLE = False
        process_vision_info = None
    
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    QWEN_VL_AVAILABLE = False
    QWEN_VL_UTILS_AVAILABLE = False
    print("Warning: transformers not installed. Install with: pip install transformers")

from mcts import MCTS, MCTSNode


# Maximum image dimension to prevent CUDA memory issues
MAX_IMAGE_DIM = 1260  # From paper: "max side length of 1260 pixels"


def resize_image_if_needed(image: Image.Image, max_dim: int = MAX_IMAGE_DIM) -> Image.Image:
    """
    Resize image if it's too large, preserving aspect ratio.

    Args:
        image: PIL Image
        max_dim: Maximum dimension for any side

    Returns:
        Resized image (or original if already small enough)
    """
    width, height = image.size

    if max(width, height) <= max_dim:
        return image

    # Calculate new size preserving aspect ratio
    if width > height:
        new_width = max_dim
        new_height = int(height * (max_dim / width))
    else:
        new_height = max_dim
        new_width = int(width * (max_dim / height))

    print(f"  Resizing image from {width}x{height} to {new_width}x{new_height} (max_dim={max_dim})")
    return image.resize((new_width, new_height), Image.LANCZOS)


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


class ViGoRLDemoReal:
    """
    Demo class for comparing Normal vs MCTS rollouts with real model inference.
    
    Based on the ViGoRL paper methodology:
    - Normal rollout: Greedy sampling from VLM
    - MCTS rollout: Tree search with UCB exploration
    """
    
    def __init__(self,
                 model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
                 device: str = None,
                 temperature: float = 1.0,
                 top_p: float = 0.9,
                 load_model: bool = True):
        """
        Initialize the demo with real model.
        
        Args:
            model_name: Name of the VLM to use
            device: Device to run on ('cuda', 'cpu', or None for auto)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            load_model: Whether to load the model immediately
        """
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.model = None
        self.processor = None
        
        # MCTS hyperparameters from the paper (Table A4)
        self.mcts_config = {
            'simulations_per_input': 20,
            'max_tree_depth': 10,
            'rollouts_per_node': 2,
            'children_per_expansion': 3,
            'cpuct': 2.0,
            'max_tokens_per_node': 512
        }
        
        if load_model and TRANSFORMERS_AVAILABLE:
            self._load_model()
        elif not TRANSFORMERS_AVAILABLE:
            print("Warning: transformers library not available. Install with: pip install transformers")
        
        print(f"ViGoRL Demo (Real Inference) initialized")
        print(f"Model: {model_name}")
        print(f"Device: {self.device}")
        print(f"MCTS Config: {self.mcts_config}")
    
    def _load_model(self):
        """Load the Qwen VL model and processor."""
        print(f"\nLoading model {self.model_name}...")
        
        # Try alternative model names if the default doesn't work
        alternative_models = [
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "Qwen/Qwen2-VL-2B-Instruct",
            "Qwen/Qwen2-VL-7B-Instruct", 
            "Qwen/Qwen-VL",
            "Qwen/Qwen-VL-Chat"
        ]
        
        models_to_try = [self.model_name] + [m for m in alternative_models if m != self.model_name]
        
        last_error = None
        for model_name in models_to_try:
            try:
                print(f"Trying model: {model_name}...")
                # Try AutoProcessor first (for VL models)
                try:
                    self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
                except:
                    # Fallback to AutoTokenizer if processor doesn't exist
                    self.processor = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                
                # Try to use Qwen2.5-VL specific class if available, otherwise fallback
                if QWEN_VL_AVAILABLE and Qwen2_5_VLForConditionalGeneration is not None and "Qwen2.5-VL" in model_name:
                    try:
                        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                            model_name,
                            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                            device_map=self.device if self.device != "cpu" else None,
                            trust_remote_code=True
                        )
                    except:
                        # Fallback to AutoModelForCausalLM
                        self.model = AutoModelForCausalLM.from_pretrained(
                            model_name,
                            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                            device_map=self.device if self.device != "cpu" else None,
                            trust_remote_code=True
                        )
                else:
                    # Use AutoModelForCausalLM which is more flexible
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                        device_map=self.device if self.device != "cpu" else None,
                        trust_remote_code=True
                    )
                if self.device == "cpu":
                    self.model = self.model.to(self.device)
                self.model.eval()
                self.model_name = model_name  # Update to the working model name
                print(f"Model {model_name} loaded successfully!")
                return
            except Exception as e:
                last_error = e
                error_msg = str(e)
                if "404" in error_msg or "not found" in error_msg.lower():
                    print(f"  Model {model_name} not found on HuggingFace.")
                else:
                    print(f"  Failed to load {model_name}: {error_msg[:200]}")
                continue
        
        # If all models failed
        print(f"\nError: Could not load any Qwen VL model.")
        print(f"Last error: {last_error}")
        print("\nAvailable Qwen VL models to try:")
        print("  - Qwen/Qwen2.5-VL-3B-Instruct (default, recommended)")
        print("  - Qwen/Qwen2.5-VL-7B-Instruct")
        print("  - Qwen/Qwen2-VL-2B-Instruct")
        print("  - Qwen/Qwen2-VL-7B-Instruct")
        print("  - Qwen/Qwen-VL")
        print("  - Qwen/Qwen-VL-Chat")
        print("\nMake sure you have installed: pip install transformers accelerate")
        print("And that you have internet connection to download models from HuggingFace.")
        raise RuntimeError(f"Failed to load any Qwen VL model. Last error: {last_error}")
    
    def _create_prompt(self, question: str, previous_steps: List[ReasoningStep] = None) -> str:
        """
        Create prompt for grounded visual reasoning.
        
        Based on the ViGoRL paper format with <think> tags.
        """
        prompt = """You are a helpful assistant tasked with visual reasoning. You should systematically reason through the problem step by step by checking and verifying relevant image regions, while grounding reasoning steps to specific (x, y) points in the image.

Each reasoning step must be enclosed within '<think>' tags and reference exactly one specific coordinate (x, y):
<think>
(Single reasoning step with a grounded point) (x, y).
</think>

When ready to provide the final answer, enclose it within '<answer>' tags:
<answer>Your final answer here</answer>

Your task is to answer the following question about the image:
"""
        prompt += f"Question: {question}\n\n"
        
        if previous_steps:
            prompt += "Previous reasoning steps:\n"
            for i, step in enumerate(previous_steps, 1):
                prompt += f"Step {i}: {step.text} (at {step.coordinates})\n"
            prompt += "\nContinue reasoning:\n"
        else:
            prompt += "Begin reasoning:\n"
        
        return prompt
    
    def _parse_reasoning_step(self, text: str) -> Optional[ReasoningStep]:
        """
        Parse a reasoning step from model output.
        
        Extracts text and coordinates from <think> or <think> tags.
        Format: <think>text (x, y)</think>
        or: <think>text (x, y)</think>
        """
        # Pattern to match <think>...</think> with coordinates
        pattern1 = r'<think>(.*?)(?:\((\d+),\s*(\d+)\)|\((\d+),(\d+)\))?</think>'
        matches = re.findall(pattern1, text, re.DOTALL | re.IGNORECASE)
        
        # Also try <think> tags (simpler format that models might prefer)
        if not matches:
            pattern_think = r'<think>(.*?)(?:\((\d+),\s*(\d+)\)|\((\d+),(\d+)\))?</think>'
            matches = re.findall(pattern_think, text, re.DOTALL | re.IGNORECASE)
        
        if not matches:
            # Try alternative pattern: text (x, y) format
            pattern2 = r'([^<]+?)\s*\((\d+),\s*(\d+)\)'
            matches2 = re.findall(pattern2, text)
            if matches2:
                step_text = matches2[0][0].strip()
                x, y = int(matches2[0][1]), int(matches2[0][2])
                return ReasoningStep(text=step_text, coordinates=(x, y))
            return None
        
        # Use first match
        match = matches[0]
        step_text = match[0].strip()
        
        # Extract coordinates (handle different formats)
        coords = None
        for i in range(1, len(match), 2):
            if match[i] and match[i+1]:
                try:
                    x, y = int(match[i]), int(match[i+1])
                    coords = (x, y)
                    break
                except (ValueError, IndexError):
                    continue
        
        # If no coordinates in tag, try to find them in the text
        if coords is None:
            coord_pattern = r'\((\d+),\s*(\d+)\)'
            coord_match = re.search(coord_pattern, step_text)
            if coord_match:
                coords = (int(coord_match.group(1)), int(coord_match.group(2)))
        
        if coords is None:
            # Default to center if no coordinates found
            coords = (320, 240)
        
        return ReasoningStep(text=step_text, coordinates=coords)
    
    def _parse_answer(self, text: str) -> Optional[str]:
        """Extract final answer from <answer> tags."""
        pattern = r'<answer>(.*?)</answer>'
        matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
        if matches:
            return matches[0].strip()
        return None
    
    def _generate_step(self,
                      image: Image.Image,
                      question: str,
                      previous_steps: List[ReasoningStep] = None,
                      max_new_tokens: int = 256) -> Tuple[Optional[ReasoningStep], Optional[str]]:
        """
        Generate a single reasoning step using the model.

        Returns:
            (reasoning_step, final_answer) tuple
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call _load_model() first.")

        # Clear CUDA cache before generation to prevent OOM
        if self.device == "cuda":
            torch.cuda.empty_cache()

        prompt = self._create_prompt(question, previous_steps)
        
        # Prepare inputs
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Process inputs - handle different processor types
        try:
            # Try Qwen 2.5 VL style processing with qwen_vl_utils
            if hasattr(self.processor, 'apply_chat_template'):
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                
                # Use qwen_vl_utils if available (recommended for Qwen2.5-VL)
                if QWEN_VL_UTILS_AVAILABLE and process_vision_info is not None:
                    try:
                        image_inputs, video_inputs = process_vision_info(messages)
                        inputs = self.processor(
                            text=[text],
                            images=image_inputs,
                            videos=video_inputs,
                            padding=True,
                            return_tensors="pt"
                        )
                    except Exception as e:
                        print(f"Warning: qwen_vl_utils processing failed: {e}")
                        # Fallback to simpler processing
                        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
                elif hasattr(self.processor, 'process_vision_info'):
                    # Fallback to processor's process_vision_info
                    try:
                        image_inputs, video_inputs = self.processor.process_vision_info(messages)
                        inputs = self.processor(
                            text=[text],
                            images=image_inputs,
                            videos=video_inputs,
                            padding=True,
                            return_tensors="pt"
                        )
                    except Exception as e:
                        print(f"Warning: processor.process_vision_info failed: {e}")
                        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
                else:
                    # Fallback: process image and text separately
                    inputs = self.processor(text=[text], images=[image], return_tensors="pt")
            else:
                # Fallback: simple tokenizer + image processing
                inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        except Exception as e:
            print(f"Warning: Error processing inputs with processor: {e}")
            print("Trying fallback method...")
            # Simple fallback: just tokenize text
            if hasattr(self.processor, 'tokenizer'):
                tokenizer = self.processor.tokenizer
            else:
                tokenizer = self.processor
            inputs = tokenizer(prompt, return_tensors="pt")
        
        # Convert BatchFeature to dict if needed (transformers processors return BatchFeature)
        # BatchFeature has keys() and __getitem__ but is not a dict
        if hasattr(inputs, 'keys') and hasattr(inputs, '__getitem__') and not isinstance(inputs, dict):
            # It's a BatchFeature or similar - convert to dict
            try:
                inputs_dict = {}
                for key in inputs.keys():
                    inputs_dict[key] = inputs[key]
                inputs = inputs_dict
            except Exception as e:
                print(f"Warning: Could not convert BatchFeature to dict: {e}, trying dict()")
                inputs = dict(inputs)
        elif not isinstance(inputs, dict):
            # Try to convert to dict
            if hasattr(inputs, '__dict__'):
                inputs = inputs.__dict__
            elif hasattr(inputs, 'keys'):
                # Try dict() constructor
                try:
                    inputs = dict(inputs)
                except:
                    raise ValueError(f"Expected inputs to be a dict or BatchFeature, got {type(inputs)}")
            else:
                raise ValueError(f"Expected inputs to be a dict or BatchFeature, got {type(inputs)}")
        
        # Check for required keys
        if 'input_ids' not in inputs and 'pixel_values' not in inputs:
            print(f"Warning: inputs keys: {list(inputs.keys())}")
            if hasattr(inputs, 'input_ids'):
                inputs = {'input_ids': inputs.input_ids}
            elif len(inputs) == 0:
                raise ValueError("Inputs dictionary is empty")
            # Some models might use different key names, so we'll proceed with what we have
        
        # Move inputs to device and validate
        inputs_device = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                # Check for invalid values
                if torch.isnan(v).any() or torch.isinf(v).any():
                    print(f"Warning: Invalid values in {k}, replacing with zeros")
                    v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                inputs_device[k] = v.to(self.device)
            else:
                inputs_device[k] = v
        
        # Generate with error handling
        try:
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs_device,
                    max_new_tokens=max_new_tokens,
                    temperature=max(self.temperature, 0.1),  # Ensure temperature > 0
                    top_p=max(min(self.top_p, 1.0), 0.1),  # Ensure 0 < top_p <= 1
                    do_sample=True if self.temperature > 0 else False
                )
        except RuntimeError as e:
            if "CUDA" in str(e) or "cuda" in str(e).lower():
                print(f"CUDA error during generation: {e}")
                print("Trying with CPU fallback or different generation parameters...")
                # Try with lower temperature and no sampling
                try:
                    with torch.no_grad():
                        generated_ids = self.model.generate(
                            **inputs_device,
                            max_new_tokens=max_new_tokens,
                            temperature=0.7,
                            top_p=0.9,
                            do_sample=False  # Use greedy decoding
                        )
                except Exception as e2:
                    raise RuntimeError(f"Generation failed even with fallback: {e2}. Original error: {e}")
            else:
                raise
        
        # Decode
        if hasattr(self.processor, 'tokenizer'):
            tokenizer = self.processor.tokenizer
        elif hasattr(self.processor, 'batch_decode'):
            tokenizer = self.processor
        else:
            tokenizer = self.processor
        
        if hasattr(inputs, 'input_ids'):
            input_ids = inputs['input_ids']
        else:
            input_ids = inputs.get('input_ids', generated_ids)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(input_ids, generated_ids)
        ]
        
        if hasattr(tokenizer, 'batch_decode'):
            output_text = tokenizer.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
        else:
            output_text = tokenizer.decode(generated_ids_trimmed[0], skip_special_tokens=True)
        
        # Parse output
        reasoning_step = self._parse_reasoning_step(output_text)
        final_answer = self._parse_answer(output_text)
        
        return reasoning_step, final_answer
    
    def normal_rollout(self,
                      image_path: str,
                      question: str,
                      max_steps: int = 5) -> Trajectory:
        """
        Perform a normal (greedy) rollout with real model inference.
        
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
        
        # Load image - handle both absolute and relative paths
        if not os.path.isabs(image_path):
            # If relative path, try to find it relative to script directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            potential_path = os.path.join(script_dir, image_path)
            if os.path.exists(potential_path):
                image_path = potential_path
            elif not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}. Tried: {potential_path}")
        
        # Validate file exists and is readable
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file does not exist: {image_path}")
        
        file_size = os.path.getsize(image_path)
        if file_size == 0:
            raise ValueError(f"Image file is empty: {image_path}")
        
        # Try to open and validate the image
        try:
            # Open the image
            image = Image.open(image_path)
            # For some formats (like AVIF), verify() might not work well, so we try to load it instead
            try:
                image.verify()
                # Reopen because verify() closes the file
                image = Image.open(image_path).convert("RGB")
            except Exception:
                # If verify() fails, try to just load and convert directly
                # (some formats like AVIF might not support verify() well)
                image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise ValueError(f"Cannot load image from {image_path}. File may be corrupted or not a valid image format. Error: {e}")

        # Resize image to prevent CUDA memory issues
        orig_width, orig_height = image.size
        image = resize_image_if_needed(image, MAX_IMAGE_DIM)
        img_width, img_height = image.size
        print(f"Loading image: {image_path} (original: {orig_width}x{orig_height}, processed: {img_width}x{img_height})")
        print(f"Question: {question}")

        steps = []
        final_answer = None

        # Generate steps greedily
        for step_num in range(max_steps):
            print(f"\nGenerating step {step_num + 1}...")
            
            reasoning_step, answer = self._generate_step(
                image, question, previous_steps=steps, max_new_tokens=256
            )
            
            if answer is not None:
                final_answer = answer
                print(f"Final answer found: {final_answer}")
                break
            
            if reasoning_step is not None:
                steps.append(reasoning_step)
                print(f"  Step {step_num + 1}: {reasoning_step.text[:80]}...")
                print(f"          Grounded at: {reasoning_step.coordinates}")
            else:
                print(f"  Could not parse step {step_num + 1}, stopping.")
                break
        
        if final_answer is None:
            final_answer = "Unable to determine answer"
        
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
    
    def _generate_candidates(self,
                            image: Image.Image,
                            question: str,
                            trajectory: List[Tuple[str, Tuple[int, int]]],
                            num_candidates: int = 5) -> List[Tuple[str, Tuple[int, int]]]:
        """
        Generate candidate reasoning steps for MCTS expansion.
        
        Args:
            image: Input image
            question: Question about the image
            trajectory: Current trajectory (list of (text, (x, y)) tuples)
            num_candidates: Number of candidates to generate
            
        Returns:
            List of candidate (text, (x, y)) reasoning steps
        """
        # Convert trajectory to ReasoningStep list
        previous_steps = [ReasoningStep(text=t, coordinates=c) for t, c in trajectory]
        
        candidates = []
        for _ in range(num_candidates):
            reasoning_step, _ = self._generate_step(
                image, question, previous_steps=previous_steps, max_new_tokens=256
            )
            if reasoning_step is not None:
                candidates.append((reasoning_step.text, reasoning_step.coordinates))
        
        return candidates
    
    def _rollout_reward(self, trajectory: List[Tuple[str, Tuple[int, int]]]) -> float:
        """
        Compute reward for a trajectory (simplified version).
        
        In the full implementation, this would evaluate the trajectory
        and return a reward based on correctness.
        
        Args:
            trajectory: List of (text, (x, y)) reasoning steps
            
        Returns:
            Reward value (0.0 to 1.0)
        """
        # Simple heuristic: reward diversity of regions explored
        unique_regions = len(set(coords for _, coords in trajectory))
        depth_bonus = min(len(trajectory) / 5.0, 1.0)  # Prefer longer trajectories up to a point
        
        reward = 0.3 * (unique_regions / 5.0) + 0.2 * depth_bonus + 0.5  # Base reward
        return min(reward, 1.0)
    
    def _is_terminal(self, trajectory: List[Tuple[str, Tuple[int, int]]]) -> bool:
        """Check if trajectory is terminal."""
        return len(trajectory) >= self.mcts_config['max_tree_depth']
    
    def mcts_rollout(self,
                    image_path: str,
                    question: str) -> Trajectory:
        """
        Perform MCTS-guided rollout with real model inference.
        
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
        
        # Load image - handle both absolute and relative paths
        if not os.path.isabs(image_path):
            # If relative path, try to find it relative to script directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            potential_path = os.path.join(script_dir, image_path)
            if os.path.exists(potential_path):
                image_path = potential_path
            elif not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}. Tried: {potential_path}")
        
        # Validate file exists and is readable
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file does not exist: {image_path}")
        
        file_size = os.path.getsize(image_path)
        if file_size == 0:
            raise ValueError(f"Image file is empty: {image_path}")
        
        # Try to open and validate the image
        try:
            # Open the image
            image = Image.open(image_path)
            # For some formats (like AVIF), verify() might not work well, so we try to load it instead
            try:
                image.verify()
                # Reopen because verify() closes the file
                image = Image.open(image_path).convert("RGB")
            except Exception:
                # If verify() fails, try to just load and convert directly
                # (some formats like AVIF might not support verify() well)
                image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise ValueError(f"Cannot load image from {image_path}. File may be corrupted or not a valid image format. Error: {e}")

        # Resize image to prevent CUDA memory issues
        orig_width, orig_height = image.size
        image = resize_image_if_needed(image, MAX_IMAGE_DIM)
        img_width, img_height = image.size
        print(f"Loading image: {image_path} (original: {orig_width}x{orig_height}, processed: {img_width}x{img_height})")
        print(f"Question: {question}")
        print(f"\nRunning MCTS with {self.mcts_config['simulations_per_input']} simulations...")

        # Initialize MCTS
        mcts = MCTS(
            cpuct=self.mcts_config['cpuct'],
            max_depth=self.mcts_config['max_tree_depth'],
            simulations=self.mcts_config['simulations_per_input'],
            children_per_expansion=self.mcts_config['children_per_expansion'],
            rollouts_per_node=self.mcts_config['rollouts_per_node']
        )
        
        # Create root node
        root = MCTSNode(trajectory=[])
        
        # Define helper functions for MCTS
        def generate_candidates_fn(traj):
            return self._generate_candidates(image, question, traj, num_candidates=5)
        
        def rollout_fn(traj):
            return self._rollout_reward(traj)
        
        def terminal_fn(traj):
            return self._is_terminal(traj)
        
        # Run MCTS search
        print("Running MCTS simulations...")
        best_node = mcts.search(root, generate_candidates_fn, rollout_fn, terminal_fn)
        
        # Extract best trajectory
        best_trajectory = mcts.get_best_trajectory(root)
        
        # Convert to ReasoningStep list
        mcts_steps = [ReasoningStep(text=t, coordinates=c) for t, c in best_trajectory]
        
        # Generate final answer from best trajectory
        previous_steps = mcts_steps
        _, final_answer = self._generate_step(
            image, question, previous_steps=previous_steps, max_new_tokens=128
        )
        
        if final_answer is None:
            final_answer = "Unable to determine answer"
        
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
        print(f"  Tree exploration ratio: {unique_regions / max(1, len(mcts_steps)):.2f}")
        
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
        print("VIGORL DEMO: NORMAL vs MCTS COMPARISON (Real Inference)")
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
            'image_path': image_path,
            'question': question,
            'normal': {
                'steps': len(normal_traj.steps),
                'unique_regions': normal_regions,
                'answer': normal_traj.final_answer,
                'chain_of_thought': [
                    {
                        'step': i + 1,
                        'reasoning': step.text,
                        'grounded_coordinates': {'x': step.coordinates[0], 'y': step.coordinates[1]}
                    }
                    for i, step in enumerate(normal_traj.steps)
                ]
            },
            'mcts': {
                'steps': len(mcts_traj.steps),
                'unique_regions': mcts_regions,
                'answer': mcts_traj.final_answer,
                'chain_of_thought': [
                    {
                        'step': i + 1,
                        'reasoning': step.text,
                        'grounded_coordinates': {'x': step.coordinates[0], 'y': step.coordinates[1]}
                    }
                    for i, step in enumerate(mcts_traj.steps)
                ]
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
            normal_correct = normal_traj.final_answer.lower().strip() == ground_truth.lower().strip()
            mcts_correct = mcts_traj.final_answer.lower().strip() == ground_truth.lower().strip()
            print(f"\nAccuracy (Ground Truth: {ground_truth}):")
            print(f"  Normal: {'CORRECT' if normal_correct else 'INCORRECT'}")
            print(f"  MCTS:   {'CORRECT' if mcts_correct else 'INCORRECT'}")
            comparison['ground_truth'] = ground_truth
        
        # Key insights from the paper
        print(f"\nKey Insights (from ViGoRL paper):")
        if normal_regions > 0:
            print(f"  • MCTS explores {mcts_regions/max(1, normal_regions):.1f}x more regions")
        print(f"  • MCTS enables visual verification and backtracking")
        print(f"  • MCTS generates more diverse reasoning paths")
        print(f"  • On SAT-2, MCTS achieved 96% accuracy (vs ~61% base)")
        
        return comparison


def main():
    """
    Main demo function showing usage with real inference.
    """
    # Check if transformers is available
    if not TRANSFORMERS_AVAILABLE:
        print("ERROR: transformers library not installed.")
        print("Please install with: pip install transformers accelerate")
        return
    
    # Initialize demo with real model
    print("Initializing ViGoRL Demo with Real Inference...")
    # Using Qwen 2.5 VL 3B Instruct as requested
    demo = ViGoRLDemoReal(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        load_model=True
    )
    
    # Example spatial reasoning question (from SAT-2 dataset style)
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    example_image = os.path.join(script_dir, "kitchen_2_image.jpg")
    example_question = "Are the baskets next to the wooden spoons?"
    ground_truth = "Yes"
    
    # Check if image exists
    if not os.path.exists(example_image):
        print(f"\nWarning: Image {example_image} not found.")
        print("Please provide a valid image path.")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Script directory: {script_dir}")
        print(f"Looking for image at: {example_image}")
        return
    
    # Run comparison
    print("\n" + "="*70)
    print("Starting comparison with real model inference...")
    print("="*70)
    
    results = demo.compare_rollouts(
        image_path=example_image,
        question=example_question,
        ground_truth=ground_truth
    )
    
    # Save results
    output_file = "rollout_comparison_real.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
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

