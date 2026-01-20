"""
MCTS Implementation for ViGoRL

Monte Carlo Tree Search for generating diverse, visually-grounded reasoning trajectories.
Based on the ViGoRL paper methodology.
"""

import math
import random
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class MCTSNode:
    """Node in the MCTS tree"""
    reasoning_step: Optional[Tuple[str, Tuple[int, int]]] = None  # (text, (x, y))
    parent: Optional['MCTSNode'] = None
    children: List['MCTSNode'] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    total_value: float = 0.0
    depth: int = 0
    is_terminal: bool = False
    trajectory: List[Tuple[str, Tuple[int, int]]] = field(default_factory=list)  # Full path to this node


class MCTS:
    """
    Monte Carlo Tree Search for visual reasoning.
    
    Implements UCB-based tree search to explore diverse reasoning paths
    with spatial grounding.
    """
    
    def __init__(self,
                 cpuct: float = 2.0,
                 max_depth: int = 10,
                 simulations: int = 20,
                 children_per_expansion: int = 3,
                 rollouts_per_node: int = 2):
        """
        Initialize MCTS.
        
        Args:
            cpuct: Exploration constant for UCB
            max_depth: Maximum tree depth
            simulations: Number of MCTS simulations
            children_per_expansion: Number of children to expand per node
            rollouts_per_node: Number of rollouts per node
        """
        self.cpuct = cpuct
        self.max_depth = max_depth
        self.simulations = simulations
        self.children_per_expansion = children_per_expansion
        self.rollouts_per_node = rollouts_per_node
        
    def ucb_score(self, node: MCTSNode) -> float:
        """
        Calculate UCB score for node selection.
        
        Args:
            node: The node to score
            
        Returns:
            UCB score
        """
        if node.visits == 0:
            return float('inf')
        
        exploitation = node.value
        exploration = self.cpuct * math.sqrt(
            math.log(node.parent.visits) / node.visits
        ) if node.parent else 0.0
        
        return exploitation + exploration
    
    def select(self, root: MCTSNode) -> MCTSNode:
        """
        Select a leaf node using UCB.
        
        Args:
            root: Root of the tree
            
        Returns:
            Selected leaf node
        """
        current = root
        
        while current.children and not current.is_terminal:
            # Select child with highest UCB score
            best_child = max(current.children, key=self.ucb_score)
            current = best_child
            
        return current
    
    def expand(self, node: MCTSNode, 
               candidate_steps: List[Tuple[str, Tuple[int, int]]]) -> List[MCTSNode]:
        """
        Expand a node by creating children from candidate reasoning steps.
        
        Args:
            node: Node to expand
            candidate_steps: List of (text, (x, y)) reasoning steps
            
        Returns:
            List of new child nodes
        """
        if node.depth >= self.max_depth:
            node.is_terminal = True
            return []
        
        # Sample children_per_expansion candidates
        num_children = min(self.children_per_expansion, len(candidate_steps))
        selected_steps = random.sample(candidate_steps, num_children)
        
        children = []
        for step_text, coords in selected_steps:
            child = MCTSNode(
                reasoning_step=(step_text, coords),
                parent=node,
                depth=node.depth + 1,
                trajectory=node.trajectory + [(step_text, coords)]
            )
            children.append(child)
            node.children.append(child)
        
        return children
    
    def simulate(self, node: MCTSNode, 
                 rollout_fn) -> float:
        """
        Simulate a rollout from a node to estimate value.
        
        Args:
            node: Starting node
            rollout_fn: Function that performs rollout and returns reward
            
        Returns:
            Estimated value/reward
        """
        # Perform multiple rollouts and average
        rewards = []
        for _ in range(self.rollouts_per_node):
            reward = rollout_fn(node.trajectory)
            rewards.append(reward)
        
        return sum(rewards) / len(rewards) if rewards else 0.0
    
    def backpropagate(self, node: MCTSNode, value: float):
        """
        Backpropagate value up the tree.
        
        Args:
            node: Node to start backpropagation from
            value: Value to propagate
        """
        current = node
        while current is not None:
            current.visits += 1
            current.total_value += value
            current.value = current.total_value / current.visits
            current = current.parent
    
    def search(self, 
               root: MCTSNode,
               generate_candidates_fn,
               rollout_fn,
               terminal_fn) -> MCTSNode:
        """
        Perform MCTS search.
        
        Args:
            root: Root node
            generate_candidates_fn: Function to generate candidate reasoning steps
            rollout_fn: Function to perform rollout and return reward
            terminal_fn: Function to check if trajectory is terminal
            
        Returns:
            Best node found
        """
        for sim in range(self.simulations):
            # Selection
            leaf = self.select(root)
            
            # Check if terminal
            if terminal_fn(leaf.trajectory):
                leaf.is_terminal = True
                # Evaluate terminal state
                value = rollout_fn(leaf.trajectory)
                self.backpropagate(leaf, value)
                continue
            
            # Expansion
            candidate_steps = generate_candidates_fn(leaf.trajectory)
            if not candidate_steps:
                leaf.is_terminal = True
                value = rollout_fn(leaf.trajectory)
                self.backpropagate(leaf, value)
                continue
            
            children = self.expand(leaf, candidate_steps)
            
            # Simulation and backpropagation for each child
            for child in children:
                value = self.simulate(child, rollout_fn)
                self.backpropagate(child, value)
        
        # Return best child (most visited)
        if root.children:
            best_child = max(root.children, key=lambda n: n.visits)
            return best_child
        
        return root
    
    def get_best_trajectory(self, root: MCTSNode) -> List[Tuple[str, Tuple[int, int]]]:
        """
        Extract best trajectory by following most visited path.
        
        Args:
            root: Root node
            
        Returns:
            List of (text, (x, y)) reasoning steps
        """
        trajectory = []
        current = root
        
        while current.children:
            # Select most visited child
            best_child = max(current.children, key=lambda n: n.visits)
            if best_child.reasoning_step:
                trajectory.append(best_child.reasoning_step)
            current = best_child
        
        return trajectory

