"""
Policy Network for Robot Simulation
A simple neural network that learns to control a robot (cart-pole system)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNetwork(nn.Module):
    """
    Policy network that maps observations to action probabilities.
    Uses a simple feedforward neural network.
    """
    
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        """
        Initialize the policy network.
        
        Args:
            state_dim: Dimension of the state/observation space
            action_dim: Number of possible actions
            hidden_dim: Number of neurons in the hidden layer
        """
        super(PolicyNetwork, self).__init__()
        
        # Define the neural network layers
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state):
        """
        Forward pass through the network.
        
        Args:
            state: Current state/observation
            
        Returns:
            Action probabilities (logits)
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        return action_logits
    
    def get_action(self, state, training=True):
        """
        Sample an action from the policy.
        
        Args:
            state: Current state/observation
            training: If True, sample from distribution. If False, take best action.
            
        Returns:
            action: Selected action
            log_prob: Log probability of the selected action
        """
        # Convert state to tensor if it's a numpy array
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).unsqueeze(0)
        
        # Get action logits from the network
        logits = self.forward(state)
        
        # Convert logits to probabilities using softmax
        probs = F.softmax(logits, dim=-1)
        
        if training:
            # Sample an action from the probability distribution
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob
        else:
            # For inference, take the action with highest probability
            action = torch.argmax(probs, dim=-1)
            return action.item(), torch.log(probs[0][action])
    
    def get_action_probabilities(self, state):
        """
        Get action probabilities for a given state (useful for visualization).
        
        Args:
            state: Current state/observation
            
        Returns:
            Action probabilities as a numpy array
        """
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).unsqueeze(0)
        
        logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        return probs.detach().numpy()[0]






