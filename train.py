"""
Training script for the robot simulation policy network.
Uses REINFORCE (Policy Gradient) algorithm.
"""

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import gymnasium as gym
from policy import PolicyNetwork


def compute_returns(rewards, gamma=0.99):
    """
    Compute discounted returns for each time step.
    
    Args:
        rewards: List of rewards from an episode
        gamma: Discount factor
        
    Returns:
        Returns: Discounted returns for each time step
    """
    returns = []
    G = 0
    for reward in reversed(rewards):
        G = reward + gamma * G
        returns.insert(0, G)
    return returns


def train_episode(env, policy, optimizer, gamma=0.99):
    """
    Run one training episode and update the policy.
    
    Args:
        env: Gymnasium environment
        policy: Policy network
        optimizer: Optimizer for the policy network
        gamma: Discount factor
        
    Returns:
        episode_reward: Total reward for the episode
        episode_loss: Loss value for the episode
    """
    state, _ = env.reset()
    episode_log_probs = []
    episode_rewards = []
    done = False
    
    # Collect trajectory
    while not done:
        action, log_prob = policy.get_action(state, training=True)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        episode_log_probs.append(log_prob)
        episode_rewards.append(reward)
    
    # Compute returns
    returns = compute_returns(episode_rewards, gamma)
    
    # Normalize returns (helps with training stability)
    returns = torch.FloatTensor(returns)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    
    # Compute policy loss (REINFORCE algorithm)
    policy_loss = []
    for log_prob, G in zip(episode_log_probs, returns):
        policy_loss.append(-log_prob * G)
    
    policy_loss = torch.stack(policy_loss).sum()
    
    # Update policy
    optimizer.zero_grad()
    policy_loss.backward()
    optimizer.step()
    
    episode_reward = sum(episode_rewards)
    episode_loss = policy_loss.item()
    
    return episode_reward, episode_loss


def train(num_episodes=500, learning_rate=0.01, gamma=0.99, render=False):
    """
    Main training function.
    
    Args:
        num_episodes: Number of episodes to train
        learning_rate: Learning rate for the optimizer
        gamma: Discount factor
        render: Whether to render the environment during training
    """
    # Create environment
    env = gym.make('CartPole-v1')
    
    # Get state and action dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize policy network
    policy = PolicyNetwork(state_dim=state_dim, action_dim=action_dim)
    
    # Initialize optimizer
    optimizer = optim.Adam(policy.parameters(), lr=learning_rate)
    
    # Track training progress
    episode_rewards = []
    episode_losses = []
    reward_window = deque(maxlen=100)  # For moving average
    
    print("Starting training...")
    print(f"Environment: CartPole-v1")
    print(f"State dimension: {state_dim}, Action dimension: {action_dim}")
    print(f"Number of episodes: {num_episodes}")
    print("-" * 50)
    
    for episode in range(num_episodes):
        # Train one episode
        reward, loss = train_episode(env, policy, optimizer, gamma)
        
        episode_rewards.append(reward)
        episode_losses.append(loss)
        reward_window.append(reward)
        
        # Print progress every 50 episodes
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(reward_window)
            avg_loss = np.mean(episode_losses[-50:])
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Avg Reward (last 100): {avg_reward:.2f} | "
                  f"Avg Loss (last 50): {avg_loss:.4f}")
    
    env.close()
    
    # Save the trained model
    torch.save(policy.state_dict(), 'trained_policy.pth')
    print("\nTraining complete! Model saved to 'trained_policy.pth'")
    
    # Plot results
    plot_training_results(episode_rewards, episode_losses)
    
    return policy, episode_rewards, episode_losses


def plot_training_results(episode_rewards, episode_losses):
    """
    Plot training rewards and losses over time.
    
    Args:
        episode_rewards: List of rewards for each episode
        episode_losses: List of losses for each episode
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Plot rewards
    ax1.plot(episode_rewards, alpha=0.6, color='blue', label='Episode Reward')
    
    # Plot moving average
    if len(episode_rewards) >= 10:
        window_size = min(50, len(episode_rewards) // 10)
        moving_avg = np.convolve(episode_rewards, 
                                np.ones(window_size)/window_size, 
                                mode='valid')
        ax1.plot(range(window_size-1, len(episode_rewards)), 
                moving_avg, 
                color='red', 
                linewidth=2, 
                label=f'Moving Average ({window_size} episodes)')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Training Progress - Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot losses
    ax2.plot(episode_losses, alpha=0.6, color='green', label='Episode Loss')
    
    # Plot moving average for loss
    if len(episode_losses) >= 10:
        window_size = min(50, len(episode_losses) // 10)
        moving_avg_loss = np.convolve(episode_losses, 
                                     np.ones(window_size)/window_size, 
                                     mode='valid')
        ax2.plot(range(window_size-1, len(episode_losses)), 
                moving_avg_loss, 
                color='orange', 
                linewidth=2, 
                label=f'Moving Average ({window_size} episodes)')
    
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Loss')
    ax2.set_title('Training Progress - Policy Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    print("Training plots saved to 'training_results.png'")
    # Use non-blocking show - plot is already saved
    try:
        plt.show(block=False)
        print("Plot window opened (non-blocking). Close it when ready or continue using terminal.")
    except:
        # If display is not available, just save the file
        plt.close()


if __name__ == "__main__":
    # Training hyperparameters
    NUM_EPISODES = 500
    LEARNING_RATE = 0.01
    GAMMA = 0.99  # Discount factor
    
    # Start training
    train(num_episodes=NUM_EPISODES, 
          learning_rate=LEARNING_RATE, 
          gamma=GAMMA, 
          render=False)


