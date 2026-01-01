"""
Inference script for testing the trained policy network.
Runs the robot simulation with the trained model.
"""

import torch
import numpy as np
import gymnasium as gym
from policy import PolicyNetwork


def run_inference(num_episodes=5, render=True, model_path='trained_policy.pth'):
    """
    Run inference with the trained policy.
    
    Args:
        num_episodes: Number of episodes to run
        render: Whether to render the environment
        model_path: Path to the saved model
    """
    # Create environment with appropriate render mode
    render_mode = 'human' if render else None
    try:
        env = gym.make('CartPole-v1', render_mode=render_mode)
    except Exception as e:
        if 'pygame' in str(e) or 'DependencyNotInstalled' in str(type(e).__name__):
            print("Warning: pygame not installed. Rendering disabled.")
            print("To enable rendering, install: pip install 'gymnasium[classic-control]'")
            render_mode = None
            env = gym.make('CartPole-v1', render_mode=None)
        else:
            raise
    
    # Get state and action dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize policy network
    policy = PolicyNetwork(state_dim=state_dim, action_dim=action_dim)
    
    # Load trained weights
    try:
        policy.load_state_dict(torch.load(model_path))
        policy.eval()  # Set to evaluation mode
        print(f"Model loaded from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found!")
        print("Please train the model first using: python train.py")
        return
    
    print(f"\nRunning inference for {num_episodes} episodes...")
    print("-" * 50)
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        while not done:
            if render:
                env.render()
            
            # Get action from policy (using best action, not sampling)
            action, _ = policy.get_action(state, training=False)
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step_count += 1
            
            # CartPole-v1 is solved when average reward >= 195 over 100 episodes
            # Single episode can last up to 500 steps
            if step_count >= 500:
                break
        
        episode_rewards.append(total_reward)
        print(f"Episode {episode + 1}: Reward = {total_reward}, Steps = {step_count}")
    
    env.close()
    
    avg_reward = np.mean(episode_rewards)
    print("-" * 50)
    print(f"Average reward over {num_episodes} episodes: {avg_reward:.2f}")
    print(f"Max reward: {max(episode_rewards)}")
    print(f"Min reward: {min(episode_rewards)}")
    
    if avg_reward >= 195:
        print("✓ Robot simulation is performing well! (Solved: avg reward >= 195)")


def analyze_policy(model_path='trained_policy.pth', num_states=10):
    """
    Analyze the policy by showing action probabilities for different states.
    
    Args:
        model_path: Path to the saved model
        num_states: Number of random states to analyze
    """
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    policy = PolicyNetwork(state_dim=state_dim, action_dim=action_dim)
    
    try:
        policy.load_state_dict(torch.load(model_path))
        policy.eval()
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found!")
        return
    
    print("\nPolicy Analysis:")
    print("-" * 50)
    
    for i in range(num_states):
        state, _ = env.reset()
        probs = policy.get_action_probabilities(state)
        action = np.argmax(probs)
        
        print(f"State {i+1}: Cart Position={state[0]:.3f}, "
              f"Cart Velocity={state[1]:.3f}, "
              f"Pole Angle={state[2]:.3f}, "
              f"Pole Velocity={state[3]:.3f}")
        print(f"  Action probabilities: Left={probs[0]:.3f}, Right={probs[1]:.3f}")
        print(f"  Selected action: {'Left' if action == 0 else 'Right'}")
        print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run inference with trained policy')
    parser.add_argument('--episodes', type=int, default=5, 
                       help='Number of episodes to run (default: 5)')
    parser.add_argument('--no-render', action='store_true', 
                       help='Disable rendering (faster)')
    parser.add_argument('--model', type=str, default='trained_policy.pth',
                       help='Path to trained model (default: trained_policy.pth)')
    parser.add_argument('--analyze', action='store_true',
                       help='Analyze policy probabilities for different states')
    
    args = parser.parse_args()
    
    if args.analyze:
        analyze_policy(args.model)
    else:
        run_inference(num_episodes=args.episodes, 
                     render=not args.no_render, 
                     model_path=args.model)


