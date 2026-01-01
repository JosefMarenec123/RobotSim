# Robot Simulation with Gymnasium

A beginner-friendly reinforcement learning project that trains a robot (cart-pole system) to balance using policy gradient methods. The project includes training, inference, and visualization components.

## 🎯 Project Overview

This project implements a **REINFORCE (Policy Gradient)** algorithm to train a neural network policy that learns to control a cart-pole system (a simple robot balancing task). The robot learns to balance a pole on a cart by moving left or right.

## 📁 Project Structure

```
MLproject/
├── policy.py          # Policy network implementation (neural network)
├── train.py           # Training script with loss tracking
├── inference.py       # Inference script for testing trained model
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Policy

Train the robot to learn the balancing task:

```bash
python train.py
```

This will:
- Train the policy network for 500 episodes
- Save the trained model to `trained_policy.pth`
- Display training plots showing rewards and losses over time
- Save the plots to `training_results.png`

### 3. Test the Trained Model

Run inference with the trained policy:

```bash
python inference.py
```

Options:
- `--episodes N`: Run N episodes (default: 5)
- `--no-render`: Disable rendering (faster)
- `--model PATH`: Specify model path (default: trained_policy.pth)
- `--analyze`: Show action probabilities for different states

Examples:
```bash
# Run 10 episodes without rendering
python inference.py --episodes 10 --no-render

# Analyze policy probabilities
python inference.py --analyze
```

## 📊 Understanding the Components

### Policy Network (`policy.py`)

The `PolicyNetwork` class is a neural network that:
- Takes the current state (cart position, velocity, pole angle, pole velocity) as input
- Outputs action probabilities (probability of moving left vs. right)
- Can sample actions during training (exploration)
- Can select the best action during inference (exploitation)

### Training (`train.py`)

The training script:
- Uses the **REINFORCE algorithm** (a policy gradient method)
- Computes **discounted returns** (future rewards) for each action
- Updates the policy to maximize expected rewards
- Tracks and visualizes:
  - **Episode Rewards**: How well the robot performs
  - **Policy Loss**: The loss function being optimized

**Loss Function**: The policy loss is:
```
Loss = -Σ (log_prob(action_t) × return_t)
```
Where `return_t` is the discounted sum of future rewards from time step t.

### Inference (`inference.py`)

The inference script:
- Loads the trained policy
- Runs episodes using the learned policy
- Displays performance metrics
- Can visualize the simulation (with rendering)

## 🔧 Key Concepts

### Reinforcement Learning Basics

1. **State**: The current situation (cart position, velocity, pole angle, etc.)
2. **Action**: What the robot can do (move left or right)
3. **Reward**: Feedback signal (+1 for each step the pole stays balanced)
4. **Policy**: Strategy for choosing actions based on states
5. **Episode**: One complete run of the simulation

### Policy Gradient Method

Instead of learning a value function (Q-learning), we directly learn a policy:
- The policy network outputs probabilities for each action
- We sample actions from these probabilities during training
- We update the network to increase probability of actions that led to high rewards

### Loss Function

The loss function measures how well the policy performed:
- Actions that led to high rewards should have higher probabilities
- We use log probabilities multiplied by returns (future rewards)
- Minimizing this loss (maximizing rewards) improves the policy

## 📈 Expected Results

After training:
- Episode rewards should increase over time (from ~20-30 to 200+)
- The policy loss should decrease and stabilize
- The trained model should achieve average rewards of 195+ over 100 episodes
- The robot should successfully balance the pole for 500 steps (the maximum)

## 🎓 Learning Objectives

By working with this project, you'll learn:
- How to use Gymnasium environments
- How to implement a policy network with PyTorch
- How policy gradient methods work
- How to track and visualize training metrics
- How to run inference with trained models

## 🔍 Customization

You can modify the hyperparameters in `train.py`:

```python
NUM_EPISODES = 500      # Number of training episodes
LEARNING_RATE = 0.01    # Learning rate for optimizer
GAMMA = 0.99            # Discount factor for future rewards
```

You can also modify the network architecture in `policy.py`:

```python
hidden_dim = 128  # Number of neurons in hidden layers
```

## 📝 Notes

- The CartPole-v1 environment is considered "solved" when average reward ≥ 195 over 100 consecutive episodes
- Training may take a few minutes depending on your hardware
- The plots will be displayed and saved automatically after training

## 🤝 Next Steps

To extend this project, you could:
- Try different environments (LunarLander, MountainCar, etc.)
- Implement more advanced algorithms (PPO, A3C, DQN)
- Add more sophisticated network architectures
- Implement experience replay
- Add more detailed logging and visualization

## 📚 Resources

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/)

Happy learning! 🎉






