import random
import time
from typing import Dict
import numpy as np
import pygame
from utility import play_q_table
from cat_env import make_env
#############################################################################
# TODO: YOU MAY ADD ADDITIONAL IMPORTS OR FUNCTIONS HERE.                   #
#############################################################################




#############################################################################
# END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
#############################################################################

def train_bot(cat_name, render: int = -1):
    env = make_env(cat_type=cat_name)
    
    # Initialize Q-table with all possible states (0-9999)
    # Initially, all action values are zero.
    q_table: Dict[int, np.ndarray] = {
        state: np.zeros(env.action_space.n) for state in range(10000)
    }

    # Training hyperparameters
    episodes = 5000 # Training is capped at 5000 episodes for this project
    
    #############################################################################
    # TODO: YOU MAY DECLARE OTHER VARIABLES AND PERFORM INITIALIZATIONS HERE.   #
    #############################################################################
    # Hint: You may want to declare variables for the hyperparameters of the    #
    # training process such as learning rate, exploration rate, etc.            #
    #############################################################################
    
    learning_rate = 0.2
    discount_factor = 0.99
    exploration_prob = 1.0  # Start with high exploration
    exploration_decay = 0.9992  # Decay exploration over time
    min_exploration = 0.05  # Minimum exploration rate
    
    n_actions = env.action_space.n 
    




    
    #############################################################################
    # END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
    #############################################################################
    
    for ep in range(1, episodes + 1):
        ##############################################################################
        # TODO: IMPLEMENT THE Q-LEARNING TRAINING LOOP HERE.                         #
        ##############################################################################
        # Hint: These are the general steps you must implement for each episode.     #
        # 1. Reset the environment to start a new episode.                           #
        # 2. Decide whether to explore or exploit.                                   #
        # 3. Take the action and observe the next state.                             #
        # 4. Since this environment doesn't give rewards, compute reward manually    #
        # 5. Update the Q-table accordingly based on agent's rewards.                #
        ############################################################################## 
        # Reset environment for new episode
        state_int = env.reset()[0]  # env.reset() returns (obs, info)
        current_state = state_int
        prev_state = 0
        done = False
        max_steps = 100  # Limit steps per episode
        steps = 0
        
        # Run episode until cat is caught or max steps reached
        while not done and steps < max_steps:
            # Epsilon-greedy action selection
            if random.random() < exploration_prob:
                # Explore: choose random action
                action = random.randint(0, n_actions - 1)
            else:
                # Exploit: choose best action from Q-table
                action = np.argmax(q_table[current_state])
            
            # Take action in environment
            next_state_int, env_reward, terminated, truncated, info = env.step(action)
            
            # Initialize Q-table entry for next state if needed
            if next_state_int not in q_table:
                q_table[next_state_int] = np.zeros(n_actions)
            
            # Decode positions from the integer state
            # Format: agent_row * 1000 + agent_col * 100 + cat_row * 10 + cat_col
            agent_row = current_state // 1000
            agent_col = (current_state % 1000) // 100
            cat_row = (current_state % 100) // 10
            cat_col = current_state % 10
            
            next_agent_row = next_state_int // 1000
            next_agent_col = (next_state_int % 1000) // 100
            next_cat_row = (next_state_int % 100) // 10
            next_cat_col = next_state_int % 10
            
            # Compute reward
            step_reward = 0
            
            # Check if cat is caught (agent and cat at same position)
            if next_agent_row == next_cat_row and next_agent_col == next_cat_col:
                step_reward = 100.0  # Large positive reward for catching cat
                print("success")
                done = True
            else:
                # Calculate Manhattan distance to cat
                current_distance = abs(agent_row - cat_row) + abs(agent_col - cat_col)
                next_distance = abs(next_agent_row - next_cat_row) + abs(next_agent_col - next_cat_col)
                
                # Reward getting closer to the cat
                if next_distance < current_distance:
                    step_reward = 1.0  # Reward for getting closer
                if next_distance > current_distance:
                    step_reward = -1.0  # Penalty for moving away  
                if prev_state == next_state_int:
                    step_reward = -0.5  # Small penalty for neutral moves
                if current_state == next_state_int:
                    step_reward = -0.3
            
            # Q-learning update
            best_next_action = np.argmax(q_table[next_state_int])
            td_target = step_reward + discount_factor * q_table[next_state_int][best_next_action]
            td_error = td_target - q_table[current_state][action]
            q_table[current_state][action] += learning_rate * td_error
            
            # Move to next state
            prev_state = current_state
            current_state = next_state_int
            steps += 1
            
            # Check if episode is done
            if terminated or truncated:
                done = True
        
        # Decay exploration rate
        exploration_prob = max(min_exploration, exploration_prob * exploration_decay)
        
        
        #############################################################################
        # END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
        #############################################################################

        # If rendering is enabled, play an episode every 'render' episodes
        if render != -1 and (ep == 1 or ep % render == 0):
            viz_env = make_env(cat_type=cat_name)
            play_q_table(viz_env, q_table, max_steps=100, move_delay=0.02, window_title=f"{cat_name}: Training Episode {ep}/{episodes}")
            print('episode', ep)

    return q_table