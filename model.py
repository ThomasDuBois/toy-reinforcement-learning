from __future__ import annotations
from typing import Optional, Sequence, Type, List, Tuple, Dict, Any, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Type alias for a single recorded step: (state, action_idx, value_before_move)
EpisodeStep = Tuple[Sequence[float], int, float]

# Type alias for a batch item: (state_tensor, action_tensor, target_tensor, weight_tensor)
TrainingData = Tuple[Tensor, Tensor, Tensor, Tensor]


class _Net(nn.Module):
    """
    MLP:
      input_dim  = game_cls.states + 1
      output_dim = game_cls.moves + 1
    First `moves` outputs -> policy logits
    Last output          -> value logit
    """
    def __init__(self, input_dim: int, moves: int, hidden: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        #self.fc3 = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, moves + 1)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        #h = torch.relu(self.fc3(h))
        return self.fc_out(h)  # (B, moves + 1)


class Model:
    """
    Monte Carlo policy gradient + value regression with:
    1. Blended (Value-change) and (Discounted-Return) rewards.
    2. Batch training for parallelization.
    3. Entropy regularization for stable learning and exploration.
    """

    def __init__(
        self,
        game_cls: Type,
        hidden: int = 16,
        weights_path: Optional[str] = None,
        lr: float = 1e-3,
        value_coef: float = 1.0,
        entropy_coef: float = 0.01, # New: Encourages exploration/diverse policy
        temperature: float = 0.5,
        gamma: float = 0.95, # Discount factor for final outcome (reduced from 0.99 for faster learning)
        lambda_mix: float = 0.7, # Weight for Value-change vs Return (higher for more TD-like stability)
        device: Optional[str] = None,
    ) -> None:
        self.game_cls = game_cls
        self.states = int(game_cls.states)+1
        self.moves = int(game_cls.moves)
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.temperature = temperature
        self.gamma = gamma
        self.lambda_mix = lambda_mix 

        # Choose device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.net = _Net(self.states, self.moves, hidden).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)

        # Episode buffer of (state, action_idx, value_before_move) for THIS model
        self._episode: List[EpisodeStep] = []
        
        # Batch buffer for all games awaiting training: (state, action_idx, target, weight)
        self._training_batch_data: List[TrainingData] = [] 

        if weights_path is not None:
            self.load(weights_path)

    # ---------------------------------------------------------------
    # Utilities (unchanged)
    # ---------------------------------------------------------------
    # In _state_to_tensor method of Model:
    def _state_to_tensor(self, game_state: Sequence[float]) -> Tensor:
    
        # 1. Convert the input sequence to a PyTorch tensor
        # This step is the most reliable way to handle the Sequence[float] input.
        x_state = torch.tensor(game_state, dtype=torch.float32, device=self.device)
        
        # 2. Add batch dimension if it's a single state (1D)
        # The output of this function should always be 2D: (Batch_Size, Features)
        if x_state.ndim == 1:
            x_state = x_state.unsqueeze(0)  # (1, N_states)
        
        # 3. Create the bias feature tensor (a column of ones)
        batch_size = x_state.size(0)
        x_bias = torch.ones(batch_size, 1, dtype=torch.float32, device=self.device)
        
        # 4. Concatenate the state features and the bias feature along the feature dimension (dim=1)
        x = torch.cat([x_state, x_bias], dim=1) 
        
        return x # (B, N_states + 1)

    @torch.no_grad()
    def predict(self, game_state: Sequence[float]) -> tuple[list[float], float]:
        """
        Inference-only: (move_scores, value)
        """
        self.net.eval()
        x = self._state_to_tensor(game_state)
        out = self.net(x)[0]  # (moves+1,)
        policy_logits = out[:-1]
        value_logit = out[-1]
        move_scores = torch.sigmoid(policy_logits)
        value = torch.tanh(value_logit)
        return move_scores.cpu().tolist(), float(value.cpu().item())

    # ---------------------------------------------------------------
    # Acting + learning (make_move is unchanged)
    # ---------------------------------------------------------------
    @torch.no_grad()
    def make_move(self, game, learning: bool = True) -> None:
        """
        One step for THIS model: observes state, predicts V(s), samples/chooses action,
        applies move, and records (s, a, V(s)).
        """
        state_before = list(game.game_state)
        
        # Get predictions (policy logits and value estimate)
        x = self._state_to_tensor(state_before)
        self.net.eval()
        out = self.net(x)[0]  # (moves+1,)
        policy_logits = out[:-1]  # (moves,)
        value_logit = out[-1]
        value_before = float(torch.tanh(value_logit).cpu().item())

        if learning:
            # Softmax sampling with temperature
            logits = policy_logits / max(self.temperature, 1e-6)
            probs = torch.softmax(logits, dim=0)
            action_idx = int(torch.multinomial(probs, num_samples=1).item())
        else:
            # Greedy choice at eval time
            action_idx = int(torch.argmax(policy_logits).item())
        
        # One-hot actions for the game
        actions = [0.0] * self.moves
        actions[action_idx] = 1.0
        game.move(actions)

        if learning:
            # Record this step for this model: (state, action_idx, value_before)
            self._episode.append((state_before, action_idx, value_before))
        return policy_logits, value_logit
            
    def add_to_batch(self, R: float, illegal_move: Optional[int] = None) -> None:
        """
        Calculates targets and weights and adds them to the global training batch.
        
        R: +1 for a win, 0 for a tie, -1 for a loss. (IGNORED in this mode)
        illegal_move: The index of the move that was illegal, if any (only for the last move).
        
        *** Refactored to penalize ONLY the illegal move. ***
        """
        if not self._episode:
            return

        self.net.train()
    
        N = len(self._episode)
        
        states = [s for (s, _, _) in self._episode]
        actions_idx = [a for (_, a, _) in self._episode]
        
        # --- 1. Calculate Targets T_j (Policy Advantage) ---
        
        # Initialize targets (which represent the Advantage/Reward) to 0.0 for all steps.
        # This ensures legal moves get neither positive nor negative reinforcement.
        # We use a tensor for targets T_j (Advantage in Policy Loss, Target in Value Loss)
        REWARD_FOR_LEGAL_STEP = 0.2
        targets = torch.full((N,), REWARD_FOR_LEGAL_STEP, dtype=torch.float32, device=self.device)
        
        # --- 2. Calculate Weights W_j and Apply Penalty ---
        
        # Weights start uniform (1.0).
        weights = torch.ones(N, dtype=torch.float32, device=self.device)
        
        # Handle the illegal move at the final step (N-1)
        if illegal_move and N > 0:
            # Policy Target: Set the advantage/reward for the illegal move to -1.0.
            # The Policy Loss (which is -W * A * log(p)) will become positive,
            # driving the probability p of that action down.
            targets[N - 1] = -1.0 
        else:
            if R > 0:
                targets[N - 1] += .5
                targets[N - 2] += .3
                targets[N - 3] += .2
            elif R < 0:
                targets[N - 1] -= .4
                targets[N - 2] -= .2
            
        # Normalize weights to sum to 1 (optional but safe practice)
        weights = weights / weights.sum()
        
        # --- 3. Prepare Data for Batch ---
        
        x_batch = self._state_to_tensor(states)
        actions_tensor = torch.tensor(actions_idx, dtype=torch.long, device=self.device)
        
        # Append to the batch list
        self._training_batch_data.append((x_batch, actions_tensor, targets.detach(), weights.detach()))
        
        # Clear the episode buffer for the next game
        self._episode.clear()

    def train_batch(self):
        """
        Performs a single training step on all accumulated episode data.
        """
        if not self._training_batch_data:
            return 
        
        # 1. Concatenate all data
        all_states = torch.cat([d[0] for d in self._training_batch_data], dim=0) # (Total_N, states)
        all_actions = torch.cat([d[1] for d in self._training_batch_data], dim=0) # (Total_N,)
        all_targets = torch.cat([d[2] for d in self._training_batch_data], dim=0) # (Total_N,)
        all_weights = torch.cat([d[3] for d in self._training_batch_data], dim=0) # (Total_N,)
        
        Total_N = all_states.size(0)

        # 2. Forward pass for the entire batch
        self.net.train()
        out_batch = self.net(all_states)                  # (Total_N, moves+1)
        logits_batch = out_batch[:, :self.moves]          # (Total_N, moves)
        value_logits = out_batch[:, self.moves]           # (Total_N,)
        values = torch.tanh(value_logits)                 # (Total_N,)

        # 3. Calculate Losses
        
        # --- Value Loss ---
        value_loss = (all_weights * (values - all_targets).pow(2)).mean()

        # --- Policy Loss with Entropy Regularization ---
        
        log_probs_batch = F.log_softmax(logits_batch, dim=1) # (Total_N, moves)
        
        # 3a. Chosen action log probability
        chosen_logp = log_probs_batch[
            torch.arange(Total_N, device=self.device),
            all_actions,
        ]  # (Total_N,)
        
        # 3b. Advantage A_j = T_j - V(s_j)
        # Note: The target T_j already incorporates the logic for illegal moves.
        advantage = all_targets - values.detach()

        # Policy loss: weighted REINFORCE
        policy_loss = -(all_weights * (advantage * chosen_logp)).mean()
        
        # 3c. Entropy Loss (The "Legal Move Bonus" / Exploration term)
        # H = - sum(p * log(p)). We want to MAXIMIZE H, so we use -H in the loss.
        probs_batch = torch.exp(log_probs_batch)
        entropy = -(probs_batch * log_probs_batch).sum(dim=1).mean()
        entropy_loss = -self.entropy_coef * entropy
        
        # Total Loss
        loss = self.value_coef * value_loss + policy_loss + entropy_loss

        # 4. Optimization Step
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        # 5. Clear the batch buffer
        self._training_batch_data.clear()

    def reset_episode(self) -> None:
        """Clear episode memory. Call this before starting a new game."""
        self._episode.clear()

    # ---------------------------------------------------------------
    # Save / load (unchanged)
    # ---------------------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "state_dict": self.net.state_dict(),
            "states": self.states,
            "moves": self.moves,
        }
        torch.save(data, path)
        
    def load(self, path: str) -> None:
        data = torch.load(path, map_location=self.device)
        state_dict = data.get("state_dict", data)
        self.net.load_state_dict(state_dict)
