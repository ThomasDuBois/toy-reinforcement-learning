# model.py

from __future__ import annotations
from typing import Optional, Sequence, Type, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class _Net(nn.Module):
    """
    MLP:
      input_dim  = game_cls.states
      output_dim = game_cls.moves + 1
    First `moves` outputs -> policy logits
    Last output           -> value logit (unused for now)
    """
    def __init__(self, input_dim: int, moves: int, hidden: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, moves + 1)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        h = torch.relu(self.fc3(h))
        return self.fc_out(h)  # (B, moves + 1)

class Model:
    """
    Monte Carlo policy gradient + value regression with exponentially decaying
    weights back through this model's moves in the game.

    - On each of THIS model's turns, store (state, action_idx) in _episode.
    - When the game ends with result R for THIS player:
        * Let the episode have N steps (for this player).
        * For step j in [0..N-1] (chronological):
              distance_from_end = N - 1 - j
              weight_j = (2/3)^distance_from_end
          Then:
              value_loss  +=   weight_j * (V(s_j) - R)^2
              policy_loss += - weight_j * A_j * log_prob(a_j | s_j),
              where:
                  A_j = R - V(s_j) for wins/losses,
                  A_j = 0 for ties (R = 0), so policy is unchanged on ties.
    """

    def __init__(
        self,
        game_cls: Type,
        hidden: int = 16,
        weights_path: Optional[str] = None,
        lr: float = 1e-3,
        value_coef: float = 1.0,
        temperature: float = 1.0,
        device: Optional[str] = None,
    ) -> None:
        self.game_cls = game_cls
        self.states = int(game_cls.states)
        self.moves = int(game_cls.moves)
        self.value_coef = value_coef
        self.temperature = temperature

        # Choose device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.net = _Net(self.states, self.moves, hidden).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)

        # Episode buffer of (state, action_idx) for THIS model
        self._episode: List[Tuple[Sequence[float], int]] = []

        if weights_path is not None:
            self.load(weights_path)

    # ---------------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------------
    def _state_to_tensor(self, game_state: Sequence[float]) -> Tensor:
        x = torch.tensor(game_state, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)  # (1, states)
        return x

    @torch.no_grad()
    def predict(self, game_state: Sequence[float]) -> tuple[list[float], float]:
        """
        Inference-only: (move_scores, value)
        move_scores: list length `moves`, each in [0,1] (sigmoid of logits)
        value: float in [-1,1] (tanh of value logit)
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
    # Acting + learning
    # ---------------------------------------------------------------
    def make_move(self, game, learning: bool = True) -> None:
        """
        One step for THIS model:

          - Observe current state s.
          - Sample an action a ~ softmax(policy_logits / temperature).
          - Apply move.
          - Record (s, a) in this model's episode buffer.
          - The actual update happens when the game ends (train(R)).
        """
        state_before = list(game.game_state)

        x = self._state_to_tensor(state_before)
        self.net.eval()
        out = self.net(x)[0]  # (moves+1,)
        policy_logits = out[:-1]   # (moves,)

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
            # Record this step for this model
            self._episode.append((state_before, action_idx))
        return (policy_logits, out[-1])

    def train(self, R):
        """
        Call this once after the game ends, from THIS player's perspective.

        R should be:
          +1 for a win,
           0 for a tie,
          -1 for a loss.
        """
        if self._episode:
            self.net.train()

            N = len(self._episode)
            states = [s for (s, _) in self._episode]
            actions_idx = [a for (_, a) in self._episode]

            # Build exponentially decaying weights: w_j = (2/3)^d,
            # where d = distance_from_end = N-1-j
            weights = []
            for j in range(N):
                d = N - 1 - j
                w = (2.0 / 3.0) ** d
                weights.append(w)
            weights_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)

            # Normalize so the average weight is 1 (stabilizes effective LR)
            weights_tensor = weights_tensor / weights_tensor.mean()

            x_batch = self._state_to_tensor(states)           # (N, states)
            out_batch = self.net(x_batch)                     # (N, moves+1)
            logits_batch = out_batch[:, :self.moves]          # (N, moves)
            value_logits = out_batch[:, self.moves]           # (N,)
            values = torch.tanh(value_logits)                 # (N,)

            log_probs_batch = F.log_softmax(logits_batch, dim=1)  # (N, moves)
            idx_tensor = torch.tensor(actions_idx, dtype=torch.long, device=self.device)
            chosen_logp = log_probs_batch[
                torch.arange(N, device=self.device),
                idx_tensor,
            ]  # (N,)

            R_tensor = torch.tensor(R, dtype=torch.float32, device=self.device)

            # Value loss: weighted MSE toward R
            value_loss = (weights_tensor * (values - R_tensor).pow(2)).mean()

            # Advantage-based policy gradient, preserving "no policy update on ties".
            if float(R) == 0.0:
                # Tie: only train the value function toward 0; policy unchanged
                advantage = torch.zeros_like(values)
            else:
                # Win/loss: advantage = R - V(s), but don't backprop through V
                advantage = R_tensor - values.detach()

            # Policy loss: weighted REINFORCE using the advantage
            policy_loss = -(weights_tensor * (advantage * chosen_logp)).mean()

            loss = self.value_coef * value_loss + policy_loss

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

        # Clear the episode buffer for the next game
        self._episode.clear()

    def reset_episode(self) -> None:
        """
        Clear episode memory. Call this before starting a new game.
        """
        self._episode.clear()

    # ---------------------------------------------------------------
    # Save / load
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
    
