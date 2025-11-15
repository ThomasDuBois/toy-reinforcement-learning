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
        self.fc_out = nn.Linear(hidden, moves + 1)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.fc_out(h)  # (B, moves + 1)


class Model:
    """
    Very simple Monte Carlo policy-gradient model.

    - Net sizes from game_cls.states / game_cls.moves.
    - Outputs:
        first moves -> policy logits
        last        -> value logit (we ignore it for now)

    Training rule:

      * During the game:
          - For each move this model makes, store (state, action_idx).

      * When the game ends and game.score() != 0:
          - Let R = game.score()   (reward from the perspective of the
                                   player who just moved).
          - For every stored (state, action_idx) in this model's episode:
                policy_loss = -R * log_prob(action_idx | state)
            No TD, no value loss.
      * If game.score() == 0 (tie or ongoing): do nothing.

    This matches: "only penalize a loss and benefit a win when the game ends;
    do nothing otherwise".
    """

    def __init__(
        self,
        game_cls: Type,
        weights_path: Optional[str] = None,
        lr: float = 1e-3,
        temperature: float = 1.0,
        device: Optional[str] = None,
    ) -> None:
        self.game_cls = game_cls
        self.states = int(game_cls.states)
        self.moves = int(game_cls.moves)
        self.temperature = temperature

        if device is None:
            device = "cpu"
        self.device = torch.device(device)

        self.net = _Net(self.states, self.moves).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)

        # Per-episode buffer of (state, action_idx) for THIS model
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
        Inference-only: (move_scores, dummy_value)
        move_scores: list length `moves`, each in [0,1] (sigmoid of logits)
        value: float (tanh of value logit), not used for training yet.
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
        One step:

          - Observe current state s.
          - Sample an action a ~ softmax(policy_logits / temperature).
          - Apply move.
          - If learning:
              * store (s, a) in self._episode
              * if game.score() != 0 after the move, perform a Monte Carlo
                REINFORCE update over the whole episode using R = game.score().
        """
        state_before = list(game.game_state)

        x = self._state_to_tensor(state_before)
        out = self.net(x)[0]  # (moves+1,)
        policy_logits = out[:-1]  # (moves,)
        # value_logit = out[-1]   # unused for training

        # Softmax sampling with temperature
        logits = policy_logits / max(self.temperature, 1e-6)
        probs = torch.softmax(logits, dim=0)  # (moves,)

        action_idx = int(torch.multinomial(probs, num_samples=1).item())

        # One-hot actions for the game
        actions = [0.0] * self.moves
        actions[action_idx] = 1.0
        game.move(actions)

        if not learning:
            return

        # Record this step for this model
        self._episode.append((state_before, action_idx))

        # Check if the game has ended
        gscore = float(game.score())  # should be reward for the player who just moved
        if gscore == 0.0:
            # Tie or ongoing -> no training at this step
            return

        # Game ended with a win or a loss for the player who just moved
        R = gscore  # +1 for win, -1 for loss (by contract of BaseGame.score)

        # Monte Carlo REINFORCE over the whole episode for this model
        if self._episode:
            states = [s for (s, _) in self._episode]
            actions_idx = [a for (_, a) in self._episode]

            x_batch = self._state_to_tensor(states)          # (N, states)
            out_batch = self.net(x_batch)                    # (N, moves+1)
            logits_batch = out_batch[:, :self.moves]         # (N, moves)

            log_probs_batch = F.log_softmax(logits_batch, dim=1)  # (N, moves)
            idx_tensor = torch.tensor(actions_idx, dtype=torch.long, device=self.device)
            chosen_logp = log_probs_batch[torch.arange(len(actions_idx), device=self.device), idx_tensor]

            R_tensor = torch.tensor(R, dtype=torch.float32, device=self.device)
            # same R for all steps in this episode
            policy_loss = -R_tensor * chosen_logp.mean()

            self.optim.zero_grad()
            policy_loss.backward()
            self.optim.step()

        # Clear the episode buffer for the next game
        self._episode.clear()
        return probs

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
