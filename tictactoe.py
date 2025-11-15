from __future__ import annotations
from typing import Sequence, List
from base_game import BaseGame  # if BaseGame is in another module
import random

class TicTacToe(BaseGame):
    """
    Tic-Tac-Toe on a 3x3 board.

    game_state: length 19, all 0/1
      - [0..8]   : X pieces
      - [9..17]  : O pieces

    moves: length 9
      - Each move corresponds to one of the first 9 state bits.
      - At each turn, we take the index of the maximum move weight.
      - If the chosen move is illegal, the game ends with score = -1.
    """

    moves: int = 9
    states = 18
    # We treat moves as continuous weights, so we don't use binary rounding.
    binary_moves = None

    # internal terminal score: None if game not over yet,
    # otherwise -1, 0, or +1 as per spec.
    _terminal_score: float | None
    _last_player_is_x: bool | None

    def __init__(self, game_state: Sequence[float]) -> None:
        super().__init__(game_state)
        self._terminal_score = None
        self._current_player_is_x = True

    # ---------- Construction ----------

    @classmethod
    def new_game(cls) -> TicTacToeGame:
        """
        Start a fresh game: empty board, X to move.
        """
        state = [0.0] * 18
        return cls(state)

    # ---------- Core game logic ----------

    def _apply_move(self, mapped_actions: Sequence[float]) -> None:
        """
        Apply a move based on the highest-weight action.

        - If move is illegal: terminal score = -1.
        - If move is legal and makes three in a row: terminal score = +1.
        - If board is full and no winner: terminal score = 0.
        - Otherwise, switch turn and continue.
        """
        # If the game is already over, ignore further moves.
        if self._terminal_score is not None:
            return

        if len(mapped_actions) != self.moves:
            raise ValueError(f"Expected {self.moves} actions, got {len(mapped_actions)}")

        # Choose index of maximum weight
        pos_indices = [i for i, w in enumerate(mapped_actions) if w > 0]
        pos_weights = [w*w for w in mapped_actions if w > 0]

        if pos_indices:
            # Weighted random choice among only positive-weight moves
            best_idx = random.choices(pos_indices, weights=pos_weights, k=1)[0]
        else:
            # All weights ≤ 0 → pick uniformly at random
            best_idx = random.choice(range(self.moves))

        # Convenience views
        x_bits = self.game_state[0:9]
        o_bits = self.game_state[9:18]

        legal = False

        # X may only act on indices 0..8
        cell = best_idx
        if x_bits[cell] == 0.0 and o_bits[cell] == 0.0:
            # Place X
            self.game_state[cell] = 1.0
            legal = True
 
        if not legal:
            # Illegal move: immediate loss
            self._terminal_score = -1.0
            return

        # Check for win / draw
        if self._check_win():
            self._terminal_score = +1.0
            return

        if self._board_full():
            # Draw: board full, no winner; score is 0 but game is terminal.
            self._terminal_score = 0.0
            return

        # Game continues: flip turn
        self.game_state = self.game_state[9:18]+self.game_state[0:9]
        self._current_player_is_x = not self._current_player_is_x
        
    # ---------- Helpers ----------

    def _check_win(self) -> bool:
        bits = self.game_state[0:9]

        winning_lines = [
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6),
        ]

        for a, b, c in winning_lines:
            if bits[a] == 1.0 and bits[b] == 1.0 and bits[c] == 1.0:
                return True
        return False

    def _board_full(self) -> bool:
        x_bits = self.game_state[0:9]
        o_bits = self.game_state[9:18]
        for i in range(9):
            if x_bits[i] == 0.0 and o_bits[i] == 0.0:
                return False
        return True

    # ---------- Scoring ----------

    def score(self) -> float:
        """
        +1 if the player who just moved has won.
        -1 if the last move was illegal.
         0 if the board is full and no one wins, or if the game is still ongoing.
        """
        return self._terminal_score if self._terminal_score is not None else 0.0

    def score_hint(self) -> float:
        """
        Just uses the exact score for now.
        """
        return self.score()

    def pretty_print(self) -> None:
        """
        Draws the TicTacToe board in a human-friendly way.
        . = empty
        """
        X = 'X' if self._current_player_is_x else "O"
        O = 'O' if self._current_player_is_x else "X"
        x_bits = self.game_state[0:9]
        o_bits = self.game_state[9:18]

        def cell(i):
            if x_bits[i] == 1.0:
                return X
            if o_bits[i] == 1.0:
                return O
            return "."

        print("TicTacToe")
        print("Turn:", "X" if self._current_player_is_x else "O")
        print()

        for row in range(3):
            print(" ".join(cell(row * 3 + col) for col in range(3)))

        print()
        print("Score:", self.score())
        print("Hint :", self.score_hint())
