# training.py

import os
import random
from typing import List

from model import Model
from tictactoe import TicTacToe


def is_board_full(game_state: List[float]) -> bool:
    """
    TicTacToe-specific: first 9 bits = current player, second 9 bits = opponent.
    A cell is empty if both bits are 0. Board is full if no cell is empty.
    """
    curr = game_state[0:9]
    opp = game_state[9:18]
    for i in range(9):
        if curr[i] == 0.0 and opp[i] == 0.0:
            return False
    return True


def main() -> None:
    os.makedirs("models", exist_ok=True)

    # Create a few models with different random initial networks
    NUM_MODELS = 4
    models: List[Model] = [Model(TicTacToe, 64) for _ in range(NUM_MODELS)]

    wins = 0
    loss = 0
    draw = 0
    
    try:
        while True:
            # New game
            game = TicTacToe.new_game()

            # Reset episode memory for all models
            for m in models:
                m.reset_episode()

            # Pick two distinct models to play
            idx_a, idx_b = random.sample(range(NUM_MODELS), 2)
            players = [models[idx_a], models[idx_b]]

            turn = 0
            learning = (wins+draw+loss) % 1000 != 0

            # Play until win or draw
            while True:
                current_player = players[turn]
                idx=current_player.make_move(game, learning=learning)

                if not learning:
                    print(idx)
                    game.pretty_print()
                score = float(game.score())
                full = is_board_full(game.game_state)

                if abs(score) == 1.0 or full:
                    # Game over
                    if score > 0.0:
                        wins += 1
                    elif score < 0.0:
                        loss += 1
                    else:
                        draw += 1
                    players[turn].train(score)
                    players[1-turn].train(-score)
                    
                    if (wins+loss+draw) % 100 == 0:
                        print((wins,draw,loss), flush=True)
                    break

                # Switch player
                turn = 1 - turn
                
    except KeyboardInterrupt:
        # On Ctrl-C, save all models quietly
        for i, m in enumerate(models):
            path = os.path.join("models", f"model_{i}.pt")
            m.save(path)


if __name__ == "__main__":
    main()
