import random
import pickle

class TicTacToeQLearningAgent:
    def __init__(self, alpha=0.5, gamma=0.9, epsilon=1):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.states = []

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon

    def get_state_key(self, board):
        return ''.join(board)

    def choose_action(self, board):
        state_key = self.get_state_key(board)
        if random.uniform(0, 1) < self.epsilon:
            actions = [i for i, v in enumerate(board) if v == ' ']
            return random.choice(actions)
        else:
            state_actions = self.q_table.get(state_key, {})
            max_q = -float('inf')
            best_action = None
            for action in range(9):
                if board[action] == ' ':
                    q = state_actions.get(action, 0)
                    if q > max_q:
                        max_q = q
                        best_action = action
            if best_action is None:
                actions = [i for i, v in enumerate(board) if v == ' ']
                return random.choice(actions)
            return best_action

    def update_q_values(self, reward):
        target = reward
        for state_key, action in reversed(self.states):
            state_actions = self.q_table.setdefault(state_key, {})
            old_q = state_actions.get(action, 0)
            new_q = old_q + self.alpha * (target - old_q)
            state_actions[action] = new_q
            target = new_q * self.gamma
        self.states = []

    def add_state_action(self, board, action):
        self.states.append((self.get_state_key(board.copy()), action))

    def save_q_table(self, filepath='q_table.pkl'):
        with open(filepath, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load_q_table(self, filepath='q_table.pkl'):
        try:
            with open(filepath, 'rb') as f:
                self.q_table = pickle.load(f)
        except FileNotFoundError:
            self.q_table = {}

def check_winner(board):
    lines = [
        [0,1,2],[3,4,5],[6,7,8],
        [0,3,6],[1,4,7],[2,5,8],
        [0,4,8],[2,4,6]
    ]
    for line in lines:
        values = [board[i] for i in line]
        if values[0] != ' ' and values.count(values[0]) == 3:
            return values[0]
    if ' ' not in board:
        return 'Draw'
    return None

def random_move(board):
    empty = [i for i, v in enumerate(board) if v == ' ']
    return random.choice(empty) if empty else None

if __name__ == "__main__":
    agent = TicTacToeQLearningAgent()
    episodes = 100000

    for episode in range(episodes):
        board = [' '] * 9
        turn = 'X'
        agent.states = []

        while True:
            if turn == 'O':
                action = agent.choose_action(board)
                board[action] = 'O'
                agent.add_state_action(board, action)
                winner = check_winner(board)
                if winner:
                    reward = 1 if winner == 'O' else -1 if winner == 'X' else 0.5
                    agent.update_q_values(reward)
                    break
                turn = 'X'
            else:
                action = random_move(board)
                if action is None:
                    agent.update_q_values(0.5)
                    break
                board[action] = 'X'
                winner = check_winner(board)
                if winner:
                    reward = 1 if winner == 'O' else -1 if winner == 'X' else 0.5
                    agent.update_q_values(reward)
                    break
                turn = 'O'

        if episode % 5000 == 0:
            print(f"Episode {episode} completed")

    agent.save_q_table()
    print("Training complete; Q-table saved.")