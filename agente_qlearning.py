from collections import defaultdict
import pickle
import random
import numpy as np
from simulador_f1 import ACCIONES


def _q_valores_iniciales():
    return np.zeros(len(ACCIONES), dtype=np.float64)


class AgenteQLearning:
    """Agente de Aprendizaje por Refuerzo tabular con política epsilon-greedy."""

    def __init__(
        self,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9997,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = defaultdict(_q_valores_iniciales)

    def elegir_accion(self, estado, greedy=False):
        """Elige una acción según epsilon-greedy (o puramente greedy en evaluación)."""
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACCIONES)

        q_vals = self.q_table[estado]
        max_q = np.max(q_vals)
        mejores = [i for i, q in enumerate(q_vals) if q == max_q]
        return random.choice(mejores)

    def aprender(self, estado, accion, recompensa, siguiente_estado, done):
        """Actualiza Q(s, a) usando la regla de Q-Learning."""
        q_actual = self.q_table[estado][accion]
        if done:
            objetivo = recompensa
        else:
            objetivo = recompensa + self.gamma * np.max(self.q_table[siguiente_estado])

        self.q_table[estado][accion] = q_actual + self.alpha * (objetivo - q_actual)

    def decair_epsilon(self):
        """Reduce epsilon exponencialmente hasta epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def guardar(self, ruta="modelo_qlearning.pkl"):
        """Guarda la Q-Table y los hiperparámetros en disco."""
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "q_table": dict(self.q_table),
        }
        with open(ruta, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def cargar(cls, ruta="modelo_qlearning.pkl"):
        """Carga un agente entrenado desde disco."""
        with open(ruta, "rb") as f:
            payload = pickle.load(f)

        agente = cls(
            alpha=payload["alpha"],
            gamma=payload["gamma"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
        )
        agente.q_table.update(payload["q_table"])
        return agente
