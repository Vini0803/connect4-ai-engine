import numpy as np
import random
from collections import deque
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from numba import njit

# Use sempre que possível GPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {DEVICE}")

# Configurações do jogo
ROWS, COLS = 6, 7


@njit
def acoes_permitidas(tab):
    a = []
    for c in range(COLS):
        if tab[0, c] == 0:
            a.append(c)
    return a

@njit
def movimentar(tab, col, jogador):
    novo = tab.copy()
    for r in range(ROWS-1, -1, -1):
        if novo[r, col] == 0:
            novo[r, col] = jogador
            return novo
    return novo

@njit
def verificar_vitoria(tab, jogador):
    # Horizontal
    for r in range(ROWS):
        for c in range(COLS-3):
            if (tab[r,c]==jogador and tab[r,c+1]==jogador and
                tab[r,c+2]==jogador and tab[r,c+3]==jogador):
                return True

    # Vertical
    for r in range(ROWS-3):
        for c in range(COLS):
            if (tab[r,c]==jogador and tab[r+1,c]==jogador and
                tab[r+2,c]==jogador and tab[r+3,c]==jogador):
                return True

    # Diagonal (baixo-direita)
    for r in range(ROWS-3):
        for c in range(COLS-3):
            if (tab[r,c]==jogador and tab[r+1,c+1]==jogador and
                tab[r+2,c+2]==jogador and tab[r+3,c+3]==jogador):
                return True

    # Diagonal (cima-direita)
    for r in range(3, ROWS):
        for c in range(COLS-3):
            if (tab[r,c]==jogador and tab[r-1,c+1]==jogador and
                tab[r-2,c+2]==jogador and tab[r-3,c+3]==jogador):
                return True

    return False

@njit
def fim_jogo(tab):
    """
    Retorna:
    0 = jogo continua
    1 = jogador 1 venceu
    2 = jogador 2 venceu
    3 = empate
    """
    if verificar_vitoria(tab, 1):
        return 1
    if verificar_vitoria(tab, 2):
        return 2
    for c in range(COLS):
        if tab[0, c] == 0:
            return 0
    return 3


def estado_tensor(tab, jogador):
    oponente = 3 - jogador
    s = np.zeros((3, ROWS, COLS), dtype=np.float32)

    s[0] = (tab == jogador)
    s[1] = (tab == oponente)

    centro = COLS // 2
    for c in range(COLS):
        s[2, :, c] = 1.0 - abs(c - centro) / centro

    return torch.tensor(s).unsqueeze(0).to(DEVICE)


class HeuristicNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Entrada: 3 x 6 x 7 = 126 neurônios
        self.fc1 = nn.Linear(3 * 6 * 7, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        # Flatten
        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        # Garante saída entre -1 e 1
        return torch.tanh(x)


def minimax(tab, depth, jogador, alpha, beta, net):
    """
    Implementação de Minimax com poda alpha-beta.
    Retorna: (melhor_valor, melhor_coluna)
    """
    fim = fim_jogo(tab)
    if fim != 0:
        if fim == 3:
            return 0.0, -1
        return (1.0 if fim == jogador else -1.0), -1

    if depth == 0:
        with torch.no_grad():
            return net(estado_tensor(tab, jogador)).item(), -1

    best_val = -1e9
    best_col = -1

    for col in acoes_permitidas(tab):
        novo = movimentar(tab, col, jogador)
        val, _ = minimax(novo, depth-1, 3-jogador, -beta, -alpha, net)
        val = -val

        if val > best_val:
            best_val = val
            best_col = col

        alpha = max(alpha, val)
        if alpha >= beta:
            break

    return best_val, best_col


@njit
def contar_linhas(tab, jogador, k):
    """Conta quantas sequências de k peças o jogador tem no tabuleiro"""
    total = 0

    # Horizontal
    for r in range(ROWS):
        for c in range(COLS-k+1):
            ok = True
            for i in range(k):
                if tab[r, c+i] != jogador:
                    ok = False
                    break
            if ok: total += 1

    # Vertical
    for r in range(ROWS-k+1):
        for c in range(COLS):
            ok = True
            for i in range(k):
                if tab[r+i, c] != jogador:
                    ok = False
                    break
            if ok: total += 1

    # Diagonal (baixo-direita)
    for r in range(ROWS-k+1):
        for c in range(COLS-k+1):
            ok = True
            for i in range(k):
                if tab[r+i, c+i] != jogador:
                    ok = False
                    break
            if ok: total += 1

    # Diagonal (cima-direita)
    for r in range(k-1, ROWS):
        for c in range(COLS-k+1):
            ok = True
            for i in range(k):
                if tab[r-i, c+i] != jogador:
                    ok = False
                    break
            if ok: total += 1

    return total

@njit
def heuristica_linear(tab, jogador):
    """
    Heurística linear simples baseada em contagem de linhas.
    Retorna valor entre -1 e 1.
    """
    oponente = 3 - jogador
    score = 0.0

    # Peso para sequências de 3 peças
    score += 10.0 * contar_linhas(tab, jogador, 3)
    score -= 12.0 * contar_linhas(tab, oponente, 3)

    # Peso para sequências de 2 peças
    score += 2.0 * contar_linhas(tab, jogador, 2)
    score -= 2.0 * contar_linhas(tab, oponente, 2)

    # Bônus para controle do centro
    centro = COLS // 2
    for r in range(ROWS):
        if tab[r, centro] == jogador:
            score += 0.5
        elif tab[r, centro] == oponente:
            score -= 0.5

    return np.tanh(score / 20.0)

def minimax_linear(tab, depth, jogador, alpha, beta):
    """
    Minimax usando heurística linear (sem rede neural).
    Usado para comparação de desempenho.
    """
    fim = fim_jogo(tab)
    if fim != 0:
        if fim == 3:
            return 0.0, -1
        return (1.0 if fim == jogador else -1.0), -1

    if depth == 0:
        return heuristica_linear(tab, jogador), -1

    best_val = -1e9
    best_col = -1

    for col in acoes_permitidas(tab):
        novo = movimentar(tab, col, jogador)
        val, _ = minimax_linear(novo, depth-1, 3-jogador, -beta, -alpha)
        val = -val

        if val > best_val:
            best_val = val
            best_col = col

        alpha = max(alpha, val)
        if alpha >= beta:
            break

    return best_val, best_col


def comparar(net, jogos=50, depth_neural=2, depth_linear=3):
    """
    Compara a rede neural contra a heurística linear.

    - net: rede neural treinada
    - jogos: número de jogos a jogar
    - depth_neural: profundidade do Minimax com rede neural
    - depth_linear: profundidade do Minimax com heurística linear
    """
    stats = {'neural': 0, 'linear': 0, 'empate': 0}

    print(f"\n=== COMPARAÇÃO ===")
    print(f"Jogos: {jogos}")
    print(f"Depth neural: {depth_neural}")
    print(f"Depth linear: {depth_linear}\n")

    for jogo in tqdm(range(jogos), desc="Jogos"):
        tab = np.zeros((ROWS, COLS), dtype=np.int32)
        jogador = 1

        # Alterna quem joga primeiro
        neural_primeiro = (jogo % 2 == 0)

        for _ in range(42):  # Máximo de jogadas possíveis
            # Decide qual agente joga
            if (jogador == 1 and neural_primeiro) or (jogador == 2 and not neural_primeiro):
                # Rede neural joga
                _, col = minimax(tab, depth_neural, jogador, -1e9, 1e9, net)
            else:
                # Heurística linear joga
                _, col = minimax_linear(tab, depth_linear, jogador, -1e9, 1e9)

            tab = movimentar(tab, col, jogador)
            fim = fim_jogo(tab)

            if fim != 0:
                if fim == 3:
                    stats['empate'] += 1
                elif (fim == 1 and neural_primeiro) or (fim == 2 and not neural_primeiro):
                    stats['neural'] += 1
                else:
                    stats['linear'] += 1
                break

            jogador = 3 - jogador

    # Exibe resultados
    print("\n=== RESULTADOS ===")
    total = sum(stats.values())
    for k, v in stats.items():
        print(f"{k.capitalize():10s}: {v:3d} ({100*v/total:.1f}%)")

    if stats['neural'] + stats['linear'] > 0:
        wr = stats['neural'] / (stats['neural'] + stats['linear'])
        print(f"\nWin rate (sem empates): {wr*100:.1f}%")

    return stats


@njit
def rollout(tab, jogador):
    """
    Executa uma simulação aleatória completa a partir do estado.
    Retorna: 1.0 se jogador vence, -1.0 se perde, 0.0 se empata
    """
    tab = tab.copy()
    j = jogador

    while True:
        fim = fim_jogo(tab)
        if fim != 0:
            if fim == 3:
                return 0.0
            return 1.0 if fim == jogador else -1.0

        acoes = acoes_permitidas(tab)
        col = acoes[np.random.randint(len(acoes))]
        tab = movimentar(tab, col, j)
        j = 3 - j

@njit
def mc_value(tab, jogador, n_rollouts):
    """
    Estima o valor do estado usando Monte Carlo.
    Executa n_rollouts simulações e retorna a média dos resultados.
    """
    s = 0.0
    for _ in range(n_rollouts):
        s += rollout(tab, jogador)
    return s / n_rollouts


def treinar(episodios=2000, n_rollouts=12):
    """
    Treina a rede neural usando Monte Carlo Self-Play com replay buffer.

    - episodios: número de jogos para gerar dados
    - n_rollouts: número de simulações MC por estado
    """
    net = HeuristicNet().to(DEVICE)
    opt = optim.Adam(net.parameters(), lr=3e-4)

    buffer = deque(maxlen=6000)

    for ep in tqdm(range(episodios), desc="Treinamento"):
        tab = np.zeros((ROWS, COLS), dtype=np.int32)
        jogador = 1

        for _ in range(42):  # Máximo de jogadas possíveis
            buffer.append((tab.copy(), jogador))

            _, col = minimax(tab, 1, jogador, -1e9, 1e9, net)
            tab = movimentar(tab, col, jogador)

            if fim_jogo(tab) != 0:
                break

            jogador = 3 - jogador

        if len(buffer) < 256:
            continue

        # Treina com batch de amostras do buffer
        batch = random.sample(buffer, 128)
        xs, ys = [], []

        for s, j in batch:
            xs.append(estado_tensor(s, j))
            ys.append(mc_value(s, j, n_rollouts))

        X = torch.cat(xs)
        y = torch.tensor(ys, dtype=torch.float32).unsqueeze(1).to(DEVICE)

        pred = net(X)
        loss = F.smooth_l1_loss(pred, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 200 == 0 and ep > 0:
            print(f"\nEp {ep} | Loss {loss.item():.4f}")

    return net


if __name__ == "__main__":
    # Criar e treinar rede neural
    print("\n=== INICIANDO TREINAMENTO ===")
    net = treinar(episodios=2000, n_rollouts=12)

    # Salvar modelo treinado
    torch.save(net.state_dict(), "mc_jit_heuristic.pth")
    print("\n✅ Modelo salvo em 'mc_jit_heuristic.pth'")

    # Comparar com heurística linear
    net.eval()
    comparar(net, jogos=50, depth_neural=3, depth_linear=3)
