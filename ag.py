import numpy as np

# ─────────────────────────────────────────────────────────
# Limites por perfil (percentuais mín/máx por classe)
# Ordem: [Renda Fixa, Ações, Fundos]
# ─────────────────────────────────────────────────────────
LIMITES_PERFIL = {
    "Baixo Risco": {   # carteira conservadora
        "Renda Fixa": (0.65, 0.85),
        "Ações":      (0.00, 0.15),
        "Fundos":     (0.10, 0.25),
    },
    "Médio Risco": {   # equilibrada
        "Renda Fixa": (0.45, 0.65),
        "Ações":      (0.10, 0.25),
        "Fundos":     (0.20, 0.35),
    },
    "Alto Risco": {    # exposição a ações, com teto de proteção
        "Renda Fixa": (0.30, 0.50),
        "Ações":      (0.30, 0.50),
        "Fundos":     (0.15, 0.30),
    },
}

LAMBDA_PERFIL = {
    "Baixo Risco": 3.0,   # averso ao risco
    "Médio Risco": 1.5,
    "Alto Risco":  0.5,   # tolera mais volatilidade
}

# Penalidade por violar limites (muito maior que qualquer retorno possível)
PENALIDADE_VIOLACAO = 10.0


# ─────────────────────────────────────────────────────────
# 1. Inicialização da população
#    Cada indivíduo é um vetor [rf, acoes, fundos] que soma 1.
# ─────────────────────────────────────────────────────────
def inicializar_populacao(tamanho, n_ativos=3, rng=None):
    rng = rng or np.random.default_rng()
    pop = rng.dirichlet(np.ones(n_ativos), size=tamanho)  # soma 1 automaticamente
    return pop


# ─────────────────────────────────────────────────────────
# 2. Função de fitness
#    fitness = retorno - lambda*risco - penalidade_de_limites
# ─────────────────────────────────────────────────────────
def fitness(individuo, perfil, classes, retornos, volatilidades):
    retorno = float(np.dot(individuo, retornos))
    risco = float(np.dot(individuo, volatilidades))
    lam = LAMBDA_PERFIL[perfil]

    # Penalidade por violar os limites do perfil
    violacao = 0.0
    for i, classe in enumerate(classes):
        lo, hi = LIMITES_PERFIL[perfil][classe]
        if individuo[i] < lo:
            violacao += lo - individuo[i]
        elif individuo[i] > hi:
            violacao += individuo[i] - hi

    return retorno - lam * risco - PENALIDADE_VIOLACAO * violacao


# ─────────────────────────────────────────────────────────
# 3. Seleção por torneio
# ─────────────────────────────────────────────────────────
def selecao_torneio(pop, fits, k=3, rng=None):
    rng = rng or np.random.default_rng()
    n = len(pop)
    selecionados = []
    for _ in range(n):
        idx = rng.choice(n, size=k, replace=False)
        melhor = idx[np.argmax(fits[idx])]
        selecionados.append(pop[melhor].copy())
    return np.array(selecionados)


# ─────────────────────────────────────────────────────────
# 4. Cruzamento aritmético (com renormalização)
# ─────────────────────────────────────────────────────────
def cruzamento(pai1, pai2, taxa=0.8, rng=None):
    rng = rng or np.random.default_rng()
    if rng.random() > taxa:
        return pai1.copy(), pai2.copy()
    alpha = rng.random()
    filho1 = alpha * pai1 + (1 - alpha) * pai2
    filho2 = alpha * pai2 + (1 - alpha) * pai1
    return filho1, filho2


# ─────────────────────────────────────────────────────────
# 5. Mutação com renormalização
# ─────────────────────────────────────────────────────────
def mutacao(individuo, taxa=0.1, forca=0.1, rng=None):
    rng = rng or np.random.default_rng()
    if rng.random() > taxa:
        return individuo.copy()
    perturbacao = rng.normal(0, forca, size=individuo.shape)
    filho = np.clip(individuo + perturbacao, 0, 1)
    soma = filho.sum()
    if soma == 0:
        return rng.dirichlet(np.ones_like(individuo))  # fallback
    return filho / soma                                 # garante soma 1


# ─────────────────────────────────────────────────────────
# 6. Loop principal
# ─────────────────────────────────────────────────────────
def otimizar_carteira(perfil, classes, retornos, volatilidades,
                      tam_pop=50, geracoes=100, taxa_cruz=0.8,
                      taxa_mut=0.1, forca_mut=0.1,
                      elitismo=2, seed=42):
    rng = np.random.default_rng(seed)
    pop = inicializar_populacao(tam_pop, len(classes), rng)

    historico = {"melhor_fitness": [], "melhor_individuo": []}
    melhor_global = None
    melhor_fit_global = -np.inf

    for _ in range(geracoes):
        fits = np.array([
            fitness(ind, perfil, classes, retornos, volatilidades)
            for ind in pop
        ])

        # Atualiza melhor global
        idx_melhor = int(np.argmax(fits))
        if fits[idx_melhor] > melhor_fit_global:
            melhor_fit_global = float(fits[idx_melhor])
            melhor_global = pop[idx_melhor].copy()

        historico["melhor_fitness"].append(melhor_fit_global)
        historico["melhor_individuo"].append(melhor_global.tolist())

        # Elitismo: os melhores passam direto
        elite = pop[np.argsort(fits)[-elitismo:]]

        # Seleção + cruzamento + mutação
        pais = selecao_torneio(pop, fits, rng=rng)
        nova_pop = []
        for i in range(0, len(pais), 2):
            if i + 1 >= len(pais):
                break
            f1, f2 = cruzamento(pais[i], pais[i + 1], taxa_cruz, rng)
            nova_pop.append(mutacao(f1, taxa_mut, forca_mut, rng))
            nova_pop.append(mutacao(f2, taxa_mut, forca_mut, rng))

        nova_pop = np.array(nova_pop[:tam_pop - elitismo])
        pop = np.vstack([elite, nova_pop])

    # ── Resultado final ──
    carteira = {classe: round(float(melhor_global[i]) * 100, 1)
                for i, classe in enumerate(classes)}
    retorno_final = float(np.dot(melhor_global, retornos))
    risco_final = float(np.dot(melhor_global, volatilidades))

    return {
        "carteira": carteira,
        "vetor": melhor_global.tolist(),
        "fitness": melhor_fit_global,
        "retorno_esperado": retorno_final,
        "volatilidade_esperada": risco_final,
        "historico": historico,
    }