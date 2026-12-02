MAPA_HORIZONTE = {
    "Curto prazo (até 1 ano)": 1,
    "Médio prazo (1 a 5 anos)": 3,
    "Longo prazo (acima de 5 anos)": 7,
}

MAPA_OBJETIVO = {
    "Reserva de emergência": 0,
    "Aposentadoria": 1,
    "Compra de imóvel": 2,
    "Viagem": 3,
    "Outro": 4,
}

MAPA_RISCO_LOTERIA = {
    "R$ 2 milhões, com chance de não receber":              0.0,  # code 1
    "R$ 1 milhão garantido":                                0.5,  # code 2
    "R$ 10 milhões, mas só se acertar um número de 1 a 10": 1.0,  # code 3
}

MAPA_PREFERENCIA_SEGURANCA = {
    "Em ações e fundos de investimento": 0.00,   # code 1
    "Em imóveis":                        0.25,   # code 2
    "Em dinheiro vivo (espécie)":        0.50,   # code 3
    "Em ouro":                           0.75,   # code 4
    "Em conta bancária ou poupança":     1.00,   # code 5
}

PRODUTOS_OPCOES = ["Ações", "Fundos de investimento", "Previdência privada", "Títulos públicos", "Outros"]
PRODUTOS_RISCO = {"Ações", "Fundos de investimento"}

NOMES_PERFIL = {
    0: "Baixo Risco",     # Cluster 0 (Low_Risk)
    1: "Alto Risco",      # Cluster 1 (High_Risk)
    2: "Médio Risco",     # Cluster 2 (Medium_Risk)
}
