import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Features que existem no dataset E no formulário.
# (idade, valor, horizonte, objetivo ficam de fora — contexto do AG/LLM.)
FEATURES_RNA = [
    "preferencia_seguranca",   # P21
    "risco_loteria",           # P23
    "experiencia_bolsa",       # P25
    "monitora_bolsa",          # P26
    "tem_fundo",               # P28
    "produtos_risco",          # P24_1 + P24_2
]


def carregar_dados_treino(caminho="IA/V2/dados/FINAL_CLUSTERED_DATA.xlsx"):
    df = pd.read_excel(caminho)

    # 1. Renomeia P2x para nomes do projeto
    df = df.rename(columns={
        "P21": "preferencia_seguranca",
        "P23": "risco_loteria",
        "P25": "experiencia_bolsa",
        "P26": "monitora_bolsa",
        "P28": "tem_fundo",
    })

    # 2. Deriva produtos_risco: ações (P24_1) + fundos (P24_2)
    df["produtos_risco"] = df["P24_1"] + df["P24_2"]

    # 3. Rótulo: usa Cluster (0/1/2) — mais direto que mapear string
    df["perfil"] = df["Cluster"].astype(int)

    # 4. Limpeza: remove linhas com NA nas features/rótulo
    df = df.dropna(subset=FEATURES_RNA + ["perfil"])

    # 5. Sanidade: confira a distribuição das classes no terminal
    # print(df["perfil"].value_counts(normalize=True))

    X = df[FEATURES_RNA].values.astype(float)
    y = df["perfil"].values.astype(int)

    # 6. Split estratificado 70/15/15
    X_temp, X_teste, y_temp, y_teste = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_treino, X_val, y_treino, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    )

    # 7. Normalização (fit apenas no treino)
    scaler = MinMaxScaler()
    X_treino = scaler.fit_transform(X_treino)
    X_val    = scaler.transform(X_val)
    X_teste  = scaler.transform(X_teste)

    return X_treino, y_treino, X_val, y_val, X_teste, y_teste, scaler