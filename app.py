import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from llm import gerar_relatorio, responder_pergunta
from ag import otimizar_carteira
from rna import treinar, prever
from dados import carregar_dados_treino, FEATURES_RNA
from maps import *


# setup da pagina
st.set_page_config(
    page_title="Recomendador de Carteira",
    page_icon="💰",
    layout="wide"
)

st.title("Recomendador Inteligente de Carteira")
st.caption("Projeto individual – RNA + Algoritmo Genético + LLM")


# verificação de dados
if "resultados" not in st.session_state:
    st.session_state.resultados = None

if "historico_chat" not in st.session_state:
    st.session_state.historico_chat = []


# treino da IA
@st.cache_resource
def treinar_modelo_rna():
    X_tr, y_tr, X_va, y_va, X_te, y_te, scaler = carregar_dados_treino()
    params, historico = treinar(X_tr, y_tr, X_va, y_va)
    return params, scaler, historico, (X_te, y_te)

@st.cache_data
def carregar_ativos(caminho="IA/V2/dados/ativos.csv"):
    df = pd.read_csv(caminho, sep=";")
    return (
        df["classe"].tolist(),
        df["retorno_esperado"].to_numpy(),
        df["volatilidade"].to_numpy(),
    )

# forms
with st.form("form_entrada"):
    st.subheader("Seus dados")

    col1, col2 = st.columns(2)
    with col1:
        idade = st.number_input("Idade", min_value=18, max_value=100, value=30, step=1, help="Sua idade em anos.")
        valor_investir = st.number_input("Valor disponível para investir (R$)", min_value=10.0, value=10000.0,
                                         step=500.0, format="%.2f")

    with col2:
        horizonte_txt = st.selectbox("Horizonte de investimento", list(MAPA_HORIZONTE.keys()))
        objetivo_txt = st.selectbox("Objetivo principal", list(MAPA_OBJETIVO.keys()))

    st.markdown("**Tolerância a risco**")

    risco_loteria_txt = st.radio(
        "1. Qual opção você escolheria?",
        list(MAPA_RISCO_LOTERIA.keys()),
        help="Inspirado no questionário da base Mendeley."
    )

    experiencia_bolsa_txt = st.radio(
        "2. Você investiu em bolsa de valores nos últimos 3 anos?",
        ["Não", "Sim"]
    )

    monitora_bolsa_txt = st.radio(
        "2b. Se sim, você acompanha o desempenho da bolsa regularmente?",
        ["Não", "Sim"],
        help="P2-6 da base Mendeley."
    )

    preferencia_seguranca_txt = st.radio(
        "3. Onde você se sente mais seguro em relação ao seu patrimônio?",
        list(MAPA_PREFERENCIA_SEGURANCA.keys())
    )

    produtos_txt = st.multiselect(
        "4. Quais produtos você considera adequados para você? (pode marcar vários)",
        PRODUTOS_OPCOES,
        help="Usado para calcular a quantidade de produtos de risco selecionados."
    )

    tem_fundo_txt = st.radio(
        "5. Você possui investimento em fundos?",
        ["Não", "Sim"],
        help="P2-8 da base Mendeley."
    )

    enviado = st.form_submit_button("Analisar perfil e gerar carteira")

if enviado:
    produtos_risco = sum(1 for p in produtos_txt if p in PRODUTOS_RISCO)

    dados_usuario = {
        # contexto (AG/LLM)
        "idade": idade,
        "valor": valor_investir,
        "horizonte": MAPA_HORIZONTE[horizonte_txt],
        "objetivo": MAPA_OBJETIVO[objetivo_txt],
        # features da RNA (6)
        "preferencia_seguranca": MAPA_PREFERENCIA_SEGURANCA[preferencia_seguranca_txt],
        "risco_loteria": MAPA_RISCO_LOTERIA[risco_loteria_txt],
        "experiencia_bolsa": 1 if experiencia_bolsa_txt == "Sim" else 0,
        "monitora_bolsa": 1 if monitora_bolsa_txt == "Sim" else 0,
        "tem_fundo": 1 if tem_fundo_txt == "Sim" else 0,
        "produtos_risco": sum(1 for p in produtos_txt if p in PRODUTOS_RISCO),
    }

    # DEBUG
    # st.write("DEBUG dados_usuario:", dados_usuario)
    # st.write("DEBUG X_novo (antes do scaler):", [[dados_usuario[f] for f in FEATURES_RNA]])
    with st.expander("⚠ Limitações"):
        st.markdown("""
            - **Base de treino:** amostra húngara (1.542 respostas); generalização para o Brasil é limitada.
            - **Rótulos:** gerados por clustering comportamental, não por especialista de suitability.
            - **Parâmetros dos ativos:** históricos de 2015–2024, não projeções.
            - **Volatilidade:** calculada sobre retornos anuais, não diários anualizados.
            - **LLM:** pode produzir respostas genéricas ou imprecisas; supervisão humana é necessária.
            - **Aplicação educacional:** não constitui recomendação financeira profissional.
            """)

    # RNA
    with st.spinner("Calculando perfil..."):
        params, scaler, historico, (X_te, y_te) = treinar_modelo_rna()
        X_novo = np.array([[dados_usuario[f] for f in FEATURES_RNA]])
        X_novo = scaler.transform(X_novo)
        codigo = int(prever(X_novo, params)[0])
        print(codigo)
        perfil = NOMES_PERFIL[codigo]

    with st.spinner("Calculando carteira..."):
        classes, retornos, volatilidades = carregar_ativos()
        resultado_ag = otimizar_carteira(
            perfil=perfil,
            classes=classes,
            retornos=retornos,
            volatilidades=volatilidades,
            tam_pop=50, geracoes=100,
            seed=42,
        )

    carteira = resultado_ag["carteira"]
    # Teste
    # perfil = "Moderado"
    #carteira = {"Renda Fixa": 50.0, "Ações": 30.0, "Fundos": 20.0}

    # Relatório de IA
    with st.spinner("Gerando relatório de IA..."):
        relatorio = gerar_relatorio(dados_usuario, perfil, carteira)

    # salva
    acuracia = accuracy_score(y_te, prever(X_te, params))

    st.session_state.resultados = {
        "dados": dados_usuario,
        "perfil": perfil,
        "codigo_perfil": codigo,
        "carteira": carteira,
        "ag_resultado": resultado_ag,
        "relatorio": relatorio,
        "acuracia_rna": acuracia,
        "historico_rna": historico,
        "params": params,
        "X_te": X_te,
        "y_te": y_te,
    }
    st.session_state.historico_chat = []

if st.session_state.resultados is not None:
    res = st.session_state.resultados

    st.divider()
    st.subheader("Resultados")

    # Dados de entrada resumidos
    with st.expander("Ver dados informados"):
        st.write(res["dados"])

    with st.expander("Algoritmo Genético"):
        ag = res["ag_resultado"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Retorno esperado", f"{ag['retorno_esperado']:.1%}")
        c2.metric("Volatilidade", f"{ag['volatilidade_esperada']:.1%}")
        c3.metric("Fitness", f"{ag['fitness']:.4f}")

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(ag["historico"]["melhor_fitness"])
        ax.set_xlabel("Geração"); ax.set_ylabel("Melhor fitness")

        ax.grid(alpha=0.3)
        st.pyplot(fig, width='content')

    # Perfil, tabela e gráfico lado a lado
    col_perfil, col_grafico, col_tabela = st.columns([0.7, 1.5, 1])

    with col_perfil:
        st.metric("Tipo de carteira recomendada", res["perfil"])
        st.caption({
                       "Baixo Risco": "Predominância de renda fixa.",
                       "Médio Risco": "Equilíbrio entre renda fixa e ativos de maior risco.",
                       "Alto Risco": "Maior exposição a ações, com limite de proteção.",
                   }[res["perfil"]])

    with st.expander("Métricas da RNA"):
        res = st.session_state.resultados

        # 1. Acurácia como destaque
        st.metric("Acurácia no conjunto de teste", f"{res['acuracia_rna']:.1%}")

        # 2. Curvas de perda (treino vs. validação)
        hist = res["historico_rna"]
        fig_loss, ax_loss = plt.subplots(figsize=(5, 3))
        ax_loss.plot(hist["perda_treino"], label="Treino")
        ax_loss.plot(hist["perda_val"], label="Validação")
        ax_loss.set_xlabel("Época")
        ax_loss.set_ylabel("Entropia cruzada")
        ax_loss.legend()
        ax_loss.grid(alpha=0.3)
        st.pyplot(fig_loss, width='content')

        # 3. Matriz de confusão (precisa re-prever no teste)
        X_te, y_te = res["X_te"], res["y_te"]
        y_pred = prever(X_te, res["params"])
        cm = confusion_matrix(y_te, y_pred)

        fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
        im = ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks(range(3)); ax_cm.set_yticks(range(3))
        ax_cm.set_xticklabels(NOMES_PERFIL.values(), fontsize=8)
        ax_cm.set_yticklabels(NOMES_PERFIL.values(), fontsize=8)
        ax_cm.set_xlabel("Previsto"); ax_cm.set_ylabel("Real")
        for i in range(3):
            for j in range(3):
                ax_cm.text(j, i, cm[i, j], ha="center", va="center",
                           color="white" if cm[i, j] > cm.max() / 2 else "black")
        st.pyplot(fig_cm, width='content')

        # 4. Relatório por classe (precision/recall/f1)
        relatorio = classification_report(
            y_te, y_pred,
            target_names=list(NOMES_PERFIL.values()),
            output_dict=True
        )
        st.dataframe(
            pd.DataFrame(relatorio).transpose().round(2),
            width='stretch'
        )
    # Extrai uma vez para reutilizar na tabela e no gráfico
    classes_tabela = list(res["carteira"].keys())
    percentuais_tabela = list(res["carteira"].values())

    # Para o gráfico, só os > 0
    carteira_plot = {k: v for k, v in res["carteira"].items() if v > 0}
    classes_plot = list(carteira_plot.keys())
    percentuais_plot = list(carteira_plot.values())

    with col_grafico:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))  # figura menor
        ax.pie(
            percentuais_plot,
            labels=classes_plot,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 8}  # fonte menor nos rótulos
        )
        ax.axis("equal")
        st.pyplot(fig, width='content')  # não estica na coluna

    with col_tabela:
        st.write("**Carteira sugerida pelo AG:**")
        st.dataframe(
            pd.DataFrame({"Classe": classes_tabela, "Percentual (%)": percentuais_tabela}),
            hide_index=True,
            width='stretch'
        )

    # 5.4 Relatório gerado pelo LLM
    st.subheader("Relatório gerado pela IA")
    st.info(res["relatorio"])
    st.caption("⚠ Este conteúdo é apenas educacional e não constitui recomendação financeira profissional.")

    # 6. Chat com o LLM (RF04)
    st.divider()
    st.subheader("Pergunte à IA sobre sua carteira")

    # Exibe o histórico de mensagens
    for mensagem in st.session_state.historico_chat:
        with st.chat_message(mensagem["role"]):
            st.markdown(mensagem["content"])

    # Campo de entrada do chat
    pergunta = st.chat_input("Ex.: Por que a renda fixa tem essa distribuição?")
    if pergunta:
        # historico
        st.session_state.historico_chat.append(
            {"role": "user", "content": pergunta}
        )
        with st.chat_message("user"):
            st.markdown(pergunta)

        with st.chat_message("assistant"):
            resposta_completa = st.write_stream( responder_pergunta(
                    pergunta, res["dados"], res["perfil"], res["carteira"]
                )
            )

        # historico again
        st.session_state.historico_chat.append(
            {"role": "assistant", "content": resposta_completa}
        )

