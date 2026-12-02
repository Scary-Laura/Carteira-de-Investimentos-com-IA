import streamlit as st
from google import genai


def _get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

def _montar_contexto(dados_usuario, perfil, carteira):
    """Monta o prompt com os dados do usuário, RNA e AG."""
    return f"""
    Você é um assistente financeiro educacional. Seja sério, claro e sucinto.

    Dados do investidor:
    - Idade: {dados_usuario['idade']}
    - Valor investido: R$ {dados_usuario['valor']:.2f}
    - Horizonte: {dados_usuario['horizonte']}
    - Objetivo: {dados_usuario['objetivo']}

    Perfil classificado pela RNA: {perfil}
    (Esse rótulo descreve a alocação recomendada, NÃO o perfil
    psicológico da pessoa. Não escreva "você é conservador" ou
    "seu perfil é arrojado". Escreva "a carteira sugerida tem
    predominância de renda fixa" ou "a carteira sugerida inclui
    mais exposição a ações".)

    Carteira sugerida pelo Algoritmo Genético:
    {carteira}

    Gere um relatório curto (máximo 150 palavras) explicando a carteira em
    linguagem simples. A interface inclui um aviso de que não é recomendação financeira, não adicione outro.
    """


def gerar_relatorio(dados_usuario, perfil, carteira):
    """Gera o relatório explicativo."""
    client = _get_client()
    resposta = client.interactions.create(
        model = "gemini-3.5-flash-lite",
        input = _montar_contexto(dados_usuario, perfil, carteira)
    )
    # print(resposta.output_text)
    return resposta.output_text


def responder_pergunta(pergunta, dados_usuario, perfil, carteira):
    """Responde uma pergunta do usuário sobre a carteira."""
    client = _get_client()
    contexto = _montar_contexto(dados_usuario, perfil, carteira)
    resposta = client.interactions.create(
        model = "gemini-3.5-flash-lite",
        input = f"Responda no idioma que foi perguntado, de forma clara e objetiva, "
                f"com base apenas no contexto fornecido. Contexto:\n{contexto}\n\nPergunta: {pergunta}",
        stream = True
    )
    for event in resposta:
        if event.event_type == "step.delta":
            if event.delta.type == "text":
                yield event.delta.text