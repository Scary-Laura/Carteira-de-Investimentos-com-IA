RECOMENDADOR INTELIGENTE DE CARTEIRA
====================================

Aplicação em Streamlit que integra RNA, Algoritmo Genético e LLM para
sugerir uma carteira de investimentos a partir do perfil de risco do
usuário.


PROBLEMA
--------
Investidores iniciantes não sabem distribuir recursos entre renda fixa,
ações e fundos, nem compreendem o risco da própria escolha. A aplicação
classifica o perfil, otimiza a alocação e explica a recomendação em
linguagem natural.


ARQUITETURA
-----------
Formulário -> RNA (perfil) -> AG (alocação) -> LLM (relatório + chat)

Cada técnica tem função isolada e verificável.


RNA - CLASSIFICAÇÃO DE PERFIL
-----------------------------
MLP implementada do zero com NumPy: 6 entradas -> 16 neurônios (ReLU)
-> 3 saídas (softmax). Treino por gradiente descendente com entropia
cruzada, early stopping e split 70/15/15 estratificado.

Base: FINAL_CLUSTERED_DATA.xlsx, derivada da pesquisa "Processed
Financial Behavior Dataset" (Mendeley Data, 1.542 respostas húngaras),
rotulada por clustering em Low/Medium/High Risk.

Escolhas:
- A base foi escolhida por ser a única pública encontrada com rótulos
  de risco prontos e variáveis compatíveis com um formulário curto.
- Seis features foram mantidas (preferencia_seguranca, risco_loteria,
  experiencia_bolsa, monitora_bolsa, tem_fundo, produtos_risco); P211
  foi descartada por variância quase nula (~1/7), e P22, P27, P29 e
  P210_* por redundância ou baixa cobertura no formulário.
- idade, valor, horizonte e objetivo NÃO entram na RNA - não existem
  na base e são contextuais, não comportamentais. Vão para o AG e o
  LLM.

Métricas exibidas: acurácia no teste, curvas de perda treino/validação,
matriz de confusão e precision/recall/F1 por classe.


ALGORITMO GENÉTICO - OTIMIZAÇÃO DA CARTEIRA
-------------------------------------------
Cromossomo com três percentuais que somam 100% (renda fixa, ações,
fundos). População de 50, 100 gerações, seleção por torneio (k=3),
cruzamento aritmético, mutação gaussiana com renormalização e elitismo
de 2.

Fitness: retorno_esperado - lambda*volatilidade - penalidade_de_limites.

Escolhas:
- Inicialização por dirichlet garante vetores que já somam 1.
- Cruzamento aritmético e mutação com renormalização preservam a
  restrição de soma 100%.
- Limites por perfil (ex.: ações entre 15% e 35% no moderado) foram
  definidos por afinidade com práticas de suitability; a penalidade
  forte garante que o AG nunca entregue carteira fora do perfil.
- lambda varia por perfil (conservador 3,0 / moderado 1,5 / arrojado
  0,5) para refletir a aversão a risco.

Parâmetros dos ativos: retorno e volatilidade históricos de 2015-2024
(CDI, Ibovespa, multimercado), extraídos de relatórios públicos da
Funpresp e do comparador Renova Invest. A classe "Fundos" usa
multimercado como proxy por ser o mais representativo do risco
moderado esperado.


Interpretação dos perfis
------------------------
Os rótulos Baixo/Médio/Alto Risco descrevem o tipo de
alocação recomendada, derivada do comportamento do investidor
na base Mendeley (Low/Medium/High Risk). Não descrevem a
personalidade nem a tolerância psicológica do usuário.

- Baixo Risco (Cluster 0): comportamento de investidor
  experiente que monitora e possui produtos. A carteira
  recomendada prioriza renda fixa.
- Médio Risco (Cluster 2): iniciante sem exposição a
  produtos de risco. A carteira recomendada equilibra
  classes com limites conservadores.
- Alto Risco (Cluster 1): iniciante aspiracional, sem
  experiência consolidada. A carteira recomendada inclui
  ações, mas com limite de proteção (≤ 50% em ações).


LLM - IA GENERATIVA
-------------------
Integração com Gemini via API, com streaming e chat. O LLM recebe
dados do usuário, perfil previsto pela RNA e carteira do AG, e produz
relatório curto + respostas contextuais.

Escolhas:
- Gemini foi escolhido por camada gratuita generosa e SDK simples.
- O prompt restringe o modelo ao contexto fornecido, para reduzir
  alucinações.
- A interface inclui aviso de que não é recomendação financeira
  profissional.


INTERFACE
---------
Streamlit com formulário, resultados da RNA, gráfico de pizza da
carteira, evolução do fitness, relatório do LLM e chat. Gráfico e
tabela exibidos lado a lado; alocações com 0% ocultadas do gráfico
para evitar poluição visual.


LIMITAÇÕES
----------
- Base húngara; a generalização para o Brasil é limitada.
- Rótulos vêm de clustering, não de especialista.
- Volatilidade calculada sobre retornos anuais, não diários
  anualizados.
- "Fundos" é representado por um proxy.
- LLM pode produzir respostas genéricas ou imprecisas; supervisão
  humana é necessária.
- A aplicação é educacional e não constitui recomendação de
  investimento.


COMO EXECUTAR
-------------
1. Copie `.streamlit/secrets.toml.example` para `.streamlit/secrets.toml`
2. Preencha `GEMINI_API_KEY` com sua chave do Google AI Studio
3. `pip install -r requirements.txt`
4. `streamlit run app.py`


REFERÊNCIAS
-----------
- Mendeley Data - Processed Financial Behavior Dataset for Neuro-Fuzzy
  Modeling.
- Funpresp - Relatório RADAR (retornos anuais 2015-2024).
- Renova Invest - Comparador de fundos (volatilidade anualizada).
- Documentação Streamlit e Google Gemini API.