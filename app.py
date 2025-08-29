# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from scipy import stats

st.set_page_config(page_title="Portfolio - Pedro Muzel", layout="wide")

# -------------------------
# Configurações do portfólio
# -------------------------
USER_NAME = "Pedro Muzel"
OBJECTIVE = "Objetivo: Estagiar em empresa de tecnologia e desenvolver soluções inovadoras"
FORMACAO = [
    "Técnico em Informática Web",
    "Ensino Médio Completo",
    "Estudante FIAP - Engenharia de Software"
]
EXPERIENCE = [
    # preencha se quiser (ex.: "Projeto X - Desenvolvimento de ...")
]
SKILLS = [
    "Python", "SQL", "Git", "Linux", "Docker", "Streamlit",
    "Pandas", "NumPy", "Plotly/Matplotlib", "CI/CD (básico)",
    "Noções de Machine Learning", "Comunicação", "Trabalho em equipe"
]

DATA_PATH = "dados-completos-Ituano.csv"

# -------------------------
# Carregamento de dados
# -------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return df

try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Erro ao carregar o arquivo: {e}")
    st.stop()

# -------------------------
# Layout: Sidebar para navegação
# -------------------------
st.sidebar.title("Navegação")
page = st.sidebar.radio("Ir para:", ["Home", "Formação & Experiência", "Skills", "Análise de Dados", "Sobre / Contato"])

# -------------------------
# Home
# -------------------------
if page == "Home":
    st.title(f"{USER_NAME}")
    st.subheader("Portfólio & Dashboard Pessoal")
    st.write(OBJECTIVE)

    col1, col2 = st.columns([1,2])
    with col1:
        st.image("https://avatars.githubusercontent.com/u/9919?s=200&v=4", width=150)  # placeholder - troque por uma foto sua
    with col2:
        st.markdown("### Quem sou eu")
        st.write("Sou estudante e desenvolvedor focado em tecnologia e soluções digitais. Busco oportunidade de estágio para aprender e contribuir com projetos reais, principalmente nas áreas de desenvolvimento web, automação e análise de dados.")

# -------------------------
# Formação & Experiência
# -------------------------
elif page == "Formação & Experiência":
    st.header("Formação")
    for f in FORMACAO:
        st.markdown(f"- {f}")
    st.header("Experiência")
    if EXPERIENCE:
        for e in EXPERIENCE:
            st.markdown(f"- {e}")
    else:
        st.write("Nenhuma experiência formal listada — você pode adicionar projetos/estágios aqui.")

# -------------------------
# Skills
# -------------------------
elif page == "Skills":
    st.header("Skills Técnicas e Habilidades")
    st.write("Essas são skills sugeridas para o mercado de tecnologia e que você pode destacar no seu perfil:")
    st.write(", ".join(SKILLS))
    # visual de skillset (barras simples)
    skill_levels = {s: np.random.randint(60, 95) for s in SKILLS}  # placeholder: você pode ajustar manualmente
    skill_df = pd.DataFrame({"skill": list(skill_levels.keys()), "level": list(skill_levels.values())})
    fig = px.bar(skill_df.sort_values("level"), x="level", y="skill", orientation="h", labels={"level":"Nível (%)","skill":"Skill"})
    st.plotly_chart(fig, use_container_width=True)

# -------------------------
# Análise de Dados (obrigatória)
# -------------------------
elif page == "Análise de Dados":
    st.header("Análise de Dados - Dataset Ituano")
    st.write("Visão geral do dataset carregado e análises estatísticas exigidas pelo CP1.")

    st.subheader("1) Apresentação dos dados e tipos de variáveis")
    st.write(f"Shape do dataset: {df.shape[0]} linhas x {df.shape[1]} colunas")
    with st.expander("Mostrar primeiras 50 linhas"):
        st.dataframe(df.head(50))
    st.write("Tipos de variáveis (numéricas / categóricas):")
    dtypes = df.dtypes.astype(str)
    st.table(pd.DataFrame(dtypes, columns=["dtype"]).reset_index().rename(columns={"index":"column"}))

    st.subheader("Defina perguntas de análise")
    st.write("""
    - Qual a distribuição de `statistics_rating` (avaliação dos jogadores)?  
    - Existe correlação entre minutos jogados e rating?  
    - Diferença média de rating em jogos com maior número de toques/ passes?  
    - O rating médio difere de um valor de referência (ex.: 7)? (teste de hipótese)
    """)

    st.subheader("2) Medidas centrais & análise inicial")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    selected_num = st.selectbox("Escolha uma coluna numérica para análise rápida:", options=num_cols, index=num_cols.index("statistics_rating") if "statistics_rating" in num_cols else 0)

    col_data = df[selected_num].dropna()
    st.write(f"N (não-nulos): {col_data.shape[0]}")
    st.metric("Média", f"{col_data.mean():.4f}")
    st.metric("Mediana", f"{col_data.median():.4f}")
    # moda (quando aplicável)
    try:
        moda = col_data.mode().iloc[0]
        st.metric("Moda (1ª)", f"{moda}")
    except:
        st.write("Moda: n/a")
    st.metric("Desvio padrão", f"{col_data.std(ddof=1):.4f}")
    st.metric("Variância", f"{col_data.var(ddof=1):.4f}")

    # histogram + boxplot
    fig_hist = px.histogram(col_data, nbins=30, title=f"Histograma de {selected_num}", labels={selected_num:selected_num})
    st.plotly_chart(fig_hist, use_container_width=True)
    fig_box = px.box(col_data, points="outliers", title=f"Boxplot de {selected_num}", labels={selected_num:selected_num})
    st.plotly_chart(fig_box, use_container_width=True)

    # correlação com outra coluna opcional
    st.write("---")
    st.write("Correlação com outra variável numérica (selecione):")
    other_cols = [c for c in num_cols if c!=selected_num]
    if other_cols:
        other = st.selectbox("Coluna para correlação:", options=other_cols, index=0)
        corr_val = df[[selected_num, other]].dropna().corr().iloc[0,1]
        st.write(f"Correlação de Pearson entre **{selected_num}** e **{other}**: {corr_val:.4f}")
        fig_scatter = px.scatter(df, x=selected_num, y=other, trendline="ols", title=f"{selected_num} vs {other}")
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Mapa de correlação (todas numéricas)")
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", title="Mapa de Correlação (numéricas)")
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.write("Não há colunas numéricas suficientes para gerar mapa de correlação.")

    st.write("---")
    st.subheader("3) Intervalos de Confiança e Testes de Hipótese (exemplo)")
    # escolher parâmetro (prefira 'statistics_rating' se existir)
    param = "statistics_rating" if "statistics_rating" in df.columns else selected_num
    data = df[param].dropna()
    n = data.shape[0]
    mean = data.mean()
    sem = stats.sem(data) if n>1 else np.nan
    alpha = 0.05
    h = sem * stats.t.ppf(1-alpha/2, n-1) if n>1 else np.nan
    ci_lower, ci_upper = mean-h, mean+h

    st.markdown(f"**Parâmetro analisado:** `{param}`")
    st.markdown(f"- n = **{n}**  \n- média amostral = **{mean:.6f}**  \n- SEM = **{sem:.6f}**  \n- IC 95% = **[{ci_lower:.6f}, {ci_upper:.6f}]**")

    st.markdown("**Teste de hipótese (1 amostra)**")
    st.markdown("H0: média = 7  \nHa: média ≠ 7")
    # permitir ao usuário alterar mu
    mu = st.number_input("Valor da média H0 (mu)", value=7.0, format="%.2f")
    tstat, pvalue = stats.ttest_1samp(data, popmean=mu, nan_policy='omit')
    st.markdown(f"- t-statistic = **{tstat:.4f}**  \n- p-value = **{pvalue:.4e}**")
    if pvalue < 0.05:
        st.success("Rejeitamos H0 ao nível de 5% (diferença estatisticamente significativa).")
    else:
        st.info("Não rejeitamos H0 ao nível de 5% (sem evidência de diferença).")

    st.write("---")
    st.subheader("Observações e recomendações")
    st.write("""
    - Escolha parâmetros relevantes ao problema de mercado que você quer analisar.  
    - Use o IC para comunicar a incerteza da média.  
    - Para comparar grupos (ex.: rating em casa vs fora) use t-test para amostras independentes ou ANOVA (mais de 2 grupos).  
    - Para variáveis categóricas use testes qui-quadrado (independência) quando apropriado.
    """)

# -------------------------
# Sobre / Contato
# -------------------------
elif page == "Sobre / Contato":
    st.header("Contato")
    st.write("Pedro Muzel")
    st.write("Email: seu-email@exemplo.com")
    st.write("LinkedIn / GitHub: adicione seus links aqui.")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Dashboard gerado com Python + Streamlit. Ajuste os textos e fotos pessoais conforme necessário.")
