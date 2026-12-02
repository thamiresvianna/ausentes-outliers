# Importação das bibliotecas utilizadas para a geração das figuras a partir dos CSVs brutos
from pathlib import Path
import pandas as pd
from src.graficos import grafico_exclusao, grafico_ausentes

# Definição do caminho da pasta principal e da pasta de resultados
RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "results"
FIGURAS = RAIZ / "figures"
FIGURAS.mkdir(exist_ok=True)

# Carrega os resultados brutos dos experimentos com dados ausentes
ausentes = pd.read_csv(RESULTADOS / "bruto_ausentes.csv")

# Geração e salvamento dos gráficos de análise
grafico_ausentes(ausentes, "Breast Cancer (classificação)", FIGURAS / "fig1_ausentes_clf.png")
grafico_ausentes(ausentes, "Diabetes (regressão)", FIGURAS / "fig2_ausentes_reg.png")
grafico_exclusao(ausentes, FIGURAS / "fig3_exclusao_linhas.png")

print("Figuras salvas em figures/")