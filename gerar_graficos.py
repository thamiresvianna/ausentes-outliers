# Importação das bibliotecas utilizadas para a geração das figuras a partir dos CSVs brutos
from pathlib import Path
import pandas as pd
from src.graficos import (grafico_exclusao, grafico_ausentes, grafico_mapa_calor, grafico_outliers, grafico_linhas_removidas, grafico_combinado)

# Definição do caminho da pasta principal e da pasta de resultados
RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "results"
FIGURAS = RAIZ / "figures"
FIGURAS.mkdir(exist_ok=True)

# Carrega os resultados brutos dos experimentos com dados ausentes
ausentes = pd.read_csv(RESULTADOS / "bruto_ausentes.csv")

# Geração e salvamento dos gráficos de análise dos dados ausentes
grafico_ausentes(ausentes, "Breast Cancer (classificação)", FIGURAS / "fig1_ausentes_clf.png")
grafico_ausentes(ausentes, "Diabetes (regressão)", FIGURAS / "fig2_ausentes_reg.png")
grafico_exclusao(ausentes, FIGURAS / "fig3_exclusao_linhas.png")

# Carrega os resultados brutos dos experimentos com outliers
outliers = pd.read_csv(RESULTADOS / "bruto_outliers.csv")

# Geração e salvamento dos gráficos de análise dos outliers
grafico_mapa_calor(ausentes, FIGURAS / "fig4_heatmap_ausentes.png")
grafico_outliers(outliers, "Breast Cancer (classificação)", FIGURAS / "fig5_outliers_clf.png")
grafico_outliers(outliers, "Diabetes (regressão)", FIGURAS / "fig6_outliers_reg.png")
grafico_linhas_removidas(outliers, FIGURAS / "fig7_linhas_removidas.png")

# Carrega os resultados do experimento combinado e gera a Figura 8
combinado = pd.read_csv(RESULTADOS / "bruto_combinado.csv")
grafico_combinado(combinado, FIGURAS / "fig8_combinado.png")

print("Figuras salvas em figures/")