# Importação das bibliotecas utilizadas para a geração dos resumos e testes estatísticos
from pathlib import Path
import pandas as pd
from src.estatistica import METRICA, resumir, friedman_tabela, wilcoxon_contra

# Define a pasta onde estão os resultados dos experimentos
RESULTADOS = Path(__file__).parent / "results"

# Carrega os resultados brutos dos experimentos
ausentes = pd.read_csv(RESULTADOS / "bruto_ausentes.csv")
outliers = pd.read_csv(RESULTADOS / "bruto_outliers.csv")

# Realiza as análises separadamente para classificação e regressão
for tarefa, metrica in METRICA.items():
    ausente = ausentes[ausentes.tarefa == tarefa]
    outlier = outliers[outliers.tarefa == tarefa]

    resumo_ausentes = resumir(ausente, ["dataset", "mecanismo", "taxa", "estrategia", "modelo"], metrica)
    resumo_ausentes.to_csv(RESULTADOS / f"resumo_ausentes_{tarefa}.csv", index=False)

    resumo_outliers = resumir(outlier, ["dataset", "taxa", "estrategia", "modelo"], metrica)
    resumo_outliers.to_csv(RESULTADOS / f"resumo_outliers_{tarefa}.csv", index=False)
    
    ausentes_teste = ausente[ausente.taxa > 0]
    outliers_teste = outlier[outlier.taxa > 0]

    friedman_ausentes = friedman_tabela(ausentes_teste, ["mecanismo", "taxa", "modelo"], metrica)
    friedman_ausentes.to_csv(RESULTADOS / f"friedman_ausentes_{tarefa}.csv", index=False)

    wilcoxon_ausentes = wilcoxon_contra(ausentes_teste, ["mecanismo", "taxa", "modelo"], metrica, "Média")
    wilcoxon_ausentes.to_csv(RESULTADOS / f"wilcoxon_ausentes_vs_media_{tarefa}.csv", index=False)
    
    friedman_outliers = friedman_tabela(outliers_teste, ["taxa", "modelo"], metrica)
    friedman_outliers.to_csv(RESULTADOS / f"friedman_outliers_{tarefa}.csv", index=False)

    wilcoxon_outliers = wilcoxon_contra(outliers_teste, ["taxa", "modelo"], metrica, "Nenhum")
    wilcoxon_outliers.to_csv(RESULTADOS / f"wilcoxon_outliers_vs_nenhum_{tarefa}.csv", index=False)
    
    fried = pd.read_csv(RESULTADOS / f"friedman_ausentes_{tarefa}.csv")
    print(f"\n=== {metrica} ({tarefa}) ===")
    print(f"Friedman (ausentes): {(fried.p_valor < 0.05).sum()} de {len(fried)} cenários com p < 0,05")

    imputacoes = ausentes_teste[ausentes_teste.estrategia != "Exclusão"]
    medias = imputacoes.groupby(["mecanismo", "taxa", "modelo", "estrategia"])[metrica].mean().reset_index()
    medias["posto"] = medias.groupby(["mecanismo", "taxa", "modelo"])[metrica].rank(ascending=(tarefa == "reg"))
    print("Posto médio das imputações (1 = melhor):")
    print(medias.groupby("estrategia").posto.mean().sort_values().round(2).to_string())

print("\nArquivos salvos em results/")