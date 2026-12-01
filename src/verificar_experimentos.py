# Importação das bibliotecas utilizadas para teste rápido de cada experimento
import time
from .experiments import rodar_ausentes, rodar_outliers

# Executa o experimento de valores ausentes e mede o tempo
inicio = time.time()
ausentes = rodar_ausentes(repeticoes=1, verbose=False)
print(f"Ausentes: {len(ausentes)} linhas em {time.time() - inicio:.0f}s")

# Executa o experimento de outliers e mede o tempo
inicio = time.time()
outliers = rodar_outliers(repeticoes=1, verbose=False)
print(f"Outliers: {len(outliers)} linhas em {time.time() - inicio:.0f}s")

# Compara o F1 médio dos modelos de classificação no mecanismo MCAR
print("\nF1 médio no Breast Cancer (média dos 3 modelos), MCAR:")
cancer = ausentes[(ausentes.tarefa == "clf") & (ausentes.mecanismo.isin(["MCAR", "Sem ausentes"]))]
print(cancer.pivot_table(index="estrategia", columns="taxa", values="F1").round(3))

# Verifica a quantidade média de linhas preservadas pela Exclusão
print("\nQuantas linhas a exclusão preserva (média)?")
exclusao = ausentes[(ausentes.estrategia == "Exclusão") & (ausentes.tarefa == "clf") & (ausentes.mecanismo.isin(["MCAR", "Sem ausentes"]))]
print((exclusao.groupby("taxa").linhas_treino.mean()).round(0))