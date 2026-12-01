# Importação das bibliotecas utilizadas na execução dos experimentos
import argparse
import time
from pathlib import Path

from src.experiments import rodar_ausentes, rodar_outliers

# Definição do caminho da pasta principal e da pasta de resultados
RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "results"

# Função para a configuração e execução do programa com o número de repetições informado
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeticoes", type=int, default=20)
    args = parser.parse_args()

    if args.repeticoes < 1:
        raise ValueError("O número de repetições deve ser maior que zero.")

    RESULTADOS.mkdir(exist_ok=True)
    inicio = time.time()

    rodar_ausentes(args.repeticoes).to_csv(RESULTADOS / "bruto_ausentes.csv", index=False)
    rodar_outliers(args.repeticoes).to_csv(RESULTADOS / "bruto_outliers.csv", index=False)

    print(f"Concluído em {(time.time() - inicio) / 60:.1f} minutos")

# Executar a função principal somente quando o arquivo é iniciado diretamente
if __name__ == "__main__":
    main()