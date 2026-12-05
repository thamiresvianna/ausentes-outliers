# Importação das bibliotecas utilizadas na execução dos experimentos
import argparse
import time
from pathlib import Path

from src.experiments import rodar_ausentes, rodar_outliers, rodar_combinado

# Definição do caminho da pasta principal e da pasta de resultados
RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "results"

# Função para a configuração e execução dos experimentos com o número de repetições informado
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeticoes", type=int, default=20)
    parser.add_argument("--so-combinado", action="store_true", help="roda apenas o experimento combinado (reaproveita os outros CSVs)")
    args = parser.parse_args()

    if args.repeticoes < 1:
        raise ValueError("O número de repetições deve ser maior que zero.")

    RESULTADOS.mkdir(exist_ok=True)
    inicio = time.time()

    if not args.so_combinado:
        rodar_ausentes(args.repeticoes).to_csv(RESULTADOS / "bruto_ausentes.csv", index=False)
        rodar_outliers(args.repeticoes).to_csv(RESULTADOS / "bruto_outliers.csv", index=False)
    rodar_combinado(args.repeticoes).to_csv(RESULTADOS / "bruto_combinado.csv", index=False)

    print(f"Concluído em {(time.time() - inicio) / 60:.1f} minutos")

# Executar a função principal somente quando o arquivo é iniciado diretamente
if __name__ == "__main__":
    main()