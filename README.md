# **Impacto do tratamento de dados ausentes e outliers no desempenho de modelos**

Este projeto experimental mede **quanto as decisões de pré-processamento alteram o desempenho de modelos de aprendizado de máquina** com experimentos controlados em Python. O estudo investiga quanto o desempenho cai com dados ausentes, se o mecanismo de ausência (MCAR, MAR, MNAR) altera a melhor estratégia, quais modelos são sensíveis a outliers e se a ordem das etapas importa quando os dois problemas aparecem juntos.
Partindo de dois conjuntos de dados completos, foram injetados dados ausentes e outliers de forma controlada apenas no treino e posteriormente comparadas estratégias de tratamentos em três modelos, com 20 repetições e testes estatísticos pareados.

**Estudante:** Thamires Vianna de Freitas Florian<br>
**Disciplina:** Aprendizado de Máquina e Redes Neurais | **UNIVEM**

## Sumário

1. [Tecnologias utilizadas](#tecnologias-utilizadas)
2. [Estrutura do repositório](#estrutura-do-repositório)
3. [Como executar o projeto](#como-executar-o-projeto)
4. [Metodologia](#metodologia)
5. [Resultados](#resultados)

## **Tecnologias utilizadas**

| Ferramenta | Versão | Uso |
|---|---|---|
| Python | 3.12 | Linguagem |
| scikit-learn | 1.9.1 | Modelos, imputadores, escalonadores (pipelines) e métricas |
| pandas | 3.1.1 | Tabelas de resultados e agregações |
| NumPy | 2.5.5 | Injeção controlada de ausentes e outliers |
| SciPy | 1.18.1 | Testes estatísticos de Friedman e Wilcoxon |
| Matplotlib | 3.11.2 | Figuras de gráficos |

## **Estrutura do repositório**
```text
ausentes-outliers/
├── figures/
├── results/
├── src/
│    ├── __init__.py
│    ├── corruption.py
│    ├── estatistica.py
│    ├── experiments.py
│    ├── explorar.py
│    ├── graficos.py
│    ├── treatments.py
│    ├── verificar_corrupcao.py
│    ├── verificar_experimentos.py
│    ├── verificar_mice.py
│    └── verificar_tratamentos.py
├── .gitignore
├── analisar.py
├── gerar_graficos.py
├── README.md
├── requirements.txt
└── run_experiments.py
```

## **Como executar o projeto**

### **1. Baixe o projeto**
Clone o repositório:
```bash
git clone https://github.com/thamiresvianna/ausentes-outliers.git
cd ausentes-outliers
```

### **2. Crie e ative o ambiente virtual**
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows (no Linux/macOS: source .venv/bin/activate)
```

### **3. Instale as dependências**
```bash
python -m pip install -r requirements.txt
```

### **Executando os experimentos**

Todos os comandos são executados na raiz do projeto, com o ambiente ativo, podendo ser conferidos os resultados utilizados no artigo em `results/` e `figures/`.

| Comando | Utilização | Tempo de Execução |
|---|---|---|
| `python src/explorar.py` | Análise exploratória dos dois datasets | segundos |
| `python run_experiments.py` | Os 3 experimentos com 20 repetições | ~20 min |
| `python run_experiments.py --repeticoes 3` | Versão rápida para teste | ~3 min |
| `python run_experiments.py --so-combinado` | Somente o Experimento 3 | 1-2 min |
| `python analisar.py` | Resumos e testes estatísticos em `results/` | segundos |
| `python gerar_graficos.py` | Gera as 8 figuras de `figures/` | segundos |
| `python -m src.verificar_mice` | Investigação do MICE | poucos minutos |
| `python -m src.verificar_corrupcao` | Verifica a injeção de ausentes e outliers | segundos |

> **Importante:** todas as sementes aleatórias são fixas e as versões das bibliotecas estão fixadas em `requirements.txt`. Versões diferentes podem alterar p-valores na terceira casa decimal, sem mudar as conclusões.

## **Metodologia**

| Dataset | Tarefa | Amostras | Atributos | Métrica principal |
|---|---|---|---|---|
| Breast Cancer Wisconsin | Classificação (benigno/maligno) | 569 | 30 | F1-score (classe positiva = benigno) |
| Diabetes | Regressão (progressão da doença em 1 ano) | 442 | 10 | RMSE |

Os dois datasets são originalmente completos e limpos, para que, de forma proposital, seja possível injetar ausentes e outliers de forma controlada e medir exatamente a recuperação de cada tratamento ao saber exatamente o que foi estragado.

### **Protocolo**

Em cada uma das **20 repetições** (uma semente por repetição), todas as estratégias recebem o mesmo treino corrompido e o mesmo teste:

1. Divisão treino 70% / teste 30%, estratificada na classificação.
2. Injeção de ausentes e/ou outliers **somente no treino**, garantindo que o teste permaneça limpo e representando o fenômeno real.
3. Tratamento ajustado **apenas com o treino**, para evitar vazamento de dados.
4. Pipeline `StandardScaler` (ou `RobustScaler`) + modelo.
5. Avaliação no teste.

**Modelos:** Regressão Logística ou Linear, KNN (k = 5) e Random Forest (100 árvores). Quando um tratamento deixa menos de 10 linhas (ou uma só classe) no treino, usa-se um modelo ingênuo (`Dummy`), que representa o que sobra na prática.

### **Experimentos**

**Experimento 1 - Dados Ausentes**

 - **Taxas:** 5% a 40% das células de treino injetadas, sob MCAR, MAR, MNAR.
 - **Estratégias comparadas:** exclusão de linhas, média, mediana, KNN, MICE (`IterativeImputer`).
 - **Avaliações de modelos:** 9.600

**Experimento 2 - Outliers**

 - **Taxas:** 5%, 10% ou 20% das linhas de treino injetadas, com 30% dos atributos recebendo média ± 5 a 10 desvios-padrão.
 - **Estratégias comparadas:** nenhum, z-score, remoção por IQR, winsorização, Isolation Forest, RobustScaler.
 - **Avaliações de modelos:** 2.880

**Experimento 3 - Combinado**

 - **Taxas:** 10% das linhas com outliers + 20% de células ausentes (MCAR).
 - **Estratégias comparadas:** sete pipelines, incluindo as duas ordens (imputar antes ou depois de winsorizar).
 - **Avaliações de modelos:** 960

### **Análise estatística**

São utilizados testes não paramétricos e pareados. O **Friedman** verifica se existe diferença entre as estratégias em cada cenário. O **Wilcoxon** compara cada estratégia com uma referência (imputação pela média, "nenhum" tratamento de outliers). O nível de significância é de 5%.

## **Resultados**

![Desempenho por estratégia de imputação](figures/fig1_ausentes_clf.png)

Com os experimentos foram obtidos os seguintes resultados:

- **Excluir linhas é a pior opção**, pois com só 10% das células ausentes restam 4% das linhas do Breast Cancer.
- **O mecanismo de ausência influencia o desempenho dos modelos.** Sob MNAR com 40% de ausentes, o F1 da Regressão Logística caiu para 0,860 com a mediana, enquanto o MICE o manteve em 0,967. O MICE foi a melhor imputação na classificação, e o KNN, na regressão.
- **Outliers prejudicam de forma relevante somente o modelo linear.** Enquanto o RMSE da Regressão Linear subiu 13,6% com 20% de outliers, a winsorização resolveu o problema sem descartar dados. Por sua vez, no Breast Cancer, o IQR removeu 30% do treino mesmo sem nenhum outlier injetado.
- **O RobustScaler não trata outliers na Regressão Linear**, visto que o resultado foi idêntico ao de não tratar (p = 1).
- **No cenário combinado, o tratamento dos outliers influenciou o desempenho, mas não foram encontradas diferenças estatisticamente significativas entre as ordens de aplicação das etapas.** Nenhuma das 12 comparações entre as duas ordens apresentou p < 0,05.
- **O MICE combinado com Regressão Linear apresentou instabilidade com 40% de ausentes.** O RMSE mediano foi 184, contra aproximadamente 55 do treino limpo. Usar `sample_posterior=True` ou o modelo Ridge corrigiu o problema, o que sugere multicolinearidade como causa.