# Predição Conforme para Modelos Lineares Generalizados na Previsão das Notas do ENEM

> **Disciplina:** Reconhecimento de Padrões
> **Período:** 2026.2
> **Autores:** Yago Pontes · Mateus Oliveira
> **Dados:** Microdados ENEM 2019, INEP

---

## Visão Geral

Este projeto implementa um GLM (Modelo Linear Generalizado) com seleção automática de distribuição e um módulo de **predição conforme por split conformal** (*Split Conformal Prediction*). O objetivo é prever a nota do ENEM e quantificar a incerteza das previsões por meio de intervalos (regressão) ou conjuntos de predição (classificação binária) com cobertura marginal de no mínimo $1-\alpha$.

O fluxo implementado é:

1. Escolha da distribuição da variável resposta (heurística sobre o suporte e as estatísticas amostrais) ou definição manual.
2. Teste de aderência da distribuição escolhida.
3. Escolha da função de ligação canônica correspondente.
4. Ajuste por IRLS (*Iteratively Reweighted Least Squares*), com deviance como critério de convergência.
5. Calibração conforme em um conjunto separado e construção dos intervalos ou conjuntos de predição.

---

## Estrutura do Repositório

```
.
├── DataSet/
│   ├── NewDatasetENEM2019.csv        # Amostra de 10.000 registros dos microdados do ENEM
│   ├── filtrarMicroDadosENEM.ipynb   # Tratamento, visualização e EDA geral
│   └── exibirMicroDadosENEM.ipynb    # Testes com o modelo e apresentação dos resultados
│
├── Model/
│   ├── Utils/
│   │   ├── Adhesion.py               # Testes de aderência (Binomial, Poisson, Normal, Gamma) e critério de Carleman
│   │   └── LinkFunctions.py          # Funções de ligação, variância, deviance e IRLS
│   ├── ConformalGLM.py               # ConformalGLM (herda GLMBase): split conformal e divisão dos dados
│   └── GLM.py                        # GLMBase: seleção de distribuição, teste de aderência, IRLS e previsão
│
└── README.md
```

### Pasta `DataSet`

Contém os experimentos propriamente ditos:

- **`filtrarMicroDadosENEM.ipynb`**: notebook de tratamento dos dados, visualização e análise exploratória (EDA) geral do trabalho.
- **`exibirMicroDadosENEM.ipynb`**: notebook com os testes do modelo e a apresentação dos resultados.
- **`NewDatasetENEM2019.csv`**: o conjunto de dados utilizado nos experimentos.

Os microdados originais do ENEM possuem milhões de linhas, o que tornaria inviável a execução local dos experimentos. Por isso, foram selecionados **10.000 exemplos aleatórios** a partir da base original, e apenas essa amostra é usada nos notebooks.

### Pasta `Model`

Contém os módulos do modelo. `GLM.py` e `ConformalGLM.py` ficam na raiz da pasta, e os módulos auxiliares ficam em `Utils/`, importados como `from Utils.LinkFunctions import *` e `from Utils.Adhesion import *`.### `Utils/Adhesion.py`

- **`AdhesionTest`** (classe abstrata, método `Adhesion(y)`):
  - `CarlemanCriteria(y, k=20)`: verificação **heurística** do critério de Carleman. Calcula termos baseados nos momentos $m_{2i}$ para $i=1,\dots,k$ e checa se as diferenças de segunda ordem são não negativas (tolerância $10^{-4}$). Não é uma verificação formal da condição. Assim como os testes de hipótese nesta seção também são apenas heurísticas para se escolher a função de ligação usada.
  - `ChooseDist(y)`: heurística para escolher a distribuição, retornando também média, variância, assimetria e curtose:
    - duas categorias inteiras → `ber`;
    - inteiros não negativos → `poiss` se a razão variância/média estiver em $(0{,}8;\ 1{,}25)$; caso contrário `bin` se variância < média, ou `poiss` nos demais casos;
    - positivos → `gamma` se assimetria > 0,5, senão `norm`;
    - demais casos → `norm`.
- **Testes implementados:**
  - `Binom`: qui-quadrado com frequências observadas e esperadas (padrão $n=1$).
  - `Poiss`: teste de dispersão com estatística $(n-1)\,\mathrm{var}/\bar{y}$ e distribuição $\chi^2$.
  - `Norm` e `Gamma`: Anderson-Darling via `scipy.stats.goodness_of_fit`, com 1000 amostras de Monte Carlo.

## Componentes

### `Utils/LinkFunctions.py`

Classe abstrata `LinkFunction` com os métodos `Link`, `Inverse`, `Derivative`, `Variance` e `Deviance`, além do método estático `IterativelyReweightedLeastSquares`, que resolve as equações normais ponderadas e aceita regularização L2 leve (não aplicada ao intercepto).

| Classe | Ligação $g(\mu)$ | Variância $V(\mu)$ | Uso |
|:---|:---|:---|:---|
| `Identity` | $\mu$ | $1$ | `norm` |
| `Inverse` | $1/\mu$ | $\mu^2$ | `gamma` |
| `InverseLog` | $\ln \mu$ | $\mu^2$ | `gammaLog` (apenas manual) |
| `Log` | $\ln \mu$ | $\mu$ | `poiss` |
| `Logit` | $\ln\!\big(\mu/(1-\mu)\big)$ | $\mu(1-\mu)$ | `ber` (e `bin`, ver limitações) |

### `GLM.py` — `GLMBase`

Ajusta um GLM por IRLS. Quando `dist` não é informado, a distribuição é escolhida por `AdhesionTest.ChooseDist`. O teste de aderência é feito sobre a amostra completa quando $n \le 100$; para $n > 100$, são feitos `num_ensaios` testes em subamostras de tamanho 100 e os resultados são médios.

| Método | Descrição |
|:---|:---|
| `fit(X, y)` | Seleciona a distribuição (se necessário), inicializa $\beta$ por mínimos quadrados sobre $g(\mu_0)$ e executa o IRLS |
| `predict(X, thresold=0.5)` | Previsão de $\mu$; para `ber`, devolve classes 0/1 |
| `predict_proba(X)` | Probabilidades, somente para `ber` |

### `ConformalGLM.py` — `ConformalGLM(GLMBase)`

Acrescenta calibração conforme ao GLM.

| Método | Descrição |
|:---|:---|
| `train_calibration_test_split(X, y, test_size, calibration_size, random_state, stratify)` | Método estático. Divide os dados em treino, calibração e teste, com estratificação opcional |
| `fit(X_train, y_train, X_cal, y_cal)` | Ajusta o GLM no treino e calibra no conjunto de calibração |
| `conformal_predict(X)` | Regressão: devolve `(inf, sup)`. Classificação (`ber`): devolve uma tupla de classes possíveis para cada observação |

**Escores de não conformidade** (usados na calibração):

- `norm`, `gammaLog`: $s_i = |y_i - \hat y_i|$;
- `poiss`, `gamma`: $s_i = |y_i - \hat y_i| / \sqrt{V(\hat y_i)}$;
- `ber`: $s_i = 1-\hat p_i$ se $y_i = 1$, e $s_i = \hat p_i$ se $y_i = 0$.

**Quantil conforme:** com $n = |\mathcal{D}_{\text{cal}}|$, $k = \lceil (n+1)(1-\alpha) \rceil$ e $\hat q$ é o $k$-ésimo menor escore (com $k$ limitado a $n$). Para $\alpha = 1$, $\hat q = 0$ e o modelo degenera para o GLM tradicional.

**Intervalos:** para regressão, $\hat C(x) = [\hat y - \hat q,\ \hat y + \hat q]$. Para `poiss` e `gamma`, o limite inferior é truncado em zero.

**Conjuntos de predição (classificação):** a classe $c$ entra no conjunto se seu escore for menor ou igual a $\hat q$.

---

## Instalação

Requer **Python 3.12 ou superior** (o código usa `typing.override` e f-strings com aspas aninhadas).

```bash
# Crie e ative um ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# Instale as dependências
pip install numpy scipy scikit-learn
```

Versão mínima recomendada do SciPy: **1.10**, por causa de `goodness_of_fit`.

---

## Uso

```python
import numpy as np
from ConformalGLM import ConformalGLM

# X: matriz de covariáveis (n x p), y: resposta (n,)
X_train, X_cal, X_test, y_train, y_cal, y_test = ConformalGLM.train_calibration_test_split(
    X, y, test_size=0.2, calibration_size=0.2, random_state=42
)

# Distribuição escolhida automaticamente se dist=None
model = ConformalGLM(dist="norm", alpha=0.1)   # cobertura nominal de 90%
model.fit(X_train, y_train, X_cal, y_cal)

# Intervalos de predição no conjunto de teste
lower, upper = model.conformal_predict(X_test)

# Cobertura empírica (PICP) no teste
picp = np.mean((y_test >= lower) & (y_test <= upper))
print(f"PICP: {picp:.3f}")
```

---

## Fundamentos Teóricos

### Modelos Lineares Generalizados

Assume-se $y_i \sim \mathcal{F}(\mu_i)$ pertencente à família exponencial, com $g(\mu_i) = x_i^\top \beta$. O IRLS atualiza $\beta$ a partir de pesos $W_i = 1/\big(V(\mu_i)\,g'(\mu_i)^2\big)$ e da variável de trabalho $z_i = \eta_i + (y_i - \mu_i)\,g'(\mu_i)$.

### Predição Conforme (Split)

Dado $1-\alpha$, o conjunto de treino é separado em $\mathcal{D}_{\text{train}}$ (ajuste do modelo) e $\mathcal{D}_{\text{cal}}$ (calibração). Sob a hipótese de intercambiabilidade, a cobertura marginal satisfaz

$$\mathbb{P}\big(y_{\text{new}} \in \hat C(x_{\text{new}})\big) \geq 1-\alpha.$$

---

## Métricas de Avaliação

As métricas abaixo são definidas na proposta do projeto, mas **ainda não estão implementadas** nos módulos atuais. O PICP pode ser calculado diretamente, como no exemplo de uso.

| Sigla | Nome | Descrição |
|:---:|:---|:---|
| **PICP** | Prediction Interval Coverage Probability | Fração das observações de teste cobertas pelo intervalo |
| **ACE** | Average Coverage Error | Diferença entre a cobertura empírica e $1-\alpha$ |
| **PINAW** | Prediction Interval Normalized Average Width | Largura média normalizada pela amplitude da resposta |
| **MPIW** | Mean Prediction Interval Width | Largura média absoluta dos intervalos |

---

## Limitações Conhecidas

1. **Distribuição `bin` sem suporte completo.** `ChooseDist` pode retornar `"bin"`, mas `GLMBase.__IdentificaDist` não associa nenhum teste a essa opção, o que gera erro (`NameError`). Além disso, `ConformalGLM` só trata `"ber"` como classificação.
2. **Intervalos de `poiss` e `gamma` inconsistentes com o escore.** Os escores são normalizados por $\sqrt{V(\hat y)}$, mas o intervalo é $\hat y \pm \hat q$, sem multiplicar por $\sqrt{V(\hat y)}$. A forma consistente seria $\hat y \pm \hat q\sqrt{V(\hat y)}$.
3. **`gammaLog` nunca é escolhida automaticamente** e não possui teste de aderência próprio.
4. **Critério de Carleman heurístico.** `CarlemanCriteria` não verifica a condição formal; serve apenas como indicação e apenas emite aviso no console.
5. **Seed global.** `GLMBase.__init__` chama `np.random.seed(random_state)`, o que afeta o estado aleatório de todo o processo.
6. **Testes para $n > 100$.** A média dos p-valores de subamostras de tamanho 100 não tem interpretação de teste formal.
7. **Previsão antes do ajuste.** `predict` não inicializa `beta` no construtor; chamá-lo antes de `fit` gera `AttributeError` em vez da exceção prevista no código.
8. **Estimação por MoM não implementada.** A estimação é feita apenas por máxima verossimilhança via IRLS.
9. **Métricas e painel não implementados** nesta versão dos módulos.

---

## Dados

**ENEM 2024, Microdados INEP**

- **Variável resposta prevista:** `NU_NOTA_MT` (nota de Matemática).
- Os microdados devem ser obtidos no portal do [INEP](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados) e colocados em `data/raw/`.
- O pré-processamento (remoção de ausentes, tratamento de nulos e análise de outliers) é feito fora dos módulos descritos aqui.

---

## Referências

1. **Vidoni, P.** (2003). Prediction and Calibration in Generalized Linear Models. *Annals of the Institute of Statistical Mathematics*, 55(1), 169–185.
2. **Dustin, D. & Clarke, B.** (2024). Post-Model-Selection Prediction Intervals for Generalized Linear Models. *Sankhyā A: The Indian Journal of Statistics*. https://doi.org/10.1007/s13171-024-00349-7
3. **Oliveira, R. I., Orenstein, P., Ramos, T. & Romano, J. V.** (2024). Split Conformal Prediction and Non-Exchangeable Data. *Journal of Machine Learning Research*, 25, 1–38.
4. **Kim, T., Lieberman, B., Luta, G. & Peña, E. A.** (2021). Prediction intervals for Poisson-based regression models. *WIREs Computational Statistics*. https://doi.org/10.1002/wics.1568
5. **Wood, G. R.** (2005). Confidence and prediction intervals for generalised linear accident models. *Accident Analysis and Prevention*, 37(2), 267–273.
6. **Pinheiro, H. P., Rodrigues-Motta, M. & Franco, G.** (2015). Modelling performance of students with generalized linear mixed models. *Proceedings of the 60th World Statistics Congress*, ISI.
7. **Feitosa, T. C. & Braga, A. R.** (2024). Aplicações de Aprendizagem de Máquina com dados do INEP: Uma Revisão de Literatura. *IFCE / UFC*, Fortaleza–CE.
8. **Mendes, F. B.** (2024). Investigação dos Principais Fatores que Influenciam o Desempenho dos Estudantes no ENEM no Estado do Piauí, com Ênfase na Utilização de Machine Learning para Previsão das Notas. *TCC — IFPI Campus Uruçuí*.
9. **El Aissaoui, O. et al.** (2019). A Multiple Linear Regression-Based Approach to Predict Student Performance. In *Proceedings of the International Conference on Intelligent Systems and Advanced Computing Sciences*.
10. **Sangsawang, T. & Yang, L.** (2024). Predicting Student Achievement Using Socioeconomic and School-Level Factors. *Manuscript — Rajamangala University of Technology Thanyaburi*.
11. **Thiele, T., Singleton, A., Pope, D. & Stanistreet, D.** (2016). Predicting students' academic performance based on school and socio-demographic characteristics. *Studies in Higher Education*, 41(8), 1424–1446.

---

## Autores

| Nome | GitHub |
|:---|:---|
| **Mateus Oliveira** | [@Mateus030306](https://github.com/Mateus030306) |
| **Yago Pontes** | [@yago-pontes](https://github.com/yago-pontes) |

---

## Licença

Projeto de caráter acadêmico. Consulte o arquivo [`LICENSE`](LICENSE) para detalhes.
