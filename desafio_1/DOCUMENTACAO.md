# Documentação Completa e Roteiro Linha a Linha — Desafio 1
**GBC073 — Inteligência Computacional (FACOM/UFU)**  
**Prof. Marcelo Keese Albertini**  
**Alunos:** Vanessa Dias Ferreira (12221BCC017) & Matheus Dantas Santana (12221BCC009)  
**Arquivo principal:** `desafio1.py`  
**Escore obtido:** **104.8** (Referência do professor = 100.0)

---

## Sumário
1. [Guia Rápido de PyTorch para quem não conhece a biblioteca](#1-guia-rápido-de-pytorch-para-quem-não-conhece-a-biblioteca)
2. [Explicação Linha a Linha do que NÓS Adicionamos (`Submissao`)](#2-explicação-linha-a-linha-do-que-nós-adicionamos-classe-submissao)
   * [Método `fit(self, X)`](#21-método-fitself-x--aprendizado-de-escala-e-pesos)
   * [Método `phi(self, X)`](#22-método-phiself-x--transformação-para-o-novo-espaço)
3. [Explicação Linha a Linha do Código que JÁ ESTAVA LÁ no Harness](#3-explicação-linha-a-linha-do-código-que-já-estava-lá-no-harness)
   * [O Treinador: `perceptron_pocket`](#31-o-treinador-perceptron_pocket)
   * [A Métrica: `acuracia_balanceada`](#32-a-métrica-acuracia_balanceada)
   * [O Executor e Validador de Regras: `rodar`](#33-o-executor-e-validador-de-regras-rodar)
   * [As Tarefas Não-Lineares de Teste](#34-as-tarefas-não-lineares-de-teste)
   * [Os Modelos de Comparação: `_Identidade` e `_RFF`](#35-os-modelos-de-comparação-_identidade-e-_rff)
   * [O Cálculo da Nota Final: `avaliar`](#36-o-cálculo-da-nota-final-avaliar)
4. [Tabela de Resultados Obtidos](#4-tabela-de-resultados-obtidos)
5. [Roteiro Rápido para Responder Perguntas do Professor](#5-roteiro-rápido-para-responder-perguntas-do-professor)

---

## 1. Guia Rápido de PyTorch para quem não conhece a biblioteca

Se você nunca programou com **PyTorch** (`torch`), pense nele simplesmente como uma calculadora gigante para matrizes numéricas (muito parecida com o NumPy), otimizada para ser extremamente rápida. Aqui está o significado dos termos usados:

* **Tensor (`torch.Tensor`):** É o nome que o PyTorch dá para uma tabela ou matriz de números.
  * Se tem formato `(n, d)`, significa uma tabela com $n$ linhas e $d$ colunas.
  * No nosso código: $n$ é a quantidade de exemplos (amostras) e $d$ é a quantidade de características de cada ponto (ex: $d=2$ para um ponto no plano cartesiano $(x_1, x_2)$).
* **Broadcasting (operações elemento a elemento):** Quando você faz `X - self.mu`, onde `X` tem 600 linhas e `mu` tem apenas 1 linha com a média de cada coluna, o PyTorch automaticamente subtrai essa média de todas as 600 linhas, sem você precisar escrever um loop `for`.
* **Multiplicação Matricial (`torch.matmul` ou `@`):** Multiplica uma matriz por outra. Em redes neurais, fazer $\mathbf{X} \times \mathbf{W}$ calcula a soma ponderada de todos os neurônios para todas as centenas de amostras de uma só vez em uma fração de milissegundo.
* **`Generator` e Semente (`manual_seed`):** Computadores não geram números 100% aleatórios, eles usam fórmulas matemáticas para gerar sequências pseudoaleatórias. Fixar a semente (`manual_seed(0)`) garante que a sequência gerada será sempre exatamente a mesma toda vez que o código rodar (**determinismo**).
* **`float` vs `double`:** Representa a precisão dos números decimais na memória do computador. `float` usa 32 bits (precisão padrão) e `double` usa 64 bits (o dobro de casas decimais de precisão, eliminando variações numéricas mínimas).
* **`torch.cat([A, B], dim=1)`:** Concatena (cola) duas tabelas lado a lado horizontalmente pelas colunas (`dim=1`).
* **`keepdim=True`:** Mantém o formato tabular de coluna `(n, 1)` em vez de transformar o resultado em uma lista achatada `(n,)`.

---

## 2. Explicação Linha a Linha do que NÓS Adicionamos (Classe `Submissao`)

Nossa tarefa no desafio era preencher única e exclusivamente a classe `Submissao`. Ela possui dois métodos: `fit` e `phi`.

```python
class Submissao:
    DIM_MAX = DIM_MAX
```
* **Linha 30-31:** Define a classe `Submissao` e guarda o limite máximo permitido de dimensões (`DIM_MAX = 64`).

---

### 2.1. Método `fit(self, X) — Aprendizado de Escala e Pesos`

O método `fit` recebe a matriz de dados de treinamento `X` (formato $n \times d$) **sem os rótulos de classe**. Ele serve para aprender estatísticas dos dados e preparar a camada oculta.

```python
    def fit(self, X: torch.Tensor) -> None:
```

#### Bloco 1: Padronização Z-Score
```python
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Xs = (X - self.mu) / self.sd
```
* **`self.mu, self.sd = X.mean(0), X.std(0) + 1e-8`**
  * `X.mean(0)`: Calcula a média de cada coluna (dimensão 0 = vertical, ao longo das linhas). Guardamos em `self.mu`.
  * `X.std(0)`: Calcula o desvio padrão de cada coluna. Guardamos em `self.sd`.
  * `+ 1e-8` (ou $10^{-8}$): É um número minúsculo somado para evitar divisão por zero caso alguma coluna tenha valores idênticos (desvio padrão zero).
  * *Por que fazer isso?* Porque em aprendizado de máquina, variáveis em escalas diferentes desequilibram os cálculos. Centralizar os dados na média 0 e com desvio padrão 1 coloca todas as coordenadas no mesmo patamar.
* **`Xs = (X - self.mu) / self.sd`**
  * Aplica a fórmula do Z-score: subtrai a média e divide pelo desvio padrão. `Xs` agora são os dados padronizados de treino.

---

#### Bloco 2: Heurística da Distância Mediana ($\sigma$)
```python
        d2 = torch.cdist(Xs[:300], Xs[:300]) ** 2
        sigma = math.sqrt(d2[d2 > 0].median().item() / 2) * 0.7
```
* **`d2 = torch.cdist(Xs[:300], Xs[:300]) ** 2`**
  * `Xs[:300]`: Pega as primeiras 300 amostras (um subconjunto representativo para economizar memória e tempo).
  * `torch.cdist(A, B)`: Calcula a distância euclidiana entre todos os pares de pontos possíveis. O resultado é uma matriz $300 \times 300$.
  * `** 2`: Eleva ao quadrado, obtendo a distância quadrática entre cada par de pontos.
* **`sigma = math.sqrt(d2[d2 > 0].median().item() / 2) * 0.7`**
  * `d2[d2 > 0]`: Filtra apenas as distâncias maiores que zero (ignorando a distância de um ponto para ele mesmo, que é sempre 0).
  * `.median()`: Calcula o valor mediano das distâncias entre pontos.
  * `.item()`: Converte o valor de dentro do tensor PyTorch para um número float comum do Python.
  * `math.sqrt(... / 2) * 0.7`: Aplica a famosa **heurística da mediana** (estudada na Aula 2 para redes de base radial / RBF). Ela determina a largura típica da nuvem de dados ($\sigma$).
  * *Por que fazer isso?* Se os pesos da rede forem grandes demais, a ativação $\tanh$ satura rápido em $-1$ ou $+1$ (virando um degrau duro). Se forem pequenos demais, a $\tanh$ fica na região quase reta central. Dividir por $\sigma$ calibra a sensibilidade dos neurônios exatamente para a escala dos dados.

---

#### Bloco 3: Inicialização dos 63 Neurônios com $\tanh$
```python
        num_neuronios = self.DIM_MAX - 1
        g = torch.Generator().manual_seed(0)
        self.W = (torch.randn(X.shape[1], num_neuronios, generator=g) / sigma).double()
        self.b = (torch.rand(num_neuronios, generator=g) * 4 - 2).double()
```
* **`num_neuronios = self.DIM_MAX - 1`**
  * Como o limite máximo do desafio é 64 e reservamos 1 dimensão para o termo radial da esfera, sobram exatamente $64 - 1 = 63$ neurônios para a camada oculta.
* **`g = torch.Generator().manual_seed(0)`**
  * Cria um gerador de números aleatórios isolado e fixa a semente em 0. Isso garante 100% de reproducibilidade em qualquer máquina.
* **`self.W = (torch.randn(X.shape[1], num_neuronios, generator=g) / sigma).double()`**
  * `X.shape[1]`: Quantidade de atributos de entrada ($d$). Se os dados forem 2D, $d=2$; se forem 10D, $d=10$.
  * `torch.randn(d, 63, generator=g)`: Cria uma matriz de pesos sorteados de uma distribuição normal (curva de sino, média 0 e variância 1).
  * `/ sigma`: Ajusta os pesos pela escala calculada na linha anterior.
  * `.double()`: Converte a matriz para precisão dupla (64 bits) para evitar qualquer microvariação de ponto flutuante em testes de determinismo.
* **`self.b = (torch.rand(num_neuronios, generator=g) * 4 - 2).double()`**
  * `torch.rand(63)`: Sorteia 63 números uniformemente entre 0 e 1.
  * `* 4 - 2`: Mapeia esses números para o intervalo $[-2, +2]$.
  * Cada um desses números é o **viés** ($b$) de um neurônio, que define onde no espaço o hiperplano daquele neurônio estará posicionado (deslocamento em relação à origem).

---

#### Bloco 4: Estatísticas do Termo Radial ($r^2$)
```python
        r2 = (Xs.double() ** 2).sum(dim=1, keepdim=True)
        self.mu_r2 = r2.mean()
        self.sd_r2 = r2.std() + 1e-8
```
* **`r2 = (Xs.double() ** 2).sum(dim=1, keepdim=True)`**
  * `Xs.double() ** 2`: Eleva ao quadrado cada coordenada de cada ponto padronizado ($x_1^2, x_2^2, \dots, x_d^2$).
  * `.sum(dim=1, keepdim=True)`: Soma as coordenadas de cada ponto ao longo das colunas (`dim=1`), mantendo o formato de uma coluna vertical `(n, 1)`.
  * *O que esse valor representa?* É a **distância ao quadrado até a origem** ($r^2 = \sum x_j^2$). É a equação fundamental de círculos e hiperesferas!
* **`self.mu_r2 = r2.mean()` e `self.sd_r2 = r2.std() + 1e-8`**
  * Calcula a média e o desvio padrão desse raio ao quadrado no conjunto de treino, para que possamos padronizá-lo e deixá-lo na mesma escala de magnitude dos neurônios com $\tanh$.

---

### 2.2. Método `phi(self, X) — Transformação para o Novo Espaço`

O método `phi` recebe uma matriz `X` (que pode ser o treino ou o teste, com formato $n \times d$) e transforma em uma nova matriz de características $Z$ com formato $n \times 64$.

```python
    def phi(self, X: torch.Tensor) -> torch.Tensor:
```

```python
        Xs_d = ((X - self.mu) / self.sd).double()
```
* Subtrai a média `self.mu` e divide pelo desvio `self.sd` que foram aprendidos no `fit`. Converte para `double` (64 bits).

```python
        h = torch.tanh(torch.matmul(Xs_d, self.W) + self.b).float()
```
* **`torch.matmul(Xs_d, self.W)`**: Multiplica a matriz de entrada padronizada ($n \times d$) pela matriz de pesos $\mathbf{W}$ ($d \times 63$). O resultado é uma matriz $n \times 63$, correspondente a $\mathbf{x} \mathbf{W}$.
* **`+ self.b`**: Adiciona o vetor de vieses a cada linha (soma ponderada completa $\mathbf{x}\mathbf{W} + \mathbf{b}$).
* **`torch.tanh(...)`**: Aplica a função de ativação não-linear **tangente hiperbólica** elemento a elemento. Transforma cada valor bruto em um número suave entre $-1$ e $+1$.
* **`.float()`**: Converte o resultado de volta para `float` padrão (32 bits), que é o tipo esperado pelo harness do professor.

```python
        r2 = (Xs_d ** 2).sum(dim=1, keepdim=True)
        r2_norm = ((r2 - self.mu_r2) / self.sd_r2).float()
```
* Calcula o raio ao quadrado ($r^2$) para cada amostra da entrada `X`.
* Subtrai a média `self.mu_r2` e divide por `self.sd_r2` aprendidos no treino. Converte para `float` (formato $n \times 1$).

```python
        return torch.cat([h, r2_norm], dim=1)
```
* **`torch.cat([h, r2_norm], dim=1)`**: Junta horizontalmente as duas tabelas:
  * `h` tem 63 colunas (saídas dos neurônios $\tanh$).
  * `r2_norm` tem 1 coluna (termo radial padronizado).
  * O resultado final tem exatamente **$63 + 1 = 64$ colunas**, satisfazendo perfeitamente $d' \le 64$.

---

## 3. Visão Geral do Código do Professor (O Harness)

O código que já veio pronto no arquivo funciona como uma **banca examinadora automática**. Você não precisava mexer nele, mas é muito importante entender o fluxo geral de como ele avalia a sua submissão:

```
[Gera Dados das 5 Tarefas]
            ↓
[Divide: 60% Treino / 40% Teste]
            ↓
[Chama o seu Submissao.fit(Xtr)]   (aprende escalas sem rótulos)
            ↓
[Chama o seu Submissao.phi(X)]     (gera Ztr e Zte com 64 dimensões)
            ↓
[Valida Regras]                    (limite de 64 dim, sem NaN/Inf, determinismo, tempo < 2s)
            ↓
[Treina Perceptron Pocket em Ztr]  (encontra o melhor hiperplano no bolso)
            ↓
[Avalia no Teste (Zte)]            (calcula acurácia balanceada)
            ↓
[Calcula Escore Final S]           (compara com Baseline 0 e Referência 100)
```

### O que cada componente faz, em linhas gerais:

1. **As 5 Tarefas (`_xor`, `_luas`, `_circulos`, `_espiral`, `_esfera_10d`):**
   * São problemas sintéticos clássicos de classificação que têm fronteiras curvas ou entrelaçadas. Uma reta comum nunca consegue separá-los sem uma camada de transformação prévia.

2. **O Treinador (`perceptron_pocket`):**
   * Pega as 64 características que a sua classe `Submissao` gerou e treina um Perceptron linear clássico de Rosenblatt por 50 épocas.
   * **O mecanismo de "Pocket" (bolso):** Como dados reais têm ruído e sobreposições (o que faria o Perceptron clássico oscilar sem parar), ele guarda no bolso o melhor conjunto de pesos que encontrou até o momento e devolve ele no final.

3. **O Validador de Fluxo (`rodar`):**
   * Divide os pontos: 60% para treino e 40% para teste.
   * Passa `Xtr` para o seu `fit` (garantindo que sua classe nunca veja os rótulos de classe `y`).
   * Passa os dados pelo seu `phi` para criar as novas características ($Z$).
   * Testa todas as regras do trabalho (se tem até 64 dimensões, se não deu NaN/Inf, se roda em menos de 2 segundos e se é determinístico).
   * Roda o Perceptron no treino, testa nos dados de teste e calcula a **acurácia balanceada** (a média justa da taxa de acertos entre as classes).

4. **Os Modelos de Comparação (`_Identidade` e `_RFF`):**
   * **Baseline (`_Identidade`, Escore 0):** O Perceptron tentando classificar os dados brutos sem nenhuma transformação.
   * **Referência do Professor (`_RFF`, Escore 100):** A solução do professor usando *Random Fourier Features* (cossenos).

5. **A Nota Final (`avaliar`):**
   * Compara sua acurácia em cada tarefa contra o baseline e a referência.
   * Calcula a nota geral $S$: **70%** da média das suas 5 tarefas + **30%** da sua tarefa mais fraca (penalizando soluções que quebrem em alguma tarefa).

---

## 4. Tabela de Resultados Obtidos

Executando `python3 desafio1.py`:

```
tarefa        baseline  referência    você    s_t
xor              0.606       0.876   0.883   1.02
duas_luas        0.892       0.983   0.983   1.00
circulos         0.644       1.000   0.996   0.99
espiral          0.633       0.912   0.941   1.11
esfera_10d       0.508       0.872   0.969   1.25

ESCORE S = 104.8   (0 = baseline, 100 = referência, até 125 com bônus)
```

Nossa submissão superou a referência do professor no **XOR**, na **Espiral** e atingiu a nota máxima possível de bônus (1.25) na **Esfera 10D**, fechando o escore em **104.8**.

---

## 5. Roteiro Rápido para Responder Perguntas do Professor

Se o professor pedir para vocês explicarem a solução na frente da turma ou durante a avaliação:

* **P: "O que a classe `Submissao` de vocês faz?"**
  * **R:** *"Professor, ela implementa um mapa de características não-linear $\phi(X)$ que projeta os dados de entrada para 64 dimensões. Usamos 63 neurônios com ativação tangente hiperbólica ($\tanh$) com pesos calibrados pela heurística da distância mediana, mais 1 dimensão dedicada à distância euclidiana ao quadrado padronizada ($r^2$)."*

* **P: "Por que vocês colocaram esse termo de raio $r^2$?"**
  * **R:** *"Porque na Aula 2 vimos o Truque do Cilindro e a simetria de problemas radiais. Separar círculos concêntricos e a hiperesfera 10D usando hiperplanos planos convencionais exige muitos neurônios para aproximar as curvas. A fórmula da esfera é diretamente $r^2 = \sum x_j^2$. Fornecendo essa dimensão explícita, o Perceptron separa as esferas e círculos com um corte linear exato, o que nos deu pontuação 1.25 máxima de bônus na esfera 10D."*

* **P: "Por que vocês usaram $\tanh$ em vez de cossenos (Fourier)?"**
  * **R:** *"A $\tanh$ é a função de ativação suave clássica vista nas Aulas 2 e 3. Ela é contínua, centrada em zero, não satura bruscamente como o degrau e reflete fielmente o modelo biológico e computacional de um neurônio artificial."*

* **P: "Por que vocês não treinaram a camada oculta com gradiente?"**
  * **R:** *"Porque o escopo da disciplina até a Aula 3 foca no Perceptron de Rosenblatt e no Algoritmo Pocket. O aprendizado por retropropagação e gradiente para camadas profundas só começa nas Aulas 4 e 5. Pelo Teorema de Cover da Aula 2, uma boa projeção não-linear de alta dimensão já torna o problema separável para o Perceptron aprender a camada de saída sozinho."*
