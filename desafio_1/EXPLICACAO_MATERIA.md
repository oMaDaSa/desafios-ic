# Guia Teórico Resumido — Da Matéria ao Código (Aulas 1 a 3)
**GBC073 — Inteligência Computacional (FACOM/UFU)**  
**Prof. Marcelo Keese Albertini**  
**Alunos:** Vanessa Dias Ferreira & Matheus Dantas Santana

---

## Para que serve este documento?
Se você precisa entender **por que** o código do Desafio 1 foi feito dessa forma e **como explicar isso para o professor** sem se perder em equações complicadas ou detalhes do PyTorch, este resumo contém exatamente os conceitos das **Aulas 1, 2 e 3** que fundamentam a solução.

---

## 1. O Ponto de Partida: O que é um Perceptron? (Aula 1)

O **Perceptron** (criado por Frank Rosenblatt em 1958) é o bloco mais fundamental de uma rede neural artificial.

### Como ele funciona:
Imagine que você recebe vários números de entrada sobre um objeto (por exemplo, tamanho $x_1$ e peso $x_2$). O Perceptron faz o seguinte:
1. Multiplica cada entrada por um peso de importância ($w_1, w_2$).
2. Soma tudo e adiciona um valor de ajuste chamado **viés** ($b$, de *bias*):
   $$\text{soma} = w_1 x_1 + w_2 x_2 + b$$
3. Passa essa soma por uma **função degrau** (limiar):
   * Se a soma for maior que zero $\to$ responde **Classe 1**.
   * Se for menor ou igual a zero $\to$ responde **Classe 0** (ou -1).

### A Geometria do Perceptron: Uma Reta no Espaço
Geometricamente, a equação $w_1 x_1 + w_2 x_2 + b = 0$ representa uma **reta** (em 2 dimensões), um **plano** (em 3 dimensões) ou um **hiperplano** (em mais dimensões).
* De um lado da reta, ele prevê positivo; do outro, negativo.
* O Perceptron é, por definição, um **classificador linear**.

---

## 2. A Muralha: O Problema da Não-Separabilidade Linear (Aula 1 & 2)

O Perceptron consegue aprender funções lógicas simples como **AND** (E) e **OR** (OU), porque você consegue traçar uma linha reta separando os pontos 0 dos pontos 1.

No entanto, em 1969, Marvin Minsky e Seymour Papert publicaram um livro provando que o Perceptron **é incapaz de resolver o problema do XOR** (OU Exclusivo):
* No XOR, os pontos da mesma classe ficam em cantos opostos (uma diagonal é 1, a outra diagonal é 0).
* **Nenhuma linha reta no mundo** consegue separar essas duas classes!
* Na vida real, problemas como espirais, círculos concêntricos e luas entrelaçadas também **não são linearmente separáveis**.

---

## 3. A Solução: Mapa de Características e Camada Oculta (Aulas 1 e 2)

Se uma única reta não consegue separar os dados no espaço original de entrada $\mathbf{x}$, o que fazemos?
**Nós mudamos o espaço!**

### A Ideia Central do Desafio ($\phi$):
Em vez de entregar os pontos originais $(x_1, x_2)$ direto para o Perceptron, nós passamos esses pontos primeiro por uma função de transformação chamada **$\phi(\mathbf{x})$** (mapa de características):
$$\mathbf{x} \in \mathbb{R}^d \xrightarrow{\quad\phi\quad} \mathbf{z} \in \mathbb{R}^{d'}$$

Essa transformação $\phi$ faz o papel de uma **camada oculta** de neurônios:
1. Ela calcula várias transformações não lineares sobre os pontos.
2. Cada neurônio oculto dobra, estica ou corta o espaço.
3. No novo espaço gerado $\mathbf{z}$, os pontos que antes estavam misturados e impossíveis de separar agora ficam arranjados de modo que **um corte reto (hiperplano) consegue separá-los com facilidade!**

---

## 4. O Teorema de Cover: Por que subir a dimensão resolve? (Aula 2)

O professor estipulou no enunciado do desafio: sua função $\phi(X)$ pode aumentar a dimensão dos dados até o limite máximo de **64 dimensões** ($d < d' \le 64$).

### O que diz o Teorema de Cover (Thomas Cover, 1965):
> *"Se você projetar um conjunto de pontos não-lineares para um espaço de dimensão significativamente maior através de funções não-lineares aleatórias, a probabilidade de esses pontos se tornarem linearmente separáveis cresce drasticamente, aproximando-se de 1."*

### A Analogia da Folha Amassada:
* Pense em bolinhas azuis e vermelhas misturadas em uma folha de papel 2D de modo que você não consegue passar uma linha reta separando-as.
* Se você permitir uma 3ª dimensão (levantar algumas partes do papel em relevo), você pode agora passar uma folha de papelão reta (plano 3D) que corta as bolinhas azuis por cima e deixa as vermelhas por baixo.
* Ao jogar os dados de $2$ ou $10$ dimensões para **64 dimensões**, o Teorema de Cover garante que o Perceptron linear quase certamente conseguirá encontrar uma reta/plano separador.

---

## 5. As Funções de Ativação: Por que usar $\tanh$ e não Degrau? (Aulas 2 e 3)

Na camada oculta, cada um dos neurônios calcula uma combinação das entradas e passa por uma **função de ativação**.

* **Por que não a função degrau?**
  A função degrau dá apenas saltos bruscos (0 ou 1). Sua inclinação (derivada) é zero em quase todo lugar. Ela não informa se um ponto está "quase" na fronteira ou "muito longe" dela.
* **Por que a Tangente Hiperbólica ($\tanh$)?**
  A $\tanh$ é uma curva suave em formato de "S":
  * Seus valores variam suavemente entre **-1 e +1**.
  * É centrada em zero (valores negativos viram negativos, positivos viram positivos).
  * Em vez de uma barreira dura e cega, ela gera uma transição suave e rica em gradientes, permitindo que os 63 neurônios desenhem várias curvas contínuas pelo espaço.

---

## 6. O Truque da Simetria Radial: Círculos e Esferas (Aula 2)

Na Aula 2, o professor discute como redes representam classificadores e apresenta o **"Truque do Cilindro"** e as **Redes RBF (Radial Basis Functions)**.

### O Problema do Círculo:
Imagine dois círculos concêntricos (uma bola no centro e um anel ao redor).
* Tentar separar um círculo usando apenas retas exige um polígono com dezenas ou infinitas retas (um neurônio para cada lado do polígono).
* Em 10 dimensões (como a tarefa `esfera_10d`), aproximar uma hiperesfera por hiperplanos planos é extremamente ineficiente e sofre com a maldição da dimensionalidade.

### A Sacada Matemática:
Qual é a definição de um círculo ou esfera?
$$\text{raio}^2 = x_1^2 + x_2^2 + \dots + x_d^2$$
A distância ao quadrado até a origem é **uma única fórmula**!
* Se criarmos uma característica extra que calcula a soma dos quadrados das variáveis ($r^2$), no novo espaço essa característica é uma reta direta:
  * Pontos do círculo interno têm $r^2$ pequeno.
  * Pontos do anel externo têm $r^2$ grande.
* O Perceptron só precisa traçar um corte simples: *"se $r^2 > \text{limiar}$, é classe 1, senão classe 0"*.
* É por isso que reservamos **1 dimensão para o termo radial ($r^2$)** e **63 dimensões para os neurônios $\tanh$**, totalizando as 64 dimensões permitidas!

---

## 7. O Algoritmo do Perceptron e o Algoritmo Pocket (Aula 3)

Depois que a nossa classe `Submissao` transforma os dados brutos $X$ nas 64 características $Z$, quem entra em ação é o algoritmo de treinamento fornecido pelo professor: o **Perceptron Pocket**.

### A Regra de Rosenblatt (1958):
O Perceptron começa com pesos zerados ($\mathbf{w} = \mathbf{0}$) e olha amostra por amostra:
* Se ele acertar a previsão da amostra $\mathbf{x}_i$, não faz nada.
* Se ele **errar**:
  * Se a amostra era positiva (+1) e ele disse negativo: ele soma $\mathbf{x}_i$ aos pesos ($\mathbf{w} \leftarrow \mathbf{w} + \mathbf{x}_i$).
  * Se a amostra era negativa (-1) e ele disse positivo: ele subtrai $\mathbf{x}_i$ dos pesos ($\mathbf{w} \leftarrow \mathbf{w} - \mathbf{x}_i$).
  * Em fórmula única (com rótulos $y \in \{-1, +1\}$): $\mathbf{w} \leftarrow \mathbf{w} + \eta \, y_i \, \mathbf{x}_i$.

### Quando o Perceptron Trava (Teorema de Novikoff):
* Se os dados forem **perfeitamente separáveis**, o Teorema de Novikoff prova que o Perceptron para em um número finito de passos.
* Mas se os dados tiverem **ruído, sobreposição ou imperfeições** (como em quase todos os dados reais), o algoritmo clássico **nunca para**: ele fica mudando os pesos para tentar corrigir o ruído e estraga o que já tinha acertado, oscilando eternamente!

### A Solução: O Algoritmo Pocket (Gallant, 1990)
O que o algoritmo Pocket faz para resolver isso?
1. Ele mantém um vetor de pesos atual $\mathbf{w}$ que continua andando e corrigindo erros.
2. Mas ele guarda no **"bolso"** (*pocket*) o **melhor vetor de pesos ($\mathbf{w}_{\text{melhor}}$)** que já conseguiu a maior acurácia no conjunto de treino até aquele momento.
3. Ao final de todas as épocas (iterações), ele descarta o $\mathbf{w}$ atual e devolve o que estava guardado no bolso.

---

## 8. Por que NÃO treinamos a Camada Oculta com Gradiente? (O Escopo das Aulas 1 a 3)

Uma pergunta muito comum de prova ou do professor:
> *"Por que vocês sortearam os pesos da camada oculta aleatoriamente em vez de treiná-los com Backpropagation (descida de gradiente)?"*

### A Resposta Correta e Teórica:
1. **Escopo Teórico das Aulas 1 a 3:** A disciplina só introduz derivadas parciais, descida de gradiente e o algoritmo de retropropagação (*backpropagation*) a partir da **Aula 4 e Aula 5**.
2. **O Problema da Atribuição de Crédito:** Na Aula 3, o professor explica o dilema histórico: o Perceptron sabe atualizar a camada de saída porque nós sabemos se a saída final errou ou acertou. Mas para os neurônios internos da camada oculta, **ninguém sabe qual deveria ser a resposta individual de cada um**.
3. **Poder das Projeções Fixas:** O Teorema de Cover e as Redes de Projeção Aleatória (como Extreme Learning Machines e RFF) provam que **não é obrigatório treinar a camada oculta** para resolver problemas não-lineares; basta que ela projete para um espaço rico o suficiente e deixe o classificador linear da saída fazer o trabalho.

---

## Resumo em Uma Tabela: Como a Teoria se Conecta ao Código

| Conceito da Matéria | Onde está nos Slides? | Onde está no nosso Código? | O que faz na prática? |
| :--- | :--- | :--- | :--- |
| **Padronização (Z-Score)** | Pré-processamento clássico | `(X - self.mu) / self.sd` | Coloca todas as variáveis na mesma escala para evitar que uma coluna domine as outras. |
| **Heurística de Escala ($\sigma$)** | Aula 2 (RBF / Largura de base) | `d2[d2 > 0].median()` | Ajusta a inclinação da $\tanh$ de acordo com a distância típica entre os pontos de treino. |
| **Projeção em Alta Dimensão** | Aula 2 (Teorema de Cover) | 63 neurônios na matriz `self.W` | Eleva a dimensionalidade para desembaraçar espirais, luas e XOR. |
| **Ativação Não-Linear Suave** | Aulas 2 e 3 ($\tanh$) | `torch.tanh(...)` | Cria regiões de transição contínuas e flexíveis no espaço de decisão. |
| **Simetria Esférica / Distância** | Aula 2 (Truque do Cilindro / RBF) | Termo radial `r2 = sum(x^2)` | Resolve de forma exata e elegante círculos concêntricos e a hiperesfera 10D. |
| **Classificador Linear com Bolso** | Aula 3 (Rosenblatt + Pocket) | `perceptron_pocket(...)` | Encontra o hiperplano que melhor separa as 64 características no treino. |
