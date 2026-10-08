# Guia Definitivo: A Teoria de Inicialização que Você Precisa Saber

**Disciplina:** GBC073 — Inteligência Computacional (FACOM / UFU)  
**Assunto:** Inicialização de Pesos e Propagação de Sinal em Redes Neurais Profundas  
**Objetivo deste guia:** Explicar a teoria de forma clara, direta e rigorosa, exatamente no nível necessário para dominar a disciplina, entender a dedução matemática e responder a qualquer pergunta do professor.

---

## 1. Glossário dos Termos Fundamentais

Antes de entrar nas contas, vamos definir claramente os três conceitos que mais geram dúvidas:

### A. O que é a Pré-Ativação ($z$)?
Numa camada linear qualquer de uma rede neural:
$$z = W \cdot x + b$$
- **Pré-ativação ($z$):** É o resultado numérico da transformação afim/linear (multiplicação de matrizes e soma de bias) **ANTES** de aplicar a função não linear.
- **Ativação pós-não-linearidade ($a$ ou $f(z)$):** É o valor obtido **DEPOIS** de passar $z$ pela função de ativação ($a = \tanh(z)$ ou $a = \mathrm{ReLU}(z)$).
- **Por que monitoramos $\mathrm{Var}(z)$ no "Raio-X"?**  
  Porque a pré-ativação $z$ é a ponte direta que conecta uma camada à próxima. Se $\mathrm{Var}(z)$ colapsar para valores próximos de zero (ex: $10^{-30}$), os neurônios deixam de receber sinal (Vanishing Gradient). Se $\mathrm{Var}(z)$ explodir para valores gigantescos (ex: $10^{35}$), o computador sofre overflow numérico e o cálculo da perda vira `NaN` (Exploding Gradient).

### B. O que é $s^2$ e o que é $s$?
Ao inicializar uma rede neural, os pesos $W$ são sorteados de uma distribuição estatística (geralmente uma Gaussiana/Normal centrada em zero):
$$W_{ij} \sim \mathcal{N}(0, s^2)$$
- **$s^2$** é a **variância** da distribuição dos pesos ($\mathrm{Var}(W) = s^2$).
- **$s = \sqrt{s^2}$** é o **desvio padrão** (*standard deviation*) dessa distribuição.
- **No código PyTorch:** A função `W.normal_(mean=0.0, std=desvio)` exige como argumento o **desvio padrão** $s$, e não a variância $s^2$. Por isso, no código, calculamos sempre a raiz quadrada:
  ```python
  desvio = math.sqrt(1.05 / fan_in)  # desvio = s
  ```

### C. O que é a "Esperança da Função" ($\mathbb{E}[f(z)^2]$)?
Na teoria das probabilidades, a **Esperança** ($\mathbb{E}[\cdot]$) representa a média estatística teórica (valor esperado) de uma variável aleatória contínua.
- Suponha que a entrada $z$ chega ao neurônio distribuída como uma Normal padrão com média zero e variância unitária: $z \sim \mathcal{N}(0, 1)$.
- Quando aplicamos a função de ativação $f(z)$, cada valor gerado ao quadrado é $f(z)^2$.
- O termo **$\mathbb{E}[f(z)^2]$** é o segundo momento da ativação:
  $$\mathbb{E}[f(z)^2] = \int_{-\infty}^{\infty} [f(z)]^2 \cdot \frac{1}{\sqrt{2\pi}} e^{-z^2/2} \, dz$$
- **Intuição física:** $\mathbb{E}[f(z)^2]$ mede a **"energia" ou proporção de variância** que a função de ativação deixa passar!
  - Para uma função linear (identidade $f(z) = z$): a energia não se altera: $\mathbb{E}[z^2] = 1.0$.
  - Para a $\mathrm{ReLU}(z) = \max(0, z)$: toda a metade negativa ($z < 0$) é zerada. Como uma metade inteira desaparece, a energia média cai exatamente pela metade: $\mathbb{E}[\mathrm{ReLU}(z)^2] = 0.5$.
  - Para a $\tanh(z)$: para pequenas amplitudes de entrada, $\tanh(z) \approx z - \frac{z^3}{3}$. O ganho médio de energia fica ligeiramente abaixo de 1 (aproximadamente $\frac{1}{1.05}$ na faixa de operação da rede).

---

## 2. Por que a Inicialização é Tão Importante?

Imagine uma rede neural profunda com **48 camadas lineares em sequência**:
$$x \xrightarrow{W_1} z_1 \xrightarrow{f} a_1 \xrightarrow{W_2} z_2 \xrightarrow{f} a_2 \dots \xrightarrow{W_{48}} z_{48}$$

Neste desafio, temos **três restrições impostas**:
1. **Sem BatchNorm / LayerNorm**: nenhuma camada normaliza as ativações durante a propagação.
2. **Sem Conexões Residuais (Skip Connections / ResNet)**: o sinal é forçado a atravessar todas as 48 matrizes de peso sequencialmente.
3. **Otimizador SGD simples fixo**: taxa de aprendizado $0.05$ e momento $0.9$, sem taxas adaptativas por peso (como no Adam).

Em 4 camadas ($L=4$), quase qualquer inicialização funciona. Mas em **48 camadas**, qualquer desvio multiplicativo gera um **efeito bola de neve**:
- Se cada camada multiplicar a variância por **$0.8$**: após 48 camadas, $(0.8)^{48} \approx 2 \times 10^{-5}$ (o sinal encolhe).
- Se cada camada multiplicar a variância por **$0.2$** (como o baseline uniforme de tanh): $(0.2)^{48} \approx 10^{-34}$ (o sinal simplesmente some).
- Se cada camada multiplicar a variância por **$1.5$**: $(1.5)^{48} \approx 3 \times 10^8$.
- Se cada camada multiplicar a variância por **$5.0$**: $(5.0)^{48} \approx 3 \times 10^{33}$ (os números estouram a precisão do computador e viram `NaN`).

Portanto, **a única forma de uma rede de 48 camadas sobreviver sem normalização é fazer com que o multiplicador de escala a cada camada seja exatamente igual a 1.0**.

---

## 3. As Duas Grandes Falhas em Redes Profundas

### A. Gradiente Desaparecendo (*Vanishing Gradient*)
- **No Forward:** A variância das pré-ativações vai encolhendo a cada camada. Na camada 48, a amplitude é da ordem de $10^{-33}$.
- **No Backward:** Pela regra da cadeia, o gradiente retropropagado é multiplicado pelas matrizes transpostas $W^T$ e pelas derivadas $f'(z)$. O gradiente que alcança as primeiras camadas é infinitesimal ($10^{-16}$).
- **Consequência:** Os pesos das primeiras camadas não se atualizam. A rede não aprende e sua acurácia fica no chute aleatório (ex: 10% a 12.6%).
- **Exemplo clássico:** Tanh com pesos uniformes pequenos $U(-0.05, 0.05)$ (baseline).

### B. Gradiente Explodindo (*Exploding Gradient*)
- **No Forward:** A variância cresce a cada camada. Em poucas camadas, as ativações alcançam $10^{15}$, $10^{30}$.
- **No Backward:** Os gradientes explodem na mesma proporção. O passo do SGD tenta aplicar incrementos astronômicos aos pesos.
- **Consequência:** Ao calcular a entropia cruzada (`CrossEntropyLoss`), ocorre *overflow* de ponto flutuante de 32 bits, resultando em **`perda = NaN`** imediatamente.
- **Exemplo clássico:** ReLU com pesos normais de desvio alto $\mathcal{N}(0, 0.2^2)$.

---

## 4. A Quebra de Simetria: Por que não inicializar com Zero?

Se inicializarmos todos os pesos e bias com zero ($W = 0, b = 0$):
1. **No Forward:** $z = Wx + b = 0$. Todas as ativações são nulas.
2. **No Backward:** O gradiente em relação aos pesos é:
   $$\frac{\partial \mathcal{L}}{\partial W_{ij}} = \delta_i \cdot x_j = 0$$
3. Como todas as entradas internas são zero, o gradiente é nulo. E mesmo se houvesse entrada não-nula, todos os neurônios da camada oculta receberiam **exatamente o mesmo gradiente**, atualizando-se para valores idênticos.
4. Ter 256 neurônios com pesos idênticos equivale matematicamente a ter **apenas 1 neurônio**. A rede perde a capacidade de aprender representações distintas.

> **Resumo conceitual:**  
> *"Os pesos precisam ser aleatórios para quebrar a simetria entre os neurônios, permitindo que cada um se especialize em padrões diferentes dos dados."*

---

## 5. A Dedução da Fórmula Universal de Inicialização

Considere o neurônio $i$ de uma camada linear com $\mathrm{fan\_in}$ entradas:
$$z'_i = \sum_{j=1}^{\mathrm{fan\_in}} W_{ij} \cdot f(z_j) + b_i$$

Assumindo que os pesos $W_{ij}$ e as ativações $f(z_j)$ são variáveis aleatórias independentes com média zero:
$$\mathrm{Var}(z') = \mathrm{fan\_in} \cdot \mathrm{Var}(W) \cdot \mathrm{Var}(f(z))$$

Como $\mathrm{Var}(W) = s^2$ e para variáveis de média zero $\mathrm{Var}(f(z)) = \mathbb{E}[f(z)^2]$:
$$\mathrm{Var}(z') = \mathrm{fan\_in} \cdot s^2 \cdot \mathbb{E}[f(z)^2]$$

Para que a variância seja perfeitamente conservada camada a camada ($\mathrm{Var}(z') = \mathrm{Var}(z) = 1$):
$$\mathrm{fan\_in} \cdot s^2 \cdot \mathbb{E}[f(z)^2] = 1$$

Isolando a variância dos pesos ($s^2$):
$$\mathbf{s^2 = \frac{1}{\mathrm{fan\_in} \cdot \mathbb{E}[f(z)^2]}} \implies \mathbf{s = \sqrt{\frac{1}{\mathrm{fan\_in} \cdot \mathbb{E}[f(z)^2]}}}$$

Esta equação é a base de todas as inicializações modernas:
- **Identidade / Linear ($f(x) = x$):** $\mathbb{E}[z^2] = 1 \implies s = \sqrt{\frac{1}{\mathrm{fan\_in}}}$ (**LeCun / Xavier**)
- **ReLU ($f(x) = \max(0, x)$):** $\mathbb{E}[f(z)^2] = 0.5 \implies s = \sqrt{\frac{2}{\mathrm{fan\_in}}}$ (**He / Kaiming**)
- **Tanh ($f(x) = \tanh(x)$):** Para pequenas amplitudes, $\mathbb{E}[\tanh(z)^2] \approx \frac{1}{1.05} \mathrm{Var}(z) \implies s = \sqrt{\frac{1.05}{\mathrm{fan\_in}}}$ (**Ganho Calibrado**)

---

## 6. Por que Usamos Tanh com Fator 1.05 em vez de ReLU ou LeakyReLU?

Ao analisar redes com 48 camadas consecutivas sem normalização, surgem diferenças cruciais entre as famílias de ativação:

### 1. O Problema da Média Positiva (Assimetria) em ReLU e LeakyReLU:
- Tanto a ReLU quanto a LeakyReLU são assimétricas: para valores positivos a inclinação é $1.0$, enquanto para valores negativos é $0.0$ ou $0.05$.
- Quando a entrada tem média zero, a saída da ReLU/LeakyReLU tem **média positiva estritamente maior que zero**:
  $$\mathbb{E}[\mathrm{ReLU}(z)] = \frac{1}{\sqrt{2\pi}} \approx 0.3989 > 0$$
- Em 48 camadas consecutivas, essa média positiva vai acumulando camada após camada (**mean drift**). As pré-ativações sofrem um deslocamento progressivo, empurrando os neurônios para fora da região de equilíbrio.

### 2. A Vantagem da Simetria Ímpar da Tanh:
- A função $\tanh$ possui simetria ímpar perfeita: $\tanh(-x) = -\tanh(x)$.
- Se a distribuição de $z$ for simétrica em torno de zero, a média da saída é **identicamente zero**:
  $$\mathbb{E}[\tanh(z)] = 0$$
- Ao longo de 48 camadas, **não há nenhum deslocamento de viés**. A média permanece em zero absoluto do início ao fim da rede.

### 3. Limitação Física e Quase-Linearidade:
- **Anti-explosão:** A imagem da $\tanh$ é restrita a $(-1, 1)$. Nenhuma ativação pode crescer indefinidamente.
- **Quase-linearidade na origem:** Para pequenos valores ($|z| \ll 1$), $\tanh(z) \approx z$ e a derivada $\tanh'(z) \approx 1.0$. Com o fator calibrado $s = \sqrt{\frac{1.05}{\mathrm{fan\_in}}}$, a rede opera continuamente na zona linear de máximo fluxo de gradiente, eliminando simultaneamente o desvanecimento e a saturação.

---

## 7. Dependência dos Dados e Tratamento Especial em Redes Rasas ($L=4$)

### 1. Dependência da Entrada ($\mathrm{fan\_in}$):
- Na primeira camada linear, o $\mathrm{fan\_in}$ varia de acordo com o dataset:
  - **MNIST / FashionMNIST:** $28 \times 28 = 784$
  - **CIFAR-10:** $32 \times 32 \times 3 = 3072$
  - **Camadas internas:** $256$
- Para que o sinal entre com a mesma escala em qualquer conjunto de dados, o divisor $\sqrt{\mathrm{fan\_in}}$ equilibra o sinal automaticamente.

### 2. Por que Ajustar Redes Rasas ($L=4$)?
- Em redes de 4 camadas, não existe o risco de desaparecimento de sinal que ocorre em 48 camadas. O desafio em $L=4$ é conferir **separabilidade aos logits de saída** logo nas primeiras épocas:
  - No **MNIST e FashionMNIST ($L=4$)**, adotar fator `1.35` acelera a discriminação entre classes.
  - No **CIFAR-10 ($L=4$)**, manter `1.05` e aumentar a última camada em `1.5x` (`desvio *= 1.5`) produz o contraste de pontuação ideal para a função Softmax, maximizando a acurácia sem desestabilizar o treinamento.
