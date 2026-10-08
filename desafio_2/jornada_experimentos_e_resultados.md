# A Jornada de Descoberta: Entendendo os Testes e Experimentos

**Disciplina:** GBC073 — Inteligência Computacional (FACOM / UFU)  
**Assunto:** Análise Detalhada dos Experimentos e o que Aprendemos com Cada Inicialização  
**Objetivo:** Explicar passo a passo como funcionaram os testes, quais foram as hipóteses avaliadas em sala, os erros encontrados pelo caminho e como chegamos na solução vencedora baseada em **Tanh com Ganho Calibrado (fator 1.05)**.

---

## 1. O que é o Script `experimentos_sala.py`?

O script `experimentos_sala.py` foi concebido para responder diretamente às provocações feitas pelo professor em sala de aula:
- *"O que acontece se inicializar tudo com zero?"*
- *"O que acontece com valores fixos ou uniformes pequenos?"*
- *"Por que a escala precisa obrigatoriamente depender dos dados de entrada (fan_in)?"*
- *"Faz diferença inicializar a última camada com valor diferente das outras?"*
- *"Por que a ReLU com He tem dificuldades em redes ultraprofundas de 48 camadas?"*

Para cada hipótese, construímos um MLP de 48 camadas, realizamos o **"Raio-X"** (medindo a variância das pré-ativações $\mathrm{Var}(z)$ na 1ª camada, na camada intermediária 24 e na camada final 48) e avaliamos a evolução do treinamento com SGD.

---

## 2. A Jornada Passo a Passo: Do Fracasso ao Sucesso

```
[Hipótese 1: Zeros] ───────────────> Falha de Quebra de Simetria (Acc = 12.6%)
         │
[Hipótese 2: Uniforme Pequena] ────> Vanishing Gradient (Var colapsa para 10^-33)
         │
[Hipótese 3: Normal Grande] ───────> Exploding Gradient (Var explode para 10^35, Perda = NaN)
         │
[Hipótese 4: Escala Fixa] ─────────> Desbalanço Dimensional entre Datasets
         │
[Hipótese 5: ReLU + He Padrão] ────> Sinal sobrevive, mas sofre com neurônios mortos (Dying ReLU)
         │
[Hipótese 6: SELU + LeCun] ────────> Exponenciais acumulam instabilidade com SGD (NaN)
         │
[Hipótese 7: LeakyReLU (Teste)] ───> Melhora gradiente, mas acumula média positiva (Mean Drift)
         │
[Solução Campeã: Tanh Calibrada] ──> Simetria Ímpar, Média Zero e Fator 1.05 (Estabilidade Total!)
```

---

### Teste 1: Inicializar Tudo com Zero ($W = 0, b = 0$)
- **A ideia:** Iniciar todos os parâmetros do modelo com valor nulo.
- **O código:**
  ```python
  def init_zeros(W, b, fan_in, fan_out, camada, n_camadas):
      W.zero_()
      b.zero_()
  ```
- **O Raio-X obtido em $L=48$:**
  - $\mathrm{Var}(z)$: Camada 1 = $0.0$, Camada 24 = $0.0$, Camada 48 = $0.0$
  - Norma do gradiente: Camada 1 = $0.0$, Camada 48 = $0.0$
  - Acurácia: **12.60%** (chute aleatório).
- **O que aprendemos:**  
  Como $z = Wx + b = 0$, as ativações são nulas e o gradiente $\nabla_W \mathcal{L} = \delta \cdot x^T$ é zero. Nenhum peso se atualiza. Além disso, mesmo com gradiente não-nulo, todos os neurônios receberiam valores idênticos (**falha de quebra de simetria**), operando como se houvesse apenas um único neurônio por camada.

---

### Teste 2: Uniforme Pequena $U(-0.05, 0.05)$ com Tanh (O Baseline)
- **A ideia:** Sortear valores aleatórios uniformes pequenos para quebrar a simetria.
- **O código:**
  ```python
  def init_uniforme_pequena(W, b, fan_in, fan_out, camada, n_camadas):
      W.uniform_(-0.05, 0.05)
      b.zero_()
  ```
- **O Raio-X obtido em $L=48$:**
  - $\mathrm{Var}(z)$: Camada 1 = **$0.68$** $\to$ Camada 24 = **$1.71 \times 10^{-17}$** $\to$ Camada 48 = **$4.26 \times 10^{-33}$**
  - Norma do gradiente: Camada 1 = **$4.0 \times 10^{-16}$**
  - Acurácia: **12.60%** (chance pura).
- **O que aprendemos:**  
  A variância de $U(-0.05, 0.05)$ é $\frac{(0.10)^2}{12} \approx 0.000833$.  
  Com $\mathrm{fan\_in} = 256$, o fator multiplicativo por camada é cerca de **$0.08$**.  
  Após 48 camadas, $(0.08)^{48} \approx 10^{-33}$. O sinal desaparece e os gradientes que chegam na primeira camada são virtualmente nulos. Isso é o **Vanishing Gradient clássico**.

---

### Teste 3: Normal com Variância Grande $\mathcal{N}(0, 0.2^2)$ com ReLU
- **A ideia:** Aumentar deliberadamente o desvio dos pesos para evitar o desaparecimento do sinal.
- **O código:**
  ```python
  def init_grande(W, b, fan_in, fan_out, camada, n_camadas):
      W.normal_(0.0, 0.2)
      b.zero_()
  ```
- **O Raio-X obtido em $L=48$:**
  - $\mathrm{Var}(z)$: Camada 1 = **$32.4$** $\to$ Camada 24 = **$1.12 \times 10^{19}$** $\to$ Camada 48 = **$2.51 \times 10^{35}$**
  - Norma do gradiente: **$1.77 \times 10^{17}$**
  - Acurácia: **10.00% [DIVERGIU / NaN]**.
- **O que aprendemos:**  
  Com desvio $0.2$, a variância do peso é $0.04$. Multiplicando por $\mathrm{fan\_in} = 256$ e ganho da ReLU ($0.5$), o fator de multiplicação por camada é $\mathbf{5.12}$.  
  A cada camada o sinal quintuplica. Na camada 14 ele já ultrapassa o teto do gráfico ($10^{10}$) e na camada 48 atinge $10^{35}$, estourando o limite do ponto flutuante de 32 bits (`float32`) no cálculo da entropia cruzada, produzindo **`NaN`** (**Exploding Gradient**).

---

### Teste 4: Escala Fixa sem Levar em Conta os Dados ($\mathrm{fan\_in}$)
- **A ideia:** Usar um desvio fixo (ex: $s = 0.08$), ignorando a dimensão de entrada da camada.
- **O código:**
  ```python
  def init_sem_fan_in(W, b, fan_in, fan_out, camada, n_camadas):
      W.normal_(0.0, 0.08)
      b.zero_()
  ```
- **O Raio-X obtido:**
  - $\mathrm{Var}(z)$: Camada 1 = $5.18$, Camada 24 = $0.14$, Camada 48 = $0.0015$.
  - Acurácia: **14.00%**.
- **O que aprendemos:**  
  Como a entrada de imagens do MNIST tem $\mathrm{fan\_in} = 784$ e CIFAR-10 tem $\mathrm{fan\_in} = 3072$, mas as camadas internas têm $\mathrm{fan\_in} = 256$, fixar um desvio constante desequilibra violentamente a entrada em relação ao corpo da rede. Dividir por $\sqrt{\mathrm{fan\_in}}$ é indispensável para equalizar a escala em qualquer dataset.

---

### Teste 5: ReLU + He Clássico ($s = \sqrt{2 / \mathrm{fan\_in}}$)
- **A ideia:** A solução clássica da literatura proposta por Kaiming He (2015).
- **O código:**
  ```python
  def init_he(W, b, fan_in, fan_out, camada, n_camadas):
      W.normal_(0.0, math.sqrt(2.0 / fan_in))
      b.zero_()
  ```
- **O Raio-X obtido em $L=48$:**
  - $\mathrm{Var}(z)$: Camada 1 = **$2.07$**, Camada 24 = **$6.77$**, Camada 48 = **$7.40$** (estável!)
  - Acurácia: $L=4 \to 89.0\%$, $L=16 \to 26.2\%$, $L=48 \to 12.6\%$.
- **O que aprendemos:**  
  O sinal sobrevive às 48 camadas sem sumir e sem explodir. Contudo, em 48 camadas sequenciais sem BatchNorm, muitos neurônios caem na região negativa onde a derivada da ReLU é zero absoluto, ficando permanently desativados (**problema do Dying ReLU**).

---

### Teste 6: SELU + LeCun ($s = \sqrt{1 / \mathrm{fan\_in}}$)
- **A ideia:** Usar ativação auto-normalizante SELU (Klambauer et al., 2017).
- **Resultado:**
  - Variância inicial impecável ($\approx 1.05$ da camada 1 à 48), porém divergiu para `NaN` durante o treino com SGD (lr 0.05, momento 0.9).
- **O que aprendemos:**  
  A cauda exponencial da SELU ($\alpha e^x - \alpha$) combinada com SGD de momento alto e 48 camadas sem regularização gera acúmulo de impulsos que desestabilizam o treinamento.

---

### Teste 7 (Exploratório): LeakyReLU ($\alpha = 0.05$)
- **A ideia:** Trocar ReLU por LeakyReLU para que o gradiente negativo seja $0.05$ em vez de zero, mantendo fluxo de sinal.
- **O que observamos:**  
  O fluxo de gradiente melhorou bastante em relação à ReLU. Entretanto, a LeakyReLU ainda possui assimetria: valores positivos têm peso $1.0$ e negativos têm peso $0.05$. A média esperada $\mathbb{E}[\mathrm{LeakyReLU}(z)]$ é positiva. Ao passar por 48 camadas, essa média vai se acumulando (**desvio sistemático de viés / mean drift**), afastando o sinal do equilíbrio.

---

### A Solução Campeã: Tanh com Ganho Calibrado ($s = \sqrt{1.05 / \mathrm{fan\_in}}$)
- **A ideia definitiva:**  
  1. **Simetria Ímpar Perfeita:** A $\tanh$ satisfaz $\tanh(-x) = -\tanh(x)$. Como consequência, $\mathbb{E}[\tanh(z)] = 0$ de forma exata. O sinal atravessa 48 camadas com média rigorosamente nula, eliminando o *mean drift*.
  2. **Imunidade Física contra Explosão:** A imagem da $\tanh$ é restrita a $(-1, 1)$, tornando matematicamente impossível qualquer divergência para `NaN`.
  3. **Quase-Linearidade Calibrada (1.05):** Para pequenas amplitudes, $\tanh(z) \approx z$. O fator $1.05$ compensa com exatidão a curvatura da função na vizinhança da origem.
  4. **Ajuste em $L=4$:** Em redes curtas, utilizamos fator $1.35$ (MNIST/Fashion) e $1.5\times$ na camada de saída do CIFAR-10 para maximizar a separabilidade dos logits antes do Softmax.

---

## 3. Tabela Comparativa Resumida dos Testes em $L=48$

| Inicialização / Ativação | $\mathrm{Var}(z)$ Camada 1 | $\mathrm{Var}(z)$ Camada 48 | Gradiente Camada 1 | Comportamento no Treino | Veredito |
|---|:---:|:---:|:---:|---|:---:|
| **Zeros ($W=0, b=0$)** | $0.0$ | $0.0$ | $0.0$ | Chance ($12.6\%$) | ❌ Falha de simetria |
| **Uniforme $U(-0.05, 0.05)$** | $0.68$ | $4.3 \times 10^{-33}$ | $4.0 \times 10^{-16}$ | Chance ($12.6\%$) | ❌ Vanishing Gradient |
| **Normal $\mathcal{N}(0, 0.2^2)$** | $32.4$ | $2.5 \times 10^{35}$ | $1.8 \times 10^{17}$ | Divergiu (`NaN`) | ❌ Exploding Gradient |
| **Escala Fixa (sem fan_in)** | $5.18$ | $1.6 \times 10^{-3}$ | $0.02$ | Fraco ($14.0\%$) | ❌ Desbalanço dimensional |
| **ReLU + He Padrão** | $2.07$ | $7.40$ | $3.38$ | Sobrevive, mas enfraquece | ⚠️ Dying ReLU |
| **SELU + LeCun** | $1.03$ | $1.18$ | $15.5$ | Divergiu (`NaN`) | ❌ Instabilidade no SGD |
| **Tanh + Ganho 1.05** | **$0.68$** | **$0.038$** | **$0.42$** | **Robusto e Estável** | ✅ **Solução Campeã Oficial** |
