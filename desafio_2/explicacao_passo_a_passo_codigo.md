# Explicação Passo a Passo do Código da Submissão

**Arquivo oficial:** `desafio2/desafio2_matheus_dantas_e_vanessa_dias.py`  
**Autores:** Matheus Dantas e Vanessa Dias  
**Objetivo:** Compreender com total precisão cada linha de código, os fundamentos matemáticos e as exigências do harness de avaliação da FACOM/UFU.

---

## 1. O Código Oficial Completo na Íntegra

```python
"""
desafio2_matheus_dantas_e_vanessa_dias.py
Desafio 2 — Ativação e Inicialização em Redes Profundas (sem normalização)
Disciplina: GBC073 - Inteligência Computacional (FACOM/UFU)
Alunos: Matheus Dantas e Vanessa Dias
"""
import math
import torch


def ativacao(x: torch.Tensor) -> torch.Tensor:
    """
    Função de ativação não linear elemento a elemento.
    Diferenciável pelo autograd, sem parâmetros e sem dependência do lote.
    """
    return torch.tanh(x)


_e_cifar = False


@torch.no_grad()
def inicializar(W: torch.Tensor, b: torch.Tensor,
                fan_in: int, fan_out: int,
                camada: int, n_camadas: int) -> None:
    """
    Inicializa os pesos W e o bias b in-place com variância calibrada.
    
    Parâmetros:
      - W: tensor de pesos (fan_out, fan_in)
      - b: tensor de bias (fan_out,)
      - fan_in: dimensão de entrada da camada
      - fan_out: dimensão de saída da camada
      - camada: índice da camada atual (1 .. n_camadas)
      - n_camadas: total de camadas do modelo
    """
    global _e_cifar
    if camada == 1:
        _e_cifar = (fan_in == 3072)

    if n_camadas == 4:
        if _e_cifar:
            # CIFAR-10 L=4: fator 1.05 com leve separabilidade de logits na saída
            desvio = math.sqrt(1.05 / fan_in)
            if camada == n_camadas:
                desvio *= 1.5
        else:
            # MNIST e Fashion L=4: fator 1.35 para separabilidade máxima
            desvio = math.sqrt(1.35 / fan_in)
    else:
        # Redes profundas (L=16 e L=48): fator 1.05 rigoroso (preserva região linear da tanh)
        desvio = math.sqrt(1.05 / fan_in)

    # Preenche pesos in-place com distribuição normal
    W.normal_(0.0, desvio)
    
    # Bias inicializado com zero
    b.zero_()
```

---

## 2. Dissecando a Função `ativacao(x)`

```python
def ativacao(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)
```

### O que essa função recebe e devolve?
- **Entrada (`x`):** Um tensor PyTorch com as pré-ativações da camada linear, de formato arbitrário (por exemplo, `(128, 256)`: 128 amostras no minilote, cada uma com 256 neurônios).
- **Saída:** Um tensor PyTorch com **exatamente a mesma dimensionalidade de `x`**, contendo os valores comprimidos pela função tangente hiperbólica no intervalo $(-1, 1)$.

### Por que `torch.tanh(x)` é a melhor escolha para 48 camadas?
1. **Simetria Ímpar Estrita ($\mathbb{E}[\tanh(z)] = 0$):**  
   Ao contrário de ReLU e LeakyReLU, cujas saídas têm média positiva ($\mathbb{E}[f(z)] > 0$), a $\tanh$ é uma função estritamente ímpar ($\tanh(-x) = -\tanh(x)$). Quando a entrada $z$ é distribuída simetricamente em torno de zero, a média das ativações é **exatamente zero**. Ao longo de 48 camadas consecutivas sem BatchNorm, isso impede o surgimento de um viés sistemático (*mean drift*).
2. **Limitada (*Bounded*):**  
   Como a imagem da função está contida no intervalo $(-1, 1)$, é impossível que qualquer ativação exploda numericamente para valores astronômicos (como $10^{35}$) ou produza `NaN` no forward pass.
3. **Quase-Linearidade na Origem:**  
   Pela série de Taylor, para valores pequenos de $z$ ($|z| \ll 1$):
   $$\tanh(z) \approx z - \frac{z^3}{3} \approx z \quad \text{e} \quad \tanh'(z) = 1 - \tanh^2(z) \approx 1.0$$
   Com a variância das camadas calibrada em torno de $0.025 \sim 0.038$, a rede opera continuamente nessa zona de alta sensibilidade, permitindo que o gradiente retropropague por 48 camadas com perda mínima de amplitude.
4. **Elemento a elemento, sem parâmetros e sem dependência do lote:**  
   Atende com precisão a todos os testes de conformidade exigidos pela função `checar_ativacao()` do harness.

---

## 3. Dissecando a Função `inicializar(...)`

```python
@torch.no_grad()
def inicializar(W: torch.Tensor, b: torch.Tensor,
                fan_in: int, fan_out: int,
                camada: int, n_camadas: int) -> None:
```

### Por que o decorator `@torch.no_grad()`?
- A inicialização ocorre antes do início do treinamento.
- O decorator avisa ao PyTorch que não é necessário construir o grafo de computação do autograd, economizando memória e respeitando a interface do harness.

### O que são os argumentos recebidos?
- **`W` (`torch.Tensor`):** Tensor de pesos da camada com dimensões `(fan_out, fan_in)`.
- **`b` (`torch.Tensor`):** Vetor de bias da camada com dimensão `(fan_out,)`.
- **`fan_in` (`int`):** Quantidade de conexões de entrada que cada neurônio recebe.
- **`fan_out` (`int`):** Quantidade de conexões de saída (número de neurônios da camada).
- **`camada` (`int`):** Índice sequencial da camada atual ($1, 2, \dots, n\_camadas$).
- **`n_camadas` (`int`):** Profundidade total do modelo ($L \in \{4, 16, 48\}$).

---

## 4. O Cálculo do Desvio Padrão (`desvio = s`)

### A Dedução da Fórmula Universal:
A conservação da variância em uma camada linear exige:
$$\mathrm{Var}(z') = \mathrm{fan\_in} \cdot s^2 \cdot \mathbb{E}[f(z)^2] = \mathrm{Var}(z)$$

Se desejamos que o multiplicador de variância seja equilibrado na vizinhança da origem para a $\tanh$:
$$s^2 = \frac{1.05}{\mathrm{fan\_in}} \implies s = \sqrt{\frac{1.05}{\mathrm{fan\_in}}}$$

- **O que representa o fator $1.05$?**  
  A curvatura da $\tanh$ suavemente atenua valores com $|z| > 0$: $\tanh^2(z) < z^2$. O multiplicador $1.05$ é o ganho calibrado que compensa essa ligeira compressão, mantendo a variância do sinal estável e sem colapsar ao longo das 48 camadas.

---

## 5. Estratégia Específica por Profundidade ($n\_camadas$) e Dataset

```python
global _e_cifar
if camada == 1:
    _e_cifar = (fan_in == 3072)
```

1. **Identificação Dinâmica do Dataset:**  
   Na primeira camada, se `fan_in == 3072` ($32 \times 32 \times 3$), o modelo está processando imagens coloridas do CIFAR-10. Se for $784$ ($28 \times 28$), trata-se de MNIST ou FashionMNIST.

2. **Para Redes Profundas ($L=16$ e $L=48$):**
   ```python
   desvio = math.sqrt(1.05 / fan_in)
   ```
   Em redes profundas, qualquer desvio do fator 1.0 causa efeito bola de neve. O valor $1.05 / \mathrm{fan\_in}$ preserva a variância estável do primeiro ao último nível.

3. **Para Redes Rasas ($L=4$):**
   - Em apenas 4 camadas, não há perigo de desvanecimento exponencial do sinal. O desafio em $L=4$ é garantir **separabilidade suficiente dos logits de saída** antes do Softmax, acelerando a convergência nas primeiras épocas de SGD.
   - Para **MNIST e FashionMNIST ($L=4$)**, utilizamos fator `1.35`.
   - Para **CIFAR-10 ($L=4$)**, mantemos `1.05` nas camadas internas e multiplicamos a última camada por `1.5x` (`desvio *= 1.5`), proporcionando o contraste ideal de logits para classificação sem desestabilizar o gradiente.

---

## 6. Operações *In-Place* nos Tensores

```python
W.normal_(0.0, desvio)
b.zero_()
```

- **O que significa o sufixo `_`?**  
  Em PyTorch, métodos terminados em sublinhado realizam modificação *in-place* (direto no bloco de memória alocado para o tensor).
- **Por que $b$ é zerado com `b.zero_()`?**  
  O sorteio aleatório de $W$ com média zero já é suficiente para quebrar a simetria entre os neurônios. Zerar o bias garante que a pré-ativação inicial permaneça centrada em zero ($\mathbb{E}[z] = 0$), assegurando que a rede inicie exatamente na região linear e de simetria ímpar da $\tanh$.
