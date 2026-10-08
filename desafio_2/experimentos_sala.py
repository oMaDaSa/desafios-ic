"""
experimentos_sala.py
Testa os casos mencionados pelo professor em sala de aula:
1. Inicializar tudo com 0 (quebra de simetria)
2. Inicialização uniforme fixa U(-0.05, 0.05) (vanishing gradient em L=48)
3. Inicialização com variância grande N(0, 0.2^2) (exploding gradient em L=48)
4. Inicialização dependente dos dados de entrada (fan_in correto vs ignorar fan_in)
5. Camadas com valores diferentes (ajuste na última camada / camada de saída)
6. ReLU + He (solução de referência) e variações
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from harness_desafio2 import MLP, dados, checar_ativacao, checar_inicializar, Resultado, DEVICE, LOTE, LR, MOMENTO

def testar_configuracao(nome_config, ativ_fn, init_fn, nome_dados="mnist", L=48, fracao=0.1, epocas=1, semente=0):
    class Sub:
        ativacao = staticmethod(ativ_fn)
        inicializar = staticmethod(init_fn)
    
    try:
        checar_ativacao(Sub.ativacao)
        checar_inicializar(Sub.inicializar)
    except Exception as e:
        return f"{nome_config}: FALHOU NA CHECAGEM ({e})"

    Xtr, ytr, Xte, yte, C = dados(nome_dados)
    n = int(len(Xtr) * fracao)
    m = int(len(Xte) * fracao)
    Xtr, ytr = Xtr[:n].to(DEVICE), ytr[:n].to(DEVICE)
    Xte, yte = Xte[:m].to(DEVICE), yte[:m].to(DEVICE)

    torch.manual_seed(semente)
    modelo = MLP(Xtr.shape[1], C, L, 256, Sub).to(DEVICE)
    opt = torch.optim.SGD(modelo.parameters(), lr=LR, momentum=MOMENTO)
    g = torch.Generator(device="cpu").manual_seed(semente)

    res = Resultado(acc=0.0)
    xb, yb = Xtr[:LOTE], ytr[:LOTE]
    logits = modelo(xb, raio_x=res.var_pre_ativ)
    F.cross_entropy(logits, yb).backward()
    res.norma_grad = [lin.weight.grad.norm().item() for lin in modelo.camadas]
    opt.zero_grad()

    modelo.train()
    divergiu = False
    for _ in range(epocas):
        for idx in torch.randperm(len(Xtr), generator=g).split(LOTE):
            idx = idx.to(DEVICE)
            perda = F.cross_entropy(modelo(Xtr[idx]), ytr[idx])
            if not torch.isfinite(perda):
                divergiu = True
                break
            opt.zero_grad()
            perda.backward()
            opt.step()
        if divergiu:
            break

    if divergiu:
        acc = 1.0 / C
    else:
        modelo.eval()
        with torch.no_grad():
            acertos = sum((modelo(Xte[i:i + 2048]).argmax(1) == yte[i:i + 2048]).sum().item()
                          for i in range(0, len(Xte), 2048))
        acc = acertos / len(Xte)

    v = res.var_pre_ativ
    gr = res.norma_grad
    var_str = f"c1={v[0]:.2e}, c{len(v)//2}={v[len(v)//2]:.2e}, c{len(v)-1}={v[-1]:.2e}" if v else "N/A"
    grad_str = f"g1={gr[0]:.2e}, g{len(gr)//2}={gr[len(gr)//2]:.2e}, g{len(gr)-1}={gr[-1]:.2e}" if gr else "N/A"
    
    return {
        "nome": nome_config,
        "acc": acc,
        "divergiu": divergiu,
        "var_str": var_str,
        "grad_str": grad_str,
        "todas_var": v,
        "todas_grad": gr
    }

# ----------------- 1. Tudo com zero -----------------
def init_zeros(W, b, fan_in, fan_out, camada, n_camadas):
    W.zero_()
    b.zero_()

# ----------------- 2. Constante / uniforme pequena (baseline) -----------------
def init_uniforme_pequena(W, b, fan_in, fan_out, camada, n_camadas):
    W.uniform_(-0.05, 0.05)
    b.zero_()

# ----------------- 3. Variância grande (explode) -----------------
def init_grande(W, b, fan_in, fan_out, camada, n_camadas):
    W.normal_(0.0, 0.2)
    b.zero_()

# ----------------- 4. Ignorando os dados de entrada (escala fixa sem fan_in) -----------------
def init_sem_fan_in(W, b, fan_in, fan_out, camada, n_camadas):
    W.normal_(0.0, 0.08)
    b.zero_()

# ----------------- 5. He clássico (ReLU) -----------------
def init_he(W, b, fan_in, fan_out, camada, n_camadas):
    W.normal_(0.0, math.sqrt(2.0 / fan_in))
    b.zero_()

# ----------------- 6. He com ajuste da última camada (menor escala nos logits) -----------------
def init_he_camadas(W, b, fan_in, fan_out, camada, n_camadas):
    desvio = math.sqrt(2.0 / fan_in)
    if camada == n_camadas:
        desvio *= 0.5  # escala menor na camada de classificação para evitar logits saturados
    W.normal_(0.0, desvio)
    b.zero_()

# ----------------- 7. SELU + LeCun (Auto-normalizante) -----------------
def init_selu_lecun(W, b, fan_in, fan_out, camada, n_camadas):
    W.normal_(0.0, math.sqrt(1.0 / fan_in))
    b.zero_()

if __name__ == "__main__":
    configs = [
        ("Tudo com Zero (W=0, b=0)", torch.relu, init_zeros),
        ("Uniforme Pequena U(-0.05, 0.05)", torch.tanh, init_uniforme_pequena),
        ("Variancia Grande N(0, 0.2^2)", torch.relu, init_grande),
        ("Sem considerar fan_in (escala fixa)", torch.relu, init_sem_fan_in),
        ("ReLU + He padrao", torch.relu, init_he),
        ("ReLU + He + Ajuste Ultima Camada", torch.relu, init_he_camadas),
        ("SELU + LeCun (Auto-normalizante)", torch.nn.functional.selu, init_selu_lecun),
    ]

    print("=" * 80)
    print("EXPERIMENTOS SOLICITADOS PELO PROFESSOR (L=48, MNIST, Modo Rapido)")
    print("=" * 80)
    for nome, ativ, init in configs:
        res = testar_configuracao(nome, ativ, init, L=48)
        if isinstance(res, str):
            print(res)
        else:
            div_txt = " [DIVERGIU / NaN]" if res["divergiu"] else ""
            print(f"-> {res['nome']:<38} | Acc: {res['acc']*100:5.2f}%{div_txt}")
            print(f"   Var pre-ativacao: {res['var_str']}")
            print(f"   Norma gradiente:  {res['grad_str']}")
            print("-" * 80)
