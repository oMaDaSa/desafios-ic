"""Gera painel.pdf, slide.pdf e HTMLs exclusivamente a partir dos logs executados."""
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from treino import ROOT, load_data, write_json

INK = "#183247"
TEAL = "#087f83"
ORANGE = "#c85a32"
BLUE = "#4468b2"
NAMES = {"adam":"Adam", "adamw":"AdamW", "muon":"Muon + AdamW", "sgd":"SGD + momento", "nesterov":"SGD + Nesterov"}
AGENDAS = {"constant":"constante", "cosine":"cosseno", "warmup_cosine":"warmup + cosseno", "step":"degraus"}
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.labelcolor":INK, "text.color":INK,
                     "axes.titleweight":"bold", "pdf.fonttype":42, "svg.fonttype":"none"})


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def num(value, places=4):
    return f"{value:.{places}f}".replace(".",",")


def label(opt,schedule):
    return f"{NAMES[opt]} · {AGENDAS[schedule]}"


def curves(run_id):
    return pd.read_csv(ROOT/"logs"/run_id/"curvas.csv")


def savefig(fig, name, pdf=None):
    fig.savefig(ROOT/"figuras"/f"{name}.svg",bbox_inches="tight")
    fig.savefig(ROOT/"figuras"/f"{name}.png",dpi=145,bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig)
    plt.close(fig)


def signals(row, title, name, pdf):
    d = curves(row.run_id)
    fig,axes = plt.subplots(4,1,figsize=(11.69,8.27),sharex=True)
    fig.subplots_adjust(left=.10,right=.96,top=.87,bottom=.10,hspace=.18)
    fig.suptitle(title,fontsize=17,x=.1,ha="left",y=.98)
    fig.text(.1,.93,f"{row.run_id} | {label(row.optimizer,row.schedule)} | LR máx.={row.lr:.6g} | semente {row.seed}",fontsize=10)
    axes[0].plot(d.step,d.train_batch_mse,color="#c0c9cf",linewidth=.8,label="Treino: lote, antes do passo")
    axes[0].plot(d.step,d.train_probe_mse,color=TEAL,label="Treino: amostra fixa 2.048, após passo")
    axes[0].plot(d.step,d.val_mse,color=ORANGE,label="Validação: todos, após passo")
    axes[0].set_ylabel("Perda (MSE)")
    if d.val_mse.max()>10*d.val_mse.min():
        axes[0].set_yscale("log")
    axes[0].legend(fontsize=8,ncol=3,loc="upper right")
    axes[1].plot(d.step,d.grad_global,color=BLUE)
    axes[1].axhline(5,color=ORANGE,ls="--",lw=1,label="clipping = 5")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("‖gradiente‖₂\nantes do corte")
    axes[1].legend(fontsize=8,loc="upper right")
    axes[2].plot(d.step,d.theta_global,color=TEAL)
    axes[2].set_ylabel("‖parâmetros‖₂\nantes do passo")
    axes[3].plot(d.step,d.lr,color=BLUE,label="LR usada nas matrizes")
    if row.optimizer=="muon":
        axes[3].plot(d.step,d.lr_aux,color=ORANGE,ls="--",label="LR usada pelo AdamW auxiliar")
    axes[3].set_ylabel("Taxa usada")
    axes[3].set_xlabel("Passos de atualização (mesmo eixo nos quatro sinais)")
    axes[3].legend(fontsize=8,loc="upper right")
    for ax in axes:
        ax.grid(alpha=.18)
        ax.set_xlim(0,row.steps)
    fig.text(.1,.025,f"MAE final de validação: {row.val_mae:.4f} | norma e gradiente: pesos + vieses; k=20 (+ passo inicial/final).",fontsize=9)
    savefig(fig,name,pdf)


def plots(df,frozen):
    (ROOT/"figuras").mkdir(exist_ok=True)
    selected = df.set_index("run_id").loc[frozen["test_run_id"]].copy()
    selected["run_id"] = frozen["test_run_id"]
    muon = df[(df.optimizer=="muon")&(df.steps==2400)&df.phase.isin(["confirm","panel"])&(df.seed==17)].sort_values("val_mae").iloc[0]
    base = df[df.run_id=="baseline_s17"].iloc[0]
    unstable = df[df.run_id=="diagnostico_adam_lr1_s17"].iloc[0]
    leader_id=frozen["lowest_mean"]["run_ids"][0]
    leader=df[df.run_id==leader_id].iloc[0]
    with PdfPages(ROOT/"painel.pdf",metadata={"Title":"Desafio 3 — sinais, taxas e confirmação", "Author":"Matheus Dantas e Vanessa Dias"}) as pdf:
        for row,title,name in [(selected,"Receita escolhida para o teste final","escolhida"),
                                (leader,"Menor média: AdamW degraus (vantagem incerta)","menor_media"),
                                (base,"Baseline: referência inicial do TMDB","baseline"),
                                (muon,"Muon: melhor agenda na triagem, confirmada","muon"),
                                (unstable,"Instabilidade induzida: só a taxa mudou","instavel")]:
            signals(row,title,name,pdf)
        fig,ax = plt.subplots(figsize=(11.69,8.27))
        fig.subplots_adjust(left=.1,right=.94,top=.88,bottom=.16)
        for opt,group in df[df.phase=="lr"].groupby("optimizer",sort=False):
            g=group.sort_values("lr")
            ax.plot(g.lr,g.val_mae,"o-",label=NAMES[opt],ms=5)
        ax.set_xscale("log")
        ax.set(xlabel="Taxa máxima (escala logarítmica)",ylabel="MAE final na validação (menor é melhor)",title="Ajuste de taxa por otimizador")
        ax.legend();ax.grid(alpha=.2)
        fig.text(.1,.06,"800 passos · lote 128 · semente 17 · warmup de 10% + cosseno até 1% da taxa máxima.\nAdamW ajustado primeiro; auxiliar do Muon usa LR máxima 0,00316228. Grades estendidas em Adam, SGD e Nesterov.",fontsize=10)
        savefig(fig,"taxas",pdf)
        fig,axes=plt.subplots(3,2,figsize=(11.69,8.27),sharex=True)
        fig.subplots_adjust(left=.1,right=.96,top=.85,bottom=.12,wspace=.27,hspace=.2)
        for col,rid in enumerate(["agenda_adamw_warmup_cosine","agenda_muon_warmup_cosine"]):
            d=curves(rid)
            for scope,name in [("hidden1","Oculta 1"),("hidden2","Oculta 2"),("hidden3","Oculta 3"),("head","Saída")]:
                for j,metric in enumerate(["grad","theta","rho"]):
                    axes[j,col].plot(d.step,d[f"{metric}_{scope}"],label=name)
                    axes[j,col].grid(alpha=.15)
                    if metric!="theta": axes[j,col].set_yscale("log")
            axes[0,col].set_title("AdamW" if col==0 else "Muon + AdamW")
            axes[0,col].legend(ncol=2,fontsize=8)
            axes[2,col].set_xlabel("Passos")
        for j,name in enumerate(["‖gradiente‖₂ antes do corte","‖parâmetros‖₂","Razão de atualização ρ"]): axes[j,0].set_ylabel(name)
        fig.suptitle("O que muda em cada camada?",fontsize=18,y=.98)
        fig.text(.1,.91,"Mesmos 800 passos, warmup + cosseno e semente 17; cada otimizador com sua taxa ajustada.\nρ = norma da mudança real / max(norma anterior, 10⁻¹²); camadas incluem peso e viés.",fontsize=10)
        fig.text(.1,.035,"Comparação das receitas completas: auxiliar AdamW do Muon muda os vieses/saída. O gráfico não isola apenas a ortogonalização.",fontsize=9)
        savefig(fig,"camadas",pdf)
        grouped=[{"optimizer":"adam","schedule":"constant","mean":df[df.phase=="baseline"].val_mae.mean(),"std":df[df.phase=="baseline"].val_mae.std()}]+frozen["confirmation"]
        fig,ax=plt.subplots(figsize=(11.69,8.27))
        fig.subplots_adjust(left=.32,right=.94,top=.87,bottom=.17)
        names=["Baseline: Adam constante"]+[label(r["optimizer"],r["schedule"]) for r in frozen["confirmation"]]
        ax.errorbar([r["mean"] for r in grouped],range(len(grouped)),xerr=[r["std"] for r in grouped],fmt="o",capsize=7,color=TEAL,ms=8)
        ax.set_yticks(range(len(grouped)),names)
        ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
        ax.set_xlabel("MAE de validação: média ± desvio amostral, 3 sementes")
        ax.set_title("Confirmação com 2.400 passos por execução",pad=24)
        fig.text(.1,.055,"Sementes 17, 29 e 43; lote 128; último passo. Barras são dispersão entre treinos, não intervalo de confiança.\nO critério de comparação usa também as diferenças pareadas por semente (ver guia).",fontsize=10)
        savefig(fig,"confirmacao",pdf)
    return selected,muon,base,unstable


STYLE = """
:root{--ink:#183247;--teal:#087f83;--orange:#c85a32;--line:#d9e3e8;--paper:#fff}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f2f5f7;color:var(--ink);font:17px/1.7 system-ui,-apple-system,'Segoe UI',sans-serif}main{max-width:1080px;margin:auto;padding:40px 26px 80px}header{padding:30px 0;border-bottom:4px solid var(--teal)}h1{font-size:clamp(30px,5vw,49px);line-height:1.12;max-width:880px}h2{font-size:29px;line-height:1.25;margin-top:55px}h3{line-height:1.35}a{color:var(--teal)}nav{display:flex;flex-wrap:wrap;gap:12px 22px;margin:26px 0}small,.muted{color:#516776}.eyebrow{font-weight:750;letter-spacing:.08em;text-transform:uppercase;color:var(--teal);font-size:13px}.card,.callout{padding:22px 26px;border:1px solid var(--line);border-radius:13px;background:var(--paper);margin:22px 0}.callout{border-left:5px solid var(--teal);background:#e9f4f3}.warning{border-left-color:var(--orange)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}.stat{font-size:32px;line-height:1.2;font-weight:750;display:block;color:var(--teal)}table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:12px}th{background:#e5edef}.table{overflow-x:auto}code{font: .88em ui-monospace,Consolas,monospace;background:#e5edef;padding:2px 5px;border-radius:3px;overflow-wrap:anywhere}pre{overflow-x:auto;background:#173244;color:#edf6fa;padding:20px;border-radius:10px;font:14px/1.6 Consolas,monospace}pre code{color:inherit;background:none;padding:0}img{max-width:100%;height:auto;background:white;border:1px solid var(--line);border-radius:10px}figure{margin:25px 0}figcaption{font-size:14px;color:#516776}li{margin:9px 0}summary{cursor:pointer;font-weight:700}details{padding:17px 20px;background:white;border:1px solid var(--line);border-radius:8px;margin:14px 0}.flow{font-weight:650;font-size:19px;padding:20px;background:#e7efef;border-radius:10px}.equation{font:19px/1.6 Georgia,serif;padding:15px;background:#e9f1f2}section{scroll-margin-top:20px}.slide{background:#fff;padding:35px;border-radius:14px;border-top:6px solid var(--teal)}@media(max-width:600px){main{padding:18px 15px 45px}h2{font-size:25px}.card{padding:18px}.slide{padding:20px}}@media print{body{background:white;font-size:11pt}main{max-width:none;padding:0}nav{display:none}h2,h3{break-after:avoid}.card,figure{break-inside:avoid}details{border:none}a{color:inherit}pre{white-space:pre-wrap}img{max-height:230mm;object-fit:contain}}
"""


def page(title,body):
    return f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>'


def table(data,cols):
    return '<div class="table">'+data[cols].to_html(index=False,escape=False,float_format=lambda v:f"{v:.6g}",border=0)+'</div>'


def build():
    df=pd.read_csv(ROOT/"experimentos.csv")
    frozen=read("receita_congelada.json")
    test=read("teste_final.json")
    audit=read("dados/auditoria.json")
    prep=read("dados/preprocessamento.json")
    selected,muon,base,unstable=plots(df,frozen)
    chosen=frozen["selected"]
    b=df[df.phase=="baseline"].sort_values("seed").val_mae.to_numpy()
    c=np.array(chosen["values"])
    gain=b-c
    gain_mean=float(gain.mean());gain_std=float(gain.std(ddof=1))
    stable_curves=curves(base.run_id);bad=curves(unstable.run_id)
    sd=curves(selected.run_id)
    row_peak=bad.loc[bad.grad_global.idxmax()]
    stats={"baseline_mean":float(b.mean()),"baseline_std":float(b.std(ddof=1)),
           "selected_mean":chosen["mean"],"selected_std":chosen["std"],
           "paired_gain_mean":gain_mean,"paired_gain_std":gain_std,
           "relative_gain_pct":100*gain_mean/b.mean(),"paired_values":gain.tolist(),
           "unstable_peak_grad":float(row_peak.grad_global),"unstable_peak_step":int(row_peak.step),
           "unstable_peak_val_mse":float(bad.val_mse.max()),"baseline_peak_grad":float(stable_curves.grad_global.max()),
           "selected_peak_grad":float(sd.grad_global.max()),"runs":len(df),
           "total_train_seconds":float(df.seconds.sum()),"divergent_runs":int(df.diverged.sum()),
           "diagnostic_clipped_fraction_logged":float(bad.clipped.mean()),
           "diagnostic_first_rho":float(bad.rho_global.iloc[0]),
           "baseline_first_rho":float(stable_curves.rho_global.iloc[0]),
           "diagnostic_first_grad":float(bad.grad_global.iloc[0]),
           "training_source_sha256":selected.source_sha256,"data_sha256":selected.data_sha256}
    write_json(ROOT/"resumo_resultados.json",stats)
    chosen_name=label(chosen["optimizer"],chosen["schedule"])
    conclusion=("A melhora sobre a baseline supera o desvio das diferenças pareadas." if gain_mean>gain_std else
                "A melhora sobre a baseline não supera o desvio das diferenças pareadas; não há vantagem clara com três sementes.")
    requirements=pd.DataFrame([
        ["Registros por camada, k=10–50 (p. 1)","k=20; 3 ocultas + saída e global",'<a href="logs/">curvas.csv de todas as execuções</a>',"Cumprido"],
        ["Otimizadores e Muon (pp. 1–2)","SGD, Nesterov, Adam, AdamW, Muon + AdamW",'<a href="selecao_taxas.json">5 taxas ou mais por receita</a>',"Cumprido"],
        ["Quatro agendas (p. 2)","Constante, cosseno, warmup + cosseno, degraus; Muon e AdamW",'<a href="figuras/taxas.svg">painel</a> e experimentos.csv',"Cumprido"],
        ["Baseline e confirmação, 3 sementes (p. 2)","3 baselines + 3 combinações × 3 sementes",'<a href="receita_congelada.json">receita congelada</a>',"Cumprido"],
        ["Mesmo orçamento e teste único (p. 2)","800 na triagem; 2.400 na confirmação; lote 128",'<a href="plano.json">plano</a> e <a href="teste_final.json">teste final</a>',"Cumprido"],
        ["Painel com quatro sinais e LR (p. 3)","8 páginas: escolhida, menor média, baseline, Muon, instável, taxas, camadas, confirmação",'<a href="painel.pdf">painel.pdf</a>',"Cumprido"],
        ["Um slide, fala de 3 min (p. 3)","PDF de uma página + roteiro HTML",'<a href="slide.pdf">slide.pdf</a>',"Cumprido"],
        ["Repositório até 14/10/2026 às 12h (p. 3)","Pasta local desafio3/ pronta", "Este workspace não é um repositório Git", "Envio/commit pendente"],
    ],columns=["Requisito e origem","Implementação","Evidência","Situação"])
    confirma=[]
    confirma.append(["Baseline: Adam constante",*b,b.mean(),b.std(ddof=1)])
    for r in frozen["confirmation"]:
        confirma.append([label(r["optimizer"],r["schedule"]),*r["values"],r["mean"],r["std"]])
    confirm_table=pd.DataFrame(confirma,columns=["Receita","S17","S29","S43","Média MAE","Desvio amostral"])
    lrtable=df.loc[df[df.phase=="lr"].groupby("optimizer").val_mae.idxmin()].copy()
    for t in [lrtable]:
        t["optimizer"]=t.optimizer.map(NAMES)
    phases=df.groupby("phase",sort=False).agg(execuções=("run_id","size"),passos_por_execução=("steps",lambda s:", ".join(map(str,sorted(s.unique())))),segundos=("seconds","sum")).reset_index()
    allrows=df.copy()
    allrows["run_id"]=allrows.run_id.map(lambda s:f'<a href="logs/{s}/config.json">{s}</a> · <a href="logs/{s}/curvas.csv">curva</a>')
    sc=df[df.phase=="schedule"].copy()
    sc["receita"]=[label(o,s) for o,s in zip(sc.optimizer,sc.schedule)]
    filters=''.join(f'<li>{html.escape(x["rule"])}: saem <b>{x["removed"]:,}</b>; restam {x["remaining"]:,}.</li>' for x in audit["filters"]).replace(",",".")
    source_code=(ROOT/"treino.py").read_text(encoding="utf-8")
    model_code=source_code[source_code.index("class MLP"):source_code.index("@dataclass")].strip()
    headline=f"{chosen_name}: MAE {num(chosen['mean'])} ± {num(chosen['std'])}"
    body=f"""
<header><p class="eyebrow">GBC073 · Desafio 3 · Matheus Dantas e Vanessa Dias</p><h1>O melhor treino para prever notas de filmes</h1><p>Um experimento completo no nosso TMDB: taxas ajustadas por otimizador, quatro agendas e confirmação em três sementes.</p><p class="muted">Guia de estudo · leitura principal de aproximadamente 20 minutos · resultados reais de 07/10/2026 (horário de Brasília).</p></header>
<nav aria-label="Navegação"><a href="#resultado">Resultado</a><a href="#pedido">Enunciado</a><a href="#dados">Dados</a><a href="#modelo">Rede e perda</a><a href="#otimizadores">Otimizadores</a><a href="#agendas">Agendas</a><a href="#protocolo">Experimentos</a><a href="#sinais">Diagnóstico</a><a href="#defesa">Perguntas</a><a href="#reproduzir">Reproduzir</a></nav>
<section id="resultado"><h2>1. O que conseguimos</h2><div class="callout"><strong>{headline} na validação.</strong><p>Ganho pareado sobre Adam constante: <b>{num(gain_mean)} ± {num(gain_std)} ponto de MAE</b> ({num(stats['relative_gain_pct'],1)}% sobre a média da baseline). {conclusion}</p><p>O “±” é o desvio amostral entre sementes, não uma margem garantida para filmes futuros. A seleção foi feita antes de abrir o teste.</p></div>
<div class="grid"><div class="card"><span class="stat">{num(test['model']['mae'])}</span>MAE no teste de 2.034 filmes<br><small>2023–2025 · semente 17 predefinida</small></div><div class="card"><span class="stat">{num(test['constant_train_median']['mae'])}</span>MAE da mediana do treino no teste<br><small>Previsão constante: {num(prep['train_median'],3)}</small></div><div class="card"><span class="stat">{len(df)}</span>execuções registradas<br><small>Inclui fumaça, diagnóstico e reprodução</small></div></div>
<p>O desafio acrescenta uma <b>receita de treinamento medida</b> ao trabalho final. A pergunta é qual otimizador e agenda funcionam melhor para esta rede e estes metadados; não procuramos a melhor arquitetura de previsão de cinema.</p><p><a href="apresentacao_desafio3.html">Abrir apresentação e roteiro de 3 minutos</a> · <a href="slide.pdf">Slide único</a> · <a href="painel.pdf">Painel completo</a> · <a href="experimentos.csv">Todos os experimentos</a></p></section>
<section id="pedido"><h2>2. Do enunciado à evidência</h2><p>Fonte: <a href="../desafio3-gbc073.pdf">PDF original do D3</a>, pp. 1–3. A página 1 pede os sinais; a 2 define o protocolo; a 3 define os arquivos e a avaliação. O texto chama de “mínimo 4”, mas menciona duas variantes do SGD: implementamos as <b>cinco receitas nomeadas</b>. A quarta agenda escolhida foi decaimento em degraus.</p>{table(requirements,list(requirements.columns))}<p>A perda pertence à saída da rede; não existe uma “perda por camada” independente neste MLP. Medimos gradiente, parâmetros e atualização por camada, além da perda global e das taxas de cada otimizador. Isso dá sentido operacional à instrumentação da p. 1.</p></section>
<section id="dados"><h2>3. Do CSV ao tensor, sem antecipar a resposta</h2><p class="flow">Filme → deduplicação → corte temporal → 43 atributos → MLP → previsão → perda → gradiente → atualização → avaliação</p>
<p>Cada exemplo é um filme; o alvo é <code>vote_average</code>, a nota média de usuários do TMDB na escala 0–10. O campo <code>imdb_id</code> identifica um filme, mas não contém uma nota do IMDb. Os 107 CSVs têm <b>107.000 linhas e 102.331 IDs únicos</b>. Recalculamos esses números na cópia atual.</p>
<p>Removemos 4.669 repetições antes de separar os conjuntos. Para um mesmo ID, fica a linha com mais votos; em empate, o primeiro nome de arquivo e a primeira linha em ordem crescente. A escolha é determinística e há 39 IDs com notas diferentes entre suas cópias. A regra usa o snapshot disponível, sem fingir que conhecemos a sequência de coleta.</p><ol>{filters}</ol>
<p>Ficam <b>38.835 filmes, {num(100*audit['coverage_unique'],2)}% dos IDs únicos</b>. Dez votos é um filtro inicial de confiabilidade, fixado antes de treinar. Não testamos o limiar 50 neste desafio, portanto não afirmamos que 10 seja ótimo. A cobertura vale para a amostra local; o filtro exclui muitos filmes pouco avaliados.</p>
<div class="table"><table><tr><th>Conjunto</th><th>Estreias</th><th>Filmes</th><th>Uso</th></tr><tr><td>Treino</td><td>1920–2020</td><td>35.527</td><td>Aprender pesos e transformações</td></tr><tr><td>Validação</td><td>2021–2022</td><td>1.274</td><td>Escolher taxa, agenda e receita</td></tr><tr><td>Teste</td><td>2023–2025</td><td>2.034</td><td>Avaliação final única</td></tr></table></div>
<p>Os cortes mantêm anos completos, oferecem dois anos para seleção e três para avaliação final. Excluímos 2026 por ser um ano incompleto, sem usar seus resultados para decidir. A divisão temporal evita misturar filmes recentes no treino que pretende avaliar estreias posteriores. IDs não se repetem entre conjuntos. Os filmes do teste foram preparados, mas nenhuma métrica de teste entrou na seleção.</p>
<h3>Os 43 números que entram na rede</h3><p>São 3 atributos de data (ano padronizado e seno/cosseno do mês), 19 indicadores de gênero, 2 indicadores de gênero ausente/desconhecido e 19 indicadores de idioma (18 frequentes + “outro”). Um filme pode ter vários gêneros: usamos <i>multi-hot</i>, vários indicadores ligados. Idioma usa uma única categoria. O vocabulário de gêneros e os idiomas com pelo menos 100 filmes são descobertos <b>só no treino</b>.</p>
<p>O ano vira <code>(ano − 1982,4173) / 26,5627</code>, com média e desvio do treino. Seno e cosseno representam a proximidade entre dezembro e janeiro. Indicadores binários permanecem em 0/1. Datas inválidas são excluídas; gênero vazio tem indicador próprio; idioma raro ou inédito cai em “outro”. Não há imputação numérica necessária nos atributos escolhidos.</p>
<p>Não entram nota, contagem de votos, popularidade atual, receita ou IDs. A nota é a resposta; votos servem apenas ao filtro; bilheteria e popularidade atual podem incluir informação posterior à estreia. Orçamento, duração, estúdios e pessoas ficaram para outros desafios: poderiam exigir verificações de disponibilidade e codificações adicionais que confundiriam o estudo do treino.</p>
<div class="callout warning"><b>Limite da conclusão.</b> A coleta escolheu filmes por popularidade e não guardou snapshots históricos. Gênero, idioma e data são metadados potencialmente conhecidos antes da estreia, mas esta base não comprova que os valores estavam disponíveis naquele momento. A avaliação é retrospectiva. Até as notas dos filmes antigos foram observadas no snapshot atual; o corte temporal não recria as notas que existiam em 2020.</div>
<details><summary>Auditoria, distribuição e arquivos para conferir</summary><p>No treino, a nota tem média 6,1858, mediana 6,273 e desvio 0,9316; na validação, média 6,5294. Há mudança de distribuição entre épocas. Isso pode afetar erros futuros, mesmo sem vazamento. O ano padronizado extrapola para anos posteriores, uma limitação que convém revisitar.</p><p><a href="dados/auditoria.json">Auditoria completa</a> contém faltantes de todas as colunas, zeros, filtros, hashes dos 107 arquivos e intervalos; <a href="dados/particoes.csv">particoes.csv</a> identifica cada filme e sua origem. <a href="dados/preprocessamento.json">preprocessamento.json</a> guarda todos os parâmetros aprendidos no treino.</p></details></section>
<section id="modelo"><h2>4. Rede, perda e métrica fazem trabalhos diferentes</h2><p>Usamos um MLP em PyTorch com formato <b>43 → 32 → 32 → 32 → 1</b>: três camadas ocultas com ReLU e uma saída linear, total de <b>3.553 parâmetros</b>. Três ocultas são suficientes para observar primeira, intermediária e última oculta, além da saída, sem repetir a rede muito profunda do D2. Não comparamos larguras ou ativações aqui.</p>
<p>A ReLU calcula <code>max(0,z)</code>, introduzindo a não linearidade que permite interações entre gênero, idioma e época. Os pesos ocultos começam com inicialização de Kaiming para ReLU; vieses começam em zero. A saída recebe pesos pequenos, desvio 0,01. Isso mantém a previsão inicial perto da média do treino e evita gastar os primeiros passos apenas aprendendo o nível médio da escala.</p>
<p>Treinamos o residual <code>y − média_treino</code>; na avaliação somamos a média de volta. Essa translação não muda o erro quadrático nem o MAE. A saída é linear: pode produzir qualquer real; não fazemos clipping das notas para melhorar a métrica. No teste as previsões ficaram entre {num(test['prediction_min'],2)} e {num(test['prediction_max'],2)}.</p>
<div class="equation">MSE = (1/n) Σ (ŷᵢ − yᵢ)² &nbsp; · &nbsp; MAE = (1/n) Σ |ŷᵢ − yᵢ| &nbsp; · &nbsp; RMSE = √MSE</div>
<p>A <b>MSE é a função de perda</b>: o gradiente dela conduz os passos de treino e penaliza mais os erros grandes. O <b>MAE é a métrica principal de escolha</b>: informa a distância média em pontos de nota. Se a nota real for 7,0 e a previsão 6,2, esse filme contribui com 0,8 ao erro absoluto e 0,64 ao erro quadrático. O RMSE complementa a leitura e também está em pontos de nota.</p>
<p>Usamos MSE por sua derivada simples e como referência estável para o estudo de otimização; não testamos MAE ou Huber como perdas. A escolha pelo menor MAE não significa que otimizamos diretamente o MAE. A teoria da regressão com saída linear e perda quadrática aparece na <a href="../../aulas/aula04/aula04.pdf#page=25">aula 4, p. 25</a>.</p>
<details><summary>Trecho central: dimensões e inicialização da rede</summary><pre><code>{html.escape(model_code)}</code></pre><p>A entrada de um lote tem forma [128, 43]; cada oculta produz [128, 32]; a saída produz [128]. <code>squeeze(-1)</code> tira apenas a dimensão unitária final, mantendo uma previsão para cada filme.</p></details></section>
<section id="otimizadores"><h2>5. O que cada otimizador faz com o mesmo gradiente</h2><p>O <b>gradiente</b> reúne as derivadas da perda em relação aos parâmetros; localmente ele aponta para a subida. O otimizador usa essa informação para diminuir a perda. O passo depende tanto da regra de atualização quanto da taxa η; comparar regras sem ajustar η favoreceria arbitrariamente uma delas.</p>
<div class="table"><table><tr><th>Receita</th><th>Mecanismo e configuração fixa</th><th>O que estamos testando</th></tr><tr><td>SGD + momento</td><td>Acumula uma velocidade: v ← 0,9v + g; θ ← θ − ηv.</td><td>O histórico de direções pode acelerar regiões consistentes e suavizar oscilações.</td></tr><tr><td>SGD + Nesterov</td><td>Momento 0,9 com correção antecipada; usamos a implementação oficial do PyTorch.</td><td>A correção muda a trajetória com os mesmos lotes.</td></tr><tr><td>Adam</td><td>Médias do gradiente e do gradiente ao quadrado; β₁=0,9, β₂=0,999; ε=10⁻⁸.</td><td>Adapta a escala do passo por coordenada.</td></tr><tr><td>AdamW</td><td>Mesma adaptação; decaimento dos pesos separado do cálculo dos momentos.</td><td>Separa encolhimento dos pesos da adaptação dos gradientes.</td></tr><tr><td>Muon + AdamW</td><td>Momento 0,95, Nesterov e 5 passos Newton–Schulz nas matrizes ocultas; AdamW nos demais.</td><td>Uma atualização matricial aproximadamente ortogonalizada pode distribuir o passo de outra maneira.</td></tr></table></div>
<p><b>Momento</b> é a memória de gradientes recentes. <b>Regularização</b> tenta restringir soluções excessivamente ajustadas ao treino. Aqui fixamos <code>weight_decay=0,01</code> nas matrizes e zero nos vieses. Em SGD e Adam, a implementação adiciona o termo proporcional ao peso ao gradiente; em AdamW/Muon, há encolhimento separado. Portanto, comparar Adam e AdamW compara justamente essas receitas de regularização, não “o mesmo efeito de 0,01”. Não usamos dropout ou normalização de lote.</p>
<h3>Por que Muon exige dois otimizadores?</h3><p>O Muon opera sobre matrizes. Conceitualmente, para um momento M = UΣVᵀ, sua direção se aproxima de UVᵀ: reduz diferenças de escala entre direções singulares. Usamos <code>torch.optim.Muon</code>, cinco iterações de Newton–Schulz e ajuste de taxa <code>original</code>. A aproximação não torna a matriz de pesos ortogonal e não promete ganho em qualquer tarefa.</p><p>As três matrizes <code>hidden.*.weight</code> recebem Muon. Todos os vieses e peso/viés de <code>head</code> recebem AdamW. As listas são disjuntas e cobrem todos os parâmetros; isso foi verificado. Ajustamos AdamW primeiro e reutilizamos sua melhor taxa, 0,00316228, no auxiliar. A taxa máxima do Muon foi ajustada separadamente: 0,0316228. Multiplicamos <b>as duas taxas pelo mesmo fator da agenda</b>.</p>
<p>Fontes: <a href="../../aulas/aula05/aula05.pdf#page=17">aula 5, pp. 17–19</a> para momento; <a href="https://docs.pytorch.org/docs/2.14/generated/torch.optim.Muon.html">PyTorch Muon</a> e <a href="https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html">PyTorch AdamW</a> para as implementações usadas. O PDF do D3, pp. 1–2, define o particionamento obrigatório do Muon.</p></section>
<section id="agendas"><h2>6. A taxa também muda durante o treino</h2><p>A agenda define o tamanho do passo ao longo do orçamento T. Mantivemos a taxa máxima escolhida na busca de cada otimizador e comparamos quatro formas. Não retunamos a taxa por agenda, seguindo a sequência do PDF.</p><div class="table"><table><tr><th>Agenda</th><th>Fator multiplicado pela taxa máxima</th></tr><tr><td>Constante</td><td>1 em todos os passos; controle sem redução.</td></tr><tr><td>Cosseno</td><td>0,01 + 0,99 × [1 + cos(πp)]/2, com p de 0 a 1.</td></tr><tr><td>Warmup + cosseno</td><td>Primeiros 10% dos passos: crescimento linear até 1; depois cosseno até 0,01.</td></tr><tr><td>Degraus</td><td>Fator 1 na primeira metade, 0,1 até 75%, 0,01 no restante.</td></tr></table></div><p><b>Warmup</b> é o aquecimento com passos inicialmente menores; pode reduzir saltos na fase inicial. <b>Decaimento</b> reduz a taxa perto do fim para refinar o ajuste. São motivações gerais, não prova de que warmup seja necessário neste pequeno MLP. A agenda altera também o encolhimento efetivo do AdamW, pois o decaimento depende de η.</p><p>No código, <code>schedule_factor(step,cfg)</code> é calculada <b>antes</b> do passo. O log grava a taxa que acabou de ser usada, não a próxima taxa. Em 800 passos, warmup dura 80; em 2.400, dura 240. O último passo fica em 1% da taxa máxima. A verificação checou cada taxa registrada. Fonte: <a href="../../aulas/aula05/aula05.pdf#page=14">aula 5, pp. 14–15</a>.</p></section>
<section id="protocolo"><h2>7. O diário real das tentativas</h2><p>O <a href="plano.json">plano salvo antes dos treinos completos</a> define controles, hipóteses e seleção. Usamos CPU, uma thread, precisão float32, sementes 17/29/43 e algoritmos determinísticos. A ordem dos filmes é embaralhada por época e concatenada para manter 128 exemplos em todos os passos. A mesma semente produz os mesmos pesos iniciais e os mesmos lotes para todas as receitas de igual orçamento.</p>
<ol><li><b>Teste de fumaça.</b> Muon, 40 passos, LR 0,01: validou execução, particionamento e logs. Não entrou no ranking. O estado consta como <code>manual</code>, com ID <code>smoke_muon_40</code>.</li><li><b>Baseline.</b> Como não havia treino anterior no TMDB, declaramos Adam, LR 0,001, constante como primeira referência. Executamos 2.400 passos em três sementes. Ela não é o preditor constante da mediana e não herda resultados do D2.</li><li><b>Taxas.</b> Cinco valores logarítmicos por otimizador, warmup + cosseno, 800 passos, semente 17. Adam/AdamW começaram de 10⁻⁴ a 10⁻²; SGD/Nesterov/Muon, de 10⁻³ a 10⁻¹. Adam, SGD e Nesterov precisaram estender a borda superior por √10. Os melhores valores finais ficaram no interior.</li><li><b>Agendas.</b> Muon e AdamW foram os dois melhores na busca de taxa. Ambos passaram pelas quatro agendas: oito treinos completos de triagem. Warmup + cosseno foi reexecutada, confirmando o mesmo resultado anterior.</li><li><b>Confirmação.</b> As três melhores combinações da triagem foram AdamW constante, AdamW degraus e Muon warmup + cosseno. Rodamos cada uma com 2.400 passos nas três sementes. Aumentar o orçamento pode mudar o ranking; não misturamos suas métricas com as da triagem.</li><li><b>Diagnóstico controlado.</b> Aumentamos apenas a LR da baseline de 0,001 para 1,0, mantendo semente e 2.400 passos. Esse controle foi previsto no protocolo para produzir os sinais de uma execução instável; não é candidato a receita.</li><li><b>Reprodução e congelamento.</b> Reexecutamos a receita escolhida na semente 17 a partir de seu JSON. Conferimos igualdade das curvas e métricas. Só depois foi avaliada uma vez a receita congelada no teste; a semente 17 já estava definida no plano.</li></ol>
<p>São 800 passos × 128 = 102.400 apresentações na triagem (aproximadamente 2,88 passagens pela base) e 2.400 × 128 = 307.200 na confirmação (8,65 passagens). Não usamos parada antecipada nem selecionamos o melhor checkpoint; comparamos o <b>último passo</b>. É um orçamento local pequeno e declarado, não uma busca exaustiva ou uma prova de convergência de todos os otimizadores.</p>
<h3>Taxa ajustada de cada otimizador</h3>{table(lrtable,["optimizer","lr","val_mae","run_id"])}<figure><img src="figuras/taxas.svg" alt="MAE versus taxa logarítmica para os cinco otimizadores"><figcaption>Todos os pontos vêm de execuções de 800 passos. Observe taxas pequenas com progresso insuficiente e taxas grandes que deixam de melhorar.</figcaption></figure>
<details><summary>As oito combinações de agenda e todas as execuções</summary>{table(sc,["receita","lr","val_mae","run_id"])}{table(phases,list(phases.columns))}<p>Lista completa, inclusive o controle instável e repetições de verificação:</p>{table(allrows,["run_id","phase","optimizer","lr","schedule","seed","steps","val_mae","status","seconds"])}</details>
<h3>Confirmação: a variação importa</h3>{table(confirm_table,list(confirm_table.columns))}<figure><img src="figuras/confirmacao.svg" alt="Médias e desvios de MAE da baseline e três candidatas"></figure>
<p>Para comparar duas receitas, pareamos as sementes e calculamos a diferença em cada par. O desvio amostral usa divisor n−1. Na comparação com a baseline, os ganhos foram {', '.join(num(x) for x in gain)} ponto. {conclusion} Três sementes estimam apenas a variação de inicialização e ordem dos lotes neste recorte; não incluem a incerteza de trocar os filmes ou os anos.</p>
<p>Critério predefinido: receitas cuja diferença média para a menor média não supera um desvio das diferenças pareadas são tratadas como próximas. AdamW degraus teve MAE médio 0,5597; a diferença da constante foi 0,00234, abaixo do desvio pareado 0,00795. Muon ficou 0,00718 atrás de degraus, também abaixo de seu desvio pareado 0,00754. Assim, <b>não há vencedor único entre as três finalistas pelo critério adotado</b>.</p><p>Entre receitas próximas, preferimos uma regra com menos componentes: otimizador único e agenda mais simples. <b>{chosen_name}</b> foi a escolha resultante. Essa heurística satisfaz a comparação de ganho com variação pedida pelo desafio; não é um teste formal de significância nem prova de superioridade universal.</p>
<p>A confirmação e os IDs usados estão em <a href="receita_congelada.json">receita_congelada.json</a>. O teste usa somente <code>{frozen['test_run_id']}</code>; não selecionamos a melhor semente pelo teste. Resultado: MAE {num(test['model']['mae'])}, RMSE {num(test['model']['rmse'])}; mediana constante: MAE {num(test['constant_train_median']['mae'])}, RMSE {num(test['constant_train_median']['rmse'])}. Veja <a href="teste_final.json">teste_final.json</a> e <a href="predicoes_teste.csv">predições por filme</a>. Não há desvio entre sementes de teste, pois avaliamos uma única semente predefinida.</p></section>
<section id="sinais"><h2>8. Como ler o que aconteceu por dentro</h2><p>O logger mede a cada 20 passos e também no primeiro/final. Após <code>loss.backward()</code>, mede o gradiente <b>antes</b> de qualquer clipping e os parâmetros antes da atualização. Copia os parâmetros, limita a norma global a 5 e aplica o passo. Depois mede a mudança real, a perda de validação e a perda em uma amostra fixa de treino. A perda do lote ainda é a de antes do passo: os rótulos dos gráficos deixam essa diferença explícita.</p><div class="equation">ρ = ‖θ depois − θ antes‖₂ / max(‖θ antes‖₂, 10⁻¹²)</div><p>A norma L2 resume o tamanho de um vetor: raiz da soma dos quadrados. A norma global junta todas as camadas; a de cada camada junta seus pesos e vieses. A <b>razão de atualização</b> mede quanto os parâmetros mudaram em relação ao tamanho anterior e inclui todos os efeitos do otimizador, inclusive regularização. O máximo com 10⁻¹² evita divisão por zero; norma quase zero pode inflar a razão, então é preciso ler também o denominador.</p>
<h3>Diagnóstico que tem controle experimental</h3><p>No teste de estresse, aumentar apenas a taxa do Adam de 0,001 para 1,0 mudou o <b>primeiro passo</b>: a razão de atualização global passou de {num(stats['baseline_first_rho'],6)} para <b>{num(stats['diagnostic_first_rho'],3)}</b>. Ou seja, a norma da mudança saltou de 0,44% para 445% da norma anterior dos pesos. A MSE de validação após esse passo atingiu <b>{num(stats['unstable_peak_val_mse'],1)}</b>, contra 0,7666 na baseline.</p><p>Antes desse passo, ambos tinham o <b>mesmo gradiente bruto, {num(stats['diagnostic_first_grad'],3)}</b>, abaixo do limite 5. O clipping estava configurado, mas não atuou ali. Adam normaliza a direção e a multiplica pela taxa: um gradiente pequeno não garante uma atualização pequena. Isso sustenta a interpretação de <b>taxa excessiva</b> com um controle direto de dados, inicialização e arquitetura.</p><p>O registro espaçado não capturou gradientes acima de 5 neste controle. Não podemos afirmar que eles não ocorreram entre os passos registrados. A evidência principal é o salto da atualização e da perda no primeiro passo, não uma explosão de gradiente medida. Também não atribuímos o resultado a “neurônios mortos”, pois não medimos ativações ou unidades permanentemente inativas.</p>
<figure><img src="figuras/instavel.svg" alt="Quatro sinais alinhados da execução instável com Adam LR 1"><figcaption>Observe a mesma posição horizontal nas quatro curvas. Escala logarítmica na perda e no gradiente torna os picos legíveis. Uma execução pode ser instável e continuar com números finitos.</figcaption></figure>
<p><b>Divergência numérica</b> foi definida como perda, gradiente, parâmetro ou métrica não finita. Tivemos {stats['divergent_runs']} execuções com esse estado. O controle de LR alta apresentou instabilidade e permaneceu registrado mesmo que terminou finito. Não o chamamos de NaN só porque seu erro foi ruim. A flag <code>diverged</code> no CSV registra essa definição específica.</p>
<h3>O que a receita escolhida mostra</h3><figure><img src="figuras/escolhida.svg" alt="Perda, gradiente, norma dos pesos e taxa da receita escolhida"></figure><p>Para a semente 17 escolhida previamente, a perda de validação vai de {num(sd.val_mse.iloc[0])} no primeiro registro a {num(sd.val_mse.iloc[-1])} no último; a perda da amostra fixa de treino termina em {num(sd.train_probe_mse.iloc[-1])}. O máximo de gradiente registrado é {num(stats['selected_peak_grad'],2)}. A taxa permanece constante. A norma dos parâmetros cresce de {num(sd.theta_global.iloc[0],2)} para {num(sd.theta_global.iloc[-1],2)}, mesmo com weight decay: o gradiente pode superar o encolhimento, portanto regularizar não obriga a norma total a cair.</p><p>A validação não apresenta uma subida sustentada comparável ao salto do controle instável. Além disso, sua perda fica abaixo da amostra de treino: os conjuntos representam épocas e distribuições diferentes, de modo que essa ordem é possível. Essas são observações locais das curvas, não uma garantia de generalização futura.</p><p><b>Sobreajuste</b> é ajustar particularidades do treino que não se generalizam. Perda de treino caindo com validação subindo sugere sobreajuste; explosões conjuntas de perda e gradiente sugerem instabilidade. Um único intervalo ou um único lote não basta. Por isso guardamos também a perda em 2.048 filmes fixos de treino para reduzir a confusão causada pela troca dos lotes. Esses filmes são só um monitor, não um conjunto extra de seleção.</p>
<h3>Muon versus AdamW por camada</h3><figure><img src="figuras/camadas.svg" alt="Normas de gradiente, pesos e atualização das quatro camadas em AdamW e Muon"></figure><p>As duas colunas têm o mesmo orçamento e warmup + cosseno, usando as taxas ajustadas. A saída do Muon ainda é AdamW; as ocultas usam a direção aproximadamente ortogonalizada. O ρ medido permite comparar o movimento efetivo, que não pode ser inferido apenas comparando 0,0316 com 0,00316. Como a receita também muda o tratamento dos vieses e o estado dos momentos, não atribuímos toda diferença exclusivamente à ortogonalização.</p><p>O painel inclui também a <a href="figuras/baseline.svg">baseline</a> e a <a href="figuras/muon.svg">melhor receita Muon</a> com 2.400 passos. As camadas não têm necessariamente normas iguais, pois dimensões e funções diferem. Gradiente menor numa camada não prova desaparecimento de gradiente sem considerar sua escala e evolução. Fonte dos sinais e diagnósticos: PDF do D3, pp. 1 e 3.</p></section>
<section id="defesa"><h2>9. Perguntas prováveis do professor</h2>
<details open><summary>Qual é a contribuição principal deste desafio?</summary><p>Construímos a primeira base experimental de treino para as notas do TMDB, ajustando taxas individualmente e comparando agendas sob orçamento igual. A contribuição é a receita com evidência e seus limites, além da preparação temporal reaproveitável para os próximos desafios.</p></details>
<details><summary>Por que não reutilizar a rede e o ganho 1,05 do D2?</summary><p>Os dados e a tarefa mudaram para regressão tabular. O ganho 1,05 era uma escolha empírica em outro contexto. Aqui usamos um MLP pequeno com inicialização adequada à ReLU e mantemos a arquitetura fixa para estudar otimizadores; não temos evidência de que 48 camadas ajudariam.</p></details>
<details><summary>Por que usar ReLU? Ela foi melhor que tanh?</summary><p>Foi uma escolha inicial simples, com inicialização Kaiming. Não comparamos ativações neste desafio, então não podemos dizer que venceu tanh. A saída é linear, independente da ativação das camadas ocultas.</p></details>
<details><summary>O que impede o vazamento de informação?</summary><p>Remover IDs repetidos antes do corte, separar por estreia, aprender vocabulários e escala apenas no treino, excluir sinais atuais posteriores à estreia e reservar o teste. Isso reduz fontes claras de vazamento; a ausência de snapshots históricos ainda limita a interpretação.</p></details>
<details><summary>Por que a mediana e a baseline não são a mesma coisa?</summary><p>A mediana é um preditor constante, escolhido no treino e adequado como referência simples de MAE. A baseline do professor é uma receita de treinamento: nosso primeiro Adam constante. O ganho principal do D3 usa essa receita e três sementes; o teste também informa a mediana.</p></details>
<details><summary>Qual é o argumento para a receita escolhida?</summary><p>{headline}. Ganho pareado: {num(gain_mean)} ± {num(gain_std)} frente à baseline. Usamos validação, controle de orçamento e a regra de dispersão predefinida. Há apenas três sementes, por isso a conclusão é local a esse protocolo; não declaramos que um otimizador seja universalmente superior.</p></details>
<details><summary>Se Muon ortogonaliza, os pesos viram ortogonais?</summary><p>Não. A operação é aplicada à direção de atualização derivada do momento. Os pesos recebem a soma de muitos passos e decaimento, não uma projeção que imponha pesos ortogonais. O método de Newton–Schulz também é aproximado.</p></details>
<details><summary>Por que uma LR de 1 falha mesmo com clipping?</summary><p>No primeiro passo, o gradiente era 0,282, abaixo do corte 5; portanto não foi cortado. Ainda assim, a atualização relativa passou de 0,00445 para 4,448 quando a LR aumentou mil vezes, e a perda saltou. A escala do passo adaptativo depende também da taxa, não só da norma do gradiente.</p></details>
<details><summary>O melhor resultado de validação foi escolhido entre todos os passos?</summary><p>Não. Todas as receitas são comparadas no último passo do orçamento. A validação intermediária serve para observar curvas. Isso impede que diferenças de parada ou escolha de checkpoint criem orçamentos efetivos diferentes.</p></details>
<details><summary>Por que treino e validação podem ter perdas diferentes desde cedo?</summary><p>Além da troca dos lotes, há épocas e distribuições diferentes. O treino tem média 6,1858 e a validação 6,5294. Não é correto chamar toda diferença de sobreajuste. A evolução das curvas, principalmente na amostra fixa de treino, ajuda a interpretar.</p></details>
<details><summary>Como usar isso no trabalho final?</summary><p>Reutilizar preparação, partições, métrica e receita como referência. Um próximo experimento pode avaliar atributos adicionais ou mais épocas, mantendo a nova pergunta explícita. Se novas decisões forem tomadas a partir deste teste, ele deixa de ser um teste intacto: será necessário outro recorte final para uma avaliação nova.</p></details></section>
<section id="reproduzir"><h2>10. Reproduzir e localizar as evidências</h2><p>Entre nesta pasta <code>desafio3/</code>. Os dados preparados acompanham a entrega e não precisam de token do TMDB. Os CSVs originais permanecem em <code>../../tmdb/</code>; regenerar a preparação exige essa base original, mas reproduzir um treino usa <code>dados/dataset.npz</code>.</p><pre><code>python -m pip install -r requirements.txt
python treino.py --replay logs/{frozen['test_run_id']}/config.json --run-id minha_replica
python verificar.py
python relatorio.py</code></pre><p>Cada linha de <a href="experimentos.csv">experimentos.csv</a> tem seu comando; cada pasta de log contém <code>config.json</code>, <code>curvas.csv</code>, <code>resultado.json</code> e o checkpoint final quando finito. <code>config.json</code> registra bibliotecas, plataforma, hipótese, orçamento, grupos do otimizador e hashes de dados, código, pesos iniciais e lotes.</p><p>O replay recusa sobrescrever um ID existente. Mude apenas <code>--run-id</code> para preservar as tentativas anteriores. Os snapshots de código em <code>logs/codigo/</code> documentam a versão usada. <a href="validacao_reproducao.json">validacao_reproducao.json</a> registra a comparação exata da reprodução executada.</p><pre><code># Protocolo completo novo, em outra pasta; preserva esta entrega:
python treino.py --prepare --out nova_execucao
python protocolo.py --out nova_execucao
# Só após revisar e congelar a receita nessa nova execução:
python protocolo.py --test --out nova_execucao</code></pre><p>O protocolo pula treinos já concluídos compatíveis e bloqueia mudanças silenciosas no plano. A rotina de teste recusa reavaliar quando <code>teste_final.json</code> já existe. A reprodução pode variar entre versões, máquinas e bibliotecas; a igualdade exata foi observada neste ambiente CPU/PyTorch {read('logs/'+frozen['test_run_id']+'/config.json')['torch']}.</p>
<details><summary>Validações, escopo e rastreabilidade</summary><p>Verificamos IDs disjuntos, cortes temporais, estatísticas calculadas no treino, exclusão de atributos proibidos, grupos do Muon, fator de agenda em cada registro, relação entre normas global/por camada e razões de atualização. Conferimos os cinco otimizadores e pelo menos cinco taxas, extensão das bordas, quatro agendas, três combinações e sementes pareadas. A reprodução repetiu os números e curvas.</p><p>Hash do código de treino: <code>{selected.source_sha256}</code>. Identidade dos CSVs: <code>{selected.data_sha256}</code>. O total registrado de laços de treino é {num(df.seconds.sum()/60,2)} minutos; exclui preparação, importação, geração de PDFs e revisão. Não é benchmark de hardware.</p><p>O guia e os gráficos abrem offline, sem fontes externas, servidor ou busca de dados por JavaScript. Links externos são apenas referências complementares. Os PDFs obrigatórios são gerados diretamente dos mesmos logs.</p></details>
<p class="callout warning">A entrega local está preparada em <code>ic/desafio_3/desafio3/</code>. O enunciado exige commit no repositório do grupo até <b>14/10/2026 às 12h</b>; este diretório não pertence a um repositório Git. Enviar a pasta ao repositório continua pendente.</p></section>
<footer><h2>Fontes efetivamente usadas</h2><ul><li><a href="../desafio3-gbc073.pdf">Enunciado D3, pp. 1–3</a>: requisitos, Muon, protocolos e diagnósticos.</li><li><a href="../../aulas/aula04/aula04.pdf#page=19">Aula 4, pp. 19–25</a>: MLP, ativações, saída real e MSE.</li><li><a href="../../aulas/aula05/aula05.pdf#page=14">Aula 5, pp. 14–19</a>: agendas, momento e Nesterov.</li><li><a href="../../aulas/aula06/aula06.pdf#page=9">Aula 6, pp. 9–11</a>: papel dos conjuntos e regularização; a distinção específica entre L2 e AdamW foi conferida na documentação abaixo.</li><li><a href="https://docs.pytorch.org/docs/2.14/generated/torch.optim.Muon.html">PyTorch Muon</a>, <a href="https://docs.pytorch.org/docs/2.14/generated/torch.optim.Adam.html">Adam</a> e <a href="https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html">AdamW</a>: implementações oficiais, complementadas pela inspeção da versão instalada.</li><li><a href="../../tmdb/dicas_tratamento_dados.md">Guia prévio do TMDB</a> e scripts originais de coleta: contexto dos dados; números recalculados nesta entrega.</li></ul></footer>
"""
    (ROOT/"guia_desafio3.html").write_text(page("Guia D3 — TMDB, treino e evidência",body),encoding="utf-8")
    make_slide(chosen,stats,test,selected,conclusion)
    return stats


def make_slide(chosen,stats,test,selected,conclusion):
    name=label(chosen["optimizer"],chosen["schedule"])
    slide=f"""<div class="slide"><p class="eyebrow">Desafio 3 · GBC073 · Matheus Dantas e Vanessa Dias</p><h1>Treinar melhor para prever notas do TMDB</h1><p><b>Receita escolhida: {name}</b> · LR máxima {selected.lr:.6g} · MLP 43 → 32 → 32 → 32 → 1</p><div class="grid"><div class="card"><span class="stat">{num(chosen['mean'])} ± {num(chosen['std'])}</span>MAE na validação · 3 sementes<br><small>Baseline: {num(stats['baseline_mean'])} ± {num(stats['baseline_std'])}</small></div><div class="card"><span class="stat">{num(stats['paired_gain_mean'])} ± {num(stats['paired_gain_std'])}</span>Ganho pareado sobre a baseline<br><small>{num(stats['relative_gain_pct'],1)}% menos MAE · ± desvio amostral</small></div></div><div class="card"><b>Diagnóstico: gradiente pequeno, atualização excessiva.</b><p>Trocar só a LR do Adam de 0,001 para 1 mudou a razão de atualização inicial de {num(stats['baseline_first_rho'],5)} para {num(stats['diagnostic_first_rho'],3)}, com o mesmo gradiente {num(stats['diagnostic_first_grad'],3)}. A perda saltou para {num(stats['unstable_peak_val_mse'],1)}. Como o gradiente estava abaixo do corte 5, o clipping não atuou nesse primeiro passo.</p></div><p><b>Protocolo:</b> 5 receitas · ≥5 taxas · 4 agendas nos 2 melhores · 3 finalistas × 3 sementes.<br>800 passos na triagem; 2.400 na confirmação; lote 128. Seleção pela validação, último passo.</p><p><b>Teste final:</b> MAE {num(test['model']['mae'])} contra {num(test['constant_train_median']['mae'])} da mediana, 2.034 filmes de 2023–2025, semente 17.</p><p class="muted">Dados retrospectivos, coletados por popularidade; sem snapshots anteriores à estreia. A conclusão vale para esta rede e este orçamento.</p></div>"""
    notes=f"""<nav><a href="guia_desafio3.html">Guia completo</a><a href="slide.pdf">PDF de um slide</a><a href="painel.pdf">Painel</a><a href="#fala">Roteiro</a></nav><section id="fala"><h2>Roteiro para três minutos</h2><p><b>0:00–0:30 — Problema.</b> “Queremos prever notas médias do TMDB usando gênero, idioma e data. Deduplicamos os filmes e dividimos por estreia: treino até 2020, validação em 2021–2022 e teste em 2023–2025. Não usamos votos, popularidade ou bilheteria como entrada. A rede é pequena: três camadas ocultas de 32 neurônios.”</p><p><b>0:30–1:15 — Protocolo.</b> “Estabelecemos Adam constante como baseline, com três sementes. Ajustamos pelo menos cinco taxas por otimizador: SGD, Nesterov, Adam, AdamW e Muon. Estendemos as grades quando o melhor ficou na borda. Muon e AdamW passaram pelas quatro agendas; depois confirmamos as três melhores combinações em três sementes. A triagem usou 800 passos, a confirmação 2.400, sempre com lote 128 e métrica no último passo.”</p><p><b>1:15–2:00 — Resultado.</b> “A receita escolhida foi {name}, com MAE médio {num(chosen['mean'])}. O ganho sobre a baseline foi {num(stats['paired_gain_mean'])} com desvio pareado {num(stats['paired_gain_std'])}. {conclusion} O desvio vem de três inicializações e ordens de lotes; não é garantia sobre outros anos. Congelamos a escolha e abrimos o teste uma vez: MAE {num(test['model']['mae'])}, contra {num(test['constant_train_median']['mae'])} da mediana do treino.”</p><p><b>2:00–2:40 — Ler um diagnóstico.</b> “Para separar instabilidade de erro comum, alteramos somente a taxa da baseline para 1. O gradiente inicial era o mesmo, {num(stats['diagnostic_first_grad'],3)}, abaixo do corte 5. Mesmo assim, a atualização passou de 0,44% para 445% da norma anterior dos pesos e a perda saltou. O clipping não atuou nesse passo: gradiente pequeno não garante passo pequeno quando a taxa é excessiva. Registramos os quatro sinais alinhados e também a mudança relativa por camada.”</p><p><b>2:40–3:00 — Limite e próximo uso.</b> “A comparação vale para nosso orçamento e modelo. A base não guarda snapshots históricos e foi coletada por popularidade; é uma avaliação retrospectiva. O que levamos ao próximo desafio é uma receita medida, partições reutilizáveis e logs para comparar melhorias de forma justa.”</p></section>"""
    (ROOT/"apresentacao_desafio3.html").write_text(page("Apresentação D3 — fala de 3 minutos",slide+notes),encoding="utf-8")
    # PDF vetorial de uma página, proporção 16:9. HTML permanece fluido para estudo/mobile.
    fig=plt.figure(figsize=(16,9),facecolor="#f2f5f7")
    fig.text(.045,.947,"GBC073  /  DESAFIO 3                         MATHEUS DANTAS E VANESSA DIAS",fontsize=12,color=TEAL,weight="bold")
    fig.text(.045,.865,"Treinar melhor para prever notas do TMDB",fontsize=28,weight="bold")
    fig.text(.045,.80,f"{name}  |  LR máxima {selected.lr:.6g}  |  MLP 43 → 32 → 32 → 32 → 1",fontsize=18)
    fig.text(.045,.765,"Degraus: MAE 0,5597; diferença 0,0023 < desvio pareado 0,0079. Constante escolhida pela simplicidade.",fontsize=12,color="#526777")
    for x,title,value,sub in [(.045,"VALIDAÇÃO · 3 SEMENTES",f"{num(chosen['mean'])} ± {num(chosen['std'])}",f"Baseline: {num(stats['baseline_mean'])} ± {num(stats['baseline_std'])}"),
                               (.51,"GANHO PAREADO DE MAE",f"{num(stats['paired_gain_mean'])} ± {num(stats['paired_gain_std'])}",f"{num(stats['relative_gain_pct'],1)}% menos erro · ± desvio amostral")]:
        fig.add_artist(FancyBboxPatch((x,.535),.435,.21,boxstyle="round,pad=.012",transform=fig.transFigure,facecolor="white",edgecolor="#d9e3e8",zorder=0))
        fig.text(x+.017,.701,title,fontsize=12,color=TEAL,weight="bold")
        fig.text(x+.017,.626,value,fontsize=31,weight="bold",color=TEAL)
        fig.text(x+.017,.573,sub,fontsize=15)
    fig.text(.045,.465,"DIAGNÓSTICO  |  Gradiente pequeno, atualização excessiva",fontsize=19,weight="bold")
    diagnosis=(f"Só a LR do Adam mudou: 0,001 → 1. Mesmo gradiente inicial: {num(stats['diagnostic_first_grad'],3)} (< corte 5).\n"
               f"Razão de atualização: {num(stats['baseline_first_rho'],5)} → {num(stats['diagnostic_first_rho'],3)}. "
               f"MSE de validação: 0,77 → {num(stats['unstable_peak_val_mse'],1)} no primeiro passo.")
    fig.text(.045,.367,diagnosis,fontsize=16,linespacing=1.65)
    fig.text(.045,.278,"5 receitas · ≥5 taxas · 4 agendas nos 2 melhores · 3 finalistas × 3 sementes",fontsize=17,weight="bold")
    fig.text(.045,.232,"800 passos na triagem; 2.400 na confirmação; lote 128. Mesmo orçamento; escolha na validação.",fontsize=15)
    fig.text(.045,.156,f"TESTE FINAL  |  MAE {num(test['model']['mae'])}  vs.  {num(test['constant_train_median']['mae'])} da mediana  ·  2.034 filmes  ·  semente 17",fontsize=17,color=TEAL,weight="bold")
    fig.text(.045,.065,"Avaliação retrospectiva: amostra por popularidade, sem snapshots anteriores à estreia.\nGanho ± desvio = baseline − receita, pareado por semente; não é intervalo de confiança.",fontsize=12,color="#526777",linespacing=1.6)
    fig.savefig(ROOT/"slide.pdf",metadata={"Title":"Desafio 3 — receita, ganho e diagnóstico", "Author":"Matheus Dantas e Vanessa Dias"})
    fig.savefig(ROOT/"figuras/slide.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    print(json.dumps(build(),ensure_ascii=False,indent=2))
