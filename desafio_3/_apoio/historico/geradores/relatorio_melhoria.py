"""Relatório da extensão de dados, com artefatos novos e histórico original preservado."""
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

import relatorio as old
from treino import ROOT, write_json
from melhorar_dados import OUT, read, validation_predictions, gather

FINAL=OUT/"protocolo_final"
LABELS={"base":"Gênero + idioma + data", "duracao":"Base + duração tratada", "producao":"Duração + orçamento tratado",
        "estudios":"Duração + estúdios", "diretores":"Duração + diretores", "elenco":"Duração + elenco",
        "votos50_treino":"Duração, treino com ≥50 votos"}


def diff(a,b):
    values=np.array(a)-np.array(b)
    return {"mean":float(values.mean()),"std":float(values.std(ddof=1)),"values":values.tolist()}


def svg(fig,name,pdf):
    fig.savefig(OUT/"figuras"/f"{name}.svg",bbox_inches="tight")
    fig.savefig(OUT/"figuras"/f"{name}.png",bbox_inches="tight",dpi=135)
    pdf.savefig(fig);plt.close(fig)


def plot_all(selection,secondary,frozen,df):
    (OUT/"figuras").mkdir(exist_ok=True)
    (FINAL/"figuras").mkdir(exist_ok=True)
    old.ROOT=FINAL  # Reaproveita exclusivamente os helpers de plot, lendo os novos logs.
    selected=df[df.run_id==frozen["test_run_id"]].iloc[0]
    base=df[df.run_id=="baseline_s17"].iloc[0]
    muon=df[(df.optimizer=="muon")&(df.steps==2400)&df.phase.isin(["confirm","panel"])&(df.seed==17)].sort_values("val_mae").iloc[0]
    unstable=df[df.run_id=="diagnostico_adam_lr1_s17"].iloc[0]
    with PdfPages(OUT/"painel.pdf") as pdf:
        for row,title,name in [(selected,"Receita escolhida na validação — dados tratados","escolhida"),
                               (base,"Baseline Adam — mesma duração tratada","baseline"),
                               (muon,"Melhor Muon da triagem — confirmação com duração","muon"),
                               (unstable,"Controle de instabilidade — Adam com LR = 1","instavel")]:
            old.signals(row,title,name,pdf)
        fig,ax=plt.subplots(figsize=(11.69,8.27));fig.subplots_adjust(left=.12,right=.95,top=.88,bottom=.17)
        for opt,g in df[df.phase=="lr"].groupby("optimizer",sort=False):
            g=g.sort_values("lr");ax.plot(g.lr,g.val_mae,"o-",label=old.NAMES[opt])
        ax.set_xscale("log");ax.set(xlabel="Taxa máxima",ylabel="MAE de validação",title="Taxas reajustadas após incluir a duração")
        ax.legend();ax.grid(alpha=.2)
        fig.text(.12,.06,"800 passos · lote 128 · semente 17 · warmup + cosseno.\nGrade estendida quando o mínimo apareceu na borda; auxiliar do Muon usa a melhor taxa do AdamW.",fontsize=10)
        svg(fig,"taxas",pdf)
        fig,ax=plt.subplots(figsize=(11.69,8.27));fig.subplots_adjust(left=.31,right=.95,top=.88,bottom=.17)
        rows=selection["results"]
        ax.errorbar([r["mean"] for r in rows],np.arange(len(rows)),xerr=[r["std"] for r in rows],fmt="o",capsize=5,color=old.TEAL)
        ax.set_yticks(range(len(rows)),[LABELS[r["name"]] for r in rows]);ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
        ax.set(xlabel="MAE de validação: média ± desvio amostral",title="Qual tratamento acrescenta informação útil?")
        fig.text(.10,.065,"Mesmos 1.274 filmes na validação, AdamW constante 0,00316228, 2.400 passos, três sementes.\nEstúdios/diretores/elenco foram acrescentados separadamente à duração. O filtro de votos só muda o treino.",fontsize=10)
        svg(fig,"ablação",pdf)
        fig,ax=plt.subplots(figsize=(11.69,8.27));fig.subplots_adjust(left=.33,right=.95,top=.88,bottom=.16)
        baseline=df[df.phase=="baseline"].val_mae
        means=[baseline.mean()]+[r["mean"] for r in frozen["confirmation"]]
        stds=[baseline.std()]+[r["std"] for r in frozen["confirmation"]]
        names=["Adam constante: nova baseline"]+[old.label(r["optimizer"],r["schedule"]) for r in frozen["confirmation"]]
        ax.errorbar(means,range(len(means)),xerr=stds,fmt="o",capsize=6,color=old.TEAL)
        ax.set_yticks(range(len(means)),names);ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
        ax.set(xlabel="MAE de validação: média ± desvio, 3 sementes",title="Protocolo D3 repetido com os atributos congelados")
        fig.text(.1,.05,"Todas as receitas desta página recebem as mesmas 45 entradas; 2.400 passos, lote 128.\nNão confundir esse ganho entre otimizadores com o ganho de adicionar duração ao modelo original.",fontsize=10)
        svg(fig,"confirmacao",pdf)
        fig,axes=plt.subplots(3,2,figsize=(11.69,8.27),sharex=True)
        fig.subplots_adjust(left=.11,right=.97,top=.85,bottom=.11,wspace=.28,hspace=.18)
        best=read(FINAL/"selecao_taxas.json")
        for col,opt in enumerate(["adamw","muon"]):
            d=pd.read_csv(FINAL/"logs"/best[opt]["run_id"]/"curvas.csv")
            for scope,name in [("hidden1","Oculta 1"),("hidden2","Oculta 2"),("hidden3","Oculta 3"),("head","Saída")]:
                for row,metric in enumerate(["grad","theta","rho"]):
                    axes[row,col].plot(d.step,d[f"{metric}_{scope}"],label=name)
                    axes[row,col].grid(alpha=.18)
                    if metric!="theta":axes[row,col].set_yscale("log")
            axes[0,col].set_title(old.NAMES[opt]);axes[0,col].legend(ncol=2,fontsize=8)
            axes[2,col].set_xlabel("Passos")
        for ax,lab in zip(axes[:,0],["‖gradiente‖₂ antes do corte","‖parâmetros‖₂","Razão de atualização ρ"]):ax.set_ylabel(lab)
        fig.suptitle("AdamW e Muon: sinais por camada com dados tratados",fontsize=16,y=.98)
        fig.text(.11,.91,"800 passos, mesma semente e warmup + cosseno; cada otimizador com a taxa ajustada.\nMuon atualiza matrizes ocultas; vieses e saída usam AdamW. ρ inclui a mudança efetivamente aplicada.",fontsize=10)
        svg(fig,"camadas",pdf)
        fig,ax=plt.subplots(figsize=(11.69,8.27));fig.subplots_adjust(left=.12,right=.95,top=.86,bottom=.16)
        x=np.arange(2);w=.18
        original=[selection["results"][0],secondary["base"]];treated=[selection["selected"],secondary["treated"]]
        ax.errorbar(x-w,[r["mean"] for r in original],yerr=[r["std"] for r in original],fmt="o",capsize=7,label="Sem duração")
        ax.errorbar(x+w,[r["mean"] for r in treated],yerr=[r["std"] for r in treated],fmt="o",capsize=7,label="Com duração tratada")
        ax.set_xticks(x,["Validação 2021–2022\ntreino até 2020","Validação histórica 2019–2020\ntreino até 2018"])
        ax.set(ylabel="MAE (média ± desvio amostral)",title="A direção do ganho reaparece em outra janela")
        ax.legend();ax.grid(alpha=.2)
        fig.text(.1,.045,"Mesma receita AdamW constante, 2.400 passos, três sementes.\nA janela histórica é corroboração; seus anos integravam o treino anterior, portanto não é novo teste intacto.",fontsize=10)
        svg(fig,"janelas",pdf)
        fresh=read(OUT/"teste_2026.json")
        fig,ax=plt.subplots(figsize=(11.69,8.27));fig.subplots_adjust(left=.14,right=.95,top=.82,bottom=.22)
        names=["Original (43 entradas)","Tratada (45 entradas)","Mediana do treino"]
        values=[fresh["scores"][name]["mae"] for name in ["original","tratada","mediana"]]
        bars=ax.bar(names,values,color=["#526777",old.TEAL,"#b9c7ce"],width=.6)
        ax.bar_label(bars,labels=[old.num(v) for v in values],padding=9,fontsize=15)
        ax.set(ylim=(0,1),ylabel="MAE nos mesmos filmes — menor é melhor",title="O ganho da validação não se confirmou em 2026")
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
        fig.text(.14,.88,"395 filmes de janeiro a junho de 2026 · ≥10 votos · receitas congeladas · semente 17",fontsize=11)
        fig.text(.14,.07,"MAE tratado 0,00098 ponto maior: resultados praticamente iguais, sem teste formal de equivalência.\nAvaliação única em IDs excluídos de todas as partições anteriores; nenhuma retunagem depois.\nMesmo snapshot retrospectivo, sem comprovação de disponibilidade dos atributos antes da estreia.",fontsize=10,linespacing=1.6)
        svg(fig,"teste_2026",pdf)
    old.ROOT=ROOT
    return selected,base,unstable


def build():
    gather()
    selection=read(OUT/"selecao_atributos.json");secondary=read(OUT/"janela_secundaria.json")
    frozen=read(FINAL/"receita_congelada.json");chosen=frozen["selected"]
    fresh_test=read(OUT/"teste_2026.json")
    test_diagnostic=read(OUT/"diagnostico_2026.json")
    df=pd.read_csv(FINAL/"experimentos.csv");allruns=pd.read_csv(OUT/"experimentos.csv")
    selected,base,unstable=plot_all(selection,secondary,frozen,df)
    prep=read(FINAL/"dados/preprocessamento.json")
    original=selection["results"][0]
    overall=diff(original["values"],chosen["values"])
    optimizer_gain=diff(df[df.phase=="baseline"].sort_values("seed").val_mae.to_numpy(),chosen["values"])
    marginal=diff(selection["selected"]["values"],chosen["values"])
    stats={"old_validation_mae":original["mean"],"new_validation_mae":chosen["mean"],"new_validation_std":chosen["std"],
           "gain_over_original":overall,"gain_data_only":selection["gain_vs_base"],"gain_optimizer_new_baseline":optimizer_gain,
           "gain_over_fixed_recipe_with_duration":marginal,"relative_reduction_pct":100*overall["mean"]/original["mean"],
           "selected_optimizer":chosen["optimizer"],"selected_schedule":chosen["schedule"],"lr":float(selected.lr),
           "features":prep["feature_names"],"new_run_count":len(allruns),"old_test_2023_2025_reevaluated":False,
           "new_test_2026":fresh_test,
           "historical_window_gain":secondary["gain"],"source_preparation_sha256":prep["preparation_source_sha256"]}
    write_json(OUT/"resumo_melhoria.json",stats)
    # Export tabular para inspecionar os dados tratados, com alvo identificado separadamente.
    with np.load(FINAL/"dados/dataset.npz") as data:
        rows=[]
        for split in ["train","val"]:
            d=pd.DataFrame(data[f"x_{split}"],columns=prep["feature_names"])
            d.insert(0,"split",split);d.insert(0,"id",data[f"id_{split}"])
            d["vote_average_target"]=data[f"y_{split}"];rows.append(d)
        pd.concat(rows,ignore_index=True).to_csv(FINAL/"dados/filmes_tratados.csv",index=False)
    tables=[]
    for r in selection["results"]:
        tables.append({"Tratamento":LABELS[r["name"]],"Entradas":r["n_features"],"S17":r["values"][0],"S29":r["values"][1],"S43":r["values"][2],
                       "MAE médio":r["mean"],"Desvio":r["std"],"Evidência":f'<a href="variantes/{r["name"]}/resumo.json">resumo</a>'})
    table=pd.DataFrame(tables)
    confirmation=pd.DataFrame([{"Receita":old.label(r["optimizer"],r["schedule"]),"Média":r["mean"],"Desvio":r["std"],
                                "S17":r["values"][0],"S29":r["values"][1],"S43":r["values"][2]} for r in frozen["confirmation"]])
    logtable=allruns.copy()
    logtable["execução"]=[f'<a href="{folder.removeprefix("melhoria_dados/")}/logs/{rid}/config.json">{rid}</a>' for folder,rid in zip(logtable.folder,logtable.run_id)]
    num=old.num
    featuregain=selection["gain_vs_base"]
    budgetdiff=diff(selection["selected"]["values"],next(r for r in selection["results"] if r["name"]=="producao")["values"])
    changedstats=prep["numeric"]["runtime"]
    before=read(ROOT/"teste_final.json")
    growth=pd.read_csv(FINAL/"logs"/unstable.run_id/"curvas.csv")
    basecurve=pd.read_csv(FINAL/"logs"/base.run_id/"curvas.csv")
    finalcurve=pd.read_csv(FINAL/"logs"/selected.run_id/"curvas.csv")
    parts=pd.read_csv(FINAL/"dados/particoes.csv");valparts=parts[parts.split=="val"]
    analysis=[]
    for r in [original,selection["selected"]]:
        for rid in r["run_ids"]:
            path=ROOT/r["folder"]/f"validacao_{rid}.csv"
            p=pd.read_csv(path).merge(valparts[["id","vote_count"]],on="id",validate="one_to_one")
            for title,mask in [("10–49 votos",p.vote_count.lt(50)),("≥50 votos",p.vote_count.ge(50))]:
                analysis.append({"representation":r["name"],"seed":int(rid.split("s")[-1]),"group":title,"n":int(mask.sum()),"mae":float(p.loc[mask,"absolute_error"].mean())})
    pd.DataFrame(analysis).to_csv(OUT/"erros_por_votos.csv",index=False)
    body=f"""
<header><p class="eyebrow">GBC073 · Desafio 3 · Ampliação autorizada após a versão inicial</p><h1>Tratamento dos dados: ganho e limites</h1><p>Testamos duração, orçamento, créditos e confiabilidade do alvo. Acrescentar <b>duração tratada</b> reduziu o erro de validação; depois reajustamos os otimizadores. O ganho não se confirmou no teste temporal reservado de 2026.</p><p>MAE é erro em pontos da nota: <b>menor é melhor</b>. Um MAE de 0,53 significa distância média de aproximadamente meio ponto na escala 0–10, não 53% de acerto.</p></header>
<nav><a href="#resultado">Resultado</a><a href="#tratamento">Tratamento</a><a href="#tentativas">Tentativas</a><a href="#protocolo">Novo D3</a><a href="#limites">Limites</a><a href="#reproduzir">Reproduzir</a><a href="../guia_desafio3.html">Teoria e versão inicial</a></nav>
<section id="resultado"><h2>1. Quanto melhorou, na mesma validação?</h2><div class="grid"><div class="card"><span class="stat">{num(original['mean'])}</span>Receita escolhida inicialmente<br><small>MAE médio, três sementes</small></div><div class="card"><span class="stat">{num(selection['selected']['mean'])}</span>Mesma receita + duração tratada<br><small>Isola a ampliação dos atributos</small></div><div class="card"><span class="stat">{num(chosen['mean'])}</span>Após repetir o protocolo D3<br><small>{old.label(chosen['optimizer'],chosen['schedule'])}</small></div></div>
<div class="callout"><b>Redução total de {num(100*overall['mean']/original['mean'],2)}% no MAE médio da validação.</b> Ganho pareado de {num(overall['mean'])} ± {num(overall['std'])} ponto, nas sementes 17, 29 e 43. A maior parte da melhoria veio da informação de duração, não de um modelo maior.</div>
<p>Todos esses números usam <b>os mesmos 1.274 filmes de 2021–2022</b>, treino até 2020, lote 128 e 2.400 passos por execução. Não removemos filmes difíceis da validação para diminuir o erro. A rede tem as mesmas três camadas ocultas de 32 unidades; a entrada passa de 43 para 45 atributos, totalizando 3.617 parâmetros.</p>
<p class="callout warning"><b>O ganho de validação não se confirmou no novo teste.</b> Após congelar a receita, usamos uma única vez os {fresh_test['n']} filmes elegíveis do primeiro semestre de 2026, que estavam fora de todas as partições anteriores. Modelo antigo: MAE {num(fresh_test['scores']['original']['mae'])}; tratado: {num(fresh_test['scores']['tratada']['mae'])}. Ficaram praticamente iguais. O teste antigo de 2023–2025 não foi reaberto; seu MAE {num(before['model']['mae'])} não deve ser comparado diretamente com outra população de filmes.</p><p><a href="apresentacao_desafio3.html">Apresentação atualizada</a> · <a href="slide.pdf">Slide único</a> · <a href="painel.pdf">Painel completo</a> · <a href="experimentos.csv">Todos os novos experimentos</a></p></section>
<section id="tratamento"><h2>2. O que já existia e o que tratamos agora</h2><p>A base original já tinha sido consolidada e deduplicada antes do corte temporal; gêneros e idiomas tinham indicadores, e o ano estava padronizado com estatísticas do treino. Portanto, não era uma base totalmente bruta. A nova hipótese foi aproveitar metadados descartados na primeira versão, sem mudar as regras de elegibilidade do resultado principal.</p>
<p>Reutilizamos as mesmas linhas canônicas dos CSVs, identificadas por ID, arquivo e linha. A preparação nova reproduziu <b>exatamente</b> os 43 atributos anteriores e as três métricas da receita antiga. Esse controle verifica que a diferença posterior não veio de trocar silenciosamente os filmes ou as partições. Os CSVs originais permanecem intactos e seus hashes foram conferidos.</p>
<h3>Duração: ausente não significa filme de zero minuto</h3><p>No treino, 57 dos 35.527 filmes elegíveis têm duração não positiva; na validação, são 2 de 1.274. Valores positivos variam de 1 a 743 minutos. Inspecionamos os extremos: a amostra contém curtas e obras longas como <i>Shoah</i> e <i>Out 1</i>. Não apagamos esses filmes nem presumimos que toda duração extrema fosse erro.</p>
<ol><li><b>Marcar ausência:</b> valor não finito ou ≤0 vira ausente, com indicador binário separado.</li><li><b>Imputar:</b> preencher o ausente pela mediana dos valores positivos do treino, <b>{num(changedstats['median_positive'],0)} minutos</b>. Imputação é uma substituição prática; o indicador informa que não era um valor observado.</li><li><b>Transformar:</b> aplicar <code>log1p(duração)</code> = ln(1 + duração), reduzindo diferenças de escala entre valores comuns e extremos, sem excluir registros.</li><li><b>Padronizar:</b> subtrair a média e dividir pelo desvio do log no treino. Aplicar os mesmos números na validação.</li></ol>
<div class="equation">duração_z = [ln(1 + duração_preenchida) − {num(changedstats['log_mean'],6)}] / {num(changedstats['log_std'],6)}</div>
<p>Exemplo: um filme com 100 minutos vira aproximadamente {num((np.log1p(100)-changedstats['log_mean'])/changedstats['log_std'],3)}, com indicador de ausência 0. Se a duração estiver ausente, usamos 95 minutos para calcular o número, mas o indicador é 1. Assim a rede pode distinguir ausência de uma duração real de 95 minutos.</p>
<pre><code>validos = duracao.where(duracao &gt; 0)
mediana = validos_do_treino.median()
preenchida = validos.fillna(mediana)
valor = np.log1p(preenchida)
entrada = (valor - media_log_treino) / desvio_log_treino
ausente = validos.isna().astype(float)</code></pre>
<p>O trecho resume <code>fit_features</code> e <code>transform</code> em <a href="../melhorar_dados.py">melhorar_dados.py</a>. A implementação também checa valores não finitos. A função de ajuste recebe apenas o treino, tornando explícito de onde vêm mediana, escala e vocabulários. A validação não define limites ou estatísticas.</p>
<p>O teste comparou <b>adicionar duração com esse tratamento</b> ao modelo sem duração. Não isolamos quanto do ganho veio especificamente do logaritmo, da padronização ou do indicador; eles compõem a representação testada. A normalização não cria informação sobre a nota: oferece uma escala mais adequada ao treinamento.</p>
<h3>Orçamento: muitos zeros e escala muito desigual</h3><p>Há orçamento positivo em 10.729 dos 35.527 filmes de treino; <b>24.798 valores, cerca de 70%, são zero</b>. Tratamos não positivos/não finitos como ausentes, imputamos a mediana dos positivos, aplicamos log1p e padronização, acrescentando um indicador. Os valores positivos vão de 1 a 700 milhões; quantis ficam na auditoria. Não inventamos correções de moeda, inflação ou números de filmes específicos.</p><p>Acrescentar orçamento à duração reduziu a média de 0,53216 para 0,53119. O ganho {num(budgetdiff['mean'])} ficou abaixo do desvio pareado {num(budgetdiff['std'])}. Mantivemos a duração como escolha mais simples e melhor documentada quanto à disponibilidade. Isso não prova que orçamento seja inútil; só não demonstrou melhoria estável neste protocolo.</p>
<h3>Créditos: indicadores pequenos, sem médias da nota</h3><p>Testamos estúdios, diretores e elenco separadamente sobre a duração. Normalizamos espaços, Unicode e caixa dos nomes, usamos indicadores de presença e reservamos flags para ausentes e raros/inéditos. Os vocabulários exigem pelo menos 20 filmes no treino e limitam-se a 64 estúdios, 64 diretores ou 128 atores. Um filme pode ativar vários indicadores. Não usamos identificadores como números ordinais, embeddings ou target encoding.</p><p>Os CSVs guardam nomes separados por vírgulas, não IDs de pessoas. Homônimos e nomes com vírgula continuam ambíguos; limpar a grafia não resolve identidade. Nomes frequentes em filmes antigos também podem ser raros nos anos recentes. Preservamos as tentativas e seus indicadores de cobertura, sem alegar que créditos causam boas notas.</p><p>Para conferir os números e a matriz resultante: <a href="protocolo_final/dados/preprocessamento.json">transformações escolhidas</a>, <a href="protocolo_final/dados/filmes_tratados.csv">CSV tratado</a> e <a href="protocolo_final/dados/particoes.csv">filmes por partição</a>. No CSV, <code>id</code> e <code>split</code> são auditoria; <code>vote_average_target</code> é o alvo. Somente as 45 colunas listadas em <code>feature_names</code> entram na rede.</p></section>
<section id="tentativas"><h2>3. Todas as alternativas, incluindo as que não ajudaram</h2><p>Antes de rodar, salvamos hipóteses e orçamento em <a href="plano_tratamento.json">plano_tratamento.json</a>. Nesta etapa usamos sempre AdamW constante, LR 0,00316228, três sementes, 2.400 passos e MSE. Escolhemos pelo MAE final. Ao mudar o número de entradas, muda a primeira matriz e a sequência de inicialização; sementes pareadas não significam pesos idênticos entre dimensões diferentes. Dentro da mesma dimensão e orçamento, inicialização e lotes são iguais.</p>{old.table(table,list(table.columns))}
<figure><img src="figuras/ablação.svg" alt="Comparação do MAE das sete representações, com três sementes"><figcaption>Barras representam desvio amostral, não intervalo de confiança. Todos os pontos avaliam os mesmos filmes.</figcaption></figure>
<p>A duração melhorou nas três sementes; ganho pareado {num(featuregain['mean'])} ± {num(featuregain['std'])}. Estúdios pioraram; diretores e elenco não mostraram ganho consistente. O elenco teve uma boa semente, mas a dispersão aumentou: escolher apenas o 0,5241 da semente 17 esconderia esse resultado. Como nenhum bloco de créditos passou o critério de ganho, a combinação de todos eles, prevista condicionalmente, <b>não foi executada</b>.</p>
<h3>O limiar de votos não pode fabricar uma validação mais fácil</h3><p>A recomendação de comparar 10 e 50 votos foi testada como <b>filtro do treino</b>: passaram a treinar 19.491 filmes, mas os mesmos 1.274 filmes com ≥10 votos continuaram na validação. O MAE foi 0,53776 ± 0,00732, sem ganho sobre 0,53216 da duração com treino ≥10. Mantivemos ≥10 votos. Aumentar o limiar muda a população e o número de passagens pelos dados dentro dos mesmos 2.400 passos, então não isolamos apenas a “qualidade do rótulo”.</p><p>Como vocabulários também são ajustados de novo no treino menor, essa variante tem 39 entradas. Isso é esperado e está registrado. Para consulta, <a href="erros_por_votos.csv">erros por faixa de votos</a> separa os grupos 10–49 e ≥50 na mesma validação; essa análise não foi usada para selecionar outro conjunto mais fácil.</p>
<h3>A melhora reaparece em outra época?</h3><p>Depois de selecionar os atributos, fizemos somente um controle temporal adicional: treino até 2018 e validação em 2019–2020. Com a mesma receita fixa, o MAE passou de {num(secondary['base']['mean'])} ± {num(secondary['base']['std'])} para {num(secondary['treated']['mean'])} ± {num(secondary['treated']['std'])}. O ganho ocorreu nas três sementes, com média {num(secondary['gain']['mean'])} ± {num(secondary['gain']['std'])}.</p><figure><img src="figuras/janelas.svg" alt="O ganho da duração aparece nas duas janelas temporais"></figure><p>Não buscamos novamente atributos nessa janela. Ela corrobora a direção do efeito, mas seus anos integravam o treino do trabalho anterior: não é um novo teste intocado. Evidência: <a href="janela_secundaria.json">janela_secundaria.json</a>.</p></section>
<section id="protocolo"><h2>4. Repetimos o protocolo do professor nos dados escolhidos</h2><p>O <a href="../../desafio3-gbc073.pdf">enunciado, p. 2</a>, exige taxa ajustada por otimizador. Como a entrada mudou, não transferimos a conclusão de qual otimizador era melhor na versão de 43 atributos. Congelamos os 45 atributos e repetimos: baseline Adam constante em três sementes; pelo menos cinco taxas logarítmicas para SGD, Nesterov, Adam, AdamW e Muon; quatro agendas nos dois melhores e Muon, se necessário; três finalistas em três sementes. Triagem: 800 passos. Confirmação: 2.400. Lote 128 em todos.</p><p>A baseline Adam LR 0,001 foi mantida como referência do D3 e recebeu a duração tratada. Separadamente, comparamos a receita atual do grupo, AdamW constante, antes e depois de acrescentar a duração. Isso distingue melhoria dos dados de melhoria do otimizador.</p>{old.table(confirmation,list(confirmation.columns))}<figure><img src="figuras/confirmacao.svg" alt="Confirmação das novas receitas em três sementes"></figure>
<p>A receita escolhida foi <b>{old.label(chosen['optimizer'],chosen['schedule'])}</b>, taxa máxima <b>{selected.lr:.6g}</b>, MAE <b>{num(chosen['mean'])} ± {num(chosen['std'])}</b>. A rede usa MSE e saída linear para a nota centrada na média do treino; ReLU nas ocultas, clipping 5 e weight decay 0,01 nas matrizes, zero nos vieses. Warmup, quando usado, ocupa 10% dos passos e o cosseno termina em 1% da taxa máxima.</p><p>Ganho no novo protocolo frente ao Adam baseline que também recebe duração: {num(optimizer_gain['mean'])} ± {num(optimizer_gain['std'])}. Frente ao AdamW constante já com duração, o ganho é apenas {num(marginal['mean'])} ± {num(marginal['std'])}. Esses ganhos específicos do otimizador não superam a dispersão pareada; não há vantagem clara sobre essas referências. <b>A evidência mais forte na validação é a inclusão da duração</b>, mas ela também precisa enfrentar dados futuros.</p><p>O campo <code>test_run_id</code> do harness identifica a semente 17 predefinida. O teste 2023–2025 continuou fechado nesta rodada; a nova avaliação em 2026 foi executada separadamente, com plano próprio salvo antes de carregar seus exemplos: <a href="plano_teste_2026.json">plano_teste_2026.json</a>. Os checkpoints permaneceram iguais após esse teste.</p>
<h3>O que os sinais sustentam</h3><figure><img src="protocolo_final/figuras/escolhida.svg" alt="Perda, gradiente, norma de pesos e taxa na receita escolhida"></figure><p>Na execução escolhida da semente 17, MSE de validação vai de {num(finalcurve.val_mse.iloc[0])} a {num(finalcurve.val_mse.iloc[-1])}; a norma dos pesos vai de {num(finalcurve.theta_global.iloc[0],2)} a {num(finalcurve.theta_global.iloc[-1],2)}. O painel registra taxa efetivamente usada, gradiente antes do clipping e a atualização real de cada camada, a cada 20 passos. O gráfico de camadas compara Muon e AdamW com taxas ajustadas; não inferimos instabilidade apenas pela métrica final.</p><p>No controle Adam LR 1, a razão de atualização no primeiro passo é {num(growth.rho_global.iloc[0],3)}, contra {num(basecurve.rho_global.iloc[0],5)} na baseline; a MSE após o passo é {num(growth.val_mse.iloc[0],1)}. A taxa altera a atualização mesmo com o mesmo gradiente inicial. A interpretação continua limitada aos passos registrados; o intervalo entre eles pode esconder picos.</p><figure><img src="figuras/camadas.svg" alt="Normas e razão de atualização por camada, AdamW e Muon"></figure></section>
<section id="limites"><h2>5. A avaliação nova de 2026 e o limite da melhora</h2><p>O ano de 2026 havia sido excluído integralmente da primeira entrega. Isso permitiu reservar, depois de congelar atributos e otimizador, um novo recorte cronológico: <b>01/01/2026 a 30/06/2026</b>, pelo menos dez votos, nota válida, mesma deduplicação. O primeiro semestre é um período completo com mais tempo para acumular avaliações que os lançamentos recentes. Havia 597 IDs nessa janela; 395 atenderam à elegibilidade. Nenhum deles aparece em treino, validação ou teste anteriores.</p><div class="table"><table><tr><th>Modelo já congelado</th><th>MAE no mesmo teste 2026</th><th>RMSE</th></tr><tr><td>Original: AdamW constante, 43 entradas</td><td>{num(fresh_test['scores']['original']['mae'])}</td><td>{num(fresh_test['scores']['original']['rmse'])}</td></tr><tr><td>Tratado: AdamW warmup + cosseno, 45 entradas</td><td>{num(fresh_test['scores']['tratada']['mae'])}</td><td>{num(fresh_test['scores']['tratada']['rmse'])}</td></tr><tr><td>Mediana do treino</td><td>{num(fresh_test['scores']['mediana']['mae'])}</td><td>{num(fresh_test['scores']['mediana']['rmse'])}</td></tr></table></div><p><b>A melhora não se confirmou nesse novo teste.</b> A diferença é aproximadamente 0,001 ponto a favor do modelo antigo, pequena demais para uma conclusão forte. Ambos superam a mediana, mas a duração não demonstrou vantagem nos 395 filmes de 2026. Esse teste usa uma única semente predefinida, 17; não apresentamos desvio entre sementes de teste.</p><p>A seleção não foi alterada em resposta ao resultado. Também não trocamos o corte por outro semestre nem calibramos a saída usando essas notas. <a href="teste_2026.json">Resultado</a>, <a href="predicoes_2026.csv">predições por filme</a> e <a href="../avaliar_2026.py">código da avaliação</a> registram o adendo. O teste antigo de 2023–2025 continua preservado sem reavaliação.</p><p>Inspecionando apenas as predições já salvas, a média das notas passou de {num(test_diagnostic['validation']['target_mean'],3)} na validação para {num(test_diagnostic['test_2026']['target_mean'],3)} em 2026. O modelo tratado subestima as notas em média {num(-test_diagnostic['test_2026']['tratada']['bias_prediction_minus_target'],3)} ponto em 2026, contra {num(-test_diagnostic['validation']['bias_prediction_minus_target'],3)} na validação. Há sinais de mudança de distribuição; isso é uma hipótese para investigar no futuro, não uma causa demonstrada nem justificativa para ajustar usando esse teste. Veja <a href="diagnostico_2026.json">diagnóstico descritivo</a>.</p><p><b>Podemos defender:</b> a duração reduziu o erro na validação em três sementes, e a direção reapareceu numa janela histórica. <b>Não podemos afirmar que melhorou a generalização para 2026.</b> A validação foi usada repetidamente para escolher e pode ser otimista. Os resultados negativos fazem parte da conclusão, junto com a reprodução e o protocolo completo.</p><p>A duração final pode não estar disponível antes da estreia. A nova receita pressupõe <b>duração anunciada conhecida naquele momento</b>; se faltar, aceita imputação com indicador. Os CSVs não comprovam essa disponibilidade histórica. O teste novo é outro recorte da mesma coleta por popularidade, não uma nova coleta com snapshots datados. Também não demonstramos que orçamento/elenco sejam inúteis ou que log1p isoladamente cause a melhora.</p><p>Encerramos a busca nesta rodada, sem retunar após ver 2026. A prioridade futura é obter snapshots datados e entender a mudança entre anos. Não prometemos MAE 0,4 ou 0,3 sem evidência.</p>
<details><summary>Por que não usar bilheteria ou popularidade para baixar mais?</summary><p>Porque o problema é prever antes da estreia. Bilheteria, votos atuais e popularidade atual incorporam acontecimentos posteriores e poderiam revelar parte da resposta. Um erro artificialmente menor nessa formulação não representa previsão válida. Mudar para previsão após a estreia exigiria outra pergunta e snapshots com datas.</p></details>
<details><summary>Por que não escolher orçamento se a média foi ligeiramente menor?</summary><p>A diferença foi cerca de 0,001 ponto e mudou de sinal entre sementes. Mantivemos duração como representação mais simples dentro da dispersão; não afirmamos que orçamento é pior em expectativa. A tabela mostra ambas as médias, sem esconder o melhor número nominal.</p></details>
<details><summary>Qual é a fala principal?</summary><p>“Menor MAE é melhor. Duração tratada e nova otimização reduziram a validação de 0,5620 para {num(chosen['mean'])}, mas o ganho não apareceu no teste reservado de 2026: 0,7256 original e 0,7265 tratado. Documentamos essa limitação sem continuar ajustando pelo teste. Isso mostra por que precisamos separar seleção e avaliação.”</p></details></section>
<section id="reproduzir"><h2>6. Arquivos, reprodução e verificações</h2><p>Execute a partir de <code>ic/desafio_3/desafio3/</code>. A nova preparação e todos os resultados ficam em <code>melhoria_dados/</code>. O código de treino original permaneceu idêntico, conservando a reprodução da primeira entrega.</p><pre><code>python treino.py --out melhoria_dados/protocolo_final \
  --replay melhoria_dados/protocolo_final/logs/{selected.run_id}/config.json \
  --run-id minha_replica_tratada
python melhorar_dados.py --gather
python verificar_melhoria.py
python relatorio_melhoria.py</code></pre><p>O primeiro comando está quebrado em linhas para leitura: no PowerShell, use uma linha só ou crase de continuação. O comando completo correto aparece na coluna <code>command</code> do CSV. IDs novos preservam logs anteriores. Para executar a preparação e a campanha completa, <code>python melhorar_dados.py</code>; ele retoma somente execuções compatíveis já concluídas.</p><p>Verificações incluem: mediana, escala e vocabulários recalculados só no treino; igualdade da representação base com a original; nenhum ID de teste nos tensors novos; invariância dos atributos a alterar nota, votos, receita e popularidade; partições temporais; taxas e razões de atualização; protocolo obrigatório; reprodução exata de uma execução final. Registros: <a href="validacao_pipeline.json">validação do pipeline</a> e <a href="reproducao.json">reprodução</a>.</p>
<details><summary>Lista de todas as execuções novas ({len(allruns)})</summary>{old.table(logtable,['execução','phase','optimizer','lr','schedule','seed','steps','val_mae','status'])}<p>Cada link abre a configuração correspondente, com hipótese, versões e hashes; <code>curvas.csv</code>, <code>resultado.json</code> e checkpoint ficam na mesma pasta.</p></details>
<p>A entrega original e seu ZIP foram preservados. Este complemento tem painel, slide, apresentação e logs próprios, com a limitação do teste claramente marcada. O commit no repositório do grupo continua pendente; prazo do enunciado: 14/10/2026 às 12h.</p></section>
<footer><h2>Fontes e vínculo com as dicas</h2><p>As regras seguem o <a href="../../../tmdb/dicas_tratamento_dados.md">guia local de tratamento</a>, seções 3–6: zeros por campo, vocabulário do treino, ablação, cobertura e avaliação temporal. Os princípios de ajustar transformações só no treino e não usar o teste para decisões foram conferidos na <a href="https://scikit-learn.org/stable/common_pitfalls.html#data-leakage">documentação de vazamento do scikit-learn</a>. A fórmula de escala segue <a href="https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html">StandardScaler</a>, implementada aqui diretamente com NumPy; o logaritmo é <a href="https://numpy.org/doc/stable/reference/generated/numpy.log1p.html">numpy.log1p</a>. Código e dados locais fornecem os resultados numéricos, não essas referências.</p><p>Para a teoria de MLP, perda, otimizadores, agendas e leitura de sinais, veja o <a href="../guia_desafio3.html">guia inicial com páginas das aulas</a>. Esta extensão explica as novas decisões sem reescrever a história dos experimentos anteriores.</p></footer>
"""
    body=body.replace('<section id="limites">','<section id="limites"><img src="figuras/teste_2026.svg" alt="Teste reservado de 2026: MAE original 0,7256, tratado 0,7265 e mediana 0,8578.">',1)
    (OUT/"guia_tratamento.html").write_text(old.page("D3 — tratamento dos dados: ganho e limites",body),encoding="utf-8")
    presentation(stats,chosen,selected,selection,overall)
    link_previous_pages(stats)
    print(json.dumps(stats,ensure_ascii=False,indent=2))


def presentation(stats,chosen,row,selection,overall):
    num=old.num
    recipe=old.label(chosen["optimizer"],chosen["schedule"])
    stress=pd.read_csv(FINAL/"logs/diagnostico_adam_lr1_s17/curvas.csv").iloc[0]
    baseline=pd.read_csv(FINAL/"logs/baseline_s17/curvas.csv").iloc[0]
    signal=f"Controle LR 1: ρ inicial {num(baseline.rho_global,5)} → {num(stress.rho_global,3)}, com o mesmo gradiente."
    slide=f"""<div class="slide"><p class="eyebrow">GBC073 · D3 · Matheus Dantas e Vanessa Dias</p><h1>Melhor na validação; empate no teste</h1><p>Mesmo conjunto de validação, três sementes e 2.400 passos.</p><div class="grid"><div class="card"><span class="stat">0,5620 → {num(chosen['mean'])}</span>MAE médio da validação · menor é melhor</div><div class="card"><span class="stat">{num(overall['mean'])} ± {num(overall['std'])}</span>Ganho pareado na validação · {num(stats['relative_reduction_pct'],1)}%</div></div><p><b>Tratamento mantido:</b> duração ausente → mediana do treino + indicador; log1p e padronização. Entradas: 43 → 45.</p><p><b>Receita:</b> {recipe}, LR máxima {row.lr:.6g}; MLP 3×32 ReLU, MSE, lote 128. Cinco otimizadores, quatro agendas e três finalistas em três sementes.</p><p><b>Ganho só do otimizador:</b> {num(stats['gain_optimizer_new_baseline']['mean'])} ± {num(stats['gain_optimizer_new_baseline']['std'])} frente ao Adam com duração; abaixo da dispersão. A maior parte do ganho total vem dos atributos.</p><p><b>Diagnóstico:</b> só a duração já trouxe MAE 0,5322; orçamento, créditos e filtro de 50 votos não mostraram ganho consistente. Outra janela histórica melhorou de 0,6160 para 0,5774.</p><p class="callout warning"><b>Novo teste, 395 filmes do primeiro semestre de 2026:</b> MAE 0,7256 original e 0,7265 tratado. O ganho da validação não se confirmou. Teste antigo 2023–2025 preservado; nenhuma retunagem após olhar 2026. A avaliação continua retrospectiva.</p></div>"""
    notes=f"""<nav><a href="guia_tratamento.html">Guia da melhoria</a><a href="slide.pdf">Slide PDF</a><a href="painel.pdf">Painel</a></nav><h2>Roteiro de três minutos</h2><p><b>0:00–0:30.</b> “MAE é distância em pontos da nota: queremos diminuir. O modelo inicial usava gênero, idioma e data. Mantivemos os mesmos 1.274 filmes de validação e o orçamento para investigar atributos.”</p><p><b>0:30–1:05.</b> “Duração zero virou ausência. Usamos mediana do treino, 95 minutos, indicador, logaritmo e padronização. Estatísticas e vocabulários vieram apenas do treino. Orçamento, estúdios, diretores, elenco e filtro de 50 votos também foram testados.”</p><p><b>1:05–1:40.</b> “Com o mesmo AdamW constante, acrescentar duração reduziu o erro de 0,5620 para 0,5322; os outros blocos não mostraram ganho consistente. A duração também ajudou na janela histórica de 2019–2020. Congelamos os atributos e repetimos os cinco otimizadores, quatro agendas e três sementes.”</p><p><b>1:40–2:10.</b> “A receita escolhida foi {recipe}, MAE {num(chosen['mean'])}. Ganho total na validação: {num(overall['mean'])} ± {num(overall['std'])}. O ganho só do otimizador não supera a dispersão: o efeito mais claro é o da informação de duração.”</p><p><b>2:10–2:45.</b> “Os filmes de 2026 estavam fora de todo o trabalho anterior. Após congelar, avaliamos uma única vez o primeiro semestre: nos mesmos 395 filmes, o antigo teve MAE 0,7256 e o novo 0,7265. O ganho não se confirmou nesse teste. Não retunamos depois de olhar essas notas.”</p><p><b>2:45–3:00.</b> “O resultado ensina a diferença entre melhorar a validação e generalizar. Os dados são retrospectivos; precisamos de snapshots e de entender a mudança entre anos. Todos os resultados, inclusive negativos, estão documentados.”</p>"""
    slide=slide.replace('<p><b>Diagnóstico:</b>',f'<p><b>Sinais:</b> {signal} MSE após o passo: {num(stress.val_mse,1)}. Gradiente bruto {num(stress.grad_global,3)} &lt; clipping 5: o corte não atuou.</p><p><b>Diagnóstico dos dados:</b>',1)
    (OUT/"apresentacao_desafio3.html").write_text(old.page("D3 — apresentação da melhoria dos dados",slide+notes),encoding="utf-8")
    fig=plt.figure(figsize=(16,9),facecolor="#f2f5f7")
    fig.text(.045,.945,"GBC073 / DESAFIO 3                         MATHEUS DANTAS E VANESSA DIAS",fontsize=12,color=old.TEAL,weight="bold")
    fig.text(.045,.86,"Melhor na validação; empate no teste",fontsize=31,weight="bold")
    fig.text(.045,.793,f"{recipe}  |  LR máxima {row.lr:.6g}  |  45 entradas, MLP 3 × 32",fontsize=19)
    for x,title,value,sub in [(.045,"MAE NA MESMA VALIDAÇÃO",f"0,5620 → {num(chosen['mean'])}",f"Receita nova: {num(chosen['mean'])} ± {num(chosen['std'])}"),
                               (.51,"GANHO PAREADO / 3 SEMENTES",f"{num(overall['mean'])} ± {num(overall['std'])}",f"{num(stats['relative_reduction_pct'],1)}% menos erro; ± desvio amostral")]:
        fig.add_artist(FancyBboxPatch((x,.54),.435,.2,boxstyle="round,pad=.012",transform=fig.transFigure,facecolor="white",edgecolor="#d9e3e8",zorder=0))
        fig.text(x+.017,.698,title,fontsize=12,color=old.TEAL,weight="bold")
        fig.text(x+.017,.625,value,fontsize=31,color=old.TEAL,weight="bold")
        fig.text(x+.017,.573,sub,fontsize=14)
    fig.text(.045,.463,"TRATAMENTO  |  Ausência explícita + mediana do treino + log1p + padronização",fontsize=17,weight="bold")
    fig.text(.045,.399,f"Só incluir duração já levou a 0,5322. Orçamento e créditos não trouxeram ganho consistente.\n{signal}",fontsize=15,linespacing=1.65)
    fig.text(.045,.345,"Ganho só do otimizador: 0,0087 ± 0,0107 vs. Adam com duração; abaixo da dispersão entre sementes.",fontsize=12,color="#526777")
    fig.text(.045,.298,"5 otimizadores · ≥5 taxas · 4 agendas · 3 finalistas × 3 sementes",fontsize=18,weight="bold")
    fig.text(.045,.247,"Mesmos filmes de validação; lote 128; 800 passos na triagem e 2.400 na confirmação.",fontsize=15)
    fig.text(.045,.164,"NOVO TESTE 2026  |  395 filmes: MAE 0,7256 original → 0,7265 tratado. Ganho não confirmado.",fontsize=16,color=old.ORANGE,weight="bold")
    fig.text(.045,.076,"Primeiro semestre de 2026, sem IDs usados antes; receita congelada e nenhuma retunagem após o teste.\nTeste antigo 2023–2025 preservado. Avaliação retrospectiva; duração deve estar anunciada antes da estreia.",fontsize=12,color="#526777",linespacing=1.6)
    fig.savefig(OUT/"slide.pdf");fig.savefig(OUT/"figuras/slide.png",dpi=130);plt.close(fig)


def link_previous_pages(stats):
    for name in ["guia_desafio3.html","apresentacao_desafio3.html"]:
        p=ROOT/name
        text=p.read_text(encoding="utf-8")
        start="<!-- MELHORIA_DADOS_START -->";end="<!-- MELHORIA_DADOS_END -->"
        if start in text:text=text[:text.index(start)]+text[text.index(end)+len(end):]
        banner=f'{start}<aside class="callout"><b>Atualização após esta versão inicial:</b> duração tratada e novo ajuste reduziram o MAE de validação de 0,5620 para {old.num(stats["new_validation_mae"])}; no novo teste de 2026, ficaram praticamente empatados (0,7256 original; 0,7265 tratado). <a href="melhoria_dados/guia_tratamento.html">Leia o estudo completo</a> · <a href="melhoria_dados/apresentacao_desafio3.html">Apresentação atualizada</a>. Abaixo está a primeira rodada, preservada como histórico.</aside>{end}'
        text=text.replace("<main>","<main>"+banner,1)
        p.write_text(text,encoding="utf-8")


if __name__=="__main__":build()
