# Resultados e evidências

O [painel](painel.pdf) e seu [roteiro](../02_apresentacao/roteiro_painel.html) mostram a comparação atual. O [índice integral](experimentos.csv) identifica 67 execuções, seus dados, número de entradas, configuração e comando de reprodução.

A baseline do protocolo é **Adam com taxa constante 0,001**, sementes 17, 29 e 43, 2.400 passos e lote 128. MAEs: **0,5231 / 0,5331 / 0,5394**; média **0,5319**. Muon com aquecimento + cosseno teve média **0,5245**, com redução pareada **0,0074 ± 0,0045** ponto. As três reduções foram positivas. O [resumo atual](rodada_duracao_completa/resumo_apresentacao.json) calcula esses números a partir das execuções originais.

Páginas do painel: **1)** MAE × taxa dos cinco otimizadores; **2)** MAE das quatro agendas; **3)** confirmação por semente e média ± desvio; **4)** sinais de Adam baseline e Muon; **5)** uma tentativa descartada de AdamW (`lr_adamw_0p31622777`), com quatro sinais e seu MAE final; **6)** razão de atualização por camada, Muon × AdamW. O teste de estresse com taxa 1 continua nos logs integrais, fora dos gráficos.

Há 41 registros nos treinos de 800 passos e 121 nos de 2.400: passo 1 e a cada 20 passos. Os logs guardam perda do lote, perda de validação, gradiente antes do corte, norma dos parâmetros antes da atualização, razão de atualização e taxa efetiva. Os complementos `camadas_replay.csv` preservam as medidas por camada dos oito controles adicionais que originalmente tinham apenas sinais globais.

| Pasta | Conteúdo |
| --- | --- |
| [rodada_duracao_completa/](rodada_duracao_completa/) | Rodada atual: `controle_43/` com seis execuções de 43 entradas; `protocolo_final/` com 61 de 44 entradas. Mesmos filmes elegíveis com duração positiva. |
| [rodada_inicial/](rodada_inicial/) | Campanha histórica sem duração como entrada. |
| [rodada_tratada/](rodada_tratada/) | Campanha histórica com substituição da duração. |
| [estudo_orcamento_2000/](estudo_orcamento_2000/analise.html) | Estudo exploratório separado da escolha atual. |
| [exploracao_taxas_20261012/](exploracao_taxas_20261012/README.md) | Receitas exploratórias separadas do protocolo atual. |

As avaliações de 2023–2025 (MAE 0,5122, 2.028 filmes) e 2026 (MAE 0,6806, 385 filmes) são retrospectivas em períodos já consultados. A escolha usa a menor média entre os três finalistas; isso não prova superioridade sobre todos eles. O congelamento automático original e seus critérios permanecem registrados em `protocolo_final/receita_congelada.json`.

O ZIP inclui os logs, checkpoints, snapshots e dados correspondentes de todas as 67 execuções. As entradas de 43 e 44 posições ficam separadas em `dados/controle/` e `dados/final/`. Os arquivos originais e CSVs brutos foram preservados.
