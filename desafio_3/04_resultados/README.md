# Resultados e evidências

Comece pelo [guia](../01_estudo/guia_desafio3.html#experimentos). O [painel PDF](painel.pdf) mostra os sinais do treino atual. [experimentos.csv](experimentos.csv) é o índice das **67 execuções da rodada atual**, com configuração, dados e comando de reprodução; oito delas formam o controle adicional com SGD sem momento.

Os CSVs `logs/<execução>/curvas.csv` registram os passos 1, 20, 40… até 800 ou 2.400: **41 ou 121 medições**. As 59 execuções do protocolo principal têm perda no lote, perda na validação, gradiente antes do corte, norma dos parâmetros antes da atualização, razão de atualização depois dela e taxa efetiva. Gradiente, parâmetros e razão aparecem globalmente e por camada (`hidden1`, `hidden2`, `hidden3`, `head`). Os oito treinos adicionais de SGD sem momento tinham apenas essas medidas globais; sua repetição determinística, conferida contra cada valor global, gerou `camadas_replay.csv` e `camadas_replay.json` em cada pasta sem alterar o CSV original. O [guia explica os resultados](../01_estudo/guia_desafio3.html#instrumentacao).

| Pasta | Conteúdo |
| --- | --- |
| [rodada_duracao_completa/](rodada_duracao_completa/) | Campanha atual: exclui duração ausente e usa 44 entradas; [escolha entre finalistas](rodada_duracao_completa/finalista_muon/resumo.json) e previsões retrospectivas do Muon em [2023–2025](rodada_duracao_completa/finalista_muon/predicoes_2023_2025_retrospectivo.csv) e [2026](rodada_duracao_completa/finalista_muon/predicoes_2026_retrospectivo.csv). |
| [rodada_inicial/](rodada_inicial/) | Histórico: 51 execuções, sem duração como entrada, primeiro teste de 2023–2025. |
| [rodada_tratada/](rodada_tratada/) | Histórico: 75 execuções, duração substituída pela mediana e indicador de ausência. |
| [estudo_orcamento_2000/](estudo_orcamento_2000/analise.html) | Estudo exploratório de orçamento, idioma e estúdio, 21 treinos; não integra a escolha atual. |
| [exploracao_taxas_20261012/](exploracao_taxas_20261012/README.md) | Quatro combinações extras de otimizador, taxa e esquema; confirmação ampliada de uma delas. Separado do protocolo entregue. |

Nos mesmos **1.272 filmes de validação**, a base com SGD sem momento teve MAE médio **0,5342**. Entre os três finalistas confirmados, Muon com aquecimento + cosseno teve a menor média, **0,5245**. A vantagem pareada média sobre SGD foi **0,0097**, com desvio **0,0151**, e ocorreu em **2 de 3** sementes. A apresentação usa a menor média observada entre os finalistas como critério de escolha; isso não comprova superioridade consistente.

**Rastreabilidade da decisão:** `protocolo_final/receita_congelada.json` preserva a seleção automática original, AdamW com aquecimento + cosseno, feita pela regra de simplicidade em caso de empate heurístico. O [registro da revisão](rodada_duracao_completa/finalista_muon/resumo.json) documenta a escolha posterior do Muon pela menor média dos três finalistas. A receita AdamW constante e sua avaliação anterior permanecem em `rodada_duracao_completa/resumo.json` e `receita_recomendada.json` como controles históricos desta campanha. Não entram na seleção apresentada.

A [referência básica com SGD sem momento](rodada_duracao_completa/protocolo_final/sgd_plain_resumo.json) usou taxa constante. Na escolha da taxa, os pares taxa → MAE de validação após 800 passos foram **0,001 → 0,7026; 0,00316228 → 0,6947; 0,01 → 0,6617; 0,0316228 → 0,5769; 0,1 → 0,5819**. Escolhemos **0,0316228**, que obteve o menor MAE nessa triagem, e treinamos 2.400 passos nas três sementes: **0,5326 / 0,5419 / 0,5282**, média **0,5342**. A diferença média para Muon foi **0,0097** ponto, mas uma semente favoreceu SGD; não há ganho consistente demonstrado.

Nos **2.028 filmes elegíveis de 2023–2025**, o MAE do Muon da semente 17 foi **0,5122**. Nos **385 filmes elegíveis de janeiro–junho de 2026**, foi **0,6806**. São resultados **retrospectivos**, pois ambos os períodos já tinham sido consultados; não equivalem a testes novos independentes.

Os dados e logs de cada campanha antiga permanecem intactos. O índice atual e o ZIP apontam para a rodada sem substituição; resultados antigos não foram reescritos. `dados/` contém tensores e estatísticas; `logs/<execução>/` contém configuração, curvas, métrica, checkpoint e snapshot do código. Os CSVs brutos em `../../tmdb/` também não foram alterados.
