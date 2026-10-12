# Resultados e evidências

Comece pelo [guia](../01_estudo/guia_desafio3.html#experimentos). O [painel PDF](painel.pdf) mostra os sinais do treino atual. [experimentos.csv](experimentos.csv) é o índice das **67 execuções da rodada atual**, com configuração, dados e comando de reprodução; oito delas formam o controle adicional com SGD sem momento.

| Pasta | Conteúdo |
| --- | --- |
| [rodada_duracao_completa/](rodada_duracao_completa/) | Campanha atual: exclui duração ausente e usa 44 entradas; [resumo](rodada_duracao_completa/resumo.json), [recomendação](rodada_duracao_completa/receita_recomendada.json) e previsões de [2023–2025](rodada_duracao_completa/predicoes_2023_2025_retrospectivo.csv) e [2026](rodada_duracao_completa/predicoes_2026_retrospectivo.csv). |
| [rodada_inicial/](rodada_inicial/) | Histórico: 51 execuções, sem duração como entrada, primeiro teste de 2023–2025. |
| [rodada_tratada/](rodada_tratada/) | Histórico: 75 execuções, duração substituída pela mediana e indicador de ausência. |
| [estudo_orcamento_2000/](estudo_orcamento_2000/analise.html) | Estudo exploratório de orçamento, idioma e estúdio, 21 treinos; não integra a escolha atual. |

Nos mesmos **1.272 filmes de validação**, a base com SGD sem momento teve MAE médio **0,5342** e AdamW constante, **0,5271**, em três sementes. A menor média da confirmação foi Muon **0,5245**; a diferença para AdamW constante (**0,0026**) foi menor que o desvio pareado (**0,0076**). Por isso a receita simples foi recomendada. O protocolo automático e sua escolha diferente continuam registrados em `protocolo_final/receita_congelada.json`; a justificativa da recomendação está no resumo.

A [referência básica com SGD sem momento](rodada_duracao_completa/protocolo_final/sgd_plain_resumo.json) usou taxa constante. Na escolha da taxa, os pares taxa → MAE de validação após 800 passos foram **0,001 → 0,7026; 0,00316228 → 0,6947; 0,01 → 0,6617; 0,0316228 → 0,5769; 0,1 → 0,5819**. Escolhemos **0,0316228**, que obteve o menor MAE nessa triagem, e treinamos 2.400 passos nas três sementes: **0,5326 / 0,5419 / 0,5282**, média **0,5342**. A diferença média para AdamW foi **0,0071** ponto, mas uma semente favoreceu SGD; não há ganho consistente demonstrado.

Nos **2.028 filmes elegíveis de 2023–2025**, o MAE foi **0,5286**. Nos **385 filmes elegíveis de janeiro–junho de 2026**, foi **0,7052**. São resultados **retrospectivos**, pois ambos os períodos já tinham sido consultados; não equivalem a testes novos independentes.

Os dados e logs de cada campanha antiga permanecem intactos. O índice atual e o ZIP apontam para a rodada sem substituição; resultados antigos não foram reescritos. `dados/` contém tensores e estatísticas; `logs/<execução>/` contém configuração, curvas, métrica, checkpoint e snapshot do código. Os CSVs brutos em `../../tmdb/` também não foram alterados.
