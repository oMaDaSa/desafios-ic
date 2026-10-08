# Resultados e evidências

Comece pelo [painel.pdf](painel.pdf), com os gráficos, ou pelo [experimentos.csv](experimentos.csv), índice único das **126 execuções**. Para entender o significado dos resultados, abra o [guia de estudo](../01_estudo/guia_desafio3.html).

| Pasta | Conteúdo |
| --- | --- |
| [rodada_inicial/](rodada_inicial/) | 51 execuções com 43 atributos; seleção inicial e teste de 2023–2025. |
| [rodada_tratada/](rodada_tratada/) | 75 execuções: tratamentos, controle temporal, novo protocolo e reprodução. |
| [rodada_tratada/variantes/](rodada_tratada/variantes/) | Comparações de atributos: duração, orçamento, estúdios, diretores, elenco, votos e janela temporal. |
| [rodada_tratada/protocolo_final/](rodada_tratada/protocolo_final/) | Busca de otimizadores e agendas com os 45 atributos escolhidos; receita e modelos finais. |

Dentro de cada campanha, `dados/` contém tensores e estatísticas da preparação; `logs/<execução>/`, configuração, curvas, métricas e checkpoint; `figuras/`, gráficos. Os JSONs registram planos, escolhas e avaliações. São evidências do trabalho, não material necessário para a primeira leitura.

**Use a coluna `command` do índice desta pasta para reproduzir.** As colunas `config_path` e `dados_path` têm caminhos relativos à raiz `desafio_3/`. Os CSVs e JSONs internos mantêm seus conteúdos históricos, inclusive comandos da organização anterior. Planos, receitas, dados e pesos não foram reescritos.

O MAE médio da validação caiu de 0,5620 para 0,5293; no teste reservado de 2026, o ganho não se confirmou: 0,7256 original e 0,7265 tratado nos mesmos 395 filmes. O índice reúne também os controles e resultados negativos, sem descartá-los.

