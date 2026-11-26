# Evidências

O [painel técnico](painel.pdf) tem quatro páginas com teste, validação, curvas e sinais do treino da entrega. A dupla tem um [roteiro para abrir com o painel](../05_entrega/roteiro_painel.html).

## Ativações na rede de 98 entradas

[Validação por semente](ativacoes/validacao.json) · [Seis treinos novos](ativacoes/experimentos.csv) · [Proveniência](ativacoes/proveniencia.json). A referência ReLU vem dos três treinos do recorte final de 10+ votos.

## Entrega atual · pelo menos 10 votos

[Teste final](final_10_votos/teste.json) · [Escolha pela validação](final_10_votos/selecao.json) · [Sete treinos](final_10_votos/experimentos.csv) · [Auditoria e cobertura](final_10_votos/dados/auditoria.json) · [Proveniência](final_10_votos/proveniencia.json)

Cada ID elegível permanece no seu conjunto original. O filtro é aplicado antes de ajustar as transformações e vale para treino, validação e teste. O [teste pareado por filme](final_10_votos/predicoes_pareadas_d3.csv) usa os IDs exatos do D3 no protocolo cronológico.

As seções seguintes documentam as rodadas anteriores e os experimentos que motivaram o filtro.

## Desafio 3 nos mesmos filmes

[Teste retrospectivo pareado](comparacao_d3/teste_retrospectivo.json) · [Previsões por ID](comparacao_d3/predicoes_pareadas.csv) · [Validação controlada](comparacao_d3/selecao.json) · [Nove treinos](comparacao_d3/experimentos.csv) · [Média de checkpoints](comparacao_d3/media_checkpoints/validacao.json) · [Proveniência](comparacao_d3/proveniencia.json)

O teste compara checkpoints originais, com conjuntos de treinamento diferentes. A validação controlada fixa os mesmos IDs de treino e de validação do D3 e a mesma ordem dos lotes por semente.

## Sensibilidade a poucos votos

[Resumo de validação](poucos_votos/validacao.json) · [Índice das seis execuções](poucos_votos/experimentos.csv) · [Proveniência e plano](poucos_votos/proveniencia.json)

As duas variantes têm checkpoints e curvas em `poucos_votos/logs/`. A referência é a MLP geral da rodada de redução de MAE. A validação preserva as notas originais e todos os filmes.

## Rodada de redução de MAE

| Arquivo | Conteúdo |
| --- | --- |
| [Índice das execuções](rodada_mae/experimentos.csv) | Fase, protocolo, alteração, semente, arquitetura, perda, orçamento, MAE geral, MAE 10+, curva e comando. |
| [Diagnóstico dos dados](rodada_mae/diagnostico_dados.json) | Quantidade de filmes, média, mediana, dispersão e notas extremas por faixa de votos. |
| [Triagem](rodada_mae/triagem.json) · [Confirmação](rodada_mae/selecao.json) | Médias por receita, desvio, ganhos pareados e decisão congelada pela validação. |
| [Teste retrospectivo](rodada_mae/teste_retrospectivo.json) | Resultados gerais e por faixa, com os mesmos filmes, semente 17 e referência da campanha anterior. |
| [Proveniência](rodada_mae/proveniencia.json) | Plano executado, hashes das partições, vocabulários e código. |

Os registros da rodada estão em `rodada_mae/logs/<fase>/<protocolo>/<variante>/s<semente>/`. Cada diretório contém resultados por faixa, curva e checkpoint. Os dados de título têm IDs para confirmar o alinhamento com as partições originais.

## Rodada inicial

| Arquivo | Conteúdo |
| --- | --- |
| [Experimentos](experimentos.csv) | Uma linha por treino, com parâmetros, métricas, tempo, curvas e comando. |
| [Seleção](selecao_validacao.json) | Média, desvio amostral e valores por semente. A decisão usa somente validação. |
| [Teste](teste.json) | Modelo escolhido, métricas por protocolo, erro do preditor constante e diagnóstico por volume de votos. |
| [Auditoria](auditoria.json) · [Proveniência](proveniencia.json) | Cobertura, regras registradas, hashes dos CSVs e do código, versões e plano. |
| [Aleatório](dados/aleatorio/preprocessamento.json) · [Temporal](dados/temporal/preprocessamento.json) | Vocabulários e estatísticas ajustados no treino de cada protocolo, colunas dos tensores e resumo das partições. |

As pastas `dados/aleatorio/` e `dados/temporal/` guardam os IDs, as datas, as notas, os votos e o nome da partição em `particoes.csv`, além dos três arquivos NPZ. Cada execução tem curva, resumo e pesos em `logs/<protocolo>/<receita>/s<semente>/`.

Os pesos das camadas ocultas, da saída e os vieses são armazenados no checkpoint. Para obter a nota, some à saída da rede o valor de `media_treino` registrado junto aos pesos.
