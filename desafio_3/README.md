# Desafio 3 — comece por aqui

| Para quê | Abra |
| --- | --- |
| Estudar do começo, com exemplos e resultados atuais | [Guia em HTML](01_estudo/guia_desafio3.html) |
| Apresentar | [Slide e roteiro](02_apresentacao/apresentacao_desafio3.html) · [PDF](02_apresentacao/slide.pdf) |
| Ler ou reproduzir o código | [Mapa do código](03_codigo/README.md) |
| Conferir resultados | [Índice e painel](04_resultados/README.md) |
| Pegar a entrega local | [desafio3.zip](05_entrega/desafio3.zip) |

**Regra atual:** só participam filmes com duração numérica, finita e maior que zero. Não substituímos duração ausente por média ou mediana. Saíram 57 filmes do treino e 2 da validação; restaram 35.470 e 1.272. O modelo atual usa 44 entradas: data, gêneros, idioma e uma para duração.

Nos mesmos 1.272 filmes de validação, AdamW constante teve MAE médio **0,5563 sem duração** e **0,5271 com duração**, em três sementes. A menor média da confirmação foi Muon 0,5245, mas a diferença para AdamW constante ficou abaixo da variação pareada; a receita simples é a recomendada. O MAE atual foi 0,5286 nos 2.028 filmes elegíveis de 2023–2025 e 0,7052 nos 385 de 2026. Essas comparações são **retrospectivas**: ambos os períodos já tinham sido consultados nas rodadas anteriores.

Os 59 treinos da rodada atual, os dados preparados, as curvas e os checkpoints estão em [rodada_duracao_completa](04_resultados/rodada_duracao_completa/). O [índice atual](04_resultados/experimentos.csv) e o ZIP apontam apenas esses treinos; as campanhas antigas permanecem em `rodada_inicial/` e `rodada_tratada/`. O [estudo posterior sobre orçamento corrigido, idiomas e estúdio](04_resultados/estudo_orcamento_2000/analise.html) continua separado e não muda a receita escolhida.

Os CSVs brutos ficam em `../tmdb/` e não foram alterados. `_apoio/` contém geradores, verificações e versões anteriores. O ZIP gera a pasta `desafio3` exigida pelo enunciado. O envio ao repositório do grupo ainda não foi feito; prazo no PDF: **14/10/2026 às 12h**.
