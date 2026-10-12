# Desafio 3 — comece por aqui

| Para quê | Abra |
| --- | --- |
| Estudar do começo, com exemplos e resultados atuais | [Guia em HTML](01_estudo/guia_desafio3.html) |
| Apresentar | [Slide e roteiro](02_apresentacao/apresentacao_desafio3.html) · [PDF](02_apresentacao/slide.pdf) |
| Ler ou reproduzir o código | [Mapa do código](03_codigo/README.md) |
| Conferir resultados | [Índice e painel](04_resultados/README.md) |
| Pegar a entrega local | [desafio3.zip](05_entrega/desafio3.zip) |

**Regra atual:** só participam filmes com duração numérica, finita e maior que zero. Não substituímos duração ausente por média ou mediana. Saíram 57 filmes do treino e 2 da validação; restaram 35.470 e 1.272. O modelo atual usa 44 entradas: data, gêneros, idioma e uma para duração.

Na validação de 1.272 filmes, a **base com SGD sem momento** teve MAE médio **0,5342** e a receita recomendada, AdamW constante, **0,5271**, em três sementes. A diferença variou entre sementes e não demonstra vantagem consistente. Muon teve a menor média na confirmação, **0,5245**, mas sua diferença para AdamW ficou abaixo da variação entre sementes; mantivemos a receita mais simples. O MAE da receita recomendada foi **0,5286** nos 2.028 filmes elegíveis de 2023–2025 e **0,7052** nos 385 de 2026. Essas avaliações são **retrospectivas**: ambos os períodos já tinham sido consultados.

O **SGD sem momento e com taxa constante é o ponto de partida didático**. Testamos as taxas **0,001; 0,00316228; 0,01; 0,0316228; 0,1** na semente 17 por 800 passos. **0,0316228** teve o menor MAE de validação nessa busca (**0,5769**); com essa taxa e 2.400 passos nas sementes 17, 29 e 43, a média foi **0,5342**. A [tabela no guia](01_estudo/guia_desafio3.html#taxas-sgd) mostra o MAE e o registro de cada tentativa. A partir dessa base, o guia apresenta as cinco configurações pedidas pelo professor: SGD com momento, Nesterov, Adam, AdamW e Muon. Depois explica a busca de taxas, os esquemas de variação da taxa de aprendizado e a confirmação dos candidatos.

Os 67 treinos da rodada atual, incluindo os oito treinos adicionais do SGD básico, os dados preparados, as curvas e os checkpoints estão em [rodada_duracao_completa](04_resultados/rodada_duracao_completa/). O [índice atual](04_resultados/experimentos.csv) e o ZIP apontam apenas esses treinos; as campanhas antigas permanecem em `rodada_inicial/` e `rodada_tratada/`. O [estudo posterior sobre orçamento corrigido, idiomas e estúdio](04_resultados/estudo_orcamento_2000/analise.html) continua separado e não muda a receita escolhida.

Os CSVs brutos ficam em `../tmdb/` e não foram alterados. `_apoio/` contém geradores, verificações e versões anteriores. O ZIP gera a pasta `desafio3` exigida pelo enunciado. O envio ao repositório do grupo ainda não foi feito; prazo no PDF: **14/10/2026 às 12h**.
