# Desafio 3 — comece por aqui

| Para quê | Abra |
| --- | --- |
| Estudar do começo, com exemplos e resultados atuais | [Guia em HTML](01_estudo/guia_desafio3.html) |
| Apresentar | [Apresentação HTML](02_apresentacao/apresentacao_desafio3.html) · [PDF](02_apresentacao/slide.pdf) |
| Ensaiar (uso da equipe) | [Roteiro separado](02_apresentacao/roteiro_desafio3.html) |
| Ler ou reproduzir o código | [Mapa do código](03_codigo/README.md) |
| Conferir resultados | [Índice e painel](04_resultados/README.md) |
| Pegar a entrega local | [desafio3.zip](05_entrega/desafio3.zip) |

**Regra atual:** só participam filmes com duração numérica, finita e maior que zero. Não substituímos duração ausente por média ou mediana. Saíram 57 filmes do treino e 2 da validação; restaram 35.470 e 1.272. O modelo atual usa 44 entradas: data, gêneros, idioma e uma para duração.

Na validação de 1.272 filmes, a **base com SGD sem momento** teve MAE médio **0,5342**. Entre os três finalistas da comparação de otimizadores, **Muon com aquecimento + cosseno** teve a menor média, **0,5245**, em três sementes. Uma semente favoreceu o SGD, então a vantagem não foi consistente. O checkpoint do Muon da semente 17 teve MAE **0,5122** nos 2.028 filmes elegíveis de 2023–2025 e **0,6806** nos 385 de 2026. Essas avaliações são **retrospectivas**: ambos os períodos já tinham sido consultados.

O **SGD sem momento e com taxa constante é o ponto de partida didático**. Testamos as taxas **0,001; 0,00316228; 0,01; 0,0316228; 0,1** na semente 17 por 800 passos. **0,0316228** teve o menor MAE de validação nessa busca (**0,5769**); com essa taxa e 2.400 passos nas sementes 17, 29 e 43, a média foi **0,5342**. A [tabela no guia](01_estudo/guia_desafio3.html#taxas-sgd) mostra o MAE e o registro de cada tentativa. A partir dessa base, o guia apresenta as cinco configurações pedidas pelo professor: SGD com momento, Nesterov, Adam, AdamW e Muon. Depois explica a busca de taxas, os esquemas de variação da taxa de aprendizado e a confirmação dos candidatos.

Os 67 treinos da rodada atual, incluindo os oito treinos adicionais do SGD básico, os dados preparados, as curvas e os checkpoints estão em [rodada_duracao_completa](04_resultados/rodada_duracao_completa/). O [índice atual](04_resultados/experimentos.csv) e o ZIP apontam apenas esses treinos; as campanhas antigas permanecem em `rodada_inicial/` e `rodada_tratada/`. O [estudo posterior sobre orçamento corrigido, idiomas e estúdio](04_resultados/estudo_orcamento_2000/analise.html) continua separado e não muda a receita escolhida.

**Instrumentação do enunciado:** os sinais foram registrados no passo 1 e a cada 20 passos; são 41 registros por treino curto de 800 passos e 121 por treino de 2.400. As 59 execuções do protocolo principal têm gradiente, norma dos parâmetros e razão de atualização globalmente e por camada. Os oito treinos adicionais de SGD básico tinham apenas sinais globais nos logs originais; a repetição determinística conferiu todos os pontos globais e salvou as medidas por camada em `camadas_replay.csv`, sem alterar os registros originais. A [explicação no guia](01_estudo/guia_desafio3.html#instrumentacao) e o [painel](04_resultados/painel.pdf) mostram os sinais e sua interpretação.

As [explorações adicionais](04_resultados/README.md) ficam no índice técnico, separadas do caminho de estudo e da apresentação. A [escolha entre os três finalistas](04_resultados/rodada_duracao_completa/finalista_muon/resumo.json) está registrada sem alterar os logs anteriores.

Os CSVs brutos ficam em `../tmdb/` e não foram alterados. `_apoio/` contém geradores, verificações e versões anteriores. O ZIP contém seis itens: `treinar_modelo.py`, `base_treino.csv`, `execucoes.csv`, `sinais.csv`, `painel.pdf` e `apresentacao.pdf`. Incluímos o painel e os registros porque o enunciado pede evidências dos sinais do treino; a base preparada permite executar o código sem refazer a coleta e o tratamento. O PDF não fixa nomes para esses arquivos: usamos nomes curtos e descritivos dentro da pasta `desafio3/`, como pede a organização da entrega. O guia e o roteiro de fala permanecem fora do pacote. O envio ao repositório do grupo ainda não foi feito; prazo no PDF: **14/10/2026 às 12h**.
