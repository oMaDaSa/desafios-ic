# Exploração adicional de otimizador, taxa e esquema

Este estudo responde à pergunta de se uma combinação poderia superar com mais folga o SGD básico. **Não integra o protocolo obrigatório nem a escolha entre os três finalistas apresentada no guia e no ZIP.** Usa os mesmos tensores, MLP, 128 filmes por lote, 2.400 passos, validação de 1.272 filmes e sementes pareadas. Não consultou os períodos de teste.

## Quatro tentativas, sementes 17, 29 e 43

| Receita | Taxa | MAE médio ± desvio | Diferença média para SGD básico |
| --- | ---: | ---: | ---: |
| SGD básico, sem momento, constante | 0,0316228 | 0,5342 ± 0,0070 | Referência |
| AdamW constante | 0,01 | 0,5343 ± 0,0142 | −0,0001 |
| **AdamW, aquecimento + cosseno** | **0,0316228** | **0,5252 ± 0,0025** | **+0,0090** |
| Muon, aquecimento + cosseno | 0,01 | 0,5254 ± 0,0035 | +0,0088 |
| SGD com momento, constante | 0,0316228 | 0,5360 ± 0,0062 | −0,0018 |

A parte AdamW auxiliar do Muon manteve taxa 0,1, como no protocolo original. As diferenças são pareadas por semente: MAE do SGD básico menos MAE da receita testada. A [lista de cada execução e seus resultados](resumo.json) registra configurações, valores individuais e dispersão.

## Conferência da opção promissora em mais sementes

Repetimos a comparação **SGD básico × AdamW com aquecimento + cosseno, taxa 0,0316228** nas sementes adicionais 53, 67, 79, 97, 101, 127 e 149. Nas **dez sementes juntas**, o SGD teve MAE médio **0,5373 ± 0,0091** e o AdamW **0,5257 ± 0,0020**. A redução pareada média foi **0,0116**, com desvio **0,0085**; o AdamW ficou melhor em **9 de 10** sementes. Considerando só as sete sementes novas, ficou melhor em **6 de 7**, com redução média **0,0126** e desvio pareado **0,0098**. Isso supera a variação pareada no sentido prático pedido pelo professor, mas não é uma prova independente de melhora em filmes futuros.

Também repetimos o **AdamW constante usado anteriormente como controle, taxa 0,0031623**, nas mesmas sete sementes. A comparação direta das dez sementes ficou assim (MAE menor é melhor):

| Receita | MAE médio ± desvio | Sementes em que venceu a outra receita AdamW |
| --- | ---: | ---: |
| AdamW constante do controle anterior | 0,5277 ± 0,0056 | 4 de 10 |
| AdamW exploratório, aquecimento + cosseno | **0,5257 ± 0,0020** | 6 de 10 |

A vantagem pareada média do novo AdamW foi **0,0020**, com desvio das diferenças de **0,0062**. Nas sete sementes adicionais isoladas, também foi **0,0020**, com desvio **0,0070**, e venceu em **4 de 7**. Portanto, ele parece mais estável entre sementes neste conjunto, mas a pequena vantagem de MAE não é convincente frente à dispersão. Na apresentação do desafio, escolhemos entre os três finalistas do protocolo, sem usar esta exploração ou o controle anterior; testar ainda mais sementes desta comparação tem pouco valor para essa decisão.

Essas sete sementes novas testam a estabilidade das receitas. Ainda usam **os mesmos filmes de validação** que orientaram a busca; as sementes novas não transformam essa validação em um novo conjunto de teste. O [resumo com os dez pares](confirmacao_ampliada.json), os `logs/` e os scripts [explorar_receitas.py](../../03_codigo/explorar_receitas.py) e [confirmar_exploracao.py](../../03_codigo/confirmar_exploracao.py) permitem conferir a execução. Nos sete SGD novos, `camadas_replay.csv` traz as medidas por camada repetidas e verificadas contra os sinais globais originais. Os registros foram preservados como busca posterior, separados da linha principal do desafio.
