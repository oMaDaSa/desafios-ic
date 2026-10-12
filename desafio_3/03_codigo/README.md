# Código atual do Desafio 3

Abra primeiro o [guia](../01_estudo/guia_desafio3.html). Ele mostra os trechos centrais junto da explicação.

| Arquivo | Função |
| --- | --- |
| [duracao_completa.py](duracao_completa.py) | Regra atual: exclui filmes sem duração positiva, prepara 44 entradas e registra a avaliação retrospectiva. O arquivo também guarda controles exploratórios que não entram na explicação principal. |
| [treino.py](treino.py) | MLP, otimizadores, esquemas de variação da taxa de aprendizado, cálculo do erro, atualização e logs. Sua função `prepare` é da primeira rodada histórica de 43 entradas; a preparação atual está em `duracao_completa.py`. |
| [protocolo.py](protocolo.py) | Busca das taxas, comparação de quatro esquemas para os dois melhores otimizadores e confirmação de três combinações em três sementes. |
| [reproduzir.py](reproduzir.py) | Reproduz uma linha do índice atual com o snapshot do código e os dados correspondentes. |
| [sgd_referencia.py](sgd_referencia.py) | Busca uma taxa constante e treina a referência básica, SGD sem momento, no mesmo MLP e nos mesmos dados; execução adicional à campanha original. |
| [requirements.txt](requirements.txt) | Bibliotecas para os treinos. |

`melhorar_dados.py` e `avaliar_2026.py` explicam a campanha anterior com substituição da duração. `estudo_orcamento.py` e `analisar_estudo_orcamento.py` pertencem ao estudo isolado de orçamento; nenhum deles define a receita atual. Os logs antigos e seus snapshots continuam preservados.

Na raiz de `ic/desafio_3/`, para reproduzir **sem refazer a busca**:

```powershell
python -m pip install -r 03_codigo/requirements.txt
python 03_codigo/reproduzir.py
```

Isso reproduz AdamW constante, semente 17, 2.400 passos, com os 35.470 filmes de treino válidos e a validação de 1.272. A nova saída fica em `_apoio/reproducoes/`; o JSON de verificação compara métricas e curvas. Para outra execução, copie a coluna `command` de [experimentos.csv](../04_resultados/experimentos.csv). Para refazer a campanha completa a partir dos CSVs brutos, use `python 03_codigo/duracao_completa.py`; isso exige os arquivos de `../tmdb/` com os hashes registrados e leva vários minutos.

A base de comparação do MLP é o **SGD sem momento**, registrado em `sgd_plain_base_s17/s29/s43`. Na busca com taxa constante, semente 17 e 800 passos, os pares taxa → MAE de validação foram **0,001 → 0,7026; 0,00316228 → 0,6947; 0,01 → 0,6617; 0,0316228 → 0,5769; 0,1 → 0,5819**. A taxa escolhida foi **0,0316228** e produziu MAE médio **0,5342** após 2.400 passos nas sementes 17, 29 e 43. O SGD da busca obrigatória usa momento 0,9 e é uma configuração diferente. O [resumo da base](../04_resultados/rodada_duracao_completa/protocolo_final/sgd_plain_resumo.json) registra média, dispersão e hashes.

Os documentos são gerados por `python _apoio/gerar_atual.py`; o ZIP e o índice, por `python _apoio/empacotar.py`. Esses comandos leem os resultados salvos e não iniciam novos treinos.
