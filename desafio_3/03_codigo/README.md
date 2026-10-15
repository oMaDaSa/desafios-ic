# Código atual do Desafio 3

Abra primeiro o [guia](../01_estudo/guia_desafio3.html). Ele mostra os trechos centrais junto da explicação.

O ZIP inclui `treino.py` configurável, `experimentos.csv`, logs de todas as 67 execuções, os dois PDFs, as duas bases de tensores e snapshots dos códigos. O código de reprodução escolhe automaticamente a configuração de 43 ou 44 entradas pela linha do índice. Depois de extrair, abra `README.md` para os comandos.

| Arquivo | Função |
| --- | --- |
| [duracao_completa.py](duracao_completa.py) | Regra atual: exclui filmes sem duração positiva, prepara 44 entradas e registra a avaliação retrospectiva. O arquivo também guarda controles exploratórios que não entram na explicação principal. |
| [treino.py](treino.py) | MLP, otimizadores, esquemas de variação da taxa de aprendizado, cálculo do erro, atualização e logs. Sua função `prepare` é da primeira rodada histórica de 43 entradas; a preparação atual está em `duracao_completa.py`. |
| [treinar_modelo.py](treinar_modelo.py) | Script configurável da entrega. Aceita otimizador, esquema de taxa, semente, taxa, passos, lote e intervalo de registro; por padrão roda Muon com aquecimento + cosseno. Salva curvas e resumo em `resultados_treino/`. |
| [protocolo.py](protocolo.py) | Busca das taxas, comparação de quatro esquemas para os dois melhores otimizadores e confirmação de três combinações em três sementes. |
| [reproduzir.py](reproduzir.py) | Reproduz uma linha do índice atual com o snapshot do código e os dados correspondentes. |
| [sgd_referencia.py](sgd_referencia.py) | Busca uma taxa constante e treina um controle exploratório de SGD sem momento, no mesmo MLP e nos mesmos dados; execução adicional à campanha original. |
| [completar_sgd_camadas.py](completar_sgd_camadas.py) | Repete os controles adicionais de SGD, compara cada medição global com o log original e salva as medidas por camada em arquivos complementares. |
| [avaliar_finalista.py](avaliar_finalista.py) | Registra a escolha pelo menor MAE médio entre os três finalistas e calcula a avaliação temporal retrospectiva do Muon, preservando os arquivos anteriores. |
| [explorar_receitas.py](explorar_receitas.py) e [confirmar_exploracao.py](confirmar_exploracao.py) | Estudo adicional separado do protocolo e do ZIP atual. |
| [requirements.txt](requirements.txt) | Bibliotecas para os treinos e para gerar o destaque de sintaxe dos HTMLs. |

`melhorar_dados.py` e `avaliar_2026.py` explicam a campanha anterior com substituição da duração. `estudo_orcamento.py` e `analisar_estudo_orcamento.py` pertencem ao estudo isolado de orçamento; nenhum deles define a receita atual. Os logs antigos e seus snapshots continuam preservados.

Na raiz de `ic/desafio_3/`, para reproduzir **sem refazer a busca**:

```powershell
python -m pip install -r 03_codigo/requirements.txt
python 03_codigo/reproduzir.py
```

Isso reproduz Muon com aquecimento + cosseno, semente 17, 2.400 passos, com os 35.470 filmes de treino válidos e a validação de 1.272. A nova saída fica em `_apoio/reproducoes/`; o JSON de verificação compara métricas e curvas. Para outra execução, copie a coluna `command` de [experimentos.csv](../04_resultados/experimentos.csv). Para refazer a campanha completa a partir dos CSVs brutos, use `python 03_codigo/duracao_completa.py`; isso exige os arquivos de `../tmdb/` com os hashes registrados e leva vários minutos. Esse script preserva a decisão original da campanha; `python 03_codigo/avaliar_finalista.py` refaz a revisão da escolha entre os três finalistas e as avaliações retrospectivas.

A baseline é **Adam, taxa constante 0,001**, conforme `protocolo_final/plano.json`. São três execuções de 2.400 passos: `baseline_s17`, `baseline_s29` e `baseline_s43`. MAE médio **0,5319**; o Muon escolhido teve média **0,5245**, com redução pareada **0,0074 ± 0,0045** ponto. `resumo_resultados.py` calcula a comparação nos registros existentes, sem treinar ou reavaliar testes. Os experimentos adicionais continuam nos logs para rastreabilidade.

Os documentos são gerados por `python _apoio/gerar_atual.py`; o ZIP e o índice, por `python _apoio/empacotar.py`. O gerador usa Pygments para colorir os exemplos de Python no HTML e Playwright/Edge local para exportar o slide PDF. Esses comandos leem os resultados salvos e não iniciam novos treinos.
