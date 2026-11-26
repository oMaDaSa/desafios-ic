# Código e reprodução

## Entrega atual · pelo menos 10 votos

[final_10_votos.py](final_10_votos.py) aplica o [plano atual](plano_final_10_votos.json). O preparo conserva a identificação das partições, exclui os filmes com menos de dez votos e só então ajusta medianas, escalas e vocabulários. A comparação com e sem direção e elenco usa três sementes na validação aleatória.

Os comandos abaixo são para a árvore do projeto, em `03_codigo/`. O README do ZIP tem os comandos do pacote de envio, com os dados do protocolo aleatório. A rodada foi executada em Python 3.14.7 e PyTorch 2.14.0+cpu. Cada comando de treino usa uma pasta de saída nova.

```powershell
python -m pip install -r requirements.txt
python final_10_votos.py --execucao aleatorio/muon_sem_pessoas/s17 --saida reproducoes/final10_s17
python final_10_votos.py --saida reproducoes/final10
```

O ZIP contém os dados preparados do protocolo principal. Na árvore do projeto, `python final_10_votos.py --preparar --dados reproducoes/dados_final10` refaz a preparação dos dois protocolos pelos CSVs brutos. Depois passe `--dados reproducoes/dados_final10` ao treinar.

## Ativações

[comparar_ativacoes.py](comparar_ativacoes.py) repete o treino com Leaky ReLU ou tanh e usa os treinos já registrados da ReLU como referência. O [plano](plano_ativacoes.json) fixa a inicialização e o orçamento.

```powershell
python comparar_ativacoes.py --execucao tanh/s17 --saida reproducoes/tanh_s17
```

## Código das rodadas anteriores

| Arquivo | O que abrir |
| --- | --- |
| [preparar_dados.py](preparar_dados.py) | `read_movies` consolida e deduplica, `stratified_split` e `temporal_split` geram os grupos, `build_features` ajusta escala e vocabulários no treino. |
| [treino.py](treino.py) | `MLP` define a arquitetura, `make_optimizers` configura as receitas e `train` calcula MSE, propaga o gradiente e registra MAE e sinais de treino. |
| [experimentar.py](experimentar.py) | `run_one` salva pesos e curvas, `choose` seleciona pela validação e `assess_test` avalia o checkpoint escolhido. |
| [plano.json](plano.json) | Hipóteses, cortes, sementes, orçamento e regra de seleção definidos antes dos treinos. |
| [explorar_mae.py](explorar_mae.py) · [plano_mae.json](plano_mae.json) | Rodada de redução de MAE. Reutiliza as partições, prepara palavras do título original, compara dados e modelos e avalia a escolha congelada. |

Execute na pasta `03_codigo/` com as mesmas dependências.

```powershell
python experimentar.py --preparados ../04_resultados/dados --execucao aleatorio/adam_sem_pessoas/s17 --saida reproducoes/adam_s17
```

Para repetir a rodada inteira com as partições do workspace:

```powershell
python experimentar.py --preparados ../04_resultados/dados --saida reproducoes/campanha
```

Para refazer a preparação e a campanha dos 107 CSVs de `ic/tmdb/`, na árvore do projeto:

```powershell
python experimentar.py --saida reproducoes/campanha_dos_csvs
```

`--fonte` aceita outro diretório de CSVs anuais. Use uma pasta de saída nova em cada execução. O código usa CPU em uma thread e algoritmos determinísticos. O treino e a validação leem seus próprios arquivos NPZ. Depois de gravar `selecao_validacao.json`, a campanha carrega o NPZ de teste de cada protocolo para avaliar a receita escolhida com a semente 17.

## Rodada de redução de MAE

Use os dados preparados no workspace. A preparação de títulos está disponível em `04_resultados/rodada_mae/titulos/`. A campanha de confirmação abre os conjuntos de treino e validação. A fase de teste lê separadamente a seleção gravada.

```powershell
python explorar_mae.py --execucao confirmacao/aleatorio/base/s17 --saida reproducoes/base_s17
python explorar_mae.py --fase validar --saida reproducoes/rodada_mae
python explorar_mae.py --fase teste --saida reproducoes/rodada_mae
```

Cada linha de `04_resultados/rodada_mae/experimentos.csv` tem o comando da execução correspondente. Para reconstruir os indicadores de título pelos CSVs originais na árvore do projeto, use `python explorar_mae.py --fase preparar --titulos reproducoes/titulos`. Na validação ou no teste, passe `--titulos reproducoes/titulos` para usar essa cópia. A função `prepare_titles` confere os hashes dos CSVs e constrói um vocabulário por protocolo. `Dataset.get` conserva os IDs e ativa apenas as alterações da variante. `train` recebe a largura, a profundidade e a função de perda.

## Sensibilidade a poucos votos

[mitigar_poucos_votos.py](mitigar_poucos_votos.py) reaproveita a mesma MLP, as partições aleatórias e o preparo anterior. A comparação usa a referência treinada na rodada de MAE e o [plano de mitigação](plano_poucos_votos.json). A reprodução lê os dados preparados e os resultados da referência no workspace.

```powershell
python mitigar_poucos_votos.py --saida reproducoes/poucos_votos
python mitigar_poucos_votos.py --execucao peso2_10mais/s17 --saida reproducoes/peso2_s17
```

O primeiro comando executa a rodada completa. O segundo reproduz um checkpoint e mede seu erro na validação.

## Comparação com o Desafio 3

O [plano](plano_comparar_d3.json) preserva a ordem dos IDs, as notas e as janelas históricas do D3. [comparar_d3.py](comparar_d3.py) compara os checkpoints cronológicos do trabalho final nos mesmos testes e treina as alternativas nos mesmos 35.470 filmes do D3. O preparo verifica a codificação antiga contra os tensores arquivados. A preparação de novas entradas ajusta escala e vocabulários somente nesses IDs de treino.

```powershell
python comparar_d3.py --execucao d4_sem_pessoas/s17 --saida reproducoes/d4_mesmos_filmes_s17
python comparar_d3.py --saida reproducoes/comparacao_d3
python media_d3.py --saida reproducoes/media_d3
```

Os comandos usam os dados preparados e os checkpoints no workspace. Para reconstruir a preparação a partir dos CSVs, use `python comparar_d3.py --preparar --dados reproducoes/dados_comparacao`. Em seguida, passe `--dados reproducoes/dados_comparacao` a `comparar_d3.py`. A [média de checkpoints](plano_media_d3.json) é uma verificação separada das previsões de três sementes.
