# Código do Desafio 3

| Arquivo | O que faz |
| --- | --- |
| [treino.py](treino.py) | Preparação inicial, MLP, otimizadores, agendas, treino e registro dos sinais. |
| [melhorar_dados.py](melhorar_dados.py) | Tratamentos de duração, orçamento e créditos; comparação das representações. |
| [protocolo.py](protocolo.py) | Baseline, varredura de taxas, comparação de agendas e confirmação. |
| [avaliar_2026.py](avaliar_2026.py) | Avaliação das receitas congeladas no período reservado de 2026. |
| [reproduzir.py](reproduzir.py) | Reproduz uma execução salva usando seu código original e dados verificados. |
| [requirements.txt](requirements.txt) | Versões das dependências dos experimentos. |

A explicação dos conceitos, decisões e trechos de código está no [guia de estudo](../01_estudo/guia_desafio3.html). Os arquivos acima são a implementação completa para ler e explorar. Os geradores de documentos e verificadores ficam em `_apoio/`.

## Reproduzir o resultado escolhido

Abra um terminal em `ic/desafio_3/`:

```powershell
python -m pip install -r 03_codigo/requirements.txt
python 03_codigo/reproduzir.py
```

O segundo comando reproduz AdamW com warmup + cosseno, semente 17, duração tratada e 2.400 passos. A nova execução fica em `_apoio/reproducoes/<data>/`; `verificacao.json` compara suas curvas e métricas com o registro original. Nenhum resultado original é sobrescrito e o teste não é reavaliado.

Para qualquer outra execução, copie a coluna `command` do [índice completo](../04_resultados/experimentos.csv). Os comandos são relativos à raiz `desafio_3/`. A coluna `execucao` diferencia IDs repetidos entre rodadas. `--out caminho_novo` permite escolher a pasta da réplica.

## Código de trabalho e código que gerou os números

A organização mudou os caminhos de entrada/saída de `treino.py` e `melhorar_dados.py`. O cálculo do modelo, transformações, otimizadores e laço numérico foi preservado. Os snapshots em `04_resultados/**/logs/codigo/` conservam exatamente a versão que gerou cada resultado; o reprodutor verifica seu SHA-256 antes de executar. As cópias completas anteriores também estão em [_apoio/historico/codigo_original/](../_apoio/historico/codigo_original/).

Planos e receitas das campanhas concluídas são congelados. Seus scripts recusam retomar uma campanha com código diferente ou repetir um teste já realizado. Para conferir uma linha, use `reproduzir.py`; a tarefa de organização não reabre a busca nem altera os experimentos.

Para uma execução avulsa nova, `treino.py --help` mostra otimizador, taxa, agenda, semente e saída configuráveis. A pasta passada em `--out` precisa ter uma subpasta `dados/` preparada; `--prepare --out <pasta_nova>` prepara a representação inicial de 43 entradas a partir de `ic/tmdb/`, e não a versão tratada de 45.

## Ferramentas auxiliares

Na raiz `desafio_3/`:

```powershell
python _apoio/verificar.py
python _apoio/verificar_melhoria.py
python _apoio/gerar_materiais.py --pdf
python _apoio/empacotar.py
```

Os verificadores conferem registros e preparação; o segundo precisa dos CSVs brutos em `ic/tmdb/`. O gerador atualiza HTMLs e slide sem treinar modelos. A exportação do PDF usa Playwright e Edge, disponíveis neste workspace em `ic/.tools/`; não são dependências do treino. O empacotador atualiza o índice e o único ZIP atual.

