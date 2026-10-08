# Desafio 3 — treino de regressão no TMDB

**Para estudar e apresentar:** [guia completo](../guia_desafio3.html), [apresentação atual](../apresentacao_desafio3.html) e [organização da pasta](../README.md). Os PDFs e o ZIP atuais estão em `../entrega/`. Este README descreve os registros técnicos das duas rodadas; os HTMLs mencionados abaixo são relatos anteriores, preservados.

## Registros da rodada com tratamento dos dados

Entrada atual: [guia de tratamento e resultados](melhoria_dados/guia_tratamento.html), [apresentação de três minutos](melhoria_dados/apresentacao_desafio3.html), [slide único](melhoria_dados/slide.pdf) e [painel de dez páginas](melhoria_dados/painel.pdf).

Na mesma validação e em três sementes, MAE médio **0,5620 → 0,5293** (5,82% menor). A principal contribuição foi incluir duração tratada. No teste reservado de janeiro–junho de 2026, com 395 filmes, os resultados foram praticamente iguais: **0,7256 original; 0,7265 tratado**. O ganho de validação não se confirmou no teste. A seleção foi preservada sem ajustes após essa avaliação.

O código `treino.py` permaneceu idêntico nas 126 execuções: 51 iniciais + 75 novas. Os arquivos atuais são:

- `melhorar_dados.py`: preparação, ablações de atributos, janela histórica e repetição completa do protocolo D3.
- `melhoria_dados/experimentos.csv`: todas as 75 execuções novas, com pasta e comando de reprodução.
- `melhoria_dados/protocolo_final/experimentos.csv` e `logs/`: campanha D3 com atributos escolhidos, incluindo reprodução exata.
- `melhoria_dados/protocolo_final/dados/`: tensores, estatísticas do treino, partições e `filmes_tratados.csv`. Neste CSV, `vote_average_target` é alvo; `id` e `split` são metadados, não entradas.
- `melhoria_dados/variantes/`: sete ablações em três sementes e duas representações na janela histórica.
- `melhoria_dados/protocolo_final/receita_congelada.json`: AdamW, warmup + cosseno, LR máxima 0,01, 45 entradas, MLP 3×32, 2.400 passos, lote 128.
- `melhoria_dados/plano_tratamento.json`: plano anterior às ablações; `plano_teste_2026.json`: adendo posterior à seleção e anterior à avaliação do novo teste.
- `avaliar_2026.py`, `melhoria_dados/teste_2026.json` e `melhoria_dados/predicoes_2026.csv`: avaliação única já realizada, com reexecução bloqueada.
- `verificar_melhoria.py`, `melhoria_dados/validacao_pipeline.json` e `melhoria_dados/reproducao.json`: auditoria e reprodução.
- `relatorio_melhoria.py`: gera os HTMLs, gráficos e PDFs atuais a partir dos resultados salvos, sem treinar nem repetir inferência no teste.

Execute nesta pasta para reproduzir a receita atual:

```powershell
python -m pip install -r requirements.txt
python treino.py --out melhoria_dados/protocolo_final --replay melhoria_dados/protocolo_final/logs/confirm_adamw_warmup_cosine_s17/config.json --run-id minha_replica_tratada
python melhorar_dados.py --gather
python verificar_melhoria.py
python relatorio_melhoria.py
```

Use IDs novos: o treino recusa sobrescrever logs. A réplica já executada reproduziu exatamente as 121 linhas de curvas. Os tensores e checkpoints incluídos permitem replay sem API/token. A auditoria completa e a reconstrução da preparação precisam dos 107 CSVs originais em `../../tmdb/`, que não são duplicados no ZIP. `python melhorar_dados.py` retoma a campanha quando hashes e configurações são compatíveis; preserva os brutos. A verificação de 2026 apenas recalcula métricas das predições salvas, sem nova inferência. Não use os testes de 2023–2025 ou 2026 para retunar.

Os registros da campanha estão distribuídos entre `treino.py` na raiz e resultados em `melhoria_dados/`. O CSV agregado indica o caminho de cada execução; o CSV de `protocolo_final/` reúne somente a campanha D3 final. O pacote da segunda rodada está em `../historico/entrega_desafio3_atualizada.zip`; o ZIP inicial também foi preservado em `../historico/`. O pacote atual está em `../entrega/entrega_desafio3.zip`.

## Primeira rodada preservada

O restante deste README descreve a primeira rodada. Seus arquivos permanecem na raiz desta pasta como histórico. Seu teste, MAE 0,5523 em 2.034 filmes de 2023–2025, não foi reavaliado. Não compare diretamente esse número com o teste de 2026, que contém outros filmes. Ao regenerar os HTMLs antigos com `relatorio.py`, execute depois `relatorio_melhoria.py` para restaurar os avisos de atualização.

Entrada de estudo: [guia_desafio3.html](guia_desafio3.html). Apresentação de 3 minutos: [apresentacao_desafio3.html](apresentacao_desafio3.html).

Entrega obrigatória: `treino.py`, `experimentos.csv`, `logs/`, `painel.pdf` (8 páginas) e `slide.pdf` (1 página). O enunciado original permanece em `../desafio3-gbc073.pdf`.

## Executar

Python 3.14 e PyTorch 2.14 CPU foram usados. Os dados preparados estão incluídos, sem necessidade de API/token.

```powershell
python -m pip install -r requirements.txt
python treino.py --replay logs/confirm_adamw_constant_s17/config.json --run-id minha_replica
python verificar.py
python relatorio.py
```

Cada linha de `experimentos.csv` contém um comando de reprodução. Use IDs novos; o treino recusa sobrescrever logs. O código de treino não foi alterado entre as 51 execuções. `validacao_reproducao.json` registra igualdade exata das curvas da reprodução efetuada.

Para uma campanha nova, separada desta entrega:

```powershell
python treino.py --prepare --out nova_execucao
python protocolo.py --out nova_execucao
python protocolo.py --test --out nova_execucao
```

A preparação precisa dos CSVs em `../../tmdb/` ou `--data-dir CAMINHO`. Não modifica os brutos. O último comando avalia o teste da nova campanha após congelar a receita; não use os resultados do teste para retunar. O teste já executado nesta entrega está em `teste_final.json` e sua reabertura é bloqueada.

## Organização

- `treino.py`: preparação, MLP, otimizadores, agendas e instrumentação.
- `protocolo.py`: campanha, escolha pela validação e teste único.
- `verificar.py`: integridade de partições, controles, normas, agendas e métricas.
- `relatorio.py`: HTMLs, gráficos e PDFs gerados dos resultados salvos.
- `dados/`: tensors, IDs das partições, transformações e auditoria dos 107 CSVs.
- `logs/`: uma pasta por execução e snapshot do código de treino por SHA-256.
- `plano.json`, `selecao_taxas.json`, `candidatos.json`, `receita_congelada.json`: decisões e configurações.
- `teste_final.json`, `predicoes_teste.csv`, `resumo_resultados.json`: avaliação final e resumo.
- `figuras/`: gráficos vetoriais e cópias PNG.

Baseline e confirmação: 2.400 passos, lote 128, sementes 17/29/43. Triagem: 800 passos, mesma semente 17. Escolha: AdamW constante, LR 0,0031622776601683794; AdamW degraus teve menor média, mas a diferença ficou abaixo da dispersão pareada. Explicações, limitações e fontes estão no guia HTML.

Esta pasta é a entrega local `desafio3/`. O diretório atual não está em um repositório Git; o commit/envio ao repositório do grupo exigido até **14/10/2026, 12h**, não foi feito.
