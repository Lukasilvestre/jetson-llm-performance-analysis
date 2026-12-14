# Análise de Performance de LLMs na NVIDIA Jetson Orin Nano

Suíte de benchmark automatizada para medir LLMs pequenos rodando via [Ollama](https://ollama.com/) em uma Jetson Orin Nano. O script varia modelo, modo de energia (`nvpmodel`) e swap, coleta métricas de inferência e de hardware (`tegrastats`) e salva os dados em CSV, com gráficos de cada métrica.

## Como executar

Pré-requisitos: Jetson com JetPack, Ollama instalado como serviço, modelos do `config.yaml` já baixados (`ollama pull <modelo>`) e usuário com `sudo`.

```bash
git clone https://github.com/Lukasilvestre/jetson-llm-performance-analysis.git
cd jetson-llm-performance-analysis
pip install -r requirements.txt

python3 analise.py              # roda o benchmark e gera os gráficos
python3 analise.py --plot-only  # só regenera os gráficos a partir do CSV
```

O script pede a senha de `sudo` uma vez no início. Não o execute com `sudo`, pois isso deixa a pasta `results/` pertencendo ao root.

## Configuração

Os testes são definidos em `config.yaml`: `prompt`, `models_to_test`, `power_modes`, `swap_configurations` e `output_csv_file`. Parâmetros opcionais (com o valor padrão): `repetitions` (5), `warmup_runs` (1), `reload_model_each_repetition` (false), `inference_timeout_s` (300), `min_free_ram_mb` (2500), `load_retries` (2) e `ollama_options` (por exemplo `num_ctx`, `temperature`, `seed`).

## Saídas

- `results/benchmark.csv`: todas as execuções (warm-up e cada repetição, com horário).
- `results/benchmark_summary.csv`: média, desvio padrão, IC95%, CV, mínimo e máximo por configuração.
- `results/plots/`: um gráfico por métrica.

## Ambiente de teste

- NVIDIA Jetson Orin Nano
- L4T R36.4.7 (JetPack 6.x)
- CUDA 12.6
- Ollama 0.9.6

## Licença

MIT. Veja o arquivo `LICENSE`.
