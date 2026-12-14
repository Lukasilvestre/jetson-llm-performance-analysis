# 📊 Análise de Performance de LLMs na NVIDIA Jetson Orin Nano

<p align="center">
<img src="results/plots/eval_rate_tps.png" alt="Taxa de geração (tokens/s) por modelo e repetição" width="90%">
</p>

## 📜 Sobre o projeto

Suíte de benchmark automatizada para medir a performance de LLMs pequenos rodando via [Ollama](https://ollama.com/) em uma NVIDIA Jetson Orin Nano. O script varia modelo, modo de energia (`nvpmodel`) e swap, coleta métricas de inferência e de hardware (`tegrastats`) e grava tudo em CSV, junto com gráficos de cada métrica.

## 🎯 Objetivos

- Executar testes de forma sistemática e reprodutível para diferentes modelos e configurações de sistema.
- Medir throughput de geração, latência (TTFT e entre tokens), consumo de energia e uso de CPU/GPU/RAM.
- Quantificar o impacto do modo de energia e do swap.
- Guardar **todas** as execuções (warm-up e cada repetição) além das médias, com o horário de cada uma.

## 🛠️ Stack

- **Hardware:** NVIDIA Jetson Orin Nano
- **Software:** JetPack, Ollama, Python 3
- **Bibliotecas Python:** `requests`, `PyYAML`, `pandas`, `matplotlib` (ver `requirements.txt`)
- As versões exatas usadas nos testes estão na seção [Ambiente de teste](#-ambiente-de-teste).

## 🚀 Como executar

### Pré-requisitos

- Jetson com JetPack instalado e Ollama funcionando como serviço (`systemctl status ollama`).
- Os modelos do `config.yaml` já baixados (`ollama pull <modelo>`).
- Usuário com `sudo`. O script pede a senha **uma vez** no início e a mantém ativa; ele usa `sudo` para `nvpmodel`, `jetson_clocks`, `swapon/swapoff`, `drop_caches` e para reiniciar o serviço do Ollama.

### Passos

```bash
git clone https://github.com/Lukasilvestre/jetson-llm-performance-analysis.git
cd jetson-llm-performance-analysis
pip install -r requirements.txt

# edite config.yaml se quiser mudar modelos, prompt, modos de energia etc.
python3 analise.py
```

Para regenerar apenas os gráficos a partir de um CSV já existente:

```bash
python3 analise.py --plot-only
```

Para usar outro arquivo de configuração: `python3 analise.py --config outro.yaml`.

> Não rode o script com `sudo`: isso faria a pasta `results/` pertencer ao root e causaria `PermissionError` nas execuções seguintes.

## ⚙️ Configuração (`config.yaml`)

| Chave | Padrão | Descrição |
|---|---|---|
| `prompt` | — | Prompt enviado em todas as inferências |
| `models_to_test` | — | Lista de modelos do Ollama |
| `power_modes` | — | Modos do `nvpmodel` (ex.: `"0"`); confira com `sudo nvpmodel -q` |
| `swap_configurations` | — | `"enabled"` e/ou `"disabled"` |
| `output_csv_file` | — | CSV com todas as execuções (ex.: `results/benchmark.csv`) |
| `summary_csv_file` | `<output>_summary.csv` | CSV com média, desvio, IC95%, CV, mín. e máx. |
| `repetitions` | `5` | Medições válidas por configuração |
| `warmup_runs` | `1` | Execuções de aquecimento (gravadas, mas fora das médias) |
| `reload_model_each_repetition` | `false` | Recarrega o modelo do zero a cada repetição (cold start) |
| `cooldown_between_reps_s` | `10` | Pausa entre repetições |
| `cooldown_between_tests_s` | `5` | Pausa entre configurações |
| `inference_timeout_s` | `300` | Timeout de cada inferência |
| `min_free_ram_mb` | `2500` | RAM livre mínima antes de iniciar cada configuração |
| `restart_ollama_each_config` | `true` | Reinicia o Ollama antes de cada configuração |
| `load_retries` | `2` | Novas tentativas se o modelo falhar ao carregar |
| `ollama_options` | `{}` | Opções repassadas ao Ollama (ex.: `num_ctx`, `temperature`, `seed`) |
| `tegrastats_sudo` | `false` | Executa o `tegrastats` com `sudo` |

Exemplo:

```yaml
prompt: "como fazer swap na jetson orin"
models_to_test:
  - granite3.1-moe:1b
  - gemma3:1b
  - llama3.2:1b
swap_configurations: ["enabled"]
power_modes: ["0"]
output_csv_file: "results/benchmark.csv"
ollama_options:
  num_ctx: 2048
  temperature: 0
  seed: 42
```

## 📁 Saídas

- `results/benchmark.csv`: uma linha por execução (`phase` = `warmup` ou `measure`, `repetition`, `timestamp`, `status` e todas as métricas).
- `results/benchmark_summary.csv`: estatísticas por configuração, calculadas só sobre as medições válidas (sem warm-up).
- `results/plots/<métrica>.png`: um gráfico por métrica, com a média, o warm-up, cada repetição e a linha do tempo.

## 🔬 Metodologia

- **Throughput e durações:** vêm do chunk final da API `/api/generate` do Ollama (`eval_count`, `eval_duration`, `prompt_eval_*`, `load_duration`, `total_duration`), em uma única chamada em streaming por repetição.
- **TTFT e fluidez:** medidos no cliente, a partir do timestamp do primeiro chunk com texto e do intervalo entre chunks (média, p95, p99).
- **Hardware:** `tegrastats` a 100 ms durante cada inferência (potência `VDD_IN`, CPU, GPU `GR3D`, RAM, EMC).
- **Energia:** potência média do `tegrastats` × `total_duration`. É uma aproximação, pois a janela do `tegrastats` inclui o tempo de carga do modelo. Joules por token e tokens por watt derivam disso.
- **Controle:** antes de cada configuração o script aplica o modo de energia e o swap (e confere o resultado), descarrega o modelo, reinicia o Ollama, libera caches, compacta a memória e espera RAM livre.
- **Estatística:** média, desvio padrão, IC95% (t de Student), CV, mínimo e máximo por métrica.

## ⚠️ Limitações conhecidas

- Em memória unificada, modelos podem falhar ao alocar buffers CUDA (`cudaMalloc failed: out of memory`) mesmo com RAM "disponível" no sistema. Nesse caso a configuração é registrada como falha e o benchmark segue. Reduzir `num_ctx` costuma ajudar.
- Se `power_samples` for `0`, o `tegrastats` não gravou dados (talvez precise de `tegrastats_sudo: true`). Essas medições ficam fora das médias e dos gráficos de energia.
- Os valores de swap não afetam a GPU diretamente; o swap só alivia a pressão de memória do sistema.

## 📊 Resultados

Preencha com as conclusões após analisar `results/benchmark_summary.csv` e os gráficos em `results/plots/`.

| Modelo | Modo de energia | Swap | Geração (tok/s) | TTFT (s) | Potência (W) |
|---|---|---|---|---|---|
| _a preencher_ | | | | | |

## 📄 Licença

Distribuído sob a licença MIT. Veja o arquivo `LICENSE`.

## 🧪 Ambiente de teste

_Gerado em 2026-12-14 20:23 -03._

| Item | Versão |
|---|---|
| Placa | NVIDIA Jetson Orin NX Engineering Reference Developer Kit |
| JetPack (nvidia-jetpack) | n/d |
| L4T | # R36 (release), REVISION: 4.7, GCID: 42132812, BOARD: generic, EABI: aarch64, DATE: Thu Sep 18 22:54:44 UTC 2025 |
| CUDA | Build cuda_12.6.r12.6/compiler.34714021_0 |
| Ollama | 0.9.6 |
| Sistema | Ubuntu 22.04.5 LTS |
| Kernel | 5.15.148-tegra |
| RAM total | 7,4Gi |
| Swap | /swapfile 16G;/dev/zram0 635M /dev/zram1 635M;/dev/zram2 635M /dev/zram3 635M;/dev/zram4 635M /dev/zram5 635M |
| nvpmodel | NV Power Mode: 15W 0 |
| Python | Python 3.13.5 |

Bibliotecas Python:

```
requests==2.32.3
PyYAML==6.0.2
pandas==2.3.2
matplotlib==3.10.6
```

### Modelos testados

**granite3.1-moe:1b-instruct-q4_K_M**

```
  Model
    architecture        granitemoe    
    parameters          1.3B          
    context length      131072        
    embedding length    1024          
    quantization        Q4_K_M        

  Capabilities
    completion    
    tools         

  System
    Knowledge Cutoff Date: April 2024.    
    You are Granite, developed by IBM.    

  License
    Apache License               
    Version 2.0, January 2004    
    ...                          

```

**gemma3:1b**

```
  Model
    architecture        gemma3     
    parameters          999.89M    
    context length      32768      
    embedding length    1152       
    quantization        Q4_K_M     

  Capabilities
    completion    

  Parameters
    top_k          64                 
    top_p          0.95               
    stop           "<end_of_turn>"    
    temperature    1                  

  License
    Gemma Terms of Use                  
    Last modified: February 21, 2024    
    ...                                 

```

**llama3.2:1b**

```
  Model
    architecture        llama     
    parameters          1.2B      
    context length      131072    
    embedding length    2048      
    quantization        Q8_0      

  Capabilities
    completion    
    tools         

  License
    LLAMA 3.2 COMMUNITY LICENSE AGREEMENT                 
    Llama 3.2 Version Release Date: September 25, 2024    
    ...                                                   

```
