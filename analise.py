import csv
import json
import os
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime

import requests
import yaml

# ============================================================
# CONFIGURACAO E IDENTIFICACAO DOS MODELOS
# ============================================================
OLLAMA_API = "http://localhost:11434/api/generate"
GRANITE_Q4_TAG = "granite3.1-moe:1b-instruct-q4_K_M"

# Compatibilidade com o config.yaml antigo: a tag sem sufixo Q4 aponta
# para o modelo Q8_0. Como este experimento utilizará somente Q4_K_M,
# fazemos a substituicao explicitamente e registramos isso no terminal/CSV.
MODEL_TAG_REMAP = {
    "granite3.1-moe:1b": GRANITE_Q4_TAG,
}


def normalize_model_tag(model):
    new_model = MODEL_TAG_REMAP.get(model, model)
    if new_model != model:
        print(
            "[CONFIG] Tag antiga do Granite detectada: "
            f"{model} -> {new_model} (Q4_K_M)"
        )
    return new_model


def get_ollama_options(config, model):
    """Monta as opcoes efetivamente enviadas em cada requisicao da API."""
    options = {
        "num_ctx": int(config.get("num_ctx", 2048)),
        "temperature": float(config.get("temperature", 0.0)),
        "seed": int(config.get("seed", 42)),
        "num_predict": int(config.get("num_predict", 128)),
    }

    # Opcoes globais opcionais no config.yaml.
    global_options = config.get("ollama_options", {}) or {}
    if not isinstance(global_options, dict):
        raise ValueError("'ollama_options' deve ser um mapeamento YAML.")
    options.update(global_options)

    # Opcoes especificas por modelo. A chave deve ser a tag efetiva do Ollama.
    per_model = config.get("model_ollama_options", {}) or {}
    if not isinstance(per_model, dict):
        raise ValueError("'model_ollama_options' deve ser um mapeamento YAML.")
    model_options = per_model.get(model, {}) or {}
    if not isinstance(model_options, dict):
        raise ValueError(
            f"As opcoes de '{model}' em model_ollama_options devem ser um mapeamento."
        )
    options.update(model_options)

    # Fallback comprovadamente funcional neste equipamento: Granite Q4 na CPU.
    # Os demais modelos continuam com o posicionamento automatico do Ollama,
    # a menos que o usuario configure num_gpu explicitamente.
    if model == GRANITE_Q4_TAG:
        options.setdefault("num_gpu", 0)

    return options


# ============================================================
# UTILITARIOS
# ============================================================
def percentile(data, p):
    if not data:
        return 0.0
    ordered = sorted(data)
    index = int(len(ordered) * (p / 100.0))
    return ordered[min(index, len(ordered) - 1)]


def strip_ansi(text):
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
    text = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", "", text)
    text = re.sub(r"\x1b.", "", text)
    return text.replace("\r", "")


def clean_error_message(text):
    if not text:
        return "Erro nao especificado"
    text = strip_ansi(text)
    spinner_chars = set("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if all(char in spinner_chars or char.isspace() for char in line):
            continue
        lines.append(line)
    return " | ".join(lines)[-3000:]


def drop_caches():
    """Libera page cache/slab antes de cada configuracao, se permitido."""
    try:
        result = subprocess.run(
            ["sudo", "sysctl", "vm.drop_caches=3"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            print("[INFO] Page caches liberados")
        else:
            print("[WARN] Nao foi possivel liberar page caches (sudo/permissao).")
    except Exception as exc:
        print(f"[WARN] Falha ao liberar page caches: {exc}")


def wait_for_memory(target_free_mb=2500, timeout=60):
    """Aguarda MemAvailable; na Orin, CPU/GPU compartilham memoria fisica."""
    print(f"[INFO] Aguardando RAM disponivel >= {target_free_mb} MB...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as file:
                meminfo = file.read()
            match = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo)
            if match:
                available_mb = int(match.group(1)) // 1024
                print(f"[INFO]   RAM disponivel: {available_mb} MB")
                if available_mb >= target_free_mb:
                    return True
        except (OSError, ValueError) as exc:
            print(f"[WARN] Erro lendo /proc/meminfo: {exc}")
        time.sleep(1)
    print("[WARN] Timeout aguardando RAM; continuando mesmo assim.")
    return False


def get_system_metadata():
    metadata = {
        "ollama_version": "unknown",
        "jetpack_release": "unknown",
        "python_version": platform.python_version(),
    }
    try:
        result = subprocess.run(
            ["ollama", "--version"], capture_output=True, text=True,
            timeout=10, check=False
        )
        version_text = (result.stdout or result.stderr).strip()
        if version_text:
            metadata["ollama_version"] = version_text
    except Exception:
        pass

    try:
        with open("/etc/nv_tegra_release", "r", encoding="utf-8") as file:
            metadata["jetpack_release"] = file.readline().strip()
    except OSError:
        pass
    return metadata


# ============================================================
# CONTROLE DE HARDWARE
# ============================================================
def set_power_mode(mode):
    print(f"[INFO] Configurando power mode: {mode}")
    try:
        mode_result = subprocess.run(
            ["sudo", "nvpmodel", "-m", str(mode)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=20, check=False,
        )
        clocks_result = subprocess.run(
            ["sudo", "jetson_clocks"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=30, check=False,
        )
        if mode_result.returncode != 0 or clocks_result.returncode != 0:
            print("[WARN] nvpmodel/jetson_clocks retornou codigo diferente de zero.")
        time.sleep(2)
    except Exception as exc:
        print(f"[WARN] Falha ao configurar modo de energia: {exc}")


def set_swap(enabled):
    print(f"[INFO] Swap: {enabled}")
    command = ["sudo", "swapon", "-a"] if enabled == "enabled" else ["sudo", "swapoff", "-a"]
    try:
        result = subprocess.run(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=20, check=False,
        )
        if result.returncode != 0:
            print("[WARN] Nao foi possivel alterar o estado do swap.")
        time.sleep(1)
    except Exception as exc:
        print(f"[WARN] Falha ao configurar swap: {exc}")


# ============================================================
# OLLAMA: CONTROLE DO MODELO E INFERENCIA VIA UMA UNICA CHAMADA API
# ============================================================
def unload_ollama_model(model):
    """Solicita ao Ollama que descarregue o modelo da memoria."""
    try:
        requests.post(
            OLLAMA_API,
            json={"model": model, "keep_alive": 0},
            timeout=10,
        )
    except requests.RequestException:
        pass
    time.sleep(2)


def ns_to_seconds(value):
    if value is None:
        return None
    try:
        return float(value) / 1_000_000_000.0
    except (TypeError, ValueError):
        return None


def parse_api_final_metrics(final_event):
    """Extrai as metricas oficiais do ultimo evento de /api/generate."""
    total_duration = ns_to_seconds(final_event.get("total_duration"))
    load_duration = ns_to_seconds(final_event.get("load_duration"))
    prompt_duration = ns_to_seconds(final_event.get("prompt_eval_duration"))
    eval_duration = ns_to_seconds(final_event.get("eval_duration"))

    prompt_count = final_event.get("prompt_eval_count")
    eval_count = final_event.get("eval_count")

    try:
        prompt_count = int(prompt_count) if prompt_count is not None else None
    except (TypeError, ValueError):
        prompt_count = None
    try:
        eval_count = int(eval_count) if eval_count is not None else None
    except (TypeError, ValueError):
        eval_count = None

    prompt_rate = (
        prompt_count / prompt_duration
        if prompt_count is not None and prompt_duration and prompt_duration > 0
        else None
    )
    eval_rate = (
        eval_count / eval_duration
        if eval_count is not None and eval_duration and eval_duration > 0
        else None
    )

    return {
        "total_duration_s": total_duration,
        "load_duration_s": load_duration,
        "prompt_eval_count": prompt_count,
        "prompt_eval_duration_s": prompt_duration,
        "prompt_eval_rate_tps": prompt_rate,
        "eval_count": eval_count,
        "eval_duration_s": eval_duration,
        "eval_rate_tps": eval_rate,
    }


def measure_api_stream(model, prompt, options, timeout=300):
    """Executa uma inferencia e mede TTFT/intervalos e metricas no mesmo pedido."""
    request_start = time.perf_counter()
    first_text_time = None
    chunk_times = []
    final_event = None
    response = None
    generated_parts = []

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": options,
    }

    try:
        response = requests.post(
            OLLAMA_API,
            json=payload,
            stream=True,
            timeout=(10, timeout),
        )
        response.raise_for_status()

        for raw_line in response.iter_lines(chunk_size=1):
            if not raw_line:
                continue
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8")
            event = json.loads(raw_line)

            if event.get("error"):
                raise RuntimeError(str(event["error"]))

            text_piece = event.get("response", "") or ""
            if text_piece:
                now = time.perf_counter()
                if first_text_time is None:
                    first_text_time = now
                chunk_times.append(now)
                generated_parts.append(text_piece)

            if event.get("done") is True:
                final_event = event

        if final_event is None:
            raise RuntimeError("A API encerrou o stream sem enviar o evento final (done=true).")

        metrics = parse_api_final_metrics(final_event)
        intervals = [
            chunk_times[index] - chunk_times[index - 1]
            for index in range(1, len(chunk_times))
        ]
        metrics.update({
            "ttft_real": (
                round(first_text_time - request_start, 6)
                if first_text_time is not None else None
            ),
            # Sao fragmentos/eventos do stream, nao uma contagem de tokens.
            "stream_chunks": len(chunk_times),
            "inter_chunk_avg_s": round(statistics.mean(intervals), 6) if intervals else None,
            "inter_chunk_p95_s": round(percentile(intervals, 95), 6) if intervals else None,
            "inter_chunk_p99_s": round(percentile(intervals, 99), 6) if intervals else None,
            "generated_text": "".join(generated_parts),
        })
        return metrics

    except (requests.RequestException, ValueError, RuntimeError) as exc:
        raise RuntimeError(clean_error_message(str(exc)))
    finally:
        if response is not None:
            response.close()


# ============================================================
# TEGRASTATS E PARSERS
# ============================================================
def start_tegrastats(log_file):
    try:
        handle = open(log_file, "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                ["tegrastats", "--interval", "100"],
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            return proc, handle
        except Exception:
            handle.close()
            raise
    except Exception as exc:
        print(f"[WARN] Nao foi possivel iniciar tegrastats: {exc}")
        return None, None


def stop_tegrastats(state):
    proc, handle = state
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
    if handle is not None:
        handle.close()


def parse_power_log(file_path):
    power = []
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as file:
            for line in file:
                match = re.search(r"(VDD_IN|POM_5V_IN)\s+(\d+)", line)
                if match:
                    power.append(int(match.group(2)) / 1000.0)
    except FileNotFoundError:
        pass
    return power


def parse_emc(file_path):
    emc = []
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as file:
            for line in file:
                match = re.search(r"EMC_FREQ\s+(\d+)%", line)
                if match:
                    emc.append(int(match.group(1)))
    except FileNotFoundError:
        pass
    return {
        "emc_avg": round(statistics.mean(emc), 2) if emc else None,
        "emc_std": round(statistics.stdev(emc), 2) if len(emc) > 1 else (0.0 if emc else None),
    }


def parse_cpu_ram_gpu(file_path):
    cpu_loads = []
    ram_used = []
    ram_total = None
    gpu_loads = []
    gpu_freqs = []

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as file:
            for line in file:
                match = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
                if match:
                    ram_used.append(int(match.group(1)))
                    ram_total = int(match.group(2))

                match = re.search(r"CPU \[([^\]]+)\]", line)
                if match:
                    loads = []
                    for entry in match.group(1).split(","):
                        entry = entry.strip()
                        if entry in ("off", "idle"):
                            continue
                        pct_match = re.match(r"(\d+)%", entry)
                        if pct_match:
                            loads.append(int(pct_match.group(1)))
                    if loads:
                        cpu_loads.append(statistics.mean(loads))

                match = re.search(r"GR3D(?:_FREQ)?\s+(\d+)%", line)
                if match:
                    gpu_loads.append(int(match.group(1)))

                match = re.search(r"GR3D(?:_FREQ)?\s+\d+%@\[?(\d+)", line)
                if match:
                    gpu_freqs.append(int(match.group(1)))
    except FileNotFoundError:
        pass

    return {
        "cpu_avg": round(statistics.mean(cpu_loads), 2) if cpu_loads else None,
        "cpu_std": round(statistics.stdev(cpu_loads), 2) if len(cpu_loads) > 1 else (0.0 if cpu_loads else None),
        "ram_used_avg_mb": round(statistics.mean(ram_used), 1) if ram_used else None,
        "ram_used_max_mb": max(ram_used) if ram_used else None,
        "ram_total_mb": ram_total,
        "ram_usage_percent": round(statistics.mean(ram_used) / ram_total * 100, 1) if ram_used and ram_total else None,
        "gpu_avg": round(statistics.mean(gpu_loads), 2) if gpu_loads else None,
        "gpu_std": round(statistics.stdev(gpu_loads), 2) if len(gpu_loads) > 1 else (0.0 if gpu_loads else None),
        "gpu_freq_avg_mhz": round(statistics.mean(gpu_freqs), 1) if gpu_freqs else None,
    }


# ============================================================
# ENERGIA
# ============================================================
def compute_energy_metrics(power_samples, total_time_s, generated_tokens):
    if not power_samples or not total_time_s:
        return {
            "avg_power_w": None,
            "energy_j": None,
            "joules_per_token": None,
            "tokens_per_watt": None,
            "edp": None,
        }

    avg_power = statistics.mean(power_samples)
    energy = avg_power * total_time_s
    return {
        "avg_power_w": round(avg_power, 4),
        "energy_j": round(energy, 4),
        "joules_per_token": round(energy / generated_tokens, 6) if generated_tokens else None,
        "tokens_per_watt": round(generated_tokens / avg_power, 6) if avg_power else None,
        "edp": round(energy * total_time_s, 6),
    }


# ============================================================
# ESTATISTICA E RESUMO
# ============================================================
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
}


def t_critical_95(df):
    if df < 1:
        return None
    if df > 30:
        return 1.96
    usable = [key for key in _T95 if key <= df]
    return _T95[max(usable)]


SUMMARY_METRICS = [
    "eval_rate_tps", "prompt_eval_rate_tps", "ttft_real",
    "inter_chunk_avg_s", "inter_chunk_p95_s", "inter_chunk_p99_s",
    "total_duration_s", "load_duration_s", "eval_count",
    "avg_power_w", "energy_j", "joules_per_token", "tokens_per_watt", "edp",
    "gpu_avg", "gpu_freq_avg_mhz", "cpu_avg", "emc_avg",
    "ram_used_avg_mb", "ram_used_max_mb",
]


def summarize_metric(values):
    if not values:
        return None
    mean_value = statistics.mean(values)
    std_value = statistics.stdev(values) if len(values) > 1 else 0.0
    t_value = t_critical_95(len(values) - 1)
    ci95 = t_value * std_value / (len(values) ** 0.5) if t_value is not None and len(values) > 1 else 0.0
    return {
        "mean": round(mean_value, 6),
        "std": round(std_value, 6),
        "ci95": round(ci95, 6),
        "cv_pct": round(std_value / mean_value * 100, 3) if mean_value else 0.0,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def build_summary_row(model, power_mode, swap, measured_rows):
    successful = [row for row in measured_rows if row.get("status") == "success"]
    result = {
        "model": model,
        "power_mode": power_mode,
        "swap_enabled": swap,
        "n_runs": len(measured_rows),
        "n_success": len(successful),
        "n_failure": len(measured_rows) - len(successful),
    }
    for metric in SUMMARY_METRICS:
        values = []
        for row in successful:
            value = row.get(metric)
            if value is not None and value != "":
                values.append(float(value))
        summary = summarize_metric(values)
        for statistic_name in ("mean", "std", "ci95", "cv_pct", "min", "max"):
            result[f"{metric}_{statistic_name}"] = summary[statistic_name] if summary else ""
    return result


def summary_fieldnames():
    names = ["model", "power_mode", "swap_enabled", "n_runs", "n_success", "n_failure"]
    for metric in SUMMARY_METRICS:
        for statistic_name in ("mean", "std", "ci95", "cv_pct", "min", "max"):
            names.append(f"{metric}_{statistic_name}")
    return names


def write_summary(path, summary_rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fieldnames())
        writer.writeheader()
        writer.writerows(summary_rows)


# ============================================================
# UMA MEDICAO: UMA REQUISICAO API PARA TODAS AS METRICAS
# ============================================================
def run_inference_once(model, prompt, options, config, log_file):
    row = {}
    tegra_state = start_tegrastats(log_file)
    try:
        api_metrics = measure_api_stream(
            model=model,
            prompt=prompt,
            options=options,
            timeout=int(config.get("inference_timeout_s", 300)),
        )
        row.update(api_metrics)
        row["status"] = "success"
        row["error_message"] = ""
    except Exception as exc:
        row["status"] = "failure"
        row["error_message"] = clean_error_message(str(exc))
    finally:
        stop_tegrastats(tegra_state)

    power_samples = parse_power_log(log_file)
    row.update(parse_emc(log_file))
    row.update(parse_cpu_ram_gpu(log_file))

    energy_metrics = compute_energy_metrics(
        power_samples,
        row.get("total_duration_s"),
        row.get("eval_count"),
    )
    row.update(energy_metrics)
    return row


def prepare_memory(model, config):
    unload_ollama_model(model)
    drop_caches()
    wait_for_memory(
        target_free_mb=int(config.get("min_free_ram_mb", 2500)),
        timeout=int(config.get("memory_wait_timeout_s", 60)),
    )


def print_run_metrics(row):
    if row.get("status") != "success":
        print(f"[ {row.get('status', 'failure').upper()} ] {row.get('error_message', '')[:220]}")
        return
    print(
        "[OK] "
        f"eval={row.get('eval_count')} tokens | "
        f"eval_rate={row.get('eval_rate_tps')} tok/s | "
        f"TTFT={row.get('ttft_real')} s | "
        f"tempo={row.get('total_duration_s')} s | "
        f"P={row.get('avg_power_w')} W | "
        f"RAM_max={row.get('ram_used_max_mb')} MB"
    )


def print_repetition_details(rows):
    print("\n[DETALHAMENTO DAS REPETICOES VALIDAS]")
    print("Rep | Status  | Tokens | Eval tok/s | TTFT (s) | Tempo total (s) | Potencia (W) | RAM max (MB)")
    print("-" * 112)
    for index, row in enumerate(rows, 1):
        print(
            f"{index:>3} | "
            f"{str(row.get('status', 'failure')):<7} | "
            f"{str(row.get('eval_count') or '-'):>6} | "
            f"{str(row.get('eval_rate_tps') or '-'):>10} | "
            f"{str(row.get('ttft_real') or '-'):>8} | "
            f"{str(row.get('total_duration_s') or '-'):>15} | "
            f"{str(row.get('avg_power_w') if row.get('avg_power_w') is not None else '-'):>12} | "
            f"{str(row.get('ram_used_max_mb') if row.get('ram_used_max_mb') is not None else '-'):>11}"
        )


# ============================================================
# EXECUCAO PRINCIPAL
# ============================================================
def run_automated_benchmark():
    config_path = "config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    required = ["models_to_test", "power_modes", "swap_configurations", "prompt", "output_csv_file"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Chaves ausentes no config.yaml: " + ", ".join(missing))

    repetitions = int(config.get("repetitions", 5))
    warmup_runs = int(config.get("warmup_runs", 1))
    reload_each = bool(config.get("reload_model_each_repetition", False))
    rep_cooldown = float(config.get("cooldown_between_reps_s", 10))
    cfg_cooldown = float(config.get("cooldown_between_tests_s", 5))
    if repetitions < 1:
        raise ValueError("repetitions deve ser pelo menos 1.")
    if warmup_runs < 0:
        raise ValueError("warmup_runs nao pode ser negativo.")

    # Normaliza a tag antiga do Granite para garantir Q4_K_M no experimento.
    models = [normalize_model_tag(str(model)) for model in config["models_to_test"]]
    test_plan = [
        {"model": model, "power_mode": power_mode, "swap": swap}
        for model in models
        for power_mode in config["power_modes"]
        for swap in config["swap_configurations"]
    ]

    system_metadata = get_system_metadata()
    total_runs = len(test_plan) * (warmup_runs + repetitions)

    print("=" * 72)
    print("BENCHMARK DE LLMs — NVIDIA JETSON ORIN NANO")
    print("=" * 72)
    print(f"Ollama              : {system_metadata['ollama_version']}")
    print(f"Jetson Linux        : {system_metadata['jetpack_release']}")
    print(f"Python              : {system_metadata['python_version']}")
    print(f"Contexto padrao     : {config.get('num_ctx', 2048)} tokens")
    print(f"Temperatura         : {config.get('temperature', 0.0)}")
    print(f"Seed                : {config.get('seed', 42)}")
    print(f"Repeticoes medidas  : {repetitions}")
    print(f"Warm-up             : {warmup_runs}")
    print(f"Recarregar por rep. : {reload_each}")
    print(f"Total de inferencias: {total_runs}")
    print("\nOpcoes efetivas por modelo:")
    for model in models:
        model_options = get_ollama_options(config, model)
        mode = "CPU (num_gpu=0)" if model_options.get("num_gpu") == 0 else "Ollama automatico/GPU"
        print(f"  - {model}: {mode}; {json.dumps(model_options, ensure_ascii=False, sort_keys=True)}")

    for index, test in enumerate(test_plan, 1):
        print(f"  Configuracao {index:02d}: {test}")

    input("\nPressione Enter para iniciar...")

    output_file = config["output_csv_file"]
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    base, extension = os.path.splitext(output_file)
    summary_file = config.get("summary_csv_file", f"{base}_summary{extension or '.csv'}")
    summary_dir = os.path.dirname(summary_file)
    if summary_dir:
        os.makedirs(summary_dir, exist_ok=True)

    fieldnames = [
        "timestamp", "model", "power_mode", "swap_enabled", "phase", "repetition",
        "status", "error_message", "prompt", "ollama_options_json", "requested_execution_mode",
        "ollama_version", "jetpack_release", "python_version",
        "total_duration_s", "load_duration_s",
        "prompt_eval_count", "prompt_eval_duration_s", "prompt_eval_rate_tps",
        "eval_count", "eval_duration_s", "eval_rate_tps",
        "ttft_real", "stream_chunks", "inter_chunk_avg_s", "inter_chunk_p95_s", "inter_chunk_p99_s",
        "avg_power_w", "energy_j", "joules_per_token", "tokens_per_watt", "edp",
        "emc_avg", "emc_std", "cpu_avg", "cpu_std",
        "ram_used_avg_mb", "ram_used_max_mb", "ram_total_mb", "ram_usage_percent",
        "gpu_avg", "gpu_std", "gpu_freq_avg_mhz",
    ]

    summary_rows = []
    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        csvfile.flush()

        for config_index, test in enumerate(test_plan, 1):
            model = test["model"]
            power_mode = test["power_mode"]
            swap = test["swap"]
            options = get_ollama_options(config, model)
            requested_mode = "CPU (num_gpu=0)" if options.get("num_gpu") == 0 else "automatico (Ollama)"

            print("\n" + "=" * 72)
            print(
                f"[CONFIG {config_index:02d}/{len(test_plan)}] "
                f"modelo={model} | power_mode={power_mode} | swap={swap}"
            )
            print(f"[INFO] Opcoes da API: {json.dumps(options, ensure_ascii=False, sort_keys=True)}")
            print(f"[INFO] Execucao solicitada: {requested_mode}")
            print("=" * 72)

            set_power_mode(power_mode)
            set_swap(swap)
            prepare_memory(model, config)

            safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
            measured_rows = []
            all_measure_rows = []

            for run_index in range(warmup_runs + repetitions):
                is_warmup = run_index < warmup_runs
                phase = "warmup" if is_warmup else "measure"
                repetition_index = run_index + 1 if is_warmup else run_index - warmup_runs + 1
                phase_total = warmup_runs if is_warmup else repetitions

                if reload_each and run_index > 0:
                    prepare_memory(model, config)

                print(f"\n[{phase.upper()} {repetition_index}/{phase_total}] {model}")
                log_file = f"/tmp/tegra_{config_index:02d}_{safe_model}_{phase}{repetition_index}.log"
                row = run_inference_once(
                    model=model,
                    prompt=str(config["prompt"]),
                    options=options,
                    config=config,
                    log_file=log_file,
                )
                row.update({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "model": model,
                    "power_mode": power_mode,
                    "swap_enabled": swap,
                    "phase": phase,
                    "repetition": repetition_index,
                    "prompt": str(config["prompt"]),
                    "ollama_options_json": json.dumps(options, ensure_ascii=False, sort_keys=True),
                    "requested_execution_mode": requested_mode,
                    **system_metadata,
                })
                print_run_metrics(row)

                writer.writerow(row)
                csvfile.flush()

                if not is_warmup:
                    measured_rows.append(row)
                    all_measure_rows.append(row)

                # Mantem a regra original: se o primeiro warm-up falhar,
                # nao executa as repeticoes daquela configuracao.
                if (
                    row.get("status") != "success"
                    and run_index == 0
                    and warmup_runs > 0
                ):
                    print("[WARN] Primeiro warm-up falhou; pulando esta configuracao.")
                    break

                time.sleep(rep_cooldown)

            print_repetition_details(all_measure_rows)

            summary = build_summary_row(model, power_mode, swap, measured_rows)
            summary_rows.append(summary)
            write_summary(summary_file, summary_rows)

            if summary["n_success"]:
                print(
                    f"\n[MEDIA FINAL] {summary['n_success']}/{summary['n_runs']} repeticoes validas | "
                    f"eval_rate={summary.get('eval_rate_tps_mean')} "
                    f"+/- {summary.get('eval_rate_tps_std')} tok/s | "
                    f"IC95% +/- {summary.get('eval_rate_tps_ci95')} | "
                    f"CV={summary.get('eval_rate_tps_cv_pct')}%"
                )
            else:
                print("\n[MEDIA FINAL] Nenhuma repeticao valida para esta configuracao.")

            unload_ollama_model(model)
            print(f"[INFO] Aguardando {cfg_cooldown}s antes da proxima configuracao...")
            time.sleep(cfg_cooldown)

    print("\n" + "=" * 72)
    print("BENCHMARK FINALIZADO")
    print(f"CSV detalhado (uma linha por warm-up/repeticao): {output_file}")
    print(f"CSV estatistico (media, desvio, IC95%, min/max): {summary_file}")
    print("As metricas de inferencia, TTFT e energia agora vem da mesma chamada da API.")
    print("=" * 72)


if __name__ == "__main__":
    run_automated_benchmark()
