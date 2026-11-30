#!/usr/bin/env python3
"""Analisa os resultados na RTX 3050. Uso: python3 scripts/analisar_resultados_cuda.py --help."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

from referencias_mandelbrot import carregar_manifesto


CASOS = {"padrao": "Vista completa", "cavalos": "Cavalos-marinhos"}
METODOS = ("Serial", "OpenMP", "MPI", "CUDA")
CORES = {"Serial": "#626b79", "OpenMP": "#28649e", "MPI": "#a75019", "CUDA": "#087968"}
BASE = 4096


def proximos(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def verificar_corretude(r, res, origem):
    diferentes = int(r["pixels_diferentes"])
    percentual = float(r["percentual_diferente"])
    maxima = int(r["diferenca_maxima"])
    motivo = r["justificativa"].strip()
    if (diferentes < 0 or diferentes * 10000 > res * res
            or not proximos(percentual, 100 * diferentes / (res * res))
            or maxima != int(diferentes > 0) or (diferentes and not motivo)):
        raise ValueError(f"Corretude CUDA fora do critério da seção 5.5: {origem}")
    return dict(caso=r["case"], resolucao=res, bloco_x=int(r["block_x"]), bloco_y=int(r["block_y"]),
                fbc_enabled=r["fbc_enabled"], referencia_sha256=r["referencia_sha256"],
                pixels_diferentes=diferentes, percentual_diferente=100 * diferentes / (res * res),
                diferenca_maxima=maxima, justificativa=motivo,
                status="DENTRO_DA_TOLERANCIA" if diferentes else "EXATO")


def carregar(pasta):
    """Agrupa repetições por método, caso, resolução, configuração e instrumentação."""
    refs = carregar_manifesto(pasta / "referencias")
    grupos = defaultdict(dict)
    corretude = {}
    for (caso, res), ref in refs.items():
        tempos = list(map(float, ref["tempos_serial_s"].split(";")))
        if len(tempos) != int(ref["repeticoes"]) or not proximos(median(tempos), float(ref["tempo_serial_mediana_s"])):
            raise ValueError(f"Referência serial inconsistente: {caso} {res}")
        for rep, tempo in enumerate(tempos, 1):
            grupos["Serial", caso, res, "serial", False][rep] = dict(tempo_s=tempo, speedup=1.0)

    arquivos = {"omp_4096.csv": "OpenMP", "mpi_padrao_4096.csv": "MPI",
                "mpi_cavalos_4096.csv": "MPI", "cuda_blocos_4096.csv": "CUDA",
                "cuda_resolucoes.csv": "CUDA"}
    for nome, metodo in arquivos.items():
        with (pasta / "csv" / nome).open(newline="", encoding="utf-8-sig") as arquivo:
            linhas = list(csv.DictReader(arquivo))
        if not linhas:
            raise ValueError(f"{nome} vazio")
        for r in linhas:
            gpu = metodo == "CUDA"
            caso = r["case" if gpu else "caso"]
            res = int(r["width" if gpu else "resolucao"])
            ref = refs[caso, res]
            serial = float(ref["tempo_serial_mediana_s"])
            rep = int(r["repeticao"])
            origem = f"{nome}, repetição {rep}"
            if r["max_iter"] != ref["max_iter"] or (not gpu and int(r["pixels_diferentes"]) != 0):
                raise ValueError(f"Parâmetros ou corretude incompatíveis com a campanha exata: {origem}")
            baseline = float(r["tempo_serial_s" if metodo == "OpenMP" else "tempo_serial_mediana_s"])
            if not proximos(baseline, serial):
                raise ValueError(f"Referência serial divergente: {origem}")
            instrumentado = False
            if gpu:
                if (int(r["height"]) != res or r["referencia_sha256"] != ref["sha256_binario"]
                        or r["output_written"] != "False" or r["fbc_enabled"] not in ("True", "False")):
                    raise ValueError(f"Registro CUDA incompatível: {origem}")
                config = f'{r["block_x"]}×{r["block_y"]}'
                instrumentado = r["fbc_enabled"] == "True"
                chave = (caso, res, config, instrumentado)
                registro = verificar_corretude(r, res, origem)
                if corretude.setdefault(chave, registro) != registro:
                    raise ValueError(f"Validações divergentes na mesma configuração: {origem}")
                tempo = float(r["time_total_ms"]) / 1000
                unidades = int(r["num_sm"])
                dados = {c: float(r[f"time_{c}_ms"]) for c in ("setup", "kernel", "h2d", "d2h", "io")}
                dados = {f"{c}_ms": v for c, v in dados.items()}
                dados["transferencia_pct"] = (dados["h2d_ms"] + dados["d2h_ms"]) / (10 * tempo)
                dados["mpixels_s"] = res * res / (1e6 * tempo)
                if tempo <= 0 or min(dados[c] for c in ("d2h_ms", "h2d_ms", "setup_ms", "io_ms")) < 0 or dados["kernel_ms"] <= 0:
                    raise ValueError(f"Tempos CUDA inválidos: {origem}")
                if not instrumentado:
                    dados["speedup_kernel"] = serial * 1000 / dados["kernel_ms"]
                if instrumentado:
                    dados["fbc"] = float(r["fbc"])
            else:
                if r["returncode"] != "0" or r["correto_exato"] != "SIM":
                    raise ValueError(f"Execução inválida: {origem}")
                omp = metodo == "OpenMP"
                unidades = int(r["threads_utilizadas" if omp else "processos"])
                politica = r["schedule_utilizado" if omp else "estrategia"]
                chunk = r["chunk_utilizado" if omp else "chunk"]
                config = f"{unidades} / {politica} / chunk {chunk}"
                tempo = float(r["tempo_calc_s" if omp else "tempo_paralelo_total_s"])
                dados = dict(fbc=float(r["f_lb"]), trabalhadores=unidades)

            dados["tempo_s"] = tempo
            if not instrumentado:
                dados.update(speedup=serial / tempo, eficiencia_pct=100 * serial / tempo / unidades)
            grupo = grupos[metodo, caso, res, config, instrumentado]
            if rep in grupo or not all(math.isfinite(v) for v in dados.values()):
                raise ValueError(f"Repetição duplicada ou valor não finito: {origem}")
            grupo[rep] = dados
    return grupos, list(corretude.values())


def resumir(grupos):
    resumo = []
    for (metodo, caso, res, config, instrumentado), reps in grupos.items():
        valores = list(reps.values())
        tempos = [v["tempo_s"] for v in valores]
        linha = dict(metodo=metodo, caso=caso, resolucao=res, configuracao=config,
                     instrumentado=instrumentado, repeticoes=len(reps),
                     tempo_min_s=min(tempos), tempo_max_s=max(tempos))
        linha.update({campo: median(v[campo] for v in valores) for campo in valores[0]})
        resumo.append(linha)
    return resumo


def tabela(path, linhas):
    campos = list(dict.fromkeys(c for r in linhas for c in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)


def salvar(fig, pasta, nome):
    fig.savefig(pasta / f"{nome}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def comparacao(grupos, melhores, pasta):
    for campo, titulo, unidade in [("tempo_s", "Tempo sem escrita em disco", "Segundos"),
                                    ("speedup", "Speedup em relação à serial", "Speedup (×)")]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, layout="constrained")
        fig.suptitle(f"{titulo} · 4096 × 4096")
        valores = [r[campo] for r in melhores.values()]
        log = max(valores) >= 10 * min(valores)
        for ax, (caso, nome) in zip(axes, CASOS.items()):
            for x, metodo in enumerate(METODOS):
                r = melhores[caso, metodo]
                if log:
                    ax.hlines(r[campo], x - .3, x + .3, color=CORES[metodo], linewidth=4)
                else:
                    ax.bar(x, r[campo], color=CORES[metodo], width=.62)
                amostras = grupos[metodo, caso, BASE, r["configuracao"], False]
                for i, v in enumerate(amostras.values()):
                    offset = .34 * ((i + .5) / len(amostras) - .5)
                    ax.scatter(x + offset, v[campo], s=14, color="#202328", zorder=3)
            if log:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
                ax.tick_params(axis="y", which="minor", labelleft=False)
            ax.set(title=nome, xticks=range(4), xticklabels=METODOS)
        axes[0].set_ylabel(unidade + (" · escala log" if log else ""))
        fig.supxlabel(("Traços" if log else "Barras") + " representam medianas; pontos representam repetições", fontsize=9)
        salvar(fig, pasta, "comparacao_" + campo)


def curvas_cpu(resumo, pasta):
    for campo, label in [("speedup", "Speedup (×)"), ("eficiencia_pct", "Eficiência (%)"),
                         ("fbc", "FBC por thread / processo")]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
        fig.suptitle(f"{label} · OpenMP e MPI · 4096 × 4096")
        for ax, (caso, nome) in zip(axes, CASOS.items()):
            for metodo in ("OpenMP", "MPI"):
                serie = sorted((r for r in resumo if r["caso"] == caso and r["resolucao"] == BASE
                                and r["metodo"] == metodo), key=lambda r: r["trabalhadores"])
                x = [r["trabalhadores"] for r in serie]
                ax.plot(x, [r[campo] for r in serie], "o-", color=CORES[metodo], label=metodo)
                ax.set_xticks(x)
            ax.set(title=nome, xlabel="Threads OpenMP / processos MPI")
        axes[0].set_ylabel(label)
        axes[0].legend()
        salvar(fig, pasta, "cpu_" + campo)


def serie_blocos(cuda, caso, instrumentado=False):
    return sorted((r for r in cuda if r["resolucao"] == BASE and r["caso"] == caso
                   and r["instrumentado"] == instrumentado),
                  key=lambda r: tuple(map(int, r["configuracao"].split("×"))))


def blocos_cuda(cuda, pasta):
    for campo, label in [("kernel_ms", "Tempo do kernel (ms)"),
                         ("eficiencia_pct", "Eficiência por SM (%)"),
                         ("fbc", "FBC por bloco")]:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for caso, nome in CASOS.items():
            serie = serie_blocos(cuda, caso, campo == "fbc")
            ax.plot([r["configuracao"] for r in serie], [r[campo] for r in serie], "o-", label=nome)
        ax.set(title=f"{label} · CUDA em 4096 × 4096", xlabel="Bloco (X × Y)", ylabel=label)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.legend()
        salvar(fig, pasta, "cuda_blocos_" + campo)


def custo_cuda(grupos, cuda, pasta):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    fig.suptitle("Composição do tempo CUDA · média por bloco em 4096 × 4096")
    fig_s, axes_s = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    fig_s.suptitle("Speedup CUDA em relação à serial · 4096 × 4096")
    for ax, ax_s, (caso, nome) in zip(axes, axes_s, CASOS.items()):
        serie = serie_blocos(cuda, caso)
        x = [r["configuracao"] for r in serie]
        amostras = [grupos["CUDA", caso, BASE, bloco, False].values() for bloco in x]
        base = [0.] * len(x)
        for campo, label in [("setup_ms", "Preparação"), ("kernel_ms", "Kernel"),
                             ("h2d_ms", "H2D"), ("d2h_ms", "D2H")]:
            fase = [mean(v[campo] for v in reps) for reps in amostras]
            if any(fase):
                ax.bar(x, fase, bottom=base, label=label)
            base = [a + b for a, b in zip(base, fase)]
        restante = [mean(v["tempo_s"] * 1000 for v in reps) - soma
                    for reps, soma in zip(amostras, base)]
        if min(restante) < -1e-6:
            raise ValueError("As fases CUDA excedem o total. Confira os intervalos de medição.")
        ax.bar(x, restante, bottom=base, label="Restante do total")
        ax_s.plot(x, [r["speedup"] for r in serie], "o-", label="Serial / total CUDA")
        ax_s.plot(x, [r["speedup_kernel"] for r in serie], "s--", label="Serial / kernel")
        for painel in (ax, ax_s):
            painel.set(title=nome, xlabel="Bloco (X × Y)")
    axes[0].set_ylabel("Tempo médio (ms)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.18), ncol=4, fontsize=9)
    axes_s[0].set_ylabel("Speedup mediano (×)")
    axes_s[0].legend()
    salvar(fig, pasta, "cuda_composicao")
    salvar(fig_s, pasta, "cuda_speedup_total_kernel")


def resolucoes(cuda, bloco, pasta):
    serie = sorted((r for r in cuda if r["caso"] == "padrao" and r["configuracao"] == bloco
                    and not r["instrumentado"]), key=lambda r: r["resolucao"])
    x = [f'{r["resolucao"]}²' for r in serie]
    fig, (ax, trans) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    fig.suptitle(f"Crescimento da imagem · vista completa · bloco {bloco}")
    ax.plot(x, [r["tempo_s"] for r in serie], "o-", label="Total")
    for campo, label in [("kernel_ms", "Kernel"), ("d2h_ms", "Cópia D2H")]:
        ax.plot(x, [r[campo] / 1000 for r in serie], "o-", label=label)
    ax.set(xlabel="Resolução", ylabel="Tempo (s)")
    ax.legend()
    trans.bar(x, [r["transferencia_pct"] for r in serie], color=CORES["CUDA"], width=.55)
    trans.set(xlabel="Resolução", ylabel="Transferências / tempo total (%)")
    salvar(fig, pasta, "resolucoes_cuda")
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    ax.plot(x, [r["mpixels_s"] for r in serie], "o-", color=CORES["CUDA"])
    ax.set(title=f"Vazão da vista completa · bloco {bloco}", xlabel="Resolução",
           ylabel="Milhões de pixels por segundo (tempo total)")
    salvar(fig, pasta, "cuda_vazao_resolucoes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("metricas_rtx3050"))
    parser.add_argument("--output-dir", type=Path, default=Path("resultados/analise_cuda/revisada"))
    args = parser.parse_args()
    grupos, corretude = carregar(args.input_dir)
    resumo = resumir(grupos)
    melhores = {}
    for caso in CASOS:
        for metodo in METODOS:
            candidatas = [r for r in resumo if r["metodo"] == metodo and r["caso"] == caso
                          and r["resolucao"] == BASE and not r["instrumentado"]]
            if not candidatas:
                raise ValueError(f"Faltam medições de {metodo} em {caso} {BASE}².")
            melhores[caso, metodo] = min(candidatas, key=lambda r: r["tempo_s"])
    cuda = [r for r in resumo if r["metodo"] == "CUDA"]
    bloco = melhores["padrao", "CUDA"]["configuracao"]
    if any(r["configuracao"] != bloco for r in cuda if r["resolucao"] > BASE):
        raise ValueError("O bloco das resoluções maiores difere do selecionado em 4096².")

    pasta = args.output_dir
    pasta.mkdir(parents=True, exist_ok=True)
    tabela(pasta / "medianas_por_configuracao.csv", resumo)
    tabela(pasta / "comparacao_4096.csv", list(melhores.values()))
    tabela(pasta / "corretude_cuda.csv", corretude)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y",
                         "grid.alpha": .22, "legend.frameon": False})
    comparacao(grupos, melhores, pasta)
    curvas_cpu(resumo, pasta)
    blocos_cuda(cuda, pasta)
    custo_cuda(grupos, cuda, pasta)
    resolucoes(cuda, bloco, pasta)
    for (caso, metodo), r in melhores.items():
        print(f"{caso:8} {metodo:7} {r['tempo_s']:.4f} s  {r['speedup']:.2f}×  {r['configuracao']}")
    print(f"Gráficos e tabelas de medianas em {pasta}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, ZeroDivisionError) as erro:
        raise SystemExit(f"Erro na análise: {erro}")
