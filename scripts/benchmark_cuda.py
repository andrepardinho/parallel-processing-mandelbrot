#!/usr/bin/env python3
"""Benchmark de Mandelbrot em CUDA. Execute a partir da raiz do projeto."""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from referencias_mandelbrot import (
    carregar_manifesto, comparar_binarios, nome_arquivo_binario,
    obter_referencia, sha256_arquivo,
)


BLOCOS = [(8, 8), (16, 16), (32, 8), (32, 16), (32, 32)]
TEMPOS = ["time_setup_ms", "time_h2d_ms", "time_kernel_ms", "time_d2h_ms",
          "time_total_ms", "time_io_ms"]
CAMPOS_CUDA = [
    "case", "width", "height", "max_iter", "block_x", "block_y", "threads_per_block",
    "grid_x", "grid_y", "total_blocks", "device", "compute_capability", "num_sm",
    "warp_size", "total_memory_bytes", "cuda_driver_api_version", "cuda_toolkit_version",
    "warmup", "output_written", "output_format", "fbc_enabled", *TEMPOS,
]
CAMPOS_FBC = ["block_cycles_min", "block_cycles_max", "fbc"]
CAMPOS_CSV = [
    *CAMPOS_CUDA, *CAMPOS_FBC, "repeticao", "tempo_serial_mediana_s", "speedup",
    "eficiencia_por_sm", "referencia_sha256", "pixels_diferentes", "percentual_diferente",
    "diferenca_maxima", "justificativa",
    "sistema_operacional", "compilador", "flags_compilacao",
]


def ler_bloco(texto):
    try:
        x, y = map(int, texto.lower().split("x"))
        if x > 0 and y > 0:
            return x, y
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use dimensoes positivas, por exemplo 32x8.")


def ler_argumentos():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("cuda/mandelbrot_cuda"))
    parser.add_argument("--references-dir", type=Path, default=Path("referencias"))
    parser.add_argument("--output", type=Path, default=Path("resultados/brutos/cuda.csv"),
                        help="Novo CSV para esta campanha.")
    parser.add_argument("--cases", nargs="+", choices=["padrao", "cavalos"], default=["padrao"])
    parser.add_argument("--resolutions", nargs="+", type=int, default=[4096])
    parser.add_argument("--blocks", nargs="+", type=ler_bloco, default=BLOCOS, metavar="XxY")
    parser.add_argument("--mode", choices=["desempenho", "fbc", "ambos"], default="desempenho")
    parser.add_argument("--fbc-resolutions", nargs="+", type=int,
                        help="Subconjunto de --resolutions para o modo instrumentado.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=3600, help="Segundos por chamada CUDA.")
    parser.add_argument("--compiler", default="", help="Compilador e versao usados para gerar o executavel.")
    parser.add_argument("--build-flags", default="", help="Flags usadas na compilacao, para o CSV.")
    parser.add_argument("--justificativa", default="",
                        help="Causa documentada para aceitar a tolerancia da secao 5.5.")
    parser.add_argument("--dry-run", action="store_true", help="Exibe o plano sem executar ou gravar.")
    args = parser.parse_args()
    if min(args.repeats, args.timeout, *args.resolutions) <= 0:
        parser.error("Resolucoes, repeticoes e timeout devem ser positivos.")
    if args.fbc_resolutions and (args.mode == "desempenho" or
                                 not set(args.fbc_resolutions).issubset(args.resolutions)):
        parser.error("--fbc-resolutions exige modo fbc/ambos e resolucoes presentes em --resolutions.")
    return args


def executar(args, caso, resolucao, bloco, fbc, referencia, pasta=None):
    bx, by = bloco
    comando = [str(args.exe.resolve()), "--case", caso, "--width", str(resolucao),
               "--height", str(resolucao), "--block-x", str(bx), "--block-y", str(by)]
    comando += ["--warmup", "--no-write"] if pasta is None else ["--output-dir", pasta]
    if fbc:
        comando.append("--fbc")
    proc = subprocess.run(comando, capture_output=True, text=True, timeout=args.timeout)
    if proc.returncode:
        raise RuntimeError(f"CUDA retornou {proc.returncode}: {proc.stderr.strip()}")
    dados = json.loads(proc.stdout)
    if not isinstance(dados, dict):
        raise ValueError("A saida CUDA precisa ser um objeto JSON.")
    gx, gy = (resolucao + bx - 1) // bx, (resolucao + by - 1) // by
    esperado = dict(status="success", case=caso, width=resolucao, height=resolucao,
                    max_iter=referencia["max_iter"], block_x=bx, block_y=by,
                    threads_per_block=bx * by, grid_x=gx, grid_y=gy, total_blocks=gx * gy,
                    fbc_enabled=fbc, output_written=pasta is not None, warmup=pasta is None,
                    output_format="int32_row_major")
    for campo, valor in esperado.items():
        if type(dados.get(campo)) is not type(valor) or dados[campo] != valor:
            raise ValueError(f"JSON incompativel: {campo} deveria ser {valor!r}.")
    linha = {campo: dados[campo] for campo in CAMPOS_CUDA}
    for campo in TEMPOS:
        valor = linha[campo]
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            raise ValueError(f"Tempo invalido em {campo}.")
    if linha["time_total_ms"] <= 0 or type(linha["num_sm"]) is not int or linha["num_sm"] <= 0:
        raise ValueError("time_total_ms e num_sm devem ser positivos.")
    if pasta is None and linha["time_io_ms"] != 0:
        raise ValueError("Tempo de escrita inesperado com --no-write.")
    if fbc:
        minimo, maximo, fator = (dados[campo] for campo in CAMPOS_FBC)
        if (type(minimo) is not int or type(maximo) is not int or
                not 0 <= minimo <= maximo or maximo == 0 or type(fator) not in (float, int)
                or not math.isclose(fator, (maximo - minimo) / maximo)):
            raise ValueError("FBC ou extremos de ciclos inconsistentes.")
        linha.update({campo: dados[campo] for campo in CAMPOS_FBC})
    return linha


def validar(args, caso, resolucao, bloco, fbc, referencia):
    with TemporaryDirectory(prefix="mandelbrot-cuda-") as pasta:
        executar(args, caso, resolucao, bloco, fbc, referencia, pasta)
        binario = Path(pasta) / nome_arquivo_binario(caso, resolucao)
        if sha256_arquivo(binario) == referencia["sha256_binario"]:
            return 0, 0.0, 0
        diferentes, percentual, maxima = comparar_binarios(referencia["binario"], binario)
        if diferentes * 10000 > resolucao ** 2 or maxima > 1 or not args.justificativa.strip():
            raise ValueError(f"Validacao: {diferentes} pixels diferentes ({percentual:.8f}%), "
                             f"diferenca maxima {maxima}. Verifique a secao 5.5 do enunciado.")
        return diferentes, percentual, maxima


def main():
    args = ler_argumentos()
    fbc_resolucoes = args.fbc_resolutions or args.resolutions
    plano = []
    for caso, resolucao, bloco in product(dict.fromkeys(args.cases),
                                          dict.fromkeys(args.resolutions), dict.fromkeys(args.blocks)):
        if args.mode in ("desempenho", "ambos"):
            plano.append((caso, resolucao, bloco, False))
        if args.mode in ("fbc", "ambos") and resolucao in fbc_resolucoes:
            plano.append((caso, resolucao, bloco, True))

    print(f"{len(plano)} validacoes e {len(plano) * args.repeats} repeticoes medidas.")
    if args.dry_run:
        for caso, res, (bx, by), fbc in plano:
            print(f"{caso} {res}x{res}, bloco {bx}x{by}, fbc={fbc}, repeticoes={args.repeats}")
        return

    if not args.exe.is_file():
        raise FileNotFoundError(f"Executavel CUDA nao encontrado: {args.exe}")
    if args.output.exists():
        raise FileExistsError(f"CSV ja existe: {args.output}. Escolha um novo --output.")
    manifesto = carregar_manifesto(args.references_dir)
    sistema = platform.platform()
    referencias = {}
    for chave in dict.fromkeys((caso, res) for caso, res, _, _ in plano):
        ref = obter_referencia(args.references_dir, manifesto, *chave)
        serial = ref["tempo_serial_mediana_s"]
        if not math.isfinite(serial) or serial <= 0:
            raise ValueError(f"Mediana serial invalida para {chave}.")
        referencias[chave] = ref

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=CAMPOS_CSV)
        writer.writeheader()
        for caso, res, bloco, fbc in plano:
            print(f"Validando {caso} {res}x{res}, bloco {bloco[0]}x{bloco[1]}, fbc={fbc}", flush=True)
            ref = referencias[caso, res]
            diferentes, percentual, maxima = validar(args, caso, res, bloco, fbc, ref)
            totais = []
            for rep in range(1, args.repeats + 1):
                linha = executar(args, caso, res, bloco, fbc, ref)
                serial = ref["tempo_serial_mediana_s"]
                if not fbc:
                    linha["speedup"] = serial * 1000 / linha["time_total_ms"]
                    linha["eficiencia_por_sm"] = linha["speedup"] / linha["num_sm"]
                linha.update(repeticao=rep, tempo_serial_mediana_s=serial,
                             referencia_sha256=ref["sha256_binario"], pixels_diferentes=diferentes,
                             percentual_diferente=percentual, diferenca_maxima=maxima,
                             justificativa=args.justificativa if diferentes else "",
                             sistema_operacional=sistema, compilador=args.compiler,
                             flags_compilacao=args.build_flags)
                writer.writerow(linha)
                arquivo.flush()
                totais.append(linha["time_total_ms"])
            print(f"Mediana do tempo total: {median(totais):.3f} ms", flush=True)
    print(f"Resultados: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as erro:
        sys.exit(f"Erro: {erro}")
