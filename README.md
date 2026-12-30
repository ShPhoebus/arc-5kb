# ARC in 5 KB

By **[Tianyi Li](https://shphoebus.github.io/)** · [How to cite](#citation) · [中文说明](#中文说明)

**422 lines of Python · 4,978 bytes compressed · 140 selected ARC-GEN task families**

[Readable code](readable.py) · [Compact source](solver.py) · [ZIP app](solver.pyz) · [Scores by task](scores.csv)

Can one small program pick the right transformation from a single grid? In this experiment the solver sees **only the input grid**. It gets no task ID, examples, filenames or generator state. GPT-6.3 Astra helped write and test the rules. At inference time the program uses Python and NumPy, with no model calls.

![A real input and the program's output for ARC-GEN task 007bbfb7](example.svg)

*Task `007bbfb7` · Each red cell becomes a copy of the original grid. Each black cell becomes an empty block. After selecting this rule, the solver draws the output with `kron(e, a)`, where `e` marks the nonzero cells.*

## Results

We inspected the generators and examples during development and **selected 140 families** with compact rules that could usually be distinguished by input features such as size, color counts and position. We fixed this selection and the solver before running the reported evaluation. Each family contributed 5,000 draws. A correct prediction must match the entire grid, including its shape.

| ARC-GEN family source | Perfect families | Exact matches / draws | Accuracy |
| --- | ---: | ---: | ---: |
| ARC-AGI-1 | 87 / 103 | 514,948 / 515,000 | 99.990% |
| ARC-AGI-2 additions | 32 / 37 | 184,989 / 185,000 | 99.994% |
| **Selected families** | **119 / 140** | **699,937 / 700,000** | **99.991%** |

Of the other 21 families, 11 missed just one draw each. The lowest family score was 4,984/5,000 (99.68%). We counted three generator exceptions as misses. Draws can repeat. Counting each distinct input once per family gives 528,235/528,290 (99.9896%).

**Scope.** These numbers measure new draws from known families. The rules are encoded in the program. Unfamiliar tasks may require new rules, and a single grid can be ambiguous. This is a custom ARC-GEN experiment, not an official ARC-AGI score.

## Try it

Clone the repository or extract the source archive, then run these commands from the project directory. The recorded run used CPython 3.13.5 and NumPy 2.3.3.

```sh
python -m pip install -r requirements.txt
python -c "from solver import solve; print(solve([[2,2,0],[0,0,2],[0,2,0]]))"
python audit.py
```

This reproduces the 9 × 9 grid above. To run the ZIP app directly, start `python solver.pyz` and enter one JSON grid per line, e.g. `[[2,2,0],[0,0,2],[0,2,0]]`.

- [readable.py](readable.py) has 422 nonblank, non-comment lines. It has the same Python syntax tree as [solver.py](solver.py).
- [solver.pyz](solver.pyz) contains only `__main__.py`, identical to the 12,837-byte compact source. The 4,978-byte size includes the ZIP container. It excludes the Python interpreter, NumPy and all evaluation files.
- [audit.py](audit.py) verifies the two versions, bundled generator files and recorded totals, then checks two sample predictions per family.

## Reproduce the evaluation

```sh
python evaluate.py --out rerun
```

Compare the generated `rerun/scores.csv` and `rerun/summary.json` with [scores.csv](scores.csv) and [summary.json](summary.json). The test also writes examples and a record of misses locally. For a smaller run with a different seed, use `python evaluate.py --seed 314159 --n 100 --workers 2 --out sample`.

The [manifest](frozen.json) and [seed](seed.txt) fix the generator IDs, program hashes and sampling setup. In the CSV, `distinct` counts unique valid inputs within each family. The `fresh` columns further exclude that family's public fixtures and a separately seeded reference set of up to 2,575 development draws. This filter checks input overlap within a family. It does not hold out entire rules.

## Citation

If you use the solver or report these results, please cite the software. The [evaluated revision](https://github.com/ShPhoebus/arc-5kb/tree/ea81d3ac33070881cb7cbb58ffe30d1c99b5165b) contains the code and data for the 700,000 draws.

```bibtex
@software{li2026arc5kb,
  author = {Li, Tianyi},
  title  = {{ARC} in 5 {KB}},
  year   = {2026},
  url    = {https://github.com/ShPhoebus/arc-5kb},
  note   = {Software, commit ea81d3a}
}
```

[Author's homepage](https://shphoebus.github.io/) · [Citation metadata](CITATION.cff)

## 中文说明

作者 [Tianyi Li](https://shphoebus.github.io/) · [引用本项目（BibTeX）](#citation)

这个实验的起点是翁家翌的 [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)。如果只给程序一张方格图，拿掉题号和例题，几 KB 的代码能装下多少种解法？

我用 GPT-6.3 Astra 辅助编写和调试了这个程序。运行时只用 Python 和 NumPy。它先看图有多大、有哪些颜色、方块在哪儿，再从写好的规则里选一条，完成下落、镜像、复制、裁剪或着色。

[可读版](readable.py)去掉空行和注释是 **422 行**。[紧凑版源码](solver.py)有 12,837 字节，[压缩后的可执行文件](solver.pyz)有 **4,978 字节**，不含 Python、NumPy 和评测工具。

开发时预选了 **140 类 ARC-GEN 题型**，每类随机出 5,000 次，尺寸和每一格都对才计分。70 万次里答对了 **699,937 次（99.991%）**。119 类全对，11 类只差一次，最低的一类也有 99.68%。这里测的是已知题型的新样本，无法据此判断程序在陌生题型上的表现。这组数字不用于 ARC-AGI 官方排名。

安装依赖后，运行 `python audit.py` 可以快速检查程序和记录。运行 `python evaluate.py --out rerun` 可复现整套测试。上面的命令可以直接复制。

## Credits

The experiment was inspired by Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). Evaluation uses Michael D. Moffitt's [ARC-GEN](https://github.com/google/ARC-GEN/tree/a15cbdb44c776610aeeb9f487a06af875d3d0878). [generators.zip](generators.zip) contains 140 unmodified task modules, shared helpers, the source manifest, a package marker and the upstream license. These files are used only by the evaluator. The bundled ARC-GEN material is covered by the [Apache License 2.0](LICENSE-ARC-GEN.txt).
