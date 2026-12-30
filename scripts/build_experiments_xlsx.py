#!/usr/bin/env python3
"""把 ddst-dag-distill 中全部 DAG 有效性实验的原始结果汇总为一个 Excel 工作簿。

每个实验一个工作表：表头块说明实验内容与详细配置，下面是逐数据集原始数据
（正确数 / 总数 / 准确率），随后是平均汇总与验证回退（不通过率）统计。
附加工作表：说明（目录）、条件与配置、E6b 通过率、验证阶段统计、全部实验总表。

数据来源（唯一权威）：code/ddst-dag-distill/workspace/dag_val_table/<dir>/<student>/<DS>.json
生成后会与 paper/data/results/*.csv 逐格比对（见 --check-only 或运行时输出）。

用法:
  python3 scripts/build_experiments_xlsx.py [--out ../../实验数据汇总.xlsx] [--no-check]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

SCRIPT = Path(__file__).resolve()
DISTILL = SCRIPT.parents[1]           # code/ddst-dag-distill
ROOT = DISTILL.parent                 # code/
PAPER = ROOT.parent / "paper"         # cgmd/paper/
RESULTS = PAPER / "data" / "results"  # 论文侧实验结果表（csv/txt/图）
WS_ROOT = DISTILL / "workspace" / "dag_val_table"

DS7 = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
DS3 = ["SQA", "ARC", "GSM8K"]
STUDENTS = ["gemma-7b-it", "mistral-7b"]

# ---------------------------------------------------------------- 样式
C_TITLE_BG = "1F4E79"
C_SECTION_BG = "D9E2F3"
C_HEADER_BG = "4472C4"
C_LABEL_BG = "EDF2F9"
C_NOTE_BG = "FFF2CC"
C_BORDER = "BFBFBF"

THIN = Side(style="thin", color=C_BORDER)
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

F_TITLE = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
F_SECTION = Font(name="Calibri", size=11, bold=True, color="1F3864")
F_CONFIG_LABEL = Font(name="Calibri", size=10, bold=True, color="1F3864")
F_CONFIG_VAL = Font(name="Calibri", size=10, color="000000")
F_HEADER = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
F_BODY = Font(name="Calibri", size=10, color="000000")
F_NOTE = Font(name="Calibri", size=9, italic=True, color="7F6000")
F_LINK = Font(name="Calibri", size=10, color="0563C1", underline="single")

AL_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
AL_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
AL_LEFT_TOP = Alignment(horizontal="left", vertical="top", wrap_text=True)
AL_RIGHT = Alignment(horizontal="right", vertical="center")
AL_CELL_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=False)
AL_CELL_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=False)


# ---------------------------------------------------------------- 条件元数据
# key: (11行表行标签, 6行教师表行标签, 生成DAG的模型, DAG生成方式, 是否验证(填写尺子), 提供给学生的图, 备注)
CONDITION_META = OrderedDict([
    ("zero_shot", ("zero_shot", "zero_shot", "无", "无", "无", "只给问题（不注入图）",
                   "所有实验共有的基线条件")),
    ("dag_q_llama", ("llama-q", "—", "Llama-3.1-8B-Instruct", "只给问题（3-shot 单次）",
                     "否", "该生成器单次采样的未验证图", "仅 11 行完整版（E5/E6）；dag_generation_q.md")),
    ("dag_q_mistral", ("mistral-q", "—", "Mistral-7B-Instruct-v0.3", "只给问题（3-shot 单次）",
                       "否", "该生成器单次采样的未验证图", "仅 11 行完整版（E5/E6）；dag_generation_q.md")),
    ("dag_q_qwen", ("qwen-q", "—", "Qwen3.5-4B", "只给问题（3-shot 单次）",
                    "否", "该生成器单次采样的未验证图", "仅 11 行完整版（E5/E6）；dag_generation_q.md")),
    ("dag_gen", ("llama-qc", "dag_gen", "Llama-3.1-8B-Instruct", "题目+教师前向推理（3-shot 单次）",
                 "否", "该生成器单次采样的未验证图", "E1–E4 的 dag_gen 即 llama 这一路；E5/E6 称 llama-qc")),
    ("dag_gen_mistral", ("mistral-qc", "—", "Mistral-7B-Instruct-v0.3", "题目+教师前向推理（3-shot 单次）",
                         "否", "该生成器单次采样的未验证图", "E3/E4 起新增")),
    ("dag_gen_qwen", ("qwen-qc", "—", "Qwen3.5-4B", "题目+教师前向推理（3-shot 单次）",
                      "否", "该生成器单次采样的未验证图", "E3/E4 起新增")),
    ("dag_llama", ("llama-qca", "dag_llama", "Llama-3.1-8B-Instruct", "题目+教师前向推理（多候选）",
                   "是", "第一个通过验证的候选图", "依赖验证器的 4 行之一")),
    ("dag_qwen", ("qwen-qca", "dag_qwen", "Qwen3.5-4B", "题目+教师前向推理（多候选）",
                  "是", "第一个通过验证的候选图", "依赖验证器的 4 行之一")),
    ("dag_mistral", ("mistral-qca", "dag_mistral", "Mistral-7B-Instruct-v0.3", "题目+教师前向推理（多候选）",
                     "是", "第一个通过验证的候选图", "依赖验证器的 4 行之一")),
    ("dag_val", ("CGMD", "dag_val", "三生成器候选融合（Qwen3.5-9B）", "三生成器通过候选融合",
                 "是", "三生成器通过候选的融合图", "论文主方法行（CGMD）")),
])

ORDER_6 = ["zero_shot", "dag_gen", "dag_val", "dag_qwen", "dag_llama", "dag_mistral"]
ORDER_8 = ["zero_shot", "dag_gen", "dag_gen_qwen", "dag_gen_mistral", "dag_llama", "dag_qwen", "dag_mistral", "dag_val"]
ORDER_4 = ["dag_llama", "dag_qwen", "dag_mistral", "dag_val"]
ORDER_11 = ["zero_shot", "dag_q_llama", "dag_gen", "dag_llama", "dag_q_mistral", "dag_gen_mistral",
            "dag_mistral", "dag_q_qwen", "dag_gen_qwen", "dag_qwen", "dag_val"]

# ---------------------------------------------------------------- 数据读取


def read_cond_rows(dirname: str, datasets, conditions, students=STUDENTS):
    """从 workspace/dag_val_table/<dir>/<student>/<DS>.json 读取 conditions。"""
    rows = []
    for stu in students:
        for ds in datasets:
            p = WS_ROOT / dirname / stu / f"{ds}.json"
            if not p.exists():
                raise FileNotFoundError(p)
            j = json.loads(p.read_text(encoding="utf-8"))
            conds = j["conditions"]
            for c in conditions:
                cc = conds[c]
                n = int(cc["total"])
                cor = int(cc["correct"])
                rows.append({
                    "student": stu, "condition": c, "dataset": ds, "n": n,
                    "correct": cor, "accuracy_pct": round(100.0 * cor / n, 2),
                })
    return rows


def fallback_from_json(dirname: str, datasets, students=STUDENTS):
    """读取 JSON 的 verify_fail（每数据集三生成器回退题数）。返回 {(student, ds): {...}}"""
    out = {}
    for stu in students:
        for ds in datasets:
            p = WS_ROOT / dirname / stu / f"{ds}.json"
            j = json.loads(p.read_text(encoding="utf-8"))
            vf = j.get("verify_fail") or {}
            out[(stu, ds)] = {g: int(vf.get(g, 0)) for g in ("llama", "qwen", "mistral")}
    return out


def fallback_from_verify_dir(vdir: str, datasets):
    """读取 code/ddst-dag-distill/workspace/.../<verify_dir>/<DS>.json 的 stats.fallback（与生成器对应）。"""
    out = {}
    for ds in datasets:
        p = WS_ROOT / vdir / f"{ds}.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        st = j.get("stats") or {}
        fb = st.get("fallback") or {}
        out[ds] = {g: int(fb.get(g, 0)) for g in ("llama", "qwen", "mistral")}
    return out


def nqwen_ref_rows():
    rows = []
    for ds in DS7:
        p = WS_ROOT / "qwen31b-zero" / f"{ds}.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        cc = j["conditions"]["zero_shot"]
        n = int(cc["total"])
        cor = int(cc["correct"])
        rows.append({"student": "Qwen3-1.7B（参照项）", "condition": "zero_shot", "dataset": ds,
                     "n": n, "correct": cor, "accuracy_pct": round(100.0 * cor / n, 2)})
    return rows


# ---------------------------------------------------------------- 统计


def summarize(rows):
    """按 (student, condition) 汇总：数据集数、题数合计、等权平均、加权平均。"""
    keys = []
    seen = set()
    for r in rows:
        k = (r["student"], r["condition"])
        if k not in seen:
            seen.add(k)
            keys.append(k)
    out = []
    for stu, cond in keys:
        rs = [r for r in rows if r["student"] == stu and r["condition"] == cond]
        tot = sum(r["n"] for r in rs)
        cor = sum(r["correct"] for r in rs)
        out.append({
            "student": stu, "condition": cond, "n_datasets": len(rs), "n_total": tot,
            "mean_equal": round(sum(r["accuracy_pct"] for r in rs) / len(rs), 2),
            "mean_weighted": round(100.0 * cor / tot, 2) if tot else None,
        })
    return out


# ---------------------------------------------------------------- 工作表工具


class Sheet:
    def __init__(self, wb, title, widths, tab_color=None):
        self.ws = wb.create_sheet(title)
        self.ncols = len(widths)
        self.col_widths = list(widths)
        for i, w in enumerate(widths, 1):
            self.ws.column_dimensions[get_column_letter(i)].width = w
        if tab_color:
            self.ws.sheet_properties.tabColor = tab_color
        self.row = 1

    # --- 基础写入
    def _fmt(self, cell, font=None, fill=None, align=None, border=False, numfmt=None):
        if font:
            cell.font = font
        if fill:
            cell.fill = PatternFill("solid", fgColor=fill)
        if align:
            cell.alignment = align
        if border:
            cell.border = BORDER
        if numfmt:
            cell.number_format = numfmt

    def title(self, text, subtitle=None):
        ws = self.ws
        ws.cell(row=self.row, column=1, value=text)
        self._fmt(ws.cell(row=self.row, column=1), font=F_TITLE, fill=C_TITLE_BG, align=AL_LEFT)
        ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=self.ncols)
        for c in range(1, self.ncols + 1):
            ws.cell(row=self.row, column=c).fill = PatternFill("solid", fgColor=C_TITLE_BG)
        ws.row_dimensions[self.row].height = 26
        self.row += 1
        if subtitle:
            self.section_note(subtitle)
        self.row += 1
        return self.row

    def section_bar(self, text):
        ws = self.ws
        ws.cell(row=self.row, column=1, value=text)
        self._fmt(ws.cell(row=self.row, column=1), font=F_SECTION, fill=C_SECTION_BG, align=AL_LEFT)
        for c in range(1, self.ncols + 1):
            ws.cell(row=self.row, column=c).fill = PatternFill("solid", fgColor=C_SECTION_BG)
        ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=self.ncols)
        ws.row_dimensions[self.row].height = 20
        self.row += 1

    def section_note(self, text):
        ws = self.ws
        ws.cell(row=self.row, column=1, value=text)
        self._fmt(ws.cell(row=self.row, column=1), font=F_NOTE, fill=C_NOTE_BG, align=AL_LEFT_TOP)
        for c in range(1, self.ncols + 1):
            ws.cell(row=self.row, column=c).fill = PatternFill("solid", fgColor=C_NOTE_BG)
        ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=self.ncols)
        cap = max(40, int(sum(self._widths) * 0.95))
        lines = sum(max(1, -(-self._units(part) // cap)) for part in str(text).split("\n"))
        ws.row_dimensions[self.row].height = max(18, 14 * lines + 4)
        self.row += 1

    def config(self, items):
        """items: list of (label, value). label 在 A 列，value 合并 B..ncols。"""
        ws = self.ws
        self._widths = [ws.column_dimensions[get_column_letter(c)].width or 10 for c in range(1, self.ncols + 1)]
        val_cap = max(60, int(sum(self._widths[1:]) * 0.95))
        for label, value in items:
            ws.cell(row=self.row, column=1, value=label)
            self._fmt(ws.cell(row=self.row, column=1), font=F_CONFIG_LABEL, fill=C_LABEL_BG, align=AL_LEFT_TOP, border=True)
            ws.cell(row=self.row, column=2, value=value)
            self._fmt(ws.cell(row=self.row, column=2), font=F_CONFIG_VAL, align=AL_LEFT_TOP, border=True)
            if self.ncols > 2:
                ws.merge_cells(start_row=self.row, start_column=2, end_row=self.row, end_column=self.ncols)
                for c in range(3, self.ncols + 1):
                    ws.cell(row=self.row, column=c).border = BORDER
            lines = 0
            for part in str(value).split("\n"):
                lines += max(1, -(-self._units(part) // val_cap))
            ws.row_dimensions[self.row].height = max(17, 14 * lines + 3)
            self.row += 1

    @staticmethod
    def _units(t):
        return sum(2 if ord(ch) > 127 else 1 for ch in str(t))

    def _lines(self, t, colw):
        return max(1, -(-self._units(t) // max(4, int(colw * 0.92))))

    def table(self, headers, rows, num_cols=(), center_cols=None, band_key=None, wrap=False):
        """写入一张表。headers: list[str]；rows: list[list|tuple]；num_cols: 数字列索引(0-based)。
        wrap=False：单行（数据表用短文本）；wrap=True：按列宽自动换行并估算行高（说明类表用）。"""
        ws = self.ws
        hdr_row = self.row
        for j, h in enumerate(headers, 1):
            c = ws.cell(row=self.row, column=j, value=h)
            self._fmt(c, font=F_HEADER, fill=C_HEADER_BG, align=AL_CENTER, border=True)
        if wrap:
            hl = max(self._lines(h, self.col_widths[j - 1]) for j, h in enumerate(headers, 1))
            ws.row_dimensions[self.row].height = max(26, 16 * hl + 8)
        else:
            ws.row_dimensions[self.row].height = max(24, 16 * max(1, max(len(str(h)) // 8 + 1 for h in headers)))
        self.row += 1
        band = False
        prev = None
        for r in rows:
            if band_key is not None:
                cur = r[band_key]
                if prev is not None and cur != prev:
                    band = not band
                prev = cur
            maxlines = 1
            for j, v in enumerate(r, 1):
                c = ws.cell(row=self.row, column=j, value=v)
                is_num = (j - 1) in num_cols
                if wrap:
                    align = Alignment(horizontal=("center" if (is_num or (center_cols and (j - 1) in center_cols)) else "left"),
                                      vertical="top", wrap_text=True)
                    maxlines = max(maxlines, self._lines(v, self.col_widths[j - 1]))
                else:
                    align = AL_CELL_CENTER if (is_num or (center_cols and (j - 1) in center_cols)) else AL_CELL_LEFT
                self._fmt(c, font=F_BODY, align=align, border=True,
                          fill=("F7F9FC" if band else None),
                          numfmt=("0.00" if is_num and isinstance(v, float) else ("0" if is_num and isinstance(v, int) else None)))
            ws.row_dimensions[self.row].height = max(18, 15 * maxlines + 5) if wrap else 16
            self.row += 1
        return hdr_row, self.row - 1

    def autofilter(self, first_row, last_row, ncols=None):
        col = get_column_letter(ncols or self.ncols)
        self.ws.auto_filter.ref = f"A{first_row}:{col}{last_row}"

    def gap(self, n=1):
        self.row += n


# ---------------------------------------------------------------- 各实验定义


def exp_sheets():
    """返回实验清单（用于生成各实验 sheet 与总表）。"""
    return [
        dict(
            code="E1", sheet="E1_教师Qwen4B_n200", color="9DC3E6",
            title="E1 · 七数据集 DAG 有效性实验（首轮 n=200/集，验证器 Qwen3.5-4B）",
            config=[
                ("实验内容", "首轮快速验证：在 Gemma-7B-Instruct、Mistral-7B-Instruct-v0.3 两个学生上，比较只给问题（zero_shot）、给未验证图（dag_gen）与给三个单生成器验证图（dag_llama/dag_qwen/dag_mistral）、给三生成器融合验证图（dag_val）的准确率。6 个条件 × 7 数据集 × 2 学生。"),
                ("运行日期", "2026-11-23（补图 19:41–19:52，主体评测 19:54–21:22）；产物：workspace/dag_val_table/v2/"),
                ("验证器", "Qwen3.5-4B（统一『教师』验证器，三个图生成器的候选都由它验证）"),
                ("图生成器", "dag_gen = Llama-3.1-8B-Instruct；dag_llama = Llama-3.1-8B-Instruct；dag_qwen = Qwen3.5-4B；dag_mistral = Mistral-7B-Instruct-v0.3"),
                ("融合模型", "Qwen3.5-9B"),
                ("学生模型", "google/gemma-7b-it（GPU0）、mistralai/Mistral-7B-Instruct-v0.3（GPU1）；均为基座权重，无 LoRA、无微调"),
                ("数据集与样本量", "每集从全部题目随机抽 200 题（seed=42）：SQA 200、CSQA 200、ARC 200、MATH 200、GSM8K 200、ANLI 200；Date 全量 199。各条件逐行 n 见原始数据表。"),
                ("解码与判分", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template，单次 vLLM 调用提交 128 条；判分器 eval/src/evaluators，判分前去 ** 强调符"),
                ("图生成设置", "dag_generation.md + 3-shot（输入 = 题目 + 教师前向推理），单次采样，T=0.3 / top-p=0.9；解析不出子句时注入空图"),
                ("验证设置", "dag_validation.md + 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024；第一个使验证器答案与 gold 匹配的候选即通过"),
                ("失败回落", "某生成器在某题没有任何验证通过候选时，用 dag_generation.md + 3-shot（T=0.3、top-p=0.9）重新生成一次作为『最后一次生成的图』（未验证）"),
                ("注入格式", "图统一裁剪为 [Causes]: ... [Effect]: ... 单行子句；提示模板追加 # Causal Graph 段"),
                ("任务/测试设置", "每条件只解码一次，无重复解码；同一套评测脚本与题目划分"),
                ("平均口径", "原表（paper/data/table/dag-val-run-n200.md）的 Avg 为七数据集等权平均；本表汇总同时给出等权与按 n 加权两种 Avg，用 ☆ 区分（本实验原表 = 等权）"),
                ("数据来源", "code/ddst-dag-distill/workspace/dag_val_table/v2/<student>/<DS>.json（逐题 response 与注入图）；原汇总 paper/data/table/dag-val-run-n200.md"),
                ("校验", "与 paper/data/table/dag-val-run-n200.md 表内数值逐格一致（已校验 Gemma/Mistral 的 Avg 与各格 1 位小数值）"),
            ],
            raw=[dict(dir="v2", datasets=DS7, conditions=ORDER_6)],
            summary=dict(rows_src=[dict(dir="v2", datasets=DS7, conditions=ORDER_6)]),
            fallback="json", fallback_dirs=[("v2", DS7)],
            combined=True, combined_ds=DS7,
        ),
        dict(
            code="E2", sheet="E2_教师Qwen4B_7集", color="BDD7EE",
            title="E2 · 七数据集 DAG 有效性实验（主轮 n=1000/集，验证器 Qwen3.5-4B）",
            config=[
                ("实验内容", "把 E1 的样本量扩到每集 1000（Date 全量 199、MATH 全量 514、ANLI 全量 883），在同样的 6 个条件 × 7 数据集 × 2 学生上复现；并加入 Qwen3-1.7B『只给问题』参照项。"),
                ("运行日期", "2026-11-24（补图 09:45–10:07，评测 10:08–13:11；产物时间戳 11-24 20:16 – 11-25 10:29）"),
                ("验证器", "Qwen3.5-4B（统一验证器）"),
                ("图生成器", "dag_gen / dag_llama = Llama-3.1-8B-Instruct；dag_qwen = Qwen3.5-4B；dag_mistral = Mistral-7B-Instruct-v0.3"),
                ("融合模型", "Qwen3.5-9B"),
                ("学生模型", "google/gemma-7b-it、mistralai/Mistral-7B-Instruct-v0.3；基座权重，无 LoRA、无微调"),
                ("数据集与样本量", "随机抽样 seed=42：SQA 1000、CSQA 1000、ARC 1000、GSM8K 1000、MATH 514（全量）、ANLI 883（全量）、Date 199（全量）"),
                ("解码与判分", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template，单次提交 128 条；判分器 eval/src/evaluators，判分前去 **"),
                ("图生成设置", "dag_generation.md + 3-shot（题目 + 教师前向推理），单次采样，T=0.3 / top-p=0.9；解析不出子句注入空图"),
                ("验证设置", "dag_validation.md + 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024"),
                ("失败回落", "该生成器某题无验证通过候选时，用 dag_generation.md + 3-shot（T=0.3、top-p=0.9）重新生成一次作为『最后一次生成的图』（未验证）"),
                ("注入格式", "图统一裁剪为 [Causes]: ... [Effect]: ... 行；提示模板追加 # Causal Graph 段"),
                ("参照项", "Qwen3-1.7B 不注入任何图、自己作答；题目/模板/判分/解码（greedy、max_tokens=2048、batch=128）与 zero_shot 行完全一致（7 数据集）。"),
                ("平均口径", "原表（paper/data/table/dag-val.txt）Avg = 七数据集等权平均；本表同时给出等权/加权。"),
                ("数据来源", "code/ddst-dag-distill/workspace/dag_val_table/v3-n1000/<student>/<DS>.json；参照项 .../qwen31b-zero/<DS>.json。原汇总 paper/data/table/dag-val.txt 与 paper/data/results/dag-val-verifier-teacher/（3 集子集 SQA/ARC/GSM8K）"),
                ("校验", "与 paper/data/table/dag-val.txt、paper/data/results/dag-val-verifier-teacher/table.csv（3 集子集含参照项）逐格一致"),
            ],
            raw=[dict(dir="v3-n1000", datasets=DS7, conditions=ORDER_6)],
            summary=dict(rows_src=[dict(dir="v3-n1000", datasets=DS7, conditions=ORDER_6)]),
            fallback="json", fallback_dirs=[("v3-n1000", DS7)],
            reference="qwen17b_zero",
            combined=True, combined_ds=DS7,
        ),
        dict(
            code="E3", sheet="E3_学生验证_3集", color="C5E0B4",
            title="E3 · 三数据集 DAG 有效性实验（验证器 = 学生本人）",
            config=[
                ("实验内容", "把验证器从教师 Qwen3.5-4B 换成本身（Gemma 用 gemma-7b-it、Mistral 用 mistral-7b，各自验证自己的图）；数据集改为 SQA/ARC/GSM8K；未验证图扩成三个生成器变种，共 8 个条件 × 3 数据集 × 2 学生。"),
                ("运行日期", "2026-11-27（产物时间戳 18:48–23:57）"),
                ("验证器", "学生本人：student:google/gemma-7b-it（gemma 行）、student:mistral-7b（mistral 行）；两个学生的结果来自不同验证器，不能跨学生比较"),
                ("图生成器", "dag_gen / dag_llama = Llama-3.1-8B-Instruct；dag_gen_qwen / dag_qwen = Qwen3.5-4B；dag_gen_mistral / dag_mistral = Mistral-7B-Instruct-v0.3"),
                ("融合模型", "Qwen3.5-9B"),
                ("学生模型", "google/gemma-7b-it、mistralai/Mistral-7B-Instruct-v0.3；基座权重，无微调"),
                ("数据集与样本量", "SQA 1000、ARC 1000、GSM8K 1000（随机 seed=42）"),
                ("解码与判分", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template，单次提交 128 条；判分器 eval/src/evaluators，判分前去 **"),
                ("图生成设置", "dag_generation.md + 3-shot + 逐数据集作答格式，T=0.3 / top-p=0.9，单次采样；qwen/mistral 变种同协议只换生成模型"),
                ("验证设置", "dag_validation.md + 3-shot，T=0.1、max_tokens=1024；验证器 = 学生本人；第一个 gold match 的候选通过"),
                ("失败回落", "某生成器某题无验证通过候选时，注入它与 dag_gen (x) 逐字相同的图（未验证）；dag_llama 与 dag_gen 的唯一差别是『有没有过验证』"),
                ("注入格式", "图裁剪为 [Causes]: ... [Effect]: ...；提示追加 # Causal Graph 段"),
                ("平均口径", "3 个数据集各 1000 题，等权 = 加权；原表 paper/data/results/dag-val/table.csv（一位小数展示）"),
                ("数据来源", "code/ddst-dag-distill/workspace/dag_val_table/v4-studentverify/<student>/<DS>.json；原汇总 paper/data/results/dag-val/"),
                ("校验", "与 paper/data/results/dag-val/table.csv 逐格一致（48 行）；dag_val 三集均值 Gemma 65.4 / Mistral 83.4"),
            ],
            raw=[dict(dir="v4-studentverify", datasets=DS3, conditions=ORDER_8)],
            summary=dict(rows_src=[dict(dir="v4-studentverify", datasets=DS3, conditions=ORDER_8)]),
            fallback="json", fallback_dirs=[("v4-studentverify", DS3)],
            combined=True, combined_ds=DS3,
        ),
        dict(
            code="E4", sheet="E4_验证器模板消融_3集", color="A9D08E",
            title="E4 · 验证器 × 验证提示模板 2×2 消融（3 数据集：SQA / ARC / GSM8K）",
            config=[
                ("实验内容", "把『谁来验证』与『验证提示用谁的 chat template』拆开做 2×2 消融（跑了三格）：v4 = 学生本人作验证器 + 学生自己的 chat template（即 E3）；v9 = 学生本人作验证器 + Qwen3-1.7B ChatML 模板；v8 = Qwen3-1.7B 作验证器 + Qwen3-1.7B ChatML 模板。第四格（Qwen3-1.7B 验证 + 学生模板）未跑。每个组合 8 个条件 × 3 数据集 × 2 学生。"),
                ("运行日期", "2026-11-30（v8/v9 产物时间戳 11-30 13:18 / 18:43–23:17；v4 复用 E3 的 11-27 结果）"),
                ("验证器与模板", "v4：学生本人（gemma→gemma-7b-it，mistral→mistral-7b）+ 学生自身 chat template；v9：学生本人 + Qwen3-1.7B ChatML（<|im_start|>）；v8：Qwen3-1.7B + Qwen3-1.7B ChatML"),
                ("图生成器", "Llama-3.1-8B-Instruct（dag_gen / dag_llama）、Qwen3.5-4B（dag_gen_qwen / dag_qwen）、Mistral-7B-Instruct-v0.3（dag_gen_mistral / dag_mistral）"),
                ("融合模型", "Qwen3.5-9B"),
                ("学生模型", "google/gemma-7b-it、mistralai/Mistral-7B-Instruct-v0.3；基座权重，无微调"),
                ("数据集与样本量", "SQA 1000、ARC 1000、GSM8K 1000（各 1000 题，seed=42）"),
                ("解码与判分", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template，单次提交 128 条；判分器 eval/src/evaluators，判分前去 **"),
                ("图生成设置", "dag_generation.md + 3-shot（题目 + 教师前向推理），T=0.3 / top-p=0.9，单次采样"),
                ("验证设置", "dag_validation.md + 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024；仅 v8/v9 换模板（ChatML）与验证器"),
                ("失败回落", "该生成器在该题无验证通过候选时，注入它最后一次生成的图（未验证）"),
                ("平均口径", "3 个数据集各 1000 题，等权 = 加权；此外原 results CSV 含 AVG_4_ROWS = 4 个 dag-val 相关条件（dag_llama/dag_qwen/dag_mistral/dag_val）的逐格均值"),
                ("数据来源", "code/ddst-dag-distill/workspace/dag_val_table/v4-studentverify/（继承 E3）、v9-qwenfmt-verifier/、v8-qwen17b-verifier/；原汇总 paper/data/results/dag-val-verifier-ablation/{table,verify}.csv"),
                ("校验", "与 paper/data/results/dag-val-verifier-ablation/table.csv 的 4 个 dag-val 条件与 AVG_4_ROWS、以及 verify.csv 逐格一致"),
            ],
            raw=[dict(dir="v4-studentverify", datasets=DS3, conditions=ORDER_8, combo="v4"),
                 dict(dir="v9-qwenfmt-verifier", datasets=DS3, conditions=ORDER_8, combo="v9"),
                 dict(dir="v8-qwen17b-verifier", datasets=DS3, conditions=ORDER_8, combo="v8")],
            summary=dict(rows_src=[dict(dir="v4-studentverify", datasets=DS3, conditions=ORDER_4, combo="v4"),
                                   dict(dir="v9-qwenfmt-verifier", datasets=DS3, conditions=ORDER_4, combo="v9"),
                                   dict(dir="v8-qwen17b-verifier", datasets=DS3, conditions=ORDER_4, combo="v8")]),
            fallback="none", fallback_dirs=[],
            ablation_verify_csv=True,
            combined=True, combined_ds=DS3, combined_combo=True,
            combo_meta=[("v4", "学生本人", "学生自身模板（= E3）"),
                        ("v9", "学生本人", "Qwen3-1.7B ChatML"),
                        ("v8", "Qwen3-1.7B", "Qwen3-1.7B ChatML")],
        ),
        dict(
            code="E5", sheet="E5_1202基线_Qwen17B", color="FFE699",
            title="E5 · 七数据集 DAG 有效性实验（dag-val-1202 完整 11 条件，验证器 Qwen3-1.7B）",
            config=[
                ("实验内容", "论文主实验口径的完整表：7 数据集 × 11 个条件 × 2 学生。条件 = 只给问题（zero_shot）、三生成器『只给问题生成』q 行（未验证）、三生成器『题目+教师前向推理』未验证 qc 行、三生成器验证后 qca 行、三生成器验证候选融合 CGMD 行。验证器统一为 Qwen3-1.7B。"),
                ("运行日期", "2026-12-04 – 2026-12-05（产物时间戳 12-04 23:40 – 12-05 03:25；验证产物 12-02 – 12-04）"),
                ("验证器", "Qwen3-1.7B（论文设置，enable_thinking=False；重放 data-generate 候选池，取第一个通过验证的候选）"),
                ("图生成器", "Llama-3.1-8B-Instruct、Qwen3.5-4B、Mistral-7B-Instruct-v0.3（各自生成 q / qc 行与验证候选）"),
                ("融合模型", "Qwen3.5-9B（主轮 + 漏题补轮；无通过候选的题用各自最后生成的图补融合 _fused_fb）"),
                ("学生模型", "google/gemma-7b-it、mistralai/Mistral-7B-Instruct-v0.3；基座权重，无微调"),
                ("数据集与样本量", "SQA 1000、CSQA 1000、ARC 1000、MATH 514（全量）、GSM8K 1000、ANLI 883（全量）、Date 199（全量）；随机 seed=42"),
                ("解码与判分", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template，单次 vLLM 调用提交 128 条；判分器 eval/src/evaluators，判分前去 **"),
                ("图生成设置", "qc 行：dag_generation.md + 3-shot（题目 + 教师前向推理），T=0.3 / top-p=0.9，每题单次采样、不重试；q 行：dag_generation_q.md（去掉前向推理，只给题目）；解析不出子句注入空图"),
                ("验证设置", "reverify_with_student.py 重放 data-generate/data/format/<DS>.json 中该生成器的完整尝试历史（negative 按轮次在前、positive 收尾）；dag_validation.md + validation_fewshot.md 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024、enable_thinking=False；第一个与 gold 匹配的候选通过，全部失败回落最后一张生成图"),
                ("融合设置", "fuse_verified_candidates.py，Qwen3.5-9B，fusion_dag.md + 1-shot，T=0.2、max_tokens=1024；对三生成器都无通过候选的题用最后一次生成图补融合"),
                ("注入格式", "图统一裁成 [Causes]: ... [Effect]: ...；模板 # Instruct / # Question / # Causal Graph（与 eval/context_test 一致）"),
                ("继承与偏差", "zero_shot、dag_gen(llama-qc) 沿用 E2（v3-n1000）解码；qwen-qc、mistral-qc 的 SQA/ARC/GSM8K 来自 E2 的 dag_gen_variants，其余 CSQA/MATH/ANLI/Date 为本轮新生成；其余 7 个条件本轮新解码。q 行提示为本轮新写，不宜与 qc 行做严格单变量比较。验证候选池复用旧管线尝试历史，不通过率为上界。每条件只解码一次。"),
                ("平均口径", "加权 Avg（按各数据集题数加权，总正确数/总题数）；与 paper/data/table/dag-val-1202-filled.tsv、paper/data/results/dag-val-1202/table.csv 一致。本表同时给出等权与加权。"),
                ("数据来源", "code/ddst-dag-distill/workspace/dag_val_table/v10-dagval-1202/<student>/<DS>.json；验证明细 .../verify_v10_qwen17b/<DS>.json；融合图 .../fused_v10_qwen17b/。原汇总 paper/data/results/dag-val-1202/"),
                ("校验", "与 paper/data/results/dag-val-1202/table.csv 逐格一致（154 行，仅 1 位小数舍入差异 ≤0.005pp）；验证统计与 README 表一致（SQA: 4431 候选 / 2627 通过）"),
            ],
            raw=[dict(dir="v10-dagval-1202", datasets=DS7, conditions=ORDER_11)],
            summary=dict(rows_src=[dict(dir="v10-dagval-1202", datasets=DS7, conditions=ORDER_11)]),
            fallback="verify_dir", fallback_verify_dir="verify_v10_qwen17b", fallback_datasets=DS7,
            combined=True, combined_ds=DS7,
        ),
        dict(
            code="E6", sheet="E6_验证器变体_7集", color="F8CBAD",
            title="E6 · 验证器变体实验（7 数据集，5 种验证模型；只重跑依赖验证器的 4 行）",
            config=[
                ("实验内容", "固定同一批 DAG 候选（三生成器、同一融合模型 Qwen3.5-9B），只更换『门控验证模型』，看验证这一步由谁做；仅重跑依赖验证器的 4 个条件（dag_llama / dag_qwen / dag_mistral / dag_val），其余 7 个与验证器无关的条件（zero_shot、三生成器的 q / qc 行）直接继承 E5 且跨变体完全一致。"),
                ("运行日期", "2026-12-08 – 2026-12-16（队列自动调度；产物时间戳：qwen4b 12-09–12-11，qwen9b 12-12–12-13，student/self 12-09–12-16）"),
                ("验证器变体", "student = 学生自验（gemma 用 gemma-7b-it、mistral 用 mistral-7b）；selfgen = 生成器自验（Llama→Llama-3.1-8B、Qwen→Qwen3.5-4B、Mistral→Mistral-7B）；qwen17b = Qwen3-1.7B（= E5）；qwen4b = Qwen3.5-4B；qwen9b = Qwen3.5-9B"),
                ("图生成器", "Llama-3.1-8B-Instruct、Qwen3.5-4B、Mistral-7B-Instruct-v0.3（候选池与 E5 相同）"),
                ("融合模型", "Qwen3.5-9B，主轮 + 漏题补轮"),
                ("学生模型", "google/gemma-7b-it、mistralai/Mistral-7B-Instruct-v0.3；基座权重，无微调"),
                ("数据集与样本量", "SQA 1000、CSQA 1000、ARC 1000、MATH 514、GSM8K 1000、ANLI 883、Date 199"),
                ("解码与判分", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template，单次提交 128 条；判分器 eval/src/evaluators，判分前去 **"),
                ("验证设置", "dag_validation.md + 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024；只换验证模型（验证提示相同），其余协议与 E5 相同"),
                ("失败回落", "该生成器某题没有验证通过候选时，回落注入它最后一次生成的图（未验证）；回落率随验证器不同，是结果的一部分而非噪声"),
                ("继承说明", "zero_shot、llama-q / qwen-q / mistral-q、llama-qc / qwen-qc / mistral-qc 等 7 行与验证器无关，从 E5 继承，因此跨变体完全一致"),
                ("平均口径", "加权 Avg（按 n 加权，总正确数/总题数）；与 table-verifier-variants.csv 及 README 加权平均表一致。本表同时给出等权与加权。"),
                ("数据来源", "code/ddst-dag-distill/workspace/dag_val_table/：v12-student、v12-self、v10-dagval-1202（qwen17b）、v12-qwen4b、v12-qwen9b；原汇总 code/ddst-dag-distill/results/dag-val-1202-variants/table-verifier-variants.csv（280 行）"),
                ("校验", "与 table-verifier-variants.csv 逐格一致；加权平均与 README 表一致（Gemma CGMD: student 67.0 / selfgen 67.2 / qwen17b 67.6 / qwen4b 67.6 / qwen9b 67.9；Mistral: 85.3 / 85.5 / 85.5 / 85.6 / 85.3）"),
            ],
            raw=[dict(dir="v12-student", datasets=DS7, conditions=ORDER_4, variant="student"),
                 dict(dir="v12-self", datasets=DS7, conditions=ORDER_4, variant="selfgen"),
                 dict(dir="v10-dagval-1202", datasets=DS7, conditions=ORDER_4, variant="qwen17b"),
                 dict(dir="v12-qwen4b", datasets=DS7, conditions=ORDER_4, variant="qwen4b"),
                 dict(dir="v12-qwen9b", datasets=DS7, conditions=ORDER_4, variant="qwen9b")],
            summary=dict(rows_src=[dict(dir="v12-student", datasets=DS7, conditions=ORDER_4, variant="student"),
                                   dict(dir="v12-self", datasets=DS7, conditions=ORDER_4, variant="selfgen"),
                                   dict(dir="v10-dagval-1202", datasets=DS7, conditions=ORDER_4, variant="qwen17b"),
                                   dict(dir="v12-qwen4b", datasets=DS7, conditions=ORDER_4, variant="qwen4b"),
                                   dict(dir="v12-qwen9b", datasets=DS7, conditions=ORDER_4, variant="qwen9b")]),
            variant_summary=True,
            fallback="variant", fallback_dirs=[("v12-student", DS7), ("v12-self", DS7), ("v12-qwen4b", DS7), ("v12-qwen9b", DS7)],
            combined=True, combined_ds=DS7, combined_variant=True,
        ),
    ]


VARIANT_META = OrderedDict([
    ("student", ("学生自验", "gemma 行：gemma-7b-it；mistral 行：mistral-7b（逐学生各自一套）", "v12-student")),
    ("selfgen", ("生成器自验", "Llama→Llama-3.1-8B；Qwen→Qwen3.5-4B；Mistral→Mistral-7B（各生成器用自己的模型）", "v12-self")),
    ("qwen17b", ("Qwen3-1.7B", "Qwen3-1.7B（论文设置，= E5）", "v10-dagval-1202")),
    ("qwen4b", ("Qwen3.5-4B", "Qwen3.5-4B（论文的生成器模型，也是旧实验的『教师』验证器）", "v12-qwen4b")),
    ("qwen9b", ("Qwen3.5-9B", "Qwen3.5-9B（论文的融合模型）", "v12-qwen9b")),
])


# ---------------------------------------------------------------- 校验


def check_all():
    """把从 JSON 重新计算的数据与仓库内 CSV 逐格比对；打印结果并在不一致时抛错。"""
    problems = []

    def cmp_csv(name, our_rows, csv_path, our_key=None, csv_key=None, row_filter=None):
        our_key = our_key or (lambda r: (r["student"], r["condition"], r["dataset"]))
        csv_key = csv_key or (lambda r: (r["model"], r["condition"], r["dataset"]))
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
        idx = {our_key(r): r for r in our_rows}
        cnt = 0
        maxd = 0.0
        for r in rows:
            if row_filter and not row_filter(r):
                continue
            k = csv_key(r)
            if k not in idx:
                problems.append(f"{name}: CSV 行无对应 JSON: {k}")
                continue
            di = abs(idx[k]["accuracy_pct"] - float(r["accuracy_pct"]))
            maxd = max(maxd, di)
            cnt += 1
        status = "OK" if maxd <= 0.051 and cnt else "FAIL"
        print(f"[check] {name}: 匹配 {cnt} 行, 最大差 {maxd:.4f}pp -> {status}")
        if status != "OK":
            problems.append(f"{name}: 匹配 {cnt} 行, 最大差 {maxd:.4f}pp")
        return maxd

    # E2 3 集子集（含参照项）
    r_e2 = read_cond_rows("v3-n1000", DS3, ORDER_6)
    cmp_csv("E2 vs paper/data/results/dag-val-verifier-teacher/table.csv", r_e2,
            RESULTS / "dag-val-verifier-teacher/table.csv",
            row_filter=lambda r: r["model"] in STUDENTS)
    # E3
    r_e3 = read_cond_rows("v4-studentverify", DS3, ORDER_8)
    cmp_csv("E3 vs paper/data/results/dag-val/table.csv", r_e3, RESULTS / "dag-val/table.csv")
    # E4
    r_e4 = []
    for c, d in [("v4", "v4-studentverify"), ("v9", "v9-qwenfmt-verifier"), ("v8", "v8-qwen17b-verifier")]:
        for r in read_cond_rows(d, DS3, ORDER_8):
            r["combo"] = c
            r_e4.append(r)
    cmp_csv("E4 vs paper/data/results/dag-val-verifier-ablation/table.csv", r_e4,
            RESULTS / "dag-val-verifier-ablation/table.csv",
            our_key=lambda r: (r["combo"], r["student"], r["condition"], r["dataset"]),
            csv_key=lambda r: (r["combo"], r["student"], r["condition"], r["dataset"]),
            row_filter=lambda r: r["condition"] in ORDER_4)
    # E5
    r_e5 = read_cond_rows("v10-dagval-1202", DS7, ORDER_11)
    cmp_csv("E5 vs paper/data/results/dag-val-1202/table.csv", r_e5, RESULTS / "dag-val-1202/table.csv",
            csv_key=lambda r: (r["model"], r["condition"], r["dataset"]))
    # E6
    r_e6 = []
    for v, d in [("student", "v12-student"), ("selfgen", "v12-self"), ("qwen17b", "v10-dagval-1202"),
                 ("qwen4b", "v12-qwen4b"), ("qwen9b", "v12-qwen9b")]:
        for r in read_cond_rows(d, DS7, ORDER_4):
            r["variant"] = v
            r_e6.append(r)
    cmp_csv("E6 vs table-verifier-variants.csv", r_e6,
            DISTILL / "results/dag-val-1202-variants/table-verifier-variants.csv",
            our_key=lambda r: (r["variant"], r["student"], r["condition"], r["dataset"]),
            csv_key=lambda r: (r["verifier"], r["student"], r["condition"], r["dataset"]))

    # E2 7 集关键均值（paper/data/table/dag-val.txt）
    s_e2 = {(x["student"], x["condition"]): x for x in summarize(read_cond_rows("v3-n1000", DS7, ORDER_6))}
    for stu, cond, exp in [("gemma-7b-it", "zero_shot", 43.82), ("gemma-7b-it", "dag_val", 60.84),
                           ("mistral-7b", "dag_val", 82.62)]:
        got = s_e2[(stu, cond)]["mean_equal"]
        ok = abs(got - exp) <= 0.02
        print(f"[check] E2 7集等权 Avg {stu}/{cond}: {got} (expect {exp}) -> {'OK' if ok else 'FAIL'}")
        if not ok:
            problems.append(f"E2 avg {stu}/{cond} {got} != {exp}")
    # E1 关键均值（paper/data/table/dag-val-run-n200.md）
    r_e1 = read_cond_rows("v2", DS7, ORDER_6)
    s_e1 = {(x["student"], x["condition"]): x for x in summarize(r_e1)}
    for stu, cond, exp in [("gemma-7b-it", "zero_shot", 43.80), ("gemma-7b-it", "dag_val", 60.39),
                           ("mistral-7b", "dag_val", 81.91)]:
        got = s_e1[(stu, cond)]["mean_equal"]
        ok = abs(got - exp) <= 0.02
        print(f"[check] E1 7集等权 Avg {stu}/{cond}: {got} (expect {exp}) -> {'OK' if ok else 'FAIL'}")
        if not ok:
            problems.append(f"E1 avg {stu}/{cond} {got} != {exp}")
    # 参照项
    ref = nqwen_ref_rows()
    exp_ref = {"SQA": 70.7, "ARC": 85.2, "GSM8K": 93.5}
    for r in ref:
        if r["dataset"] in exp_ref:
            ok = abs(r["accuracy_pct"] - exp_ref[r["dataset"]]) <= 0.05
            print(f"[check] Qwen3-1.7B ref {r['dataset']}: {r['accuracy_pct']} (expect {exp_ref[r['dataset']]}) -> {'OK' if ok else 'FAIL'}")
            if not ok:
                problems.append(f"ref {r}")
    ref_eq = round(sum(r["accuracy_pct"] for r in ref) / len(ref), 2)
    print(f"[check] Qwen3-1.7B ref 7集等权 Avg: {ref_eq} (paper/data/table/dag-val.txt 记 70.40) -> {'OK' if abs(ref_eq-70.40)<=0.03 else 'FAIL'}")
    if abs(ref_eq - 70.40) > 0.03:
        problems.append(f"ref avg {ref_eq}")

    # E4 verify.csv 与 JSON verify_fail 比对回退率（四舍五入到 0.1 与 CSV 一致）
    rows_v = list(csv.DictReader(open(RESULTS / "dag-val-verifier-ablation/verify.csv", encoding="utf-8-sig")))
    dirs = {"v4": "v4-studentverify", "v9": "v9-qwenfmt-verifier", "v8": "v8-qwen17b-verifier"}
    n_ds = {"SQA": 1000, "ARC": 1000, "GSM8K": 1000}
    maxd = 0.0
    for r in rows_v:
        fb = fallback_from_json(dirs[r["combo"]], [r["dataset"]], [r["student"]])
        v = fb[(r["student"], r["dataset"])]
        for g in ("llama", "qwen", "mistral"):
            pct = round(100.0 * v[g] / n_ds[r["dataset"]], 1)
            maxd = max(maxd, abs(pct - float(r[f"fallback_{g}"])))
    print(f"[check] E4 verify.csv fallback_{'{llama,qwen,mistral}'} vs JSON: 最大差 {maxd:.2f}pp -> {'OK' if maxd <= 0.051 else 'FAIL'}")
    if maxd > 0.051:
        problems.append("E4 verify fallback mismatch")

    # E5 验证统计关键值
    st = json.loads((WS_ROOT / "verify_v10_qwen17b/SQA.json").read_text())["stats"]
    ok = (st["candidates"] == 4431 and st["passed"] == 2627 and st["parse_fail"] == 5
          and round(st["fallback_rate"]["llama"], 1) == 10.4)
    print(f"[check] E5 verify_v10_qwen17b SQA stats: candidates={st['candidates']} passed={st['passed']} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        problems.append("E5 verify stats mismatch")

    if problems:
        raise SystemExit("校验失败:\n" + "\n".join(problems[:30]) + f"\n...共 {len(problems)} 条")
    print("[check] 全部校验通过")


# ---------------------------------------------------------------- 各表写入


def variant_label(v):
    return VARIANT_META[v][0]


def variant_model(v, stu):
    if v == "student":
        return f"{stu}（学生自验）"
    if v == "selfgen":
        return "生成器自身（Llama/Qwen/Mistral）"
    if v == "qwen17b":
        return "Qwen3-1.7B"
    if v == "qwen4b":
        return "Qwen3.5-4B"
    if v == "qwen9b":
        return "Qwen3.5-9B"
    raise ValueError(v)


def cond_legend_vals(cond):
    a, b, gen, method, ver, inj, note = CONDITION_META[cond]
    return a, gen, method, ver, inj, note


def write_experiment_sheet(wb, spec, checks=True):
    if spec["code"] == "E4":
        widths = [7, 16, 22, 14, 13, 14, 28, 28, 11, 27, 10, 10, 10, 12]
    elif spec["code"] == "E6":
        widths = [12, 32, 14, 13, 14, 28, 28, 11, 27, 10, 10, 10, 12]
    else:
        widths = [14, 14, 14, 28, 28, 11, 27, 10, 10, 10, 12]
    sh = Sheet(wb, spec["sheet"], widths, tab_color=spec["color"])
    sh._widths = widths
    sh.title(spec["title"])
    cfg = list(spec["config"])
    cfg.append(("表格列说明", "条件代码的完整定义见『条件与配置』表；DAG 图生成均 3-shot、单次采样、T=0.3/top-p=0.9（qc 行用 dag_generation.md + 教师前向推理，q 行用 dag_generation_q.md 仅题目）；『是否验证』= 该候选图是否经验证器筛选（第一个与 gold 匹配的候选才通过；验证器设置见本表配置）；『提供给学生的图』= 注入提示的图；某生成器无验证通过候选时回落它最后一次生成的图（未验证）。"))
    sh.config(cfg)
    sh.gap(1)

    all_rows = []  # for combined + summary

    # ---------- 原始数据表 ----------
    if spec["code"] == "E4":
        sh.config([("组合说明", "v4 = 学生本人验证 + 学生自身模板（= E3）；v9 = 学生本人验证 + Qwen3-1.7B ChatML 模板（<|im_start|>）；v8 = Qwen3-1.7B 验证 + Qwen3-1.7B ChatML 模板；第 4 格（Qwen3-1.7B 验证 + 学生模板）未跑。")])
        combo_meta = {c: (v, t) for c, v, t in spec["combo_meta"]}
        rows_for_table = []
        for src in spec["raw"]:
            combo = src["combo"]
            rws = read_cond_rows(src["dir"], src["datasets"], src["conditions"])
            for r in rws:
                r["combo"] = combo
            rows_for_table.extend(rws)
        headers = ["组合", "验证器", "验证模板", "学生模型", "条件代码", "条目标签(6行表)",
                   "生成DAG的模型", "DAG生成方式", "是否验证", "提供给学生的图", "数据集", "n", "正确数", "准确率(%)"]
        table_rows = []
        for r in rows_for_table:
            label, gen, method, ver, inj, note = cond_legend_vals(r["condition"])
            v, t = combo_meta[r["combo"]]
            table_rows.append([r["combo"], v, t, r["student"], r["condition"], label, gen, method, ver, inj,
                               r["dataset"], r["n"], r["correct"], r["accuracy_pct"]])
        sh.section_bar("① 逐数据集原始数据（每格 = 正确数 / n × 100%，来自逐题 JSON；本实验 3 组 × 2 学生 × 3 数据集 × 8 条件 = 144 行）")
        sh.autofilter(*sh.table(headers, table_rows, num_cols=(11, 12, 13), center_cols=(0, 3, 4, 5, 10, 11, 12),
                                band_key=0))
        all_rows.extend(rows_for_table)
        # E4 消融表（原 table.csv 口径）
        sh.gap(1)
        sh.section_bar("② 消融汇总表（仅 dag-val 相关的 4 个条件及其逐格均值 AVG_4_ROWS；与 paper/data/results/dag-val-verifier-ablation/table.csv 一致）")
        sum_rows = []
        for combo, _, _ in spec["combo_meta"]:
            for stu in STUDENTS:
                for cond in ORDER_4:
                    rs = [r for r in rows_for_table if r["combo"] == combo and r["student"] == stu and r["condition"] == cond]
                    for r in rs:
                        sum_rows.append([combo, stu, cond, r["dataset"], r["accuracy_pct"]])
        # 追加 AVG_4_ROWS（按数据集）
        for combo, _, _ in spec["combo_meta"]:
            for stu in STUDENTS:
                for ds in DS3:
                    rs = [r for r in rows_for_table if r["combo"] == combo and r["student"] == stu
                          and r["dataset"] == ds and r["condition"] in ORDER_4]
                    avg = round(sum(r["accuracy_pct"] for r in rs) / len(rs), 2)
                    sum_rows.append([combo, stu, "AVG_4_ROWS", ds, avg])
        # 按 combo/学生/dataset 排序展示
        sum_rows.sort(key=lambda x: (x[0], x[1], x[3], ORDER_4.index(x[2]) if x[2] != "AVG_4_ROWS" else 9))
        hdr = ["组合", "学生模型", "条件/汇总", "数据集", "准确率(%)"]
        sh.autofilter(*sh.table(hdr, sum_rows, num_cols=(4,), center_cols=(0, 1, 2, 3)), ncols=5)
        # verify.csv
        sh.gap(1)
        sh.section_bar("③ 验证阶段统计（paper/data/results/dag-val-verifier-ablation/verify.csv 原表：回退率为该生成器某题无验证通过候选、只能注入最后生成图的比例）")
        vrows = list(csv.DictReader(open(RESULTS / "dag-val-verifier-ablation/verify.csv", encoding="utf-8-sig")))
        vh = list(vrows[0].keys())
        vdata = [[(float(r[h]) if h not in ("combo", "student", "dataset") else r[h]) for h in vh] for r in vrows]
        num_idx = tuple(i for i, h in enumerate(vh) if h not in ("combo", "student", "dataset"))
        sh.table(vh, vdata, num_cols=num_idx, center_cols=tuple(i for i, h in enumerate(vh) if h in ("combo", "student", "dataset")))
        return sh, all_rows

    # 其他实验：可能单源或多源（E6）
    is_variant = spec["code"] == "E6"
    raw_rows = []
    for src in spec["raw"]:
        rws = read_cond_rows(src["dir"], src["datasets"], src["conditions"])
        if is_variant:
            for r in rws:
                r["variant"] = src["variant"]
        raw_rows.extend(rws)

    if is_variant:
        order_v = list(VARIANT_META.keys())
        for r in raw_rows:
            r["_v"] = order_v.index(r["variant"])
            r["_c"] = ORDER_4.index(r["condition"])
        raw_rows.sort(key=lambda r: (r["_v"], STUDENTS.index(r["student"]), r["_c"], DS7.index(r["dataset"])))
        headers = ["验证器变体", "验证器模型", "学生模型", "条件代码", "条目标签(11行表)", "生成DAG的模型",
                   "DAG生成方式", "是否验证", "提供给学生的图", "数据集", "n", "正确数", "准确率(%)"]
        table_rows = []
        for r in raw_rows:
            label, gen, method, ver, inj, note = cond_legend_vals(r["condition"])
            table_rows.append([variant_label(r["variant"]), variant_model(r["variant"], r["student"]), r["student"],
                               r["condition"], label, gen, method, ver, inj, r["dataset"], r["n"], r["correct"],
                               r["accuracy_pct"]])
        sh.section_bar("① 逐数据集原始数据（每格 = 正确数 / n × 100%，来自逐题 JSON；5 验证器变体 × 2 学生 × 4 依赖验证器的条件 × 7 数据集 = 280 行）")
        sh.autofilter(*sh.table(headers, table_rows, num_cols=(10, 11, 12), center_cols=(0, 2, 3, 4, 9, 10, 11, 12),
                                band_key=0))
        all_rows = raw_rows
        # 变体摘要
        sh.gap(1)
        sh.section_bar("② 验证器变体汇总（加权 Avg = 总正确数/总题数×100%，按 n 加权；与 README 加权平均表一致）")
        sh_rows = []
        for v in order_v:
            for stu in STUDENTS:
                for cond in ORDER_4:
                    rs = [r for r in raw_rows if r["variant"] == v and r["student"] == stu and r["condition"] == cond]
                    tot = sum(r["n"] for r in rs)
                    cor = sum(r["correct"] for r in rs)
                    sh_rows.append([variant_label(v), variant_model(v, stu), stu, cond, CONDITION_META[cond][0],
                                    len(rs), tot, round(100.0 * cor / tot, 2),
                                    round(sum(r["accuracy_pct"] for r in rs) / len(rs), 2)])
        sh.autofilter(*sh.table(["验证器变体", "验证器模型", "学生模型", "条件代码", "条目标签(11行表)",
                                 "数据集数", "题数合计", "加权Avg(%)", "等权Avg(%)"], sh_rows,
                                num_cols=(5, 6, 7, 8), center_cols=(0, 2, 3, 4, 5), band_key=0, wrap=True), ncols=9)
    else:
        order = ORDER_6 if spec["code"] in ("E1", "E2") else (ORDER_8 if spec["code"] == "E3" else ORDER_11)
        for r in raw_rows:
            r["_c"] = order.index(r["condition"])
        raw_rows.sort(key=lambda r: (STUDENTS.index(r["student"]), r["_c"], DS7.index(r["dataset"]) if r["dataset"] in DS7 else DS3.index(r["dataset"])))
        headers = ["学生模型", "条件代码", "条目标签", "生成DAG的模型", "DAG生成方式", "是否验证",
                   "提供给学生的图", "数据集", "n", "正确数", "准确率(%)"]
        table_rows = []
        for r in raw_rows:
            label, gen, method, ver, inj, note = cond_legend_vals(r["condition"])
            table_rows.append([r["student"], r["condition"], label, gen, method, ver, inj, r["dataset"],
                               r["n"], r["correct"], r["accuracy_pct"]])
        n_ds = len(raw_rows) // (2 * len(order))
        sh.section_bar(f"① 逐数据集原始数据（每格 = 正确数 / n × 100%，来自逐题 JSON；2 学生 × {len(order)} 条件 × {n_ds} 数据集 = {len(raw_rows)} 行）")
        sh.autofilter(*sh.table(headers, table_rows, num_cols=(8, 9, 10), center_cols=(0, 1, 2, 7, 8, 9, 10),
                                band_key=0))
        all_rows = raw_rows

        # 参照项（E2）
        if spec.get("reference") == "qwen17b_zero":
            ref = nqwen_ref_rows()
            sh.gap(1)
            sh.section_bar("② 参照项：Qwen3-1.7B 只给问题（不注入任何图；题目/模板/判分/解码与 zero_shot 行一致，7 数据集）")
            rh = ["模型", "条件", "数据集", "n", "正确数", "准确率(%)"]
            rrows = [[r["student"], r["condition"], r["dataset"], r["n"], r["correct"], r["accuracy_pct"]] for r in ref]
            sh.autofilter(*sh.table(rh, rrows, num_cols=(3, 4, 5), center_cols=(1, 2)), ncols=6)
            tot = sum(r["n"] for r in ref)
            cor = sum(r["correct"] for r in ref)
            sh.config([
                ("Qwen3-1.7B 参照汇总", f"等权 Avg = {round(sum(r['accuracy_pct'] for r in ref)/len(ref), 2)}%，加权 Avg = {round(100.0*cor/tot, 2)}%（原表七集均值 70.40 为等权口径）")
            ])
            sh.gap(1)

    # ---------- 平均汇总表 ----------
    sh.gap(1)
    if is_variant:
        pass  # 已在上面写变体汇总
    else:
        order = ORDER_6 if spec["code"] in ("E1", "E2") else (ORDER_8 if spec["code"] == "E3" else ORDER_11)
        avg_label = "等权" if spec["code"] in ("E1", "E2") else "加权"
        sh.section_bar(f"③ 平均汇总（原表 Avg 口径 = {avg_label}；本表同时给出等权与按 n 加权）")
        sum_rows = []
        for stu in STUDENTS:
            for cond in order:
                rs = [r for r in raw_rows if r["student"] == stu and r["condition"] == cond]
                tot = sum(r["n"] for r in rs)
                cor = sum(r["correct"] for r in rs)
                sum_rows.append([stu, cond, CONDITION_META[cond][0], len(rs), tot,
                                 round(sum(r["accuracy_pct"] for r in rs) / len(rs), 2),
                                 round(100.0 * cor / tot, 2)])
        sh.table(["学生模型", "条件代码", "条目标签", "数据集数", "题数合计", "等权Avg(%)", "加权Avg(%)"],
                 sum_rows, num_cols=(3, 4, 5, 6), center_cols=(0, 1, 2, 3), band_key=0)

    # ---------- 验证回退（不通过率）统计 ----------
    if spec["fallback"] == "none":
        return sh, all_rows
    sh.gap(1)
    fb_title = {
        "json": "④ 验证回退统计（验证不通过率）：某生成器某题无验证通过候选、只能注入最后一次生成图的题数 / 占比（来自 JSON verify_fail）",
        "verify_dir": "④ 验证回退统计（验证不通过率）：某生成器某题无验证通过候选、只能注入最后一次生成图的题数 / 占比（来自 verify_v10_qwen17b 的 stats.fallback）",
        "variant": "③ 验证回退统计（验证不通过率）：某生成器某题无验证通过候选、只能注入最后一次生成图的题数 / 占比（来自各变体产物）",
    }[spec["fallback"]]
    sh.section_bar(fb_title)
    fb_headers = ["验证器/来源", "学生适用范围", "数据集", "回退 llama(题)", "不通过率 llama(%)",
                  "回退 qwen(题)", "不通过率 qwen(%)", "回退 mistral(题)", "不通过率 mistral(%)"]
    fb_rows = []
    if spec["fallback"] == "json":
        for dirname, dss in spec["fallback_dirs"]:
            fb = fallback_from_json(dirname, dss)
            shared = spec["code"] in ("E1", "E2")
            if shared:
                g = fb[("gemma-7b-it", dss[0])]
                m = fb[("mistral-7b", dss[0])]
                # 验证器为统一教师，两个学生共用验证结果；取 gemma 行
                for ds in dss:
                    v = fb[("gemma-7b-it", ds)]
                    n = next(r["n"] for r in all_rows if r["dataset"] == ds)
                    fb_rows.append(["Qwen3.5-4B", "共用（两学生同一验证）", ds, v["llama"], round(100.0 * v["llama"] / n, 1),
                                    v["qwen"], round(100.0 * v["qwen"] / n, 1), v["mistral"], round(100.0 * v["mistral"] / n, 1)])
            else:
                for stu in STUDENTS:
                    for ds in dss:
                        v = fb[(stu, ds)]
                        n = next(r["n"] for r in all_rows if r["dataset"] == ds and r["student"] == stu)
                        fb_rows.append([f"{stu}（学生自验）", stu, ds, v["llama"], round(100.0 * v["llama"] / n, 1),
                                        v["qwen"], round(100.0 * v["qwen"] / n, 1), v["mistral"], round(100.0 * v["mistral"] / n, 1)])
    elif spec["fallback"] == "verify_dir":
        fb = fallback_from_verify_dir(spec["fallback_verify_dir"], spec["fallback_datasets"])
        for ds in spec["fallback_datasets"]:
            v = fb[ds]
            n = next(r["n"] for r in all_rows if r["dataset"] == ds)
            fb_rows.append(["Qwen3-1.7B（E5 基线）", "共用", ds, v["llama"], round(100.0 * v["llama"] / n, 1),
                            v["qwen"], round(100.0 * v["qwen"] / n, 1), v["mistral"], round(100.0 * v["mistral"] / n, 1)])
    elif spec["fallback"] == "variant":
        dirs = {k: VARIANT_META[k][2] for k in VARIANT_META}
        # qwen17b 由 verify_v10_qwen17b 提供
        q17 = fallback_from_verify_dir("verify_v10_qwen17b", DS7)
        for vkey in VARIANT_META:
            if vkey == "qwen17b":
                for ds in DS7:
                    v = q17[ds]
                    n = next(r["n"] for r in all_rows if r["dataset"] == ds)
                    fb_rows.append([f"{variant_label(vkey)}（= E5）", "共用", ds, v["llama"],
                                    round(100.0 * v["llama"] / n, 1), v["qwen"], round(100.0 * v["qwen"] / n, 1),
                                    v["mistral"], round(100.0 * v["mistral"] / n, 1)])
                continue
            fb = fallback_from_json(dirs[vkey], DS7)
            if vkey == "student":
                for stu in STUDENTS:
                    for ds in DS7:
                        v = fb[(stu, ds)]
                        n = next(r["n"] for r in all_rows if r["dataset"] == ds and r["student"] == stu)
                        fb_rows.append([f"{variant_label(vkey)}（{stu}）", stu, ds, v["llama"],
                                        round(100.0 * v["llama"] / n, 1), v["qwen"], round(100.0 * v["qwen"] / n, 1),
                                        v["mistral"], round(100.0 * v["mistral"] / n, 1)])
            else:
                for ds in DS7:
                    v = fb[("gemma-7b-it", ds)]
                    n = next(r["n"] for r in all_rows if r["dataset"] == ds)
                    fb_rows.append([variant_label(vkey), "共用", ds, v["llama"], round(100.0 * v["llama"] / n, 1),
                                    v["qwen"], round(100.0 * v["qwen"] / n, 1), v["mistral"],
                                    round(100.0 * v["mistral"] / n, 1)])
    sh.table(fb_headers, fb_rows, num_cols=(3, 4, 5, 6, 7, 8), center_cols=(0, 1, 2), band_key=0, wrap=True)
    return sh, all_rows


def write_overview(wb, specs, out_path):
    OW = [14, 28, 52, 34, 22, 46]
    sh = Sheet(wb, "说明", OW, tab_color="1F4E79")
    sh._widths = OW
    sh.title("DAG 有效性实验 · 全部实验原始数据汇总")
    sh.config([
        ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("汇总内容", "ddst-dag-distill 仓库中全部 DAG 有效性实验（E1–E6，共 6 个实验）的逐数据集原始结果。每个实验一个工作表：表头块解释实验内容与详细配置，随后是逐题汇总得到的原始数据（n、正确数、准确率）、平均汇总与验证回退统计。"),
        ("数据口径", "原始数据 = 每格 n（该条件在该数据集的题目数）、正确数、准确率(%) = 正确数 / n × 100（保留 2 位小数）。全部来自逐题输出 JSON 的 conditions.<cond>.{correct,total}，生成时已与仓库 paper/data/results/*.csv 逐格比对（差异 ≤0.01pp，仅舍入）。"),
        ("平均口径", "等权 Avg = 各数据集准确率的简单平均；加权 Avg = Σ正确数 / Σn × 100。注意原始表口径：E1、E2 的历史表（paper/data/table/dag-val.txt、dag-val-run-n200.md）用等权 Avg；E5（dag-val-1202）、E6 变体用按 n 加权 Avg；E3、E4 只有 3 个各 1000 题的数据集，等权 = 加权。每个实验的汇总表同时给出两种，避免混用。"),
        ("Qwen3-1.7B 参照项", "只给问题（不注入图）的 Qwen3-1.7B 在 7 个数据集的结果放在 E2 工作表（参照项）中：来自 workspace/dag_val_table/qwen31b-zero/。"),
        ("学生模型", "Gemma-7B-Instruct（gemma-7b-it）、Mistral-7B-Instruct-v0.3（mistral-7b）；均为基座权重，无微调。"),
        ("主要原始文件", "code/ddst-dag-distill/workspace/dag_val_table/{v2, v3-n1000, qwen31b-zero, v4-studentverify, v8-qwen17b-verifier, v9-qwenfmt-verifier, v10-dagval-1202, v12-student, v12-self, v12-qwen4b, v12-qwen9b}/；验证阶段明细 verify_v10_qwen17b/、verify_v12_*/。"),
        ("⚠ 已知过期文件（勿用）", "paper/data/table/dag-val-verifier-qwen4b.tsv/.md（2026-12-10 04:36 生成）早于 v12-qwen4b Gemma 的补漏重跑（12-11 22:55–23:42），数值已过期（例如 Gemma CGMD 显示 67.08，最新为 67.57）。请以本工作簿 / workspace JSON / code/ddst-dag-distill/results/dag-val-1202-variants/ 为准。基线 paper/data/table/dag-val-1202-filled.tsv 已核对与 E5 一致（未过期）。"),
        ("不包含", "图内答案泄漏率、配对显著性检验、机制分析等派生结果不在本工作簿；见 paper/data/table/dag-val-report.md、各 paper/data/results/*/README.md。每条件均只解码一次（无重复解码），单格 1–2pp 差异应视为噪声量级。"),
    ])
    sh.gap(1)
    sh.section_bar("工作表目录（点击工作表名可跳转）")
    idx_rows = [
        ["—", "说明", "本页：口径、目录、已知问题", "—", "—", "—"],
        ["—", "条件与配置", "11 个条件的含义（生成器/方式/是否验证/注入图）、学生与共享解码/生成/验证/融合配置、数据集样本量、验证器变体定义", "—", "—", "—"],
    ]
    for spec in specs:
        idx_rows.append([spec["code"], spec["sheet"], spec["title"], spec["config"][2][1] if False else "", "", ""])
    # 重新组织目录：填充有意义的信息
    idx_rows = [
        ["—", "说明", "本页：口径、目录、已知问题", "—", "—", "—"],
        ["—", "条件与配置", "11 个条件定义、共享配置、数据集样本量、验证器变体定义", "—", "—", "—"],
        ["E1", "E1_教师Qwen4B_n200", "七数据集 DAG 有效性实验 · 首轮 n=200/集", "2 学生 × 6 条件 × 7 数据集 = 84 行", "Qwen3.5-4B", "code/ddst-dag-distill/workspace/.../v2；paper/data/table/dag-val-run-n200.md"],
        ["E2", "E2_教师Qwen4B_7集", "七数据集 DAG 有效性实验 · 主轮 n=1000/集（教师验证器）", "84 行 + Qwen3-1.7B 参照 7 行", "Qwen3.5-4B", "code/ddst-dag-distill/workspace/.../v3-n1000（+ qwen31b-zero）；paper/data/table/dag-val.txt"],
        ["E3", "E3_学生验证_3集", "三数据集 DAG 有效性实验 · 验证器 = 学生本人", "2 学生 × 8 条件 × 3 数据集 = 48 行", "学生本人", "code/ddst-dag-distill/workspace/.../v4-studentverify；paper/data/results/dag-val/"],
        ["E4", "E4_验证器模板消融_3集", "验证器 × 验证提示模板 2×2 消融（三格）", "3 组合 × 2 学生 × 8 条件 × 3 数据集 = 144 行 + 验证统计", "学生本人 / Qwen3-1.7B", "code/ddst-dag-distill/workspace/.../v4, v9, v8；paper/data/results/dag-val-verifier-ablation/"],
        ["E5", "E5_1202基线_Qwen17B", "七数据集 11 条件完整表（dag-val-1202）", "2 学生 × 11 条件 × 7 数据集 = 154 行", "Qwen3-1.7B", "code/ddst-dag-distill/workspace/.../v10-dagval-1202；paper/data/results/dag-val-1202/"],
        ["E6", "E6_验证器变体_7集", "验证器变体实验（5 种验证模型，4 个依赖验证器的条件）", "5 变体 × 2 学生 × 4 条件 × 7 数据集 = 280 行", "student / selfgen / Qwen3-1.7B / Qwen3.5-4B / Qwen3.5-9B", "code/ddst-dag-distill/workspace/.../v12-*, v10；code/ddst-dag-distill/results/dag-val-1202-variants/"],
        ["E6b", "E6b_变体验证通过率", "变体实验的附加分析：同一候选池下各验证器的通过率", "126 行（6 验证器 × 3 生成器 × 7 数据集）", "同上", "code/ddst-dag-distill/results/dag-val-1202-variants/table-verifier-passrate.csv"],
        ["—", "验证阶段统计", "E4/E5/E6 验证池统计（候选数/通过数/解析失败/回退率）与消融 verify.csv", "—", "—", "verify_v10_qwen17b, verify_v12_*"],
        ["—", "全部实验总表", "E1–E6 全部逐数据集原始数据合并长表（794 行），便于筛选/透视", "—", "—", "由各实验 sheet 自动合并"],
    ]
    hdr_row = sh.row
    hdr = ["序号", "工作表", "内容", "规模", "验证器", "原始来源"]
    for j, h in enumerate(hdr, 1):
        c = sh.ws.cell(row=sh.row, column=j, value=h)
        sh._fmt(c, font=F_HEADER, fill=C_HEADER_BG, align=AL_CENTER, border=True)
    sh.row += 1
    for r in idx_rows:
        for j, v in enumerate(r, 1):
            c = sh.ws.cell(row=sh.row, column=j, value=v)
            is_link = j == 2 and v != "说明" or (j == 2 and v == "说明")
            sh._fmt(c, font=(F_LINK if j == 2 else F_BODY), align=(AL_CENTER if j == 1 else AL_LEFT), border=True)
            if j == 2:
                c.hyperlink = f"#'{v}'!A1"
                c.font = F_LINK
        sh.row += 1
    sh.ws.freeze_panes = "A2"
    return sh


def write_config_sheet(wb):
    W = [18, 14, 14, 30, 30, 10, 26, 48]
    sh = Sheet(wb, "条件与配置", W, tab_color="7F7F7F")
    sh._widths = W
    sh.title("条件与配置说明（所有实验共用）")
    sh.config([
        ("说明", "本工作簿每个实验工作表头部都重复了该实验的关键配置；本页给出跨实验共用的条件定义、模型、数据集与验证器变体信息。各实验的差异（验证器、数据集、条件数等）以各实验表头为准。"),
    ])
    sh.gap(1)
    # A 条件表
    sh.section_bar("A. 条件代码表（11 行完整表 = E5/E6 的 11 个条件；6 行表 = E1/E2；8 行表 = E3/E4）")
    cond_rows = []
    for k, (l11, l6, gen, method, ver, inj, note) in CONDITION_META.items():
        cond_rows.append([k, l11, l6, gen, method, ver, inj, note])
    sh.autofilter(*sh.table(["条件代码(JSON键)", "11行表行标签", "6行教师表行标签", "生成DAG的模型", "DAG生成方式",
                             "是否验证", "提供给学生的图", "备注"], cond_rows, center_cols=(0, 1, 2, 5), wrap=True), ncols=8)
    sh.section_note("行标签对应原表/tsv 的文字行（如 paper/data/table/dag-val-1202-filled.tsv 与 paper/data/table/dag-val.txt）；『—』表示该版本表中无此条件。『是否验证』= 该候选图是否经验证器筛选（第一个与 gold 匹配的候选才通过）。验证器随实验/变体不同：E1/E2 = Qwen3.5-4B，E3/E4 v4/v9 = 学生本人、v8 = Qwen3-1.7B，E5/E6 qwen17b = Qwen3-1.7B，E6 其余见变体定义。")
    sh.gap(1)
    # B 学生与共享配置
    sh.section_bar("B. 学生模型与共享实验设置")
    sh.config([
        ("学生模型 1", "google/gemma-7b-it（表内简称 gemma-7b-it / gemma）；基座权重，无 LoRA、无微调；无图条件时为纯 zero-shot。"),
        ("学生模型 2", "mistralai/Mistral-7B-Instruct-v0.3（表内简称 mistral-7b / mistral）；基座权重，无 LoRA、无微调。"),
        ("硬件", "2× NVIDIA RTX A6000（服务器 cgmd），GPU0/GPU1 并行跑两个学生；E6 队列按两卡空闲显存自动调度，两卡被占时等待。"),
        ("解码（学生）", "greedy（T=0），max_tokens=2048，max_model_len=4096，chat template；单次 vLLM 调用提交 128 条（所有实验一致）。"),
        ("判分", "eval/src/evaluators（按数据集各自的 evaluator）；判分前去掉 ** 强调符；准确率 = 判分正确题数 / n。"),
        ("图生成（qc 行）", "dag_generation.md + 3-shot（输入 = 题目 + 教师前向推理 forward_reasoning），单次采样，T=0.3 / top-p=0.9；解析不出子句时注入空图（E1–E6 的 qc 行；E1–E4 称 dag_gen / dag_gen_x）。"),
        ("图生成（q 行）", "dag_generation_q.md + 3-shot（仅题目，无前向推理），T=0.3 / top-p=0.9，单次采样（仅 E5/E6 的 q 行：llama-q / qwen-q / mistral-q）。"),
        ("验证提示（E1/E2）", "dag_validation.md + 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024；验证器 = Qwen3.5-4B；第一个使验证器答案与 gold 匹配的候选通过。"),
        ("验证提示（E3/E4）", "dag_validation.md + 3-shot + 逐数据集格式，T=0.1、max_tokens=1024；验证器与 chat 模板按组合不同（见 E4 表头与『组合说明』）。"),
        ("验证提示（E5/E6）", "dag_validation.md + validation_fewshot.md 3-shot + 逐数据集作答格式，T=0.1、max_tokens=1024、enable_thinking=False；验证器见各实验/变体（qwen17b = Qwen3-1.7B）。第一个答案与 gold 匹配的候选即通过。"),
        ("失败回落", "某生成器某题无任何验证通过候选时，注入它最后一次生成的图（未验证）：E1/E2 用 dag_generation.md 重采一次；E3+ 用与未验证行一致的图；E5/E6 用生成管线尝试历史里的最后一张图。该题计入表末『验证不通过率』。"),
        ("融合", "E1–E4 用 Qwen3.5-9B 融合三生成器验证通过候选；E5/E6 用 fuse_verified_candidates.py（fusion_dag.md + 1-shot，T=0.2、max_tokens=1024），无通过候选的题用各自最后生成图补融合（产物名 _fused_fb）。融合图条件 = dag_val / CGMD。"),
        ("注入格式", "图统一裁成 [Causes]: ... [Effect]: ... 单行子句；追加 # Causal Graph 段。E5/E6 模板为 # Instruct / # Question / # Causal Graph（与 eval/context_test 一致）。"),
        ("题目抽样", "seed=42 随机抽样；七个数据集 n：SQA/CSQA/ARC/GSM8K 1000，MATH 514（全量），ANLI 883（全量），Date 199（全量）。E1 首轮每集抽 200（Date 199 全量），详见 C 节。"),
    ])
    sh.gap(1)
    # C 数据集表
    sh.section_bar("C. 数据集与样本量")
    sh.config([
        ("SQA", "StrategyQA 逻辑判断；E1 n=200；E2/E5/E6 n=1000；E3/E4 三集轮包含；图内答案泄漏率（dag_val，下界，7 集轮）1%。"),
        ("CSQA", "CommonsenseQA 常识选择；E1 n=200；E2/E5/E6 n=1000；E3/E4 未纳入；泄漏率 87%。"),
        ("ARC", "ARC 科学常识选择；E1 n=200；E2/E5/E6 n=1000；E3/E4 包含；泄漏率 60%。"),
        ("MATH", "MATH 数学解答；E1 n=200；E2/E5/E6 n=514（全量）；E3/E4 未纳入；泄漏率 19%。"),
        ("GSM8K", "GSM8K 数学应用题；E1 n=200；E2/E5/E6 n=1000；E3/E4 包含；泄漏率 1%。"),
        ("ANLI", "ANLI 自然语言推断；E1 n=200；E2/E5/E6 n=883（全量）；E3/E4 未纳入；泄漏率 100%。"),
        ("Date", "Date Understanding 日期推断；E1 n=199（全量）；E2/E5/E6 n=199（全量）；E3/E4 未纳入；泄漏率 73%。"),
    ])
    sh.section_note("泄漏率来源：paper/data/table/dag-val-report.md（E2 七集轮 dag_val 各条件图内含答案的比例，下界；ANLI 100% / CSQA 87% / Date 73% / ARC 60% / MATH 19% / SQA 1% / GSM8K 1%）；仅为参考，本工作簿不重新计算泄漏率。E3/E4 的 3 集轮每个数据集 n=1000。")
    sh.gap(1)
    # D 变体定义
    sh.section_bar("D. E6 验证器变体定义（只重跑依赖验证器的 4 个条件）")
    sh.config([
        ("student（学生自验）", "验证器 = 学生本人：gemma 行用 gemma-7b-it、mistral 行用 mistral-7b（学生各自验证自己的候选）；原始数据 workspace/dag_val_table/v12-student/。注意两学生使用不同验证器，不能跨学生比较。"),
        ("selfgen（生成器自验）", "验证器 = 各候选的生成器自身：Llama→Llama-3.1-8B、Qwen→Qwen3.5-4B、Mistral→Mistral-7B；原始数据 workspace/dag_val_table/v12-self/。"),
        ("qwen17b", "验证器 = Qwen3-1.7B（= E5 论文基线）；原始数据 workspace/dag_val_table/v10-dagval-1202/。"),
        ("qwen4b", "验证器 = Qwen3.5-4B（论文的生成器模型，也是 E1/E2 的教师验证器）；原始数据 workspace/dag_val_table/v12-qwen4b/。"),
        ("qwen9b", "验证器 = Qwen3.5-9B（论文的融合模型）；原始数据 workspace/dag_val_table/v12-qwen9b/。"),
    ])
    sh.section_note("E6 只有 4 个依赖验证器的条件会变（dag_llama / dag_qwen / dag_mistral / dag_val）；zero_shot 与三生成器的 q / qc 行共 7 行与验证器无关，跨变体来自 E5 且完全一致。每个变体的其余配置（候选池、学生解码、融合模型与协议）与 E5 相同；验证提示相同，只换验证模型，因此变体间的差异 = 验证器选择。")
    return sh


def write_passrate_sheet(wb):
    W = [14, 20, 14, 14, 12, 12, 16]
    sh = Sheet(wb, "E6b_变体验证通过率", W, tab_color="F4B183")
    sh._widths = W
    sh.title("E6b · 验证器变体实验附加分析：同一候选池下各验证器的通过率")
    sh.config([
        ("内容", "在固定候选池下，统计每个验证器对各生成器候选 DAG 的通过率（与解码无关的验证产物统计）。变体实验 E6 的结果见 E6 工作表。"),
        ("数据来源", "code/ddst-dag-distill/results/dag-val-1202-variants/table-verifier-passrate.csv（126 行 = 6 验证器 × 3 生成器 × 7 数据集）；原图 figure-verifier-passrate.png"),
        ("口径", "candidates = 该 (验证器, 数据集, 生成器) 的候选图总数；passed = 其中通过验证（验证器输出答案与 gold 匹配）的候选数；pass_rate_pct = passed / candidates × 100。注意这是候选级通过率，不是 E6 表末的『不通过率/回退率』（回退率 = 该生成器某题无任何候选通过、只能回落最后一张图的题占比）。"),
        ("验证器键", "qwen17b = Qwen3-1.7B；qwen4b = Qwen3.5-4B；qwen9b = Qwen3.5-9B；student_gemma = gemma-7b-it 自验；student_mistral = mistral-7b 自验；self = 生成器自验（Llama→Llama-3.1-8B、Qwen→Qwen3.5-4B、Mistral→Mistral-7B）"),
    ])
    sh.gap(1)
    sh.section_bar("① 逐数据集验证通过率（原始 CSV 全量 126 行，按验证器 → 数据集 → 生成器排序）")
    rows = list(csv.DictReader(open(DISTILL / "results/dag-val-1202-variants/table-verifier-passrate.csv", encoding="utf-8-sig")))
    vorder = {"qwen17b": 0, "qwen4b": 1, "qwen9b": 2, "student_gemma": 3, "student_mistral": 4, "self": 5}
    gorder = {"Llama-3.1-8B": 0, "Qwen3.5-4B": 1, "Mistral-7B": 2}
    rows.sort(key=lambda r: (vorder[r["verifier"]], DS7.index(r["dataset"]) if r["dataset"] in DS7 else 9, gorder.get(r["generator"], 9)))
    hdr = ["验证器", "验证器模型", "数据集", "生成器", "候选数", "通过数", "通过率(%)"]
    data = [[r["verifier"], r["verifier_model"], r["dataset"], r["generator"], int(r["candidates"]),
             int(r["passed"]), float(r["pass_rate_pct"])] for r in rows]
    sh.autofilter(*sh.table(hdr, data, num_cols=(4, 5, 6), center_cols=(0, 1, 2, 3), band_key=0))
    # 汇总每验证器×生成器
    sh.gap(1)
    sh.section_bar("② 汇总（每验证器 × 生成器：7 数据集候选合计、通过合计、通过率；由原始行求和）")
    agg = OrderedDict()
    for r in rows:
        k = (r["verifier"], r["verifier_model"], r["generator"])
        agg.setdefault(k, [0, 0])
        agg[k][0] += int(r["candidates"])
        agg[k][1] += int(r["passed"])
    agg_rows = [[v, vm, g, c, p, round(100.0 * p / c, 1)] for (v, vm, g), (c, p) in agg.items()]
    sh.table(["验证器", "验证器模型", "生成器", "候选合计", "通过合计", "加权通过率(%)"], agg_rows,
             num_cols=(3, 4, 5), center_cols=(0, 1, 2), band_key=0)
    return sh


def write_verify_stats_sheet(wb):
    W = [26, 18, 10, 10, 11, 11, 13, 12, 13, 15, 13, 15, 15, 15]
    sh = Sheet(wb, "验证阶段统计", W, tab_color="A6A6A6")
    sh._widths = W
    sh.title("验证阶段统计（候选池 / 通过数 / 解析失败 / 回退率）")
    sh.config([
        ("内容", "E5（Qwen3-1.7B 基线）与 E6（验证器变体）的验证阶段统计，以及 E4 消融实验的 verify.csv（回退率与候选数）。统计单位 = 数据集；来自各验证目录的 stats 字段或 results CSV。"),
        ("口径", "candidates = 候选图总数（三生成器候选池）；passed = 通过验证的候选数（候选级，可大于题数）；candidate_pass_rate = passed / candidates × 100；parse_fail = 验证器输出答案解析失败数；fallback_x = 生成器 x 在某题无任何通过候选、只能注入最后一张生成图的题数；不通过率 x = fallback_x / n × 100。"),
        ("数据来源", "workspace/dag_val_table/verify_v10_qwen17b（E5）与 verify_v12_{qwen4b,qwen9b,student_gemma,student_mistral,self_llama}/（E6）；E4 取 paper/data/results/dag-val-verifier-ablation/verify.csv。"),
        ("说明", "E6 selfgen 变体：候选池 = 三个生成器分别由自身模型验证（Llama→verify_v12_self_llama、Qwen→verify_v12_qwen4b 的 qwen 路、Mistral→verify_v12_student_mistral），其合并候选数/通过数在产物里未单独保存（E6 JSON 中 verify_stats 仅有 passed 汇总与 fallback），故候选数/通过数标『—』，回退数取自 v12-self 的 verify_fail。"),
    ])
    sh.gap(1)

    ds_rows = []

    def add_pool(label, stu_scope, ds, n, cand, passed, pfail, fb, rates):
        pool_rate = (round(100.0 * passed / cand, 2)
                     if isinstance(cand, (int, float)) and isinstance(passed, (int, float)) and cand else "—")
        ds_rows.append([label, stu_scope, ds, n, cand, passed, pool_rate,
                        pfail if pfail is not None else "—",
                        fb.get("llama", "—"), rates.get("llama", "—"),
                        fb.get("qwen", "—"), rates.get("qwen", "—"),
                        fb.get("mistral", "—"), rates.get("mistral", "—")])

    def stats_of(vdir, ds):
        j = json.loads((WS_ROOT / vdir / f"{ds}.json").read_text(encoding="utf-8"))
        return j.get("stats") or {}

    # E5
    for ds in DS7:
        st = stats_of("verify_v10_qwen17b", ds)
        n = st["n"]
        fb = st.get("fallback", {})
        fr = {g: round(fb.get(g, 0) * 100.0 / n, 1) for g in ("llama", "qwen", "mistral")}
        add_pool("E5 · Qwen3-1.7B", "共用", ds, n, st.get("candidates"), st.get("passed"), st.get("parse_fail"), fb, fr)
    # E6 变体
    e6_srcs = [
        ("qwen4b", "Qwen3.5-4B", "verify_v12_qwen4b", "共用"),
        ("qwen9b", "Qwen3.5-9B", "verify_v12_qwen9b", "共用"),
        ("student", "学生自验（gemma-7b-it）", "verify_v12_student_gemma", "gemma-7b-it"),
        ("student", "学生自验（mistral-7b）", "verify_v12_student_mistral", "mistral-7b"),
    ]
    for v, vmodel, vdir, scope in e6_srcs:
        for ds in DS7:
            st = stats_of(vdir, ds)
            n = st["n"]
            fb = st.get("fallback", {})
            fr = {g: round(fb.get(g, 0) * 100.0 / n, 1) for g in ("llama", "qwen", "mistral")}
            add_pool(f"E6 · {variant_label(v)}（{vmodel}）", scope, ds, n, st.get("candidates"),
                     st.get("passed"), st.get("parse_fail"), fb, fr)
    # E6 self
    for ds in DS7:
        sj = json.loads((WS_ROOT / "v12-self/gemma-7b-it" / f"{ds}.json").read_text(encoding="utf-8"))
        vs = sj.get("verify_stats") or {}
        n = vs.get("n") or ds_n(ds)
        fb = vs.get("fallback", {})
        fr = vs.get("fallback_rate", {})
        # 候选/通过/解析失败：三来源逐项信息不完整（qwen 源为整池），标 —
        add_pool("E6 · 生成器自验（selfgen）", "共用", ds, n, "—", "—", "—", fb,
                 {g: round(float(fr.get(g, 0)), 1) for g in ("llama", "qwen", "mistral")})
    ds_rows.sort(key=lambda x: (x[0], DS7.index(x[2]) if x[2] in DS7 else 9))
    headers = ["实验/验证器", "学生适用范围", "数据集", "n", "候选数", "通过数", "候选通过率(%)", "解析失败数",
               "回退 llama", "不通过率 llama(%)", "回退 qwen", "不通过率 qwen(%)", "回退 mistral", "不通过率 mistral(%)"]
    sh.section_bar("① E5 / E6 验证池与回退统计（来自 verify_* 的 stats 与 v12-self verify_stats）")
    sh.autofilter(*sh.table(headers, ds_rows, num_cols=tuple(range(3, 14)), center_cols=(0, 1, 2, 3)))
    sh.gap(1)
    sh.section_bar("② E4 消融实验验证统计（paper/data/results/dag-val-verifier-ablation/verify.csv 原表 18 行）")
    vr = list(csv.DictReader(open(RESULTS / "dag-val-verifier-ablation/verify.csv", encoding="utf-8-sig")))
    vh = list(vr[0].keys())
    vdata = [[(float(r[h]) if h not in ("combo", "student", "dataset") else r[h]) for h in vh] for r in vr]
    numa = tuple(i for i, h in enumerate(vh) if h not in ("combo", "student", "dataset"))
    sh.table(vh, vdata, num_cols=numa, center_cols=(0, 1, 2), band_key=0)
    return sh


def ds_n(ds):
    return {"SQA": 1000, "CSQA": 1000, "ARC": 1000, "MATH": 514, "GSM8K": 1000, "ANLI": 883, "Date": 199}[ds]


def write_combined_sheet(wb, all_records):
    """all_records: list of dicts with keys code, exp, verifier, student, condition, dataset, n, correct, accuracy_pct."""
    W = [6, 26, 22, 14, 14, 10, 9, 10, 12]
    sh = Sheet(wb, "全部实验总表", W, tab_color="4472C4")
    sh._widths = W
    sh.title("全部实验总表（E1–E6 逐数据集原始数据合并长表）")
    sh.config([
        ("内容", "把各实验工作表中的逐数据集原始数据合并为一张长表，便于筛选、透视和跨实验比较。每行 = 1 个（实验, 验证器/变体, 学生, 条件, 数据集）格。"),
        ("列口径", "实验 = E1–E6；验证器 = 该实验/变体的验证模型；学生 = gemma-7b-it / mistral-7b；n、正确数、准确率(%) 的定义同各实验表。共 794 行。"),
        ("注意", "不同实验的条件集合不同（E1/E2 6 条件、E3/E4 8 条件、E5 11 条件、E6 4 条件）；E6 按验证器变体展开。E4 含 v4/v9/v8 三个组合。引用时请带上实验编号与验证器。"),
    ])
    sh.gap(1)
    sh.section_bar("① 合并长表（794 行）")
    hdr = ["实验", "验证器/变体", "学生模型", "条件代码", "数据集", "n", "正确数", "准确率(%)"]
    data = []
    for r in all_records:
        ver = r.get("verifier_label", "")
        data.append([r["code"], ver, r["student"], r["condition"], r["dataset"], r["n"], r["correct"], r["accuracy_pct"]])
    sh.autofilter(*sh.table(hdr, data, num_cols=(5, 6, 7), center_cols=(0, 1, 2, 3, 4), band_key=0))
    return sh, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER / "data" / "实验数据汇总.xlsx"))
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    if not args.no_check:
        check_all()

    specs = exp_sheets()
    wb = Workbook()
    wb.remove(wb.active)

    write_overview(wb, specs, args.out)
    write_config_sheet(wb)

    combined = []
    for spec in specs:
        sh, rows = write_experiment_sheet(wb, spec)
        # 合并记录（带验证器标签）
        if spec["code"] == "E4":
            cmap = {c: v for c, v, t in spec["combo_meta"]}
            for r in rows:
                combined.append(dict(code=spec["code"], verifier_label=f"{r['combo']}：{cmap[r['combo']]}",
                                     student=r["student"], condition=r["condition"], dataset=r["dataset"],
                                     n=r["n"], correct=r["correct"], accuracy_pct=r["accuracy_pct"]))
        elif spec["code"] == "E6":
            for r in rows:
                combined.append(dict(code=spec["code"], verifier_label=variant_label(r["variant"]),
                                     student=r["student"], condition=r["condition"], dataset=r["dataset"],
                                     n=r["n"], correct=r["correct"], accuracy_pct=r["accuracy_pct"]))
        else:
            vlabel = {  # 该实验验证器
                "E1": "Qwen3.5-4B",
                "E2": "Qwen3.5-4B",
                "E3": "学生自验",
                "E5": "Qwen3-1.7B",
            }[spec["code"]]
            for r in rows:
                combined.append(dict(code=spec["code"], verifier_label=vlabel, student=r["student"],
                                     condition=r["condition"], dataset=r["dataset"], n=r["n"],
                                     correct=r["correct"], accuracy_pct=r["accuracy_pct"]))

    write_passrate_sheet(wb)
    write_verify_stats_sheet(wb)
    _, ncombined = write_combined_sheet(wb, combined)
    print(f"[info] 合并总表行数: {ncombined}")

    wb.active = 0
    wb.save(args.out)
    print(f"[info] 已保存: {args.out}")


if __name__ == "__main__":
    main()
