import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from datasketch import MinHash, MinHashLSH

NUM_PERM = 128
SHINGLE_SIZE = 5
MIN_SOLUTIONS = 2
THRESHOLD=0.8

# 合并数据集时统一保留的字段。
MERGE_KEEP_FIELDS = {
    "solutions",
    "vector",
    "slow_code_col",
    "suggestion",
    "test_cases"
}

# 筛选数据集时保留的字段
FILTER_KEEP_FIELDS = {
    "model_generated_potentially_faster_code_col",
    "slow_code_col",
    "suggestion",
    "vector",
    "solutions",
    "test_cases"
}

def validate_paths(input_path: str | Path, output_path: str | Path) -> None:
    """检查输入、输出路径，防止意外覆盖源文件。"""
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()

    if input_path == output_path:
        raise ValueError("输入文件和输出文件不能是同一个路径。")


def ensure_output_dir(output_path: str | Path) -> None:
    """创建输出文件所在目录。"""
    parent = Path(output_path).expanduser().parent
    parent.mkdir(parents=True, exist_ok=True)

def iter_jsonl(path: str | Path, *, skip_invalid: bool = True):
    """
    逐行读取 JSONL。

    Yields:
        (line_number, data)

    skip_invalid=True 时，遇到空行或 JSON 解析错误会跳过并打印提示。
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as fin:
        for line_number, line in enumerate(fin, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("JSON 数据不是对象")
                yield line_number, data
            except (json.JSONDecodeError, ValueError) as exc:
                if not skip_invalid:
                    raise
                print(f"[警告] {path} 第 {line_number} 行解析失败，已跳过：{exc}")

def write_jsonl_record(fout, data: dict[str, Any]) -> None:
    """写入一条 JSONL 记录。"""
    fout.write(json.dumps(data, ensure_ascii=False) + "\n")

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取整个 JSONL 文件；仅在确实需要完整列表时使用。"""
    return [data for _, data in iter_jsonl(path)]

# ============================================================
# PIE solutions 构建与合并
# ============================================================

def get_solutions_map(pie_train_path: str | Path) -> dict[Any, dict[str, float]]:
    """
    根据 PIE train 构建：
        problem_id -> {代码: runtime}

    input 对应 cpu_time_v0，target 对应 cpu_time_v1。
    同一 problem_id 下完全相同的代码只保留一次。
    """
    solutions_map: dict[Any, dict[str, float]] = defaultdict(dict)
    total_records = 0
    valid_candidates = 0

    for _, item in iter_jsonl(pie_train_path):
        total_records += 1
        problem_id = item.get("problem_id")

        if problem_id is None:
            continue

        candidates = (
            (item.get("input"), item.get("cpu_time_v0")),
            (item.get("target"), item.get("cpu_time_v1")),
        )

        for code, runtime in candidates:
            if not isinstance(code, str) or not code.strip():
                continue

            try:
                runtime = float(runtime)
            except (TypeError, ValueError):
                continue

            if runtime < 0:
                continue

            # 保留首次出现的相同代码及其 runtime
            if code not in solutions_map[problem_id]:
                solutions_map[problem_id][code] = runtime
                valid_candidates += 1

    print(f"PIE train 样本数：{total_records}")
    print(f"PIE 中可匹配的 problem_id 数量：{len(solutions_map)}")
    print(f"有效且去除完全重复后的候选代码数：{valid_candidates}")

    return dict(solutions_map)

def attach_pie_solutions(
    pie_train_path: str | Path,
    eval_path: str | Path,
    output_path: str | Path,
) -> None:
    """将 PIE train 中的 solutions 按 problem_id 添加到 eval 数据中。"""
    validate_paths(eval_path, output_path)
    ensure_output_dir(output_path)

    solutions_map = get_solutions_map(pie_train_path)

    total_count = 0
    matched_count = 0
    unmatched_count = 0
    total_solutions = 0

    with Path(output_path).open("w", encoding="utf-8") as fout:
        for _, item in iter_jsonl(eval_path):
            total_count += 1
            problem_id = item.get("problem_id")

            code_runtime_map = solutions_map.get(problem_id, {})
            solutions = [
                {
                    "runtime": f"{runtime:g}ms",
                    "solution": code,
                }
                for code, runtime in code_runtime_map.items()
            ]

            item["solutions"] = solutions
            write_jsonl_record(fout, item)

            if solutions:
                matched_count += 1
                total_solutions += len(solutions)
            else:
                unmatched_count += 1

    print("\n========== PIE solutions 添加结果 ==========")
    print(f"Eval 总样本数：{total_count}")
    print(f"成功匹配：{matched_count}")
    print(f"未匹配或无有效 solutions：{unmatched_count}")
    print(f"Solutions 总数量：{total_solutions}")

    if matched_count:
        print(f"平均每个匹配任务的 solutions 数量：{total_solutions / matched_count:.2f}")

    print(f"输出文件：{output_path}")

# ============================================================
# solutions 数量统计与绘图
# ============================================================

def count_solutions(
    input_path: str | Path,
    csv_output_path: str | Path | None = None,
    *,
    show_plot: bool = True,
    image_output_path: str | Path | None = None,
) -> None:
    """统计每条样本的 solutions 数量，并绘制散点图。"""
    records = []

    for line_number, item in iter_jsonl(input_path):
        solutions = item.get("solutions", [])

        if not isinstance(solutions, list):
            print(f"[警告] 第 {line_number} 行 solutions 不是列表，按 0 统计。")
            solutions = []

        records.append({
            "sample_index": len(records) + 1,
            "line_number": line_number,
            "problem_id": item.get("problem_id"),
            "solutions_count": len(solutions),
        })

    if not records:
        print("文件中没有有效数据。")
        return

    # 延迟导入，未绘图时不需要加载 pandas / matplotlib
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.DataFrame(records)
    counts = df["solutions_count"]

    mean_count = counts.mean()
    median_count = counts.median()

    plt.figure(figsize=(16, 6))
    plt.scatter(
        df["sample_index"],
        counts,
        s=18,
        alpha=0.65,
    )
    plt.axhline(mean_count, linestyle="--", label=f"Mean: {mean_count:.2f}")
    plt.axhline(median_count, linestyle=":", label=f"Median: {median_count:.2f}")

    plt.xlabel("Sample Index")
    plt.ylabel("Number of Solutions")
    plt.title("Solutions Count for Each Evaluation Sample")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    if image_output_path:
        ensure_output_dir(image_output_path)
        plt.savefig(image_output_path, dpi=300, bbox_inches="tight")
        print(f"统计图已保存：{image_output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    if csv_output_path:
        ensure_output_dir(csv_output_path)
        df.to_csv(csv_output_path, index=False, encoding="utf-8-sig")
        print(f"逐条统计已保存：{csv_output_path}")

    print("\n========== Solutions 数量统计 ==========")
    print(df.to_string(index=False))
    print(f"\n样本数：{len(df)}")
    print(f"平均数量：{mean_count:.2f}")
    print(f"中位数：{median_count:.2f}")
    print(f"最小数量：{counts.min()}")
    print(f"最大数量：{counts.max()}")

# ============================================================
# 代码规范化与 MinHash
# ============================================================

def normalize_code(code: str) -> str:
    """
    使用 AST 规范化 Python 代码。

    AST dump 不包含源码位置，因此可以忽略缩进、空行等格式差异。
    对无法解析的代码，退化为简单空白规范化。
    """
    try:
        tree = ast.parse(code)
        return ast.dump(
            tree,
            annotate_fields=True,
            include_attributes=False,
        )
    except (SyntaxError, ValueError, TypeError):
        # 仅作为语法解析失败时的回退策略
        code = re.sub(r"#.*", "", code)
        return re.sub(r"\s+", " ", code).strip()

def get_shingles(code: str, k: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    """将规范化代码切分为 token shingles。"""
    normalized = normalize_code(code)

    tokens = re.findall(
        r"[A-Za-z_]\w*|\d+|[^\s\w]",
        normalized,
    )

    if not tokens:
        return set()

    if len(tokens) <= k:
        return {tuple(tokens)}

    return {
        tuple(tokens[index:index + k])
        for index in range(len(tokens) - k + 1)
    }

def build_minhash(
    code: str,
    num_perm: int = NUM_PERM,
    shingle_size: int = SHINGLE_SIZE,
) -> MinHash:
    """为代码构建 MinHash 签名。"""
    minhash = MinHash(num_perm=num_perm)
    shingles = get_shingles(code, k=shingle_size)

    for shingle in shingles:
        minhash.update(" ".join(shingle).encode("utf-8"))

    return minhash

# ============================================================
# 单个样本内的 solutions LSH 去重
# ============================================================
def deduplicate_solutions(
    solutions: list[dict[str, Any]],
    *,
    num_perm: int = NUM_PERM,
    shingle_size: int = SHINGLE_SIZE,
    threshold: int = THRESHOLD
) -> tuple[list[dict[str, Any]], int, int]:
    """
    返回：
        kept：保留的 solutions
        duplicate_count：判定为重复而删除的数量
        invalid_count：代码字段缺失或为空、无法参与比较的数量

    无法参与比较的条目会保留，避免误删原始数据。
    """
    if not isinstance(solutions, list) or not solutions:
        return [], 0, 0

    lsh = MinHashLSH(
        threshold=threshold,
        num_perm=num_perm,
    )

    kept = []
    duplicate_count = 0
    invalid_count = 0
    inserted_count = 0

    for index, item in enumerate(solutions):
        if not isinstance(item, dict):
            kept.append(item)
            invalid_count += 1
            continue

        code = item.get("solution")

        if not isinstance(code, str) or not code.strip():
            kept.append(item)
            invalid_count += 1
            continue

        minhash = build_minhash(
            code,
            num_perm=num_perm,
            shingle_size=shingle_size,
        )

        # 空 shingle 无法提供有效的相似度信息，保留该条目
        if not get_shingles(code, k=shingle_size):
            kept.append(item)
            invalid_count += 1
            continue

        candidates = lsh.query(minhash)

        if candidates:
            duplicate_count += 1
            continue

        key = f"solution_{index}"
        lsh.insert(key, minhash)
        inserted_count += 1
        kept.append(item)

    return kept, duplicate_count, invalid_count

def deduplicate_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    num_perm: int = NUM_PERM,
    shingle_size: int = SHINGLE_SIZE,
) -> None:
    """逐条对 JSONL 中的 solutions 去重，并保存统计字段。"""
    validate_paths(input_path, output_path)
    ensure_output_dir(output_path)

    total_records = 0
    total_before = 0
    total_after = 0
    total_removed = 0
    total_invalid = 0
    skipped_records = 0

    with Path(output_path).open("w", encoding="utf-8") as fout:
        for _, item in iter_jsonl(input_path):
            total_records += 1
            solutions = item.get("solutions", [])

            if not isinstance(solutions, list):
                print(
                    f"[警告] problem_id={item.get('problem_id')} "
                    "的 solutions 不是列表，跳过该条去重并保留原值。"
                )
                skipped_records += 1
                write_jsonl_record(fout, item)
                continue

            before = len(solutions)

            deduplicated, removed, invalid = deduplicate_solutions(
                solutions,
                num_perm=num_perm,
                shingle_size=shingle_size,
            )

            after = len(deduplicated)

            item["solutions"] = deduplicated
            item["solutions_original_count"] = before
            item["solutions_deduplicated_count"] = after
            item["solutions_removed_count"] = removed
            item["solutions_invalid_count"] = invalid

            total_before += before
            total_after += after
            total_removed += removed
            total_invalid += invalid

            write_jsonl_record(fout, item)

    print("\n========== LSH 去重结果 ==========")
    print(f"样本总数：{total_records}")
    print(f"Solutions 原始总数：{total_before}")
    print(f"去重后 Solutions 总数：{total_after}")
    print(f"删除的重复方案数：{total_removed}")
    print(f"无法参与相似度比较但予以保留的数量：{total_invalid}")
    print(f"solutions 字段异常的样本数：{skipped_records}")

    if total_before:
        print(f"重复删除比例：{total_removed / total_before * 100:.2f}%")

    print(f"结果保存至：{output_path}")


# ============================================================
# 按 solutions 数量筛选样本
# ============================================================
def filter_by_solution_count(
    input_path: str | Path,
    output_path: str | Path,
    *,
    min_count: int | None = None,
    max_count: int | None = None,
    keep_fields: set[str] | None = None,
) -> None:
    """
    按 solutions 数量筛选数据。

    min_count：低于该数量的样本被删除。
    max_count：高于该数量的样本被删除。
    两个边界均包含，即保留 min_count <= count <= max_count。
    """
    validate_paths(input_path, output_path)
    ensure_output_dir(output_path)

    if min_count is not None and max_count is not None and min_count > max_count:
        raise ValueError("min_count 不能大于 max_count。")

    if keep_fields is None:
        keep_fields = FILTER_KEEP_FIELDS

    total_count = 0
    kept_count = 0
    removed_records = []
    invalid_count = 0




    with Path(output_path).open("w", encoding="utf-8") as fout:
        for line_number, data in iter_jsonl(input_path):
            total_count += 1
            solutions = data.get("solutions", [])

            if not isinstance(solutions, list):
                print(f"[警告] 第 {line_number} 行 solutions 不是列表，已跳过。")
                invalid_count += 1
                continue

            count = len(solutions)

            if min_count is not None and count < min_count:
                removed_records.append((line_number, data.get("problem_id"), count))
                continue

            if max_count is not None and count > max_count:
                removed_records.append((line_number, data.get("problem_id"), count))
                continue

            filtered_data = {
                key: data[key]
                for key in keep_fields
                if key in data
            }
            write_jsonl_record(fout, filtered_data)
            kept_count += 1

    print("\n========== Solutions 数量筛选结果 ==========")
    print(f"原始数据行数：{total_count}")
    print(f"保留数据行数：{kept_count}")
    print(f"删除数据行数：{len(removed_records)}")
    print(f"异常数据行数：{invalid_count}")

    if removed_records:
        print("\n被删除的数据：")
        for line_number, problem_id, count in removed_records:
            print(
                f"第 {line_number} 行，problem_id={problem_id}，"
                f"solutions 数量={count}"
            )

    print(f"\n处理完成，输出文件：{output_path}")

def delete_small_solutions(
    input_path: str | Path,
    output_path: str | Path,
    min_solutions: int = MIN_SOLUTIONS,
) -> None:
    """删除 solutions 数量小于 min_solutions 的样本。"""
    filter_by_solution_count(
        input_path,
        output_path,
        min_count=min_solutions,
        keep_fields=FILTER_KEEP_FIELDS,
    )

# ============================================================
# 合并 JSONL 文件
# ============================================================

def merge(
    file1: str | Path,
    file2: str | Path,
    output_file: str | Path,
    *,
    keep_fields: set[str] | None = None,
    generated_code_field: str = "model_generated_potentially_faster_code_col",
) -> None:
    """
    按顺序合并两个 JSONL 文件：先 file1，再 file2。
    并将生成代码字段统一设置为空字符串。
    """
    validate_paths(file1, output_file)
    validate_paths(file2, output_file)
    ensure_output_dir(output_file)

    if keep_fields is None:
        keep_fields = MERGE_KEEP_FIELDS

    total_count = 0

    with Path(output_file).open("w", encoding="utf-8") as fout:
        for input_file in (file1, file2):
            file_count = 0

            for _, data in iter_jsonl(input_file):
                new_data = {
                    key: data[key]
                    for key in keep_fields
                    if key in data
                }

                new_data[generated_code_field] = ""

                write_jsonl_record(fout, new_data)
                file_count += 1
                total_count += 1

            print(f"{input_file}：成功处理 {file_count} 行")

    print("\n========== 文件合并结果 ==========")
    print(f"总数据行数：{total_count}")
    print(f"输出文件：{output_file}")

# ============================================================
# 主程序入口
# ============================================================

if __name__ == "__main__":

    # 合并 Mercury 和 PIE 文件
    mercury_file = r"test\test_mercury-with-vec-sug.jsonl"
    pie_file = r"test\pie\test-pie-with-vec-sug.jsonl"
    merged_file = r"test\test-with-vec-sug.jsonl"

    merge(
        mercury_file,
        pie_file,
        merged_file,
    )

    # 其他操作示例：
    #
    # 1. 添加 PIE solutions
    # attach_pie_solutions(PIE_TRAIN_PATH, EVAL_PATH, OUTPUT_PATH)
    #
    # 2. 统计 solutions 数量
    # count_solutions(INPUT_PATH, csv_output_path="solutions_statistics.csv")
    #
    # 3. LSH 去重
    # deduplicate_jsonl(INPUT_PATH, OUTPUT_PATH)
    #
    # 4. 删除 solutions 少于 2 条的数据
    # delete_small_solutions(INPUT_PATH, OUTPUT_PATH, min_solutions=3)



