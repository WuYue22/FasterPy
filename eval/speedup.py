import json
import numpy as np


def cal_speedup(file_path):
    speedups = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            data = json.loads(line)

            input_time = data.get("input_time_mean")
            gen_time = data.get("model_generated_potentially_faster_code_col_time_mean")
            acc = data.get("model_generated_potentially_faster_code_col_acc")

            if acc == 0:
                speedup = 1.0

            elif acc == 1:
                # 正确生成时，计算原始代码与生成代码的运行时间比值
                if input_time is not None and gen_time not in (None, 0):
                    speedup = input_time / gen_time
                else:
                    print("存在运行时间缺失或为 0 的有效性问题，跳过该条数据。")
                    continue

            else:
                # Accuracy 缺失或取值异常时跳过
                continue

            speedups.append(speedup)

    print("------", file_path, "------")

    if speedups:
        arr = np.array(speedups)
        print("valid samples:", len(arr))
        print("mean speedup:", np.mean(arr))
        print("median:", np.median(arr))
        print("max:", np.max(arr))
        print("P99:", np.percentile(arr, 99))
    else:
        print("没有有效数据可计算。")


def cal_ref_speedup(file_path):
    speedups = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            data = json.loads(line)

            input_time = data.get("input_time_mean")
            ref_time = data.get("reference_time_mean")
            acc = data.get("reference_code_acc")

            if acc == 0:
                speedup = 1.0

            elif acc == 1:
                # 正确时，计算原始代码与参考代码的运行时间比值
                if input_time is not None and ref_time not in (None, 0):
                    speedup = input_time / ref_time
                else:
                    print("存在运行时间缺失或为 0 的有效性问题，跳过该条数据。")
                    continue

            else:
                continue

            speedups.append(speedup)

    print("------", file_path, "------")

    if speedups:
        arr = np.array(speedups)
        print("valid samples:", len(arr))
        print("mean speedup:", np.mean(arr))
        print("median:", np.median(arr))
        print("max:", np.max(arr))
        print("P99:", np.percentile(arr, 99))
    else:
        print("没有有效数据可计算。")


file_path = r"./data/model_name-report.json"

cal_speedup(file_path)
cal_ref_speedup(file_path)