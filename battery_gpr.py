"""バッテリー駆動中に残量が10%以下になるまでの時間を予測する。"""

import re
from pathlib import Path

import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(__file__).resolve().parent / "data" / "battery"
LOW_BATTERY_PERCENT = 10
MILLISECONDS_PER_MINUTE = 60_000
MAX_GAP_MS = 15 * MILLISECONDS_PER_MINUTE
RANDOM_STATE = 42

# 各観測から、UNIX時刻（ミリ秒）、残量（%）、AC接続状態を取り出す。
RECORD = re.compile(r"^(\d{13})\nbattery (\d+)\nonAC ([01])\b", re.MULTILINE)


def load_examples():
    """10%以下に達した放電区間から、残量と残り時間の組を作る。"""
    examples = []
    for user_dir in sorted(DATA_DIR.glob("user_*")):
        records = []
        for path in user_dir.glob("*.txt"):
            for match in RECORD.finditer(path.read_text(encoding="ascii", errors="replace")):
                records.append(tuple(map(int, match.groups())))

        pending = []
        previous_time = None
        for timestamp, battery_percent, on_ac in sorted(records):
            # 長い記録の途切れをまたいだ放電は追跡できない。
            if previous_time is not None and timestamp - previous_time > MAX_GAP_MS:
                pending.clear()
            previous_time = timestamp

            if on_ac or battery_percent > 100:
                # AC接続や無効な残量（255など）で放電の追跡を打ち切る。
                pending.clear()
            elif battery_percent <= LOW_BATTERY_PERCENT:
                for earlier_time, earlier_percent in pending:
                    remaining_minutes = (timestamp - earlier_time) / MILLISECONDS_PER_MINUTE
                    examples.append((user_dir.name, earlier_percent, remaining_minutes))
                pending.clear()
            else:
                pending.append((timestamp, battery_percent))

    return pd.DataFrame(examples, columns=["user", "battery_percent", "remaining_minutes"])


def main():
    examples = load_examples()

    # 同じ利用者の記録が学習用と評価用の両方に入らないように分割する。
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_indices, test_indices = next(split.split(examples, groups=examples["user"]))
    train = examples.iloc[train_indices]
    test = examples.iloc[test_indices]

    # ガウス過程回帰の計算量を抑えるため、学習用と評価用の行数を制限する。
    train = train.sample(n=min(600, len(train)), random_state=RANDOM_STATE)
    test = test.sample(n=min(200, len(test)), random_state=RANDOM_STATE)

    # 入力を標準化し、RBFカーネルの長さ尺度とノイズ分散 alpha は固定する。
    model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0),
            alpha=0.1,
            normalize_y=True,
            optimizer=None,
        ),
    )
    model.fit(train[["battery_percent"]], train["remaining_minutes"])
    predicted = model.predict(test[["battery_percent"]])

    mae = mean_absolute_error(test["remaining_minutes"], predicted)
    print(f"残量{LOW_BATTERY_PERCENT}%以下までの残り時間の平均絶対誤差: {mae:.1f} 分")
    results = test[["battery_percent", "remaining_minutes"]].assign(predicted_minutes=predicted)
    print(results.head().round(1).to_string(index=False))


if __name__ == "__main__":
    main()
