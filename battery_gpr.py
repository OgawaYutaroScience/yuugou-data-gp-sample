"""バッテリー駆動中に残量が10%以下になるまでの時間を予測する。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "data" / "battery_gpr.csv"
LOW_BATTERY_PERCENT = 10
RANDOM_STATE = 42


def main():
    # CSVには、AC接続や15分超の記録間隔を挟まずに残量10%以下に達した区間を使う。
    # remaining_minutes は、その区間で残量10%以下を初めて記録するまでの分数。
    examples = pd.read_csv(DATA_PATH)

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

    # 学習データの残量の範囲内で、回帰曲線と各点の95%信用区間を描く。
    battery_percent = train["battery_percent"]
    plot_percent = np.linspace(battery_percent.min(), battery_percent.max(), 200)
    plot_features = pd.DataFrame({"battery_percent": plot_percent})
    mean, std = model.predict(plot_features, return_std=True)
    margin = 1.96 * std

    _, ax = plt.subplots(layout="constrained")
    ax.fill_between(
        plot_percent, mean - margin, mean + margin, alpha=0.2, label="95% credible interval"
    )
    ax.plot(plot_percent, mean, label="GP mean")
    ax.scatter(
        test["battery_percent"], test["remaining_minutes"], s=12, alpha=0.5,
        label="Observed (test)",
    )
    ax.set(xlabel="Battery charge (%)", ylabel=f"Time to {LOW_BATTERY_PERCENT}% (min)")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
