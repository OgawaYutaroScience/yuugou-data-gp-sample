"""SGEMMカーネルの設定からGPU計算時間を予測する。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "data" / "sgemm_gpr.csv"
RANDOM_STATE = 42


def main():
    # ガウス過程回帰の計算量を抑えるため、800通りの設定を抽出する。
    data = pd.read_csv(DATA_PATH).sample(n=800, random_state=RANDOM_STATE)

    # runtime_ms は、同じカーネル設定で4回計測した時間の平均（ミリ秒）。
    features = data.drop(columns="runtime_ms")
    runtime_ms = data["runtime_ms"]
    X_train, X_test, y_train, y_test = train_test_split(
        features, runtime_ms, test_size=0.25, random_state=RANDOM_STATE
    )

    # 入力を標準化し、RBFカーネルの長さ尺度とノイズ分散 alpha は固定する。
    model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=RBF(length_scale=2.0),
            alpha=0.1,
            normalize_y=True,
            optimizer=None,
        ),
    )
    model.fit(X_train, y_train)
    predicted_ms, std_ms = model.predict(X_test, return_std=True)

    mae = mean_absolute_error(y_test, predicted_ms)
    print(f"GPU計算時間の平均絶対誤差: {mae:.2f} ms")
    results = pd.DataFrame({"actual_ms": y_test.to_numpy(), "predicted_ms": predicted_ms})
    print(results.head().round(2).to_string(index=False))

    # 評価用の設定を予測平均で並べ、各設定の95%信用区間を描く。
    order = np.argsort(predicted_ms)
    rank = np.arange(1, len(order) + 1)
    mean = predicted_ms[order]
    margin = 1.96 * std_ms[order]

    _, ax = plt.subplots(layout="constrained")
    ax.fill_between(
        rank, mean - margin, mean + margin, alpha=0.2, label="95% credible interval"
    )
    ax.plot(rank, mean, label="GP mean")
    ax.scatter(rank, y_test.to_numpy()[order], s=12, alpha=0.5, label="Observed (test)")
    ax.set(xlabel="Test configuration (sorted by GP mean)", ylabel="GPU runtime (ms)")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
