"""SGEMMカーネルの設定からGPU計算時間を予測する。"""

from pathlib import Path

import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "SGEMM GPU kernel performance"
    / "sgemm_product.csv"
)
RANDOM_STATE = 42


def main():
    # ガウス過程回帰の計算量を抑えるため、800通りの設定を抽出する。
    data = pd.read_csv(DATA_PATH).sample(n=800, random_state=RANDOM_STATE)

    # 先頭14列はカーネルの設定、末尾4列は同じ設定での計測時間（ミリ秒）。
    features = data.iloc[:, :14]
    runtime_ms = data.iloc[:, 14:].mean(axis=1)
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
    predicted_ms = model.predict(X_test)

    mae = mean_absolute_error(y_test, predicted_ms)
    print(f"GPU計算時間の平均絶対誤差: {mae:.2f} ms")
    results = pd.DataFrame({"actual_ms": y_test.to_numpy(), "predicted_ms": predicted_ms})
    print(results.head().round(2).to_string(index=False))


if __name__ == "__main__":
    main()
