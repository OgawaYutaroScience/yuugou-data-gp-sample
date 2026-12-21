# 融合データサイエンス用のガウス過程回帰のサンプルコード

データはそれぞれ、

- https://traces.cs.umass.edu/docs/traces/power/
- https://archive.ics.uci.edu/dataset/440/sgemm%2Bgpu%2Bkernel%2Bperformance

からダウンロードしたので、こちらを使ってもよい。

それぞれのデータに対して

- battery_gpr.py
- sgemm_gpr.py

がガウス過程回帰のサンプルコードとなっている。

それぞれ、battery_gpr.csv, sgemm_gpr.csv からデータを読み込むようになっており、これらは`data/`内のデータから作られている。

95%信頼区間をプロットするように修正をした。
