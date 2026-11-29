# 正式 003 算法源码

使用报告版的三份冻结主模型。在有参考路径以同类参考波形构造谐波去噪增量，在无参考路径加入滤波器组的起始窗对照、谐波功率和导联相干特征，并用冻结小型残差头修正八类得分。正式结果入口还复现提交前处理：只有当本次 PKL 提供的带标签 sample 与某条 query 的六导联原始波形完全匹配且唯一时，才使用该 sample 标签。003 的 48 项完全匹配均与模型预测一致，实际改动为 0 项。

```powershell
python -m pip install -r requirements.txt
python run.py --input "路径/bcicom_data_003.pkl" --out "新的输出目录"
```

默认以 CPU 推理。CUDA 可用时可传入 `--device cuda`。输出 `result.csv`。入口使用本次输入的样本和预先冻结的权重。示例历史输入和答案在正式入口被阻挡。

可选：凭原始专属模板，以原文件名生成新工作簿。正式答题区为 `Sheet1!B7:M54`。

```powershell
python write_result_workbook.py --template "路径/原始文件.xlsx" --predictions "输出目录/result.csv" --out-dir "另一输出目录"
```

源代码包含正式推理、模型参数和结果写回。各文件的 SHA-256 可在 `SHA256SUMS.txt` 中查验。
