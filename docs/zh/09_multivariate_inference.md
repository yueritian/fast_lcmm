# 多指标模型的标准误与协方差

开发快照在拟合后提供独立的观测信息推断。它读取已经拟合的对象和原输入，
不重新搜索或更新参数；安装旧的 `v1.1.1.dev1` 标签或历史wheel不会得到此模块。
请安装当前源码并记录Git提交号。

```python
from fast_lcmm.inference_mult import infer

uncertainty = infer(fitted, original_data, subject="ID")
if uncertainty.status == "ok":
    table = uncertainty.coef_table()
    print(table)
    covariance = uncertainty.vcov(scale="reported")
```

支持共同随机截距、K≥1、M≥2，以及linear、beta和I-spline连续链接。
使用float64，默认CPU；已保存的GPU模型也可在CPU上求导。
有序结果、随机斜率和旧版内部结果标准化状态不属于此推断范围。

完整识别信息求逆后，再用delta方法转换至报告尺度。
轨迹系数与残差SD位于共同潜在过程尺度，时间系数对应保存的时间缩放。
固定识别项没有估计SE；类别比例是派生量，其联合协方差因和为1而秩不足。

`vcov("estimated")`返回估计坐标协方差，`vcov("reported")`返回报告尺度，
`vcov("derived")`返回类别比例协方差；各自参数顺序有显式名称。
`to_json()`返回可序列化字典。

系数表包含SE、区间、状态和警告。`ok`表示数值检查通过，仍可能有弱信息提示。
正尺度区间从估计坐标变换得到，类别比例使用logit-delta区间。
这些是条件于指定类别数和模型的局部近似，不包含选模不确定性。

未收敛、输入不匹配、信息非正定或资源超限时返回明确状态，不用伪逆或阻尼填补SE。
`chunk_units`控制每块分析单位数；`work_limit`是计算工作量代理，并非内存字节数。
`timeout_sec`在分块边界检查；严格内存和时间限制需由外部任务监控实现。

完整数值契约及参数说明见[英文推断指南](../multivariate_inference.md)。
无拟合的便携检查：

```text
python -m pytest tests/test_inference_mult.py -q
```
