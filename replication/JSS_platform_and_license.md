# 投稿材料的平台、复现与许可证说明

这是投稿说明的准备文本，最终运行覆盖及耗时以随附验收记录为准。

FastLCMM 使用 Python 与 PyTorch，提供 CPU 运行路径。CUDA 为可选执行环境；文中
GPU 计时使用 Windows、RTX5060 Laptop、PyTorch2.11.0+cu130 与 CUDA13.0。
这些是原始性能实验的记录条件，而非指定品牌设备的安装要求。

复现材料提供公开 CPU 默认档、完整公开数值验证及独立授权的 SICdb 完整协议。
默认档不启动 R，R 数值参照明确标记为已提供的参考输出；新运行 R、GPU 性能实验
以及 SICdb 任务分别列明依赖、运行协议和访问条件。SICdb 记录与含住院级信息的
对象不随材料分发。公开规模基准使用独立生成数据，其结果不替代原 SICdb 数值。

FastLCMM 以 Apache License2.0 发布，该许可证与 GNU General Public License 第3版
兼容，符合 JSS 对 GPL 或 GPL兼容许可证的要求。

供英文投稿信使用的许可证句：

FastLCMM is distributed under the Apache License, Version 2.0, which is compatible
with version 3 of the GNU General Public License and meets JSS's requirement for
a GPL or GPL-compatible software license.
