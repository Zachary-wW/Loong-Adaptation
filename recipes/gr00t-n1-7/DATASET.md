# GR00T N1.7 临时数据集视图

原生 `DatasetFactory.build()` 会回写统计缓存。将已绑定的 LeRobot 数据集交给 `dataset_view`，并把返回的路径传给原生工厂。工厂及读取该视图的 DataLoader 和 worker 必须在退出上下文前结束。

```python
from dataset_view import dataset_view

with dataset_view(
    dataset,
    modality_config=exported_modality_config,
    runtime_dir=private_runtime_dir,
    derived_stats=bound_derived_stats,
) as view:
    # Use view as the dataset path in the native configuration.
    # Construct the native factory and finish all use of the dataset here.
    ...
```

将配方目录加入 Python 导入路径。`modality_config` 接收[原生配置提取](CONFIG.md)导出的模态 JSON。操作者提供已存在、归调用用户所有且无组或其他用户权限的 `runtime_dir`。该目录须位于数据集及派生目录之外。位置检查会识别祖先路径中的符号链接和大小写别名。

视图物理复制 `meta/` 为可读写的私有副本。源元数据只接受普通文件和目录。`data/` 和可选的 `videos/` 通过目录链接引用原载荷。操作者须保持原载荷只读挂载。目录链接继承源挂载的权限，视图本身不提供沙盒。

## 绑定相对统计

原件含 `__fingerprints__` 时，须由任务显式绑定 [预检](README.md#生成审查副本)生成的派生目录。该目录提供 `relative_stats.json` 和 `provenance.json`。省略 `derived_stats` 时使用原始统计，含指纹的输入会被拒绝。

视图核对预检记录的配置及元数据 SHA-256、派生统计文件的 SHA-256、移出的完整指纹和其余 JSON 的逐值等价性。旁车中的来源路径用于追溯，校验摘要来自当前绑定的配置与已复制的元数据。通过核对后，派生文件只用于临时视图的相对统计。原件和派生件均按只读输入处理。

## 退出检查

调用方正常退出时，比较私有副本中 `stats.json` 和 `relative_stats.json` 的前后 JSON 值。小数以 `Decimal` 比较，因此可以重写缩进、键顺序和等价的数字写法。统计值漂移、已有统计消失或统计文件变成链接时，退出会报错。输入没有相对统计文件且配置也不需要相对统计时，允许原生工厂写出空对象。

退出时只清理本次临时目录。工厂异常会原样传回调用方，私有视图仍会清理。标准库测试用合成元数据模拟回写、校验拒绝和异常清理。
